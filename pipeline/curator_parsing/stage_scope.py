"""Hard stage boundaries for Curator article acquisition.

Search and download are separate planning contexts. The recommendation parser
receives materialized source assets only after acquisition; this runner never
uses ArticleAgent reading prompts, memory, history, or the Trainer finalizer.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit

from core_engine.curator.task_contract import validated_main_body_content_kind
from .backend import BudgetExhausted
from .contracts import ContentBlock, ModelRequest
from .verified_body import candidate_for_asset, verified_main_body_asset


class StageScopeError(ValueError):
    """A caller attempted to enter a stage outside acquisition."""


_SEARCH_TOOLS = frozenset({"search_literature"})
_DOWNLOAD_TOOLS = frozenset(
    {
        "download_asset",
        "browser_open",
        "browser_inspect",
        "browser_scroll",
        "browser_follow",
        "browser_expand",
        "browser_download",
        "inventory_article",
        "run_sources",
        "acquisition_status",
    }
)
_STAGE_TOOLS = {"search": _SEARCH_TOOLS, "download": _DOWNLOAD_TOOLS}
_STAGE_ROOT = Path(__file__).with_name("stage_prompts")
_REPORT_MAIN_BODY_UNAVAILABLE = "report_main_body_unavailable"
_CANDIDATE_KEY_TOOLS = frozenset(
    {"download_asset", "browser_open", "browser_follow", "browser_download"}
)
_REPORT_MAIN_BODY_UNAVAILABLE_TOOL = {
    "type": "function",
    "function": {
        "name": _REPORT_MAIN_BODY_UNAVAILABLE,
        "description": (
            "End acquisition for a fixed selected article after its verifiable main-body "
            "sources are exhausted, preserving the concrete unresolved reason."
        ),
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string", "minLength": 1}},
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
}
_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s<>\"']+", re.IGNORECASE)
_PMID_RE = re.compile(r"(?i)\bPMID\s*:?\s*(\d{4,10})\b")
_PMCID_RE = re.compile(r"(?i)\b(PMC\d{4,})\b")
_SOURCE_REPEAT_TOOLS = frozenset({"download_asset", "browser_open", "browser_inspect"})
_BROWSER_RESTRICTED_STATUSES = frozenset(
    {"CHALLENGE", "LOGIN_REQUIRED", "ENTITLEMENT", "WAITING_USER"}
)
_ACQUISITION_RETRY_POLICY = (
    "Do not invent or parameterize URLs to retry a failed source for this article. "
    "Fragments, tracking, and tool metadata do not make a new source. A failed "
    "download_asset HTTP request, after its configured finite transport retries, fails "
    "that HTTP route only: it does not block switching to browser_open for the same "
    "article page, followed by browser_follow or browser_download on an exact link "
    "observed in that browser session. This is a route change, not a retry of the "
    "failed HTTP request. Do not repeat the same tool on the same URL without a "
    "relevant condition change, except for the existing CDP recovery retry after the "
    "endpoint becomes available. On a fullTextXML endpoint, format=xml is redundant; "
    "report variants on a PMC article page already confirmed as CHALLENGE are the same "
    "inaccessible source. Preserve meaningful representation parameters on other "
    "endpoints. After a route fails, continue only with a distinct callable route, a "
    "newly verifiable source for this same article, or explicit recovery of the failed "
    "dependency; otherwise stop and preserve the concrete unresolved failure. If "
    "fixed_candidate_scope is true, never search for or substitute another paper; "
    "after its verifiable sources are exhausted, finish with unavailable and a "
    "concrete reason by calling report_main_body_unavailable, without further tool calls. "
    "When failed_main_body_recovery is present, treat its prior body_read failure and "
    "source binding as evidence to replace that same article's body: do not reuse or "
    "retry the failed asset, and continue only with a distinct verifiable main-body source."
)


@dataclass(frozen=True)
class StageScope:
    name: str
    tools: frozenset[str]


@dataclass
class StageHandoff:
    """Acquisition outcome; partial results may still include usable bodies."""

    status: str
    stage: str
    candidate_ids: list[str] = field(default_factory=list)
    body_assets: list[dict[str, Any]] = field(default_factory=list)
    unresolved: list[dict[str, Any]] = field(default_factory=list)
    next_stage: str | None = None
    turns: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def stage_scope(name: str) -> StageScope:
    try:
        return StageScope(name, _STAGE_TOOLS[name])
    except KeyError as exc:
        raise StageScopeError(f"unsupported Curator stage: {name}") from exc


def stage_tool_definitions(
    acquisition: Any, name: str, *, fixed_candidate_scope: bool = False
) -> tuple[Mapping[str, Any], ...]:
    allowed = stage_scope(name).tools
    definitions = tuple(row for row in acquisition.definitions if _tool_name(row) in allowed)
    if name == "download" and fixed_candidate_scope:
        definitions = tuple(_candidate_key_definition(row) for row in definitions)
        return (*definitions, _REPORT_MAIN_BODY_UNAVAILABLE_TOOL)
    return definitions


def _candidate_key_definition(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Keep fixed-candidate native tool arguments small and identity-bound."""
    name = _tool_name(row)
    if name not in _CANDIDATE_KEY_TOOLS:
        return row
    result = dict(row)
    function = dict(row.get("function") or {})
    parameters = dict(function.get("parameters") or {})
    properties = dict(parameters.get("properties") or {})
    for key in ("original_article", "article", "article_id", "original_article_id"):
        properties.pop(key, None)
    properties["candidate_key"] = {"type": "string"}
    parameters["properties"] = properties
    parameters["additionalProperties"] = False
    required = [key for key in parameters.get("required", []) if key in properties]
    if "candidate_key" not in required:
        required.append("candidate_key")
    parameters["required"] = required
    function["parameters"] = parameters
    if name == "browser_follow":
        function["description"] = (
            "Follow a link from the current observation. Identify the fixed candidate with "
            "candidate_key; this stage binds its saved article metadata."
        )
    result["function"] = function
    return result


def dispatch_stage_tool(
    acquisition: Any,
    stage: str,
    name: str,
    args=None,
    *,
    fixed_candidates: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    if name not in stage_scope(stage).tools:
        raise StageScopeError(f"tool {name!r} is not available in {stage!r} stage")
    tool_args = dict(args or {})
    if fixed_candidates is not None and name in _CANDIDATE_KEY_TOOLS:
        candidate_key = str(tool_args.get("candidate_key") or "").strip()
        matches = [row for row in fixed_candidates if _article_id(row) == candidate_key]
        if len(matches) != 1:
            return {
                "ok": False,
                "status": "failed",
                "error": {
                    "type": "StageScopeError",
                    "code": "candidate_key_unregistered",
                    "message": "candidate_key must identify exactly one candidate in this fixed run scope; no acquisition tool was executed.",
                },
            }
        for key in ("original_article", "article", "article_id", "original_article_id"):
            tool_args.pop(key, None)
        tool_args["original_article"] = dict(matches[0])
    return acquisition.call(name, tool_args)


def run_acquisition_stages(agent: Any, *, query: str | None = None) -> StageHandoff:
    """Run isolated search/download turns and hand acquired bodies to the parser."""
    if str(getattr(agent, "task", "")) != "recommendation":
        raise StageScopeError("acquisition stages are only available to recommendation")
    acquisition = getattr(agent, "acquisition", None) or getattr(agent, "_acquisition", None)
    backend, request = getattr(agent, "backend", None), getattr(agent, "request", None)
    if acquisition is None or backend is None or request is None:
        raise StageScopeError("acquisition, backend, and request are required")

    query_text = str(query if query is not None else getattr(agent, "goal", "") or "").strip()
    selected_article_ids = _selected_article_ids(agent)
    fixed_candidate_scope = bool(selected_article_ids)
    seeds = [] if fixed_candidate_scope else _initial_candidates(query_text)
    if seeds:
        acquisition._remember_candidates(seeds)
        persist = getattr(acquisition, "_persist", None)
        if callable(persist):
            persist()

    candidates = _candidate_articles(acquisition)
    if fixed_candidate_scope and not candidates:
        selected = ", ".join(selected_article_ids)
        return _main_body_unavailable_handoff(
            acquisition,
            [],
            0,
            reason=f"Fixed selected article IDs have no registered candidate metadata: {selected}.",
        )

    verified_bodies = _verified_body_views(acquisition, agent)
    if verified_bodies:
        _materialize_if_needed(acquisition, agent)
        verified_ids = {row["article_id"] for row in verified_bodies if row.get("article_id")}
        candidate_ids = set(_candidate_ids(acquisition))
        selected_are_verified = (
            len(selected_article_ids) == 1 and selected_article_ids[0] in verified_ids
        )
        all_candidates_verified = bool(candidate_ids) and candidate_ids.issubset(verified_ids)
        if selected_are_verified or all_candidates_verified:
            bodies = _body_assets(acquisition, agent)
            relevant_ids = {selected_article_ids[0]} if selected_are_verified else candidate_ids
            bodies = [row for row in bodies if str(row.get("article_id") or "") in relevant_ids]
            relevant_verified_bodies = [
                row for row in verified_bodies if row.get("article_id") in relevant_ids
            ]
            if bodies:
                unresolved = []
                complete_materialization = _has_materialized_units(
                    acquisition,
                    {str(row.get("asset_id") or "") for row in bodies},
                )
                if not complete_materialization:
                    unresolved.extend(
                        _current_materialization_unresolved(acquisition, relevant_verified_bodies)
                    )
                    if not unresolved:
                        unresolved.append(
                            {
                                "stage": "download",
                                "code": "source_materialization_incomplete",
                                "message": (
                                    "A verified article body is on disk, but native source "
                                    "materialization produced no units; acquisition will not "
                                    "search for another copy."
                                ),
                            }
                        )
                return StageHandoff(
                    "complete" if complete_materialization and not unresolved else "partial",
                    "download",
                    _candidate_ids(acquisition),
                    bodies,
                    _unique(unresolved),
                    None,
                    0,
                )

    sessions = _sessions_root(acquisition, agent)
    sessions.mkdir(parents=True, exist_ok=True)
    stage = "download" if candidates else "search"
    next_stage, last_stage = stage, stage
    failed_ids: set[str] = set()
    turns, unresolved = 0, []
    stagnant_turns: dict[str, set[str]] = {"search": set(), "download": set()}
    turn_limit = getattr(request.budget, "max_turns", None)
    turn_limit = None if turn_limit is None else max(0, int(turn_limit))

    while turn_limit is None or turns < turn_limit:
        if next_stage == "download":
            candidates = [
                row
                for row in _candidate_articles(acquisition)
                if _article_id(row) not in failed_ids
            ]
            if not candidates:
                if fixed_candidate_scope:
                    return _main_body_unavailable_handoff(acquisition, unresolved, turns)
                if not query_text:
                    break
                next_stage = "search"
                continue
            last_stage = "download"
            result, progress, action_key, failures, attempted_ids = _run_turn(
                agent, acquisition, "download", query_text, candidates, failed_ids, sessions
            )
            turns += 1
            unresolved.extend(failures)
            if result == "main_body_unavailable":
                return _main_body_unavailable_handoff(
                    acquisition,
                    unresolved,
                    turns,
                    reason=failures[-1]["message"] if failures else None,
                )
            if result == "repeat_failure_limit":
                _materialize_if_needed(acquisition, agent)
                bodies = _body_assets(acquisition, agent)
                if fixed_candidate_scope and not bodies:
                    return _main_body_unavailable_handoff(acquisition, unresolved, turns)
                unresolved = _clear_superseded_source_failures(
                    unresolved, _verified_body_candidate_ids(acquisition, agent)
                )
                return StageHandoff(
                    "partial" if bodies else "failed",
                    "download",
                    _candidate_ids(acquisition),
                    bodies,
                    _unique(unresolved),
                    None,
                    turns,
                )
            if result == "tool_arguments_invalid_json":
                _materialize_if_needed(acquisition, agent)
                bodies = _body_assets(acquisition, agent)
                unresolved = _clear_superseded_source_failures(
                    unresolved, _verified_body_candidate_ids(acquisition, agent)
                )
                return StageHandoff(
                    "partial" if bodies else "failed",
                    "download",
                    _candidate_ids(acquisition),
                    bodies,
                    _unique(unresolved),
                    None,
                    turns,
                )
            if result in {"scope_violation", "budget_exhausted"}:
                break
            repeated_without_progress = _repeat_without_progress(
                stagnant_turns["download"], action_key, progress
            )
            _materialize_if_needed(acquisition, agent)
            bodies = _body_assets(acquisition, agent)
            if bodies:
                unresolved = _clear_superseded_source_failures(
                    unresolved, _verified_body_candidate_ids(acquisition, agent)
                )
                return StageHandoff(
                    "partial" if unresolved else "complete",
                    "download",
                    _candidate_ids(acquisition),
                    bodies,
                    _unique(unresolved),
                    None,
                    turns,
                )
            if result == "done" or repeated_without_progress:
                failed_ids.update(attempted_ids)
                if not attempted_ids:
                    failed_ids.update(_article_id(row) for row in candidates if _article_id(row))
                if fixed_candidate_scope:
                    return _main_body_unavailable_handoff(acquisition, unresolved, turns)
                if not query_text:
                    break
                next_stage = "search"
            continue

        if not query_text:
            break
        last_stage = "search"
        before = set(_candidate_ids(acquisition))
        result, progress, action_key, failures, _attempted_ids = _run_turn(
            agent,
            acquisition,
            "search",
            query_text,
            _candidate_articles(acquisition),
            failed_ids,
            sessions,
        )
        turns += 1
        unresolved.extend(failures)
        if result in {"scope_violation", "budget_exhausted"}:
            break
        after = set(_candidate_ids(acquisition))
        progress = progress or bool(after - before)
        repeated_without_progress = _repeat_without_progress(
            stagnant_turns["search"], action_key, progress
        )
        if after - failed_ids:
            next_stage = "download"
            continue
        if result == "done" or repeated_without_progress:
            break

    _materialize_if_needed(acquisition, agent)
    bodies = _body_assets(acquisition, agent)
    status = (
        "complete" if bodies and not unresolved else "partial" if bodies or unresolved else "failed"
    )
    if not bodies and not unresolved:
        unresolved.append(
            {
                "stage": last_stage,
                "code": "no_body_asset",
                "message": "No article body was acquired; acquisition may resume from the indicated stage.",
            }
        )
        status = "failed"
    return StageHandoff(
        status,
        last_stage,
        _candidate_ids(acquisition),
        bodies,
        _unique(unresolved),
        next_stage if not bodies else None,
        turns,
    )


def _run_turn(agent, acquisition, stage, query_text, candidates, failed_ids, sessions):
    role = getattr(agent.backend, "roles", {}).get("planner")
    if role is None:
        raise StageScopeError("planner role is not configured")
    path = sessions / f"{stage}.json"
    history = _load_history(path)
    fixed_candidate_scope = stage == "download" and bool(_selected_article_ids(agent))
    payload = {
        "task": "find_candidate_articles" if stage == "search" else "find_article_body",
        "query": query_text if stage == "search" else None,
        "candidates": [
            _project_article(row, include_candidate_key=fixed_candidate_scope) for row in candidates
        ]
        if stage == "download"
        else [],
        "failed_candidate_ids": sorted(failed_ids) if stage == "search" else [],
        "acquired_assets": _project_assets(acquisition, agent) if stage == "download" else [],
    }
    if str(getattr(agent, "task", "")) == "recommendation":
        payload["acquisition_scope"] = {
            "user_goal": str(getattr(agent, "goal", "") or "").strip(),
            "fixed_candidate_scope": bool(_selected_article_ids(agent)),
            "route_policy": getattr(acquisition, "route_policy", "http_first"),
            "retry_and_stop_policy": _ACQUISITION_RETRY_POLICY,
        }
        recovery = _failed_main_body_recovery(agent) if stage == "download" else None
        if recovery is not None:
            payload["failed_main_body_recovery"] = recovery
    model_request = ModelRequest(
        role="planner",
        system=_prompt(stage),
        content=(ContentBlock(kind="text", text=json.dumps(payload, ensure_ascii=False)),),
        budget=agent.request.budget,
        tools=stage_tool_definitions(
            acquisition, stage, fixed_candidate_scope=fixed_candidate_scope
        ),
        messages=tuple(history),
        stage=f"curator_{stage}",
    )
    try:
        result = agent.backend.generate(model_request)
    except BudgetExhausted as exc:
        return (
            "budget_exhausted",
            False,
            None,
            [
                {
                    "stage": stage,
                    "code": "budget_exhausted",
                    "message": str(exc),
                }
            ],
            set(),
        )
    raw_actions = list(result.actions or [])
    invalid_native_calls = _invalid_native_tool_calls(raw_actions)
    if stage == "download" and fixed_candidate_scope and invalid_native_calls:
        return _record_invalid_native_tool_calls(
            path=path,
            history=history,
            result=result,
            invalid_calls=invalid_native_calls,
            allowed_tools=stage_scope(stage).tools | {_REPORT_MAIN_BODY_UNAVAILABLE},
        )
    actions = [_normalize_action(row, i) for i, row in enumerate(raw_actions)]
    if not actions and _is_tool_payload(result.content):
        raw = result.content
        if isinstance(raw, str):
            raw = json.loads(raw)
        actions = [
            _normalize_action(row, i) for i, row in enumerate(raw.get("tool_calls") or [raw])
        ]

    if not actions:
        history.append({"role": "assistant", "content": _text(result.content)})
        _save_history(path, history)
        return "done", False, None, [], set()

    calls = [_native_call(row) for row in actions]
    history.append({"role": "assistant", "content": _text(result.content), "tool_calls": calls})
    allowed_tools = stage_scope(stage).tools
    if fixed_candidate_scope:
        allowed_tools = allowed_tools | {_REPORT_MAIN_BODY_UNAVAILABLE}
    denied = [
        row
        for row in actions
        if row["name"] not in allowed_tools
        or (row["name"] == _REPORT_MAIN_BODY_UNAVAILABLE and len(actions) != 1)
    ]
    if denied:
        for row in actions:
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": row["id"],
                    "name": row["name"],
                    "content": json.dumps(
                        {
                            "ok": False,
                            "status": "denied",
                            "error": "tool is not allowed in this acquisition stage",
                            "stage": stage,
                        }
                    ),
                }
            )
        _save_history(path, history)
        return (
            "scope_violation",
            False,
            None,
            [
                {
                    "stage": stage,
                    "code": "tool_out_of_scope",
                    "tools": sorted({row["name"] for row in denied}),
                    "message": "No tool in this model response was executed.",
                }
            ],
            set(),
        )

    if actions[0]["name"] == _REPORT_MAIN_BODY_UNAVAILABLE:
        reason = str(actions[0]["args"].get("reason") or "").strip()
        if not reason:
            output = {
                "ok": False,
                "status": "invalid",
                "error": "reason is required to report unavailable main-body content",
            }
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": actions[0]["id"],
                    "name": actions[0]["name"],
                    "content": json.dumps(output, ensure_ascii=False),
                }
            )
            _save_history(path, history)
            return "continue", False, _key(actions[0]), [], set()
        if _body_assets(acquisition, agent):
            output = {
                "ok": False,
                "status": "body_available",
                "error": "A validated main-body asset is already available for this run.",
            }
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": actions[0]["id"],
                    "name": actions[0]["name"],
                    "content": json.dumps(output, ensure_ascii=False),
                }
            )
            _save_history(path, history)
            return "continue", False, _key(actions[0]), [], set()
        checker = getattr(acquisition, "check_article_outcome", None)
        decisions = (
            [checker(candidate, outcome="unavailable") for candidate in candidates]
            if callable(checker)
            else []
        )
        violations = [decision for decision in decisions if not decision.get("allowed")]
        if not decisions or violations:
            output = {
                "ok": False,
                "status": "acquisition_route_pending",
                "error": "Required acquisition attempts or actual browser blocker evidence are missing.",
                "route_checks": decisions,
                "next_actions": [
                    action for decision in violations for action in decision.get("next_actions", ())
                ]
                or [{"tool": "acquisition_status"}],
            }
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": actions[0]["id"],
                    "name": actions[0]["name"],
                    "content": json.dumps(output, ensure_ascii=False),
                }
            )
            _save_history(path, history)
            return "continue", False, _key(actions[0]), [], set()
        output = {
            "ok": True,
            "status": "blocked"
            if any(d.get("state") == "blocked" for d in decisions)
            else "unavailable",
            "reason": reason,
            "route_checks": decisions,
        }
        history.append(
            {
                "role": "tool",
                "tool_call_id": actions[0]["id"],
                "name": actions[0]["name"],
                "content": json.dumps(output, ensure_ascii=False),
            }
        )
        _save_history(path, history)
        action_key = json.dumps(
            {"actions": [_key(actions[0])], "results": [output]},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return (
            "main_body_unavailable",
            False,
            action_key,
            [
                {
                    "stage": stage,
                    "code": "browser_access_blocked"
                    if output["status"] == "blocked"
                    else "main_body_unavailable",
                    "message": reason,
                }
            ],
            set(),
        )

    before = _signature(acquisition)
    failures, outputs = [], []
    terminal_repeat = False
    for row in actions:
        key, prior_failure, blocked_before, retry_used = _prior_source_state(
            history, candidates, acquisition, row
        )
        retry_for_dependency_repair = False
        recovery_checker = getattr(acquisition, "browser_recovery_available", None)
        recovery_available = bool(
            key
            and callable(recovery_checker)
            and recovery_checker(key[1], tool=row["name"], url=key[2])
        )
        if prior_failure is not None:
            if recovery_available:
                retry_for_dependency_repair = True
            elif (
                prior_failure.get("cdp_unavailable")
                and not retry_used
                and _cdp_endpoint_available(acquisition)
            ):
                register = getattr(acquisition, "register_browser_recovery", None)
                if callable(register) and key:
                    register({"article_id": key[1]}, condition="cdp_restored")
                retry_for_dependency_repair = True
            else:
                terminal = blocked_before
                output = _blocked_repeat_output(
                    row["name"], prior_failure, key=key, terminal=terminal
                )
                outputs.append(output)
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": row["id"],
                        "name": row["name"],
                        "content": json.dumps(output, ensure_ascii=False, default=str),
                    }
                )
                terminal_repeat = terminal_repeat or terminal
                failure_row = {
                    "stage": stage,
                    "code": output["error"]["code"],
                    "message": output["error"]["message"],
                    "source_failure": True,
                }
                candidate_id = _action_candidate_id(row, candidates, acquisition)
                if candidate_id:
                    failure_row["candidate_id"] = candidate_id
                failures.append(failure_row)
                continue

        output = dispatch_stage_tool(
            acquisition,
            stage,
            row["name"],
            row["args"],
            fixed_candidates=candidates if fixed_candidate_scope else None,
        )
        outputs.append(output)
        acquisition.restore(agent)
        history_output = output
        if retry_for_dependency_repair and isinstance(output, Mapping):
            history_output = {
                **output,
                "stage_scope": {
                    "repeat_key": _repeat_key_text(key),
                    "cdp_recovery_retry": bool(
                        prior_failure and prior_failure.get("cdp_unavailable")
                    ),
                    "condition_recovery_retry": recovery_available,
                },
            }
        history.append(
            {
                "role": "tool",
                "tool_call_id": row["id"],
                "name": row["name"],
                "content": json.dumps(history_output, ensure_ascii=False, default=str),
            }
        )
        failure = _source_feedback_failure(row["name"], output)
        if failure is not None:
            failure_row = {
                "stage": stage,
                "code": failure["code"],
                "message": failure["message"],
                "source_failure": True,
            }
            candidate_id = _action_candidate_id(row, candidates, acquisition)
            if candidate_id:
                failure_row["candidate_id"] = candidate_id
            failures.append(failure_row)
    _save_history(path, history)
    action_key = json.dumps(
        {
            "actions": [_key(row) for row in actions],
            "results": outputs,
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return (
        "repeat_failure_limit" if terminal_repeat else "continue",
        before != _signature(acquisition),
        action_key,
        failures,
        _attempted_ids(actions, candidates),
    )


def _prompt(stage):
    if stage not in _STAGE_TOOLS:
        raise StageScopeError(f"unsupported Curator stage: {stage}")
    path = (_STAGE_ROOT / f"{stage}.md").resolve()
    if path.parent != _STAGE_ROOT.resolve() or not path.is_file():
        raise StageScopeError(f"missing prompt for {stage}")
    return path.read_text(encoding="utf-8").strip()


def _tool_name(row):
    function = row.get("function") if isinstance(row, Mapping) else None
    return str(function.get("name") or "") if isinstance(function, Mapping) else ""


def _sessions_root(acquisition, agent):
    import hashlib
    import re

    root = getattr(acquisition, "state_root", None)
    root = Path(root or (Path(getattr(acquisition, "root", ".")) / "acquisition"))
    task_scope = str(getattr(acquisition, "task_scope", "") or "")
    if not task_scope:
        scope = getattr(getattr(agent, "request", None), "scope", None)
        task_scope = str(getattr(scope, "article_id", "") or "")
    if not task_scope:
        task_scope = root.parent.name
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", task_scope).strip("-")[:64] or "task"
    suffix = hashlib.sha256(task_scope.encode("utf-8")).hexdigest()[:12]
    return root / "stage_sessions" / f"{safe}-{suffix}"


def _load_history(path):
    if not path.is_file():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StageScopeError(f"cannot load {path.name} stage session") from exc
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise StageScopeError(f"invalid {path.name} stage session")
    return [dict(row) for row in rows if row.get("role") in {"user", "assistant", "tool"}]


def _save_history(path, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _candidate_articles(acquisition):
    output = {}
    for name in ("_candidate_articles", "_articles"):
        values = getattr(acquisition, name, {})
        values = values.values() if isinstance(values, Mapping) else values
        for row in values or ():
            if isinstance(row, Mapping):
                identifier = _article_id(row)
                if identifier:
                    output[identifier] = {**output.get(identifier, {}), **dict(row)}
    return list(output.values())


def _candidate_ids(acquisition):
    return sorted(
        {_article_id(row) for row in _candidate_articles(acquisition) if _article_id(row)}
    )


def _article_id(row):
    for key, prefix in (
        ("article_id", None),
        ("stable_id", None),
        ("pmid", "PMID:"),
        ("pmcid", "PMCID:"),
        ("doi", "DOI:"),
    ):
        value = row.get(key)
        if value:
            text = str(value).strip()
            return prefix + text if prefix and not text.upper().startswith(prefix) else text
    return ""


def _project_article(row, *, include_candidate_key=False):
    keys = (
        "article_id",
        "stable_id",
        "pmid",
        "pmcid",
        "doi",
        "title",
        "authors",
        "journal",
        "published",
        "source",
        "url",
        "fulltext_links",
    )
    projected = {key: row[key] for key in keys if row.get(key) not in (None, "", [], {})}
    if include_candidate_key:
        projected["candidate_key"] = _article_id(row)
    return projected


def _project_assets(acquisition, agent=None):
    output = []
    failed_asset_ids = _recommendation_failed_asset_ids(agent)
    assets = [row for row in getattr(acquisition, "assets", ()) or () if isinstance(row, Mapping)]
    candidates = _candidate_articles(acquisition)
    contract = getattr(acquisition, "task_contract", None) or getattr(agent, "task_contract", None)
    for row in assets:
        asset_id = str(row.get("asset_id") or "")
        candidate = candidate_for_asset(row, candidates)
        verified = (
            verified_main_body_asset(
                row,
                assets,
                contract,
                run_root=_agent_run_root(acquisition, agent),
                candidate=candidate,
            )
            if contract is not None and (not candidates or candidate is not None)
            else None
        )
        if asset_id in failed_asset_ids and verified is None:
            continue
        locator = row.get("locator") if isinstance(row.get("locator"), Mapping) else {}
        original = (
            row.get("original_article") if isinstance(row.get("original_article"), Mapping) else {}
        )
        output.append(
            {
                "asset_id": row.get("asset_id"),
                "source_format": row.get("source_format"),
                "status": row.get("status"),
                "claimed_fulltext": bool(row.get("claimed_fulltext")),
                "article_id": _article_id(original) or locator.get("original_article_id"),
                "requested_url": locator.get("source_url"),
                "final_url": locator.get("final_url"),
            }
        )
    return output


def _signature(acquisition):
    return (
        tuple(_candidate_ids(acquisition)),
        tuple(
            (
                row.get("asset_id"),
                row.get("status"),
                row.get("bytes"),
                bool(row.get("claimed_fulltext")),
            )
            for row in getattr(acquisition, "assets", ()) or ()
            if isinstance(row, Mapping)
        ),
        tuple(
            (row.get("unit_id"), row.get("asset_id"))
            for row in getattr(acquisition, "units", ()) or ()
            if isinstance(row, Mapping)
        ),
        repr(getattr(acquisition, "_browser_observation", None)),
        repr(getattr(acquisition, "_browser_article", None)),
        str(getattr(acquisition, "_inventory_file", None)),
    )


def _agent_run_root(acquisition, agent):
    return (
        getattr(agent, "run_root", None)
        or getattr(agent, "root", None)
        or getattr(acquisition, "root", None)
    )


def _verified_body_views(acquisition, agent):
    contract = getattr(acquisition, "task_contract", None) or getattr(agent, "task_contract", None)
    if contract is None:
        return []
    assets = [row for row in getattr(acquisition, "assets", ()) or () if isinstance(row, Mapping)]
    candidates = _candidate_articles(acquisition)
    output = []
    for asset in assets:
        candidate = candidate_for_asset(asset, candidates)
        if candidates and candidate is None:
            continue
        verified = verified_main_body_asset(
            asset,
            assets,
            contract,
            run_root=_agent_run_root(acquisition, agent),
            candidate=candidate,
        )
        if verified is None:
            continue
        original = asset.get("original_article")
        original = original if isinstance(original, Mapping) else {}
        article_id = _article_id(candidate or original)
        if not article_id:
            continue
        output.append(
            {
                "asset_id": str(asset.get("asset_id") or ""),
                "article_id": article_id,
                "path": verified["path"],
                "content_kind": verified["content_kind"],
            }
        )
    return output


def _verified_body_candidate_ids(acquisition, agent):
    return {
        row["article_id"]
        for row in _verified_body_views(acquisition, agent)
        if row.get("article_id")
    }


def _has_materialized_units(acquisition, asset_ids):
    wanted = {str(value) for value in asset_ids if str(value)}
    if not wanted:
        return False
    materialized = {
        str(row.get("asset_id") or "").split("::", 1)[0]
        for row in getattr(acquisition, "units", ()) or ()
        if isinstance(row, Mapping) and row.get("asset_id")
    }
    return wanted.issubset(materialized)


def _current_materialization_unresolved(acquisition, verified_bodies):
    result = getattr(acquisition, "_sources_result", None)
    rows = result.get("unresolved") if isinstance(result, Mapping) else None
    verified_asset_ids = {
        str(row.get("asset_id") or "") for row in verified_bodies if row.get("asset_id")
    }
    output = []
    for row in rows or ():
        if not isinstance(row, Mapping):
            continue
        if (
            row.get("code") == "main_body_role_unverified"
            and str(row.get("asset_id") or "") in verified_asset_ids
        ):
            continue
        output.append(dict(row))
    return output


def _clear_superseded_source_failures(unresolved, verified_article_ids):
    resolved = {str(value) for value in verified_article_ids if str(value)}
    return [
        dict(row)
        for row in unresolved
        if not (
            isinstance(row, Mapping)
            and row.get("source_failure") is True
            and str(row.get("candidate_id") or "") in resolved
        )
    ]


def _body_assets(acquisition, agent):
    contract = getattr(acquisition, "task_contract", None) or getattr(agent, "task_contract", None)
    if contract is None:
        return []
    assets = [row for row in getattr(acquisition, "assets", ()) or () if isinstance(row, Mapping)]
    candidates = _candidate_articles(acquisition)
    failed_asset_ids = _recommendation_failed_asset_ids(agent)
    output = []
    for row in assets:
        asset_id = str(row.get("asset_id") or "")
        candidate = candidate_for_asset(row, candidates)
        verified = None
        if not candidates or candidate is not None:
            verified = verified_main_body_asset(
                row,
                assets,
                contract,
                run_root=_agent_run_root(acquisition, agent),
                candidate=candidate,
            )
        if (asset_id in failed_asset_ids and verified is None) or not row.get("claimed_fulltext"):
            continue
        content_kind = validated_main_body_content_kind(row)
        if content_kind is None or not contract.permits_materialization(row, assets):
            continue
        fmt = {
            "article_pdf": "pdf",
            "fulltext_html": "html",
            "fulltext_xml": "xml",
        }[content_kind]
        locator = row.get("locator") if isinstance(row.get("locator"), Mapping) else {}
        original = (
            row.get("original_article") if isinstance(row.get("original_article"), Mapping) else {}
        )
        output.append(
            {
                "asset_id": row.get("asset_id"),
                "path": verified["path"]
                if verified
                else row.get("source_path") or locator.get("source_path"),
                "source_format": fmt,
                "content_kind": content_kind,
                "status": row.get("status"),
                "article_id": _article_id(original) or locator.get("original_article_id"),
                "article": _project_article(original),
                "url": locator.get("source_url") or row.get("source_url"),
            }
        )
    return output


def _materialize_if_needed(acquisition, agent):
    if not _body_assets(acquisition, agent):
        return
    previous = getattr(acquisition, "_sources_result", None)
    if isinstance(previous, Mapping) and previous.get("status") == "complete":
        return
    if isinstance(previous, Mapping) and previous.get("status") == "partial":
        verified = _verified_body_views(acquisition, agent)
        if not verified or _has_materialized_units(
            acquisition, {row.get("asset_id") for row in verified}
        ):
            return
    dispatch_stage_tool(acquisition, "download", "inventory_article", {"expand_archives": True})
    dispatch_stage_tool(acquisition, "download", "run_sources", {})
    acquisition.restore(agent)


def _selected_article_ids(agent):
    state = getattr(agent, "state", None)
    if isinstance(state, Mapping):
        selected = state.get("selected_article_ids")
    else:
        selected = getattr(state, "selected_article_ids", None)
    if isinstance(selected, str):
        selected = [selected]
    try:
        rows = list(selected or ())
    except TypeError:
        rows = [selected] if selected else []
    return tuple(dict.fromkeys(str(value).strip() for value in rows if str(value).strip()))


def _recommendation_failed_asset_ids(agent):
    state = getattr(agent, "state", None)
    if not isinstance(state, Mapping):
        return frozenset()
    values = state.get("recommendation_failed_asset_ids") or ()
    if isinstance(values, str):
        values = [values]
    try:
        return frozenset(str(value).strip() for value in values if str(value).strip())
    except TypeError:
        return frozenset()


def _failed_main_body_recovery(agent):
    state = getattr(agent, "state", None)
    if not isinstance(state, Mapping):
        return None
    failed_asset_ids = sorted(_recommendation_failed_asset_ids(agent))
    bindings = state.get("recommendation_failed_source_bindings") or ()
    if isinstance(bindings, Mapping):
        bindings = [bindings]
    projected_bindings = []
    for binding in bindings:
        if not isinstance(binding, Mapping):
            continue
        projected_bindings.append(
            {
                key: binding[key]
                for key in ("article_id", "asset_id", "path", "sha256", "size")
                if binding.get(key) not in (None, "")
            }
        )
    raw_retry = state.get("recommendation_body_retry")
    retry = None
    if isinstance(raw_retry, Mapping):
        retry = {
            key: raw_retry[key]
            for key in (
                "article_id",
                "error_type",
                "error",
                "source_path",
                "asset_id",
                "source_format",
            )
            if raw_retry.get(key) not in (None, "")
        }
    if not (failed_asset_ids or projected_bindings or retry):
        return None
    return {
        "failed_asset_ids": failed_asset_ids,
        "failed_source_bindings": projected_bindings,
        "previous_body_read_failure": retry,
    }


def _main_body_unavailable_handoff(acquisition, unresolved, turns, *, reason=None):
    checker = getattr(acquisition, "check_article_outcome", None)
    candidates = _candidate_articles(acquisition)
    checks = (
        [checker(article, outcome="unavailable") for article in candidates]
        if callable(checker)
        else []
    )
    pending = not checks or any(not check.get("allowed") for check in checks)
    blocked = any(check.get("state") == "blocked" for check in checks)
    code = (
        "acquisition_route_pending"
        if pending
        else "browser_access_blocked"
        if blocked
        else "main_body_unavailable"
    )
    message = reason or (
        "Acquisition stopped before required route evidence was complete."
        if pending
        else "Browser access requires a repaired dependency or user authentication."
        if blocked
        else "Observed main-body routes were attempted without obtaining a validated body."
    )
    rows = [
        *unresolved,
        {"stage": "download", "code": code, "message": message, "route_checks": checks},
    ]
    return StageHandoff(
        "partial" if pending or blocked else "failed",
        "download",
        _candidate_ids(acquisition),
        [],
        _unique(rows),
        "download" if pending or blocked else None,
        turns,
    )


def _initial_candidates(query):
    output = []
    for match in _DOI_RE.finditer(query):
        doi = match.group(0).rstrip(".,;:)]}")
        output.append(
            {
                "article_id": "DOI:" + doi,
                "doi": doi,
                "url": "https://doi.org/" + doi,
                "fulltext_links": ["https://doi.org/" + doi],
                "source": "user_input",
            }
        )
    for match in _PMID_RE.finditer(query):
        pmid = match.group(1)
        url = f"https://europepmc.org/article/MED/{pmid}"
        output.append(
            {
                "article_id": "PMID:" + pmid,
                "pmid": pmid,
                "url": url,
                "fulltext_links": [url],
                "source": "user_input",
            }
        )
    for match in _PMCID_RE.finditer(query):
        pmcid = match.group(1).upper()
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
        output.append(
            {
                "article_id": "PMCID:" + pmcid,
                "pmcid": pmcid,
                "url": url,
                "fulltext_links": [url],
                "source": "user_input",
            }
        )
    for raw in re.findall(r"https?://[^\s<>\"']+", query):
        url = raw.rstrip(".,;:)]}")
        if urlsplit(url).netloc and not any(url == row.get("url") for row in output):
            output.append(
                {
                    "article_id": "URL:" + url,
                    "url": url,
                    "fulltext_links": [url],
                    "source": "user_input",
                }
            )
    unique = {}
    for row in output:
        unique.setdefault(_article_id(row), row)
    return list(unique.values())


def _invalid_native_tool_calls(actions):
    """Return JSON syntax errors from native tool-call argument strings only."""
    if not actions or not all(
        isinstance(action, Mapping) and isinstance(action.get("function"), Mapping)
        for action in actions
    ):
        return []
    invalid = []
    for index, action in enumerate(actions):
        function = action["function"]
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            continue
        try:
            json.loads(arguments)
        except json.JSONDecodeError as exc:
            invalid.append(
                {
                    "index": index,
                    "id": str(
                        action.get("id") or action.get("tool_call_id") or f"stage-call-{index + 1}"
                    ),
                    "name": str(function.get("name") or ""),
                    "arguments": arguments,
                    "error": exc,
                }
            )
    return invalid


def _raw_native_call(action, index):
    function = action.get("function") or {}
    arguments = function.get("arguments", "{}")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return {
        "id": str(action.get("id") or action.get("tool_call_id") or f"stage-call-{index + 1}"),
        "type": "function",
        "function": {
            "name": str(function.get("name") or ""),
            "arguments": arguments,
        },
    }


def _has_invalid_argument_repair(history):
    for row in history:
        if not isinstance(row, Mapping) or row.get("role") != "tool":
            continue
        try:
            output = json.loads(str(row.get("content") or "{}"))
        except (TypeError, json.JSONDecodeError):
            continue
        stage_scope = output.get("stage_scope") if isinstance(output, Mapping) else None
        if isinstance(stage_scope, Mapping) and stage_scope.get("invalid_argument_repair_offered"):
            return True
    return False


def _record_invalid_native_tool_calls(*, path, history, result, invalid_calls, allowed_tools):
    raw_actions = list(result.actions or [])
    repair_already_offered = _has_invalid_argument_repair(history)
    out_of_scope = [row for row in invalid_calls if row["name"] not in allowed_tools]
    single_repairable = (
        len(raw_actions) == 1
        and len(invalid_calls) == 1
        and not out_of_scope
        and not repair_already_offered
    )
    calls = [_raw_native_call(row, index) for index, row in enumerate(raw_actions)]
    history.append({"role": "assistant", "content": None, "tool_calls": calls})
    errors_by_index = {row["index"]: row for row in invalid_calls}
    failures = []
    for index, call in enumerate(calls):
        invalid = errors_by_index.get(index)
        if invalid is None:
            output = {
                "ok": False,
                "status": "not_executed",
                "error": {
                    "code": "invalid_tool_call_batch",
                    "message": "No tool in this native response was executed because another tool call had invalid JSON arguments.",
                },
                "stage_scope": {"native_tool_arguments_not_executed": True},
            }
        else:
            exc = invalid["error"]
            message = (
                f"Native tool arguments for {invalid['name'] or 'unnamed tool'} are invalid JSON "
                f"at line {exc.lineno}, column {exc.colno}: {exc.msg}. No tool was executed."
            )
            if single_repairable:
                message += (
                    " Retry once with a syntactically valid minimal native call. In the fixed "
                    "candidate scope, pass candidate_key and omit original_article metadata."
                )
            elif repair_already_offered:
                message += " The one syntax-repair attempt was already used; preserve this technical failure."
            else:
                message += " Multiple or out-of-scope calls cannot be repaired as one native call."
            output = {
                "ok": False,
                "status": "invalid_arguments",
                "error": {
                    "type": "JSONDecodeError",
                    "code": "invalid_tool_arguments_json",
                    "message": message,
                },
                "stage_scope": {
                    "invalid_argument_repair_offered": single_repairable,
                    "native_tool_arguments_not_executed": True,
                },
            }
            failures.append(
                {
                    "stage": "download",
                    "code": "tool_out_of_scope" if out_of_scope else "invalid_tool_arguments_json",
                    "message": message,
                }
            )
        history.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["function"]["name"],
                "content": json.dumps(output, ensure_ascii=False),
            }
        )
    _save_history(path, history)
    if out_of_scope:
        return "scope_violation", False, None, failures, set()
    if single_repairable:
        return "continue", False, None, [], set()
    return "tool_arguments_invalid_json", False, None, failures, set()


def _normalize_action(action, index):
    if not isinstance(action, Mapping):
        raise StageScopeError("model tool action must be an object")
    function = action.get("function")
    if isinstance(function, Mapping):
        name, args = str(function.get("name") or ""), function.get("arguments") or {}
    else:
        name = str(action.get("tool_name") or action.get("tool") or "")
        args = action.get("arguments") or action.get("args") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError as exc:
            raise StageScopeError("tool arguments are invalid JSON") from exc
    if not isinstance(args, Mapping):
        raise StageScopeError("tool arguments must be an object")
    return {
        "id": str(action.get("id") or action.get("tool_call_id") or f"stage-call-{index + 1}"),
        "name": name,
        "args": dict(args),
    }


def _is_tool_payload(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return False
    return isinstance(value, Mapping) and (
        value.get("action") == "tool" or bool(value.get("tool_calls")) or value.get("tool_name")
    )


def _native_call(action):
    return {
        "id": action["id"],
        "type": "function",
        "function": {
            "name": action["name"],
            "arguments": json.dumps(action["args"], ensure_ascii=False),
        },
    }


def _key(action):
    return action["name"], json.dumps(
        action["args"], sort_keys=True, ensure_ascii=False, default=str
    )


def _canonical_source_url(value, *, collapse_pmc_report=False):
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        parsed = urlsplit(text)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return ""
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ""

    path = parsed.path or "/"
    if host in {"www.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov"}:
        match = re.match(r"(?i)^/(?:pmc/)?articles/(PMC\d+)(/.*)?$", path)
        if match:
            host = "pmc.ncbi.nlm.nih.gov"
            suffix = match.group(2) or "/"
            path = "/articles/" + match.group(1).upper() + suffix
            path = path.rstrip("/") or "/"

    pmc_landing_page = (
        host == "pmc.ncbi.nlm.nih.gov" and re.fullmatch(r"(?i)/articles/PMC\d+/?", path) is not None
    )
    ignored = {
        "tool",
        "fbclid",
        "gclid",
        "dclid",
        "yclid",
        "mc_cid",
        "mc_eid",
        "ref",
        "ref_src",
        "tracking",
    }
    query = []
    for key, item in parse_qsl(parsed.query, keep_blank_values=True):
        lower_key, lower_value = key.lower(), item.lower()
        if lower_key in ignored or lower_key.startswith("utm_"):
            continue
        if lower_key == "format" and lower_value == "xml" and path.lower().endswith("/fulltextxml"):
            continue
        if lower_key == "report" and collapse_pmc_report and pmc_landing_page:
            continue
        query.append((key, item))
    query.sort(key=lambda pair: (pair[0].lower(), pair[1]))

    netloc = host
    if (
        port
        and not (parsed.scheme.lower() == "http" and port == 80)
        and not (parsed.scheme.lower() == "https" and port == 443)
    ):
        netloc = f"{host}:{port}"
    return parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=netloc,
        path=path,
        query=urlencode(query, doseq=True),
        fragment="",
    ).geturl()


def _repeat_article_id(row):
    if not isinstance(row, Mapping):
        return ""
    return _article_id(row).strip().casefold()


def _candidate_for_source_url(url, candidates, *, collapse_pmc_report=False):
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        links = [candidate.get("url"), *(candidate.get("fulltext_links") or ())]
        if any(
            _canonical_source_url(link, collapse_pmc_report=collapse_pmc_report) == url
            for link in links
        ):
            return _repeat_article_id(candidate)
    return ""


def _tool_events(history):
    calls = {}
    for row in history:
        if row.get("role") == "assistant":
            for call in row.get("tool_calls") or ():
                if not isinstance(call, Mapping):
                    continue
                function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
                args = function.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                calls[str(call.get("id") or "")] = {
                    "name": str(function.get("name") or ""),
                    "args": dict(args) if isinstance(args, Mapping) else {},
                }
        elif row.get("role") == "tool":
            output = _tool_content(row)
            stage_scope = output.get("stage_scope") if isinstance(output, Mapping) else None
            if isinstance(stage_scope, Mapping) and stage_scope.get(
                "native_tool_arguments_not_executed"
            ):
                continue
            action = calls.get(str(row.get("tool_call_id") or ""), {})
            yield (
                str(row.get("name") or action.get("name") or ""),
                dict(action.get("args") or {}),
                output,
                row,
            )


def _tool_content(row):
    content = row.get("content")
    if isinstance(content, Mapping):
        return dict(content)
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except ValueError:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _advance_browser_context(context, name, args, output, candidates):
    if name not in {
        "browser_open",
        "browser_inspect",
        "browser_follow",
        "browser_scroll",
        "browser_expand",
    }:
        return context
    observation = output.get("observation")
    observation = observation if isinstance(observation, Mapping) else {}
    if name == "browser_open":
        observed = (
            observation.get("final_url") or observation.get("requested_url") or args.get("url")
        )
        context["url"] = _canonical_source_url(observed)
        context["article"] = _candidate_for_source_url(
            context["url"], candidates
        ) or _repeat_article_id(args.get("original_article") or args.get("article"))
    else:
        observed = _canonical_source_url(
            observation.get("final_url") or observation.get("requested_url") or args.get("url")
        )
        if observed:
            context["url"] = observed
        context["article"] = (
            _candidate_for_source_url(context.get("url", ""), candidates)
            or _repeat_article_id(args.get("original_article") or args.get("article"))
            or context.get("article", "")
        )
    meta = output.get("stage_scope") if isinstance(output.get("stage_scope"), Mapping) else {}
    status = observation.get("status") or (
        None if meta.get("repeat_blocked") else output.get("status")
    )
    if status:
        context["status"] = str(status).upper()
    return context


def _browser_context(history, candidates, acquisition=None):
    context = {"url": "", "article": "", "status": ""}
    for name, args, output, _row in _tool_events(history):
        _advance_browser_context(context, name, args, output, candidates)
    if not context["url"] and acquisition is not None:
        observation = getattr(acquisition, "_browser_observation", None)
        if hasattr(observation, "to_dict"):
            observation = observation.to_dict()
        if isinstance(observation, Mapping):
            context["url"] = _canonical_source_url(
                observation.get("final_url") or observation.get("requested_url")
            )
            context["status"] = str(observation.get("status") or "").upper()
        context["article"] = context["article"] or _repeat_article_id(
            getattr(acquisition, "_browser_article", None)
        )
    return context


def _source_repeat_key(action, candidates, browser_context, *, collapse_pmc_report=False):
    name = action.get("name")
    if name not in _SOURCE_REPEAT_TOOLS:
        return None
    args = action.get("args") if isinstance(action.get("args"), Mapping) else {}
    url = browser_context.get("url") if name == "browser_inspect" else args.get("url")
    url = _canonical_source_url(url, collapse_pmc_report=collapse_pmc_report)
    if not url:
        return None
    article = _candidate_for_source_url(url, candidates, collapse_pmc_report=collapse_pmc_report)
    if not article:
        article = _repeat_article_id(args.get("original_article") or args.get("article"))
    if not article and name == "browser_inspect":
        article = str(browser_context.get("article") or "")
    return name, article or "url:" + url, url


def _repeat_key_text(key):
    return json.dumps(list(key) if key else [], ensure_ascii=False, separators=(",", ":"))


def _observation_status(output):
    observation = output.get("observation")
    if isinstance(observation, Mapping) and observation.get("status"):
        return str(observation["status"]).upper()
    return str(output.get("status") or "").upper()


def _source_feedback_failure(name, output):
    if not isinstance(output, Mapping):
        return None
    status = str(output.get("status") or "").lower()
    if output.get("ok") is False or status in {"error", "failed"}:
        prior = (
            output.get("prior_failure") if isinstance(output.get("prior_failure"), Mapping) else {}
        )
        error = output.get("error") if isinstance(output.get("error"), Mapping) else {}
        code = str(prior.get("code") or error.get("code") or error.get("type") or "tool_error")
        message = str(
            prior.get("message")
            or error.get("message")
            or output.get("message")
            or "Acquisition tool failed"
        )
        message_lc = message.lower()
        cdp_unavailable = name in {"browser_open", "browser_inspect"} and (
            error.get("type") == "CdpClientError"
            or "could not connect to chrome cdp" in message_lc
            or "cdp client is not connected" in message_lc
            or bool(prior.get("cdp_unavailable"))
        )
        return {"code": code, "message": message, "cdp_unavailable": cdp_unavailable}
    restricted = _observation_status(output)
    if name in {"browser_open", "browser_inspect"} and restricted in _BROWSER_RESTRICTED_STATUSES:
        return {
            "code": "browser_" + restricted.lower(),
            "message": f"Browser source is {restricted.lower().replace('_', ' ')}; no new article body was observed.",
            "cdp_unavailable": False,
        }
    return None


def _cdp_endpoint_available(acquisition):
    """Verify CDP protocol readiness after a connection error, not just a listening port."""
    try:
        parsed = urlsplit(str(getattr(acquisition, "cdp_url", "") or ""))
        host = (parsed.hostname or "").lower()
        if host not in {"127.0.0.1", "localhost", "::1"}:
            return False
        from pipeline.curator_agent.browser_probe import probe_cdp_endpoint

        return bool(probe_cdp_endpoint(parsed.geturl(), timeout_seconds=0.5).get("available"))
    except (OSError, ValueError):
        return False


def _is_challenge_failure(output):
    if _observation_status(output) == "CHALLENGE":
        return True
    failure = _source_feedback_failure("browser_open", output)
    return bool(failure and failure.get("code") == "browser_challenge")


def _prior_source_state(history, candidates, acquisition, action):
    events = list(_tool_events(history))
    browser_context = {"url": "", "article": "", "status": ""}
    if not events:
        browser_context = _browser_context(history, candidates, acquisition)
    latest_failure = None
    blocked_before = False
    retry_used = False

    for name, args, output, row in events:
        challenge = _is_challenge_failure(output)
        collapse_report = challenge or browser_context.get("status") == "CHALLENGE"
        event_key = _source_repeat_key(
            {"name": name, "args": args},
            candidates,
            browser_context,
            collapse_pmc_report=challenge,
        )
        current_key = _source_repeat_key(
            action,
            candidates,
            browser_context,
            collapse_pmc_report=collapse_report,
        )
        meta = output.get("stage_scope") if isinstance(output.get("stage_scope"), Mapping) else {}
        if event_key is not None and event_key == current_key:
            latest_failure = _source_feedback_failure(name, output)
            if latest_failure is None:
                blocked_before = False
                retry_used = False
            else:
                if meta.get("repeat_blocked") and meta.get("repeat_key") == _repeat_key_text(
                    current_key
                ):
                    blocked_before = True
                if meta.get("cdp_recovery_retry") and meta.get("repeat_key") == _repeat_key_text(
                    current_key
                ):
                    retry_used = True
        _advance_browser_context(browser_context, name, args, output, candidates)

    current_key = _source_repeat_key(
        action,
        candidates,
        browser_context,
        collapse_pmc_report=browser_context.get("status") == "CHALLENGE",
    )
    return current_key, latest_failure, blocked_before, retry_used


def _blocked_repeat_output(name, prior_failure, *, key, terminal):
    original_code = str(prior_failure.get("code") or "tool_error")
    original_message = str(prior_failure.get("message") or "Acquisition tool failed")
    if terminal:
        message = (
            f"Repeated {name} attempt has no new source or dependency change. "
            f"Prior failure remains {original_code}: {original_message}"
        )
        code = "repeated_acquisition_failure"
    else:
        message = (
            f"This article/source/method already failed ({original_code}: {original_message}). "
            "Choose a different source or acquisition method, or end acquisition for this article."
        )
        code = "prior_acquisition_failure"
    return {
        "ok": False,
        "status": "error",
        "tool": name,
        "error": {"code": code, "message": message},
        "prior_failure": {
            "code": original_code,
            "message": original_message,
            "cdp_unavailable": bool(prior_failure.get("cdp_unavailable")),
        },
        "stage_scope": {
            "repeat_key": _repeat_key_text(key),
            "repeat_blocked": True,
            "terminal": terminal,
        },
    }


def _repeat_without_progress(seen: set[str], action_result_key: str | None, progress: bool):
    if progress or not action_result_key:
        if progress:
            seen.clear()
        return False
    if action_result_key in seen:
        return True
    seen.add(action_result_key)
    return False


def _action_candidate_id(action, candidates, acquisition):
    args = action.get("args") if isinstance(action, Mapping) else {}
    args = args if isinstance(args, Mapping) else {}
    candidates = [row for row in candidates or () if isinstance(row, Mapping)]
    candidate_ids = {_article_id(row): row for row in candidates if _article_id(row)}

    for key in ("candidate_key", "article_id", "original_article_id"):
        value = str(args.get(key) or "").strip()
        if value in candidate_ids:
            return value
    original = args.get("original_article") or args.get("article")
    if isinstance(original, Mapping):
        match = candidate_for_asset({"original_article": original}, candidates)
        if isinstance(match, Mapping):
            return _article_id(match)
    url = str(args.get("url") or "").strip()
    if url:
        try:
            target = _canonical_source_url(url)
            matches = []
            for candidate in candidates:
                links = [candidate.get("url"), *(candidate.get("fulltext_links") or ())]
                if any(_canonical_source_url(link) == target for link in links if link):
                    matches.append(_article_id(candidate))
            matches = list(dict.fromkeys(value for value in matches if value))
            if len(matches) == 1:
                return matches[0]
        except (TypeError, ValueError):
            pass
    browser_article = getattr(acquisition, "_browser_article", None)
    if isinstance(browser_article, Mapping):
        match = candidate_for_asset({"original_article": browser_article}, candidates)
        if isinstance(match, Mapping):
            return _article_id(match)
    return _article_id(candidates[0]) if len(candidates) == 1 else ""


def _attempted_ids(actions, candidates):
    ids, by_url = set(), {}
    candidate_ids = {_article_id(row) for row in candidates if _article_id(row)}
    for candidate in candidates:
        identifier = _article_id(candidate)
        for url in [candidate.get("url"), *(candidate.get("fulltext_links") or ())]:
            if identifier and url:
                by_url[str(url)] = identifier
    for action in actions:
        args = action["args"]
        original = args.get("original_article") or args.get("article")
        identifier = _article_id(original) if isinstance(original, Mapping) else ""
        identifier = identifier or str(args.get("article_id") or args.get("candidate_key") or "")
        if identifier in candidate_ids:
            ids.add(identifier)
        url = str(args.get("url") or "")
        if url in by_url:
            ids.add(by_url[url])
        if not identifier and not url and len(candidates) == 1:
            ids.add(_article_id(candidates[0]))
    return ids


def _unique(items):
    result, seen = [], set()
    for row in items:
        key = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
        if key not in seen:
            result.append(dict(row))
            seen.add(key)
    return result


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)

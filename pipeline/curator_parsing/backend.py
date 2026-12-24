"""Model messages and bounded calls for the article agent."""

from __future__ import annotations
import base64
from contextlib import contextmanager
import io
import json
import math
import mimetypes
import os
import time
import datetime as dt
from urllib.parse import urlsplit
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from .contracts import Budget, ModelRequest, ModelResult

try:
    import fcntl
except ImportError:  # pragma: no cover - the supported runtime is POSIX
    fcntl = None


@dataclass
class ModelRole:
    client: Any
    image_input: bool
    tool_mode: str = "explicit_json_actions"
    structured_output_mode: str = "json_object"
    options: dict[str, Any] = field(default_factory=dict)
    temperature_mode: str = "zero"


class BudgetExhausted(RuntimeError):
    pass


def _atomic_json_write(path: Path, value: Mapping[str, Any]) -> None:
    """Persist a small runtime receipt without exposing model credentials."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temporary.replace(path)


@contextmanager
def _exclusive_file_lock(path: Path):
    """Lock a shared ledger across backend processes on the same host."""
    if fcntl is None:  # pragma: no cover - retained for importability on Windows
        raise RuntimeError("shared budget ledger requires POSIX file locking")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class BudgetLedger:
    """Optional host-wide physical-request reservation ledger.

    Reservations are never released. A transport failure therefore consumes
    the same request slot as a successful response, and a restarted process
    cannot reset the ceiling by supplying a larger local ``Budget``.
    """

    schema_version = "curator-budget-ledger-v1"

    def __init__(
        self,
        path: str | Path,
        *,
        max_requests: int,
        task_id: str = "",
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        if int(max_requests) <= 0:
            raise ValueError("shared budget max_requests must be positive")
        self.task_id = str(task_id or "")
        self._ensure(int(max_requests))

    def _read(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load shared budget ledger: {self.path}") from exc
        if not isinstance(payload, dict) or payload.get("schema_version") != self.schema_version:
            raise ValueError(f"invalid shared budget ledger: {self.path}")
        return payload

    def _ensure(self, requested_limit: int) -> None:
        with _exclusive_file_lock(self.lock_path):
            payload = self._read()
            if not payload:
                payload = {
                    "schema_version": self.schema_version,
                    "max_requests": requested_limit,
                    "reserved_requests": 0,
                    "reservations": [],
                }
                _atomic_json_write(self.path, payload)
                return
            existing_limit = int(payload.get("max_requests", 0))
            if existing_limit <= 0:
                raise ValueError(f"invalid shared budget ledger limit: {self.path}")
            if existing_limit != requested_limit:
                raise ValueError(
                    "shared budget ledger max_requests differs from the requested limit: "
                    f"existing={existing_limit}, requested={requested_limit}"
                )
            # Keep the reservation count durable across restarts; it is never
            # reduced or reconstructed from the local call journal.
            payload.setdefault("reservations", [])
            payload.setdefault("reserved_requests", len(payload["reservations"]))
            if int(payload["reserved_requests"]) < len(payload["reservations"]):
                payload["reserved_requests"] = len(payload["reservations"])
            _atomic_json_write(self.path, payload)

    @property
    def max_requests(self) -> int:
        return int(self._read().get("max_requests", 0))

    @property
    def reserved_requests(self) -> int:
        return int(self._read().get("reserved_requests", 0))

    def reserve(self, *, call_id: str, role: str, model: str, task_id: str = "") -> dict[str, Any]:
        """Atomically reserve one physical request before transport begins."""
        with _exclusive_file_lock(self.lock_path):
            payload = self._read()
            reserved = int(payload.get("reserved_requests", 0))
            limit = int(payload.get("max_requests", 0))
            if reserved >= limit:
                raise BudgetExhausted("shared model request budget exhausted")
            reservation = {
                "reservation_id": f"reservation-{reserved + 1}",
                "call_id": str(call_id),
                "task_id": str(task_id or self.task_id),
                "role": str(role),
                "model": str(model),
                "status": "reserved",
                "reserved_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            payload.setdefault("reservations", []).append(reservation)
            payload["reserved_requests"] = reserved + 1
            _atomic_json_write(self.path, payload)
            return reservation

    def finish(self, reservation_id: str | None, status: str) -> None:
        """Record an outcome while retaining the reservation permanently."""
        if not reservation_id:
            return
        with _exclusive_file_lock(self.lock_path):
            payload = self._read()
            for item in payload.get("reservations", []):
                if item.get("reservation_id") == reservation_id:
                    item["status"] = str(status)
                    item["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                    break
            _atomic_json_write(self.path, payload)


class SharedRequestThrottle:
    """Reserve globally spaced physical-request starts through a shared JSON state file."""

    schema_version = "curator-shared-request-throttle-v1"

    def __init__(self, path: str | Path, interval_seconds: float) -> None:
        interval = float(interval_seconds)
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("shared request throttle interval must be a positive finite number")
        self.path = Path(path).expanduser().resolve()
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.interval_seconds = interval

    def _read(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load shared request throttle state: {self.path}") from exc
        if not isinstance(payload, dict) or payload.get("schema_version") != self.schema_version:
            raise ValueError(f"invalid shared request throttle state: {self.path}")
        configured_interval = float(payload.get("interval_seconds", 0))
        if not math.isclose(configured_interval, self.interval_seconds, rel_tol=0, abs_tol=1e-9):
            raise ValueError(
                "shared request throttle interval differs from the saved state: "
                f"existing={configured_interval}, configured={self.interval_seconds}"
            )
        return payload

    def wait_turn(self, *, max_wait_seconds: float | None = None) -> float:
        """Claim a globally spaced start slot without holding the lock while sleeping."""
        wait_started = time.monotonic()
        while True:
            with _exclusive_file_lock(self.lock_path):
                state = self._read()
                now = time.time()
                last_started = float(state.get("last_started_at_epoch", 0) or 0)
                allowed_at = max(now, last_started + self.interval_seconds)
                delay = max(0.0, allowed_at - now)
                if delay <= 0:
                    state.update(
                        schema_version=self.schema_version,
                        interval_seconds=self.interval_seconds,
                        last_started_at_epoch=now,
                        start_slot_count=int(state.get("start_slot_count", 0) or 0) + 1,
                    )
                    _atomic_json_write(self.path, state)
                    return max(0.0, time.monotonic() - wait_started)

            elapsed = time.monotonic() - wait_started
            if max_wait_seconds is not None and delay > max_wait_seconds - elapsed:
                raise BudgetExhausted(
                    "shared request throttle wait exceeds remaining article budget"
                )
            time.sleep(delay)


def _request_throttle_settings(
    env: Mapping[str, Any],
    *,
    prefix: str,
) -> tuple[float, Path] | None:
    interval_key = prefix + "_REQUEST_INTERVAL_SECONDS"
    state_key = prefix + "_REQUEST_INTERVAL_STATE"
    raw_interval = env.get(interval_key)
    try:
        interval_seconds = float(str(raw_interval).strip().strip("'\"") if raw_interval else 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must be a non-negative finite number".format(interval_key)) from exc
    if not math.isfinite(interval_seconds) or interval_seconds < 0:
        raise ValueError("{} must be a non-negative finite number".format(interval_key))
    if interval_seconds == 0:
        return None
    raw_state_path = env.get(state_key)
    state_path = str(raw_state_path or "").strip().strip("'\"")
    if not state_path:
        raise ValueError("{} is required when the request interval is enabled".format(state_key))
    return interval_seconds, Path(state_path).expanduser().resolve()


def _provider_origin(api_base: Any) -> tuple[str, str, int | None] | None:
    """Return a credential-free provider origin, ignoring compatible API paths."""
    try:
        parsed = urlsplit(str(api_base or "").strip())
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if not scheme or not host:
        return None
    host = host.lower().rstrip(".")
    if port is None:
        port = 443 if scheme == "https" else 80 if scheme == "http" else None
    return scheme, host, port


def _role_provider_origin(
    env: Mapping[str, Any],
    roles: Mapping[str, ModelRole] | None,
    role_name: str,
) -> tuple[str, str, int | None] | None:
    if roles is not None and role_name in roles:
        role = roles[role_name]
        client = getattr(role, "client", role)
        return _provider_origin(getattr(client, "api_base", ""))

    main_base = (
        env.get("CURATOR_MAIN_API_BASE")
        or env.get("DEEPSEEK_API_BASE")
        or "https://api.deepseek.com"
    )
    if role_name == "planner":
        return _provider_origin(main_base)
    visual_base = (
        env.get("CURATOR_VISUAL_API_BASE") or env.get("CURATOR_COMPLEX_API_BASE") or main_base
    )
    return _provider_origin(visual_base)


def request_throttles_from_environment(
    env: Mapping[str, Any],
    *,
    roles: Mapping[str, ModelRole] | None = None,
) -> dict[str, SharedRequestThrottle]:
    """Apply configured request pacing independently to each provider origin."""
    main_settings = _request_throttle_settings(env, prefix="CURATOR_MAIN")
    visual_settings = _request_throttle_settings(env, prefix="CURATOR_VISUAL")
    has_visual_role = roles is None or "visual_reader" in roles
    main_origin = _role_provider_origin(env, roles, "planner")
    visual_origin = _role_provider_origin(env, roles, "visual_reader") if has_visual_role else None
    same_provider = has_visual_role and main_origin is not None and main_origin == visual_origin

    if same_provider:
        if (
            main_settings
            and visual_settings
            and (
                not math.isclose(main_settings[0], visual_settings[0], rel_tol=0, abs_tol=1e-9)
                or main_settings[1] != visual_settings[1]
            )
        ):
            raise ValueError(
                "main and visual request throttle settings must match for the same provider"
            )
        settings = main_settings or visual_settings
        if settings is None:
            return {}
        shared = SharedRequestThrottle(settings[1], settings[0])
        return {"planner": shared, "visual_reader": shared}

    throttles: dict[str, SharedRequestThrottle] = {}
    if main_settings is not None:
        throttles["planner"] = SharedRequestThrottle(main_settings[1], main_settings[0])
    if has_visual_role and visual_settings is not None:
        if main_settings is not None and main_settings[1] == visual_settings[1]:
            raise ValueError(
                "planner and visual_reader must use independent request state for different providers"
            )
        throttles["visual_reader"] = SharedRequestThrottle(visual_settings[1], visual_settings[0])
    return throttles


class ModelBackend:
    """One role binding and request ledger, shared across an article session."""

    def __init__(
        self,
        roles: Mapping[str, ModelRole],
        *,
        budget: Budget,
        journal_root: Path,
        budget_ledger: str | Path | BudgetLedger | None = None,
        task_id: str | None = None,
        prior_active_seconds: float | None = None,
        extend_request_budget: bool = False,
        clear_run_limits: bool = False,
        request_throttles: Mapping[str, SharedRequestThrottle] | None = None,
    ):
        self.roles = dict(roles)
        self.request_throttles = dict(request_throttles or {})
        unknown_throttles = set(self.request_throttles) - set(self.roles)
        if unknown_throttles:
            raise ValueError(
                "request throttle configured for an unknown role: "
                + ", ".join(sorted(unknown_throttles))
            )
        self.budget = budget
        self.journal_root = Path(journal_root)
        self.journal_root.mkdir(parents=True, exist_ok=True)
        self.calls: list[dict[str, Any]] = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(
                self.journal_root.glob("call-*.json"),
                key=lambda path: int(path.stem.split("-")[-1]),
            )
        ]
        self.task_id = str(task_id or self.journal_root.parent.name)
        self._budget_state_path = self.journal_root / "budget_state.json"
        saved_budget: dict[str, Any] = {}
        if self._budget_state_path.is_file():
            try:
                value = json.loads(self._budget_state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"cannot load backend budget state: {self._budget_state_path}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError("backend budget state must be a JSON object")
            saved_budget = value
        if extend_request_budget and clear_run_limits:
            raise ValueError("request-budget extension and run-limit clearing cannot be combined")
        if clear_run_limits and budget_ledger is not None:
            raise ValueError("saved run limits cannot be cleared with a shared budget ledger")
        if extend_request_budget and budget_ledger is not None:
            raise ValueError("request budget extension is unsupported with a shared budget ledger")
        manifest_path = self.journal_root.parent / "run_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        configuration = manifest.get("configuration")
        configuration = configuration if isinstance(configuration, Mapping) else {}
        saved_limit = self._optional_limit(
            saved_budget.get("max_requests", budget.max_requests), int
        )
        saved_turn_value = (
            saved_budget["max_turns"]
            if "max_turns" in saved_budget
            else configuration.get("max_turns", manifest.get("max_turns", budget.max_turns))
        )
        saved_turn_limit = self._optional_limit(saved_turn_value, int)
        saved_wall_value = (
            saved_budget["wall_seconds"]
            if "wall_seconds" in saved_budget
            else configuration.get(
                "wall_seconds", manifest.get("wall_seconds", budget.wall_seconds)
            )
        )
        saved_wall = self._optional_limit(saved_wall_value, float)
        saved_output_value = (
            saved_budget["max_output_tokens"]
            if "max_output_tokens" in saved_budget
            else configuration.get(
                "max_output_tokens", manifest.get("max_output_tokens", budget.max_output_tokens)
            )
        )
        saved_output_limit = self._optional_limit(saved_output_value, int)
        saved_changes = saved_budget.get("request_budget_changes", [])
        if not isinstance(saved_changes, list):
            raise ValueError("backend budget request_budget_changes must be a JSON array")
        self._request_budget_changes = [
            dict(item) for item in saved_changes if isinstance(item, Mapping)
        ]
        saved_run_changes = saved_budget.get("run_budget_changes", [])
        if not isinstance(saved_run_changes, list):
            raise ValueError("backend budget run_budget_changes must be a JSON array")
        self._run_budget_changes = [
            dict(item) for item in saved_run_changes if isinstance(item, Mapping)
        ]
        if clear_run_limits:
            if not self._budget_state_path.is_file():
                raise ValueError("run-limit clearing requires an existing backend budget state")
            old_limits = {
                "max_requests": saved_limit,
                "max_turns": saved_turn_limit,
                "wall_seconds": saved_wall,
                "max_output_tokens": saved_output_limit,
            }
            new_limits = {
                "max_requests": budget.max_requests,
                "max_turns": budget.max_turns,
                "wall_seconds": budget.wall_seconds,
                "max_output_tokens": budget.max_output_tokens,
            }
            if old_limits == new_limits:
                raise ValueError("run-limit clearing requires at least one saved limit to change")
            self._request_limit = budget.max_requests
            self._turn_limit = budget.max_turns
            self._wall_limit = budget.wall_seconds
            self._output_limit = budget.max_output_tokens
            self._run_budget_changes.append(
                {
                    "old_limits": old_limits,
                    "new_limits": new_limits,
                    "physical_used": len(self.calls),
                    "changed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
            )
        elif extend_request_budget:
            if not self._budget_state_path.is_file():
                raise ValueError(
                    "request budget extension requires an existing backend budget state"
                )
            requested_limit = budget.max_requests
            requested_turn_limit = budget.max_turns
            requested_wall_limit = budget.wall_seconds
            if any(
                self._limit_decreased(new, old)
                for new, old in (
                    (requested_limit, saved_limit),
                    (requested_turn_limit, saved_turn_limit),
                    (requested_wall_limit, saved_wall),
                )
            ):
                raise ValueError(
                    "request budget extension cannot decrease max_requests, "
                    "max_turns, or wall_seconds"
                )
            if (
                requested_limit == saved_limit
                and requested_turn_limit == saved_turn_limit
                and requested_wall_limit == saved_wall
            ):
                raise ValueError(
                    "request budget extension requires max_requests, max_turns, "
                    "or wall_seconds to increase"
                )
            self._request_limit = requested_limit
            self._turn_limit = requested_turn_limit
            self._wall_limit = requested_wall_limit
            self._output_limit = self._lower_limit(budget.max_output_tokens, saved_output_limit)
            self._request_budget_changes.append(
                {
                    "old_limit": saved_limit,
                    "new_limit": self._request_limit,
                    "old_turns": saved_turn_limit,
                    "new_turns": self._turn_limit,
                    "old_wall_seconds": saved_wall,
                    "new_wall_seconds": self._wall_limit,
                    "physical_used": len(self.calls),
                    "changed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
            )
        else:
            self._request_limit = self._lower_limit(budget.max_requests, saved_limit)
            self._turn_limit = self._lower_limit(budget.max_turns, saved_turn_limit)
            self._wall_limit = self._lower_limit(budget.wall_seconds, saved_wall)
            self._output_limit = self._lower_limit(budget.max_output_tokens, saved_output_limit)
        saved_active = float(saved_budget.get("active_elapsed_seconds", 0.0))
        if prior_active_seconds is not None:
            saved_active = max(saved_active, float(prior_active_seconds))
        self._prior_active_seconds = max(saved_active, 0.0)
        self.started = time.monotonic()
        if isinstance(budget_ledger, BudgetLedger):
            self.budget_ledger = budget_ledger
        elif budget_ledger is not None:
            if self._request_limit is None:
                raise ValueError("a shared budget ledger requires an explicit request limit")
            self.budget_ledger = BudgetLedger(
                budget_ledger,
                max_requests=self._request_limit,
                task_id=self.task_id,
            )
        else:
            self.budget_ledger = None
        config = {
            name: {
                "model": role.client.model,
                "api_host": urlsplit(role.client.api_base).hostname,
                "image_input": role.image_input,
                "tool_mode": role.tool_mode,
                "structured_output_mode": role.structured_output_mode,
                "timeout_seconds": role.client.timeout,
                "options": role.options,
            }
            for name, role in self.roles.items()
        }
        (self.journal_root / "resolved_models.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        (self.journal_root / f"resolved_models_from_call_{len(self.calls) + 1}.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        self._persist_budget_state()

    @staticmethod
    def _optional_limit(value, cast):
        return None if value is None else cast(value)

    @staticmethod
    def _lower_limit(requested, saved):
        if requested is None:
            return saved
        if saved is None:
            return requested
        return min(requested, saved)

    @staticmethod
    def _limit_decreased(requested, saved) -> bool:
        return (
            saved is None
            and requested is not None
            or (requested is not None and saved is not None and requested < saved)
        )

    def remaining_seconds(self) -> float:
        if self._wall_limit is None:
            return math.inf
        return self._wall_limit - self.active_elapsed_seconds()

    @property
    def physical_used(self) -> int:
        """Number of physical request journal entries retained for this run."""
        return len(self.calls)

    @property
    def request_budget_changes(self) -> list[dict[str, Any]]:
        """Durable audit history for explicit request-budget extensions."""
        return [dict(item) for item in self._request_budget_changes]

    @property
    def run_budget_changes(self) -> list[dict[str, Any]]:
        """Durable audit history for explicit run-limit clearing."""
        return [dict(item) for item in self._run_budget_changes]

    def active_elapsed_seconds(self) -> float:
        return max(
            self._prior_active_seconds + (time.monotonic() - self.started),
            self._prior_active_seconds,
        )

    def record_active_elapsed(self, elapsed_seconds: float | None = None) -> float:
        """Persist active runtime supplied by the host ArticleAgent.

        ``elapsed_seconds`` excludes time while the process was stopped.  The
        backend keeps the larger value and restarts its local active interval,
        so a resumed process cannot reclaim the old wall-time allowance.
        """
        value = self.active_elapsed_seconds() if elapsed_seconds is None else float(elapsed_seconds)
        value = max(value, self.active_elapsed_seconds())
        self._prior_active_seconds = value
        self.started = time.monotonic()
        self._persist_budget_state(value)
        return value

    def _persist_budget_state(self, active_elapsed: float | None = None) -> None:
        _atomic_json_write(
            self._budget_state_path,
            {
                "schema_version": "curator-budget-state-v1",
                "max_requests": self._request_limit,
                "max_turns": self._turn_limit,
                "wall_seconds": self._wall_limit,
                "max_output_tokens": self._output_limit,
                "physical_used": self.physical_used,
                "request_budget_changes": self.request_budget_changes,
                "run_budget_changes": self.run_budget_changes,
                "active_elapsed_seconds": max(
                    self.active_elapsed_seconds()
                    if active_elapsed is None
                    else float(active_elapsed),
                    0.0,
                ),
            },
        )

    def _reserve_request(
        self, request: ModelRequest, role: ModelRole, call_id: str
    ) -> dict[str, Any] | None:
        if self._request_limit is not None and len(self.calls) >= self._request_limit:
            raise BudgetExhausted("article model budget exhausted")
        if self.budget_ledger is None:
            return None
        return self.budget_ledger.reserve(
            call_id=call_id,
            role=request.role,
            model=role.client.model,
            task_id=self.task_id,
        )

    @staticmethod
    def _payload_metrics(wire: Mapping[str, Any]) -> dict[str, int]:
        messages = wire.get("messages") or []
        tools = wire.get("tools") or []

        def image_count(value: Any) -> int:
            if isinstance(value, Mapping):
                return int(value.get("type") == "image_url") + sum(
                    image_count(item) for item in value.values()
                )
            if isinstance(value, list):
                return sum(image_count(item) for item in value)
            return 0

        def text_chars(message):
            content = message.get("content") or ""
            if isinstance(content, str):
                return len(content)
            return sum(
                len(str(part.get("text") or "")) for part in content if part.get("type") == "text"
            )

        return {
            "message_text_chars": sum(text_chars(message) for message in messages),
            "system_text_chars": sum(
                text_chars(message) for message in messages if message.get("role") == "system"
            ),
            "tool_feedback_text_chars": sum(
                text_chars(message) for message in messages if message.get("role") == "tool"
            ),
            "tool_schema_chars": len(json.dumps(tools, ensure_ascii=False, default=str))
            if tools
            else 0,
            "image_count": image_count(messages),
        }

    def _content(self, request, role):
        blocks = []
        image_count = sum(block.kind == "image" for block in request.content)
        image_count += sum(
            part.get("type") == "image_url"
            for message in request.messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
        )
        max_edge = int(role.options.get("max_image_edge") or (4096 if image_count >= 15 else 8192))
        for block in request.content:
            if block.kind == "text":
                blocks.append({"type": "text", "text": block.text or ""})
            elif block.kind == "image":
                if not role.image_input:
                    raise ValueError("configured role does not accept images")
                if block.image_path is None or not block.image_path.is_file():
                    raise FileNotFoundError(block.image_path)
                mime = mimetypes.guess_type(block.image_path.name)[0] or "image/png"
                data = block.image_path.read_bytes()
                if max_edge > 0:
                    from PIL import Image

                    with Image.open(io.BytesIO(data)) as original:
                        if max(original.size) > max_edge:
                            original_size = original.size
                            view = original.copy()
                            view.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                            buffer = io.BytesIO()
                            view.save(buffer, format="PNG")
                            data, mime = buffer.getvalue(), "image/png"
                            blocks.append(
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {
                                            "image_delivery": "resized_overview",
                                            "source_unit_id": block.source_unit_id,
                                            "source_path": str(block.image_path),
                                            "original_pixels": original_size,
                                            "delivered_pixels": view.size,
                                            "next_action": "The entire image is shown at reduced resolution; original pixels and source coordinates are unchanged. For small labels select a source-coordinate bbox with render_region or inspect_glyph. Do not claim full literal reading from this overview or increase whole-image DPI.",
                                        }
                                    ),
                                }
                            )
                encoded = base64.b64encode(data).decode("ascii")
                blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{encoded}"},
                    }
                )
            else:
                raise ValueError(f"unknown content kind: {block.kind}")
        return blocks

    def generate(self, request: ModelRequest) -> ModelResult:
        if request.role not in self.roles:
            raise ValueError(f"unconfigured model role: {request.role}")
        if (
            self._request_limit is not None and len(self.calls) >= self._request_limit
        ) or self.remaining_seconds() <= 0:
            raise BudgetExhausted("article model budget exhausted")
        role = self.roles[request.role]
        messages = [{"role": "system", "content": request.system}, *request.messages]
        content = self._content(request, role)
        if content:
            messages.append({"role": "user", "content": content})
        if not role.image_input:
            for message in messages:
                parts = message.get("content")
                if isinstance(parts, list) and any(
                    part.get("type") == "image_url" for part in parts
                ):
                    raise ValueError("text role conversation contains an image")
        if role.tool_mode not in {"native", "explicit_json_actions"}:
            raise ValueError("unsupported declared tool protocol")
        if role.tool_mode == "explicit_json_actions":
            converted = []
            for message in messages:
                message = dict(message)
                if message.get("role") == "tool":
                    message = {
                        "role": "user",
                        "content": "Observed tool result "
                        + str(message.get("tool_call_id") or "")
                        + ":\n"
                        + str(message.get("content") or ""),
                    }
                elif message.get("role") == "assistant" and message.get("tool_calls"):
                    message = {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "content": message.get("content"),
                                "tool_calls": message["tool_calls"],
                            },
                            ensure_ascii=False,
                        ),
                    }
                converted.append(message)
            messages = converted
        # Some supported chat templates reject adjacent user turns. Keep every
        # source/text/image block in order while combining those turns.
        combined = []
        for message in messages:
            if combined and message["role"] == combined[-1]["role"] == "user":
                before, after = combined[-1]["content"], message["content"]
                before = [{"type": "text", "text": before}] if isinstance(before, str) else before
                after = [{"type": "text", "text": after}] if isinstance(after, str) else after
                combined[-1] = {**combined[-1], "content": [*before, *after]}
            else:
                combined.append(message)
        messages = combined
        if request.tools and role.tool_mode == "explicit_json_actions":
            messages[0]["content"] += (
                "\nReturn one valid JSON action object. Every tool call uses "
                '{"action":"tool","tool":"function_name","args":{...}}. Use actual function names and '
                "put every parameter inside args. Select the tool that resolves the current question. "
                "Available tools:\n" + json.dumps(list(request.tools))
            )
        if request.output_schema:
            messages[0]["content"] += "\nOutput contract:\n" + json.dumps(request.output_schema)
        configured_native_tool_choice = role.options.get("native_tool_choice")
        requested_options = {**role.options, **dict(request.options)}
        # This is a backend-local compatibility setting, not a provider field.
        # Some OpenAI-compatible Bedrock routes reject native required/any.
        requested_options.pop("native_tool_choice", None)
        if configured_native_tool_choice is not None:
            if role.tool_mode != "native":
                raise ValueError("native_tool_choice is only valid for native tool mode")
            if configured_native_tool_choice not in {"auto", "required"}:
                raise ValueError("native_tool_choice must be auto or required")
        output_limits = [
            value
            for value in (
                request.budget.max_output_tokens,
                self._output_limit,
                requested_options.get("max_tokens"),
            )
            if value is not None
        ]
        options = dict(requested_options)
        if role.tool_mode == "explicit_json_actions":
            # These options only apply to native function calling. Some providers
            # reject them when actions are encoded in ordinary JSON text. Strip
            # inherited role defaults as well as per-request values.
            options.pop("tool_choice", None)
            options.pop("parallel_tool_calls", None)
        if output_limits:
            options["max_tokens"] = min(int(value) for value in output_limits)
        else:
            options.pop("max_tokens", None)
        if role.temperature_mode not in {"zero", "provider_default"}:
            raise ValueError("temperature_mode must be zero or provider_default")
        if role.temperature_mode == "provider_default":
            if "temperature" in options:
                raise ValueError(
                    "provider_default temperature mode cannot include an explicit temperature option"
                )
            wire = {"model": role.client.model, "messages": messages, **options}
        else:
            wire = {"model": role.client.model, "messages": messages, "temperature": 0, **options}
        if request.tools and role.tool_mode == "native":
            wire.update(
                tools=list(request.tools),
                tool_choice=(
                    configured_native_tool_choice
                    if configured_native_tool_choice is not None
                    else options.get("tool_choice", "required")
                ),
                parallel_tool_calls=options.get("parallel_tool_calls", False),
            )
        elif role.structured_output_mode == "json_object":
            wire["response_format"] = {"type": "json_object"}
        elif role.structured_output_mode != "prompt":
            raise ValueError("unsupported structured output protocol")

        from connectors.chat_json_client import ChatJsonNetworkError

        payload_metrics = self._payload_metrics(wire)
        # One bounded retry reuses the exact payload; it consumes a physical
        # request slot and the same logical-request deadline as the first POST.
        request_wall = request.budget.wall_seconds
        deadline = time.monotonic() + min(
            self.remaining_seconds(), request_wall if request_wall is not None else math.inf
        )
        model_request_id = f"model-request-{len(self.calls) + 1}"
        retry_of = None
        for attempt in (1, 2):
            remaining = min(self.remaining_seconds(), deadline - time.monotonic())
            if (
                self._request_limit is not None and len(self.calls) >= self._request_limit
            ) or remaining <= 0:
                raise BudgetExhausted("article model budget exhausted")
            try:
                throttle = self.request_throttles.get(request.role)
                rate_limit_wait_seconds = (
                    throttle.wait_turn(max_wait_seconds=remaining) if throttle else None
                )
                remaining = min(
                    self.remaining_seconds(),
                    deadline - time.monotonic(),
                )
                if remaining <= 0:
                    raise BudgetExhausted("article model budget exhausted after request throttling")
                return self._send_once(
                    request,
                    role,
                    wire,
                    content,
                    remaining,
                    model_request_id,
                    attempt,
                    retry_of,
                    payload_metrics,
                    rate_limit_wait_seconds,
                )
            except ChatJsonNetworkError:
                request_limit_reached = (
                    self._request_limit is not None and len(self.calls) >= self._request_limit
                )
                if (
                    attempt == 2
                    or request_limit_reached
                    or min(self.remaining_seconds(), deadline - time.monotonic()) <= 0
                ):
                    raise
                retry_of = self.calls[-1]["call_id"]
        raise AssertionError("bounded transport attempts exhausted")

    def _send_once(
        self,
        request,
        role,
        wire,
        content,
        remaining,
        model_request_id,
        attempt,
        retry_of,
        payload_metrics=None,
        rate_limit_wait_seconds=None,
    ):
        """Journal one physical POST, including failures and unknown usage."""
        client = role.client
        call_id = f"call-{len(self.calls) + 1}"
        reservation = self._reserve_request(request, role, call_id)
        original_timeout = client.timeout
        client.timeout = min(float(original_timeout), remaining)
        configured_timeout_seconds = float(original_timeout)
        effective_timeout_seconds = float(client.timeout)
        payload_metrics = payload_metrics or self._payload_metrics(wire)
        call = {
            "call_id": call_id,
            "model_request_id": model_request_id,
            "transport_attempt": attempt,
            "retry_of_call_id": retry_of,
            "role": request.role,
            "stage": request.stage or request.role,
            "input_context": {
                key: wire[key]
                for key in ("model", "messages", "tools", "tool_choice", "response_format")
                if key in wire
            },
            "model": client.model,
            "api_host": urlsplit(client.api_base).hostname,
            "configured_timeout_seconds": configured_timeout_seconds,
            "effective_timeout_seconds": effective_timeout_seconds,
            "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "status": "started",
            "usage": None,
            "usage_status": "missing",
            "image_sources": [str(x.image_path) for x in request.content if x.kind == "image"],
            "tool_mode": role.tool_mode,
            "payload": dict(payload_metrics),
            "effective_options": {
                key: wire.get(key)
                for key in (
                    "thinking",
                    "reasoning_effort",
                    "tool_choice",
                    "max_tokens",
                    "parallel_tool_calls",
                )
            },
            "budget_reservation_id": (reservation or {}).get("reservation_id"),
            **(
                {"rate_limit_wait_seconds": float(rate_limit_wait_seconds)}
                if rate_limit_wait_seconds is not None
                else {}
            ),
            "image_delivery": [
                json.loads(part["text"])
                for part in content
                if part.get("type") == "text"
                and part.get("text", "").startswith('{"image_delivery":')
            ],
        }
        self.calls.append(call)
        ref = self.journal_root / (call["call_id"] + ".json")
        _atomic_json_write(ref, call)
        start = time.monotonic()
        try:
            if hasattr(client, "complete_payload") and callable(client.complete_payload):
                payload, evidence = client.complete_payload(wire)
                evidence = dict(evidence or {})
            elif hasattr(client, "_complete_json_payload"):
                payload = client._complete_json_payload(wire)
                evidence = dict(getattr(client, "last_evidence", None) or {})
            else:
                from connectors.llm_client import ProtocolLLMClientAdapter

                payload, evidence = ProtocolLLMClientAdapter(client).complete_payload(wire)
            if request.tools and role.tool_mode == "native":
                actions = payload.get("tool_calls") or [payload]
            else:
                actions = (
                    [payload]
                    if payload.get("action") == "tool"
                    else list(payload.get("actions") or [])
                )
            allowed = {item["function"]["name"] for item in request.tools if "function" in item}
            for action in actions:
                name = action.get("tool_name") or action.get("tool")
                if allowed and name not in allowed:
                    raise ValueError(f"unknown model tool: {name}")
            usage = evidence.get("usage") or None
            call.update(
                status="complete",
                usage=usage,
                usage_status="observed" if usage is not None else "missing",
                evidence=evidence,
                content=payload,
            )
            return ModelResult(
                payload, actions, evidence.get("finish_reason"), usage, str(ref), evidence
            )
        except BaseException as exc:
            failure_evidence = dict(getattr(client, "last_evidence", {}) or {})
            response = failure_evidence.get("raw_response_body")
            failure_usage = failure_evidence.get("usage")
            if failure_usage is None and isinstance(response, dict):
                failure_usage = response.get("usage")
            call.update(
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error_type=type(exc).__name__,
                usage=failure_usage,
                usage_status=("observed" if failure_usage is not None else "missing"),
                evidence=failure_evidence,
            )
            raise
        finally:
            client.timeout = original_timeout
            call["wall_seconds"] = time.monotonic() - start
            _atomic_json_write(ref, call)
            if self.budget_ledger is not None:
                self.budget_ledger.finish(
                    call.get("budget_reservation_id"), call.get("status", "failed")
                )
            self._persist_budget_state()


def source_mode(units):
    """Use vision for original pages/images, and text models for native tables/text."""
    return (
        "multimodal"
        if any(
            u.get("locator", {}).get("page")
            or u.get("unit_type") in {"image", "image_region", "figure", "visual_render"}
            for u in units
        )
        else "text_visual"
    )


def configured_backend(
    *,
    env_file: Path,
    mode: str,
    budget: Budget,
    journal_root: Path,
    role_config: Mapping[str, Any] | None = None,
    include_second_reader: bool = False,
    budget_ledger: str | Path | BudgetLedger | None = None,
    task_id: str | None = None,
    prior_active_seconds: float | None = None,
) -> ModelBackend:
    """Bind a multimodal controller, an image expert and an optional blind reader.

    Source modality changes the tools, not the controller identity. Credentials
    are resolved locally; legacy verifier and shared-service fallbacks are absent.
    """
    from dotenv import dotenv_values
    from connectors.chat_json_client import client_from_environ

    env = {key: value for key, value in dotenv_values(env_file).items() if value is not None}
    if mode not in {"multimodal", "text_visual"}:
        raise ValueError("mode must be multimodal or text_visual")
    roles = {}
    specifications = [
        (
            "planner",
            "CURATOR_MAIN",
            "deepseek-chat",
            "native",
            {
                "thinking": {"type": "enabled"},
                "reasoning_effort": "high",
                "tool_choice": "auto",
            },
        ),
        (
            "visual_reader",
            "CURATOR_COMPLEX",
            "claude-sonnet-4-6",
            "explicit_json_actions",
            {},
        ),
    ]
    if include_second_reader:
        specifications.append(
            (
                "second_reader",
                "CURATOR_SECOND_READER",
                "claude-sonnet-4-6",
                "explicit_json_actions",
                {},
            )
        )
    for name, prefix, default_model, tool_mode, options in specifications:
        selected = {
            "ROLE_LLM_CLIENT": env.get(prefix + "_LLM_CLIENT", ""),
            "ROLE_API_BASE": env.get(prefix + "_API_BASE", ""),
            "ROLE_API_KEY": env.get(prefix + "_API_KEY", ""),
            "ROLE_MODEL": env.get(prefix + "_MODEL") or default_model,
            "ROLE_TIMEOUT": env.get(prefix + "_TIMEOUT", "300"),
            "ROLE_API_PROTOCOL": env.get(prefix + "_API_PROTOCOL", "openai_chat_completions"),
        }
        bound = client_from_environ(
            [
                (
                    "curator_" + name,
                    "ROLE_API_BASE",
                    "ROLE_API_KEY",
                    "ROLE_MODEL",
                    "ROLE_TIMEOUT",
                )
            ],
            environ=selected,
        )
        if bound is None or not bound.is_configured():
            raise ValueError("missing configured role: " + prefix)
        roles[name] = ModelRole(
            bound,
            True,
            tool_mode=env.get(prefix + "_TOOL_MODE", tool_mode),
            structured_output_mode=env.get(prefix + "_STRUCTURED_OUTPUT", "prompt"),
            options=json.loads(env.get(prefix + "_OPTIONS", json.dumps(options))),
        )
    for name, spec in (role_config or {}).items():
        if name not in roles:
            raise ValueError("unknown or disabled model role: " + name)
        selected = {
            "ROLE_API_BASE": env[spec["api_base_env"]],
            "ROLE_API_KEY": env[spec["api_key_env"]],
            "ROLE_MODEL": spec["model"],
            "ROLE_TIMEOUT": str(spec.get("timeout", 300)),
            "ROLE_API_PROTOCOL": str(
                spec.get(
                    "protocol",
                    env.get(
                        spec["api_base_env"].removesuffix("_API_BASE") + "_API_PROTOCOL",
                        "openai_chat_completions",
                    ),
                )
            ),
        }
        bound = client_from_environ(
            [
                (
                    "curator_" + name,
                    "ROLE_API_BASE",
                    "ROLE_API_KEY",
                    "ROLE_MODEL",
                    "ROLE_TIMEOUT",
                )
            ],
            environ=selected,
        )
        if bound is None or not bound.is_configured():
            raise ValueError("missing configured role: " + name)
        roles[name] = ModelRole(
            bound,
            bool(spec.get("image_input", True)),
            tool_mode=spec.get("tool_mode", roles[name].tool_mode),
            structured_output_mode=spec.get("structured_output_mode", "prompt"),
            options=dict(spec.get("options", roles[name].options)),
        )
    if include_second_reader and roles["second_reader"].client.model in {
        roles["planner"].client.model,
        roles["visual_reader"].client.model,
    }:
        raise ValueError("second_reader must use a different model from the extraction models")
    request_throttles = request_throttles_from_environment(env, roles=roles)
    return ModelBackend(
        roles,
        budget=budget,
        journal_root=journal_root,
        budget_ledger=budget_ledger,
        task_id=task_id,
        prior_active_seconds=prior_active_seconds,
        request_throttles=request_throttles,
    )

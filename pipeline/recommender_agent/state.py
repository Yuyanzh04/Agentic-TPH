"""Typed host tools for the autonomous, continually updating RecommenderAgent."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
import pickle
import re
from typing import Any

import numpy as np

from connectors.chat_json_client import ChatJsonClient
from pipeline.workspace.store import SharedRepository

from .scoring import (
    ResearcherRecord,
    deterministic_sequence_embedding,
    normalize_embedding_map,
)


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        out: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if s:
                    out.append(json.loads(s))
        return out
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [dict(item) for item in payload]
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return [dict(item) for item in payload["records"]]
    raise ValueError(f"unsupported record collection format in {path}")


def _safe_dir_slug(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip())[:64] or "researcher"


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


@dataclass
class RecommenderWorkspaceState:
    run_root: Path
    profile_client: ChatJsonClient
    env_file: Path | None = None
    author_histories_path: Path | None = None
    candidate_targets_path: Path | None = None
    paper_metadata_path: Path | None = None
    embeddings_path: Path | None = None
    tcr_rankings_path: Path | None = None
    curator_run_root: Path | None = None
    shared_repo: SharedRepository | None = None
    asset_root: Path | None = None
    checkpoint_path: Path | None = None
    allow_email_send: bool = False
    allow_kmer_fallback: bool = False
    expected_encoder_source: str = "finetuned"
    expected_layer: int = 30
    expected_embedding_dim: int = 640

    targets: dict[str, dict[str, Any]] = field(default_factory=dict)
    researchers: dict[str, ResearcherRecord] = field(default_factory=dict)
    researcher_emails: dict[str, str] = field(default_factory=dict)
    known_papers: dict[str, dict[str, Any]] = field(default_factory=dict)
    de_novo_target_ids: set[str] = field(default_factory=set)
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    embedding_source: str = "unloaded"
    embedding_metadata: dict[str, Any] = field(default_factory=dict)
    tcr_partners_by_target: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    prior_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    prior_brief_targets: dict[str, list[str]] = field(default_factory=dict)
    feedback_by_researcher: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    stale_researcher_ids: list[str] = field(default_factory=list)

    inspected: bool = False
    profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    fitted_models: list[Any] = field(default_factory=list)
    holdout_report: dict[str, Any] | None = None
    rankings_by_researcher: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    routing_meta_by_researcher: dict[str, dict[str, Any]] = field(default_factory=dict)
    agent_rationales_by_researcher: dict[str, dict[str, str]] = field(default_factory=dict)
    visual_suites_by_researcher: dict[str, dict[str, Any]] = field(default_factory=dict)
    briefs: list[dict[str, Any]] = field(default_factory=list)
    rendered_bundles: dict[str, dict[str, Any]] = field(default_factory=dict)
    dispatch_receipts: list[dict[str, Any]] = field(default_factory=list)
    verification_report: dict[str, Any] | None = None
    _explicit_paths: set[str] = field(default_factory=set)
    bound_slot_revisions: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for attr in (
            "author_histories_path",
            "candidate_targets_path",
            "paper_metadata_path",
            "embeddings_path",
            "tcr_rankings_path",
            "checkpoint_path",
        ):
            if getattr(self, attr) is not None:
                self._explicit_paths.add(attr)

    def snapshot(self) -> dict[str, Any]:
        return {
            "inspected": self.inspected,
            "researcher_count": len(self.researchers),
            "stale_or_updated_researcher_count": len(self.stale_researcher_ids),
            "candidate_target_count": len(self.targets),
            "embedding_source": self.embedding_source,
            "bound_slot_revisions": dict(self.bound_slot_revisions),
            "fitted_model_count": len(self.fitted_models),
            "synthesized_profile_count": len(self.profiles),
            "temporal_holdout_validated": self.holdout_report is not None,
            "ranked_researcher_count": len(self.rankings_by_researcher),
            "rendered_visual_suite_count": len(self.visual_suites_by_researcher),
            "brief_count": len(self.briefs),
            "rendered_report_count": len(self.rendered_bundles),
            "dispatched_count": len(self.dispatch_receipts),
            "allow_email_send": self.allow_email_send,
            "verification_status": (
                self.verification_report.get("status") if self.verification_report else None
            ),
        }

    def to_checkpoint_dict(self) -> dict[str, Any]:
        fitted_models_path: str | None = None
        if self.fitted_models:
            self.run_root.mkdir(parents=True, exist_ok=True)
            pkl_path = self.run_root / "fitted_hgb_models.pkl"
            tmp_pkl = self.run_root / f".fitted_hgb_models.{id(self)}.tmp"
            tmp_pkl.write_bytes(pickle.dumps(self.fitted_models))
            tmp_pkl.replace(pkl_path)
            fitted_models_path = str(pkl_path)

        return {
            "author_histories_path": (
                str(self.author_histories_path) if self.author_histories_path else None
            ),
            "candidate_targets_path": (
                str(self.candidate_targets_path) if self.candidate_targets_path else None
            ),
            "paper_metadata_path": (
                str(self.paper_metadata_path) if self.paper_metadata_path else None
            ),
            "embeddings_path": str(self.embeddings_path) if self.embeddings_path else None,
            "tcr_rankings_path": str(self.tcr_rankings_path) if self.tcr_rankings_path else None,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "explicit_paths": sorted(self._explicit_paths),
            "bound_slot_revisions": dict(self.bound_slot_revisions),
            "inspected": bool(self.inspected),
            "de_novo_target_ids": sorted(self.de_novo_target_ids),
            "de_novo_targets": {
                tid: dict(self.targets[tid])
                for tid in self.de_novo_target_ids
                if tid in self.targets
            },
            "de_novo_tcr_partners": {
                tid: list(self.tcr_partners_by_target[tid])
                for tid in self.de_novo_target_ids
                if tid in self.tcr_partners_by_target
            },
            "profiles": dict(self.profiles),
            "prior_profiles": dict(self.prior_profiles),
            "prior_brief_targets": dict(self.prior_brief_targets),
            "feedback_by_researcher": dict(self.feedback_by_researcher),
            "stale_researcher_ids": list(self.stale_researcher_ids),
            "fitted_models_path": fitted_models_path,
            "holdout_report": self.holdout_report,
            "rankings_by_researcher": dict(self.rankings_by_researcher),
            "routing_meta_by_researcher": dict(self.routing_meta_by_researcher),
            "agent_rationales_by_researcher": dict(self.agent_rationales_by_researcher),
            "visual_suites_by_researcher": dict(self.visual_suites_by_researcher),
            "briefs": list(self.briefs),
            "rendered_bundles": dict(self.rendered_bundles),
            "dispatch_receipts": list(self.dispatch_receipts),
            "verification_report": self.verification_report,
        }

    def restore_from_checkpoint_dict(self, data: Mapping[str, Any]) -> None:
        self._explicit_paths = {str(x) for x in (data.get("explicit_paths") or []) if x}
        self.bound_slot_revisions = {
            str(k): int(v)
            for k, v in (data.get("bound_slot_revisions") or {}).items()
            if isinstance(v, (int, float))
        }
        for attr in (
            "author_histories_path",
            "candidate_targets_path",
            "paper_metadata_path",
            "embeddings_path",
            "tcr_rankings_path",
            "checkpoint_path",
        ):
            raw_v = data.get(attr)
            if raw_v and (attr not in self._explicit_paths or getattr(self, attr) is None):
                setattr(self, attr, Path(str(raw_v)).expanduser().resolve())

        if data.get("inspected") and self.candidate_targets_path and self.author_histories_path:
            handle_inspect(self, {})

        self.de_novo_target_ids = {str(t) for t in (data.get("de_novo_target_ids") or []) if t}
        for tid, tmeta in (data.get("de_novo_targets") or {}).items():
            if isinstance(tmeta, Mapping):
                self.targets[str(tid)] = dict(tmeta)
        for tid, tpartners in (data.get("de_novo_tcr_partners") or {}).items():
            if isinstance(tpartners, list):
                self.tcr_partners_by_target[str(tid)] = list(tpartners)

        if isinstance(data.get("profiles"), Mapping):
            self.profiles = {str(k): dict(v) for k, v in data["profiles"].items()}
        if isinstance(data.get("prior_profiles"), Mapping):
            self.prior_profiles = {str(k): dict(v) for k, v in data["prior_profiles"].items()}
        if isinstance(data.get("prior_brief_targets"), Mapping):
            self.prior_brief_targets = {
                str(k): list(v) for k, v in data["prior_brief_targets"].items()
            }
        if isinstance(data.get("feedback_by_researcher"), Mapping):
            self.feedback_by_researcher = {
                str(k): list(v) for k, v in data["feedback_by_researcher"].items()
            }
        if isinstance(data.get("stale_researcher_ids"), list):
            self.stale_researcher_ids = [str(x) for x in data["stale_researcher_ids"]]

        pkl_str = data.get("fitted_models_path")
        if pkl_str and Path(str(pkl_str)).is_file():
            self.fitted_models = list(pickle.loads(Path(str(pkl_str)).read_bytes()))

        if isinstance(data.get("holdout_report"), Mapping):
            self.holdout_report = dict(data["holdout_report"])
        if isinstance(data.get("rankings_by_researcher"), Mapping):
            self.rankings_by_researcher = {
                str(k): list(v) for k, v in data["rankings_by_researcher"].items()
            }
        if isinstance(data.get("routing_meta_by_researcher"), Mapping):
            self.routing_meta_by_researcher = {
                str(k): dict(v) for k, v in data["routing_meta_by_researcher"].items()
            }
        if isinstance(data.get("agent_rationales_by_researcher"), Mapping):
            self.agent_rationales_by_researcher = {
                str(k): dict(v) for k, v in data["agent_rationales_by_researcher"].items()
            }
        if isinstance(data.get("visual_suites_by_researcher"), Mapping):
            self.visual_suites_by_researcher = {
                str(k): dict(v) for k, v in data["visual_suites_by_researcher"].items()
            }
        if isinstance(data.get("briefs"), list):
            self.briefs = [dict(x) for x in data["briefs"] if isinstance(x, Mapping)]
        if isinstance(data.get("rendered_bundles"), Mapping):
            self.rendered_bundles = {str(k): dict(v) for k, v in data["rendered_bundles"].items()}
        if isinstance(data.get("dispatch_receipts"), list):
            self.dispatch_receipts = [
                dict(x) for x in data["dispatch_receipts"] if isinstance(x, Mapping)
            ]
        if isinstance(data.get("verification_report"), Mapping):
            self.verification_report = dict(data["verification_report"])
        refresh_if_shared_repo_updated(self)


def _load_and_verify_embeddings(
    path: Path,
    *,
    expected_encoder_source: str = "finetuned",
    expected_layer: int = 30,
    expected_dim: int = 640,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    meta_reserved = {
        "target_id",
        "target_ids",
        "ids",
        "encoder_source",
        "model_id",
        "requested_layer",
        "effective_layer",
        "embedding_dim",
    }
    if path.suffix.lower() == ".npz":
        npz = np.load(path, allow_pickle=False)
        files = set(npz.files)
        detected_source = (
            str(npz["encoder_source"].item()).strip().lower() if "encoder_source" in files else ""
        )
        if not detected_source:
            if any(k.startswith("finetuned_layer_") for k in files):
                detected_source = "finetuned"
            elif any(k.startswith("pretrained_layer_") for k in files):
                detected_source = "pretrained"
            else:
                detected_source = "unknown"

        detected_layer: int | None = None
        if "effective_layer" in files:
            detected_layer = int(npz["effective_layer"].item())
        elif "requested_layer" in files:
            detected_layer = int(npz["requested_layer"].item())
        else:
            layer_matches = [
                int(m.group(1))
                for k in files
                if (m := re.fullmatch(r"(?:finetuned_|pretrained_)?layer_(\d+)", k))
            ]
            if len(set(layer_matches)) == 1:
                detected_layer = layer_matches[0]

        detected_model = str(npz["model_id"].item()) if "model_id" in files else "unknown"

        exp_src = str(expected_encoder_source or "").strip().lower()
        if exp_src and exp_src != "any":
            if detected_source != "unknown" and detected_source != exp_src:
                raise ValueError(
                    f"embedding encoder_source mismatch in {path.name}: "
                    f"got {detected_source!r}, expected {exp_src!r}"
                )
            if (
                exp_src == "finetuned"
                and detected_source == "unknown"
                and any(k.startswith("pretrained_") for k in files)
            ):
                raise ValueError(
                    f"pretrained embedding archive {path.name} rejected when finetuned representations are required"
                )

        if (
            expected_layer > 0
            and detected_layer is not None
            and detected_layer != int(expected_layer)
        ):
            raise ValueError(
                f"embedding layer mismatch in {path.name}: "
                f"got layer {detected_layer}, expected layer {expected_layer}"
            )

        id_key = next((k for k in ("target_id", "target_ids", "ids") if k in files), None)
        preferred_keys: list[str] = []
        if exp_src and exp_src != "any" and expected_layer > 0:
            preferred_keys.append(f"{exp_src}_layer_{expected_layer}")
        if (
            expected_layer > 0
            and detected_source in {exp_src, "unknown", ""}
            and (
                not exp_src
                or exp_src == "any"
                or not any(k.startswith("pretrained_") for k in files)
                or exp_src == "pretrained"
            )
        ):
            preferred_keys.append(f"layer_{expected_layer}")
        if detected_source in {exp_src, "unknown", ""} and detected_layer in {expected_layer, None}:
            preferred_keys.extend(["vectors", "embeddings"])
        if exp_src == "any":
            preferred_keys.extend(
                sorted(
                    k
                    for k in files
                    if k.startswith(("finetuned_layer_", "pretrained_layer_", "layer_"))
                )
            )

        vec_key = next((k for k in preferred_keys if k in files), None)
        if id_key is not None:
            if vec_key is None:
                raise ValueError(
                    f"no matching {exp_src or 'any'} layer-{expected_layer} representation array found in {path.name} (keys={sorted(files)})"
                )
            vecs = npz[vec_key]
            raw_map = {str(k): vecs[i] for i, k in enumerate(npz[id_key].tolist())}
        else:
            raw_map = {
                str(k): npz[k]
                for k in npz.files
                if k not in meta_reserved
                and npz[k].ndim == 1
                and npz[k].dtype.kind in {"f", "i", "u"}
                and npz[k].size > 1
            }
        normalized = normalize_embedding_map(raw_map)
        if not normalized:
            raise ValueError(f"embedding archive {path.name} contains zero valid target vectors")
        actual_dim = int(next(iter(normalized.values())).size)
        if expected_dim > 0 and actual_dim != int(expected_dim):
            raise ValueError(
                f"embedding dimension mismatch in {path.name}: got {actual_dim}, expected {expected_dim}"
            )
        return normalized, {
            "encoder_source": detected_source,
            "layer": detected_layer if detected_layer is not None else expected_layer,
            "model_id": detected_model,
            "embedding_dim": actual_dim,
            "array_key": vec_key or "per_target_arrays",
        }

    raw_json = json.loads(path.read_text(encoding="utf-8"))
    meta_block: dict[str, Any] = {}
    if isinstance(raw_json, dict) and isinstance(raw_json.get("vectors"), dict):
        meta_block = dict(raw_json.get("metadata") or {})
        vec_map = raw_json["vectors"]
    elif isinstance(raw_json, dict):
        vec_map = raw_json
    else:
        raise ValueError(f"unsupported JSON embedding structure in {path.name}")

    exp_src = str(expected_encoder_source or "").strip().lower()
    json_src = str(meta_block.get("encoder_source") or "unknown").strip().lower()
    if exp_src and exp_src != "any" and json_src != "unknown" and json_src != exp_src:
        raise ValueError(
            f"embedding encoder_source mismatch in {path.name}: got {json_src!r}, expected {exp_src!r}"
        )
    json_layer = meta_block.get("effective_layer", meta_block.get("layer"))
    if expected_layer > 0 and json_layer is not None and int(json_layer) != int(expected_layer):
        raise ValueError(
            f"embedding layer mismatch in {path.name}: got layer {json_layer}, expected layer {expected_layer}"
        )
    normalized = normalize_embedding_map(vec_map)
    if not normalized:
        raise ValueError(f"embedding file {path.name} contains zero valid target vectors")
    actual_dim = int(next(iter(normalized.values())).size)
    if expected_dim > 0 and actual_dim != int(expected_dim):
        raise ValueError(
            f"embedding dimension mismatch in {path.name}: got {actual_dim}, expected {expected_dim}"
        )
    return normalized, {
        "encoder_source": json_src,
        "layer": int(json_layer) if json_layer is not None else expected_layer,
        "model_id": str(meta_block.get("model_id") or "unknown"),
        "embedding_dim": actual_dim,
    }


def _load_prior_continual_state(ws: RecommenderWorkspaceState) -> None:
    ws.prior_profiles.clear()
    ws.prior_brief_targets.clear()
    ws.feedback_by_researcher.clear()
    if ws.shared_repo is None:
        return

    prof_slot = ws.shared_repo.read_slot("researcher_summaries")
    prof_data = ((prof_slot.get("payload") or {}).get("data") or {}).get("profiles") or {}
    if isinstance(prof_data, dict):
        for rid, pentry in prof_data.items():
            if isinstance(pentry, dict):
                ws.prior_profiles[str(rid)] = dict(pentry)
                ws.profiles.setdefault(str(rid), dict(pentry))

    brief_slot = ws.shared_repo.read_slot("target_rankings_and_evidence_briefs")
    brief_list = ((brief_slot.get("payload") or {}).get("data") or {}).get("briefs") or []
    if isinstance(brief_list, list):
        for b in brief_list:
            if isinstance(b, dict) and b.get("researcher_id"):
                ws.prior_brief_targets[str(b["researcher_id"])] = [
                    str(c.get("target_id"))
                    for c in (b.get("recommended_candidates") or [])
                    if isinstance(c, dict) and c.get("target_id")
                ]

    for event in ws.shared_repo.read_feedback_events():
        rid = str(event.get("researcher_id") or "").strip()
        if rid:
            ws.feedback_by_researcher.setdefault(rid, []).append(event)


def _resolve_paths_from_repo(
    ws: RecommenderWorkspaceState, curator_run_override: Path | None = None
) -> dict[str, Any]:
    ingest_summary: dict[str, Any] = {}
    if ws.shared_repo is None:
        return ingest_summary

    c_root = curator_run_override or ws.curator_run_root
    if c_root is not None and c_root.is_dir():
        ingest_summary = ws.shared_repo.ingest_curator_delivery(
            curator_run_root=c_root,
            author_histories_path=(
                ws.author_histories_path if "author_histories_path" in ws._explicit_paths else None
            ),
            candidate_targets_path=(
                ws.candidate_targets_path
                if "candidate_targets_path" in ws._explicit_paths
                else None
            ),
            paper_metadata_path=(
                ws.paper_metadata_path if "paper_metadata_path" in ws._explicit_paths else None
            ),
            producer="recommender",
        )

    interest_slot = ws.shared_repo.read_slot("researcher_pmhc_profiles")
    interest_rev = int(interest_slot.get("revision") or 0)
    interest_data = (interest_slot.get("payload") or {}).get("data") or {}
    if interest_rev > 0:
        prev_irev = ws.bound_slot_revisions.get("researcher_pmhc_profiles")
        if prev_irev is not None and prev_irev != interest_rev:
            ws.fitted_models.clear()
            ws.holdout_report = None
        ws.bound_slot_revisions["researcher_pmhc_profiles"] = interest_rev
    if "author_histories_path" not in ws._explicit_paths and interest_data.get(
        "author_histories_path"
    ):
        ws.author_histories_path = Path(str(interest_data["author_histories_path"])).resolve()
    if "candidate_targets_path" not in ws._explicit_paths and interest_data.get(
        "candidate_targets_path"
    ):
        ws.candidate_targets_path = Path(str(interest_data["candidate_targets_path"])).resolve()
    if "paper_metadata_path" not in ws._explicit_paths and interest_data.get("paper_metadata_path"):
        ws.paper_metadata_path = Path(str(interest_data["paper_metadata_path"])).resolve()

    emb_slot = ws.shared_repo.read_slot("pmhc_embeddings_and_tcr_scores")
    emb_rev = int(emb_slot.get("revision") or 0)
    emb_data = (emb_slot.get("payload") or {}).get("data") or {}
    if emb_rev > 0:
        prev_erev = ws.bound_slot_revisions.get("pmhc_embeddings_and_tcr_scores")
        if prev_erev is not None and prev_erev != emb_rev:
            ws.fitted_models.clear()
            ws.holdout_report = None
        ws.bound_slot_revisions["pmhc_embeddings_and_tcr_scores"] = emb_rev
    if "embeddings_path" not in ws._explicit_paths and emb_data.get("embeddings_path"):
        p_emb = Path(str(emb_data["embeddings_path"])).resolve()
        if p_emb.is_file():
            ws.embeddings_path = p_emb
    if "tcr_rankings_path" not in ws._explicit_paths and emb_data.get("tcr_rankings_path"):
        p_tcr = Path(str(emb_data["tcr_rankings_path"])).resolve()
        if p_tcr.is_file():
            ws.tcr_rankings_path = p_tcr
    if "embeddings_path" not in ws._explicit_paths and emb_data.get("embeddings_or_scores_path"):
        cand_p = Path(str(emb_data["embeddings_or_scores_path"])).resolve()
        if cand_p.is_file() and cand_p.suffix.lower() in {".npz", ".json"}:
            if not emb_data.get("embeddings_path"):
                ws.embeddings_path = cand_p
        elif (
            cand_p.is_file()
            and cand_p.suffix.lower() == ".jsonl"
            and "tcr_rankings_path" not in ws._explicit_paths
            and not emb_data.get("tcr_rankings_path")
        ):
            ws.tcr_rankings_path = cand_p

    ckpt_slot = ws.shared_repo.read_slot("predictor_checkpoints")
    ckpt_rev = int(ckpt_slot.get("revision") or 0)
    ckpt_data = (ckpt_slot.get("payload") or {}).get("data") or {}
    if ckpt_rev > 0:
        ws.bound_slot_revisions["predictor_checkpoints"] = ckpt_rev
        if "checkpoint_path" not in ws._explicit_paths:
            valid_ckpts = [
                Path(str(u)).expanduser().resolve()
                for u in (ckpt_data.get("checkpoint_uris") or [])
                if str(u).strip() and Path(str(u)).expanduser().is_file()
            ]
            if valid_ckpts:
                ws.checkpoint_path = valid_ckpts[-1]
    return ingest_summary


def refresh_if_shared_repo_updated(ws: RecommenderWorkspaceState) -> bool:
    """Reload workspace inputs in place if upstream SharedWorkspace slots advanced."""
    if ws.shared_repo is None or not ws.inspected:
        return False
    stale_slots = False
    interest_rev = int(ws.shared_repo.read_slot("researcher_pmhc_profiles").get("revision") or 0)
    if (
        interest_rev > 0
        and (
            "author_histories_path" not in ws._explicit_paths
            or "candidate_targets_path" not in ws._explicit_paths
        )
        and ws.bound_slot_revisions.get("researcher_pmhc_profiles", 0) != interest_rev
    ):
        stale_slots = True

    emb_rev = int(ws.shared_repo.read_slot("pmhc_embeddings_and_tcr_scores").get("revision") or 0)
    if (
        emb_rev > 0
        and (
            "embeddings_path" not in ws._explicit_paths
            or "tcr_rankings_path" not in ws._explicit_paths
        )
        and ws.bound_slot_revisions.get("pmhc_embeddings_and_tcr_scores", 0) != emb_rev
    ):
        stale_slots = True

    ckpt_slot = ws.shared_repo.read_slot("predictor_checkpoints")
    ckpt_rev = int(ckpt_slot.get("revision") or 0)
    if (
        ckpt_rev > 0
        and "checkpoint_path" not in ws._explicit_paths
        and ws.bound_slot_revisions.get("predictor_checkpoints", 0) != ckpt_rev
    ):
        ckpt_data = (ckpt_slot.get("payload") or {}).get("data") or {}
        valid_ckpts = [
            Path(str(u)).expanduser().resolve()
            for u in (ckpt_data.get("checkpoint_uris") or [])
            if str(u).strip() and Path(str(u)).expanduser().is_file()
        ]
        if valid_ckpts:
            ws.checkpoint_path = valid_ckpts[-1]
        ws.bound_slot_revisions["predictor_checkpoints"] = ckpt_rev

    if stale_slots:
        res = handle_inspect(ws, {})
        return res.get("status") == "ok"
    return False


def handle_inspect(ws: RecommenderWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    if args.get("author_histories_path"):
        ws.author_histories_path = Path(str(args["author_histories_path"])).expanduser().resolve()
        ws._explicit_paths.add("author_histories_path")
    if args.get("candidate_targets_path"):
        ws.candidate_targets_path = Path(str(args["candidate_targets_path"])).expanduser().resolve()
        ws._explicit_paths.add("candidate_targets_path")
    if args.get("paper_metadata_path"):
        ws.paper_metadata_path = Path(str(args["paper_metadata_path"])).expanduser().resolve()
        ws._explicit_paths.add("paper_metadata_path")
    if args.get("embeddings_path"):
        ws.embeddings_path = Path(str(args["embeddings_path"])).expanduser().resolve()
        ws._explicit_paths.add("embeddings_path")
    if args.get("tcr_rankings_path"):
        ws.tcr_rankings_path = Path(str(args["tcr_rankings_path"])).expanduser().resolve()
        ws._explicit_paths.add("tcr_rankings_path")
    curator_override = (
        Path(str(args["curator_run_root"])).expanduser().resolve()
        if args.get("curator_run_root")
        else None
    )
    ingest_info = _resolve_paths_from_repo(ws, curator_override)
    _load_prior_continual_state(ws)

    if ws.candidate_targets_path is None or not ws.candidate_targets_path.exists():
        return {"status": "missing_inputs", "missing": "candidate_targets_path"}
    if ws.author_histories_path is None or not ws.author_histories_path.exists():
        return {"status": "missing_inputs", "missing": "author_histories_path"}

    ws.targets.clear()
    ws.known_papers.clear()
    domain_counts: Counter[str] = Counter()
    for row in _read_records(ws.candidate_targets_path):
        tid = str(
            row.get("canonical_target_id")
            or row.get("target_key")
            or row.get("target_id")
            or row.get("pmhc_id")
            or ""
        ).strip()
        if not tid:
            continue
        papers = [
            str(p)
            for p in (row.get("paper_ids") or row.get("candidate_target_evidence_paper_ids") or [])
            if p
        ]
        if not papers and row.get("coverage_source_files"):
            papers = [f"source:{row['coverage_source_files']}"]
        for pid in papers:
            ws.known_papers.setdefault(pid, {"paper_id": pid})
        rec = dict(row)
        rec["canonical_target_id"] = tid
        rec["paper_ids"] = papers
        ws.targets[tid] = rec
        species = str(rec.get("mhc_species") or "unknown").lower()
        mhc_cls = str(rec.get("mhc_class") or "unknown").upper()
        dom = f"{'human' if species == 'human' else 'nonhuman'}_{mhc_cls}"
        domain_counts[dom] += 1

    if ws.paper_metadata_path is not None and ws.paper_metadata_path.exists():
        for row in _read_records(ws.paper_metadata_path):
            pid = str(row.get("paper_id") or row.get("doi") or "").strip()
            if pid:
                ws.known_papers[pid] = dict(row)

    ws.researchers.clear()
    ws.researcher_emails.clear()
    for row in _read_records(ws.author_histories_path):
        rid = str(row.get("researcher_id") or row.get("person_id") or "").strip()
        if not rid:
            continue
        hist_block = row.get("history") if isinstance(row.get("history"), dict) else row
        raw_tids = list(hist_block.get("history_target_ids") or hist_block.get("target_ids") or [])
        valid_tids = tuple(str(t) for t in raw_tids if str(t) in ws.targets)
        if raw_tids and not valid_tids:
            continue
        pids = tuple(
            str(p) for p in (hist_block.get("paper_ids") or row.get("paper_ids") or []) if p
        )
        for pid in pids:
            ws.known_papers.setdefault(pid, {"paper_id": pid})
        chrono_raw = row.get("chronological_papers") or []
        chrono: list[tuple[str, tuple[str, ...]]] = []
        for entry in chrono_raw:
            if isinstance(entry, dict) and entry.get("paper_id"):
                pt = tuple(str(t) for t in (entry.get("target_ids") or []) if str(t) in ws.targets)
                if pt:
                    chrono.append((str(entry["paper_id"]), pt))
        email_val = str(row.get("email") or row.get("recipient_email") or "").strip()
        if email_val and "@" in email_val:
            ws.researcher_emails[rid] = email_val
        ws.researchers[rid] = ResearcherRecord(
            researcher_id=rid,
            display_name=str(row.get("display_name") or row.get("name") or rid),
            history_target_ids=valid_tids,
            paper_ids=pids,
            chronological_papers=tuple(chrono),
        )

    # Compute continual deltas relative to prior SharedRepository profiles/feedback
    stale: list[str] = []
    for rid, rec in sorted(ws.researchers.items()):
        prev = ws.prior_profiles.get(rid)
        prev_tids = tuple(prev.get("visible_history_target_ids") or []) if prev else ()
        if (
            prev is None
            or prev_tids != tuple(dict.fromkeys(rec.history_target_ids))
            or rid in ws.feedback_by_researcher
        ):
            stale.append(rid)
    ws.stale_researcher_ids = stale

    ws.embeddings.clear()
    ws.embedding_metadata.clear()
    if ws.embeddings_path is not None and not ws.embeddings_path.is_file():
        return {
            "status": "missing_inputs",
            "missing": "embeddings_path",
            "path": str(ws.embeddings_path),
        }
    if ws.embeddings_path is not None:
        try:
            ws.embeddings, ws.embedding_metadata = _load_and_verify_embeddings(
                ws.embeddings_path,
                expected_encoder_source=ws.expected_encoder_source,
                expected_layer=ws.expected_layer,
                expected_dim=0 if ws.allow_kmer_fallback else ws.expected_embedding_dim,
            )
        except ValueError as exc:
            ws.embeddings.clear()
            ws.embedding_source = "invalid_representations"
            ws.inspected = False
            return {
                "status": "invalid_representations",
                "reason": str(exc),
                "path": str(ws.embeddings_path),
            }
        ws.embedding_source = f"explicit_vectors:{ws.embeddings_path.name}"
    elif ws.allow_kmer_fallback:
        raw_proj = {
            tid: deterministic_sequence_embedding(
                f"{meta.get('peptide_sequence', '')}|{meta.get('pseudo_sequence', '')}"
            )
            for tid, meta in ws.targets.items()
        }
        ws.embeddings = normalize_embedding_map(raw_proj)
        ws.embedding_source = "sequence_kmer_projection"
        ws.embedding_metadata = {
            "encoder_source": "demo_kmer_fallback",
            "layer": None,
            "embedding_dim": 64,
        }
    else:
        ws.embedding_source = "missing_neural_representations"

    ws.tcr_partners_by_target.clear()
    if ws.tcr_rankings_path is not None and ws.tcr_rankings_path.exists():
        for row in _read_records(ws.tcr_rankings_path):
            ctid = str(row.get("canonical_target_id") or row.get("target_id") or "")
            alt_tid = str(row.get("target_id") or "")
            partners: list[dict[str, Any]] = []
            for trow in (row.get("top_rows") or [])[:3]:
                raw_bs = (
                    trow.get("binding_score")
                    if trow.get("binding_score") is not None
                    else (
                        trow.get("score")
                        if trow.get("score") is not None
                        else trow.get("raw_score")
                    )
                )
                partner_entry: dict[str, Any] = {
                    "rank": int(trow.get("rank") or len(partners) + 1),
                    "cdr3_alpha": trow.get("cdr3a") or trow.get("cdr3_alpha"),
                    "cdr3_beta": trow.get("cdr3b") or trow.get("cdr3_beta"),
                    "binding_score": float(raw_bs or 0.0),
                    "model_version": str(row.get("model_version") or "Agentic-TPH-ESM2-150M"),
                    "evidence_status": "model_predicted_not_wet_lab_measured",
                }
                for gene_key in (
                    "trav",
                    "traj",
                    "trbv",
                    "trbj",
                    "alpha_aa",
                    "beta_aa",
                    "full_alpha_sequence",
                    "full_beta_sequence",
                ):
                    if trow.get(gene_key):
                        partner_entry[gene_key] = trow[gene_key]
                partners.append(partner_entry)
            for tid_key in (ctid, alt_tid):
                if tid_key and tid_key in ws.targets:
                    for dist_key in ("score_histogram_50bins", "score_p50", "score_p95"):
                        if row.get(dist_key) is not None:
                            ws.targets[tid_key][dist_key] = row[dist_key]
            if ctid:
                ws.tcr_partners_by_target[ctid] = partners
            if alt_tid and alt_tid not in ws.tcr_partners_by_target:
                ws.tcr_partners_by_target[alt_tid] = partners

    complete_authors = sum(
        1 for r in ws.researchers.values() if all(t in ws.embeddings for t in r.history_target_ids)
    )
    ws.inspected = True
    return {
        "status": "ok",
        "candidate_target_count": len(ws.targets),
        "mhc_domain_counts": dict(sorted(domain_counts.items())),
        "researcher_count": len(ws.researchers),
        "history_vector_complete_researchers": complete_authors,
        "known_paper_count": len(ws.known_papers),
        "embedding_source": ws.embedding_source,
        "tcr_partner_covered_targets": len(ws.tcr_partners_by_target),
        "sample_researcher_ids": sorted(ws.researchers)[:10],
        "continual_state": {
            "prior_profile_count": len(ws.prior_profiles),
            "prior_brief_count": len(ws.prior_brief_targets),
            "stale_or_updated_researcher_ids": ws.stale_researcher_ids[:25],
            "stale_or_updated_count": len(ws.stale_researcher_ids),
            "feedback_researcher_ids": sorted(ws.feedback_by_researcher),
            "ingested_from_curator": bool(ingest_info),
        },
    }

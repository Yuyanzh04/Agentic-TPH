"""Unified checkpoint resolution, state-dict normalization, and contract helpers."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any


def _clean_optional_path_str(raw: Any) -> str:
    if raw is None:
        return ""
    s = str(raw).strip()
    if s.lower() in {"", "none", "null"}:
        return ""
    return s


def _resolve_relative_candidate(raw: str, base_dirs: tuple[Path, ...]) -> Path | None:
    p = Path(raw).expanduser()
    probes = (p,) if p.is_absolute() else tuple(d / p for d in base_dirs) + (p,)
    for probe in probes:
        if probe.is_file():
            return probe.resolve()
    return None


def resolve_checkpoint(
    path: str | Path,
    *,
    purpose: str = "best",
    parsed_result: Mapping[str, Any] | None = None,
) -> Path | None:
    """Resolve a checkpoint file from a file or run directory.

    Args:
        path: Checkpoint ``.pt`` file or run/checkpoint directory.
        purpose: ``"best"`` (prefers ``training_result.json["best_checkpoint"]``,
            ``best.pt``, then newest non-``last.pt``) or ``"resume"`` (prefers
            ``last.pt``, then newest epoch ``*.pt``).
        parsed_result: Optional already-loaded ``training_result.json`` mapping.
    """
    if purpose not in {"best", "resume"}:
        raise ValueError(f"unsupported checkpoint purpose {purpose!r}; expected 'best' or 'resume'")
    target = Path(path).expanduser()
    if target.is_file():
        return target.resolve()
    if not target.is_dir():
        return None

    search_dirs: list[Path] = [target]
    ckpt_sub = target / "checkpoints"
    if ckpt_sub.is_dir():
        search_dirs.append(ckpt_sub)
    base_dirs = tuple(search_dirs)

    if purpose == "best":
        result_objs: list[Mapping[str, Any]] = []
        if isinstance(parsed_result, Mapping):
            result_objs.append(parsed_result)
        for d in search_dirs:
            tr_json = d / "training_result.json"
            if tr_json.is_file():
                try:
                    obj = json.loads(tr_json.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(obj, Mapping):
                    result_objs.append(obj)
        for obj in result_objs:
            best_raw = _clean_optional_path_str(obj.get("best_checkpoint"))
            if best_raw:
                found = _resolve_relative_candidate(best_raw, base_dirs)
                if found is not None:
                    return found
            epochs = obj.get("epochs")
            if isinstance(epochs, list):
                for ep in reversed(epochs):
                    if isinstance(ep, Mapping):
                        ep_raw = _clean_optional_path_str(ep.get("checkpoint"))
                        if ep_raw:
                            found = _resolve_relative_candidate(ep_raw, base_dirs)
                            if found is not None:
                                return found
        for d in search_dirs:
            best_pt = d / "best.pt"
            if best_pt.is_file():
                return best_pt.resolve()
        non_last: list[Path] = []
        for d in search_dirs:
            non_last.extend(p for p in d.glob("*.pt") if p.is_file() and p.name != "last.pt")
        if non_last:
            non_last.sort(key=lambda p: p.stat().st_mtime)
            return non_last[-1].resolve()
        return None

    # purpose == "resume"
    for d in search_dirs:
        last_pt = d / "last.pt"
        if last_pt.is_file():
            return last_pt.resolve()
    epoch_pts: list[Path] = []
    for d in search_dirs:
        epoch_pts.extend(p for p in d.glob("*epoch*.pt") if p.is_file())
    if not epoch_pts:
        for d in search_dirs:
            epoch_pts.extend(p for p in d.glob("*.pt") if p.is_file())
    if epoch_pts:
        epoch_pts.sort(key=lambda p: p.stat().st_mtime)
        return epoch_pts[-1].resolve()
    return None


def normalize_state_dict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a model state dict and strip leading DDP ``module.`` prefixes."""
    raw_state = payload.get("state_dict", payload) if isinstance(payload, Mapping) else payload
    if not isinstance(raw_state, Mapping):
        raise TypeError("checkpoint payload does not contain a state_dict mapping")
    return {
        (k[len("module.") :] if str(k).startswith("module.") else str(k)): v
        for k, v in raw_state.items()
    }


def infer_checkpoint_contract(payload: Mapping[str, Any]) -> str:
    """Resolve input contract version stored in a checkpoint (defaults to ``'legacy'``)."""
    val = (
        str(payload.get("input_contract_version") or "").strip()
        if isinstance(payload, Mapping)
        else ""
    )
    return val or "legacy"

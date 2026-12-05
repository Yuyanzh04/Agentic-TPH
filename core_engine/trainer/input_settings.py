"""Default Trainer sequence input widths and capability filtering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PEPTIDE_CLASS_I = 13
PEPTIDE_CLASS_II = 30
MHC_PSEUDO_LENGTH = 34
CDR3_CHAIN_LENGTH = 28
VARIABLE_DOMAIN_LENGTH = 127
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Default peptide length bounds keyed by MHC class: MHC class I uses a closed
# binding groove (8-13 aa), whereas MHC class II uses an open groove (up to 30 aa).
CLASS_PEPTIDE_LIMITS: dict[str, tuple[int, int]] = {
    "I": (8, PEPTIDE_CLASS_I),
    "II": (0, PEPTIDE_CLASS_II),
}


def tcr_input_length(level: str) -> int:
    """Return CDR3 width (28) for Levels I-III or variable-domain width (127) for Level IV."""
    if str(level) in {"4", "IV"}:
        return VARIABLE_DOMAIN_LENGTH
    if str(level) in {"3", "III"}:
        return CDR3_CHAIN_LENGTH
    if str(level) in {"1", "2", "I", "II"}:
        return CDR3_CHAIN_LENGTH
    raise ValueError(f"unsupported level: {level}")


@dataclass(frozen=True)
class CapabilityCaps:
    """Model input sequence-length bounds for workspace materialization."""

    peptide_max: int = PEPTIDE_CLASS_I
    hla_length: int = MHC_PSEUDO_LENGTH
    chain_max: int = CDR3_CHAIN_LENGTH
    peptide_min: int = 8

    @classmethod
    def for_level(
        cls, level: str, *, mhc_class: str = "I", peptide_max: int | None = None
    ) -> "CapabilityCaps":
        try:
            low, high = CLASS_PEPTIDE_LIMITS[str(mhc_class)]
        except KeyError as exc:
            raise ValueError(f"unsupported MHC class: {mhc_class!r}") from exc
        if level in {"1", "2", "3", "I", "II", "III"}:
            chain_max = CDR3_CHAIN_LENGTH
        elif level in {"4", "IV"}:
            chain_max = VARIABLE_DOMAIN_LENGTH
        else:
            raise ValueError(f"unsupported level: {level}")
        return cls(
            peptide_max=high if peptide_max is None else peptide_max,
            chain_max=chain_max,
            peptide_min=low,
        )


def apply_capability_filter(
    frame: pd.DataFrame, caps: CapabilityCaps
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Drop rows the backend cannot represent and report why, per reason."""
    chains = frame["ab"].str.split("/", n=1)
    alpha, beta = chains.str[0], chains.str[-1]
    reasons: dict[str, pd.Series] = {
        "peptide_too_long": frame["pep"].str.len() > caps.peptide_max,
        "peptide_too_short": frame["pep"].str.len() < caps.peptide_min,
        "peptide_not_amino_acid": ~frame["pep"].map(lambda s: bool(s) and set(s) <= STANDARD_AA),
        "hla_length_mismatch": frame["hla"].str.len() != caps.hla_length,
        "alpha_too_long": alpha.str.len() > caps.chain_max,
        "beta_too_long": beta.str.len() > caps.chain_max,
        "chain_missing": (alpha.str.len() == 0)
        | (beta.str.len() == 0)
        | (frame["ab"].str.count("/") != 1),
    }
    if caps.chain_max == VARIABLE_DOMAIN_LENGTH:
        reasons["alpha_not_variable_domain"] = (alpha.str.len() > 0) & (alpha.str.len() < 70)
        reasons["beta_not_variable_domain"] = (beta.str.len() > 0) & (beta.str.len() < 70)
    excluded = np.zeros(len(frame), dtype=bool)
    counts: dict[str, int] = {}
    for name, mask in reasons.items():
        counts[name] = int(mask.sum())
        excluded |= mask.to_numpy()
    audit = frame.loc[excluded].copy()
    for name, mask in reasons.items():
        audit[name] = mask.loc[excluded].to_numpy()
    return frame.loc[~excluded].reset_index(drop=True), audit, counts


def write_capability_audit(audit: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Write rows excluded by the capability filter alongside per-reason summary counts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(path, index=False)
    return {"path": str(path), "rows": int(len(audit))}


@dataclass(frozen=True)
class WorkspaceInputs:
    """Resolved widths shared by preparation and execution of pseudo-MHC models."""

    pep_max_len: int = PEPTIDE_CLASS_I
    class_ii_pep_max_len: int = PEPTIDE_CLASS_II
    cdr3_max_len: int = CDR3_CHAIN_LENGTH
    variable_max_len: int = VARIABLE_DOMAIN_LENGTH
    hla_max_len: int = MHC_PSEUDO_LENGTH

    def __post_init__(self) -> None:
        if any(value <= 0 for value in asdict(self).values()):
            raise ValueError("input lengths must be positive")
        if self.hla_max_len != MHC_PSEUDO_LENGTH:
            raise ValueError("34-residue MHC pseudosequence workspaces require hla_max_len=34")
        if self.class_ii_pep_max_len < self.pep_max_len:
            raise ValueError(
                "class II peptide width must cover the class I width in mixed combinations"
            )

    @classmethod
    def from_args(cls, args: Any) -> "WorkspaceInputs":
        return cls(
            **{
                name: getattr(args, name, field.default)
                for name, field in cls.__dataclass_fields__.items()
            }
        )

    def peptide_width(self, mhc_class: str = "I") -> int:
        if mhc_class not in {"I", "II"}:
            raise ValueError(f"unsupported MHC class: {mhc_class}")
        return self.class_ii_pep_max_len if mhc_class == "II" else self.pep_max_len

    def chain_width(self, level: str) -> int:
        if str(level) in {"4", "IV"}:
            return self.variable_max_len
        if str(level) in {"3", "III"}:
            return self.cdr3_max_len
        raise ValueError(f"unsupported workspace level: {level}")

    def capabilities(self, level: str, mhc_class: str = "I") -> CapabilityCaps:
        return CapabilityCaps(
            peptide_max=self.peptide_width(mhc_class),
            peptide_min=8 if mhc_class == "I" else 0,
            chain_max=self.chain_width(level),
            hla_length=self.hla_max_len,
        )

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def add_workspace_input_arguments(parser: Any) -> None:
    """Expose tunable widths and the fixed pseudo-MHC representation explicitly."""
    parser.add_argument("--pep-max-len", type=int, default=PEPTIDE_CLASS_I)
    parser.add_argument("--class-ii-pep-max-len", type=int, default=PEPTIDE_CLASS_II)
    parser.add_argument("--cdr3-max-len", type=int, default=CDR3_CHAIN_LENGTH)
    parser.add_argument("--variable-max-len", type=int, default=VARIABLE_DOMAIN_LENGTH)
    parser.add_argument(
        "--hla-max-len",
        type=int,
        choices=[MHC_PSEUDO_LENGTH],
        default=MHC_PSEUDO_LENGTH,
        help="MHC binding-groove pseudosequence width (fixed at 34)",
    )


def release_manifest_identity(root: Any) -> dict[str, Any] | None:
    """Record the release content version, since its directory stays unchanged."""
    import hashlib
    import json

    if root is None:
        return None
    manifest = Path(root) / "release.json"
    if not manifest.is_file():
        return None
    content = manifest.read_bytes()
    data = json.loads(content)
    return {
        "sha256": hashlib.sha256(content).hexdigest(),
        "updated_at": data.get("updated_at_utc", data.get("updated_at")),
    }


def validate_workspace_configuration(
    root: Any, inputs: WorkspaceInputs, dataset_paths: dict[str, Any]
) -> None:
    """Prevent combining prepared data with a new filter width or source location."""
    import json

    root_p = Path(root)
    report_path = root_p / "prepare_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            report.get("input_settings") != inputs.to_dict()
            or report.get("dataset_paths") != dataset_paths
        ):
            raise ValueError(
                f"{report_path}: input settings or dataset paths differ; prepare a new workspace root"
            )
    for r_path in root_p.glob("*/workspace_report.json"):
        report = json.loads(r_path.read_text(encoding="utf-8"))
        if report.get("input_settings") != inputs.to_dict():
            raise ValueError(
                f"{r_path}: input settings differ or are missing; prepare a new workspace root"
            )

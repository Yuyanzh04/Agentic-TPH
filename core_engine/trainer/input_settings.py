"""Default Trainer sequence input widths (padded without silent truncation)."""

from dataclasses import asdict, dataclass

PEPTIDE_CLASS_I = 13
PEPTIDE_CLASS_II = 30
MHC_PSEUDO_LENGTH = 34
CDR3_CHAIN_LENGTH = 28
VARIABLE_DOMAIN_LENGTH = 127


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
class WorkspaceInputs:
    """Resolved widths shared by preparation and execution of pseudo-MHC experiments."""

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
    def from_args(cls, args):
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

    def capabilities(self, level: str, mhc_class: str = "I"):
        from .data.increment_workspaces import CapabilityCaps

        return CapabilityCaps(
            peptide_max=self.peptide_width(mhc_class),
            peptide_min=8 if mhc_class == "I" else 0,
            chain_max=self.chain_width(level),
            hla_length=self.hla_max_len,
        )

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def add_workspace_input_arguments(parser) -> None:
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


def release_manifest_identity(root) -> dict | None:
    """Record the release content version, since its directory stays unchanged."""
    import hashlib
    import json
    from pathlib import Path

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


def validate_workspace_configuration(root, inputs: WorkspaceInputs, dataset_paths: dict) -> None:
    """Prevent combining prepared data with a new filter width or source location."""
    import json
    from pathlib import Path

    root = Path(root)
    report_path = root / "prepare_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            report.get("input_settings") != inputs.to_dict()
            or report.get("dataset_paths") != dataset_paths
        ):
            raise ValueError(
                f"{report_path}: input settings or dataset paths differ; prepare a new workspace root"
            )
    for report_path in root.glob("*/workspace_report.json"):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("input_settings") != inputs.to_dict():
            raise ValueError(
                f"{report_path}: input settings differ or are missing; prepare a new workspace root"
            )

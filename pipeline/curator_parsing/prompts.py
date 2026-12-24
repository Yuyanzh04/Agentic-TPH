"""Curator reading guides with a shared scientific label contract.

The overview and authoritative label section load at startup. Detailed guides
are optional references selected only when a format-specific operation needs them.
"""

from __future__ import annotations

from pathlib import Path

_GUIDE_ROOT = Path(__file__).with_name("guides")

# Keep metadata short. Guide text loads only after the agent selects a source task.
guide_catalog = {
    "overview": {
        "file": "overview.md",
        "description": "Optional overview: choose relevant sources, extract supported facts, and deliver directly.",
        "tools": [
            "assess_sources",
            "read_memory",
            "lookup_error_guidance",
            "update_notebook",
            "record_facts",
            "set_record_contract",
        ],
    },
    "table": {
        "file": "tables.md",
        "description": "Useful operations for reading relevant native tables and copying selected rows.",
        "tools": [
            "read_table",
            "inspect_table",
            "read_table_report",
            "read_rows",
            "collect_table",
            "collect_table_blocks",
        ],
    },
    "text": {
        "file": "text.md",
        "description": "Useful operations for finding source passages and reading embedded objects when they contain requested information.",
        "tools": [
            "search_source_text",
            "read_text",
            "read_table",
            "render_region",
            "read_memory",
            "assess_sources",
        ],
    },
    "pdf": {
        "file": "pdf.md",
        "description": "Useful operations for reading relevant PDF text, tables, and figures.",
        "tools": [
            "search_source_text",
            "read_text",
            "read_memory",
            "assess_sources",
            "render_region",
            "inspect_glyph",
            "read_table",
        ],
    },
    "image": {
        "file": "images.md",
        "description": "Useful operations for reading relevant PDF figures, scanned tables, and images.",
        "tools": [
            "render_region",
            "select_images",
            "read_image",
            "collect_image",
            "inspect_glyph",
            "transcribe_region",
            "read_transcription",
        ],
    },
    "script": {
        "file": "scripts.md",
        "description": "Reference for using a sandbox script when a calculation or transform is useful.",
        "tools": ["inspect_environment", "write_code", "run_code", "read_workspace"],
    },
    "archive": {
        "file": "archives.md",
        "description": "Operations for opening archives when their contents may contain requested evidence.",
        "tools": ["unzip_source", "assess_sources"],
    },
    "evidence": {
        "file": "evidence.md",
        "description": "Reference for source-grounded field mappings, labels, and relevant conflicts.",
        "tools": [
            "record_facts",
            "set_record_contract",
            "strict_requirements",
            "defer_review",
            "lookup_error_guidance",
        ],
    },
}
GUIDE_CATALOG = guide_catalog


def get_reading_guide(kind: str) -> str:
    """Load one whitelisted reader guide from the package directory.

    Args:
        kind: One of ``table``, ``text``, ``pdf``, ``image``, ``script``, ``archive``,
            ``evidence``, or ``overview``.

    Raises:
        ValueError: If ``kind`` is not a supported guide name.
        FileNotFoundError: If a declared guide is missing from the checkout.
    """
    if kind not in guide_catalog:
        available = ", ".join(sorted(guide_catalog))
        raise ValueError(f"Unknown reading guide {kind!r}; choose one of: {available}")
    path = _GUIDE_ROOT / guide_catalog[kind]["file"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Curator reading guide is missing for {kind!r}: {path}. "
            "Restore the corresponding pipeline/curator_parsing/guides Markdown file."
        )
    try:
        guide = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OSError(f"Cannot read Curator reading guide {kind!r}: {path}") from exc
    if kind == "overview":
        return guide + "\n\n" + get_label_contract()
    return guide


# Detailed reader guides load on request; the label contract loads at startup.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_DATA_CONTRACT_PATH = _REPOSITORY_ROOT / "docs" / "curator" / "data_contract.md"
_PACKAGED_DATA_CONTRACT_PATH = _GUIDE_ROOT / "data_contract.md"
_LABEL_CONTRACT_SECTIONS = (
    ("## 结果类型与标签", "### 存储与发布映射"),
    ("## Outcome Types and Labels", "### Storage and Release Mapping"),
)


def _extract_label_section(contract: str) -> str | None:
    for start_marker, end_marker in _LABEL_CONTRACT_SECTIONS:
        start = contract.find(start_marker)
        if start < 0:
            continue
        end = contract.find(end_marker, start + len(start_marker))
        if end >= 0:
            return contract[start:end].strip()
    return None


def get_label_contract() -> str:
    """Load the authoritative label policy from the repo docs or packaged guide fallback."""
    candidates = (_DATA_CONTRACT_PATH, _PACKAGED_DATA_CONTRACT_PATH)
    last_error: Exception | None = None
    for path in candidates:
        if not path.is_file():
            continue
        try:
            contract = path.read_text(encoding="utf-8")
        except OSError as exc:
            last_error = exc
            continue
        section = _extract_label_section(contract)
        if section is not None:
            return section
        last_error = ValueError(
            f"Curator data contract is missing the bounded label section: {path}"
        )
    if isinstance(last_error, ValueError):
        raise last_error
    raise OSError(
        f"Cannot read Curator label contract from any candidate: {candidates}"
    ) from last_error


# This text is read at process start so collection and source verification use
# the same live section without a second policy copy in prompt files.
SYSTEM = get_reading_guide("overview")

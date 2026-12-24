"""Task-scoped input policy; skipping is distinct from a supported reader failure."""

from pathlib import PurePosixPath

TEXT_FORMATS = {"xml", "jats", "nxml", "html", "htm", "xhtml", "txt", "md", "json", "jsonl", "seq"}
TABLE_FORMATS = {"xlsx", "xlsm", "xls", "csv", "tsv"}
IMAGE_FORMATS = {"png", "jpg", "jpeg", "tif", "tiff", "webp"}
ARCHIVE_FORMATS = {"zip", "tar", "tar.gz", "gzip", "7z", "rar", "unsupported_zip"}
SUPPORTED_FORMATS = (
    TEXT_FORMATS | TABLE_FORMATS | IMAGE_FORMATS | ARCHIVE_FORMATS | {"pdf", "docx", "pptx"}
)
DEFAULT_SKIPS = {
    "gif": "preview_image_excluded",  # Publisher HTML previews ship low-res GIFs beside full-res figures.
    "avi": "video_outside_extraction_scope",
    "mp4": "video_outside_extraction_scope",
    "mov": "video_outside_extraction_scope",
    "webm": "video_outside_extraction_scope",
    "fcs": "raw_experiment_outside_extraction_scope",
    "ab1": "raw_experiment_outside_extraction_scope",
    "emf": "unsupported_vector_renderer",
    "wmf": "unsupported_vector_renderer",
}


def skip_reason(source_format: str) -> str | None:
    """Return a policy reason, without labeling readable sources as biologically empty."""
    fmt = source_format.lower().lstrip(".")
    return DEFAULT_SKIPS.get(fmt) or (
        None if fmt in SUPPORTED_FORMATS else "unsupported_source_format"
    )


def early_skip_format(name: str) -> str | None:
    """Avoid opening explicitly excluded files, including archive members."""
    suffix = PurePosixPath(name.lower()).suffix.lstrip(".")
    return suffix if suffix in DEFAULT_SKIPS else None

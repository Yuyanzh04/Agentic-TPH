"""Capability-oriented source tools for one article-scoped Curator session.

This module owns deterministic source navigation and materialization only.  An
agent may call the tools repeatedly and choose its next read; this module does
not implement a fixed eight-stage article workflow or scientific labeling.
"""

from __future__ import annotations

import base64
import json
import posixpath
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote
from xml.etree import ElementTree as ET

from ..contracts import ModuleInput, ModuleResult
from .file_tools import ArticleScopedFileTools, AssetRef
from .format_policy import (
    IMAGE_FORMATS as _IMAGE_FORMATS,
)
from .format_policy import (
    TABLE_FORMATS as _TABLE_FORMATS,
)
from .format_policy import (
    TEXT_FORMATS as _TEXT_FORMATS,
)
from .format_policy import (
    skip_reason,
)
from .materialization import _id
from .runtime_manifest import SourceError, build_source_manifest, write_source_manifest
from .source_reader import (
    UnreadableAsset as UnreadableAsset,
    UnsupportedAssetFormat as UnsupportedAssetFormat,
    open_source_reader,
)

_PPTX_SUFFIX = ".pptx"
_CAPTION_RE = re.compile(r"(?im)^\s*((?:supplementary\s+)?(?:table|fig(?:ure)?)\s+[s\w.-]+[^\n]*)")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            value = json.loads(line)
            if isinstance(value, Mapping):
                rows.append(dict(value))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(dict(row), ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _cursor(unit_id: str, offset: int) -> str:
    raw = json.dumps({"unit_id": unit_id, "offset": int(offset)}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(value: str | None) -> tuple[str | None, int]:
    if not value:
        return None, 0
    try:
        padded = value + "=" * (-len(value) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded).decode())
        return str(data["unit_id"]), int(data["offset"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SourceError("invalid text cursor") from exc


def _member_name(path: str | None) -> str:
    return str(path or "").split("::")[-1].casefold()


def _is_pptx_asset(row: Mapping[str, Any]) -> bool:
    member = str(row.get("member_path") or "").casefold()
    name = str(row.get("original_filename") or "").casefold()
    fmt = str(row.get("source_format") or "").casefold()
    media = str(row.get("media_type") or "").casefold()
    return (
        member.endswith(_PPTX_SUFFIX)
        or name.endswith(_PPTX_SUFFIX)
        or fmt == "pptx"
        or "presentationml.presentation" in media
    )


def _is_pptx_child(row: Mapping[str, Any], parents: set[str]) -> bool:
    aid = str(row.get("asset_id") or "")
    return any(aid.startswith(parent + "::") for parent in parents)


def _xml_text(node: ET.Element, ns: Mapping[str, str]) -> str:
    from .native_literals import extract_pptx_runs

    return extract_pptx_runs(node).text


@dataclass
class SourceTools:
    """Deterministic, article-scoped tools used by the agent."""

    article_id: str
    inventory: list[dict[str, Any]]
    output_dir: Path
    routing: list[dict[str, Any]]

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.scratch = self.output_dir / ".source-scratch"
        self.scratch.mkdir(parents=True, exist_ok=True)
        self._units: list[dict[str, Any]] = []
        self._objects: list[dict[str, Any]] = []
        self._profiles: list[dict[str, Any]] = []
        self._unresolved: list[dict[str, Any]] = []
        self._skipped: list[dict[str, Any]] = []
        self._tools = ArticleScopedFileTools(
            {"article": {"article_id": self.article_id}, "assets": self.inventory},
            article_id=self.article_id,
            temp_root=self.scratch,
        )
        self._asset_by_key = {
            (str(row.get("asset_id") or ""), row.get("member_path")): row
            for row in self.inventory
            if row.get("asset_id")
        }

    @property
    def units(self) -> list[dict[str, Any]]:
        return self._units

    @property
    def objects(self) -> list[dict[str, Any]]:
        return self._objects

    def _asset(self, row: Mapping[str, Any]) -> AssetRef:
        return self._tools._asset(str(row["asset_id"]), row.get("member_path"))

    def _source(self, row: Mapping[str, Any]) -> Path:
        return self._tools._source(self._asset(row))

    def _add_object(
        self, row: Mapping[str, Any], kind: str, locator: Mapping[str, Any], **extra: Any
    ) -> str:
        object_id = _id(
            "object",
            self.article_id,
            row.get("asset_id"),
            row.get("member_path"),
            kind,
            *(
                locator.get(key)
                for key in ("sheet", "page", "frame", "block_index", "slide", "media_member")
            ),
        )
        existing = next((item for item in self._objects if item["object_id"] == object_id), None)
        if existing is None:
            self._objects.append(
                {
                    "schema_version": 1,
                    "article_id": self.article_id,
                    "object_id": object_id,
                    "object_key": object_id,
                    "object_type": kind,
                    "source_format": row.get("source_format"),
                    "asset_id": row.get("asset_id"),
                    "member_path": row.get("member_path"),
                    "locator": dict(locator),
                    **extra,
                }
            )
        return object_id

    def _add_unit(
        self,
        row: Mapping[str, Any],
        object_id: str,
        unit_type: str,
        locator: Mapping[str, Any],
        *,
        text: str = "",
        content_path: str | None = None,
        source_role: str | None = None,
        **extra: Any,
    ) -> str:
        unit_id = _id("unit", object_id, unit_type)
        if any(item["unit_id"] == unit_id for item in self._units):
            return unit_id
        evidence = {"source_unit_id": unit_id, "locator": dict(locator), "evidence_type": "source"}
        value = {
            "schema_version": 1,
            "article_id": self.article_id,
            "asset_id": row.get("asset_id"),
            "member_path": row.get("member_path"),
            "object_id": object_id,
            "unit_id": unit_id,
            "unit_type": unit_type,
            "unit_role": source_role or unit_type,
            "kind": unit_type,
            "text": text,
            "locator": dict(locator),
            "evidence_refs": [evidence],
            "source_format": row.get("source_format"),
        }
        if content_path:
            value["content_path"] = content_path
        value.update(extra)
        self._units.append(value)
        return unit_id

    def _read_pdf(self, row: Mapping[str, Any]) -> None:
        try:
            from .fulltext import load_document_text

            document = load_document_text(
                self._source(row),
                self.scratch / "fulltext",
                cache_key=f"{row.get('asset_id')}::{row.get('member_path') or ''}",
                source_stat_path=Path(str(row.get("source_path") or self._source(row))),
            )
            locator = {
                "asset_id": row["asset_id"],
                "member_path": row.get("member_path"),
                "source_path": row.get("source_path"),
                "source_format": "pdf",
                "char_span": [0, document.char_length],
            }
            object_id = self._add_object(row, "document", locator, page_count=len(document.pages))
            self._add_unit(
                row,
                object_id,
                "native_text",
                locator,
                text="",
                source_role="native_text",
                unit_role="document_source",
                kind="pdf_document",
                char_length=document.char_length,
                page_count=len(document.pages),
                document_text_path=str(document.text_path),
                extraction_path="cached_fulltext",
                mechanism="native_pdf_text_extraction",
            )
            self._profiles.append(
                {
                    "article_id": self.article_id,
                    "object_id": object_id,
                    "kind": "document",
                    "source_format": "pdf",
                    "locator": locator,
                    "unit_ids": [u["unit_id"] for u in self._units if u["object_id"] == object_id],
                }
            )
        except Exception as exc:
            self._unresolved.append(
                {
                    "asset_id": row.get("asset_id"),
                    "member_path": row.get("member_path"),
                    "reason": "pdf_read_failed",
                    "error": str(exc),
                }
            )

    def _read_docx(self, row: Mapping[str, Any]) -> None:
        try:
            with zipfile.ZipFile(self._source(row)) as archive:
                root = ET.fromstring(archive.read("word/document.xml"))
                ns = {
                    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
                    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
                    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
                    "v": "urn:schemas-microsoft-com:vml",
                }
                rels = (
                    ET.fromstring(archive.read("word/_rels/document.xml.rels"))
                    if "word/_rels/document.xml.rels" in archive.namelist()
                    else []
                )
                targets = {
                    r.get("Id"): posixpath.normpath(posixpath.join("word", r.get("Target", "")))
                    for r in rels
                    if r.get("TargetMode") != "External"
                }
                blocks = root.findall("./w:body/*", ns)
                paragraph_ids, media = {}, []
                for block_index, child in enumerate(blocks, 1):
                    tag = child.tag.rsplit("}", 1)[-1]
                    locator = {
                        "asset_id": row["asset_id"],
                        "member_path": row.get("member_path"),
                        "sheet": "document",
                        "block_index": block_index,
                    }
                    from .native_literals import extract_docx_runs

                    literal = extract_docx_runs(child)
                    text = literal.text
                    if tag == "p" and text:
                        kind = "caption" if _CAPTION_RE.search(text) else "native_text"
                        oid = self._add_object(row, "paragraph", locator)
                        paragraph_ids[block_index] = self._add_unit(
                            row,
                            oid,
                            kind,
                            locator,
                            text=text,
                            source_role="native_caption" if kind == "caption" else "native_text",
                            raw_transcription=literal.as_dict(),
                        )
                    elif tag == "tbl":
                        cell_literals = [
                            [extract_docx_runs(cell).as_dict() for cell in tr.findall("./w:tc", ns)]
                            for tr in child.findall("./w:tr", ns)
                        ]
                        values = [[cell["text"] for cell in tr] for tr in cell_literals]
                        dims = {"rows": len(values), "columns": max(map(len, values), default=0)}
                        oid = self._add_object(row, "table", locator, dimensions=dims)
                        self._add_unit(
                            row,
                            oid,
                            "table",
                            locator,
                            text="\n".join("\t".join(v) for v in values),
                            source_role="native_table",
                            rows=values,
                            dimensions=dims,
                            raw_cells=cell_literals,
                        )
                    refs = [n.get("{" + ns["r"] + "}embed") for n in child.findall(".//a:blip", ns)]
                    refs += [
                        n.get("{" + ns["r"] + "}id") for n in child.findall(".//v:imagedata", ns)
                    ]
                    for rid in dict.fromkeys(refs):
                        member = targets.get(rid)
                        if not member or member not in archive.namelist():
                            self._unresolved.append(
                                {
                                    "asset_id": row["asset_id"],
                                    "block_index": block_index,
                                    "reason": "docx_image_target_unavailable",
                                    "relationship_id": rid,
                                }
                            )
                            continue
                        if reason := skip_reason(Path(member).suffix.lstrip(".")):
                            self._skipped.append(
                                {
                                    "asset_id": row["asset_id"],
                                    "member_path": row.get("member_path"),
                                    "media_member": member,
                                    "reason": reason,
                                    "status": "skipped",
                                }
                            )
                            continue
                        target = (
                            self.output_dir
                            / "media"
                            / f"{quote(str(row['asset_id']), safe='-_.~')}-{block_index}-{Path(member).name}"
                        )
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.read(member))
                        media.append((block_index, locator, member, target))
                for index, (block, locator, member, target) in enumerate(media):
                    start = media[index - 1][0] if index else 0
                    end = media[index + 1][0] if index + 1 < len(media) else len(blocks) + 1
                    nearby = [uid for n, uid in paragraph_ids.items() if start < n < end]
                    context = "\n".join(
                        f"[Document block {u['locator']['block_index']}; {'before' if u['locator']['block_index'] < block else 'after'} image] {u['text']}"
                        for u in self._units
                        if u["unit_id"] in nearby
                    )
                    loc = {**locator, "media_member": member, "frame": 1}
                    oid = self._add_object(row, "media", loc, source_media=member)
                    self._add_unit(
                        row,
                        oid,
                        "image",
                        loc,
                        text=context,
                        content_path=str(target),
                        source_role="original_image",
                        adjacent_text_unit_ids=nearby,
                        context_binding="Neighboring original paragraphs, NOT an assigned caption. Tables may have titles before the image and figures captions after it. Match the image's visible content/title before assigning any neighboring text.",
                    )
                if not blocks:
                    self._unresolved.append(
                        {"asset_id": row["asset_id"], "reason": "docx_has_no_body_blocks"}
                    )
        except Exception as exc:
            self._unresolved.append(
                {
                    "asset_id": row.get("asset_id"),
                    "member_path": row.get("member_path"),
                    "reason": "docx_read_failed",
                    "error": str(exc),
                }
            )

    def _read_pptx(self, row: Mapping[str, Any]) -> None:
        try:
            path = self._source(row)
            with zipfile.ZipFile(path) as archive:
                names = set(archive.namelist())
                slides = sorted(
                    (name for name in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
                    key=lambda name: int(re.search(r"(\d+)", name).group(1)),
                )
                rel_ns = {"rel": "http://schemas.openxmlformats.org/package/2006/relationships"}
                for slide_name in slides:
                    slide_number = int(re.search(r"(\d+)", slide_name).group(1))
                    slide_locator = {
                        "asset_id": row["asset_id"],
                        "member_path": row.get("member_path"),
                        "slide": slide_number,
                        "member": slide_name,
                    }
                    root = ET.fromstring(archive.read(slide_name))
                    from .native_literals import extract_pptx_runs

                    literal = extract_pptx_runs(root)
                    text = literal.text
                    object_id = self._add_object(row, "slide", slide_locator, slide=slide_number)
                    text_id = self._add_unit(
                        row,
                        object_id,
                        "native_text",
                        slide_locator,
                        text=text,
                        source_role="native_text",
                        raw_transcription=literal.as_dict(),
                    )
                    if _CAPTION_RE.search(text):
                        self._add_unit(
                            row,
                            object_id,
                            "caption",
                            {**slide_locator, "caption": True},
                            text=text,
                            source_role="native_caption",
                            caption_for=text_id,
                            raw_transcription=literal.as_dict(),
                        )
                    rel_name = f"ppt/slides/_rels/slide{slide_number}.xml.rels"
                    media_names: list[str] = []
                    if rel_name in names:
                        rel_root = ET.fromstring(archive.read(rel_name))
                        for rel in rel_root.findall("./rel:Relationship", rel_ns):
                            target = str(rel.get("Target") or "")
                            if "/media/" in target:
                                media_names.append(
                                    posixpath.normpath(posixpath.join("ppt/slides", target))
                                )
                    for media_name in sorted(set(media_names)):
                        if media_name not in names:
                            self._unresolved.append(
                                {
                                    "asset_id": row.get("asset_id"),
                                    "slide": slide_number,
                                    "reason": "pptx_media_target_missing",
                                    "member": media_name,
                                }
                            )
                            continue
                        suffix = Path(media_name).suffix.casefold().lstrip(".")
                        if reason := skip_reason(suffix):
                            self._skipped.append(
                                {
                                    "asset_id": row["asset_id"],
                                    "member_path": row.get("member_path"),
                                    "media_member": media_name,
                                    "reason": reason,
                                    "status": "skipped",
                                }
                            )
                            continue
                        target = (
                            self.output_dir
                            / "media"
                            / f"{quote(str(row.get('asset_id')), safe='-_.~')}-{slide_number}-{quote(Path(media_name).name, safe='-_.~')}"
                        )
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.read(media_name))
                        media_locator = {
                            **slide_locator,
                            "media_member": media_name,
                            "media_type": suffix,
                        }
                        media_object = self._add_object(
                            row, "media", media_locator, slide=slide_number, source_media=media_name
                        )
                        self._add_unit(
                            row,
                            media_object,
                            "image",
                            media_locator,
                            content_path=str(target),
                            source_role="original_image",
                            caption_unit_ids=[text_id],
                        )
                if not slides:
                    self._unresolved.append(
                        {
                            "asset_id": row.get("asset_id"),
                            "member_path": row.get("member_path"),
                            "reason": "pptx_has_no_slides",
                        }
                    )
        except Exception as exc:
            self._unresolved.append(
                {
                    "asset_id": row.get("asset_id"),
                    "member_path": row.get("member_path"),
                    "reason": "pptx_read_failed",
                    "error": str(exc),
                }
            )

    def _read_table(self, row: Mapping[str, Any]) -> None:
        try:
            reader = open_source_reader(self._source(row), deterministic_only=True)
            for sheet in reader.sheet_names():
                rows, columns = reader.dimensions(sheet)
                locator = {
                    "asset_id": row["asset_id"],
                    "member_path": row.get("member_path"),
                    "sheet": str(sheet),
                }
                object_id = self._add_object(
                    row, "table", locator, dimensions={"rows": rows, "columns": columns}
                )
                self._add_unit(
                    row,
                    object_id,
                    "table",
                    locator,
                    source_role="native_table",
                    dimensions={"rows": rows, "columns": columns},
                )
                self._profiles.append(
                    {
                        "article_id": self.article_id,
                        "object_id": object_id,
                        "kind": "table",
                        "source_format": row.get("source_format"),
                        "locator": locator,
                        "dimensions": {"rows": rows, "columns": columns},
                    }
                )
        except Exception as exc:
            self._unresolved.append(
                {
                    "asset_id": row.get("asset_id"),
                    "member_path": row.get("member_path"),
                    "reason": "table_read_failed",
                    "error": str(exc),
                }
            )

    def _read_text_asset(self, row: Mapping[str, Any]) -> None:
        try:
            blocks = __import__(
                "pipeline.curator_parsing.sources.fulltext", fromlist=["extract_fulltext_blocks"]
            ).extract_fulltext_blocks(self._source(row))
            if self._source(row).suffix.lower() in {
                ".html",
                ".htm",
                ".xhtml",
                ".xml",
                ".jats",
                ".nxml",
            }:
                from .reading_units import markup_reading_units

                blocks = markup_reading_units(blocks)
            for block in blocks:
                index = block.index
                locator = dict(block.locator or {})
                locator.update(
                    {
                        "asset_id": row["asset_id"],
                        "member_path": row.get("member_path"),
                        "sheet": "document",
                        "block_index": index,
                    }
                )
                object_id = self._add_object(row, "text_block", locator)
                text = str(getattr(block, "text", "") or "")
                role = "native_caption" if _CAPTION_RE.search(text) else "native_text"
                self._add_unit(
                    row,
                    object_id,
                    "caption" if role == "native_caption" else "native_text",
                    locator,
                    text=text,
                    source_role=role,
                )
        except Exception as exc:
            self._unresolved.append(
                {
                    "asset_id": row.get("asset_id"),
                    "member_path": row.get("member_path"),
                    "reason": "text_read_failed",
                    "error": str(exc),
                }
            )

    def _read_image(self, row: Mapping[str, Any]) -> None:
        try:
            path = self._source(row)
            from PIL import Image, ImageOps

            with Image.open(path) as source:
                for frame in range(int(getattr(source, "n_frames", 1))):
                    source.seek(frame)
                    locator = {
                        "asset_id": row["asset_id"],
                        "member_path": row.get("member_path"),
                        "frame": frame + 1,
                    }
                    object_id = self._add_object(row, "image", locator)
                    # PNG is a model-readable view; frame coordinates refer to the original.
                    view = self.scratch / f"{object_id.replace(':', '_')}.png"
                    ImageOps.exif_transpose(source.convert("RGB")).save(view)
                    self._add_unit(
                        row,
                        object_id,
                        "image",
                        locator,
                        content_path=str(view),
                        source_role="original_image",
                    )
        except Exception as exc:
            self._unresolved.append(
                {
                    "asset_id": row.get("asset_id"),
                    "member_path": row.get("member_path"),
                    "reason": "image_read_failed",
                    "error": str(exc),
                }
            )

    def materialize(self) -> None:
        pptx_parents = {
            str(row.get("asset_id"))
            for row in self.inventory
            if _is_pptx_asset(row) and str(row.get("asset_kind") or "") == "container"
        }
        for row in self.inventory:
            if str(row.get("article_id") or self.article_id) != self.article_id:
                continue
            if _is_pptx_child(row, pptx_parents):
                continue
            fmt = str(
                row.get("source_format")
                or Path(str(row.get("member_path") or row.get("source_path") or "")).suffix.lstrip(
                    "."
                )
            ).casefold()
            reason = skip_reason(fmt)
            status = str(row.get("status") or "").casefold()
            if status in {"oversize", "unreadable", "failed"}:
                self._unresolved.append(
                    {
                        "asset_id": row.get("asset_id"),
                        "member_path": row.get("member_path"),
                        "reason": "asset_unavailable",
                        "status": status,
                        "error": row.get("error"),
                    }
                )
                continue
            if status == "skipped" or reason or status == "unsupported":
                self._skipped.append(
                    {
                        "asset_id": row.get("asset_id"),
                        "member_path": row.get("member_path"),
                        "source_format": fmt,
                        "reason": row.get("skip_reason") or reason or "unsupported_source_format",
                        "status": "skipped",
                    }
                )
                row["status"] = "skipped"
                continue
            if _is_pptx_asset(row) and str(row.get("asset_kind") or "") == "container":
                self._read_pptx(row)
                continue
            fmt = str(
                row.get("source_format")
                or Path(str(row.get("source_path") or "")).suffix.lstrip(".")
            ).casefold()
            if str(row.get("asset_kind") or "") == "container":
                if status == "deferred":
                    locator = {"asset_id": row["asset_id"], "member_path": row.get("member_path")}
                    oid = self._add_object(row, "archive", locator)
                    self._add_unit(row, oid, "archive", locator, source_role="unopened_archive")
                continue
            if fmt == "pdf":
                self._read_pdf(row)
            elif fmt == "docx":
                self._read_docx(row)
            elif fmt in _TABLE_FORMATS:
                self._read_table(row)
            elif fmt in _TEXT_FORMATS:
                self._read_text_asset(row)
            elif fmt in _IMAGE_FORMATS:
                self._read_image(row)
            else:
                self._unresolved.append(
                    {
                        "asset_id": row.get("asset_id"),
                        "member_path": row.get("member_path"),
                        "reason": "unsupported_source_format",
                        "source_format": fmt,
                    }
                )
        known = {item["object_id"] for item in self._objects}
        for unit in self._units:
            if unit["object_id"] not in known:
                self._unresolved.append(
                    {"unit_id": unit["unit_id"], "reason": "unit_object_missing"}
                )
        for obj in self._objects:
            obj["unit_ids"] = [
                unit["unit_id"] for unit in self._units if unit["object_id"] == obj["object_id"]
            ]
        self._profiles.extend(
            {
                "article_id": self.article_id,
                "object_id": obj["object_id"],
                "kind": obj["object_type"],
                "source_format": obj.get("source_format"),
                "locator": obj.get("locator"),
                "unit_ids": obj.get("unit_ids", []),
            }
            for obj in self._objects
            if not any(p.get("object_id") == obj["object_id"] for p in self._profiles)
        )

    def list_files(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "assets": [
                {
                    k: row.get(k)
                    for k in (
                        "asset_id",
                        "asset_kind",
                        "source_format",
                        "member_path",
                        "status",
                        "bytes",
                    )
                }
                for row in self.inventory
            ],
        }

    def inspect_asset(self, asset_id: str, member_path: str | None = None) -> dict[str, Any]:
        row = self._asset_by_key.get((str(asset_id), member_path))
        if row is None:
            raise SourceError(f"unknown asset: {asset_id!r} {member_path!r}")
        if _is_pptx_asset(row):
            return {
                "asset_id": asset_id,
                "member_path": member_path,
                "kind": "pptx",
                "object_ids": [
                    obj["object_id"] for obj in self._objects if obj.get("asset_id") == asset_id
                ],
            }
        if str(row.get("source_format") or "").casefold() in _TABLE_FORMATS:
            return self._tools.inspect_workbook(asset_id, member_path)
        return {
            "asset_id": asset_id,
            "member_path": member_path,
            "source_format": row.get("source_format"),
            "objects": [
                obj
                for obj in self._objects
                if obj.get("asset_id") == asset_id and obj.get("member_path") == member_path
            ],
        }

    def read_text(
        self, *, unit_id: str | None = None, cursor: str | None = None, max_chars: int = 12000
    ) -> dict[str, Any]:
        if isinstance(max_chars, bool) or not 1 <= int(max_chars) <= 12000:
            raise SourceError("max_chars must be between 1 and 12000")
        cursor_unit, offset = _decode_cursor(cursor)
        selected_id = str(unit_id or cursor_unit or "")
        if cursor_unit and unit_id and cursor_unit != unit_id:
            raise SourceError("cursor unit_id conflicts with requested unit_id")
        unit = next((item for item in self._units if item["unit_id"] == selected_id), None)
        if unit is None:
            raise SourceError(f"unknown source unit: {selected_id}")
        text = str(unit.get("text") or "")
        if unit.get("content_path") and not text:
            raise SourceError("image units require visual inspection, not text decoding")
        start = max(0, min(int(offset), len(text)))
        end = min(len(text), start + int(max_chars))
        next_cursor = _cursor(selected_id, end) if end < len(text) else None
        return {
            "ok": True,
            "source_unit_id": selected_id,
            "text": text[start:end],
            "char_span": [start, end],
            "next_cursor": next_cursor,
            "locator": dict(unit.get("locator") or {}),
            "evidence_refs": list(unit.get("evidence_refs") or []),
        }


def create_tools(module_input: ModuleInput) -> SourceTools:
    module_input.require("asset_inventory")
    inventory = _jsonl(Path(module_input.artifacts["asset_inventory"]))
    routing = (
        _jsonl(Path(module_input.artifacts["asset_routing"]))
        if module_input.artifacts.get("asset_routing")
        else []
    )
    selected = [
        row
        for row in inventory
        if str(row.get("article_id") or module_input.scope.article_id)
        == module_input.scope.article_id
    ]
    if module_input.scope.asset_ids:
        allowed = set(module_input.scope.asset_ids)
        selected = [
            row
            for row in selected
            if str(row.get("asset_id") or "") in allowed
            or any(str(row.get("asset_id") or "").startswith(item + "::") for item in allowed)
        ]
    return SourceTools(
        module_input.scope.article_id, selected, Path(module_input.output_dir), routing
    )


def run(module_input: ModuleInput) -> ModuleResult:
    """Build source objects and expose a deterministic tool session."""
    tools = create_tools(module_input)
    tools.materialize()
    if module_input.scope.unit_ids:
        requested = set(module_input.scope.unit_ids)
        existing = {u["unit_id"] for u in tools.units}
        missing = requested - existing
        if missing:
            raise SourceError("unknown requested source units: " + repr(sorted(missing)))
        tools._units = [u for u in tools.units if u["unit_id"] in requested]
        objects = {u["object_id"] for u in tools.units}
        tools._objects = [o for o in tools.objects if o["object_id"] in objects]
        tools._profiles = [o for o in tools._profiles if o["object_id"] in objects]
    output = Path(module_input.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not tools.inventory:
        tools._unresolved.append(
            {"reason": "no_assets_for_article_scope", "article_id": module_input.scope.article_id}
        )
    material_units = [unit for unit in tools.units if unit.get("text") or unit.get("content_path")]
    text_index = [
        {
            "source_unit_id": unit["unit_id"],
            "object_id": unit.get("object_id"),
            "text_length": len(str(unit.get("text") or "")),
            "locator": unit.get("locator"),
            "source_role": unit.get("source_role") or unit.get("unit_role"),
        }
        for unit in tools.units
        if unit.get("text")
    ]
    _write_jsonl(output / "objects.jsonl", tools.objects)
    _write_jsonl(output / "units.jsonl", tools.units)
    _write_jsonl(output / "object_profiles.jsonl", tools._profiles)
    _write_jsonl(output / "material_units.jsonl", material_units)
    _write_jsonl(output / "text_index.jsonl", text_index)
    _write_jsonl(output / "unresolved.jsonl", tools._unresolved)
    _write_jsonl(output / "skipped.jsonl", tools._skipped)
    routing = [
        row
        for row in tools.routing
        if str(row.get("asset_id") or "")
        in {str(item.get("asset_id") or "") for item in tools.inventory}
    ]
    _write_jsonl(output / "routing_assessments.jsonl", routing)
    summary = {
        "module": "sources",
        "article_id": module_input.scope.article_id,
        "object_count": len(tools.objects),
        "unit_count": len(tools.units),
        "material_unit_count": len(material_units),
        "unresolved_count": len(tools._unresolved),
        "skipped_count": len(tools._skipped),
        "assets": len(tools.inventory),
        "scope": {
            "asset_ids": list(module_input.scope.asset_ids),
            "unit_ids": list(module_input.scope.unit_ids),
        },
    }
    _write_json(output / "source_summary.json", summary)
    eligible = [
        row
        for row in tools.inventory
        if row.get("status") not in {"skipped", "unsupported", "unreadable", "failed", "oversize"}
        and (
            row.get("asset_kind") != "container"
            or _is_pptx_asset(row)
            or row.get("status") == "deferred"
        )
    ]
    source_manifest = (
        build_source_manifest(
            article_id=module_input.scope.article_id, inventory=eligible, routing=routing
        )
        if eligible
        else {"article_id": module_input.scope.article_id, "assets": []}
    )
    source_manifest.update(
        {
            "summary": summary,
            "objects_file": "objects.jsonl",
            "units_file": "units.jsonl",
            "profiles_file": "object_profiles.jsonl",
        }
    )
    write_source_manifest(output / "source_manifest.json", source_manifest)
    artifacts = {
        "objects": str(output / "objects.jsonl"),
        "units": str(output / "units.jsonl"),
        "profiles": str(output / "object_profiles.jsonl"),
        "material_units": str(output / "material_units.jsonl"),
        "text_index": str(output / "text_index.jsonl"),
        "source_summary": str(output / "source_summary.json"),
        "unresolved": str(output / "unresolved.jsonl"),
        "routing_assessments": str(output / "routing_assessments.jsonl"),
        "manifest": str(output / "source_manifest.json"),
    }
    artifacts["skipped"] = str(output / "skipped.jsonl")
    status = "partial" if tools._unresolved else "complete"
    # Count materialized objects on both sides; unresolved assets may hide an
    # unknown number of objects, so their total cannot be inferred.
    total = None if tools._unresolved else len(tools.objects)
    return ModuleResult(
        "sources",
        module_input.scope,
        status,
        artifacts=artifacts,
        unresolved=tools._unresolved,
        completed_items=len(tools.objects),
        total_items=total,
    )


__all__ = ["SourceError", "SourceTools", "create_tools", "run"]

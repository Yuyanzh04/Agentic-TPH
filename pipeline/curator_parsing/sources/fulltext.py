"""Bounded deterministic text extraction for source previews."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Mapping

from .source_reader import UnsupportedAssetFormat, UnreadableAsset


@dataclass(frozen=True, slots=True)
class TextBlock:
    kind: str
    index: int
    text: str
    locator: Mapping[str, Any] | None = None


class _TextParser(HTMLParser):
    BLOCK_TAGS = {
        "p",
        "div",
        "li",
        "tr",
        "br",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "title",
        "caption",
    }

    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=True)
        self.source = source
        self.blocks: list[TextBlock] = []
        self._parts: list[str] = []
        self._skip = 0
        self._stack: list[tuple[str, int, str | None, str | None]] = []
        self._sibling_counts: list[dict[str, int]] = []
        self._block_start: int | None = None
        self._block_end: int | None = None
        self._block_path: tuple[tuple[str, int, str | None, str | None], ...] = ()

    def _offset(self) -> int:
        line, column = self.getpos()
        line_start = 0
        for _ in range(max(0, line - 1)):
            newline = self.source.find("\n", line_start)
            if newline < 0:
                return len(self.source)
            line_start = newline + 1
        return min(len(self.source), line_start + column)

    def _path_parts(self) -> tuple[tuple[str, int, str | None, str | None], ...]:
        return tuple(self._stack)

    @staticmethod
    def _xpath(path: tuple[tuple[str, int, str | None, str | None], ...]) -> str:
        return "/" + "/".join(f"{tag}[{ordinal}]" for tag, ordinal, _id, _class in path)

    @staticmethod
    def _css(path: tuple[tuple[str, int, str | None, str | None], ...]) -> str:
        parts = []
        for tag, ordinal, element_id, classes in path:
            if element_id:
                parts.append(f"{tag}#{element_id}")
            elif classes:
                parts.append(f"{tag}.{classes.split()[0]}")
            else:
                parts.append(f"{tag}:nth-of-type({ordinal})")
        return " > ".join(parts)

    def _push(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        parent_counts = self._sibling_counts[-1] if self._sibling_counts else {}
        ordinal = parent_counts.get(tag, 0) + 1
        parent_counts[tag] = ordinal
        attrs_map = {key.lower(): value for key, value in attrs}
        self._stack.append((tag, ordinal, attrs_map.get("id"), attrs_map.get("class")))
        self._sibling_counts.append({})

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip += 1
        if (tag in self.BLOCK_TAGS or tag in {"article", "main"}) and self._parts:
            self._flush()
        # Markup cell boundaries and JATS line breaks are visible separators.
        # Keep inline tags (e.g. superscripts within an allele) contiguous.
        if tag in {"td", "th", "break"} and self._parts:
            self._parts.append(" ")
        self._push(tag, attrs)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK_TAGS or tag in {"article", "main"}:
            self._flush()
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == tag:
                del self._stack[index:]
                del self._sibling_counts[index:]
                break

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data.strip():
            if self._block_start is None:
                self._block_start = self._offset()
                self._block_path = self._path_parts()
            self._block_end = self._offset() + len(data)
            self._parts.append(data)

    def _flush(self) -> None:
        text = " ".join("".join(self._parts).split())
        if text:
            start = self._block_start if self._block_start is not None else self._offset()
            end = self._block_end if self._block_end is not None else start + len(text)
            path = self._block_path or self._path_parts()
            self.blocks.append(
                TextBlock(
                    "block",
                    len(self.blocks) + 1,
                    text,
                    {
                        # The path identifies the first text-bearing node where
                        # this aggregate block starts; it is a text anchor, not a
                        # guessed container extent. source_char_span/source_span
                        # are the authoritative raw interval for the block.
                        "xpath": self._xpath(path),
                        "xpath_role": "text_anchor",
                        "css_selector": self._css(path),
                        "source_char_span": [int(start), int(end)],
                        "source_span": [int(start), int(end)],
                        "char_span": [0, len(text)],
                    },
                )
            )
        self._parts = []
        self._block_start = None
        self._block_end = None
        self._block_path = ()

    @staticmethod
    def _is_under_semantic_scope(block: TextBlock, tag: str) -> bool:
        xpath = str((block.locator or {}).get("xpath", ""))
        return any(
            part.startswith(f"{tag}[") and part.endswith("]")
            for part in xpath.strip("/").split("/")
        )

    def finish(self) -> list[TextBlock]:
        self._flush()
        # Prefer the semantic main-content subtree, then an article subtree.
        # This removes site navigation and page chrome while preserving article
        # prose, tables, figures, methods, and references. Pages without either
        # semantic tag retain the previous behavior.
        for tag in ("main", "article"):
            scoped = [block for block in self.blocks if self._is_under_semantic_scope(block, tag)]
            if scoped:
                return scoped
        return self.blocks


def _plain_blocks(text: str, *, kind: str = "text") -> list[TextBlock]:
    blocks: list[TextBlock] = []
    for index, line in enumerate(text.splitlines(), 1):
        value = " ".join(line.split())
        if value:
            start = text.find(line)
            blocks.append(
                TextBlock(
                    kind,
                    index,
                    value,
                    {
                        "source_char_span": [start, start + len(line)],
                        "source_span": [start, start + len(line)],
                        "char_span": [0, len(value)],
                    },
                )
            )
    if not blocks and text.strip():
        blocks.append(
            TextBlock(
                kind,
                1,
                " ".join(text.split()),
                {
                    "source_char_span": [0, len(text)],
                    "source_span": [0, len(text)],
                    "char_span": [0, len(text)],
                },
            )
        )
    return blocks


def _pdf_blocks(path: Path, *, ocr_cache_root: Path | None = None) -> list[TextBlock]:
    try:
        from .pdf_render import pdf_page_count
        from .pdf_structured import extract_pdf_page_text

        page_count = pdf_page_count(path)
        cache = None
        if ocr_cache_root is not None:
            from .pdf_ocr import load_pdf_ocr_cache

            cache = load_pdf_ocr_cache(path, Path(ocr_cache_root))
        result = []
        for index in range(1, page_count + 1):
            text = extract_pdf_page_text(path, index)
            if text.strip():
                result.append(
                    TextBlock(
                        "page",
                        index,
                        text,
                        {
                            "page": index,
                            "coordinate_space": "pdf_points",
                            "char_span": [0, len(text)],
                            "source_char_span": [0, len(text)],
                            "source_span": [0, len(text)],
                            "ocr_status": "native_text",
                        },
                    )
                )
                continue
            if cache is None:
                continue
            for table in cache.get("tables") or ():
                if int(table.get("page", -1)) != index:
                    continue
                rows = table.get("rows") or ()
                table_text = "\n".join(
                    " | ".join("" if value is None else str(value) for value in row) for row in rows
                )
                if not table_text.strip():
                    continue
                result.append(
                    TextBlock(
                        "ocr_table",
                        len(result) + 1,
                        table_text,
                        {
                            "page": index,
                            "coordinate_space": "pdf_points",
                            "extraction_path": "mineru_ocr",
                            "ocr": True,
                            "ocr_status": "prepared_partial"
                            if table.get("quality_status") == "partial"
                            else "prepared",
                            "bbox_normalized1000": table.get("bbox_normalized1000"),
                            "bbox_pdf_points": table.get("bbox_pdf_points"),
                            "char_span": [0, len(table_text)],
                            "source_span": [0, len(table_text)],
                            "raw_html": table.get("raw_html"),
                        },
                    )
                )
        return result
    except Exception as exc:  # noqa: BLE001
        raise UnreadableAsset(path, exc) from exc


def _docx_blocks(path: Path) -> list[TextBlock]:
    try:
        from xml.etree import ElementTree

        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > 256 * 1024 * 1024:
                raise ValueError("DOCX document.xml exceeds bounded reader size")
            with archive.open(info) as stream:
                root = ElementTree.parse(stream).getroot()
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        result = []
        for index, paragraph in enumerate(root.findall(".//w:p", ns), 1):
            value = " ".join(text.text or "" for text in paragraph.findall(".//w:t", ns)).strip()
            if value:
                result.append(
                    TextBlock(
                        "paragraph",
                        index,
                        value,
                        {"paragraph_index": index, "char_span": [0, len(value)]},
                    )
                )
        return result
    except Exception as exc:  # noqa: BLE001
        raise UnreadableAsset(path, exc) from exc


def extract_fulltext_blocks(path: Path, *, ocr_cache_root: Path | None = None) -> list[TextBlock]:
    """Return text blocks with stable one-based locators and no provider calls."""

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_blocks(path, ocr_cache_root=ocr_cache_root)
    if suffix == ".docx":
        return _docx_blocks(path)
    if suffix in {".html", ".htm", ".xhtml", ".xml", ".jats", ".nxml"}:
        try:
            size = path.stat().st_size
            if size > 64 * 1024 * 1024:
                raise ValueError("markup source exceeds bounded preview size")
            source = path.read_text(encoding="utf-8", errors="replace")
            parser = _TextParser(source)
            parser.feed(source)
        except OSError as exc:
            raise UnreadableAsset(path, exc) from exc
        except ValueError as exc:
            raise UnreadableAsset(path, exc) from exc
        return parser.finish()
    if suffix in {".txt", ".md", ".json", ".jsonl", ".seq"}:
        try:
            if path.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("plain text source exceeds bounded preview size")
            text = path.read_text(
                encoding="utf-8", errors="strict" if suffix == ".seq" else "replace"
            )
            if suffix == ".seq":
                # Preserve every supplied character; sequence semantics are not format cleanup.
                return (
                    [
                        TextBlock(
                            "text",
                            1,
                            text,
                            {"source_char_span": [0, len(text)], "char_span": [0, len(text)]},
                        )
                    ]
                    if text
                    else []
                )
            if suffix == ".json":
                try:
                    text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
                except json.JSONDecodeError:
                    pass
            return _plain_blocks(text)
        except OSError as exc:
            raise UnreadableAsset(path, exc) from exc
        except ValueError as exc:
            raise UnreadableAsset(path, exc) from exc
    raise UnsupportedAssetFormat(suffix or "<none>")


@dataclass(frozen=True, slots=True)
class PageSpan:
    page: int
    start: int
    end: int
    locator: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class DocumentText:
    text_path: Path
    pages: tuple[PageSpan, ...]

    @property
    def char_length(self) -> int:
        return max((page.end for page in self.pages), default=0)

    byte_index: tuple[tuple[int, int], ...] = ()

    def read(
        self,
        *,
        char_start: int = 0,
        char_end: int | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
    ) -> dict[str, Any]:
        total = self.char_length
        start = min(total, max(0, int(char_start)))
        end = total if char_end is None else min(total, max(start, int(char_end)))
        selected = self.pages
        if page_start is not None or page_end is not None:
            low = 1 if page_start is None else max(1, int(page_start))
            high = (
                max((p.page for p in self.pages), default=0) if page_end is None else int(page_end)
            )
            selected = tuple(p for p in self.pages if low <= p.page <= high)
            if selected:
                start = max(start, selected[0].start)
                end = min(end, selected[-1].end)
                if end < start:
                    end = start
            else:
                start = end = 0

        import bisect

        checkpoints = self.byte_index or ((0, 0),)
        checkpoint_chars = [item[0] for item in checkpoints]

        def byte_offset(char_offset: int, handle: Any) -> int:
            pos = max(0, bisect.bisect_right(checkpoint_chars, char_offset) - 1)
            char_base, byte_base = checkpoints[pos]
            if char_base == char_offset:
                return byte_base
            handle.seek(byte_base)
            char_position = char_base
            byte_position = byte_base
            while True:
                chunk = handle.read(16384)
                if not chunk:
                    return byte_position
                for index, value in enumerate(chunk):
                    if value & 0xC0 == 0x80:
                        continue
                    if char_position == char_offset:
                        return byte_position + index
                    char_position += 1
                byte_position += len(chunk)

        with self.text_path.open("rb") as handle:
            byte_start = byte_offset(start, handle)
            byte_end = byte_offset(end, handle)
            handle.seek(byte_start)
            text = handle.read(max(0, byte_end - byte_start)).decode("utf-8")
        ranges = []
        for page in selected:
            left, right = max(start, page.start), min(end, page.end)
            if left < right:
                ranges.append(
                    {"page": page.page, "char_span": [left, right], "locator": dict(page.locator)}
                )
        return {"text": text, "char_span": [start, start + len(text)], "pages": ranges}


def _cache_token(path: Path, cache_key: str | None) -> str:
    identity = f"asset:{cache_key}" if cache_key else f"path:{path.resolve()}"
    return hashlib.sha256(identity.encode()).hexdigest()


def load_document_text(
    path: Path,
    cache_root: Path,
    *,
    cache_key: str | None = None,
    ocr_cache_root: Path | None = None,
    source_stat_path: Path | None = None,
) -> DocumentText:
    """Cache one searchable file's text and page offsets; never performs OCR/model calls."""
    path, cache_root = Path(path), Path(cache_root)
    source_stat_path = Path(source_stat_path) if source_stat_path is not None else path
    token = _cache_token(path, cache_key)
    text_path, meta_path = cache_root / f"{token}.txt", cache_root / f"{token}.json"
    st = source_stat_path.stat()
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("source_size") == st.st_size
            and meta.get("source_mtime_ns") == st.st_mtime_ns
            and meta.get("cache_key") == cache_key
            and text_path.is_file()
        ):
            pages = tuple(
                PageSpan(int(x["page"]), int(x["start"]), int(x["end"]), x.get("locator") or {})
                for x in meta.get("pages", [])
            )
            byte_index = tuple((int(x[0]), int(x[1])) for x in meta.get("byte_index", []))
            if not byte_index:
                byte_index = _build_byte_index(text_path)
                meta["byte_index"] = [list(item) for item in byte_index]
                meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            return DocumentText(text_path, pages, byte_index)
    except (OSError, ValueError, TypeError, KeyError):
        pass
    blocks = extract_fulltext_blocks(path, ocr_cache_root=ocr_cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = text_path.with_name("." + text_path.name + ".tmp")
    pages = []
    offset = 0
    byte_offset = 0
    byte_index = [(0, 0)]
    with tmp.open("wb") as out:
        for block in blocks:
            if not block.text:
                continue
            if offset:
                out.write(b"\n\n")
                offset += 2
                byte_offset += 2
            data = block.text.encode("utf-8")
            start = offset
            out.write(data)
            for character in block.text:
                offset += 1
                byte_offset += len(character.encode("utf-8"))
                if offset - byte_index[-1][0] >= 4096:
                    byte_index.append((offset, byte_offset))
            loc = dict(block.locator or {})
            page = int(loc.get("page", block.index))
            loc.setdefault("page", page)
            pages.append(PageSpan(page, start, offset, loc))
        out.flush()
        os.fsync(out.fileno())
    if byte_index[-1] != (offset, byte_offset):
        byte_index.append((offset, byte_offset))
    os.replace(tmp, text_path)
    meta = {
        "source_size": st.st_size,
        "source_mtime_ns": st.st_mtime_ns,
        "source_path": str(source_stat_path.resolve()),
        "cache_key": cache_key,
        "byte_index": [list(item) for item in byte_index],
        "pages": [
            {"page": x.page, "start": x.start, "end": x.end, "locator": dict(x.locator)}
            for x in pages
        ],
    }
    mt = meta_path.with_name("." + meta_path.name + ".tmp")
    mt.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    os.replace(mt, meta_path)
    return DocumentText(text_path, tuple(pages), tuple(byte_index))


def _build_byte_index(text_path: Path, interval: int = 4096) -> tuple[tuple[int, int], ...]:
    index = [(0, 0)]
    chars = 0
    bytes_seen = 0
    with text_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            for value in chunk:
                if value & 0xC0 != 0x80:
                    if chars - index[-1][0] >= interval:
                        index.append((chars, bytes_seen))
                    chars += 1
                bytes_seen += 1
    if index[-1] != (chars, bytes_seen):
        index.append((chars, bytes_seen))
    return tuple(index)


def load_cached_document_text(
    text_path: Path,
    *,
    cache_key: str | None = None,
    source_path: Path | None = None,
) -> DocumentText:
    """Open an existing document text cache without resolving or extracting its source again."""
    text_path = Path(text_path)
    meta_path = text_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if cache_key is not None and meta.get("cache_key") != cache_key:
        raise ValueError("cached document belongs to a different asset key")
    if source_path is not None:
        source_path = Path(source_path)
        try:
            st = source_path.stat()
        except OSError as exc:
            raise ValueError("source for cached document is unavailable") from exc
        if (
            str(source_path.resolve()) != meta.get("source_path")
            or st.st_size != meta.get("source_size")
            or st.st_mtime_ns != meta.get("source_mtime_ns")
        ):
            raise ValueError("cached document is stale for the current source")
    if not text_path.is_file():
        raise FileNotFoundError(text_path)
    pages = tuple(
        PageSpan(int(x["page"]), int(x["start"]), int(x["end"]), x.get("locator") or {})
        for x in meta.get("pages", [])
    )
    byte_index = tuple((int(x[0]), int(x[1])) for x in meta.get("byte_index", []))
    if not byte_index:
        byte_index = _build_byte_index(text_path)
        meta["byte_index"] = [list(item) for item in byte_index]
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return DocumentText(text_path, pages, byte_index)


__all__ = [
    "TextBlock",
    "PageSpan",
    "DocumentText",
    "extract_fulltext_blocks",
    "load_document_text",
    "load_cached_document_text",
]

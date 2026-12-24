"""Preserve literal text and formatting runs from DOCX/PPTX XML.

The normal source materializers intentionally expose readable text.  This helper
is for symbol-sensitive evidence where that normalization would lose run
boundaries, whitespace, or formatting such as superscript and subscript.
Offsets are Python string offsets into ``NativeExtraction.text`` and use the
half-open interval ``[start, end)``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal
from xml.etree import ElementTree as ET


DOCX_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
PPTX_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"

Kind = Literal["docx", "pptx"]


@dataclass(frozen=True)
class NativeRun:
    """One source XML run and its position in the flattened text."""

    paragraph_index: int
    run_index: int
    text: str
    start: int
    end: int
    styles: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["styles"] = list(self.styles)
        return value


@dataclass(frozen=True)
class NativeStyleSpan:
    """A style-bearing source run span in flattened-text coordinates."""

    start: int
    end: int
    styles: tuple[str, ...]
    paragraph_index: int
    run_index: int

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["styles"] = list(self.styles)
        return value


@dataclass(frozen=True)
class NativeParagraph:
    """A paragraph span; the separator after it belongs to the outer text."""

    paragraph_index: int
    text: str
    start: int
    end: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NativeExtraction:
    """Flattened OOXML text with source run and style provenance."""

    text: str
    runs: tuple[NativeRun, ...]
    style_spans: tuple[NativeStyleSpan, ...]
    paragraphs: tuple[NativeParagraph, ...]
    kind: Kind

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "kind": self.kind,
            "runs": [run.as_dict() for run in self.runs],
            "style_spans": [span.as_dict() for span in self.style_spans],
            "paragraphs": [paragraph.as_dict() for paragraph in self.paragraphs],
        }

    # ``to_dict`` is convenient for source-unit JSON payloads and keeps the
    # helper usable without requiring callers to know the dataclass name.
    to_dict = as_dict


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _namespace(tag: str) -> str:
    if tag.startswith("{") and "}" in tag:
        return tag[1:].split("}", 1)[0]
    return ""


def _parse_source(source: ET.Element | bytes | bytearray | str) -> ET.Element:
    if isinstance(source, ET.Element):
        return source
    if isinstance(source, (bytes, bytearray)):
        return ET.fromstring(bytes(source))
    if isinstance(source, str):
        return ET.fromstring(source.encode("utf-8"))
    raise TypeError("OOXML source must be an Element, bytes, bytearray, or XML string")


def _normal_kind(kind: str) -> Kind:
    normalized = str(kind).casefold().lstrip(".")
    if normalized in {"docx", "word", "wordprocessingml"}:
        return "docx"
    if normalized in {"pptx", "ppt", "drawingml", "presentationml"}:
        return "pptx"
    raise ValueError(f"unsupported OOXML kind: {kind!r}; expected docx or pptx")


def _ns_for(kind: Kind) -> str:
    return DOCX_NS if kind == "docx" else PPTX_NS


def _attr(element: ET.Element, namespace: str, name: str) -> str | None:
    return element.get(f"{{{namespace}}}{name}") or element.get(name)


def _is_on(value: str | None, *, absent: bool = False) -> bool:
    if value is None:
        return absent
    return value.casefold() not in {"0", "false", "off", "no", "none"}


def _styles_for_run(run: ET.Element, kind: Kind) -> tuple[str, ...]:
    namespace = _ns_for(kind)
    if kind == "docx":
        rpr = next((node for node in run if _local_name(node.tag) == "rPr"), None)
        if rpr is None:
            return ()
        styles: list[str] = []
        for xml_name, label in (("b", "bold"), ("i", "italic")):
            node = next((child for child in rpr if _local_name(child.tag) == xml_name), None)
            if node is not None and _is_on(_attr(node, namespace, "val"), absent=True):
                styles.append(label)
        underline = next((node for node in rpr if _local_name(node.tag) == "u"), None)
        if underline is not None and _is_on(_attr(underline, namespace, "val"), absent=True):
            styles.append("underline")
        for xml_name in ("strike", "dstrike"):
            node = next((child for child in rpr if _local_name(child.tag) == xml_name), None)
            if node is not None and _is_on(_attr(node, namespace, "val"), absent=True):
                styles.append("strike")
                break
        vert = next((node for node in rpr if _local_name(node.tag) == "vertAlign"), None)
        vert_value = _attr(vert, namespace, "val") if vert is not None else None
        if vert_value == "superscript":
            styles.append("superscript")
        elif vert_value == "subscript":
            styles.append("subscript")
        return tuple(styles)

    # DrawingML places run formatting on a:rPr and encodes vertical position
    # as signed baseline points.  Positive is superscript and negative is
    # subscript according to the OOXML DrawingML convention.
    rpr = next((node for node in run if _local_name(node.tag) == "rPr"), None)
    if rpr is None:
        return ()
    styles = []
    for attribute, label in (("b", "bold"), ("i", "italic")):
        if _is_on(_attr(rpr, namespace, attribute)):
            styles.append(label)
    underline = _attr(rpr, namespace, "u")
    if underline is not None and underline.casefold() not in {"none", "0", "false", "no"}:
        styles.append("underline")
    strike = _attr(rpr, namespace, "strike")
    if strike is not None and strike.casefold() not in {"no", "0", "false", "none"}:
        styles.append("strike")
    baseline = _attr(rpr, namespace, "baseline")
    if baseline:
        try:
            value = float(baseline)
        except ValueError:
            value = 0.0
        if value > 0:
            styles.append("superscript")
        elif value < 0:
            styles.append("subscript")
    return tuple(styles)


def _run_content(run: ET.Element, kind: Kind) -> str:
    """Return run content without altering whitespace or joining with spaces."""
    namespace = _ns_for(kind)
    text_tags = {"t"}
    pieces: list[str] = []
    for node in run.iter():
        if node is run or _local_name(node.tag) == "rPr":
            continue
        local = _local_name(node.tag)
        node_ns = _namespace(node.tag)
        if local in text_tags and node_ns == namespace:
            # ElementTree preserves xml:space and the literal text as supplied.
            pieces.append(node.text or "")
        elif local in {"br", "cr", "lastRenderedPageBreak"} and node_ns == namespace:
            pieces.append("\n")
        elif local == "tab" and node_ns == namespace:
            pieces.append("\t")
    return "".join(pieces)


def _paragraphs(root: ET.Element, kind: Kind) -> list[ET.Element]:
    paragraph_tag = f"{{{_ns_for(kind)}}}p"
    if root.tag == paragraph_tag:
        return [root]
    return [node for node in root.iter(paragraph_tag)]


def extract_ooxml_runs(
    source: ET.Element | bytes | bytearray | str,
    *,
    kind: str,
) -> NativeExtraction:
    """Extract source runs from a DOCX or PPTX XML fragment.

    ``source`` may be a parsed XML element, XML bytes, or an XML string.  The
    helper flattens paragraphs with an explicit ``"\\n"`` separator, preserves
    run-internal whitespace and symbols, and reports all offsets against the
    resulting string.  ``style_spans`` contains non-empty runs with explicit
    source formatting; unstyled runs remain available in ``runs``.
    """
    normalized_kind = _normal_kind(kind)
    root = _parse_source(source)
    namespace = _ns_for(normalized_kind)
    run_tag = f"{{{namespace}}}r"
    text_parts: list[str] = []
    runs: list[NativeRun] = []
    style_spans: list[NativeStyleSpan] = []
    paragraph_ranges: list[tuple[int, int, int]] = []
    position = 0

    def length() -> int:
        return position

    def append_literal(value: str) -> None:
        nonlocal position
        if value:
            text_parts.append(value)
            position += len(value)

    def walk(node: ET.Element, paragraph_index: int, run_index: list[int]) -> None:
        for child in list(node):
            local = _local_name(child.tag)
            child_ns = _namespace(child.tag)
            if child.tag == run_tag:
                index = run_index[0]
                run_index[0] += 1
                start = length()
                value = _run_content(child, normalized_kind)
                append_literal(value)
                end = length()
                styles = _styles_for_run(child, normalized_kind)
                item = NativeRun(paragraph_index, index, value, start, end, styles)
                runs.append(item)
                if value and styles:
                    style_spans.append(NativeStyleSpan(start, end, styles, paragraph_index, index))
                continue
            if child_ns == namespace and local in {"br", "cr", "lastRenderedPageBreak"}:
                append_literal("\n")
                continue
            if child_ns == namespace and local == "tab":
                append_literal("\t")
                continue
            # Hyperlinks, fields, text boxes, and other OOXML containers can
            # contain ordinary runs, so recurse through non-run elements.
            if local != "rPr":
                walk(child, paragraph_index, run_index)

    for paragraph_index, paragraph in enumerate(_paragraphs(root, normalized_kind)):
        if paragraph_index:
            append_literal("\n")
        start = length()
        run_index = [0]
        walk(paragraph, paragraph_index, run_index)
        end = length()
        paragraph_ranges.append((paragraph_index, start, end))

    text = "".join(text_parts)
    paragraphs = tuple(
        NativeParagraph(index, text[start:end], start, end)
        for index, start, end in paragraph_ranges
    )
    return NativeExtraction(text, tuple(runs), tuple(style_spans), paragraphs, normalized_kind)


def extract_docx_runs(source: ET.Element | bytes | bytearray | str) -> NativeExtraction:
    """Extract literal runs from WordprocessingML XML."""
    return extract_ooxml_runs(source, kind="docx")


def extract_pptx_runs(source: ET.Element | bytes | bytearray | str) -> NativeExtraction:
    """Extract literal runs from DrawingML XML."""
    return extract_ooxml_runs(source, kind="pptx")


__all__ = [
    "DOCX_NS",
    "PPTX_NS",
    "NativeExtraction",
    "NativeParagraph",
    "NativeRun",
    "NativeStyleSpan",
    "extract_docx_runs",
    "extract_ooxml_runs",
    "extract_pptx_runs",
]

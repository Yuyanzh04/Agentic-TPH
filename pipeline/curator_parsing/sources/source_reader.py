"""Local, deterministic readers for source assets.

This module is deliberately self contained. It gives inventory and
materialization one exact, one-based cell contract without importing Curator
orchestration code. Readers are read-only and expensive formats are loaded
lazily.
"""

from __future__ import annotations

import csv
import posixpath
import re
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol
from xml.etree import ElementTree


class UnsupportedAssetFormat(Exception):
    """No deterministic reader is available for the asset suffix."""

    def __init__(self, suffix: str) -> None:
        super().__init__(f"no deterministic reader for {suffix!r}")
        self.suffix = suffix


class UnreadableAsset(Exception):
    """A supported reader could not open or decode the source."""

    def __init__(self, path: Path, cause: Exception) -> None:
        super().__init__(f"{path.name} could not be opened: {cause}")
        self.path = path
        self.cause = cause


@dataclass(frozen=True, slots=True)
class MergedRegion:
    min_row: int
    max_row: int
    min_col: int
    max_col: int
    anchor_value: Any


class SourceCellReader(Protocol):
    def sheet_names(self) -> Sequence[str]: ...

    def dimensions(self, sheet: str) -> tuple[int, int]: ...

    def iter_rows(self, sheet: str) -> Iterator[list[Any]]: ...

    def merged_regions(self, sheet: str) -> Sequence[MergedRegion]: ...

    def read_cell(self, sheet: str, row: int, column: int) -> Any: ...

    def read_cell_metadata(self, sheet: str, row: int, column: int) -> dict[str, Any]: ...


_OOXML_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_OOXML_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE_REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def _column_number(value: str) -> int:
    result = 0
    for char in value.upper():
        if not "A" <= char <= "Z":
            raise ValueError(f"invalid column: {value!r}")
        result = result * 26 + ord(char) - ord("A") + 1
    return result


def _merged_ref_bounds(reference: str) -> tuple[int, int, int, int]:
    match = re.fullmatch(r"([A-Za-z]+)([0-9]+)(?::([A-Za-z]+)([0-9]+))?", reference)
    if match is None:
        raise ValueError(f"invalid merged-cell reference: {reference!r}")
    min_col = _column_number(match.group(1))
    min_row = int(match.group(2))
    max_col = _column_number(match.group(3) or match.group(1))
    max_row = int(match.group(4) or match.group(2))
    return min_row, max_row, min_col, max_col


def _xlsx_merged_ranges(path: Path) -> dict[str, tuple[tuple[int, int, int, int], ...]]:
    # Read merge geometry directly from OOXML for streaming workbooks.
    with zipfile.ZipFile(path) as archive:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        relationships = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {
            item.attrib["Id"]: item.attrib["Target"]
            for item in relationships.findall(f"{{{_PACKAGE_REL}}}Relationship")
        }
        result: dict[str, tuple[tuple[int, int, int, int], ...]] = {}
        for sheet in workbook.findall(f"{{{_OOXML_MAIN}}}sheets/{{{_OOXML_MAIN}}}sheet"):
            name = sheet.attrib.get("name")
            relationship_id = sheet.attrib.get(f"{{{_OOXML_REL}}}id")
            target = targets.get(relationship_id or "")
            if not name or not target:
                continue
            worksheet_name = posixpath.normpath(
                target.lstrip("/") if target.startswith("/") else posixpath.join("xl", target)
            )
            worksheet = ElementTree.fromstring(archive.read(worksheet_name))
            merge_cells = worksheet.find(f"{{{_OOXML_MAIN}}}mergeCells")
            ranges = []
            if merge_cells is not None:
                for merge_cell in merge_cells.findall(f"{{{_OOXML_MAIN}}}mergeCell"):
                    reference = merge_cell.attrib.get("ref")
                    if reference:
                        ranges.append(_merged_ref_bounds(reference))
            result[name] = tuple(ranges)
        return result


def _safe_attribute(value: Any, name: str) -> Any:
    try:
        return getattr(value, name, None)
    except (AttributeError, TypeError, ValueError):
        return None


def _scalar_attribute(value: Any, name: str) -> Any:
    result = _safe_attribute(value, name)
    return result if result is None or isinstance(result, (str, int, float, bool)) else None


def _color_metadata(color: Any) -> dict[str, Any] | None:
    if color is None:
        return None
    result = {}
    for key in ("type", "rgb", "indexed", "auto", "theme", "tint"):
        item = _scalar_attribute(color, key)
        if item is not None:
            result[key] = item
    return result or None


def _font_evidence(font: Any) -> dict[str, Any] | None:
    if font is None:
        return None
    values = {
        key: _scalar_attribute(font, key)
        for key in (
            "name",
            "sz",
            "b",
            "i",
            "u",
            "strike",
            "vertAlign",
            "charset",
            "family",
            "scheme",
            "outline",
            "shadow",
            "condense",
            "extend",
        )
    }
    values["color"] = _color_metadata(_safe_attribute(font, "color"))
    color = values["color"]
    color_styled = bool(
        color
        and any(
            color.get(key) not in (None, False, "", 1)
            for key in ("rgb", "indexed", "auto", "theme", "tint")
        )
    )
    styled = (
        any(
            values[key] not in (None, False, "")
            for key in (
                "b",
                "i",
                "u",
                "strike",
                "vertAlign",
                "outline",
                "shadow",
                "condense",
                "extend",
            )
        )
        or color_styled
    )
    if values["name"] not in (None, "Calibri") or values["sz"] not in (None, 11):
        styled = True
    if not styled:
        return None
    return {key: value for key, value in values.items() if value not in (None, False, "")}


class ExcelCellReader:
    def __init__(self, path: Path) -> None:
        try:
            import openpyxl
            from openpyxl.cell.rich_text import CellRichText

            self._path = path
            self._streaming = path.stat().st_size > 64 * 1024 * 1024
            self._rich_text_type = CellRichText
            self._workbook = openpyxl.load_workbook(
                path, read_only=self._streaming, data_only=True, rich_text=True
            )
            # Read-only worksheets flatten rich runs.  Load a style-capable
            # view only when a caller explicitly asks for metadata.
            self._metadata_workbook = None
            self._cell_cache: dict[tuple[str, int, int], Any] = {}
            self._metadata_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
            self._xml_merges = _xlsx_merged_ranges(path) if self._streaming else {}
        except Exception as exc:  # noqa: BLE001 - normalize reader failures
            raise UnreadableAsset(path, exc) from exc

    def _literal_value(self, value: Any) -> Any:
        if not isinstance(value, self._rich_text_type):
            return value
        return "".join(
            part if isinstance(part, str) else str(getattr(part, "text", "")) for part in value
        )

    def _cell_object(self, sheet: str, row: int, column: int) -> Any:
        if self._streaming:
            worksheet = self._workbook[sheet]
            for values in worksheet.iter_rows(
                min_row=row, max_row=row, min_col=column, max_col=column, values_only=False
            ):
                return values[0] if values else None
            return None
        return self._workbook[sheet].cell(row=row, column=column)

    def sheet_names(self) -> Sequence[str]:
        return tuple(self._workbook.sheetnames)

    def dimensions(self, sheet: str) -> tuple[int, int]:
        worksheet = self._workbook[sheet]
        return int(worksheet.max_row), int(worksheet.max_column)

    def iter_rows(self, sheet: str) -> Iterator[list[Any]]:
        worksheet = self._workbook[sheet]
        width = int(worksheet.max_column)
        for row in worksheet.iter_rows(min_row=1, max_row=int(worksheet.max_row), values_only=True):
            values = [self._literal_value(value) for value in row]
            values.extend([None] * max(0, width - len(values)))
            yield values

    def merged_regions(self, sheet: str) -> Sequence[MergedRegion]:
        if self._streaming:
            ranges = self._xml_merges.get(sheet, ())
            return tuple(
                MergedRegion(
                    min_row, max_row, min_col, max_col, self.read_cell(sheet, min_row, min_col)
                )
                for min_row, max_row, min_col, max_col in ranges
            )
        worksheet = self._workbook[sheet]
        return tuple(
            MergedRegion(
                int(merged.min_row),
                int(merged.max_row),
                int(merged.min_col),
                int(merged.max_col),
                self._literal_value(worksheet.cell(int(merged.min_row), int(merged.min_col)).value),
            )
            for merged in worksheet.merged_cells.ranges
        )

    def read_cell(self, sheet: str, row: int, column: int) -> Any:
        if row < 1 or column < 1:
            return None
        key = (sheet, row, column)
        if key in self._cell_cache:
            return self._cell_cache[key]
        cell = self._cell_object(sheet, row, column)
        value = self._literal_value(cell.value) if cell is not None else None
        self._cell_cache[key] = value
        return value

    def read_cell_metadata(self, sheet: str, row: int, column: int) -> dict[str, Any]:
        if row < 1 or column < 1:
            return {"sheet": sheet, "row": row, "column": column, "literal": None}
        key = (sheet, row, column)
        if key in self._metadata_cache:
            return dict(self._metadata_cache[key])
        if self._streaming:
            if self._metadata_workbook is None:
                import openpyxl

                self._metadata_workbook = openpyxl.load_workbook(
                    self._path, read_only=False, data_only=True, rich_text=True
                )
            cell = self._metadata_workbook[sheet].cell(row=row, column=column)
        else:
            cell = self._cell_object(sheet, row, column)
        raw_value = cell.value if cell is not None else None
        literal = self._literal_value(raw_value)
        # Evidence travels through JSON; retain the native type and Excel format
        # alongside the ISO value, without guessing the cell's scientific meaning.
        if isinstance(literal, (datetime, date, time)):
            literal = literal.isoformat()
        metadata: dict[str, Any] = {
            "sheet": sheet,
            "row": row,
            "column": column,
            "coordinate": getattr(cell, "coordinate", None) or f"{column}:{row}",
            "literal": literal,
            "raw_type": type(raw_value).__name__ if raw_value is not None else None,
            "data_type": _safe_attribute(cell, "data_type"),
        }
        number_format = _safe_attribute(cell, "number_format")
        if number_format not in (None, "General"):
            metadata["number_format"] = number_format
        style_id = _safe_attribute(cell, "style_id")
        if style_id not in (None, 0):
            metadata["style_id"] = style_id
        font = _font_evidence(_safe_attribute(cell, "font"))
        if font is not None:
            metadata["font"] = font
        if isinstance(raw_value, self._rich_text_type):
            offset = 0
            segments = []
            for part in raw_value:
                text = part if isinstance(part, str) else str(getattr(part, "text", ""))
                segment: dict[str, Any] = {
                    "text": text,
                    "char_start": offset,
                    "char_end": offset + len(text),
                }
                part_font = (
                    None if isinstance(part, str) else _font_evidence(_safe_attribute(part, "font"))
                )
                if part_font is not None:
                    segment["font"] = part_font
                segments.append(segment)
                offset += len(text)
            metadata["rich_text_segments"] = segments
        for merged in self.merged_regions(sheet):
            if (
                merged.min_row <= row <= merged.max_row
                and merged.min_col <= column <= merged.max_col
            ):
                metadata["merged_region"] = {
                    "min_row": merged.min_row,
                    "max_row": merged.max_row,
                    "min_col": merged.min_col,
                    "max_col": merged.max_col,
                    "is_anchor": row == merged.min_row and column == merged.min_col,
                }
                break
        self._metadata_cache[key] = metadata
        return dict(metadata)

    def iter_cell_metadata(self, sheet: str) -> Iterator[list[dict[str, Any]]]:
        rows, columns = self.dimensions(sheet)
        for row in range(1, rows + 1):
            yield [self.read_cell_metadata(sheet, row, column) for column in range(1, columns + 1)]


class XlsCellReader:
    def __init__(self, path: Path) -> None:
        try:
            import xlrd

            self._book = xlrd.open_workbook(str(path), formatting_info=True)
        except Exception as exc:  # noqa: BLE001
            raise UnreadableAsset(path, exc) from exc

    def sheet_names(self) -> Sequence[str]:
        return tuple(self._book.sheet_names())

    def dimensions(self, sheet: str) -> tuple[int, int]:
        worksheet = self._book.sheet_by_name(sheet)
        return int(worksheet.nrows), int(worksheet.ncols)

    def iter_rows(self, sheet: str) -> Iterator[list[Any]]:
        worksheet = self._book.sheet_by_name(sheet)
        for row in range(worksheet.nrows):
            yield [worksheet.cell_value(row, col) or None for col in range(worksheet.ncols)]

    def merged_regions(self, sheet: str) -> Sequence[MergedRegion]:
        worksheet = self._book.sheet_by_name(sheet)
        return tuple(
            MergedRegion(
                row_low + 1,
                row_high,
                col_low + 1,
                col_high,
                worksheet.cell_value(row_low, col_low) or None,
            )
            for row_low, row_high, col_low, col_high in worksheet.merged_cells
        )

    def read_cell(self, sheet: str, row: int, column: int) -> Any:
        if row < 1 or column < 1:
            return None
        worksheet = self._book.sheet_by_name(sheet)
        if row > worksheet.nrows or column > worksheet.ncols:
            return None
        return worksheet.cell_value(row - 1, column - 1) or None


class DelimitedTextReader:
    SHEET_NAME = "__default__"

    def __init__(self, path: Path, delimiter: str) -> None:
        try:
            self._path = path
            self._delimiter = delimiter
            with path.open("rb") as handle:
                sample = handle.read(65_536)
            for encoding in ("utf-8-sig", "gb18030", "latin-1"):
                try:
                    sample.decode(encoding)
                    self._encoding = encoding
                    break
                except UnicodeDecodeError:
                    continue
            else:  # latin-1 always decodes, retained for type checkers
                self._encoding = "latin-1"
        except Exception as exc:  # noqa: BLE001
            raise UnreadableAsset(path, exc) from exc
        self._dimensions: tuple[int, int] | None = None

    def _iter_raw(self) -> Iterator[list[Any]]:
        try:
            with self._path.open(newline="", encoding=self._encoding) as handle:
                for row in csv.reader(handle, delimiter=self._delimiter):
                    yield [value if value != "" else None for value in row]
        except Exception as exc:  # noqa: BLE001
            raise UnreadableAsset(self._path, exc) from exc

    def sheet_names(self) -> Sequence[str]:
        return (self.SHEET_NAME,)

    def dimensions(self, sheet: str) -> tuple[int, int]:
        if self._dimensions is None:
            rows = 0
            width = 0
            for row in self._iter_raw():
                rows += 1
                width = max(width, len(row))
            self._dimensions = (rows, width)
        return self._dimensions

    def iter_rows(self, sheet: str) -> Iterator[list[Any]]:
        width = self.dimensions(sheet)[1]
        for row in self._iter_raw():
            yield row + [None] * max(0, width - len(row))

    def merged_regions(self, sheet: str) -> Sequence[MergedRegion]:
        return ()

    def read_cell(self, sheet: str, row: int, column: int) -> Any:
        rows, width = self.dimensions(sheet)
        if row < 1 or column < 1 or row > rows or column > width:
            return None
        for row_number, values in enumerate(self._iter_raw(), 1):
            if row_number == row:
                return values[column - 1] if column <= len(values) else None
        return None


class _TableParser(HTMLParser):
    """Small HTML table parser preserving rowspan/colspan source geometry."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[Any]]] = []
        self.merges: list[list[MergedRegion]] = []
        self._in_table = False
        self._row: list[tuple[str, int, int]] = []
        self._rows: list[list[tuple[str, int, int]]] = []
        self._cell: list[str] | None = None
        self._rowspan = 1
        self._colspan = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            self._in_table = True
            self._rows = []
            return
        if not self._in_table:
            return
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"}:
            values = {key: value for key, value in attrs}
            self._cell = []
            try:
                self._rowspan = max(1, int(values.get("rowspan") or 1))
                self._colspan = max(1, int(values.get("colspan") or 1))
            except ValueError:
                self._rowspan = self._colspan = 1

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"} and self._cell is not None:
            self._row.append((" ".join("".join(self._cell).split()), self._rowspan, self._colspan))
            self._cell = None
        elif tag == "tr" and self._in_table:
            self._rows.append(self._row)
        elif tag == "table" and self._in_table:
            grid: list[list[Any]] = []
            merges: list[MergedRegion] = []
            occupied: dict[tuple[int, int], Any] = {}
            for r, row in enumerate(self._rows, 1):
                col = 1
                for value, rowspan, colspan in row:
                    while (r, col) in occupied:
                        col += 1
                    for rr in range(r, r + rowspan):
                        for cc in range(col, col + colspan):
                            occupied[(rr, cc)] = value
                    if rowspan > 1 or colspan > 1:
                        merges.append(
                            MergedRegion(r, r + rowspan - 1, col, col + colspan - 1, value)
                        )
                    col += colspan
            max_row = max((r for r, _c in occupied), default=0)
            max_col = max((c for _r, c in occupied), default=0)
            for r in range(1, max_row + 1):
                grid.append([occupied.get((r, c)) for c in range(1, max_col + 1)])
            self.tables.append(grid)
            self.merges.append(merges)
            self._in_table = False


class HtmlTableReader:
    def __init__(self, path: Path) -> None:
        try:
            if path.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("HTML source exceeds bounded table-reader size")
            parser = _TableParser()
            with path.open(encoding="utf-8", errors="replace") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), ""):
                    parser.feed(chunk)
            if not parser.tables:
                raise ValueError("HTML contains no table")
            self._tables = parser.tables
            self._merges = parser.merges
        except Exception as exc:  # noqa: BLE001
            raise UnreadableAsset(path, exc) from exc

    def sheet_names(self) -> Sequence[str]:
        return tuple(f"table{index}" for index in range(1, len(self._tables) + 1))

    def _index(self, sheet: str) -> int:
        match = re.fullmatch(r"table(\d+)", sheet)
        if not match or int(match.group(1)) < 1 or int(match.group(1)) > len(self._tables):
            raise KeyError(sheet)
        return int(match.group(1)) - 1

    def dimensions(self, sheet: str) -> tuple[int, int]:
        table = self._tables[self._index(sheet)]
        return len(table), max((len(row) for row in table), default=0)

    def iter_rows(self, sheet: str) -> Iterator[list[Any]]:
        width = self.dimensions(sheet)[1]
        for row in self._tables[self._index(sheet)]:
            yield row + [None] * (width - len(row))

    def merged_regions(self, sheet: str) -> Sequence[MergedRegion]:
        return tuple(self._merges[self._index(sheet)])

    def read_cell(self, sheet: str, row: int, column: int) -> Any:
        if row < 1 or column < 1:
            return None
        table = self._tables[self._index(sheet)]
        if row > len(table) or column > len(table[row - 1]):
            return None
        return table[row - 1][column - 1]


class MarkupTextReader:
    """Read native markup or literal sequence text blocks with source locators."""

    def __init__(self, path: Path) -> None:
        try:
            from .fulltext import extract_fulltext_blocks

            self._blocks = extract_fulltext_blocks(path)
        except Exception as exc:  # noqa: BLE001
            raise UnreadableAsset(path, exc) from exc

    def sheet_names(self) -> Sequence[str]:
        return ("document",)

    def dimensions(self, sheet: str) -> tuple[int, int]:
        return len(self._blocks), 1

    def iter_rows(self, sheet: str) -> Iterator[list[Any]]:
        for block in self._blocks:
            yield [block.text]

    def merged_regions(self, sheet: str) -> Sequence[MergedRegion]:
        return ()

    def read_cell(self, sheet: str, row: int, column: int) -> Any:
        if column != 1 or row < 1 or row > len(self._blocks):
            return None
        return self._blocks[row - 1].text

    def block_locator(self, row: int) -> dict[str, Any]:
        if row < 1 or row > len(self._blocks):
            return {}
        return dict(self._blocks[row - 1].locator or {})


class PdfTextReader:
    """Deterministic PDF reader using native words and physical page layout."""

    def __init__(self, path: Path, *, ocr_cache_root: Path | None = None) -> None:
        try:
            from .pdf_render import pdf_page_count

            self._path = Path(path)
            self._page_count = int(pdf_page_count(self._path))
            self._pages: dict[str, list[dict[str, Any]]] = {}
            self._layouts: dict[str, dict[str, Any]] = {}
            self._widths: dict[str, int] = {}
            self._ocr_cache_root = Path(ocr_cache_root) if ocr_cache_root is not None else None
            self._ocr_cache: dict[str, Any] | None = None
            self._ocr_tables: dict[str, dict[str, Any]] = {}
            if self._ocr_cache_root is not None:
                from .pdf_ocr import load_pdf_ocr_cache

                self._ocr_cache = load_pdf_ocr_cache(self._path, self._ocr_cache_root)
                for index, table in enumerate((self._ocr_cache or {}).get("tables") or (), 1):
                    sheet = f"ocr_page{int(table['page'])}_table{index}"
                    self._ocr_tables[sheet] = table
        except Exception as exc:  # noqa: BLE001 - normalize reader failures
            raise UnreadableAsset(path, exc) from exc

    def sheet_names(self) -> Sequence[str]:
        pages = tuple(f"page{index}" for index in range(1, self._page_count + 1))
        return pages + tuple(self._ocr_tables)

    def native_page_text(self, page: int) -> str:
        """Read prose directly, independently of the table column projection."""
        from .pdf_structured import extract_pdf_page_text

        return extract_pdf_page_text(self._path, page)

    def native_row_text(self, sheet: str, row: int) -> str:
        """Return the physical native row text without display-only separators."""
        rows = self._rows_for(sheet)
        if row < 1 or row > len(rows):
            raise IndexError(row)
        return str(rows[row - 1].get("text") or "")

    def ocr_table_sheets(self, page: int | None = None) -> Sequence[str]:
        """Return prepared MinerU table sheets, optionally restricted by page."""

        names = tuple(str(name) for name in self._ocr_tables)
        if page is None:
            return names
        return tuple(
            name for name in names if int(self._ocr_tables[name].get("page", -1)) == int(page)
        )

    def ocr_table_record(self, sheet: str) -> dict[str, Any] | None:
        """Expose one immutable-by-convention structured OCR table record."""

        table = self._ocr_table(str(sheet))
        return dict(table) if isinstance(table, dict) else None

    def _rows_for(self, sheet: str) -> list[dict[str, Any]]:
        if sheet not in self._pages:
            match = re.fullmatch(r"page(\d+)", sheet)
            if match is None:
                raise KeyError(sheet)
            page_number = int(match.group(1))
            if page_number < 1 or page_number > self._page_count:
                raise KeyError(sheet)
            from .pdf_structured import extract_pdf_page_rows

            layout = extract_pdf_page_rows(self._path, page_number)
            rows = list(layout.get("rows") or [])
            self._layouts[sheet] = layout
            self._widths[sheet] = int(layout.get("column_count") or 1)
            self._pages[sheet] = rows
        return self._pages[sheet]

    def _ocr_table(self, sheet: str) -> dict[str, Any] | None:
        return self._ocr_tables.get(sheet)

    def dimensions(self, sheet: str) -> tuple[int, int]:
        table = self._ocr_table(sheet)
        if table is not None:
            rows = table.get("rows") or []
            return len(rows), max((len(row) for row in rows), default=0)
        return len(self._rows_for(sheet)), self._widths[sheet]

    def iter_rows(self, sheet: str) -> Iterator[list[Any]]:
        table = self._ocr_table(sheet)
        if table is not None:
            width = self.dimensions(sheet)[1]
            for row in table.get("rows") or []:
                yield list(row) + [None] * max(0, width - len(row))
            return
        for row in self._rows_for(sheet):
            yield [cell.get("text") if cell else None for cell in row.get("cells") or ()]

    def merged_regions(self, sheet: str) -> Sequence[MergedRegion]:
        table = self._ocr_table(sheet)
        if table is not None:
            return tuple(
                MergedRegion(
                    int(region["row_range"][0]),
                    int(region["row_range"][1]),
                    int(region["column_range"][0]),
                    int(region["column_range"][1]),
                    region.get("value"),
                )
                for region in table.get("merged_regions") or ()
            )
        return ()

    def read_cell(self, sheet: str, row: int, column: int) -> Any:
        table = self._ocr_table(sheet)
        if table is not None:
            rows = list(self.iter_rows(sheet))
            return (
                rows[row - 1][column - 1]
                if 1 <= row <= len(rows) and 1 <= column <= len(rows[row - 1])
                else None
            )
        rows = self._rows_for(sheet)
        if row < 1 or row > len(rows) or column < 1 or column > self._widths[sheet]:
            return None
        cell = (rows[row - 1].get("cells") or [])[column - 1]
        return cell.get("text") if cell else None

    def ocr_status(self, sheet: str) -> str:
        table = self._ocr_table(sheet)
        if table is not None:
            return "prepared_partial" if table.get("quality_status") == "partial" else "prepared"
        if not re.fullmatch(r"page\d+", sheet):
            raise KeyError(sheet)
        rows = self._rows_for(sheet)
        if any(
            cell and str(cell.get("text") or "").strip()
            for row in rows
            for cell in row.get("cells") or ()
        ):
            return "native_text"
        page = int(sheet[4:])
        candidates = [
            item for item in self._ocr_tables.values() if int(item.get("page", -1)) == page
        ]
        if candidates:
            return (
                "prepared_partial"
                if any(item.get("quality_status") == "partial" for item in candidates)
                else "prepared"
            )
        return "ocr_required"

    def _ocr_locator(self, sheet: str, table: dict[str, Any]) -> dict[str, Any]:
        return {
            "page": int(table["page"]),
            "table_index": list(self._ocr_tables).index(sheet) + 1,
            "coordinate_space": "pdf_points",
            "extraction_path": "mineru_ocr",
            "ocr": True,
            "ocr_status": self.ocr_status(sheet),
            "bbox_normalized1000": table.get("bbox_normalized1000"),
            "bbox_pdf_points": table.get("bbox_pdf_points"),
            "page_size_pdf_points": table.get("page_size_pdf_points"),
            "raw_html": table.get("raw_html"),
            "cache_root": str(self._ocr_cache_root) if self._ocr_cache_root is not None else None,
        }

    def object_locator(self, sheet: str) -> dict[str, Any]:
        table = self._ocr_table(sheet)
        if table is not None:
            return self._ocr_locator(sheet, table)
        layout = self._layouts.get(sheet) or {}
        if sheet not in self._pages:
            self._rows_for(sheet)
            layout = self._layouts[sheet]
        return {
            "page": int(sheet[4:]),
            "frame": None,
            "coordinate_space": "pdf_points",
            "ocr_status": self.ocr_status(sheet),
            "ocr_cache_root": str(self._ocr_cache_root)
            if self._ocr_cache_root is not None
            else None,
            "layout": {
                "page_size": layout.get("page_size"),
                "column_starts": layout.get("column_starts"),
                "column_boundaries": layout.get("column_boundaries"),
                "header_rows": layout.get("header_rows"),
            },
        }

    def cell_evidence(self, sheet: str, row: int, column: int) -> dict[str, Any]:
        table = self._ocr_table(sheet)
        if table is not None:
            rows = table.get("rows") or []
            mapping = table.get("cell_map") or []
            cell_index = (
                mapping[row - 1][column - 1]
                if 1 <= row <= len(mapping) and 1 <= column <= len(mapping[row - 1])
                else None
            )
            raw_cells = table.get("raw_cells") or []
            raw_cell = (
                raw_cells[cell_index]
                if isinstance(cell_index, int) and 0 <= cell_index < len(raw_cells)
                else None
            )
            text = str(
                (
                    rows[row - 1][column - 1]
                    if 1 <= row <= len(rows) and 1 <= column <= len(rows[row - 1])
                    else ""
                )
                or ""
            )
            return {
                **self._ocr_locator(sheet, table),
                "row": row,
                "column": column,
                "char_span": [0, len(text)],
                "source_cell_index": cell_index,
                "source_cell": raw_cell,
                "bbox_scope": "table",
            }
        rows = self._rows_for(sheet)
        cell = None
        if 1 <= row <= len(rows) and 1 <= column <= self._widths[sheet]:
            cell = (rows[row - 1].get("cells") or [])[column - 1]
        text = str(cell.get("text") or "") if cell else ""
        evidence = {
            "page": int(sheet[4:]),
            "char_span": [0, len(text)],
            "coordinate_space": "pdf_points",
            "extraction_path": "text_layer",
        }
        if cell and cell.get("bbox"):
            evidence["bbox"] = [float(value) for value in cell["bbox"]]
            evidence["words"] = list(cell.get("words") or [])
        return evidence

    def save_original_crop(self, sheet: str, row: int, column: int, target: Path) -> Path:
        from .pdf_render import render_pdf_region

        table = self._ocr_table(sheet)
        if table is not None:
            bbox = table.get("bbox_pdf_points")
            if not bbox:
                raise ValueError(f"OCR table has no bbox: {sheet}")
            image, _ = render_pdf_region(self._path, int(table["page"]), bbox, dpi=150)
        else:
            evidence = self.cell_evidence(sheet, row, column)
            bbox = evidence.get("bbox")
            if not bbox:
                raise ValueError(f"PDF cell has no native bbox: {sheet} row={row} column={column}")
            image, _ = render_pdf_region(self._path, int(sheet[4:]), bbox, dpi=150)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(str(target))
        return target


class ImageReader:
    """One frame per sheet, retaining geometry for visual materialization."""

    def __init__(self, path: Path) -> None:
        try:
            from PIL import Image

            self._image = Image.open(path)
            self._frames = int(getattr(self._image, "n_frames", 1))
        except Exception as exc:  # noqa: BLE001
            raise UnreadableAsset(path, exc) from exc

    def sheet_names(self) -> Sequence[str]:
        return tuple(f"frame{index}" for index in range(1, self._frames + 1))

    def dimensions(self, sheet: str) -> tuple[int, int]:
        return 1, 1

    def iter_rows(self, sheet: str) -> Iterator[list[Any]]:
        yield [None]

    def merged_regions(self, sheet: str) -> Sequence[MergedRegion]:
        return ()

    def read_cell(self, sheet: str, row: int, column: int) -> Any:
        return None

    def object_locator(self, sheet: str) -> dict[str, Any]:
        self._image.seek(int(sheet[5:]) - 1)
        return {
            "page": None,
            "frame": int(sheet[5:]),
            "bbox": [0, 0, self._image.width, self._image.height],
            "coordinate_space": "source_image_pixels",
        }

    def cell_evidence(self, sheet: str, row: int, column: int) -> dict[str, Any]:
        return {**self.object_locator(sheet), "extraction_path": "image_geometry"}

    def save_original_crop(self, sheet: str, row: int, column: int, target: Path) -> Path:
        from PIL import ImageOps

        self._image.seek(int(sheet[5:]) - 1)
        crop = ImageOps.exif_transpose(self._image.convert("RGB"))
        target.parent.mkdir(parents=True, exist_ok=True)
        crop.save(target)
        return target


class DocxReader:
    """Minimal OOXML reader for paragraphs and simple tables."""

    def __init__(self, path: Path) -> None:
        try:
            from xml.etree import ElementTree

            with zipfile.ZipFile(path) as archive:
                info = archive.getinfo("word/document.xml")
                if info.file_size > 64 * 1024 * 1024:
                    raise ValueError("DOCX document.xml exceeds bounded reader size")
                with archive.open(info) as stream:
                    root = ElementTree.parse(stream).getroot()
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            tables = []
            for table in root.findall(".//w:tbl", ns):
                rows = []
                for tr in table.findall("w:tr", ns):
                    row = []
                    for tc in tr.findall("w:tc", ns):
                        row.append(
                            " ".join(text.text or "" for text in tc.findall(".//w:t", ns)).strip()
                        )
                    rows.append(row)
                tables.append(rows)
            self._tables = tables
        except Exception as exc:  # noqa: BLE001
            raise UnreadableAsset(path, exc) from exc

    def sheet_names(self) -> Sequence[str]:
        return tuple(f"table{index}" for index in range(1, len(self._tables) + 1)) or ("document",)

    def dimensions(self, sheet: str) -> tuple[int, int]:
        if sheet == "document":
            return 0, 0
        table = self._tables[int(sheet[5:]) - 1]
        return len(table), max((len(row) for row in table), default=0)

    def iter_rows(self, sheet: str) -> Iterator[list[Any]]:
        if sheet != "document":
            width = self.dimensions(sheet)[1]
            for row in self._tables[int(sheet[5:]) - 1]:
                yield row + [None] * (width - len(row))

    def merged_regions(self, sheet: str) -> Sequence[MergedRegion]:
        return ()

    def read_cell(self, sheet: str, row: int, column: int) -> Any:
        rows = list(self.iter_rows(sheet))
        return (
            rows[row - 1][column - 1]
            if 1 <= row <= len(rows) and 1 <= column <= len(rows[row - 1])
            else None
        )


def open_source_reader(
    path: Path,
    *,
    deterministic_only: bool = False,
    ocr_cache_root: Path | None = None,
) -> SourceCellReader:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm"}:
        return ExcelCellReader(path)
    if suffix == ".xls":
        return XlsCellReader(path)
    if suffix == ".csv":
        return DelimitedTextReader(path, ",")
    if suffix == ".tsv":
        return DelimitedTextReader(path, "\t")
    if suffix in {".html", ".htm", ".xhtml"}:
        try:
            return HtmlTableReader(path)
        except UnreadableAsset:
            return MarkupTextReader(path)
    if suffix in {".xml", ".jats", ".nxml", ".seq"}:
        return MarkupTextReader(path)
    if suffix == ".docx":
        return DocxReader(path)
    if suffix == ".pdf":
        return PdfTextReader(path, ocr_cache_root=ocr_cache_root)
    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".webp"}:
        return ImageReader(path)
    raise UnsupportedAssetFormat(suffix or "<none>")


__all__ = [
    "DelimitedTextReader",
    "ExcelCellReader",
    "HtmlTableReader",
    "ImageReader",
    "MarkupTextReader",
    "MergedRegion",
    "PdfTextReader",
    "SourceCellReader",
    "UnsupportedAssetFormat",
    "UnreadableAsset",
    "XlsCellReader",
    "open_source_reader",
]

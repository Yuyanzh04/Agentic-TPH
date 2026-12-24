"""Read-only original-source tools for ArticleAgent."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .archives import extract_member_chain
from .source_reader import open_source_reader

MAX_MEMBER_BYTES = 2_000_000_000


@dataclass(frozen=True, slots=True)
class AssetRef:
    asset_id: str
    source_path: str
    member_path: str | None = None
    source_format: str | None = None
    asset_root_path: str | None = None


class ArticleScopedFileTools:
    """A reader that exposes only assets in one article manifest."""

    def __init__(
        self,
        manifest: Mapping[str, Any],
        *,
        article_id: str,
        m2_units: Path | None = None,
        temp_root: Path,
    ) -> None:
        if temp_root is None:
            raise ValueError(
                "temp_root is required; choose a scratch directory under the run output parent"
            )
        self.article_id = str(article_id)
        self.temp_root = Path(temp_root)
        self.temp_root.mkdir(parents=True, exist_ok=True)
        self.rows_read = 0
        self.bytes_read = 0
        self._assets: dict[tuple[str, str | None], AssetRef] = {}
        for raw in manifest.get("assets") or ():
            if not isinstance(raw, Mapping):
                continue
            asset = AssetRef(
                str(raw.get("asset_id") or ""),
                str(raw.get("source_path") or ""),
                raw.get("member_path"),
                raw.get("source_format"),
                str(raw.get("asset_root_path") or "") or None,
            )
            if asset.asset_id:
                key = (asset.asset_id, asset.member_path)
                if key in self._assets:
                    raise ValueError(f"duplicate article asset declaration: {key!r}")
                self._assets[key] = asset
        self._m2_units: list[tuple[str, dict[str, Any]]] = []
        if m2_units and Path(m2_units).is_file():
            with Path(m2_units).open(encoding="utf-8") as handle:
                for index, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    if not isinstance(value, Mapping):
                        continue
                    unit = dict(value)
                    unit_id = str(unit.get("unit_id") or f"preview-{index}")
                    unit.setdefault("locator", {})
                    unit["locator"] = {**dict(unit["locator"] or {}), "segment_id": unit_id}
                    self._m2_units.append((unit_id, unit))

    def _asset(self, asset_id: str, member_path: str | None = None) -> AssetRef:
        value = self._assets.get((str(asset_id), member_path))
        if value is None:
            matches = [ref for (key, _member), ref in self._assets.items() if key == str(asset_id)]
            if len(matches) != 1:
                raise ValueError(f"asset is not uniquely listed: {asset_id!r}, {member_path!r}")
            value = matches[0]
        return value

    def _source(self, ref: AssetRef) -> Path:
        source = Path(ref.source_path).expanduser()
        source = Path(re.sub(r"/+$", "", str(source)) or str(source))
        if source.is_symlink():
            raise ValueError(f"symlink assets are not allowed: {source}")
        current_check = source.parent
        components = list(source.parts)
        if source.is_absolute():
            current_check = Path(source.anchor)
            for part in components[1:-1]:
                current_check = current_check / part
                if current_check.is_symlink():
                    raise ValueError(f"symlink path component is not allowed: {current_check}")
        if not source.is_file():
            raise FileNotFoundError(source)
        if ref.asset_root_path:
            root = Path(ref.asset_root_path).expanduser()
            if root.is_symlink() or not root.is_dir():
                raise ValueError(f"asset root is unavailable or symlinked: {root}")
            try:
                source.resolve().relative_to(root.resolve())
            except ValueError as exc:
                raise ValueError(f"asset source is outside its declared root: {source}") from exc
            current = root
            try:
                relative = source.relative_to(root)
            except ValueError:
                relative = Path(source.name)
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    raise ValueError(f"symlink path component is not allowed: {current}")
        if not ref.member_path:
            return source
        target = extract_member_chain(
            source,
            ref.member_path,
            scratch_root=self.temp_root,
            label=ref.asset_id,
        )
        self.bytes_read += target.stat().st_size
        return target

    @staticmethod
    def _locator(
        ref: AssetRef,
        *,
        sheet: str | None = None,
        row: int | None = None,
        column: int | None = None,
    ) -> dict[str, Any]:
        locator = {
            "asset_id": ref.asset_id,
            "source_path": ref.source_path,
            "member_path": ref.member_path,
        }
        if sheet is not None:
            locator["sheet"] = sheet
        if row is not None:
            locator["row"] = int(row)
        if column is not None:
            locator["column"] = int(column)
        return locator

    def inspect_workbook(self, asset_id: str, member_path: str | None = None) -> dict[str, Any]:
        ref = self._asset(asset_id, member_path)
        path = self._source(ref)
        reader = open_source_reader(path, deterministic_only=True)
        sheets = []
        for sheet in reader.sheet_names():
            rows, columns = reader.dimensions(sheet)
            sheets.append(
                {
                    "sheet": sheet,
                    "rows": rows,
                    "columns": columns,
                    "merged_regions": [
                        {
                            "min_row": region.min_row,
                            "max_row": region.max_row,
                            "min_col": region.min_col,
                            "max_col": region.max_col,
                        }
                        for region in reader.merged_regions(sheet)
                    ],
                }
            )
        return {
            "ok": True,
            "asset_id": ref.asset_id,
            "source_format": ref.source_format,
            "sheets": sheets,
        }

    def _rows(self, ref: AssetRef, sheet: str, start: int, limit: int) -> list[dict[str, Any]]:
        reader = open_source_reader(self._source(ref), deterministic_only=True)
        rows, columns = reader.dimensions(sheet)
        if start < 1 or limit < 1:
            raise ValueError("start and limit are positive")
        end = min(rows, start + limit - 1)
        result = []
        for row_number in range(start, end + 1):
            values = [
                reader.read_cell(sheet, row_number, column) for column in range(1, columns + 1)
            ]
            locator = self._locator(ref, sheet=sheet, row=row_number)
            block_locator = getattr(reader, "block_locator", None)
            if callable(block_locator):
                block_meta = dict(block_locator(row_number) or {})
                block_meta.setdefault("block_index", row_number)
                locator.update(block_meta)
            else:
                block_meta = {}
            cells = [
                {
                    "column": column,
                    "value": value,
                    "locator": {
                        **self._locator(ref, sheet=sheet, row=row_number, column=column),
                        **block_meta,
                    },
                }
                for column, value in enumerate(values, 1)
            ]
            result.append({"row": row_number, "values": values, "cells": cells, "locator": locator})
        self.rows_read += len(result)
        return result

    def preview_rows(
        self,
        asset_id: str,
        sheet: str,
        start: int = 1,
        limit: int = 10,
        member_path: str | None = None,
    ) -> dict[str, Any]:
        ref = self._asset(asset_id, member_path)
        return {
            "ok": True,
            "asset_id": ref.asset_id,
            "sheet": sheet,
            "rows": self._rows(ref, sheet, int(start), int(limit)),
        }

    def fetch_evidence_rows(
        self, asset_id: str, sheet: str, row_ids: list[int], member_path: str | None = None
    ) -> dict[str, Any]:
        ref = self._asset(asset_id, member_path)
        if not isinstance(row_ids, list) or not row_ids:
            raise ValueError("row_ids must be a nonempty list")
        if any(isinstance(row, bool) or not isinstance(row, int) or row < 1 for row in row_ids):
            raise ValueError("row_ids must contain positive integers")
        rows = []
        for row_id in row_ids:
            rows.extend(self._rows(ref, sheet, row_id, 1))
        return {"ok": True, "asset_id": ref.asset_id, "sheet": sheet, "rows": rows}

    def column_profile(
        self,
        asset_id: str,
        sheet: str,
        columns: list[int] | None = None,
        member_path: str | None = None,
    ) -> dict[str, Any]:
        ref = self._asset(asset_id, member_path)
        reader = open_source_reader(self._source(ref), deterministic_only=True)
        rows, width = reader.dimensions(sheet)
        selected = columns or list(range(1, width + 1))
        values = {column: [] for column in selected}
        for row in reader.iter_rows(sheet):
            self.rows_read += 1
            for column in selected:
                if 1 <= column <= len(row) and row[column - 1] not in (None, ""):
                    values[column].append(row[column - 1])
        return {
            "ok": True,
            "asset_id": ref.asset_id,
            "sheet": sheet,
            "columns": [
                {
                    "column": c,
                    "nonempty": len(v),
                    "unique": len({str(x) for x in v}),
                    "samples": [str(x)[:200] for x in v[:10]],
                }
                for c, v in values.items()
            ],
        }

    def query_rows(
        self,
        asset_id: str,
        sheet: str,
        filters: Mapping[str, Any] | None = None,
        columns: list[int] | None = None,
        order_by: Any = None,
        limit: int = 20,
        member_path: str | None = None,
    ) -> dict[str, Any]:
        del order_by
        ref = self._asset(asset_id, member_path)
        reader = open_source_reader(self._source(ref), deterministic_only=True)
        row_count, width = reader.dimensions(sheet)
        wanted = columns or list(range(1, width + 1))
        predicate = dict(filters or {})
        result = []
        for row_number in range(1, row_count + 1):
            values = [reader.read_cell(sheet, row_number, column) for column in range(1, width + 1)]
            if predicate:
                matched = True
                for raw_column, expected in predicate.items():
                    column = int(raw_column)
                    if (
                        column < 1
                        or column > len(values)
                        or str(values[column - 1]) != str(expected)
                    ):
                        matched = False
                        break
                if not matched:
                    continue
            selected = [
                values[column - 1] if 1 <= column <= len(values) else None for column in wanted
            ]
            block_locator = getattr(reader, "block_locator", None)
            locator = self._locator(ref, sheet=sheet, row=row_number)
            if callable(block_locator):
                block_meta = dict(block_locator(row_number) or {})
                block_meta.setdefault("block_index", row_number)
                locator.update(block_meta)
            result.append({"row": row_number, "values": selected, "locator": locator})
            if len(result) >= int(limit):
                break
        self.rows_read += len(result)
        return {"ok": True, "asset_id": ref.asset_id, "sheet": sheet, "rows": result}

    def search_literal(self, term: str, limit: int = 50) -> dict[str, Any]:
        needle = str(term)
        if not needle:
            raise ValueError("term is required")
        matches = []
        for ref in self._assets.values():
            reader = open_source_reader(self._source(ref), deterministic_only=True)
            for sheet in reader.sheet_names():
                rows, width = reader.dimensions(sheet)
                for row_number in range(1, rows + 1):
                    values = [
                        reader.read_cell(sheet, row_number, column)
                        for column in range(1, width + 1)
                    ]
                    for column, value in enumerate(values, 1):
                        if value is not None and needle.casefold() in str(value).casefold():
                            locator = self._locator(ref, sheet=sheet, row=row_number, column=column)
                            block_locator = getattr(reader, "block_locator", None)
                            if callable(block_locator):
                                block_meta = dict(block_locator(row_number) or {})
                                block_meta.setdefault("block_index", row_number)
                                locator.update(block_meta)
                            matches.append({"value": value, "locator": locator})
                            if len(matches) >= int(limit):
                                return {"ok": True, "term": needle, "matches": matches}
                self.rows_read += rows
        return {"ok": True, "term": needle, "matches": matches}

    def render_region(
        self,
        asset_id: str,
        member_path: str | None = None,
        page: int | None = None,
        frame: int | None = None,
        bbox: list[float] | None = None,
        dpi: float = 150,
        media_member: str | None = None,
    ) -> dict[str, Any]:
        dpi = float(dpi)
        if not math.isfinite(dpi) or dpi <= 0:
            raise ValueError("PDF render dpi must be finite and positive")
        ref = self._asset(asset_id, member_path)
        source = self._source(ref)
        target = (
            self.temp_root
            / "renders"
            / f"render-{len(list((self.temp_root / 'renders').glob('*'))) + 1:04d}.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        box = tuple(float(value) for value in bbox) if bbox else None
        if media_member:
            import zipfile

            with zipfile.ZipFile(source) as archive:
                original_media = (
                    self.temp_root
                    / "media"
                    / (
                        str(len(list((self.temp_root / "media").glob("*"))))
                        + Path(media_member).suffix
                    )
                )
                original_media.parent.mkdir(parents=True, exist_ok=True)
                original_media.write_bytes(archive.read(media_member))
                source = original_media
        if source.suffix.lower() == ".pdf":
            from .pdf_render import render_pdf_region
            from .pdf_structured import extract_pdf_reading_text

            page_number = int(page or 1)
            image, clip = render_pdf_region(source, page_number, box, dpi=dpi)
            text = extract_pdf_reading_text(source, page_number, clip)
            image.save(str(target))
            locator = {
                "asset_id": ref.asset_id,
                "source_path": ref.source_path,
                "member_path": ref.member_path,
                "page": page_number,
                "bbox": [float(value) for value in clip],
                "coordinate_space": "pdf_points",
                "render_dpi": dpi,
                "pixel_width": image.width,
                "pixel_height": image.height,
            }
            import pymupdf as fitz

            with fitz.open(source) as document:
                # Native PDF image extents, not inferred panel boxes or a crop policy.
                regions = {
                    tuple(item["bbox"]): {
                        "bbox": list(item["bbox"]),
                        "width": item["width"],
                        "height": item["height"],
                    }
                    for item in document[page_number - 1].get_image_info()
                }
            locator["embedded_image_regions"] = [
                item
                for box, item in regions.items()
                if not any(
                    box != outer and fitz.Rect(outer).contains(fitz.Rect(box)) for outer in regions
                )
            ]
        else:
            from PIL import Image, ImageOps

            with Image.open(source) as image:
                frame_number = int(frame or 1)
                if frame_number < 1 or frame_number > int(getattr(image, "n_frames", 1)):
                    raise ValueError("frame is outside image")
                image.seek(frame_number - 1)
                rendered = ImageOps.exif_transpose(image.convert("RGB"))
                clip = box or (0.0, 0.0, float(rendered.width), float(rendered.height))
                if (
                    clip[0] < 0
                    or clip[1] < 0
                    or clip[2] > rendered.width
                    or clip[3] > rendered.height
                ):
                    raise ValueError("bbox is outside image")
                cropped = rendered.crop(tuple(round(value) for value in clip))
                cropped.save(target)
                text = ""
                locator = {
                    "asset_id": ref.asset_id,
                    "source_path": ref.source_path,
                    "member_path": ref.member_path,
                    "frame": frame_number,
                    "bbox": [float(value) for value in clip],
                    "coordinate_space": "source_image_pixels",
                    "pixel_width": cropped.width,
                    "pixel_height": cropped.height,
                    "original_pixel_width": rendered.width,
                    "original_pixel_height": rendered.height,
                    "resolution_note": "Raster pixels retain original resolution; dpi only affects PDF rendering. Increasing dpi does not add detail here. If labels remain unreadable, use the matching original PDF page or a higher-resolution source.",
                }
        if media_member:
            locator["media_member"] = media_member
        self.bytes_read += target.stat().st_size
        return {"ok": True, "text": text[:12_000], "crop_path": str(target), "locator": locator}

    def inspect_glyph(self, *, asset_id, image_path, locator, bbox, scale=6, context_pixels=50):
        """Magnify a model-selected region, retaining its original coordinate system."""
        from PIL import Image

        scale, context_pixels = float(scale), float(context_pixels)
        if (
            not math.isfinite(scale)
            or scale <= 0
            or not math.isfinite(context_pixels)
            or context_pixels < 0
        ):
            raise ValueError("scale must be positive and context_pixels nonnegative")
        base = locator.get("bbox")
        if not base or len(bbox) != 4 or not all(math.isfinite(float(x)) for x in bbox):
            raise ValueError(
                "inspect_glyph requires a bounded observed image and a source-coordinate bbox"
            )
        left, top, right, bottom = map(float, bbox)
        if not (base[0] <= left < right <= base[2] and base[1] <= top < bottom <= base[3]):
            raise ValueError(
                "Glyph bbox must be inside the supplied image; request a wider original view first"
            )
        with Image.open(image_path) as image:
            width, height = image.size
        pad_x = context_pixels * (base[2] - base[0]) / width
        pad_y = context_pixels * (base[3] - base[1]) / height
        # Context comes from the original source, not merely the previous
        # crop: a clipped bracket/underline must be recoverable by expanding.
        bounds = list(base)
        if locator.get("coordinate_space") == "pdf_points":
            import pymupdf as fitz

            source = self._source(self._asset(asset_id, locator.get("member_path")))
            with fitz.open(source) as document:
                bounds = list(document[int(locator["page"]) - 1].rect)
        elif locator.get("original_pixel_width") and locator.get("original_pixel_height"):
            bounds = [0, 0, locator["original_pixel_width"], locator["original_pixel_height"]]
        region = [
            max(bounds[0], left - pad_x),
            max(bounds[1], top - pad_y),
            min(bounds[2], right + pad_x),
            min(bounds[3], bottom + pad_y),
        ]
        result = self.render_region(
            asset_id=asset_id,
            member_path=locator.get("member_path"),
            page=locator.get("page"),
            frame=locator.get("frame"),
            media_member=locator.get("media_member"),
            bbox=region,
            dpi=float(locator.get("render_dpi", 300)) * scale,
        )
        result["locator"].update(
            glyph_focus_bbox=[left, top, right, bottom],
            context_pixels=context_pixels,
            requested_scale=scale,
        )
        if result["locator"]["coordinate_space"] == "source_image_pixels":
            with Image.open(result["crop_path"]) as image:
                enlarged = image.resize(
                    (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                    resample=Image.Resampling.NEAREST,
                )
                enlarged.save(result["crop_path"])
            result["locator"].update(
                pixel_width=enlarged.width,
                pixel_height=enlarged.height,
                magnification_note="Nearest-neighbour display enlargement; no new source pixels or characters inferred",
            )
        if locator.get("page") and not locator.get("media_member"):
            source = self._source(self._asset(asset_id, locator.get("member_path")))
            if source.suffix.lower() == ".pdf":
                import pymupdf as fitz

                with fitz.open(source) as document:
                    blocks = document[int(locator["page"]) - 1].get_text(
                        "dict", clip=fitz.Rect(region)
                    )["blocks"]
                result["native_spans"] = [
                    dict(span)
                    for block in blocks
                    if block.get("type") == 0
                    for line in block.get("lines", [])
                    for span in line.get("spans", [])
                ]
                result["native_text_policy"] = (
                    "Unnormalized PDF text spans with font flags/size/coordinates. Raster-only glyphs may have no native span. Compare independently; do not overwrite the image transcription."
                )
        return result


__all__ = ["ArticleScopedFileTools", "AssetRef"]

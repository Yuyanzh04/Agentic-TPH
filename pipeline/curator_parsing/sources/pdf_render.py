"""Render original PDF pixels with one top-left PDF-point coordinate contract."""

from pathlib import Path

import pypdfium2 as pdfium


def pdf_page_count(path: Path) -> int:
    with pdfium.PdfDocument(str(path)) as document:
        return len(document)


def pdf_page_size(path: Path, page: int) -> tuple[float, float]:
    with pdfium.PdfDocument(str(path)) as document:
        if page < 1 or page > len(document):
            raise ValueError(f"PDF page is outside source: {page}")
        surface = document[page - 1]
        try:
            return tuple(float(value) for value in surface.get_size())
        finally:
            surface.close()


def render_pdf_region(path: Path, page: int, bbox=None, *, dpi: float = 150):
    """Return detached RGB pixels and their exact source rectangle in PDF points."""
    with pdfium.PdfDocument(str(path)) as document:
        if page < 1 or page > len(document):
            raise ValueError(f"PDF page is outside source: {page}")
        surface = document[page - 1]
        try:
            width, height = surface.get_size()
            box = list(map(float, bbox)) if bbox is not None else [0.0, 0.0, width, height]
            if (
                len(box) != 4
                or box[0] < 0
                or box[1] < 0
                or box[2] > width
                or box[3] > height
                or box[0] >= box[2]
                or box[1] >= box[3]
            ):
                raise ValueError(f"PDF bbox is outside page: {box}")
            if dpi <= 0:
                raise ValueError("PDF rendering dpi must be positive")
            scale = dpi / 72
            bitmap = surface.render(scale=scale)
            try:
                image = bitmap.to_pil().convert("RGB").copy()
            finally:
                bitmap.close()
            image = image.crop(tuple(round(value * scale) for value in box))
            return image, box
        finally:
            surface.close()

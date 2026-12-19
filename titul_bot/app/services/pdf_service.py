"""Phase 2 — Low-RAM multi-page PDF streaming renderer using ``pypdfium2``.

Renders one PDF page at a time at ~200 DPI, converts it to a BGR ``np.ndarray``,
and immediately closes both the page bitmap and PDFium page handle so memory
usage stays flat even for 50+ page scanned batches.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_PDF_DPI = 200
BLANK_PAGE_DARK_RATIO_THRESHOLD = 0.002  # < 0.2% dark pixels -> blank page


def get_pdf_page_count(pdf_source: bytes | str | Path) -> int:
    """Return the number of pages in a PDF without rendering any bitmaps."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_source)
    try:
        return len(doc)
    finally:
        doc.close()


def is_blank_page(image_bgr: np.ndarray | None) -> bool:
    """Return True if a rendered PDF page is virtually empty / solid white or black."""
    if image_bgr is None or image_bgr.size == 0:
        return True
    gray = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if image_bgr.ndim == 3
        else image_bgr
    )
    # Completely uniform image (all white, all black, or solid gray) -> blank
    if float(gray.std()) < 3.0:
        return True
    # Almost no ink/features darker than background
    bg = float(np.percentile(gray, 95))
    if bg < 20.0:
        return True
    dark_thresh = max(10.0, bg - 45.0)
    dark_ratio = float((gray < dark_thresh).sum()) / float(gray.size)
    return dark_ratio < BLANK_PAGE_DARK_RATIO_THRESHOLD


def render_pdf_page_bgr(
    doc, page_index: int, *, dpi: int = DEFAULT_PDF_DPI
) -> np.ndarray:
    """Render a single page from an open ``PdfDocument`` and immediately free handles."""
    scale = float(dpi) / 72.0
    page = doc[page_index]
    bitmap = None
    try:
        bitmap = page.render(scale=scale)
        # pypdfium2 returns BGRx / BGR / RGB depending on rev_byteorder.
        # Request BGR directly (rev_byteorder=False is BGRA on little-endian);
        # using PIL or to_numpy with explicit channel handling is safest & fastest.
        arr = bitmap.to_numpy()
        if arr.ndim == 2:
            bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.shape[2] == 4:
            # Default pypdfium2 to_numpy() layout is BGRA (rev_byteorder=False).
            # Slicing BGRA and passing to ascontiguousarray already allocates a fresh array.
            bgr = np.ascontiguousarray(arr[:, :, :3])
            return bgr if not np.shares_memory(bgr, arr) else bgr.copy()
        else:
            bgr = np.ascontiguousarray(arr)
            return bgr if not np.shares_memory(bgr, arr) else bgr.copy()
    finally:
        if bitmap is not None:
            try:
                bitmap.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            page.close()
        except Exception:  # noqa: BLE001
            pass


def iter_pdf_pages_bgr(
    pdf_source: bytes | str | Path,
    *,
    dpi: int = DEFAULT_PDF_DPI,
) -> Iterator[tuple[int, int, np.ndarray | None, str | None]]:
    """Lazily yield ``(page_num_1based, total_pages, image_bgr, error_msg)``.

    Each page is rendered on demand and its PDFium bitmap/page handles are
    released before yielding to the caller, keeping peak RAM bounded to ~1 page.
    Per-page rendering failures yield ``(page_num, total, None, error_msg)``
    instead of aborting subsequent pages.
    """
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_source)
    try:
        total = len(doc)
        for idx in range(total):
            try:
                img = render_pdf_page_bgr(doc, idx, dpi=dpi)
                yield idx + 1, total, img, None
            except Exception as exc:  # noqa: BLE001
                logger.warning("PDF page %d/%d render failed: %s", idx + 1, total, exc)
                yield idx + 1, total, None, str(exc)
    finally:
        doc.close()

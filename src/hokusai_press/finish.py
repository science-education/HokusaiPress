"""Finishing the built PDF: pages taken out, and a cover put in front.

Both are decided once (``run`` / ``rebuild`` options) and kept with the book,
so a later ``rebuild`` gives the same PDF:

    doc_meta["drop"]  = {"spec": "1-2", "pages": [page_index, ...],
                         "blanks_before": [page_index, ...]}
    doc_meta["cover"] = {"image": "<file name>", "md5": "...",
                         "fit": "height" | "width", "blank_back": true,
                         # a cover taken over from a finished PDF also has:
                         "size_pt": [w, h], "mark": "<ISBN>",
                         # the page after the cover is the scanned inside cover:
                         "scanned_verso": true}
    doc_asset(doc_id, "cover") = the cover image file's bytes

--drop-pages counts the pages of the PDF as it is built without drops or a
cover (1 = its first page), so a blank the run inserted counts too (an NDL
scan whose first frames are a colour chart and a blank). The pages are kept
by page_index -- and an inserted blank by the page it stands before -- so
they stay the same pages when the numbering around them shifts.

Adding a cover never takes a page out: the scanned cover stays unless it is
dropped too, e.g. ``--drop-pages 1 --cover-image front.jpg``. ``fit`` is the
side of the cover page made equal to the body pages: height (the width
follows the image) or width (the height follows the image); the image is
never cut or padded.

A cover recorded from an existing finished PDF keeps that PDF's cover page
exactly: "size_pt" fixes the page size (the body may have been rebuilt to a
slightly different size since) and the image is used as it was embedded
(not upscaled or encoded again); "mark" is the /HokusaiPressCover value
(the ISBN the cover was looked up by). "scanned_verso" labels the page after
the cover 表紙裏 when that page is the scan of the inside cover (a booklet
scanned with its cover, whose scanned front was replaced and dropped).
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional, Sequence

DROP_KEY = "drop"
COVER_KEY = "cover"
COVER_ASSET = "cover"
FITS = ("height", "width")
NONE_WORDS = ("", "none")


def parse_page_spec(spec: str, count: int) -> list[int]:
    """'1-2,5' -> [0, 1, 4] (0-based, sorted) for a PDF of *count* pages."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            a, b = (int(x) for x in part.split("-", 1)) if "-" in part else (int(part),) * 2
        except ValueError:
            raise ValueError(f"--drop-pages: not a page or range: {part!r}") from None
        if a < 1 or b < a:
            raise ValueError(f"--drop-pages: pages start at 1 and ranges run low-high: {part!r}")
        if b > count:
            raise ValueError(f"--drop-pages: page {b} is past the last page ({count})")
        out.update(range(a - 1, b))
    if not out:
        raise ValueError("--drop-pages: no pages given (use 'none' to keep every page)")
    if len(out) >= count:
        raise ValueError("--drop-pages: that would take out every page")
    return sorted(out)


def drop_from_spec(spec: str, slots: Sequence) -> dict:
    """The stored form of *spec* for the built PDF's *slots* (navigation.
    output_slots(document, dropped=True): PageParams, or None for a blank
    inserted before the next slot's page)."""
    pages, blanks = [], []
    for i in parse_page_spec(spec, len(slots)):
        slot = slots[i]
        if slot is None:
            blanks.append(slots[i + 1].source.page_index)
        else:
            pages.append(slot.source.page_index)
    return {"spec": spec.strip(), "pages": pages, "blanks_before": blanks}


def apply_drop(document, meta: dict) -> None:
    """Set the document's dropped pages from doc_meta."""
    drop = meta.get(DROP_KEY) or {}
    document.drop_pages = list(drop.get("pages", []))
    document.drop_blanks_before = list(drop.get("blanks_before", []))


def configure(store, doc_id: str, meta: dict, slots: Sequence, *,
              drop: Optional[str] = None, cover_image: Optional[str] = None,
              cover_fit: Optional[str] = None, blank_back: Optional[bool] = None,
              keep_unset: bool) -> None:
    """Update *meta* (and the stored cover image) from the options.

    keep_unset=False (a full ``run``): what is not given is removed, so the
    book gets exactly the drops and cover of this run. keep_unset=True
    (``rebuild``): what is not given stays as stored; 'none' removes it.
    """
    if drop is not None and drop.strip().lower() not in NONE_WORDS:
        meta[DROP_KEY] = drop_from_spec(drop, slots)
    elif drop is not None or not keep_unset:
        meta.pop(DROP_KEY, None)

    if cover_fit is not None and cover_fit not in FITS:
        raise ValueError(f"--cover-fit must be one of {FITS}, not {cover_fit!r}")
    if cover_image is not None and cover_image.strip().lower() not in NONE_WORDS:
        data = read_cover_image(cover_image)
        store.set_doc_asset(doc_id, COVER_ASSET, data)
        meta[COVER_KEY] = {
            "image": os.path.basename(cover_image),
            "md5": hashlib.md5(data).hexdigest(),
            "fit": cover_fit or "height",
            "blank_back": True if blank_back is None else blank_back,
        }
    elif cover_image is not None or not keep_unset:
        meta.pop(COVER_KEY, None)
        store.delete_doc_asset(doc_id, COVER_ASSET)
    elif cover_fit is not None or blank_back is not None:
        if COVER_KEY not in meta:
            raise ValueError("no cover stored for this book: give --cover-image")
        cover = dict(meta[COVER_KEY])
        if cover_fit is not None:
            cover["fit"] = cover_fit
        if blank_back is not None:
            cover["blank_back"] = blank_back
        meta[COVER_KEY] = cover


def read_cover_image(path: str) -> bytes:
    import cv2
    import numpy as np

    with open(path, "rb") as f:
        data = f.read()
    if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
        raise ValueError(f"{path}: not an image file")
    return data


class _ShapeOnlyImage:
    """Minimal stand-in carrying only (h, w, c) when raw JPEG bytes pass through."""

    __slots__ = ("shape",)

    def __init__(self, height: int, width: int, channels: int = 3) -> None:
        self.shape = (height, width, channels)


def _jpeg_header_shape(data: bytes) -> tuple[int, int, int] | None:
    """Return (height, width, channels) for a gray/RGB JPEG without decoding pixels."""
    from io import BytesIO

    from PIL import Image

    try:
        with Image.open(BytesIO(data)) as im:
            if im.format != "JPEG" or im.mode not in ("L", "RGB"):
                return None
            w, h = im.size
            return h, w, (1 if im.mode == "L" else 3)
    except Exception:
        return None


def add_cover(out_pdf: str, meta: dict, image: Optional[bytes]) -> Optional[dict]:
    """Put the stored cover (and its blank verso) in front of *out_pdf*.
    Returns the cover's meta, or None when the book has no cover."""
    from .cover import insert_cover_pages

    cover = meta.get(COVER_KEY)
    if not cover:
        return None
    if image is None:
        raise ValueError(f"the cover image {cover.get('image')!r} is not in the DB")
    size = cover.get("size_pt")
    header_shape = _jpeg_header_shape(image) if size else None
    if header_shape is not None:
        bgr = _ShapeOnlyImage(*header_shape)
    else:
        import cv2
        import numpy as np

        bgr = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    tmp = out_pdf + ".cover.pdf"
    try:
        insert_cover_pages(out_pdf, tmp, bgr, source_name="local", isbn=cover.get("mark"),
                           blank_back=cover.get("blank_back", True),
                           fit=cover.get("fit", "height"),
                           size_pt=tuple(size) if size else None,
                           cover_jpeg=image if size else None)
        os.replace(tmp, out_pdf)
        if cover.get("scanned_verso"):
            _label_scanned_verso(out_pdf)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return cover


def _label_scanned_verso(pdf_path: str) -> None:
    import pikepdf

    from .navigation import COVER_LABELS, Label, _encode, read_labels

    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        labels = read_labels(pdf)
        if labels is None or len(labels) < 2:
            return
        labels[1] = Label(COVER_LABELS[1])
        pdf.Root.PageLabels = pdf.make_indirect(_encode(pdf, labels))
        pdf.save(deterministic_id=True)


def describe(meta: dict) -> list[str]:
    """Short lines for the run summary."""
    out = []
    if meta.get(DROP_KEY):
        out.append(f"dropped pages {meta[DROP_KEY]['spec']}")
    if meta.get(COVER_KEY):
        c = meta[COVER_KEY]
        out.append(f"cover {c['image']} (fit {c['fit']}"
                   f"{', blank verso' if c.get('blank_back', True) else ''})")
    return out

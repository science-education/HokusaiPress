"""Tests for 3-pass folio-aligned margin normalization (Pass 2a/2b/3) and halftone handling."""

from __future__ import annotations

import copy

import cv2
import numpy as np
import pytest

from hokusai_press.geometry.margin import normalize_margins, normalize_margins_pass1
from hokusai_press.model import Box, Deskew, Flag, Margin, PageParams, Region, RegionKind, SourceRef
from hokusai_press.nombre_reader import _detect_band_tokens, localize_folios_guided


DPI = 300.0
PX_PER_MM = DPI / 25.4


def _mm(v: float) -> float:
    return v * PX_PER_MM


def _to_mm(v: float) -> float:
    return v / PX_PER_MM


def _make_yokogaki_book_page(
    idx: int,
    *,
    body_dx_mm: float = 0.0,
    body_dy_mm: float = 0.0,
    nb_outer_x_mm: float | None = None,
    nb_y_mm: float = 192.0,
    nb_w_mm: float = 4.0,
    nb_h_mm: float = 3.0,
    page_number: int | None = None,
    nombre_source: str | None = "folio",
    centered: bool = False,
    paper_shift_x_mm: float = 0.0,
    paper_shift_y_mm: float = 0.0,
    extra_content_x1_mm: float | None = None,
    blank: bool = False,
) -> PageParams:
    """Create a realistic 140x210mm yokogaki page at 300 dpi.

    Body lines sit inside the sheet with optional scan shift (`paper_shift_*`)
    and optional typography start-corner shift (`body_dx_mm`, `body_dy_mm`, e.g.
    1-line chapter drop or indent while the printed folio stays fixed on paper).
    """
    pw, ph = _mm(140.0), _mm(210.0)
    # Body lines: 18 horizontal lines, 100mm wide
    bx0 = _mm(20.0 + paper_shift_x_mm + body_dx_mm)
    by0 = _mm(22.0 + paper_shift_y_mm + body_dy_mm)
    bx1 = _mm(120.0 + paper_shift_x_mm)
    lines = [
        Box(bx0, by0 + _mm(k * 8.0), bx1, by0 + _mm(k * 8.0 + 3.5))
        for k in range(18)
    ]
    regions = [Region(kind=RegionKind.TEXT, box=b, ocr_text="本文行") for b in lines]

    nb_box = None
    if nb_outer_x_mm is not None:
        ny0 = _mm(nb_y_mm + paper_shift_y_mm - nb_h_mm / 2.0)
        ny1 = _mm(nb_y_mm + paper_shift_y_mm + nb_h_mm / 2.0)
        if centered:
            ncx = _mm(nb_outer_x_mm + paper_shift_x_mm)
            nb_box = Box(ncx - _mm(nb_w_mm / 2.0), ny0, ncx + _mm(nb_w_mm / 2.0), ny1)
        elif idx % 2 == 0:
            # Recto (even 0-based index): outer edge = right (x1)
            nx1 = _mm(nb_outer_x_mm + paper_shift_x_mm)
            nb_box = Box(nx1 - _mm(nb_w_mm), ny0, nx1, ny1)
        else:
            # Verso (odd 0-based index): outer edge = left (x0)
            nx0 = _mm(nb_outer_x_mm + paper_shift_x_mm)
            nb_box = Box(nx0, ny0, nx0 + _mm(nb_w_mm), ny1)

    xs0 = [b.x0 for b in lines] + ([nb_box.x0] if nb_box else [])
    ys0 = [b.y0 for b in lines] + ([nb_box.y0] if nb_box else [])
    xs1 = [b.x1 for b in lines] + ([nb_box.x1] if nb_box else [])
    ys1 = [b.y1 for b in lines] + ([nb_box.y1] if nb_box else [])
    if extra_content_x1_mm is not None:
        xs1.append(_mm(extra_content_x1_mm + paper_shift_x_mm))
    content = Box(min(xs0), min(ys0), max(xs1), max(ys1))

    return PageParams(
        source=SourceRef(path="synthetic.pdf", page_index=idx),
        dpi=DPI,
        deskew=Deskew(0.0, 1.0),
        margin=Margin(
            content=content,
            confidence=0.95,
            nombre_box=nb_box,
            nombre_source=nombre_source if nb_box is not None else None,
            page_w=pw,
            page_h=ph,
        ),
        regions=regions,
        page_number=page_number,
        nombre_text=str(page_number) if page_number is not None else None,
        blank=blank,
    )


def test_outer_edge_alignment_across_digit_widths_and_shared_y():
    """1-digit (8), 2-digit (48), 3-digit (128) folios with different widths
    must align on the fore-edge outer boundary (right x1 on recto, left x0 on
    verso) and share one common vertical height across odd and even parities."""
    pages: list[PageParams] = []
    # 20 pages with body start-corner jitter + parity height difference in body
    widths_mm = {0: 2.0, 1: 2.0, 4: 4.0, 5: 4.0, 14: 6.5, 15: 6.5}  # 1/2/3-digit widths
    for i in range(20):
        # Introduce body start-corner variation (e.g. chapter drop / indent / ADF shift)
        # plus systematic 4mm Y difference in body start between odd and even pages!
        body_dx = (2.5 if i % 4 == 0 else (-2.0 if i % 5 == 0 else 0.0))
        body_dy = (4.0 if i % 2 == 1 else 0.0) + (3.0 if i in (4, 15) else 0.0)
        # Also include an unanchored page (exceeds ANCHOR_TOL_IN = 5.08mm)
        paper_dx = 7.0 if i == 10 else ((i % 3) - 1) * 1.5
        nb_outer = 125.0 if i % 2 == 0 else 15.0
        nb_w = widths_mm.get(i, 4.0)
        pages.append(
            _make_yokogaki_book_page(
                i,
                body_dx_mm=body_dx,
                body_dy_mm=body_dy,
                nb_outer_x_mm=nb_outer,
                nb_y_mm=192.0,
                nb_w_mm=nb_w,
                page_number=8 + i,
                paper_shift_x_mm=paper_dx,
            )
        )

    normalize_margins(pages, output_margin_mm=5.0)

    even_x1 = [_to_mm(p.margin.nombre_box.x1 - p.margin.crop.x0) for p in pages if p.source.page_index % 2 == 0]
    odd_x0 = [_to_mm(p.margin.nombre_box.x0 - p.margin.crop.x0) for p in pages if p.source.page_index % 2 == 1]
    all_cy = [
        _to_mm((p.margin.nombre_box.y0 + p.margin.nombre_box.y1) / 2.0 - p.margin.crop.y0)
        for p in pages
    ]

    # Outer edge matches across 1-, 2-, and 3-digit pages (< 0.1 mm spread)
    assert max(even_x1) - min(even_x1) < 0.1
    assert max(odd_x0) - min(odd_x0) < 0.1
    # Vertical height is shared across odd and even parities (< 0.1 mm spread)
    assert max(all_cy) - min(all_cy) < 0.1


def test_centered_nombre_aligns_on_center():
    pages = [
        _make_yokogaki_book_page(
            i,
            body_dx_mm=(3.0 if i % 3 == 0 else -1.5),
            body_dy_mm=(2.5 if i % 2 == 1 else 0.0),
            nb_outer_x_mm=70.0,
            nb_y_mm=192.0,
            nb_w_mm=(2.2 if i < 6 else 5.8),
            page_number=1 + i,
            centered=True,
        )
        for i in range(18)
    ]
    normalize_margins(pages, output_margin_mm=5.0)

    cxs = [
        _to_mm((p.margin.nombre_box.x0 + p.margin.nombre_box.x1) / 2.0 - p.margin.crop.x0)
        for p in pages
    ]
    cys = [
        _to_mm((p.margin.nombre_box.y0 + p.margin.nombre_box.y1) / 2.0 - p.margin.crop.y0)
        for p in pages
    ]
    assert max(cxs) - min(cxs) < 0.1
    assert max(cys) - min(cys) < 0.1


def test_bad_nombre_poison_pages_do_not_move_page():
    """Misidentified folios (stray dirt, forged sequential running-head kanji,
    fused wide running-head box, and 0010 p128 / 0012 p7 style large offsets)
    must be rejected with 0.00 mm movement from Pass 1 and 0 clips."""
    base_pages = [
        _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=(125.0 if i % 2 == 0 else 15.0),
            nb_y_mm=192.0,
            page_number=10 + i,
        )
        for i in range(20)
    ]

    # Poison 1 (page 4): stray mark / dirt near top-left, no sequence match
    base_pages[4].margin.nombre_box = Box(_mm(35.0), _mm(12.0), _mm(38.0), _mm(15.0))
    base_pages[4].page_number = None
    # Poison 2 (page 6): forged sequential running-head kanji at top band!
    base_pages[6].margin.nombre_box = Box(_mm(120.0), _mm(10.0), _mm(126.0), _mm(14.0))
    base_pages[6].page_number = 16  # matches dominant offset +10!
    # Poison 3 (page 8): running-head + folio fused into a wide box (25mm wide)
    base_pages[8].margin.nombre_box = Box(_mm(100.0), _mm(190.5), _mm(125.0), _mm(193.5))
    base_pages[8].page_number = 18
    # Poison 4 (page 10): forged sequential box 15mm off on an anchored page (0010 p128 / 0012 p7 type)
    base_pages[10].margin.nombre_box = Box(_mm(106.0), _mm(190.5), _mm(110.0), _mm(193.5))
    base_pages[10].page_number = 20

    pass1_pages = copy.deepcopy(base_pages)
    normalize_margins_pass1(pass1_pages, output_margin_mm=5.0)

    normalize_margins(base_pages, output_margin_mm=5.0)

    for pidx in (4, 6, 8, 10):
        c1 = pass1_pages[pidx].margin.crop
        c2 = base_pages[pidx].margin.crop
        assert abs(c2.x0 - c1.x0) < 1e-6
        assert abs(c2.y0 - c1.y0) < 1e-6
        assert abs(c2.x1 - c1.x1) < 1e-6
        assert abs(c2.y1 - c1.y1) < 1e-6

    # No page clips its content
    for p in base_pages:
        crop, c = p.margin.crop, p.margin.content
        assert crop.x0 <= c.x0 + 1e-6 and crop.x1 >= c.x1 - 1e-6
        assert crop.y0 <= c.y0 + 1e-6 and crop.y1 >= c.y1 - 1e-6


def test_no_trusted_nombre_or_geom_only_identical_to_pass1():
    """Books with only shape-only ('geom') folios, scattered legacy garbage,
    or too few trusted folios must produce output identical to Pass 1."""
    # Case 1: All pages have neatly aligned _detect_nombre ("geom") boxes -> MUST NOT activate
    geom_pages = [
        _make_yokogaki_book_page(
            i,
            body_dx_mm=(3.0 if i % 2 == 0 else -3.0),
            nb_outer_x_mm=(125.0 if i % 2 == 0 else 15.0),
            nb_y_mm=192.0,
            page_number=10 + i,
            nombre_source="geom",
        )
        for i in range(20)
    ]
    ref_geom = copy.deepcopy(geom_pages)
    normalize_margins_pass1(ref_geom, output_margin_mm=5.0)
    normalize_margins(geom_pages, output_margin_mm=5.0)
    for p, r in zip(geom_pages, ref_geom):
        assert p.margin.crop == r.margin.crop

    # Case 2: Corrupted legacy DB (nombre_source=None, page_number set, boxes scattered in running head)
    corrupt_pages = [
        _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=float(30 + (i * 23) % 80),
            nb_y_mm=(10.0 if i % 3 == 0 else 192.0),
            page_number=10 + i,
            nombre_source=None,
            centered=True,
        )
        for i in range(20)
    ]
    ref_corrupt = copy.deepcopy(corrupt_pages)
    normalize_margins_pass1(ref_corrupt, output_margin_mm=5.0)
    normalize_margins(corrupt_pages, output_margin_mm=5.0)
    for p, r in zip(corrupt_pages, ref_corrupt):
        assert p.margin.crop == r.margin.crop

    # Case 3: Too few trusted folios (only 4 pages out of 20)
    sparse_pages = [
        _make_yokogaki_book_page(
            i,
            body_dx_mm=(2.5 if i % 2 == 0 else -2.5),
            nb_outer_x_mm=(125.0 if i % 2 == 0 else 15.0) if i < 4 else None,
            nb_y_mm=192.0,
            page_number=(10 + i) if i < 4 else None,
        )
        for i in range(20)
    ]
    ref_sparse = copy.deepcopy(sparse_pages)
    normalize_margins_pass1(ref_sparse, output_margin_mm=5.0)
    normalize_margins(sparse_pages, output_margin_mm=5.0)
    for p, r in zip(sparse_pages, ref_sparse):
        assert p.margin.crop == r.margin.crop


def test_no_clip_no_scale_fill_blank_and_idempotent():
    """Verify no-clip clamp, zero scaling (crop_w/h unchanged), fill/blank/
    unnumbered pages remain at Pass 1, and repeated calls are bit-for-bit idempotent."""
    pages = [
        _make_yokogaki_book_page(
            i,
            body_dx_mm=(3.5 if i % 3 == 0 else -2.0),
            body_dy_mm=(2.0 if i % 2 == 1 else 0.0),
            nb_outer_x_mm=(125.0 if i % 2 == 0 else 15.0),
            nb_y_mm=192.0,
            page_number=10 + i,
            extra_content_x1_mm=(136.0 if i == 6 else None),  # thumb index near edge
        )
        for i in range(20)
    ]
    # Add a blank page, an unnumbered divider, and a full-bleed black sheet
    pages[18].blank = True
    pages[19].margin.nombre_box = None
    pages[19].margin.nombre_source = None
    pages[19].page_number = None
    # Full-bleed page larger than book target by 4%
    fb = _make_yokogaki_book_page(20, nb_outer_x_mm=None)
    fb.margin.content = Box(0.0, 0.0, _mm(145.0), _mm(216.0))
    fb.margin.page_w = _mm(145.0)
    fb.margin.page_h = _mm(216.0)
    pages.append(fb)

    pass1 = copy.deepcopy(pages)
    normalize_margins_pass1(pass1, output_margin_mm=5.0)

    normalize_margins(pages, output_margin_mm=5.0)
    crops_first = [copy.deepcopy(p.margin.crop) for p in pages]

    # Idempotency: second call must produce bit-for-bit identical crops
    normalize_margins(pages, output_margin_mm=5.0)
    for p, c_first in zip(pages, crops_first):
        assert p.margin.crop == c_first

    # Blank and fill pages stay at exact Pass-1 crop; unnumbered page 19 moves
    # by the same-side (odd parity) median net shift under the unified model.
    assert pages[20].margin.fill is True
    for idx in (18, 20):
        assert pages[idx].margin.crop == pass1[idx].margin.crop
    assert abs(pages[19].margin.crop.x0 - pages[17].margin.crop.x0) < 1e-6
    assert abs(pages[19].margin.crop.y0 - pages[17].margin.crop.y0) < 1e-6

    # Zero scaling: crop width & height identical to Pass 1, no new CONTENT_SCALED_DOWN
    for p, p1 in zip(pages, pass1):
        assert abs(p.margin.crop.width - p1.margin.crop.width) < 1e-6
        assert abs(p.margin.crop.height - p1.margin.crop.height) < 1e-6
        assert (Flag.CONTENT_SCALED_DOWN in p.flags) == (Flag.CONTENT_SCALED_DOWN in p1.flags)
        # Strict no-clip on every non-fill page
        if not p.margin.fill:
            crop, c = p.margin.crop, p.margin.content
            assert crop.x0 <= c.x0 + 1e-6 and crop.x1 >= c.x1 - 1e-6
            assert crop.y0 <= c.y0 + 1e-6 and crop.y1 >= c.y1 - 1e-6


def test_detect_band_tokens_extracts_digits_on_halftone_screen():
    """Direct unit test for halftone/screened (網掛け) ROI re-binarization:
    a light-gray screened tint panel (~215-225) behind dark digits (~50) merges
    into one oversized component under 'bg - 38', and must split cleanly."""
    px_per_mm = 150.0 / 25.4
    bh, bw = int(round(30 * px_per_mm)), int(round(140 * px_per_mm))
    band = np.full((bh, bw), 255, dtype=np.uint8)

    # Draw a 55mm x 28mm light-gray halftone panel on the right half (gray ~212..224)
    rng = np.random.default_rng(42)
    sx0 = int(round(80 * px_per_mm))
    sx1 = int(round(135 * px_per_mm))
    panel = rng.integers(205, 226, size=(bh - 2, sx1 - sx0), dtype=np.uint8)
    band[1:bh - 1, sx0:sx1] = panel

    # Draw crisp dark folio digits "152" on top of the halftone panel
    fx = int(round(120 * px_per_mm))
    fy = int(round(20 * px_per_mm))
    cv2.putText(band, "152", (fx, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, 45, 1, cv2.LINE_AA)

    tokens = _detect_band_tokens(band, y_offset=1000, px_per_mm=px_per_mm)
    # Must find a digit-sized token right where "152" was drawn
    hits = [
        t for t in tokens
        if abs(((t[0] + t[2]) / 2.0) - (fx + 14)) < 25 and abs(((t[1] + t[3]) / 2.0) - (1000 + fy - 6)) < 15
    ]
    assert len(hits) >= 1


def test_guided_folio_localization_with_halftone_chapter_pages():
    """End-to-end synthetic Pass 1 -> Pass 2a (real folio_digit.onnx) -> Pass 2b/3
    test including halftone/screened chapter-opener pages (0006 scenario)."""
    dpi = 150.0
    pm = dpi / 25.4
    pw, ph = int(round(140 * pm)), int(round(210 * pm))
    rng = np.random.default_rng(7)

    pages: list[PageParams] = []
    originals: list[np.ndarray] = []
    screened_indices = {3, 9, 13}  # verso (odd index) chapter openers with halftone panel

    for idx in range(16):
        img = np.full((ph, pw, 3), 255, dtype=np.uint8)
        # Body start-corner jitter so Pass 1 leaves folio misaligned by ~3mm
        body_dx = 3.0 if idx % 3 == 0 else (-2.5 if idx % 4 == 0 else 0.0)
        body_dy = 2.5 if idx % 2 == 1 else 0.0
        bx0 = int(round((20.0 + body_dx) * pm))
        by0 = int(round((22.0 + body_dy) * pm))
        bx1 = int(round(120.0 * pm))
        lines = []
        for k in range(18):
            ly0 = by0 + int(round(k * 8.0 * pm))
            ly1 = ly0 + int(round(3.0 * pm))
            cv2.rectangle(img, (bx0, ly0), (bx1, ly1), (30, 30, 30), -1)
            lines.append(Box(float(bx0), float(ly0), float(bx1), float(ly1)))

        # Halftone screen covering right half of bottom margin on chapter openers
        if idx in screened_indices:
            sx0, sx1 = int(round(78 * pm)), int(round(136 * pm))
            sy0, sy1 = int(round(170 * pm)), int(round(206 * pm))
            panel = rng.integers(208, 226, size=(sy1 - sy0, sx1 - sx0), dtype=np.uint8)
            img[sy0:sy1, sx0:sx1] = panel[:, :, None]

        # Draw printed sequential folio number (1..16) at bottom outer corner
        num_str = str(idx + 1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thick = 0.55, 1
        (tw, th), _ = cv2.getTextSize(num_str, font, scale, thick)
        fy_base = int(round(196.0 * pm))
        if idx % 2 == 0:
            # Left outer corner (x0 aligned)
            fx = int(round(14.0 * pm))
        else:
            # Right outer corner (x1 aligned)
            fx = int(round(126.0 * pm)) - tw
        cv2.putText(img, num_str, (fx, fy_base), font, scale, (35, 35, 35), thick, cv2.LINE_AA)

        # Content box includes body + folio
        content = Box(
            float(min(bx0, fx)),
            float(by0),
            float(max(bx1, fx + tw)),
            float(fy_base + 4),
        )
        p = PageParams(
            source=SourceRef(path="synth_screen.pdf", page_index=idx),
            dpi=dpi,
            deskew=Deskew(0.0, 1.0),
            margin=Margin(
                content=content,
                confidence=0.95,
                page_w=float(pw),
                page_h=float(ph),
            ),
            regions=[Region(kind=RegionKind.TEXT, box=b, ocr_text="行") for b in lines],
        )
        pages.append(p)
        originals.append(img)

    # Pass 1 -> Pass 2a -> Pass 2b/3
    normalize_margins_pass1(pages, output_margin_mm=5.0)
    res = localize_folios_guided(pages, originals=originals, max_workers=2)
    assert res["applied"] is True
    assert res["dom_off"] == 1
    assert res["seq_verified"] == 16

    # Every screened halftone chapter opener must be found with exact page_number
    for idx in screened_indices:
        p = pages[idx]
        assert p.margin.nombre_source == "folio"
        assert p.margin.nombre_box is not None
        assert p.page_number == idx + 1

    # Pass 2b/3 aligns all folios tightly
    normalize_margins(pages, output_margin_mm=5.0)
    even_x0 = [(p.margin.nombre_box.x0 - p.margin.crop.x0) / pm for p in pages if p.source.page_index % 2 == 0]
    odd_x1 = [(p.margin.nombre_box.x1 - p.margin.crop.x0) / pm for p in pages if p.source.page_index % 2 == 1]
    all_cy = [((p.margin.nombre_box.y0 + p.margin.nombre_box.y1) / 2.0 - p.margin.crop.y0) / pm for p in pages]
    assert max(even_x0) - min(even_x0) < 0.1
    assert max(odd_x1) - min(odd_x1) < 0.1
    assert max(all_cy) - min(all_cy) < 0.1


def test_cli_no_nombre_align_option(tmp_path, monkeypatch):
    from PIL import Image
    from hokusai_press import cli as cli_mod
    from hokusai_press import pipeline as pipeline_mod

    src = str(tmp_path / "sample.pdf")
    out = str(tmp_path / "out.pdf")
    db = str(tmp_path / "test.db")
    Image.fromarray(np.full((200, 150, 3), 255, np.uint8)).save(src, resolution=100)

    seen_run = []
    seen_remargin = []

    def fake_run(*args, **kwargs):
        seen_run.append(kwargs.get("align_nombre"))
        return {"doc_id": "sample.pdf", "pages": 1, "needs_review": [], "out_pdf": out, "warnings": [], "profile": {}}

    def fake_remargin(*args, **kwargs):
        seen_remargin.append(kwargs.get("align_nombre"))
        return 1

    def fake_rebuild(*args, **kwargs):
        return {"doc_id": "sample.pdf", "pages": 1, "out_pdf": out}

    monkeypatch.setattr(pipeline_mod, "run", fake_run)
    monkeypatch.setattr(pipeline_mod, "recompute_shadows_and_margins", fake_remargin)
    monkeypatch.setattr(pipeline_mod, "rebuild", fake_rebuild)

    assert cli_mod.main(["run", src, "--out", out, "--db", db, "--no-ocr", "--no-nombre-align"]) == 0
    assert cli_mod.main(["run", src, "--out", out, "--db", db, "--no-ocr"]) == 0
    assert seen_run == [False, True]

    assert cli_mod.main(["remargin", src, "--out", out, "--db", db, "--no-nombre-align"]) == 0
    assert cli_mod.main(["remargin", src, "--out", out, "--db", db]) == 0
    assert seen_remargin == [False, True]


def test_clear_unlocated_nombre_drops_stale_arabic_keeps_roman():
    from hokusai_press.nombre_reader import _clear_unlocated_nombre

    def mk(num, txt):
        p = PageParams(source=SourceRef(path="x.pdf", page_index=0))
        p.margin = Margin(content=Box(0, 0, 10, 10), nombre_box=Box(1, 1, 2, 2))
        p.page_number, p.nombre_text = num, txt
        return p

    stale = mk(3, "3")
    _clear_unlocated_nombre(stale)
    assert stale.page_number is None and stale.nombre_text is None
    assert stale.margin.nombre_box is None and stale.margin.nombre_source is None

    roman = mk(4, "iv")
    _clear_unlocated_nombre(roman)
    assert roman.page_number == 4 and roman.nombre_text == "iv"


def test_protected_box_ignores_bleed_regions_and_plain_ink():
    from hokusai_press.geometry.margin import _protected_box

    dpi = 254.0  # 10 px/mm
    p = PageParams(source=SourceRef(path="x.pdf", page_index=0))
    p.margin = Margin(content=Box(0, 0, 1000, 1500), page_w=1000, page_h=1500,
                      nombre_box=Box(100, 1400, 140, 1430))
    p.regions = [
        Region(box=Box(200, 200, 800, 1300), kind=RegionKind.TEXT),
        Region(box=Box(5, 50, 300, 80), kind=RegionKind.TEXT),  # bleed tab bar
    ]
    pb = _protected_box(p, dpi)
    assert (pb.x0, pb.y0, pb.x1, pb.y1) == (100, 200, 800, 1430)

    p.regions = []
    p.margin.nombre_box = None
    assert _protected_box(p, dpi) == p.margin.content

def test_glyph_clamp_with_low_content_confidence():
    def book():
        return [
            _make_yokogaki_book_page(
                i, nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
                nb_y_mm=192.0, page_number=i + 10,
            )
            for i in range(20)
        ]

    # Inner side (gutter): a glyph next to the trim line is protected.
    pages = book()
    margin = pages[7].margin          # folio on the LEFT (outer) edge
    margin.nombre_box.x0 -= _mm(2.0)
    margin.nombre_box.x1 -= _mm(2.0)
    margin.confidence = 0.1
    normalize_margins(pages, output_margin_mm=5.0)
    previous = margin.crop
    margin.glyph_box = Box(previous.x1 - 8, previous.y0 + 100,
                           previous.x1 + 3, previous.y0 + 120)
    normalize_margins(pages, output_margin_mm=5.0)
    assert margin.crop.x1 >= margin.glyph_box.x1 - 1e-6
    assert abs(margin.crop.width - previous.width) < 1e-6

    # Beyond the folio (toward its paper edge) nothing is protected: the
    # folio keeps its aligned position even if a mark there gets trimmed.
    pages = book()
    margin = pages[6].margin          # folio on the RIGHT (outer) edge
    margin.nombre_box.x0 -= _mm(2.0)
    margin.nombre_box.x1 -= _mm(2.0)
    margin.confidence = 0.1
    normalize_margins(pages, output_margin_mm=5.0)
    aligned = margin.crop
    margin.glyph_box = Box(aligned.x1 - 8, aligned.y0 + 100,
                           aligned.x1 + 3, aligned.y0 + 120)
    normalize_margins(pages, output_margin_mm=5.0)
    assert abs(margin.crop.x0 - aligned.x0) < 1e-6

def test_detect_band_tokens_tightens_sub_max_w_halftone_blob():
    """A halftone blob narrower than max_w (e.g. 13mm, 0001 p88) must still
    be tightened onto the dark folio digits instead of keeping the screen box."""
    px_per_mm = 150.0 / 25.4
    bh, bw = int(round(28 * px_per_mm)), int(round(140 * px_per_mm))
    band = np.full((bh, bw), 255, dtype=np.uint8)

    # 13mm-wide halftone screen (< 16mm max_w) with ~194 background and darker dots
    rng = np.random.default_rng(12)
    sx0, sx1 = int(round(3 * px_per_mm)), int(round(16 * px_per_mm))
    sy0, sy1 = int(round(10 * px_per_mm)), int(round(14 * px_per_mm))
    panel = rng.integers(170, 218, size=(sy1 - sy0, sx1 - sx0), dtype=np.uint8)
    band[sy0:sy1, sx0:sx1] = panel

    # Dark digits "88" on the right end of the 13mm screen
    fx = int(round(11.5 * px_per_mm))
    fy = int(round(13.5 * px_per_mm))
    cv2.putText(band, "88", (fx, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 45, 1, cv2.LINE_AA)

    tokens = _detect_band_tokens(band, y_offset=1000, px_per_mm=px_per_mm)
    hits = [
        t for t in tokens
        if t[0] >= fx - 6 and t[2] <= sx1 + 4 and (t[2] - t[0]) / px_per_mm < 6.0
    ]
    assert len(hits) >= 1


def test_guided_folio_localization_roman_front_matter():
    """Front-matter Roman numerals (including thin 'i') near the body folio
    slot must be detected, sequence-verified as 'folio_roman', and aligned."""
    dpi = 150.0
    pm = dpi / 25.4
    pw, ph = int(round(140 * pm)), int(round(210 * pm))

    labels = ["i", "ii", "iii", "iv", "v"] + [str(k) for k in range(1, 13)]
    pages: list[PageParams] = []
    originals: list[np.ndarray] = []

    for idx, label in enumerate(labels):
        img = np.full((ph, pw, 3), 255, dtype=np.uint8)
        body_dx = 2.5 if idx % 3 == 0 else (-2.0 if idx % 4 == 0 else 0.0)
        body_dy = 2.0 if idx % 2 == 1 else 0.0
        bx0 = int(round((20.0 + body_dx) * pm))
        by0 = int(round((22.0 + body_dy) * pm))
        bx1 = int(round(120.0 * pm))
        lines = []
        for k in range(18):
            ly0 = by0 + int(round(k * 8.0 * pm))
            ly1 = ly0 + int(round(3.0 * pm))
            cv2.rectangle(img, (bx0, ly0), (bx1, ly1), (30, 30, 30), -1)
            lines.append(Box(float(bx0), float(ly0), float(bx1), float(ly1)))

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thick = 0.55, 1
        (tw, _), _ = cv2.getTextSize(label, font, scale, thick)
        fy_base = int(round(196.0 * pm))
        if idx % 2 == 0:
            fx = int(round(14.0 * pm))
        else:
            fx = int(round(126.0 * pm)) - tw
        cv2.putText(img, label, (fx, fy_base), font, scale, (35, 35, 35), thick, cv2.LINE_AA)

        content = Box(
            float(min(bx0, fx)),
            float(by0),
            float(max(bx1, fx + tw)),
            float(fy_base + 4),
        )
        pages.append(
            PageParams(
                source=SourceRef(path="synth_roman.pdf", page_index=idx),
                dpi=dpi,
                deskew=Deskew(0.0, 1.0),
                margin=Margin(content=content, confidence=0.95, page_w=float(pw), page_h=float(ph)),
                regions=[Region(kind=RegionKind.TEXT, box=b, ocr_text="行") for b in lines],
            )
        )
        originals.append(img)

    normalize_margins_pass1(pages, output_margin_mm=5.0)
    res = localize_folios_guided(pages, originals=originals, max_workers=2)
    assert res["applied"] is True
    assert res["roman_verified"] == 5

    for idx in range(5):
        p = pages[idx]
        assert p.page_number == idx + 1
        assert p.nombre_text == labels[idx]
        assert p.page_number_source == "folio_roman"
        assert p.margin.nombre_source == "folio"

    normalize_margins(pages, output_margin_mm=5.0)
    even_x0 = [(p.margin.nombre_box.x0 - p.margin.crop.x0) / pm for p in pages if p.source.page_index % 2 == 0]
    odd_x1 = [(p.margin.nombre_box.x1 - p.margin.crop.x0) / pm for p in pages if p.source.page_index % 2 == 1]
    all_cy = [((p.margin.nombre_box.y0 + p.margin.nombre_box.y1) / 2.0 - p.margin.crop.y0) / pm for p in pages]
    assert max(even_x0) - min(even_x0) < 0.15
    assert max(odd_x1) - min(odd_x1) < 0.15
    assert max(all_cy) - min(all_cy) < 0.15


def test_inset_folio_protects_outside_ocr_text():
    """Bug 1: When a folio is inset relative to a body text line, the OCR text
    line outside the folio must not be clipped by the Pass-3 clamp."""
    pages = [
        _make_yokogaki_book_page(
            i, nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
            nb_y_mm=192.0, page_number=i + 10,
        )
        for i in range(20)
    ]
    page = pages[7]  # folio on LEFT (outer) edge
    m = page.margin
    m.nombre_box.x0 += _mm(4.0)
    m.nombre_box.x1 += _mm(4.0)
    # Body text line extending further left than the inset folio (but outside bleed)
    line_box = Box(_mm(6.0), _mm(50.0), _mm(120.0), _mm(55.0))
    page.regions.append(Region(RegionKind.TEXT, line_box, ocr_text="本文の行頭"))
    m.content = Box(min(m.content.x0, line_box.x0), min(m.content.y0, line_box.y0),
                    max(m.content.x1, line_box.x1), max(m.content.y1, line_box.y1))
    normalize_margins(pages, output_margin_mm=5.0)
    assert m.crop.x0 <= line_box.x0 + 1e-6
    assert m.target_w == pytest.approx(pages[0].margin.target_w)


def test_bleed_chapter_tab_not_protected_by_inset_folio():
    """A chapter tab in the NOMBRE_BLEED_MM edge band (without OCR text) must
    still be trimmable and must not trigger the Bug-1 exception."""
    pages = [
        _make_yokogaki_book_page(
            i, nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
            nb_y_mm=192.0, page_number=i + 10,
        )
        for i in range(20)
    ]
    page = pages[6]  # folio on RIGHT (outer) edge
    m = page.margin
    m.nombre_box.x0 -= _mm(4.0)
    m.nombre_box.x1 -= _mm(4.0)
    tab_box = Box(_mm(128.0), _mm(40.0), _mm(139.0), _mm(60.0))
    page.regions.append(Region(RegionKind.TEXT, tab_box, ocr_text=None))
    m.content = Box(min(m.content.x0, tab_box.x0), min(m.content.y0, tab_box.y0),
                    max(m.content.x1, tab_box.x1), max(m.content.y1, tab_box.y1))
    normalize_margins(pages, output_margin_mm=5.0)
    assert m.crop.x1 < tab_box.x1 - _mm(2.0)


def test_edge_folio_detected_only_when_folio_not_found():
    """Bug 2: Corner folio in the outer band is detected and protected by pure
    translation + render white-fill only when normal search missed the folio."""
    from hokusai_press.geometry.margin import detect_edge_folio_box, protect_edge_folio
    from hokusai_press.model import RenderSettings
    from hokusai_press.render import compose_box_transform, render_page_image

    dpi = 150.0
    img = np.full((690, 500, 3), 255, np.uint8)
    cv2.putText(img, "9", (468, 672), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

    # Normal page with valid page_number: edge folio search must NOT run
    found_page = PageParams(
        SourceRef(path="scan.pdf", page_index=0),
        dpi=dpi,
        page_number=9,
        page_number_source="folio",
        margin=Margin(Box(50, 40, 450, 610), 1.0, crop=Box(0, 0, 500, 640), page_w=500, page_h=690),
    )
    assert detect_edge_folio_box(img, found_page, dpi) is None

    # Page where normal search missed the folio (page_number=None)
    missed_page = PageParams(
        SourceRef(path="scan.pdf", page_index=1),
        dpi=dpi,
        page_number=None,
        margin=Margin(Box(50, 40, 450, 610), 1.0, crop=Box(0, 0, 500, 640), page_w=500, page_h=690),
    )
    ef = detect_edge_folio_box(img, missed_page, dpi)
    assert ef is not None
    assert protect_edge_folio(missed_page, ef) is True
    assert missed_page.margin.crop.y1 >= ef.y1 - 1e-6
    assert missed_page.margin.crop.height == pytest.approx(640.0)

    settings = RenderSettings(target_dpi=dpi)
    result, *_ = render_page_image(img, missed_page, settings)
    matrix, _, _ = compose_box_transform(img.shape, missed_page, settings)
    y, x = np.where(img[650:, 460:, 0] == 0)
    xy = np.column_stack((x + 460, y + 650)) @ matrix[:, :2].T + matrix[:, 2]
    xx, yy = np.rint(xy).astype(int).T
    assert (result[yy, xx, 0] < 160).mean() > 0.90


def test_normal_folio_page_crop_unchanged():
    """Pages with normal folios and no clipped OCR text keep identical crops."""
    pages = [
        _make_yokogaki_book_page(
            i, nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
            nb_y_mm=192.0, page_number=i + 10,
        )
        for i in range(20)
    ]
    normalize_margins(pages, output_margin_mm=5.0)
    crops_before = [p.margin.crop for p in pages]
    normalize_margins(pages, output_margin_mm=5.0)
    for p, cb in zip(pages, crops_before):
        assert p.margin.crop == cb


def test_anchor_mode_center_requires_frame_and_digit_advantage():
    """Outer-edge mirror folios select anchor_mode='center' ONLY when both:
    (1) the folios sit inside a frame/badge (nombre_in_frame=True), and
    (2) different digit widths align distinctly better on center (>= 0.5mm).
    """
    def make_mirror_book(*, in_frame: bool, center_aligned: bool) -> list[PageParams]:
        pages: list[PageParams] = []
        for i in range(20):
            # 10 pages with 2-digit (w=3.0mm), 10 pages with 3-digit (w=5.0mm)
            is_3d = (i >= 10)
            pn = (100 + i) if is_3d else (20 + i)
            nb_w = 5.0 if is_3d else 3.0
            if center_aligned:
                # Center fixed at 123mm (recto) / 17mm (verso) -> outer differs by 1.0mm
                cx = 123.0 if i % 2 == 0 else 17.0
                p = _make_yokogaki_book_page(
                    i,
                    nb_outer_x_mm=cx,
                    nb_y_mm=192.0,
                    nb_w_mm=nb_w,
                    page_number=pn,
                    centered=True,
                )
            else:
                # Outer fixed at 125mm (recto) / 15mm (verso) -> outer differs by 0.0mm
                ox = 125.0 if i % 2 == 0 else 15.0
                p = _make_yokogaki_book_page(
                    i,
                    nb_outer_x_mm=ox,
                    nb_y_mm=192.0,
                    nb_w_mm=nb_w,
                    page_number=pn,
                    centered=False,
                )
            p.margin.nombre_in_frame = in_frame
            pages.append(p)
        return pages

    # Case 1: Framed/badged AND center-aligned across 2/3 digits -> center mode
    framed_center = make_mirror_book(in_frame=True, center_aligned=True)
    normalize_margins(framed_center, output_margin_mm=5.0)
    assert framed_center[0].placement_debug is not None
    assert framed_center[0].placement_debug["anchor_mode"] == "center"
    assert framed_center[1].placement_debug["anchor_mode"] == "center"
    assert framed_center[0].placement_debug["has_frame_badge"] is True
    assert framed_center[0].placement_debug["digit_max_adv_mm"] >= 0.50
    even_cxs = [_to_mm(0.5 * (p.margin.nombre_box.x0 + p.margin.nombre_box.x1) - p.margin.crop.x0)
                for p in framed_center if p.source.page_index % 2 == 0]
    assert max(even_cxs) - min(even_cxs) < 0.1

    # Case 2: NOT framed (even if center-aligned in raw coords) -> outer edge mode
    unframed_center = make_mirror_book(in_frame=False, center_aligned=True)
    normalize_margins(unframed_center, output_margin_mm=5.0)
    assert unframed_center[0].placement_debug["anchor_mode"] == "right"
    assert unframed_center[1].placement_debug["anchor_mode"] == "left"
    assert unframed_center[0].placement_debug["has_frame_badge"] is False

    # Case 3: Framed, but outer-aligned across 2/3 digits (adv < 0.5mm) -> outer edge mode
    framed_outer = make_mirror_book(in_frame=True, center_aligned=False)
    normalize_margins(framed_outer, output_margin_mm=5.0)
    assert framed_outer[0].placement_debug["anchor_mode"] == "right"
    assert framed_outer[1].placement_debug["anchor_mode"] == "left"
    assert framed_outer[0].placement_debug["digit_max_adv_mm"] < 0.0


def test_is_folio_in_frame_detects_gray_badge_vs_white_margin():
    from hokusai_press.nombre_reader import _is_folio_in_frame

    pm = 150.0 / 25.4
    bh, bw = int(round(20 * pm)), int(round(60 * pm))
    box = Box(25 * pm, 8 * pm, 30 * pm, 12 * pm)

    # White background around digits -> False
    white_strip = np.full((bh, bw), 255, dtype=np.uint8)
    assert _is_folio_in_frame(white_strip, 0, box, pm) is False

    # Gray corner frame / halftone badge around digits -> True
    gray_strip = np.full((bh, bw), 255, dtype=np.uint8)
    gray_strip[int(6 * pm):int(14 * pm), int(22 * pm):int(33 * pm)] = 185
    assert _is_folio_in_frame(gray_strip, 0, box, pm) is True

    # Dark solid badge around digits -> True
    dark_strip = np.full((bh, bw), 255, dtype=np.uint8)
    dark_strip[int(6 * pm):int(14 * pm), int(22 * pm):int(33 * pm)] = 60
    assert _is_folio_in_frame(dark_strip, 0, box, pm) is True


def test_bleed_safe_decorative_content_protected_even_beyond_folio():
    """Bleed-safe figure/decorative ink in m.content (>= NOMBRE_BLEED_MM from edge)
    must remain protected even when folio-outer relaxation narrows around nombre_box."""
    pages = [
        _make_yokogaki_book_page(
            i, nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
            nb_y_mm=188.0, page_number=i + 10,
        )
        for i in range(20)
    ]
    # Page 6 has folio on right/bottom (y=188mm). Place decorative glyph band at y1=196mm
    # (4mm from 200mm bottom edge >= NOMBRE_BLEED_MM=3mm).
    p = pages[6]
    m = p.margin
    m.content = Box(m.content.x0, m.content.y0, m.content.x1, _mm(196.0))
    m.glyph_box = Box(m.content.x0, m.content.y0, m.content.x1, _mm(196.0))
    # Shift folio downward relative to book so folio alignment wants to crop near y1=196mm
    m.nombre_box = Box(m.nombre_box.x0, _mm(193.0), m.nombre_box.x1, _mm(195.5))
    normalize_margins(pages, output_margin_mm=5.0)
    assert m.crop.y1 >= m.content.y1 + _mm(1.2) - 1e-3


def test_unanchored_page_projects_content_box_inside_paper():
    """An unanchored page moving by same-side median must still project m.content
    inside the output paper even when m.content lies within NOMBRE_BLEED_MM."""
    pages = [
        _make_yokogaki_book_page(
            i, nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
            nb_y_mm=192.0, page_number=i + 10,
        )
        for i in range(20)
    ]
    # Shift even pages' folio left by 5mm so same-side median shifts crop.x0 rightward (+5mm)
    for i in range(0, 18, 2):
        pages[i].margin.nombre_box.x0 -= _mm(5.0)
        pages[i].margin.nombre_box.x1 -= _mm(5.0)
    # Page 18 (even) is unanchored with content starting at 0.8mm from left edge
    p = pages[18]
    p.regions = []
    p.margin.nombre_box = None
    p.page_number = None
    p.page_number_source = None
    p.margin.glyph_box = Box(_mm(15.0), _mm(25.0), _mm(120.0), _mm(180.0))
    p.margin.content = Box(_mm(0.8), _mm(25.0), _mm(120.0), _mm(180.0))
    normalize_margins(pages, output_margin_mm=5.0)
    assert p.margin.crop.x0 <= p.margin.content.x0 + 1e-3


def test_inferred_nombre_box_outliers_rejected_and_do_not_inflate_gate():
    """Inferred pages with shifted or mismatched nombre_box must not be used
    for alignment and must not inflate g_anchor_x / corrupt body calibration."""
    pages: list[PageParams] = []
    for i in range(30):
        is_odd = (i % 2 == 1)
        p = _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=125.0 if not is_odd else 15.0,
            nb_y_mm=192.0,
            nb_w_mm=3.2,
            nb_h_mm=2.0,
            page_number=10 + i,
        )
        p.page_number_source = "folio"
        pages.append(p)

    # Make several odd pages inferred with bad nombre_box (like chapter/running-head hits)
    for idx in (11, 13, 15, 17, 19, 21, 23):
        p = pages[idx]
        p.page_number_source = "inferred"
        p.margin.nombre_source = "folio"
        if idx in (11, 13, 15, 17):
            # Shifted inward by 6mm (same size) -> rejected by position tolerance
            p.margin.nombre_box = Box(_mm(21.0), _mm(191.0), _mm(24.2), _mm(193.0))
        else:
            # Near folio position, but 2.5x wider -> rejected by size consistency
            p.margin.nombre_box = Box(_mm(15.0), _mm(191.0), _mm(23.0), _mm(193.0))
        # Update content box so it includes the bad nombre_box
        m = p.margin
        m.content = Box(
            min(m.content.x0, m.nombre_box.x0),
            min(m.content.y0, m.nombre_box.y0),
            max(m.content.x1, m.nombre_box.x1),
            max(m.content.y1, m.nombre_box.y1),
        )

    normalize_margins(pages, output_margin_mm=5.0)

    # All odd pages should align on their body right edge within < 0.2 mm
    odd_body_r = [
        _to_mm(p.regions[-1].box.x1 - p.margin.crop.x0)
        for p in pages if p.source.page_index % 2 == 1
    ]
    assert max(odd_body_r) - min(odd_body_r) < 0.2


def test_inferred_nombre_box_within_position_and_size_is_accepted():
    """An inferred page whose nombre_box matches trusted folio position (within
    max(1.5mm, 4*MAD)) and size should still align by nombre_box."""
    pages: list[PageParams] = []
    for i in range(20):
        p = _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
            nb_y_mm=192.0,
            nb_w_mm=3.2,
            nb_h_mm=2.0,
            page_number=10 + i,
        )
        p.page_number_source = "folio"
        pages.append(p)

    # Page 11 is inferred with 1.0mm scan shift on both paper/folio and slightly offset body
    p11 = pages[11]
    p11.page_number_source = "inferred"
    p11.margin.nombre_box = Box(_mm(16.0), _mm(191.0), _mm(19.2), _mm(193.0))
    # Shift body by 3mm so body-only would differ from folio alignment
    for r in p11.regions:
        r.box = Box(r.box.x0 + _mm(3.0), r.box.y0, r.box.x1 + _mm(3.0), r.box.y1)
    p11.margin.content = Box(
        min(r.box.x0 for r in p11.regions),
        min(r.box.y0 for r in p11.regions),
        max(r.box.x1 for r in p11.regions),
        max(r.box.y1 for r in p11.regions),
    )

    normalize_margins(pages, output_margin_mm=5.0)

    ref_x0 = _to_mm(pages[9].margin.nombre_box.x0 - pages[9].margin.crop.x0)
    p11_x0 = _to_mm(p11.margin.nombre_box.x0 - p11.margin.crop.x0)
    assert abs(p11_x0 - ref_x0) < 0.1


def test_no_page_number_book_ignores_untrusted_nombre_box():
    """When a book has no trusted page_number pages (only page_number=None with
    nombre_source='folio'), erratic nombre_boxes must be ignored in favor of body."""
    pages: list[PageParams] = []
    for i in range(20):
        # Erratic nombre_box positions on odd pages
        nb_x = 125.0 if i % 2 == 0 else (15.0 + (i % 5) * 2.5)
        p = _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=nb_x,
            nb_y_mm=192.0,
            nb_w_mm=3.2,
            nb_h_mm=2.0,
            page_number=None,
            nombre_source="folio",
        )
        p.page_number_source = None
        pages.append(p)

    normalize_margins(pages, output_margin_mm=5.0)

    odd_body_r = [
        _to_mm(p.regions[-1].box.x1 - p.margin.crop.x0)
        for p in pages if p.source.page_index % 2 == 1
    ]
    assert max(odd_body_r) - min(odd_body_r) < 0.2


def test_outlier_gate_falls_back_folio_to_body_to_same_side_median():
    """Outlier gate relative to same-side systematic median drops outlier
    folio -> body, and outlier body -> same-side median."""
    pages: list[PageParams] = []
    for i in range(20):
        # Systematic 3mm paper shift on odd pages
        shift = 3.0 if i % 2 == 1 else 0.0
        p = _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
            nb_y_mm=192.0,
            nb_w_mm=3.2,
            nb_h_mm=2.0,
            page_number=10 + i,
            paper_shift_x_mm=shift,
        )
        p.page_number_source = "folio"
        pages.append(p)

    # Page 11 (odd, trusted folio): folio shifted by +7mm (exceeds g_anchor_x=5.0),
    # while body remains at the systematic +3mm position -> should fall back to body.
    p11 = pages[11]
    p11.margin.nombre_box = Box(_mm(15.0 + 3.0 + 7.0), _mm(191.0), _mm(18.2 + 3.0 + 7.0), _mm(193.0))

    # Page 13 (odd, no folio): body shifted by +7mm (exceeds g_anchor_x=5.0)
    # -> should fall back to same-side median (crop.x0 matches regular odd pages).
    p13 = pages[13]
    p13.margin.nombre_box = None
    p13.margin.nombre_source = None
    p13.page_number = None
    p13.page_number_source = None
    for r in p13.regions:
        r.box = Box(r.box.x0 + _mm(7.0), r.box.y0, r.box.x1 + _mm(7.0), r.box.y1)
    p13.margin.content = Box(
        min(r.box.x0 for r in p13.regions),
        min(r.box.y0 for r in p13.regions),
        max(r.box.x1 for r in p13.regions),
        max(r.box.y1 for r in p13.regions),
    )

    normalize_margins(pages, output_margin_mm=5.0)

    ref_body_r = _to_mm(pages[9].regions[-1].box.x1 - pages[9].margin.crop.x0)
    p11_body_r = _to_mm(p11.regions[-1].box.x1 - p11.margin.crop.x0)
    assert abs(p11_body_r - ref_body_r) < 0.2
    assert abs(_to_mm(p13.margin.crop.x0) - _to_mm(pages[9].margin.crop.x0)) < 0.2


def test_untrusted_narrow_folio_with_real_scan_shift_is_accepted():
    """An untrusted (page_number=None) page with a real 4mm scan shift on both
    folio and body, and a narrow single-digit nombre_box (0.7mm vs 4.0mm median),
    must align by folio when body agrees."""
    pages: list[PageParams] = []
    for i in range(20):
        p = _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
            nb_y_mm=192.0,
            nb_w_mm=4.0,
            nb_h_mm=2.2,
            page_number=100 + i,
        )
        p.page_number_source = "folio"
        pages.append(p)

    # Page 11: page_number=None, narrow 0.7mm folio box (e.g. single digit '1'),
    # and whole page (both folio and body) shifted by (+4.0mm, +3.0mm).
    p11 = pages[11]
    p11.page_number = None
    p11.page_number_source = None
    p11.margin.nombre_source = "folio"
    p11.margin.nombre_box = Box(_mm(15.0 + 4.0), _mm(191.0 + 3.0), _mm(15.7 + 4.0), _mm(193.2 + 3.0))
    for r in p11.regions:
        r.box = Box(r.box.x0 + _mm(4.0), r.box.y0 + _mm(3.0), r.box.x1 + _mm(4.0), r.box.y1 + _mm(3.0))
    p11.margin.content = Box(
        min(r.box.x0 for r in p11.regions),
        min(r.box.y0 for r in p11.regions),
        max(r.box.x1 for r in p11.regions),
        max(r.box.y1 for r in p11.regions),
    )

    normalize_margins(pages, output_margin_mm=5.0)

    ref_x0 = _to_mm(pages[9].margin.nombre_box.x0 - pages[9].margin.crop.x0)
    ref_cy = _to_mm(0.5 * (pages[9].margin.nombre_box.y0 + pages[9].margin.nombre_box.y1) - pages[9].margin.crop.y0)
    p11_x0 = _to_mm(p11.margin.nombre_box.x0 - p11.margin.crop.x0)
    p11_cy = _to_mm(0.5 * (p11.margin.nombre_box.y0 + p11.margin.nombre_box.y1) - p11.margin.crop.y0)
    assert abs(p11_x0 - ref_x0) < 0.2
    assert abs(p11_cy - ref_cy) < 0.2


def test_no_page_number_book_with_consistent_folio_offset_aligns_by_folio():
    """When a book has page_number=None on all pages, but nombre_source='folio'
    has a tight, consistent offset relative to the body, folios are aligned."""
    pages: list[PageParams] = []
    for i in range(20):
        # Scan jitter of +-2mm on the whole page (body + folio move together),
        # while body has slight 0.8mm extra variation on odd pages.
        scan_x = ((i % 4) - 1.5) * 1.0
        p = _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=(125.0 if i % 2 == 0 else 15.0),
            nb_y_mm=192.0,
            nb_w_mm=3.2,
            nb_h_mm=2.0,
            page_number=None,
            nombre_source="folio",
            paper_shift_x_mm=scan_x,
        )
        p.page_number_source = None
        if i % 2 == 1:
            # Body edge varies slightly (+/-0.5mm), folio is the true anchor
            dx = 0.5 if (i % 4 == 1) else -0.5
            for r in p.regions:
                r.box = Box(r.box.x0 + _mm(dx), r.box.y0, r.box.x1 + _mm(dx), r.box.y1)
            p.margin.content = Box(
                min(r.box.x0 for r in p.regions),
                min(r.box.y0 for r in p.regions),
                max(r.box.x1 for r in p.regions),
                max(r.box.y1 for r in p.regions),
            )
        pages.append(p)

    normalize_margins(pages, output_margin_mm=5.0)

    odd_nb_x0 = [
        _to_mm(p.margin.nombre_box.x0 - p.margin.crop.x0)
        for p in pages if p.source.page_index % 2 == 1
    ]
    assert max(odd_nb_x0) - min(odd_nb_x0) < 0.2


def test_no_page_number_book_with_erratic_outliers_falls_back_to_body():
    """When page_number=None and nombre_source='folio' has >10% erratic outliers
    relative to the body (e.g. mixed 1-digit/2-digit or heading detections),
    it must NOT enable folio alignment and must fall back to body alignment."""
    pages: list[PageParams] = []
    for i in range(20):
        # Odd pages: 2 out of 10 (20%) have nombre_box shifted by +4.5mm relative to body
        err_dx = 4.5 if (i % 2 == 1 and i in (3, 13)) else 0.0
        p = _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=(125.0 if i % 2 == 0 else 15.0 + err_dx),
            nb_y_mm=192.0,
            nb_w_mm=3.2,
            nb_h_mm=2.0,
            page_number=None,
            nombre_source="folio",
        )
        p.page_number_source = None
        pages.append(p)

    normalize_margins(pages, output_margin_mm=5.0)

    odd_body_r = [
        _to_mm(p.regions[-1].box.x1 - p.margin.crop.x0)
        for p in pages if p.source.page_index % 2 == 1
    ]
    assert max(odd_body_r) - min(odd_body_r) < 0.2


def test_centering_shift_clamped_by_no_clip_prevents_folio_split():
    """When centering (S_book <= 8mm) would push >=25% of pages past their
    full-content no-clip bounds, delta_center is clamped so folios stay aligned
    instead of splitting between c_prot-aligned and c_full-clamped pages."""
    pages: list[PageParams] = []
    for i in range(20):
        # Asymmetric outer/gutter margins (S_book ~ 4mm):
        # content sits from 2.0mm..120.0mm on even, 20.0mm..138.0mm on odd (page_w=140mm).
        # Centering wants ~9mm outward shift, which hits no-clip at ~2mm.
        if i % 2 == 0:
            p = _make_yokogaki_book_page(
                i, nb_outer_x_mm=125.0, nb_y_mm=192.0, nb_w_mm=3.2, nb_h_mm=2.0,
                page_number=10 + i, extra_content_x1_mm=(138.0 if i < 12 else None),
            )
        else:
            p = _make_yokogaki_book_page(
                i, nb_outer_x_mm=15.0, nb_y_mm=192.0, nb_w_mm=3.2, nb_h_mm=2.0,
                page_number=10 + i,
            )
            # Shift odd body closer to left edge on 60% of odd pages
            if i < 12:
                p.regions[0].box = Box(_mm(2.0), p.regions[0].box.y0, p.regions[0].box.x1, p.regions[0].box.y1)
                p.margin.content = Box(_mm(2.0), p.margin.content.y0, p.margin.content.x1, p.margin.content.y1)
        p.page_number_source = "folio"
        pages.append(p)

    normalize_margins(pages, output_margin_mm=5.0)

    odd_nb_x0 = [
        _to_mm(p.margin.nombre_box.x0 - p.margin.crop.x0)
        for p in pages if p.source.page_index % 2 == 1
    ]
    assert max(odd_nb_x0) - min(odd_nb_x0) < 0.5


def test_inferred_page_number_with_folio_source_excluded_from_folio_consensus():
    """Pages with page_number_source='inferred' must not enter folio_obs even
    when nombre_source='folio', so false-positive bottom-line detections cannot
    hijack folio_ty away from true OCR-confirmed folios."""
    pages: list[PageParams] = []
    for i in range(30):
        # Odd pages: first 6 are true folios at y=192mm, remaining 9 are inferred
        # with a bogus folio box 15mm higher (y=177mm) and shorter body height.
        is_odd = (i % 2 == 1)
        is_true_folio = (not is_odd) or (i < 12)
        nb_y = 192.0 if is_true_folio else 177.0
        p = _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=(125.0 if i % 2 == 0 else 15.0),
            nb_y_mm=nb_y,
            nb_w_mm=3.2,
            nb_h_mm=2.0,
            page_number=10 + i,
            nombre_source="folio",
        )
        p.page_number_source = "folio" if is_true_folio else "inferred"
        pages.append(p)

    normalize_margins(pages, output_margin_mm=5.0)

    true_odd_cy = [
        _to_mm(0.5 * (p.margin.nombre_box.y0 + p.margin.nombre_box.y1) - p.margin.crop.y0)
        for p in pages if p.source.page_index % 2 == 1 and p.page_number_source == "folio"
    ]
    assert len(true_odd_cy) == 6
    assert max(true_odd_cy) - min(true_odd_cy) < 0.2


def test_trim_bleed_only_gives_up_ink_at_the_paper_edge():
    from hokusai_press.geometry.margin import _trim_bleed
    from hokusai_press.model import Region, RegionKind

    page = _make_yokogaki_book_page(0, nb_outer_x_mm=125.0, nb_y_mm=192.0, page_number=10)
    m = page.margin
    text = Box(_mm(20.0), _mm(30.0), _mm(120.0), _mm(180.0))
    page.regions = [Region(box=text, kind=RegionKind.TEXT)]
    # A decoration printed off the top edge gives up to 3 mm, never past text.
    bled = Box(_mm(20.0), _mm(0.3), _mm(120.0), _mm(180.0))
    assert abs(_trim_bleed(page, 300.0, bled).y0 - _mm(3.3)) < 1e-6
    near_text = Box(_mm(20.0), _mm(1.0), _mm(120.0), _mm(180.0))
    page.regions = [Region(box=Box(_mm(20.0), _mm(3.5), _mm(120.0), _mm(180.0)), kind=RegionKind.TEXT)]
    assert abs(_trim_bleed(page, 300.0, near_text).y0 - _mm(3.5)) < 1e-6
    # A mark that stops short of the edge is content and is kept whole.
    page.regions = [Region(box=text, kind=RegionKind.TEXT)]
    inside = Box(_mm(20.0), _mm(2.0), _mm(120.0), _mm(180.0))
    assert _trim_bleed(page, 300.0, inside).y0 == inside.y0
    assert m.page_h > 0


def test_roman_front_matter_folio_anchors_its_page_not_the_body():
    """A roman front-matter folio sits a little off the body folios (2mm) and
    its page's text is set apart (6mm indent). The folio is a verified read,
    so the page follows its folio, not the differently set text."""
    pages: list[PageParams] = []
    for i in range(20):
        p = _make_yokogaki_book_page(
            i,
            nb_outer_x_mm=125.0 if i % 2 == 0 else 15.0,
            nb_y_mm=192.0,
            nb_w_mm=4.0,
            nb_h_mm=2.2,
            page_number=100 + i,
        )
        p.page_number_source = "folio"
        pages.append(p)

    p3 = pages[3]
    p3.page_number = 3
    p3.page_number_source = "folio_roman"
    p3.nombre_text = "iii"
    p3.margin.nombre_box = Box(_mm(17.0), _mm(190.9), _mm(19.5), _mm(193.1))
    for r in p3.regions:
        r.box = Box(r.box.x0 + _mm(6.0), r.box.y0, r.box.x1 + _mm(6.0), r.box.y1)
    p3.margin.content = Box(
        min(min(r.box.x0 for r in p3.regions), p3.margin.nombre_box.x0),
        min(r.box.y0 for r in p3.regions),
        max(r.box.x1 for r in p3.regions),
        max(max(r.box.y1 for r in p3.regions), p3.margin.nombre_box.y1),
    )

    normalize_margins(pages, output_margin_mm=5.0)

    ref_x0 = _to_mm(pages[5].margin.nombre_box.x0 - pages[5].margin.crop.x0)
    p3_x0 = _to_mm(p3.margin.nombre_box.x0 - p3.margin.crop.x0)
    assert abs(p3_x0 - ref_x0) < 0.2


def test_expand_to_word_takes_in_parentheses_around_x_height_numeral():
    """'(v)': the parentheses stand about one x-height from the 'v'; the
    folio box must hold the whole '(v)', not the 'v' alone."""
    from hokusai_press.nombre_reader import _expand_to_word

    strip = np.full((60, 160), 255, np.uint8)
    cv2.ellipse(strip, (56, 30), (6, 16), 0, 100, 260, 0, 2)    # (
    cv2.line(strip, (68, 26), (73, 39), 0, 2)                    # v
    cv2.line(strip, (73, 39), (78, 26), 0, 2)
    cv2.ellipse(strip, (89, 30), (6, 16), 0, -80, 80, 0, 2)     # )
    x0, y0, x1, y1 = _expand_to_word(strip, 0, (67.0, 26.0, 79.0, 40.0))
    assert x0 <= 51 and x1 >= 95


def test_component_labels_join_chains_and_keep_singletons():
    from hokusai_press.geometry.margin import _component_labels

    # 0-1-2 chained out of order, 3 alone, 4-5 a pair
    label = _component_labels(6, np.array([2, 0, 4]), np.array([1, 1, 5]))
    assert label[0] == label[1] == label[2]
    assert len({label[0], label[3], label[4]}) == 3
    assert label[4] == label[5]
    assert list(_component_labels(3, np.array([], int), np.array([], int))) == [0, 1, 2]


def _folio_strip(strokes, h=9):
    """A bottom strip at 10 px/mm with upright strokes on the baseline y=60."""
    strip = np.full((120, 600), 255, dtype=np.uint8)
    for x in strokes:
        strip[60 - h:60, x:x + 2] = 40
    return strip


def test_unread_numeral_is_taken_from_the_slot_of_its_neighbours():
    from hokusai_press.nombre_reader import _word_in_folio_slot

    peers = [(300.0, 51.0, 322.0, 60.0), (301.0, 51.0, 330.0, 60.0)]
    # A wide-set "i i i" comes in as three tokens and is one word.
    strip = _folio_strip((300, 310, 320))
    tokens = [(float(x), 51.0, float(x + 2), 60.0) for x in (300, 310, 320)]
    assert _word_in_folio_slot(strip, 0, tokens, peers, "iii", 10.0) == (300.0, 51.0, 322.0, 60.0)
    # A small "v" is only an x-height tall.
    strip = _folio_strip((301,), h=6)
    assert _word_in_folio_slot(strip, 0, [(301.0, 54.0, 303.0, 60.0)], peers, "v", 10.0) is not None


def test_mark_off_the_folio_slot_is_not_taken_for_the_unread_numeral():
    from hokusai_press.nombre_reader import _word_in_folio_slot

    peers = [(300.0, 51.0, 322.0, 60.0), (301.0, 51.0, 330.0, 60.0)]
    strip = _folio_strip((300,))
    box = [(300.0, 51.0, 302.0, 60.0)]
    assert _word_in_folio_slot(strip, 0, box, peers[:1], "i", 10.0) is None      # one neighbour
    low = np.roll(strip, 20, axis=0)
    assert _word_in_folio_slot(low, 0, [(300.0, 71.0, 302.0, 80.0)], peers, "i", 10.0) is None
    side = np.roll(strip, 60, axis=1)
    assert _word_in_folio_slot(side, 0, [(360.0, 51.0, 362.0, 60.0)], peers, "i", 10.0) is None
    assert _word_in_folio_slot(strip, 0, [], peers, "i", 10.0) is None

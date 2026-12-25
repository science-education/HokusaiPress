"""Unit tests for automatic tone restoration (synthetic pages)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pikepdf")
pdfium = pytest.importorskip("pypdfium2")

from hokusai_press.model import (
    Box,
    Deskew,
    Document,
    Margin,
    PageKind,
    PageParams,
    Region,
    RegionKind,
    RenderSettings,
    SourceRef,
)
from hokusai_press.render import (
    _prepare_bilevel_layers,
    build_pdf,
    render_output_preview,
    render_page_image,
)


def _make_params(
    w: int,
    h: int,
    regions: list[Region] | None = None,
    page_kind: PageKind = PageKind.AUTO,
    tinted: bool = False,
) -> PageParams:
    return PageParams(
        source=SourceRef(path="synthetic.png", page_index=0),
        dpi=144.0,
        deskew=Deskew(angle_deg=0.0, confidence=5.0),
        margin=Margin(
            content=Box(0, 0, w, h),
            confidence=1.0,
            page_w=float(w),
            page_h=float(h),
            tinted=tinted,
        ),
        regions=regions or [],
        page_kind=page_kind,
    )


def _add_horizontal_body_lines(
    img: np.ndarray,
    y_start: int,
    y_end: int,
    x0: int = 80,
    x1: int = 620,
    step: int = 28,
) -> list[Region]:
    regions: list[Region] = []
    for y in range(y_start, y_end, step):
        for x in range(x0, x1 - 10, 14):
            img[y:y + 8, x:x + 9] = 25
        regions.append(
            Region(
                kind=RegionKind.TEXT,
                box=Box(x0, y, x1, y + 10),
                ocr_text="これは通常の本文行であり十分な文字数があります。",
            )
        )
    return regions


def _add_vertical_body_lines(
    img: np.ndarray,
    x_start: int,
    x_end: int,
    y0: int = 100,
    y1: int = 820,
    step: int = 32,
) -> list[Region]:
    regions: list[Region] = []
    for x in range(x_start, x_end, step):
        for y in range(y0, y1 - 10, 14):
            img[y:y + 9, x:x + 8] = 25
        regions.append(
            Region(
                kind=RegionKind.TEXT,
                box=Box(x, y0, x + 10, y1),
                ocr_text="これは縦書きの本文列であり十分な文字数があります。",
            )
        )
    return regions


def test_gray_banner_with_knockout_text_is_restored():
    """A dark-ish gray banner with white knockout text that crushes to black in Otsu is restored."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Dark gray header banner (tone ~95) + white knockout text
    img[180:250, 100:600] = 95
    for x in range(140, 560, 26):
        img[198:232, x:x + 14] = 252
    # Add dark ink elsewhere so Otsu threshold sits near ~140 (crushing 95 -> 0)
    regions = _add_horizontal_body_lines(img, 360, 860)
    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)

    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert tone_alpha is not None
    # Banner interior should remain near 95 rather than crushed to 0
    banner_med = float(np.median(canvas[190:240, 120:135, 0]))
    assert 70 <= banner_med <= 125
    # Body text area outside mask remains strictly bilevel {0, 255}
    body_vals = np.unique(canvas[400:800, 80:620])
    assert set(body_vals.tolist()).issubset({0, 255})


def test_diagram_mixed_with_body_text_preserves_body_pixels():
    """Restoring a diagram banner mixed with body text leaves outside body pixels untouched."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    regions = _add_horizontal_body_lines(img, 100, 320)
    # Pale gray diagram box (tone ~210, whites out in Otsu) in middle
    img[400:540, 120:580] = 210
    img[430:510, 160:540] = 175
    regions.extend(_add_horizontal_body_lines(img, 620, 880))

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert tone_alpha is not None
    assert float(np.median(canvas[440:500, 200:500, 0])) < 200
    # Top and bottom body text regions remain pure bilevel
    assert set(np.unique(canvas[100:320, :]).tolist()).issubset({0, 255})
    assert set(np.unique(canvas[620:880, :]).tolist()).issubset({0, 255})


def test_partial_diagram_rects_are_grouped_into_single_region():
    """Adjacent parts of the same diagram (two boxes with a disconnected arrow between) merge."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Two gray boxes in the same diagram separated vertically, with a thin disconnected arrow in between
    img[200:255, 120:540] = 205
    img[310:365, 140:560] = 205
    img[270:295, 338:342] = 180  # thin disconnected arrow shaft in the gap
    regions = _add_horizontal_body_lines(img, 500, 860)

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, _, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert len(restore.expanded_regions) >= 1
    assert tone_alpha is not None
    # The gap containing the faint arrow is covered by the grouped mask
    assert float(tone_alpha[282, 340]) > 0.5


def test_separate_diagrams_stay_independent():
    """Two diagrams separated by a large vertical gap are not merged across the gap."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Top diagram
    img[120:220, 120:560] = 200
    # Body text between them
    regions = _add_horizontal_body_lines(img, 320, 560)
    # Bottom diagram
    img[660:760, 120:560] = 200

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, _, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert tone_alpha is not None
    # Body text gap between the two diagrams must stay outside the mask
    assert float(tone_alpha[400, 350]) == 0.0


def test_dense_horizontal_body_page_is_not_modified():
    """Normal dense horizontal body text must not trigger tone restoration."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    regions = _add_horizontal_body_lines(img, 80, 900, step=22)

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, _, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is False
    assert tone_alpha is None


def test_vertical_body_text_page_is_not_modified():
    """Vertical body text columns must not trigger tone restoration."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    regions = _add_vertical_body_lines(img, 90, 610, step=26)

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, _, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is False
    assert tone_alpha is None


def test_vecfill_is_not_double_drawn_on_restored_gray_region():
    """A FIGURE vecfill overlapping the restored region must be suppressed so tone is not darkened."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Gray box (tone 160) with a darker inner band (tone 90) so Otsu crushes/splits
    img[200:320, 120:580] = 160
    img[200:230, 120:580] = 90
    regions = _add_horizontal_body_lines(img, 450, 860)
    # Mark the lower solid-gray part as a FIGURE region that would trigger vecfill
    regions.append(Region(kind=RegionKind.FIGURE, box=Box(120, 235, 580, 320)))

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    vecfills, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert tone_alpha is not None
    # Overlapping vecfill must have been removed
    assert vecfills == []
    # Gray tone stays near 160, NOT darkened to ~160 * 0.63 = 100
    restored_med = float(np.median(canvas[250:300, 200:500, 0]))
    assert 145 <= restored_med <= 175


def test_preview_and_pdf_paths_match_and_respect_manual_modes(tmp_path):
    """Output preview and built PDF agree on tone restoration, and manual gray/tinted are untouched."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    img[180:250, 100:600] = 95
    for x in range(140, 560, 26):
        img[198:232, x:x + 14] = 252
    regions = _add_horizontal_body_lines(img, 360, 860)

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    preview = render_output_preview(img, params, settings)

    out_pdf = tmp_path / "out.pdf"
    doc = Document(source_path="synthetic.png", pages=[params], render=settings)
    build_pdf(doc, [img], str(out_pdf))

    pdf_doc = pdfium.PdfDocument(str(out_pdf))
    try:
        page = pdf_doc[0]
        bitmap = page.render(scale=144.0 / 72.0)
        pdf_img = bitmap.to_numpy()
        # Resize only if rounding differs by 1px
        if pdf_img.shape[:2] != preview.shape[:2]:
            import cv2
            pdf_img = cv2.resize(pdf_img, (preview.shape[1], preview.shape[0]))
        banner_prev = float(np.median(preview[190:240, 120:135, 0]))
        banner_pdf = float(np.median(pdf_img[190:240, 120:135, 0]))
        assert abs(banner_prev - banner_pdf) <= 10.0
    finally:
        pdf_doc.close()

    # Manual GRAY / COLOR / tinted pages are not overridden
    gray_params = _make_params(w, h, regions=regions, page_kind=PageKind.GRAY)
    out_g, lines_g, mode_g, _ = render_page_image(img, gray_params, settings)
    assert mode_g == "gray"
    tinted_params = _make_params(w, h, regions=regions, tinted=True)
    out_t, lines_t, _, photo_t = render_page_image(img, tinted_params, settings)
    _, _, alpha_t, _, restore_t = _prepare_bilevel_layers(
        out_t, tinted_params, settings, lines_t, photo_t, img.shape
    )
    assert restore_t.adopted is False
    assert alpha_t is None


def test_legacy_saved_document_json_opens_and_renders(tmp_path):
    """Documents serialized before tone restoration still load and render cleanly."""
    import json

    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    regions = _add_horizontal_body_lines(img, 100, 800)
    doc = Document(source_path="legacy.pdf", pages=[_make_params(w, h, regions=regions)])
    raw = json.loads(doc.to_json())
    raw.pop("blank_insert_before", None)
    loaded = Document.from_json(json.dumps(raw))
    out_pdf = tmp_path / "legacy_out.pdf"
    build_pdf(loaded, [img], str(out_pdf))
    assert out_pdf.exists() and out_pdf.stat().st_size > 0


def test_wide_flat_gray_background_near_edges_is_restored():
    """Type A: a wide flat gray chapter-cover background touching page edges is restored without vecfill."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Gray background touching left, right, and bottom edges with a white inner card
    img[140:1000, 0:700] = 190
    img[260:860, 80:620] = 255
    # Dark title text inside the white card (anchors Otsu threshold)
    regions = _add_horizontal_body_lines(img, 420, 620, x0=160, x1=540)
    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)

    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert tone_alpha is not None
    # Outer gray background is restored instead of whiting out
    bg_med = float(np.median(canvas[160:220, 100:600, 0]))
    assert 165 <= bg_med <= 215
    # Inner white card body text stays strictly bilevel
    assert set(np.unique(canvas[420:620, 160:540]).tolist()).issubset({0, 255})


def test_small_gray_label_boxes_without_body_lines_are_restored():
    """Type B: small solid gray chapter/section label boxes with knockout text are restored."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Three adjacent small gray label boxes ("第" "2" "章" style), each ~44x44
    for x0 in (280, 328, 376):
        img[110:155, x0:x0 + 44] = 120
        img[122:143, x0 + 14:x0 + 30] = 252
    # Vertical title ink below (no corroborated body lines)
    for y in range(250, 750, 40):
        img[y:y + 24, 336:362] = 20

    params = _make_params(w, h, regions=[])
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert tone_alpha is not None
    # All three label boxes stay midtone gray rather than crushing to black
    for x0 in (280, 328, 376):
        med = float(np.median(canvas[113:120, x0 + 4:x0 + 40, 0]))
        assert 90 <= med <= 150


def test_thick_gray_decorative_bar_is_restored_while_thin_rule_is_ignored():
    """Type B: a thick gray decorative bar (~14px) is restored, whereas a thin 3px rule is not."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Thick gray bar above heading (150x14, tone 150)
    img[200:214, 480:630] = 150
    regions = _add_horizontal_body_lines(img, 320, 820)

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert tone_alpha is not None
    assert 120 <= float(np.median(canvas[202:212, 500:610, 0])) <= 180

    # Now test a thin 3px horizontal rule alone -> must NOT be restored
    img_rule = np.full((h, w, 3), 255, dtype=np.uint8)
    img_rule[200:203, 200:600] = 150
    regions_rule = _add_horizontal_body_lines(img_rule, 320, 820)
    params_rule = _make_params(w, h, regions=regions_rule)
    out_r, lines_r, _, photo_r = render_page_image(img_rule, params_rule, settings)
    _, _, alpha_r, _, restore_r = _prepare_bilevel_layers(
        out_r, params_rule, settings, lines_r, photo_r, img_rule.shape
    )
    assert restore_r.adopted is False
    assert alpha_r is None


def test_color_banner_on_bw_page_is_restored_in_color(tmp_path):
    """A colored banner on a predominantly B&W page is restored in color in both preview and PDF."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Soft blue banner (BGR: 230, 190, 140) with white knockout text; page-wide chroma is low
    img[140:210, 80:620] = (230, 190, 140)
    for x in range(130, 570, 28):
        img[160:192, x:x + 14] = 252
    regions = _add_horizontal_body_lines(img, 320, 860)

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert restore.is_color is True
    assert tone_alpha is not None
    # Preview retains blue tint (B > R by a clear margin)
    b_med = float(np.median(canvas[145:158, 100:500, 0]))
    r_med = float(np.median(canvas[145:158, 100:500, 2]))
    assert b_med - r_med > 50.0
    # Body text stays bilevel
    assert set(np.unique(canvas[350:820, 80:620]).tolist()).issubset({0, 255})

    # Built PDF also retains color in the banner
    out_pdf = tmp_path / "color_banner.pdf"
    doc = Document(source_path="synthetic.png", pages=[params], render=settings)
    build_pdf(doc, [img], str(out_pdf))
    pdf_doc = pdfium.PdfDocument(str(out_pdf))
    try:
        pdf_img = pdf_doc[0].render(scale=144.0 / 72.0).to_numpy()
        # pypdfium2 returns BGRx/RGB; check channel spread (non-gray)
        patch = pdf_img[145:158, 100:500, :3].astype(np.int32)
        assert float(np.median(patch.max(axis=2) - patch.min(axis=2))) > 50.0
    finally:
        pdf_doc.close()


def test_photo_box_overlapping_tone_candidate_is_not_overwritten():
    """Tone restoration must never overlap photo_boxes even when surrounded by a filled frame."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Outer pale gray frame surrounding a colored photo region
    img[180:560, 100:600] = 205
    img[220:520, 140:560] = 255
    # Colorful photo inside the frame (BGR: orange-ish sky + green ground)
    img[260:380, 180:520] = (90, 150, 220)
    img[380:480, 180:520] = (80, 180, 90)
    regions = _add_horizontal_body_lines(img, 640, 880)
    regions.append(Region(kind=RegionKind.PHOTO, box=Box(180, 260, 520, 480)))

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    assert len(photo_boxes) == 1
    _, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert restore.is_color is False
    assert tone_alpha is not None
    # Photo box interior must have zero tone_alpha and retain original color pixels
    px0, py0, px1, py1 = map(int, photo_boxes[0][:4])
    assert float(tone_alpha[py0:py1, px0:px1].max()) == 0.0
    assert np.array_equal(canvas[py0:py1, px0:px1], out_bgr[py0:py1, px0:px1])
    # Outer gray frame is still restored
    assert 175 <= float(np.median(canvas[185:210, 120:580, 0])) <= 225


def test_yellowed_aged_paper_does_not_emit_color_layer(tmp_path):
    """Aged/yellowed paper with margin fill and shading must not trigger tone_restore."""
    import pikepdf
    from hokusai_press.model import Margin

    w, h = 700, 1000
    # Simulate yellowed paper (BGR ~ (198, 226, 238), gray ~ 227) with uneven illumination
    # ranging from ~240 near the top to ~218 in the lower-middle.
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 212.0 - 22.0 * y_grad
    img[:, :, 1] = 238.0 - 20.0 * y_grad
    img[:, :, 2] = 246.0 - 16.0 * y_grad
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    regions = _add_horizontal_body_lines(img_u8, 180, 820)

    params = _make_params(w, h, regions=regions)
    params.margin = Margin(
        content=Box(70, 100, 630, 900),
        confidence=1.0,
        page_w=float(w),
        page_h=float(h),
        target_w=float(w),
        target_h=float(h),
        bg_tint_frac=0.99,
        tinted=False,
    )
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, mode, photo_boxes = render_page_image(img_u8, params, settings)
    assert mode == "bw"
    _, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img_u8.shape
    )
    assert restore.adopted is False
    assert tone_alpha is None
    assert set(np.unique(canvas).tolist()).issubset({0, 255})

    out_pdf = tmp_path / "yellowed.pdf"
    doc = Document(source_path="yellowed.pdf", pages=[params], render=settings)
    build_pdf(doc, [img_u8], str(out_pdf))
    with pikepdf.open(str(out_pdf)) as pdf:
        xobjs = pdf.pages[0].get("/Resources", {}).get("/XObject", {})
        for v in xobjs.values():
            if v.get("/Subtype") == "/Form":
                for fv in v.get("/Resources", {}).get("/XObject", {}).values():
                    assert "RGB" not in str(fv.get("/ColorSpace", ""))


def test_white_paper_tint_panel_still_restored():
    """White-paper pages with a midtone tint panel still restore the panel as before."""
    w, h = 700, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Soft gray tint panel (gray=200) on white paper (255)
    img[180:300, 100:600] = 200
    regions = _add_horizontal_body_lines(img, 360, 860)

    params = _make_params(w, h, regions=regions)
    settings = RenderSettings(target_dpi=144, output_margin_mm=0.0)
    out_bgr, lines, _, photo_boxes = render_page_image(img, params, settings)
    _, _, tone_alpha, canvas, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is True
    assert tone_alpha is not None
    assert 185 <= float(np.median(canvas[200:280, 150:550, 0])) <= 215


def test_yellowed_paper_dense_small_text_does_not_emit_color_layer():
    """Yellowed paper at 600 DPI with dense footnote-like strokes must not trigger tone_restore."""
    from hokusai_press.model import Margin

    w, h = 1400, 2000
    img = np.full((h, w, 3), (195, 224, 238), dtype=np.uint8)
    # Dense narrow footnote-like strokes on the right column (mirrors 12155404 p24)
    for y in range(220, 1750, 22):
        for x in range(900, 1220, 14):
            img[y:y + 10, x:x + 6] = (95, 110, 120)

    params = _make_params(w, h, regions=[])
    params.margin = Margin(
        content=Box(180, 180, 1250, 1820),
        confidence=1.0,
        page_w=float(w),
        page_h=float(h),
        target_w=float(w),
        target_h=float(h),
        bg_tint_frac=0.99,
        tinted=False,
    )
    settings = RenderSettings(target_dpi=600, output_margin_mm=0.0)
    out_bgr, lines, mode, photo_boxes = render_page_image(img, params, settings)
    assert mode == "bw"
    _, _, tone_alpha, _, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, lines, photo_boxes, img.shape
    )
    assert restore.adopted is False
    assert tone_alpha is None


def test_yellowed_sparse_title_page_is_not_blank():
    """A sparse chapter-title page on yellowed paper must not be misclassified as blank."""
    import cv2
    from hokusai_press.geometry.margin import ink_threshold, remove_edge_shadows
    from hokusai_press.pipeline import BLANK_INK_FRAC

    w, h = 700, 1000
    img = np.full((h, w, 3), (200, 226, 236), dtype=np.uint8)
    # Three sparse vertical title columns (mimicking a chapter title page)
    for cx, y0, y1 in [(520, 220, 620), (440, 260, 560), (360, 300, 520)]:
        for y in range(y0, y1, 24):
            img[y:y + 14, cx:cx + 12] = (55, 60, 65)

    cleaned = remove_edge_shadows(img)
    gg = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    ink_frac = float((gg <= ink_threshold(gg)).mean())
    assert ink_frac >= BLANK_INK_FRAC


def test_deeply_browned_aged_paper_does_not_emit_color_layer():
    """Deeply browned paper (scan_paper ~205, R-B ~70) must be recognized as offwhite paper."""
    from hokusai_press.model import Box, Margin, PageParams, RenderSettings, SourceRef
    from hokusai_press.render import _prepare_bilevel_layers

    w, h = 700, 1000
    rng = np.random.default_rng(7)
    base = np.full((h, w, 3), (145, 190, 215), dtype=np.int16)
    noise = rng.integers(-8, 9, size=(h, w, 1), dtype=np.int16)
    out_bgr = np.clip(base + noise, 0, 255).astype(np.uint8)
    for y in range(120, 880, 40):
        out_bgr[y:y + 12, 100:600] = (50, 55, 60)

    params = PageParams(
        source=SourceRef(path="brown.pdf", page_index=0),
        margin=Margin(content=Box(0.0, 0.0, float(w), float(h)), page_w=w, page_h=h, tinted=False),
    )
    settings = RenderSettings(target_dpi=300)
    _, _, tone_alpha, _, restore = _prepare_bilevel_layers(
        out_bgr, params, settings, [], [], out_bgr.shape,
    )
    assert restore.adopted is False
    assert tone_alpha is None


def test_deeply_browned_uneven_paper_binarize_does_not_crush_borders():
    """Unevenly browned paper must not turn darkened margins solid black during binarization."""
    from hokusai_press.render import binarize_bw

    w, h = 700, 1000
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.maximum(np.abs(xx - w / 2) / (w / 2), np.abs(yy - h / 2) / (h / 2))
    gray = np.clip(210.0 - 65.0 * (dist ** 2), 135, 215).astype(np.uint8)
    bgr = np.dstack([gray - 45, gray - 15, gray]).astype(np.uint8)
    for y in range(150, 850, 45):
        bgr[y:y + 10, 140:560] = (45, 50, 55)

    bw = binarize_bw(bgr)
    black_frac = float((bw == 0).mean())
    assert black_frac < 0.12
    assert float((bw[150:160, 140:560] == 0).mean()) > 0.8


def test_yellowed_paper_with_painted_white_margins_is_not_crushed():
    """Yellowed paper darkening toward one corner, with pure white painted over
    the top and left margins (margin fill): the fill must not keep the page on
    the global-Otsu path that crushes the darker paper (NDL 3043825)."""
    from hokusai_press.render import binarize_bw

    w, h = 700, 1000
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx / w, yy / h) / np.sqrt(2)
    gray = np.clip(252.0 - 50.0 * dist, 0, 255).astype(np.uint8)
    bgr = np.dstack([gray - 25, gray - 8, gray]).astype(np.uint8)
    for y in range(260, 950, 45):
        bgr[y:y + 2, 160:640] = (130, 150, 165)
    bgr[:200] = 255
    bgr[:, :100] = 255

    # Every page of such a book cuts about here, so the book valley is no help.
    bw = binarize_bw(bgr, book_valley=230)
    assert float((bw[700:, 450:] == 0).mean()) < 0.05
    assert float((bw[260:262, 160:640] == 0).mean()) > 0.8


def test_spread_single_sided_cream_cover_detected_as_tinted():
    """Single-sided opening/closing spread covers only ~5 levels darker than body are tinted."""
    from hokusai_press.geometry.margin import compute_page_tint_stats, detect_tinted_pages
    from hokusai_press.model import PageParams, SourceRef

    cover = np.full((600, 400, 3), (210, 232, 238), dtype=np.uint8)
    body = np.full((600, 400, 3), (220, 237, 242), dtype=np.uint8)
    back = np.full((600, 400, 3), (210, 232, 238), dtype=np.uint8)

    pages = [
        PageParams(source=SourceRef(path="b.pdf", page_index=0, source_page_index=0, spread_side="L")),
        PageParams(source=SourceRef(path="b.pdf", page_index=1, source_page_index=1, spread_side="R")),
        PageParams(source=SourceRef(path="b.pdf", page_index=2, source_page_index=1, spread_side="L")),
        PageParams(source=SourceRef(path="b.pdf", page_index=3, source_page_index=2, spread_side="R")),
    ]
    stats = [compute_page_tint_stats(im) for im in (cover, body, body, back)]
    tinted = detect_tinted_pages(pages, stats)
    assert tinted == [True, False, False, True]


def test_printed_panels_on_white_paper_are_not_taken_for_shaded_paper():
    """Grey heading bars with reversed type: their closed background lies just
    under the cut like shaded paper does, but they end at an edge. Normalizing
    them hollowed the bars out."""
    import cv2

    from hokusai_press.geometry.margin import SHADED_PAPER_MAX_FRAC, shaded_paper
    from hokusai_press.render import binarize_bw

    gray = np.full((1000, 700), 252, np.uint8)
    for y in range(60, 950, 200):
        gray[y:y + 60, 60:640] = 125                 # the bar
        gray[y + 25:y + 33, 100:400] = 252           # reversed type
        for line in range(y + 85, y + 180, 30):
            gray[line:line + 3, 60:640] = 20         # body text
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    assert shaded_paper(gray, 170)[0] <= SHADED_PAPER_MAX_FRAC
    for restore in (None, ("sharpen", 2.0)):
        bw = binarize_bw(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), restore=restore)
        assert float((bw[70:80, 80:620] == 0).mean()) > 0.95

    # The same area fading into the paper is shade.
    yy, xx = np.mgrid[0:1000, 0:700]
    shade = np.clip(250 - 130 * np.clip((xx + yy - 900) / 800.0, 0, 1), 0, 255).astype(np.uint8)
    assert shaded_paper(shade, 170)[0] > SHADED_PAPER_MAX_FRAC


def test_sharpening_does_not_mottle_a_grainy_solid_bar():
    import cv2

    from hokusai_press.render import binarize_bw

    rng = np.random.default_rng(0)
    gray = np.full((900, 700), 250.0)
    gray[100:170, 60:640] = 120                      # grey bar, grain up to the cut
    for line in range(220, 880, 30):
        gray[line:line + 4, 60:640] = 20
    gray += cv2.GaussianBlur(rng.normal(0, 90, gray.shape), (0, 0), 1.5)
    bgr = cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    plain = binarize_bw(bgr)
    sharp = binarize_bw(bgr, restore=("sharpen", 2.0))
    inside = np.s_[115:155, 80:620]
    assert float((plain[inside] == 0).mean()) > 0.95
    assert float((sharp[inside] == 0).mean()) > float((plain[inside] == 0).mean()) - 0.02


def test_type_broken_up_by_sharpening_goes_back_to_the_plain_cut():
    """Coloured bold type is an even grey near the cut and loses most of its
    ink when sharpened; it comes back whole. Black type, only thinned, keeps
    the sharpened cut, and specks sharpening cleared stay cleared."""
    from hokusai_press.render import _keep_plain_ink

    plain = np.full((200, 300), 255, np.uint8)
    plain[20:60, 20:26] = 0           # coloured stroke
    plain[20:60, 100:112] = 0         # black stroke
    plain[100:105, 200:205] = 0       # speck
    bw = np.full_like(plain, 255)
    bw[20:60, 20:21] = 0              # only its rim is left
    bw[21:59, 101:111] = 0            # thinned by a pixel all round
    thinned = bw[:, 90:120].copy()
    _keep_plain_ink(bw, plain, 2.0)
    assert (bw[20:60, 20:26] == 0).all()
    assert (bw[:, 90:120] == thinned).all()
    assert (bw[95:110, 195:210] == 255).all()


def test_shaded_corner_stays_white_when_sharpened():
    """Sharpening lowers the cut, so it blackens too small a corner to be
    taken for shade; the plain cut still tells."""
    import cv2

    from hokusai_press.render import binarize_bw

    yy, xx = np.mgrid[0:1000, 0:700]
    corner = np.clip((yy / 1000.0 + (700 - xx) / 700.0 - 0.9) / 1.1, 0, 1)
    gray = (242 - 60 * corner ** 1.5)
    for line in range(60, 960, 30):
        gray[line:line + 5, 90:640] = 40
    gray = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.uint8)
    bw = binarize_bw(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), restore=("sharpen", 2.0))
    assert float((bw[850:, :80] == 0).mean()) < 0.02
    # a dark grey label away from the shade keeps the global cut
    gray[30:55, 500:680] = 135
    bw = binarize_bw(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), restore=("sharpen", 2.0))
    assert float((bw[850:, :80] == 0).mean()) < 0.02
    assert float((bw[33:52, 510:670] == 0).mean()) > 0.95
    assert float((bw[300:305, 100:630] == 0).mean()) > 0.9


def _grey_panel_page(panel: int, ink: int) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(0)
    page = np.full((1600, 1200, 3), 246, np.uint8)
    cv2.rectangle(page, (150, 200), (1050, 290), (panel,) * 3, -1)
    for x in range(200, 980, 60):       # strokes of a line of type
        cv2.rectangle(page, (x, 220), (x + 36, 230), (ink,) * 3, -1)
        cv2.rectangle(page, (x + 14, 220), (x + 22, 270), (ink,) * 3, -1)
    noise = rng.normal(0, 6, page.shape[:2])[..., None]
    return np.clip(page + noise, 0, 254).astype(np.uint8)


@pytest.mark.parametrize("restore", [None, ("sharpen", 2.0)])
def test_dark_type_on_a_grey_panel_stays_readable(restore):
    """Both the panel and its type lie under the page's cut; cut there, the
    heading turned into a black bar."""
    from hokusai_press.render import binarize_bw

    bw = binarize_bw(_grey_panel_page(165, 115), 192, None, restore=restore)
    inside = bw[210:280, 160:1040] == 0
    stroke = bw[222:228, 205:230] == 0
    assert stroke.mean() > 0.95
    assert inside.mean() < 0.35


def test_reversed_type_on_a_grey_panel_keeps_its_black_ground():
    from hokusai_press.render import binarize_bw

    bw = binarize_bw(_grey_panel_page(150, 250), 192, None, restore=("sharpen", 2.0))
    assert (bw[222:228, 205:230] == 255).mean() > 0.95
    assert (bw[240:280, 160:195] == 0).mean() > 0.95

"""Exercise marker removal on scanned-paper and printed-color stand-ins."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from hokusai_press import content, ocr
from hokusai_press.highlighter import detect_highlighter_fast, remove_highlighter_two_stage
from hokusai_press.model import (
    Box, Margin, OutputStages, PageParams, Region, RegionKind, RenderSettings, SourceRef,
)
from hokusai_press.render import render_page_image
from hokusai_press.store import Store

_DPI = 300


def _page():
    image = np.full((450, 760, 3), (242, 249, 251), np.uint8)
    for y in range(80, 401, 40):
        cv2.putText(image, "SAMPLE TEXT 1234", (95, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (25, 25, 25), 2, cv2.LINE_AA)
    return image


def _mark(image, trans):
    marked = image.copy()
    marked[91:128, 78:370] = np.rint(marked[91:128, 78:370] * trans).astype(np.uint8)
    return marked


@pytest.mark.parametrize("trans", [(0.52, 1.0, 1.0), (0.88, 0.68, 1.0)])
def test_marker_restores_paper_and_preserves_black_ink(trans):
    plain = _page()
    marked = _mark(plain, trans)
    before = marked.copy()
    result = remove_highlighter_two_stage(marked, _DPI)
    assert result.detected and result.hues_deg
    x, y = result.origin
    h, w = result.mask.shape
    mask = np.zeros(before.shape[:2], dtype=bool)
    mask[y:y+h, x:x+w] = result.mask
    assert np.array_equal(marked[~mask], before[~mask])
    assert np.max(np.abs(marked[98, 100].astype(int) - plain[98, 100])) <= 3
    gray_plain = cv2.cvtColor(plain, cv2.COLOR_BGR2GRAY)[95:126, 98:360]
    gray_marked = cv2.cvtColor(marked, cv2.COLOR_BGR2GRAY)[95:126, 98:360]
    assert np.all(gray_marked[gray_plain <= 60] < 80)
    assert np.count_nonzero((gray_marked < 140) != (gray_plain < 140)) < 0.025 * np.count_nonzero(gray_plain < 140)


@pytest.mark.parametrize("trans", [
    (0.70, 0.71, 1.0),  # coral
    (0.63, 0.85, 1.0),  # orange
    (0.75, 0.91, 0.74),  # mild green
    (0.91, 0.85, 0.72),  # mild blue
    (0.88, 0.77, 0.95),  # pale pink
])
def test_relaxed_marker_colors(trans):
    original = _page()
    marked = _mark(original, trans)
    result = remove_highlighter_two_stage(marked, _DPI)
    assert result.detected and result.mask is not None
    np.testing.assert_allclose(marked[98, 100], original[98, 100], atol=3)


@pytest.mark.parametrize("short", [False, True], ids=["block", "two-characters"])
def test_marker_geometry(short):
    plain = _page()
    if short:
        band = np.s_[80:133, 128:211]
        plain[band] = plain[0, 0]
        cv2.putText(plain, "AB", (148, 116), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (25, 25, 25), 2, cv2.LINE_AA)
    marked = plain.copy()
    if short:
        marked[band] = np.rint(marked[band] * (0.58, 1, 1))
        paper_cell = 86, 136
    else:
        polygon = np.array([(78, 88), (389, 98), (380, 205), (397, 280), (79, 294)])
        mask = cv2.fillPoly(np.zeros(plain.shape[:2], np.uint8), [polygon], 1) != 0
        marked[mask] = np.rint(marked[mask] * (0.58, 1, 1))
        paper_cell = 104, 85
    result = remove_highlighter_two_stage(marked, _DPI)
    assert result.detected and result.mask is not None
    np.testing.assert_allclose(marked[paper_cell], plain[paper_cell], atol=3)


@pytest.mark.parametrize("background", [None, (222, 245, 247), (199, 222, 250), (144, 162, 225)])
def test_plain_paper_and_printed_panels_do_not_fire(background):
    image = _page()
    if background is not None:
        image[120:305, 390:580] = background
    cv2.putText(image, "RED and BLUE", (97, 70), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (10, 15, 208), 4, cv2.LINE_AA)
    cv2.putText(image, "RED and BLUE", (97, 190), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (205, 35, 24), 4, cv2.LINE_AA)
    before = image.copy()
    assert not detect_highlighter_fast(image, _DPI)
    assert not remove_highlighter_two_stage(image, _DPI).detected
    assert np.array_equal(image, before)


@pytest.mark.parametrize("color", [(150, 226, 186), (170, 180, 248), (232, 205, 160)],
                         ids=["green", "red", "blue"])
def test_printed_color_labels_and_rules_are_left_alone(color):
    # A color edition prints solid labels with knocked-out white type and
    # colored rules beside them, clear of the black text (about 2 mm here).
    image = _page()
    image[5:37, 95:380] = color
    cv2.putText(image, "Task: activity", (110, 29), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
    image[20:28, 380:700] = color
    image[425:429, 95:700] = color
    before = image.copy()
    remove_highlighter_two_stage(image, _DPI)
    assert np.array_equal(image, before)


def test_marker_underline_beneath_text_is_removed():
    plain = _page()
    marked = plain.copy()
    band = np.zeros(plain.shape[:2], np.uint8)
    xs = np.arange(95, 380)
    ys = np.rint(88 + 3 * np.sin(xs / 23.0)).astype(int)
    for x, y in zip(xs, ys):
        band[y:y + 20, x] = 1
    band = band != 0
    marked[band] = np.rint(marked[band] * (0.80, 0.62, 0.97)).astype(np.uint8)
    result = remove_highlighter_two_stage(marked, _DPI)
    assert result.detected and result.mask is not None
    np.testing.assert_allclose(marked[100, 200], plain[100, 200], atol=3)


def test_light_blue_print_without_underlying_ink_does_not_fire():
    image = _page()
    cv2.putText(image, "BLUE", (430, 245), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (240, 180, 173), 9, cv2.LINE_AA)
    assert not detect_highlighter_fast(image, _DPI)


def test_analyze_gate_false_leaves_ocr_input_and_regions_unchanged(monkeypatch):
    image = _page()
    original = image.copy()
    source = SourceRef(path="page.png")
    seen = []

    def engine(bgr):
        assert bgr is image
        np.testing.assert_array_equal(bgr, original)
        seen.append(bgr)

    monkeypatch.setattr(ocr, "get_ocr_engine", lambda *args, **kwargs: engine)
    expected = content.analyze(image, image, source, remove_shadows=False, remove_highlighter=False)
    result = content.analyze(image, image, source, remove_shadows=False)
    assert len(seen) == 2
    assert result == expected
    np.testing.assert_array_equal(image, original)


def test_analyze_removes_marker_before_residual_photo_detection(monkeypatch):
    image = _mark(_page(), (0.60, 0.67, 0.97))
    original = image.copy()
    source = SourceRef(path="page.png")
    # Exercise the threshold at which a dark marker enters the residual mask.
    monkeypatch.setattr("hokusai_press.geometry.margin.ink_threshold", lambda gray: 205)
    options = dict(use_ocr=False, remove_shadows=False)
    before, _ = content.analyze(image, image, source, remove_highlighter=False, **options)
    after, _ = content.analyze(image, image, source, **options)
    assert any(r.kind is RegionKind.PHOTO and r.source == "residual" for r in before)
    assert not any(r.kind is RegionKind.PHOTO and r.source == "residual" for r in after)
    np.testing.assert_array_equal(image, original)


def test_colored_print_within_ribbon_is_preserved():
    image = _mark(_page(), (0.88, 0.68, 1.0))
    image[95:116, 220:230] = (9, 18, 190)
    image[95:116, 260:270] = (190, 35, 20)
    before = image.copy()
    assert remove_highlighter_two_stage(image, _DPI).detected
    np.testing.assert_array_equal(image[95:116, 220:230], before[95:116, 220:230])
    np.testing.assert_array_equal(image[95:116, 260:270], before[95:116, 260:270])


def test_render_respects_photo_regions_even_when_overlays_are_disabled():
    original = _mark(_page(), (0.88, 0.68, 1.0))
    settings = RenderSettings(target_dpi=_DPI, margin_mode="none")
    stages = OutputStages(binarize=False, tone_overlays=False)
    params = PageParams(source=SourceRef(path="page.png"), dpi=_DPI, output_stages=stages)
    before, *_ = render_page_image(original, replace(params, output_stages=replace(
        stages, remove_highlighter=False)), settings)
    after, *_ = render_page_image(original, params, settings)
    assert not np.array_equal(before, after)
    photo = Region(RegionKind.PHOTO, Box(70, 85, 385, 140))
    protected, *_ = render_page_image(original, replace(params, regions=[photo]), settings)
    tinted, *_ = render_page_image(original, replace(
        params, margin=Margin(Box(0, 0, 760, 450), tinted=True)), settings)
    np.testing.assert_array_equal(protected, before)
    np.testing.assert_array_equal(tinted, before)


def test_page_stroke_adjust_overrides_render_settings():
    original = _mark(_page(), (0.88, 0.68, 1.0))
    settings = RenderSettings(target_dpi=_DPI, margin_mode="none",
                              highlighter_stroke_auto=False, highlighter_stroke_adjust=-0.08)
    params = PageParams(source=SourceRef(path="page.png"), dpi=_DPI)
    lighter, *_ = render_page_image(original, params, settings)
    darker, *_ = render_page_image(original, replace(params, highlighter_stroke_adjust=0.08), settings)
    band = np.s_[91:128, 78:370]
    assert np.all(darker[band] <= lighter[band])
    assert np.any(darker[band] < lighter[band])


def test_full_worker_merge_keeps_document_stroke_adjustment(tmp_path):
    target = Store(str(tmp_path / "target.db"))
    worker = Store(str(tmp_path / "worker.db"))
    try:
        doc = "book.pdf"
        worker.upsert_page(doc, 0, PageParams(source=SourceRef(path=doc)))
        target.set_doc_meta(doc, {"blank_insert_before": [0]})
        worker.set_doc_meta(doc, {"highlighter_stroke_adjust": -0.08})
        target.merge_from(worker)
        assert target.get_doc_meta(doc) == {
            "blank_insert_before": [0], "highlighter_stroke_adjust": -0.08,
        }
    finally:
        target.close()
        worker.close()


def test_review_highlighter_override_updates_output_preview(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from hokusai_press.webui.app import create_app

    path = tmp_path / "page.png"
    assert cv2.imwrite(str(path), _mark(_page(), (0.88, 0.68, 1.0)))
    db = str(tmp_path / "review.db")
    store = Store(db)
    store.upsert_page(path.name, 0, PageParams(
        source=SourceRef(path=str(path)), dpi=_DPI,
        output_stages=OutputStages(binarize=False),
    ))
    store.set_doc_meta(path.name, {"highlighter_stroke_adjust": -0.3})
    store.close()

    client = TestClient(create_app(db))
    page = f"/api/page/{path.name}/1"
    preview = f"/img/{path.name}/1/output.png"
    default = client.get(preview)
    assert default.status_code == 200
    update = client.put(f"{page}/highlighter", json={"highlighter_stroke_adjust": 0.3})
    assert update.status_code == 200
    assert update.json()["preview_url"] == preview
    assert client.get(page).json()["highlighter_stroke_adjust"] == 0.3
    assert client.get(preview).content != default.content
    reset = client.put(f"{page}/highlighter", json={"highlighter_stroke_adjust": None})
    assert reset.status_code == 200
    assert client.get(preview).content == default.content

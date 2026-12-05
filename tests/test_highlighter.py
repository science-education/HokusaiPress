"""Exercise marker removal on scanned-paper and printed-color stand-ins."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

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


@pytest.mark.parametrize("background", [None, (222, 245, 247), (199, 222, 250)])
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

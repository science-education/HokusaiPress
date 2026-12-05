"""Spread detection, physical page addressing, and logical crop geometry."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from hokusai_press import render
from hokusai_press.model import Document, PageParams, SourceRef, _decode_page
from hokusai_press.spread import (
    SpreadOptions, is_spread_document, measure, plan_spreads, split_spreads,
)


def _scan(fold=400, *, vertical=True, blank=False):
    image = np.full((560, 800, 3), 155, dtype=np.uint8)
    image[20:540, 25:775] = 238
    if fold is not None:
        shadow = 37 * np.exp(-.5 * ((np.arange(800) - fold) / 5) ** 2)
        image[20:540, 25:775] -= shadow[None, 25:775, None].astype(np.uint8)
    if not blank:
        for x0, x1 in ((65, 320), (480, 740)):
            for x in range(x0, x1, 18):
                for y in range(60, 500, 15):
                    w, h = (5, 11) if vertical else (14, 5)
                    image[y:y + h, x:x + w] = 65
    return image


def _measure(image, index=0):
    return measure(SourceRef("spread.pdf", index), image, 300)


def test_gray_bed_and_right_first_crops():
    img = _scan()
    ref = SourceRef("spread.pdf")
    plan = plan_spreads([_measure(img)], SpreadOptions("auto"))
    [right, left] = split_spreads([(ref, img, img, 300)], plan)
    assert [right[0].spread_side, left[0].spread_side] == ["R", "L"]
    assert [right[0].page_index, left[0].page_index] == [0, 1]
    assert right[0].raw_page_index == left[0].raw_page_index == 0
    assert right[0].paper[0] == left[0].paper[2]
    assert right[0].paper[1] > 20
    assert left[0].paper[0] > 25


def test_gutter_offset_and_printed_rule():
    img = _scan(440)
    cv2.line(img, (400, 70), (400, 491), (0, 0, 0), 2)
    found = _measure(img)
    assert found.gutter * found.width == pytest.approx(440, abs=3)
    assert found.confidence >= 8


def test_horizontal_text_votes_left_first():
    img = _scan(vertical=False)
    plan = plan_spreads([_measure(img)], SpreadOptions("always"))
    assert [side for side, _ in plan[0].pages] == ["L", "R"]


def test_color_chart_and_blank_repair():
    cover = _scan(None, blank=True)
    cover[:, 400:] = 155
    for i, color in enumerate(((220, 0, 0), (220, 210, 0), (0, 200, 0),
                               (0, 240, 240), (0, 0, 200), (120, 0, 190))):
        cover[40 + 60*i:100 + 60*i, 480:575] = color
    ordinary = _scan(435)
    frames = [_measure(cover), _measure(ordinary, 1),
              _measure(_scan(None, blank=True), 2), _measure(ordinary, 3)]
    options = SpreadOptions("always")
    plan = plan_spreads(frames, options)
    assert plan[0].excluded == "R" and plan[0].reason == "color chart"
    assert len(plan_spreads(frames, replace(options, keep_color_chart=True))[0].pages) == 2
    assert plan[2].repaired
    assert plan[2].gutter == plan[1].gutter
    # A partial run still uses the full plan's output indices.
    ref = SourceRef("spread.pdf", 3)
    halves = list(split_spreads([(ref, ordinary, ordinary, 300)], plan))
    assert [item[0].page_index for item in halves] == [5, 6]


def test_wide_single_page_table_does_not_trigger_auto():
    image = np.full((560, 800, 3), 249, dtype=np.uint8)
    for x in range(50, 750, 70):
        cv2.line(image, (x, 42), (x, 522), (30, 30, 30), 2)
    for y in range(42, 524, 32):
        cv2.line(image, (50, y), (750, y), (30, 30, 30), 2)
    assert not is_spread_document([_measure(image, i) for i in range(5)])


def test_ndl_stamp_band_removed_before_ocr():
    img = _scan()
    img[-19:-7, 270:530] = 0
    ref = SourceRef("spread.pdf")
    plan = plan_spreads([_measure(img)], SpreadOptions("always"), ndl_stamp=True)
    for src, image, ocr, _ in split_spreads([(ref, img, img, 300)], plan):
        assert src.paper[3] <= img.shape[0] - 19
        assert not np.any(image == 0)
        assert not np.any(ocr == 0)


def test_old_source_ref_and_split_zero_index():
    old = _decode_page({"source": {"path": "spread.pdf", "page_index": 8}})
    assert old.source.raw_page_index == 8
    assert old.source.spread_side is None
    new = replace(old.source, source_page_index=0, spread_side="L")
    assert new.page_index == 8 and new.raw_page_index == 0


def test_split_tinted_page_reapplies_analysis_shadow_removal(monkeypatch):
    from hokusai_press.geometry import margin
    from hokusai_press.model import Box, Margin

    def whiten_edge(img, regions):
        cleaned = img.copy()
        cleaned[:, 0] = 255
        return cleaned

    monkeypatch.setattr(margin, "remove_region_shadows", whiten_edge)
    image = np.full((64, 50, 3), 230, dtype=np.uint8)
    image[:, 0] = 0
    ref = SourceRef("spread.pdf", source_page_index=0, spread_side="R")
    box = Box(0, 0, 50, 64)
    p = PageParams(ref, dpi=300, margin=Margin(box, crop=box, tinted=True))
    settings = Document(source_path=ref.path).render
    settings.target_dpi = 300
    restored, *_ = render.render_page_image(image, p, settings)
    assert np.all(restored[:, 0] == 255)
    assert np.all(image[:, 0] == 0)

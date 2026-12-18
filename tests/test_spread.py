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


def _save_pdf_from_bgrs(path, bgrs):
    from PIL import Image

    pils = [Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)) for b in bgrs]
    pils[0].save(str(path), save_all=True, append_images=pils[1:], resolution=150.0)


def test_probe_wide_cover_single_book_stays_single(tmp_path):
    from hokusai_press.spread import probe_scan_layout

    wide_cover = np.full((560, 800, 3), 245, dtype=np.uint8)
    cv2.rectangle(wide_cover, (100, 100), (700, 460), (40, 40, 40), 3)
    portrait = np.full((800, 560, 3), 245, dtype=np.uint8)
    cv2.rectangle(portrait, (80, 80), (480, 720), (40, 40, 40), 2)
    pdf_path = tmp_path / "single_wide_cover.pdf"
    _save_pdf_from_bgrs(pdf_path, [wide_cover] + [portrait] * 9)

    dec = probe_scan_layout(str(pdf_path), SpreadOptions("auto", probe_pages=16))
    assert dec.layout == "single"
    assert dec.method == "auto"
    assert dec.spread_votes == 0
    assert dec.probe_pages == 10


def test_probe_ndl_like_synthetic_spread_becomes_spread(tmp_path):
    from hokusai_press.spread import probe_scan_layout

    cover = _scan(None, blank=True)
    cover[:, 400:] = 155
    for i, color in enumerate(((220, 0, 0), (220, 210, 0), (0, 200, 0),
                               (0, 240, 240), (0, 0, 200), (120, 0, 190))):
        cover[40 + 60 * i:100 + 60 * i, 480:575] = color
    spread_page = _scan(405)
    pdf_path = tmp_path / "ndl_like.pdf"
    _save_pdf_from_bgrs(pdf_path, [cover] + [spread_page] * 5)

    dec = probe_scan_layout(str(pdf_path), SpreadOptions("auto", probe_pages=16))
    assert dec.layout == "spread"
    assert dec.method == "auto"
    assert dec.spread_votes >= 5
    assert dec.probe_pages == 6


def test_rebuild_follows_stored_layout_and_legacy_db_uses_single(tmp_path, monkeypatch):
    from hokusai_press import pipeline
    from hokusai_press.geometry import margin as margin_mod
    from hokusai_press.model import Box, Margin
    from hokusai_press.store import Store

    portrait = np.full((400, 300, 3), 245, dtype=np.uint8)
    cv2.rectangle(portrait, (50, 50), (250, 350), (30, 30, 30), -1)
    pdf_path = tmp_path / "book.pdf"
    _save_pdf_from_bgrs(pdf_path, [portrait])
    doc_id = pdf_path.name
    db_path = tmp_path / "test.db"

    calls = []
    orig_detect = margin_mod.detect_shadow_bands

    def spy_detect(grays):
        calls.append(True)
        return orig_detect(grays)

    monkeypatch.setattr(margin_mod, "detect_shadow_bands", spy_detect)

    st = Store(str(db_path))
    box = Box(40, 40, 260, 360)
    st.replace_doc_pages(doc_id, [PageParams(SourceRef(str(pdf_path), 0), dpi=150.0, margin=Margin(box, crop=box))])
    st.close()

    # Legacy DB without scan_layout in doc_meta -> treated as single (detect_shadow_bands called)
    pipeline.rebuild(doc_id, str(pdf_path), str(tmp_path / "out_legacy.pdf"), db_path=str(db_path))
    assert len(calls) == 1

    # Stored spread layout -> detect_shadow_bands NOT called
    calls.clear()
    st = Store(str(db_path))
    st.set_doc_meta(doc_id, {"scan_layout": {"layout": "spread", "method": "forced", "probe_pages": 0, "spread_votes": 0}})
    st.close()
    pipeline.rebuild(doc_id, str(pdf_path), str(tmp_path / "out_spread.pdf"), db_path=str(db_path))
    assert len(calls) == 0


def test_partial_run_follows_stored_layout_and_rejects_conflict(tmp_path):
    from hokusai_press import pipeline
    from hokusai_press.model import Box, Margin
    from hokusai_press.store import Store

    portrait = np.full((400, 300, 3), 245, dtype=np.uint8)
    cv2.putText(portrait, "1", (140, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 3)
    pdf_path = tmp_path / "single.pdf"
    _save_pdf_from_bgrs(pdf_path, [portrait, portrait])
    doc_id = pdf_path.name
    db_path = tmp_path / "partial.db"

    st = Store(str(db_path))
    box = Box(40, 40, 260, 360)
    st.replace_doc_pages(doc_id, [
        PageParams(SourceRef(str(pdf_path), 0), dpi=150.0, margin=Margin(box, crop=box)),
        PageParams(SourceRef(str(pdf_path), 1), dpi=150.0, margin=Margin(box, crop=box)),
    ])
    st.set_doc_meta(doc_id, {"scan_layout": {"layout": "single", "method": "auto", "probe_pages": 2, "spread_votes": 0}})
    st.close()

    with pytest.raises(ValueError, match="differs from stored"):
        pipeline.run(
            str(pdf_path), str(tmp_path / "out.pdf"), db_path=str(db_path),
            use_ocr=False, pages={0}, spread=SpreadOptions("spread"),
        )


def test_cli_scan_layout_conflict_errors(tmp_path):
    from hokusai_press import cli

    pdf_path = tmp_path / "dummy.pdf"
    _save_pdf_from_bgrs(pdf_path, [np.full((400, 300, 3), 245, dtype=np.uint8)])
    rc = cli.main([
        "run", str(pdf_path), "--out", str(tmp_path / "out.pdf"),
        "--db", str(tmp_path / "cli.db"), "--no-ocr",
        "--scan-layout", "single", "--split-spreads", "always",
    ])
    assert rc == 1


def test_fore_edge_trim_removes_stripes_and_preserves_nearby_nombre():
    from hokusai_press.spread import detect_fore_edge_trims

    img = np.full((1200, 800, 3), 242, dtype=np.uint8)
    # Synthetic fore-edge stripes on left (x=2, 8, 14) and bottom (y=1192)
    for x in (2, 8, 14):
        for y in range(60, 1140, 25):
            img[y:y + 16, x:x + 2] = 60
    img[1190:1196, 80:720] = 50
    # Nombre near the left edge (x=35..58, y=1130..1152)
    cv2.rectangle(img, (35, 1130), (45, 1152), (30, 30, 30), -1)
    cv2.rectangle(img, (48, 1130), (58, 1152), (30, 30, 30), -1)

    tl, tt, tr, tb = detect_fore_edge_trims(img, "L")
    assert 15 <= tl <= 31
    assert tr == 0  # gutter side never trimmed
    assert tb >= 10


def test_fore_edge_trim_not_called_on_single_layout(tmp_path, monkeypatch):
    from hokusai_press import pipeline, spread as spread_mod

    portrait = np.full((400, 300, 3), 245, dtype=np.uint8)
    pdf_path = tmp_path / "single_notrim.pdf"
    _save_pdf_from_bgrs(pdf_path, [portrait])

    def boom(*args, **kwargs):
        raise AssertionError("fore-edge trim must not be called on single layout")

    monkeypatch.setattr(spread_mod, "detect_fore_edge_trims", boom)
    monkeypatch.setattr(spread_mod, "split_spreads", boom)
    res = pipeline.analyze_document(str(pdf_path), use_ocr=False, spread=SpreadOptions("single"))
    assert res.layout_decision.layout == "single"


def test_single_sided_dark_cover_with_white_label_falls_back_to_half_frame():
    """A dark/gray cover on a gray bed with a small white label must not be cropped to the label."""
    w, h = 1600, 1200
    frame = np.full((h, w, 3), 144, dtype=np.uint8)
    # Gray-green cover on left half (only slightly brighter than bed)
    frame[40:1160, 150:780] = (146, 156, 150)
    # Small bright white call-number label on top-right of cover
    frame[100:340, 620:760] = 242
    # Color chart + white card on right half
    frame[40:1100, 820:1550] = 225
    chart_bgrs = [
        (30, 30, 220), (30, 200, 220), (40, 180, 40),
        (200, 180, 40), (200, 50, 50), (180, 40, 180),
    ]
    for idx, bgr in enumerate(chart_bgrs):
        y0 = 120 + idx * 140
        frame[y0:y0 + 110, 900:1040] = bgr

    m0 = _measure(frame, index=0)
    m1 = _measure(_scan(), index=1)
    plan = plan_spreads([m0, m1], SpreadOptions("spread"))
    cover_pages = plan[0].pages
    assert len(cover_pages) == 1
    side, (x0, y0, x1, y1) = cover_pages[0]
    assert side == "L"
    assert (x1 - x0) >= 0.45 * w
    assert (y1 - y0) >= 0.85 * h


def _gray_sheet_on_white_bed(*, blank_right=False):
    """937956: gray pages photographed on a white bed, with dark page edges."""
    image = np.full((560, 800, 3), 238, dtype=np.uint8)
    image[40:520, 100:690] = 208
    image[40:44, 100:690] = 60            # shadowed top edge of the book
    image[40:520, 100:104] = 60           # and its fore-edges
    image[40:520, 686:690] = 60
    shadow = 30 * np.exp(-.5 * ((np.arange(800) - 395) / 5) ** 2)
    image[40:520] -= shadow[None, :, None].astype(np.uint8)
    if blank_right:
        image[44:520, 397:686] = 238      # a blank white page reads as bed
    for x0, x1 in ((140, 360), (430, 650)):
        if blank_right and x0 > 395:
            continue
        for x in range(x0, x1, 18):
            for y in range(80, 480, 15):
                image[y:y + 11, x:x + 5] = 60
    return image


def test_gray_sheet_on_white_bed_crops_to_the_paper():
    frames = [_gray_sheet_on_white_bed() for _ in range(3)] + [_gray_sheet_on_white_bed(blank_right=True)]
    found = [_measure(img, i) for i, img in enumerate(frames)]
    plan = plan_spreads(found, SpreadOptions("spread"))
    for spread in plan:
        boxes = dict(spread.pages)
        # Both pages stay inside the book, so its dark edges and the white
        # bed are not part of the page (the blank page too).
        assert boxes["L"][0] >= 100 and boxes["R"][2] <= 690
        assert boxes["L"][1] >= 40 and boxes["L"][3] <= 520
        assert boxes["L"][2] > 380 and boxes["R"][0] < 410


def test_white_paper_on_white_bed_keeps_the_whole_frame():
    # The bed and paper are equally white, so there is no dark sheet to find.
    image = np.full((560, 800, 3), 240, dtype=np.uint8)
    for x in range(140, 650, 18):
        for y in range(80, 480, 15):
            image[y:y + 11, x:x + 5] = 60
    found = [_measure(image, i) for i in range(3)]
    assert all(m.light_sheet is None for m in found)


def _leaf_frame():
    """3188123: one page per upright frame. The page touches the frame's left
    edge; a gray bed and the black page-block edge lie to its right."""
    image = np.full((800, 600, 3), 246, dtype=np.uint8)
    image[:, 520:] = 180                  # gray bed
    image[:, 505:520] = 35                # page-block edge
    image[:, 490:505] = 150               # its shaded rim
    for x in range(80, 440, 14):
        for y in range(90, 700, 16):
            image[y:y + 5, x:x + 10] = 60
    return image


def test_upright_frame_is_one_page_without_bed_or_block_edge():
    img = _leaf_frame()
    m = _measure(img)
    assert not m.has_bed and m.white_sheet is not None
    plan = plan_spreads([m, _measure(img, 1), _measure(img, 2)], SpreadOptions("spread"),
                        ndl_stamp=True)
    assert all(s.leaf and len(s.pages) == 1 for s in plan)
    ((_, box),) = plan[0].pages
    assert box[0] <= 10 and 440 < box[2] <= 505
    assert box[3] <= 800 - round(.027 * 600)
    ref = SourceRef("leaf.pdf")
    ((src, page, _, _),) = list(split_spreads([(ref, img, img, 300)], plan[:1]))
    assert src.page_index == 0 and page.shape[1] > 400
    assert not np.any(page[:, -5:] < 100)


def test_upright_dark_cover_keeps_the_frame():
    img = np.full((800, 600, 3), 190, dtype=np.uint8)
    img[30:770, 40:560] = 25
    m = _measure(img)
    assert m.white_sheet is None
    (spread,) = plan_spreads([m], SpreadOptions("spread"))
    assert spread.leaf and len(spread.pages) == 1

"""Paper lit unevenly (a corner darker than the rest) is paper, not print."""
import cv2
import numpy as np

from hokusai_press import orientation
from hokusai_press.geometry.margin import content_ink_box
from hokusai_press.model import Deskew
from hokusai_press.nombre_reader import _detect_band_tokens


def _shaded_page(h=1900, w=1400, dark=45):
    """Paper at 226 falling off smoothly toward the lower left corner."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    fall = np.clip((y / h) + 0.6 * (1 - x / w) - 0.75, 0, 1) / 0.85
    rng = np.random.default_rng(0)
    paper = 226 - dark * fall + rng.normal(0, 2.0, (h, w))
    return np.clip(paper, 0, 255).astype(np.uint8)


def _print_text(page, ink=170):
    for row in range(260, 1750, 48):
        for col in range(200, 1190, 34):
            cv2.rectangle(page, (col + 4, row), (col + 6, row + 24), ink, -1)
            cv2.rectangle(page, (col, row + 10), (col + 22, row + 12), ink, -1)
    cv2.putText(page, "10", (210, 1840), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 80, 4)
    return page


def test_shaded_corner_is_not_content():
    page = _print_text(_shaded_page())
    box = content_ink_box(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR), Deskew())
    assert 190 <= box.x0 <= 205 and 1180 <= box.x1 <= 1215
    assert 250 <= box.y0 <= 265
    assert 1835 <= box.y1 <= 1850       # the folio stays in


def test_folio_is_found_in_the_shaded_corner():
    page = _print_text(_shaded_page())
    band = cv2.resize(page[1770:], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    tokens = _detect_band_tokens(band, 885)
    assert any(abs(t[0] - 105) <= 4 and 8 <= t[3] - t[1] <= 16 for t in tokens)
    assert len(tokens) <= 2


def test_dim_band_with_a_white_deskew_wedge_keeps_its_folio():
    rng = np.random.default_rng(1)
    band = np.clip(206 + rng.normal(0, 4, (90, 680)), 0, 255).astype(np.uint8)
    cv2.putText(band, "253", (550, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 40, 2)
    cv2.fillPoly(band, [np.array([[340, 90], [680, 90], [680, 80]])], 255)
    tokens = _detect_band_tokens(band, 900)
    assert any(abs(t[0] - 550) <= 4 and t[2] - t[0] >= 20 for t in tokens)


def test_broken_gutter_line_is_not_content():
    page = np.full((1900, 1400, 3), 240, np.uint8)
    for row in range(260, 1700, 48):
        for col in range(200, 1190, 34):
            cv2.rectangle(page, (col, row), (col + 14, row + 24), 30, -1)
    for y0, y1 in ((y, y + 130) for y in range(300, 1500, 200)):
        page[y0:y1, 1350:1362] = 60
    assert content_ink_box(page, Deskew()).x1 < 1250


def test_folio_in_place_confirms_the_page_is_upright():
    upright = np.full((1000, 700), 255, np.uint8)
    for x in (584, 594):
        upright[925:940, x:x + 7] = 0
    position = np.array([599 / 700, 0.932, 0.017])
    assert orientation.folio_confirms_upright(upright, position)
    assert not orientation.folio_confirms_upright(upright[::-1, ::-1], position)
    assert not orientation.folio_confirms_upright(np.full_like(upright, 255), position)


def test_margin_fill_on_toned_paper_leaves_no_frame():
    from hokusai_press.render import binarize_bw

    page = np.full((1600, 1200), 255, np.uint8)
    page[120:1480, 100:1100] = _print_text(_shaded_page())[190:1550, 160:1160]
    bw = binarize_bw(page, 212, restore=("sharpen", 2.0))
    assert (bw[122:1478, 100:104] == 0).mean() < 0.002
    assert (bw[1474:1480, 300:1000] == 0).mean() < 0.02
    text = bw[200:1400, 300:1000] == 0
    assert 0.03 < text.mean() < 0.15                    # the print stays
    assert (bw[page == 255] == 255).all()


def test_light_grey_panel_near_the_cut_keeps_its_solid_print():
    from hokusai_press.geometry.margin import SHADED_PAPER_MAX_FRAC, shaded_paper

    page = np.full((1600, 1200), 240, np.uint8)
    page[300:800, 200:1000] = 205                       # a printed screen, sharp edge
    assert shaded_paper(page, 200)[0] <= SHADED_PAPER_MAX_FRAC


def _table(shade_outside):
    h, w = 1400, 1100
    y = np.mgrid[0:h, 0:w][0].astype(np.float32)
    fall = 60 * np.clip((y - 600) / 600, 0, 1)
    page = np.full((h, w), 232, np.float32)
    region = np.s_[:, :] if shade_outside else np.s_[200:1200, 150:950]
    page[region] -= fall[region]
    page = np.clip(page, 0, 255).astype(np.uint8)
    page[200:1200:100, 150:950] = 90
    page[200:1200, 150:950:160] = 90
    return cv2.cvtColor(page, cv2.COLOR_GRAY2BGR), (150, 200, 950, 1200)


def test_shadow_across_a_table_is_taken_off_but_a_printed_shade_is_not():
    from hokusai_press.figure_tone import figure_has_tone, without_shadow

    page, box = _table(shade_outside=True)
    x0, y0, x1, y1 = box
    before = page.copy()
    assert figure_has_tone(page[y0:y1, x0:x1], 200)
    plain = without_shadow(page, box, 200)
    assert not figure_has_tone(plain, 200)
    assert plain[1150 - y0, 230 - x0, 0] > 215 and plain[1100 - y0, 230 - x0, 0] < 140
    assert (page == before).all()

    page, box = _table(shade_outside=False)
    assert without_shadow(page, box, 200) is None


def test_neighbouring_photo_is_no_shadow():
    from hokusai_press.figure_tone import without_shadow

    page, (x0, y0, x1, y1) = _table(shade_outside=False)
    page[y1 + 10:y1 + 150, x0:x1] = 190
    assert without_shadow(page, (x0, y0, x1, y1), 200, [(x0, y1 + 10, x1, y1 + 150)]) is None


def test_shade_reaching_past_the_box_is_no_shadow():
    from hokusai_press.figure_tone import without_shadow

    page, (x0, y0, x1, y1) = _table(shade_outside=False)
    page[:] = 245
    page[y0 - 10:y1 + 10, x0 - 10:x1 + 10] = 200         # the box is a little tight
    page[y0 + 100:y1:100, x0:x1] = 60
    assert without_shadow(page, (x0, y0, x1, y1), 200) is None


def _figure_boxes(page, regions):
    from hokusai_press import render
    from hokusai_press.model import Box, PageParams, Region, SourceRef

    p = PageParams(source=SourceRef(path="x", page_index=0),
                   regions=[Region(box=Box(*b), kind=k) for k, b in regions])
    photos = [(*map(float, b), None) for k, b in regions if k.value == "photo"]
    before = page.copy()
    found = render._figure_tone_boxes(page, p, np.float32([[1, 0, 0], [0, 1, 0]]), "auto", 200, photos)
    assert (page == before).all()                         # the page keeps its shadow
    return found


def test_table_in_shadow_is_drawn_without_it_also_when_listed_as_a_photo():
    from hokusai_press.figure_tone import posterize_figure
    from hokusai_press.model import RegionKind

    page, b = _table(shade_outside=True)
    page[1100:1104, 150:950] = 150                        # a faint rule, worth its gray
    for y in range(230, 1080, 100):
        cv2.putText(page, "8a#W 8a#W 8a#W", (200, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (140,) * 3, 5)
    both = [(RegionKind.PHOTO, b), (RegionKind.FIGURE, b)]
    found = _figure_boxes(page, both)
    assert [f[4] for f in found] == ["levels"]
    drawn = posterize_figure(found[0][4].crop)
    assert (drawn[960:990, 20:140] == 255).mean() > 0.99 and drawn[902, 50] < 200

    page, b = _table(shade_outside=False)                 # printed: photo and figure stay
    assert [(f[4], hasattr(f[4], "crop")) for f in _figure_boxes(page, both)] == [
        (None, False), ("levels", False)]


def test_photo_on_shadowed_paper_stays_as_it_is():
    from hokusai_press.model import RegionKind

    page, (x0, y0, x1, y1) = _table(shade_outside=True)
    grain = np.random.default_rng(0).integers(40, 200, (100, 80), np.uint8)
    page[y0:y1, x0:x1] = cv2.resize(grain, (x1 - x0, y1 - y0))[..., None]
    b = (x0, y0, x1, y1)
    found = _figure_boxes(page, [(RegionKind.PHOTO, b), (RegionKind.FIGURE, b)])
    assert [(f[4], hasattr(f[4], "crop")) for f in found] == [(None, False), ("levels", False)]


def test_shadow_is_followed_across_a_neighbouring_table():
    from hokusai_press.model import RegionKind

    page, (x0, y0, x1, y1) = _table(shade_outside=True)
    page[:, :x0] = page[:, x1:] = 255
    upper, lower = (x0, y0, x1, 1000), (x0, 1010, x1, y1)
    found = _figure_boxes(page, [(RegionKind.FIGURE, upper), (RegionKind.FIGURE, lower)])
    assert all(hasattr(f[4], "crop") for f in found)


def test_a_part_of_a_figure_given_a_tone_by_hand_is_drawn_over_its_levels():
    """img20261226_0006 p30: the pale halftone head of a table speckled in the
    figure's gray levels although it had been marked as gray by hand."""
    from hokusai_press import render
    from hokusai_press.model import Box, PageParams, Region, RegionKind, SourceRef

    page, b = _table(shade_outside=False)
    page[b[1]:b[1] + 80, b[0]:b[2]] = 170
    head = (float(b[0]), float(b[1]), float(b[2]), float(b[1] + 80), "gray")
    p = PageParams(source=SourceRef(path="x", page_index=0),
                   regions=[Region(box=Box(*b), kind=RegionKind.FIGURE)])
    found = render._figure_tone_boxes(page, p, np.float32([[1, 0, 0], [0, 1, 0]]), "auto", 200, [head])
    assert [f[4] for f in found] == ["levels", "gray"]

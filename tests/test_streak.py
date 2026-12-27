import cv2
import numpy as np

from hokusai_press.streak import _ranges, find_streaks, page_streaks, streak_warning


def _page(h=1500, w=1100, pad=31):
    """A white page of short text lines inside the scanner's white pad."""
    g = np.full((h, w), 246, np.uint8)
    for y in range(200, h - 200, 40):
        for x in range(150, w - 150, 30):
            cv2.rectangle(g, (x, y), (x + 20, y + 20), 30, 1)
    return g, pad


def _padded(g, pad):
    return cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def _streak(g, x, depth=55, width=6):
    """img20261121_0014 p274: ~8 px, 245 -> 186 at the core, the whole length."""
    g = g.astype(np.int16)
    g[:, x:x + width] -= depth
    return np.clip(g, 0, 255).astype(np.uint8)


def test_streak_the_full_length_of_the_scan_is_found():
    g, pad = _page()
    img = _padded(_streak(g, 1000), pad)   # in the margin, like 0014's at 94%
    found = find_streaks(img)
    assert len(found) == 1
    pos, width = found[0]
    assert abs(pos * img.shape[1] - (pad + 1003)) < 3 and width <= 8


def test_printed_rule_stopping_at_the_margins_is_no_streak():
    g, pad = _page()
    g[150:-150, 900:906] = 40                  # a rule in the type area only
    assert find_streaks(_padded(g, pad)) == []


def test_paper_edge_against_the_bed_is_no_streak():
    g, pad = _page()
    g[:, 950:] = 123                           # the gray bed beside the sheet
    assert find_streaks(_padded(g, pad)) == []


def test_clean_page_has_no_streak():
    g, pad = _page()
    assert find_streaks(_padded(g, pad)) == []


def test_streak_runs_along_the_feed_of_a_turned_page():
    g, pad = _page()
    img = cv2.rotate(_padded(_streak(g, 1000), pad), cv2.ROTATE_90_CLOCKWISE)
    assert page_streaks(img, rotate=0) == []          # across the feed: nothing
    assert len(page_streaks(img, rotate=90)) == 1     # turned page: along rows


def test_warning_lists_pages_compactly():
    assert _ranges([207, 209, 211, 213, 273]) == "p207-p213 every 2nd, p273"
    assert _ranges([1, 2, 3, 7, 9]) == "p1-p3, p7, p9"
    w = streak_warning({207: [(0.94, 8)], 209: [(0.94, 8)], 211: [(0.941, 7)], 5: []})
    assert w.startswith("scanner streak on 3 page(s): p208-p212 every 2nd")  # PDF pages
    assert "94%" in w
    assert streak_warning({1: [], 2: []}) is None


def test_full_bleed_printed_rule_is_no_streak():
    # img20261121_0007 p9: ornamental rules printed edge to edge; the ink
    # varies row to row, a sensor streak does not
    g, pad = _page()
    rng = np.random.default_rng(0)
    g[:, 900:906] = rng.integers(60, 140, size=(g.shape[0], 1))
    assert find_streaks(_padded(g, pad)) == []



def _broken_streak(g, x, depth=55, width=6, every=3):
    """A streak hidden on every `every`-th band by a picture (img20261217_0001
    p18): it stands out over only part of the length."""
    g = _streak(g, x, depth, width)
    for y in range(0, g.shape[0], 300 * every):
        g[y:y + 300, x - 40:x + width + 40] = 90          # a dark picture across it
    return g


def test_streak_found_on_some_pages_is_looked_for_on_every_page_of_that_side():
    from hokusai_press.streak import book_streaks
    g, pad = _page()
    strict = _padded(_streak(g, 1000), pad)
    broken = _padded(_broken_streak(g, 1000, every=3), pad)
    clean = _padded(g, pad)
    assert find_streaks(broken) == []                   # too broken for the strict test
    pages = [(1, strict), (3, strict), (5, strict), (7, broken), (0, clean), (2, clean)]
    found = book_streaks(pages)
    assert sorted(found) == [1, 3, 5, 7]
    (pos, width), = found[7]
    assert abs(pos * strict.shape[1] - (pad + 1003)) < 3 and width <= 8


def test_two_pages_are_not_enough_to_look_again():
    from hokusai_press.streak import book_streaks
    g, pad = _page()
    strict = _padded(_streak(g, 1000), pad)
    broken = _padded(_broken_streak(g, 1000, every=3), pad)
    assert sorted(book_streaks([(1, strict), (3, strict), (5, broken)])) == [1, 3]


def test_paint_out_fills_the_line_from_both_sides():
    from hokusai_press.streak import paint_out
    g, pad = _page()
    img = cv2.cvtColor(_padded(_streak(g, 1000), pad), cv2.COLOR_GRAY2BGR)
    (pos, width), = find_streaks(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    out = paint_out(img, [[pos, width]])
    x = pad + 1003
    assert img[100, x, 0] < 200 and out[100, x, 0] >= 240     # on paper: paper again
    assert np.array_equal(out[:, :x - 10], img[:, :x - 10])  # the rest is untouched
    assert find_streaks(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)) == []
    half = cv2.resize(img, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    assert paint_out(half, [[pos, width]], .5)[50, x // 2, 0] >= 240   # the OCR raster


def test_orient_paints_the_recorded_streaks_on_every_load():
    from hokusai_press.model import SourceRef
    from hokusai_press.source import orient
    g, pad = _page()
    img = _padded(_streak(g, 1000), pad)
    (pos, width), = find_streaks(img)
    ref = SourceRef(path="x.pdf", streaks=[[pos, width]], rotate=90)
    out = orient(img, ref)
    assert find_streaks(cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)) == []


def test_streaks_are_stored_only_when_found():
    from hokusai_press.model import Document, PageParams, SourceRef
    plain = Document("x.pdf", pages=[PageParams(source=SourceRef(path="x.pdf"))])
    assert '"streaks"' not in plain.to_json()
    doc = Document("x.pdf", pages=[PageParams(source=SourceRef(path="x.pdf", streaks=[[0.507, 6]]))])
    assert Document.from_json(doc.to_json()).pages[0].source.streaks == [[0.507, 6]]


def test_text_crossing_the_streak_keeps_its_shape():
    from hokusai_press.streak import paint_out
    g, pad = _page()
    g[300:340, 990:1030] = 30                          # a glyph the line runs through
    g[300:340, 1004:1006] = 246                        # with a white gap inside it
    img = _padded(_streak(g, 1000), pad)
    (pos, width), = find_streaks(_padded(_streak(_page()[0], 1000), pad))
    out = paint_out(img, [[pos, width]])
    y, x = 320 + pad, 1003 + pad
    assert out[y, x] <= 40                             # ink stays ink
    assert out[y, 1005 + pad] >= 230                   # the gap in it stays white


def test_ink_faded_by_the_streak_is_darkened_again():
    """img20261226_0010 even pages: the dust scatters light, so the line is
    darker than the paper but the strokes in it are paler than their own ink."""
    from hokusai_press.streak import paint_out
    g, pad = _page()
    for y in range(200, 1300, 40):                     # strokes across the line, all down the page
        g[y:y + 4, 960:1040] = 30
    faded = g.astype(np.float32)
    faded[:, 1000:1004] = 180 - (246 - faded[:, 1000:1004]) * 0.12   # 246 -> 180, 30 -> 154
    img = _padded(faded.astype(np.uint8), pad)
    x = 1000 + pad
    out = paint_out(img, [[(x + 2) / img.shape[1], 6]])
    assert out[202 + pad, x:x + 4].max() < 110         # the stroke runs through
    assert out[222 + pad, x:x + 4].min() >= 235        # and the paper is paper
    clean = _padded(g, pad)                            # ink of full strength is not touched
    assert np.abs(paint_out(clean, [[(x + 2) / img.shape[1], 6]]).astype(int) - clean).max() <= 8


def test_a_wide_band_is_found_squeezed_and_where_the_page_trim_moves_it():
    from hokusai_press.streak import book_streaks
    g, pad = _page(w=1500)
    g[:, 1000:] = 246                                       # a wide outer margin
    pages = []
    for k, x in enumerate((1100, 1108, 1116, 1124, 1130)):       # trimmed differently each page
        band = _streak(g, x, depth=18, width=32)            # img20261217_0004: ~32 px, 249 -> 235
        if k == 4:
            band[: band.shape[0] // 3, x - 40:x + 72] = 90  # a picture hides a third of it
        pages.append((2 * k + 1, _padded(band, pad)))
    pages.append((0, _padded(g, pad)))
    assert find_streaks(pages[0][1]) == []                 # too wide for the plain test
    found = book_streaks(pages)
    assert sorted(found) == [1, 3, 5, 7, 9]
    for i, (k, x) in zip((1, 3, 5, 7, 9), enumerate((1100, 1108, 1116, 1124, 1130))):
        (pos, width), = found[i]
        assert abs(pos * pages[k][1].shape[1] - (pad + x + 16)) <= 6 and 24 <= width <= 44

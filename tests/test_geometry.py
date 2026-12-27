import cv2
import numpy as np

from hokusai_press.geometry import deskew as deskew_mod
from hokusai_press.geometry.deskew import GOOD_CONFIDENCE, find_skew, is_confident
from hokusai_press.geometry.margin import (
    find_content_box, remove_edge_shadows, detect_shadow_bands, apply_shadow_bands,
    region_shadow_mask, remove_region_shadows,
)
from hokusai_press.model import Deskew, Region, RegionKind, Box


def _text_page(rotate_deg=0.0):
    img = np.full((800, 600, 3), 255, dtype=np.uint8)
    for y in range(120, 700, 44):              # horizontal "text lines"
        cv2.rectangle(img, (90, y), (510, y + 16), (0, 0, 0), -1)
    if abs(rotate_deg) > 1e-6:
        m = cv2.getRotationMatrix2D((300, 400), rotate_deg, 1.0)
        img = cv2.warpAffine(img, m, (600, 800), borderValue=(255, 255, 255))
    return img


def test_deskew_recovers_known_angle():
    skewed = _text_page(rotate_deg=2.0)  # CCW rotation by 2 deg
    sk = find_skew(skewed)
    # the correcting angle undoes the introduced rotation
    assert abs(sk.angle_deg + 2.0) < 0.5
    assert sk.confidence >= GOOD_CONFIDENCE
    assert is_confident(sk)


def _title_page(rotate_deg=0.0, title_chars=6, sub_chars=(5, 5)):
    """A sparse tategaki title page: one title column and a subtitle column
    broken in two by a gap, as on a half-title or chapter title."""
    img = np.full((1600, 1100, 3), 255, dtype=np.uint8)
    y = 300
    for _ in range(title_chars):
        cv2.rectangle(img, (560, y), (610, y + 50), (0, 0, 0), -1)
        y += 62
    y = 420
    for n in sub_chars:
        for _ in range(n):
            cv2.rectangle(img, (470, y), (504, y + 34), (0, 0, 0), -1)
            y += 44
        y += 70
    if abs(rotate_deg) > 1e-6:
        m = cv2.getRotationMatrix2D((550, 800), rotate_deg, 1.0)
        img = cv2.warpAffine(img, m, (1100, 1600), borderValue=(255, 255, 255))
    return img


def test_centerline_measures_a_sparse_title_page():
    for rot in (-1.5, 0.0, 2.0):
        cl = deskew_mod.centerline_skew(deskew_mod._binary(_title_page(rot)))
        assert abs(cl[0] + rot) < 0.15, (rot, cl)


def test_centerline_joins_a_column_broken_by_a_gap():
    angle, chars, lines, spread, span = deskew_mod.centerline_skew(
        deskew_mod._binary(_title_page(1.0)))
    assert lines == 2          # title + the whole subtitle, not its two pieces
    assert chars == 16


def test_centerline_reads_yokogaki_rows():
    page = np.ascontiguousarray(np.transpose(_title_page(0.0), (1, 0, 2)))
    m = cv2.getRotationMatrix2D((800, 550), 1.5, 1.0)
    page = cv2.warpAffine(page, m, (1600, 1100), borderValue=(255, 255, 255))
    cl = deskew_mod.centerline_skew(deskew_mod._binary(page))
    assert abs(cl[0] + 1.5) < 0.15, cl


def test_recheck_replaces_a_wrong_projection_angle():
    # 2910 p9: an upright title page turned -1.6 deg by a false projection peak
    b = deskew_mod._binary(_title_page(0.0))
    assert deskew_mod.recheck_skew(b, -1.6) == 0.0
    b = deskew_mod._binary(_title_page(2.0))
    assert abs(deskew_mod.recheck_skew(b, 0.6) + 2.0) < 0.15


def test_recheck_keeps_an_angle_the_centerline_does_not_contradict():
    b = deskew_mod._binary(_title_page(1.0))
    assert deskew_mod.recheck_skew(b, -1.4) == -1.4   # within 0.7 deg


def test_recheck_keeps_the_angle_when_the_centerline_is_too_short():
    b = deskew_mod._binary(_title_page(0.0, title_chars=3, sub_chars=(2,)))
    assert deskew_mod.recheck_skew(b, -1.6) == -1.6


def test_centerline_takes_the_whole_glyph_when_its_left_part_stands_apart():
    # 『道徳の評価で大切なこと』 p7: 価 (亻 apart from 西) and け near the foot
    # of upright title columns pulled their centres right
    page = np.full((1600, 1100, 3), 255, dtype=np.uint8)
    for x0 in (560, 440):
        y = 300
        for i in range(6):
            if i < 4:
                cv2.rectangle(page, (x0, y), (x0 + 60, y + 60), (0, 0, 0), -1)
            else:
                cv2.rectangle(page, (x0, y + 26), (x0 + 6, y + 60), (0, 0, 0), -1)
                cv2.rectangle(page, (x0 + 12, y), (x0 + 60, y + 60), (0, 0, 0), -1)
            y += 76
    cl = deskew_mod.centerline_skew(deskew_mod._binary(page))
    assert abs(cl[0]) < 0.15, cl


def test_deskew_leaves_a_blank_page_with_show_through_alone():
    rng = np.random.default_rng(0)
    page = np.full((1600, 1100, 3), 235, dtype=np.uint8)
    for y in range(300, 1300, 40):              # faint mirrored lines
        for x in range(150, 950, 30):
            cv2.rectangle(page, (x, y + x // 40), (x + 22, y + 22 + x // 40), (205, 205, 205), -1)
    page = np.clip(page.astype(int) + rng.integers(-6, 7, page.shape), 0, 255).astype(np.uint8)
    assert not deskew_mod._has_print(page)
    assert deskew_mod._has_print(_title_page(0.0))


def test_centerline_ignores_specks_along_the_scan_edge():
    # 第1巻 p18: dust along the top edge read as a row of tiny characters
    page = _title_page(0.0)
    for x in range(40, 1060, 12):
        cv2.rectangle(page, (x, 8 + x // 60), (x + 4, 12 + x // 60), (0, 0, 0), -1)
    b = deskew_mod._binary(page)
    assert deskew_mod.recheck_skew(b, 0.0) == 0.0


def test_centerline_does_not_join_characters_of_different_sizes():
    # 第13巻 p6: 『文部省』 in small type before 『学習指導書』 in large type, on
    # one baseline -- their centres are not on one line
    page = np.full((1100, 1600, 3), 255, dtype=np.uint8)
    x = 200
    for _ in range(4):
        cv2.rectangle(page, (x, 564), (x + 36, 600), (0, 0, 0), -1); x += 48
    x += 40
    for _ in range(5):
        cv2.rectangle(page, (x, 540), (x + 60, 600), (0, 0, 0), -1); x += 72
    b = deskew_mod._binary(page)
    assert deskew_mod.recheck_skew(b, 0.0) == 0.0


def _figure_page(figure_deg):
    """Yokogaki text rows above and below a ruled figure printed at its own
    angle, as on 第9巻 p259."""
    img = np.full((1600, 1100, 3), 255, dtype=np.uint8)
    for i, y in enumerate((150, 200, 250, 1350, 1400)):
        x = 120 + (i * 11) % 30
        while x < 960:
            cv2.rectangle(img, (x, y), (x + 24, y + 26), (0, 0, 0), -1)
            x += 31 + (x * 7) % 9
    fig = np.full((1600, 1100, 3), 255, dtype=np.uint8)
    cv2.rectangle(fig, (150, 400), (950, 1250), (0, 0, 0), 10)
    for y in range(430, 1250, 30):
        cv2.line(fig, (150, y), (950, y), (0, 0, 0), 8)
    m = cv2.getRotationMatrix2D((550, 825), figure_deg, 1.0)
    fig = cv2.warpAffine(fig, m, (1100, 1600), borderValue=(255, 255, 255))
    return np.minimum(img, fig)


def test_deskew_follows_the_text_not_a_figure_printed_askew():
    # the projection is confidently drawn to the figure's rules; the text wins
    sk = find_skew(_figure_page(2.0))
    assert sk.confidence >= GOOD_CONFIDENCE
    assert abs(sk.angle_deg) < 0.15


def test_deskew_straight_page_is_near_zero():
    sk = find_skew(_text_page(0.0))
    assert abs(sk.angle_deg) < 0.3


def test_blank_page_not_deskew_flagged():
    # A blank page has no skew to correct (angle 0); its dull projection yields
    # zero confidence, but since nothing is rotated it needs no deskew review --
    # blank leaves are handled by the blank / no-text mechanism, not here.
    blank = np.full((400, 300, 3), 255, dtype=np.uint8)
    sk = find_skew(blank)
    assert sk.confidence == 0.0
    assert sk.angle_deg == 0.0
    assert is_confident(sk)  # upright -> not flagged for deskew review


def test_figure_plus_text_is_confident():
    # the real-world false positive: a big solid figure on top half + text lines
    # on the bottom. The text peaks sharply at 0 deg, so the page must be trusted
    # even though the figure adds a flat baseline to the projection.
    img = np.full((800, 600, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (80, 40), (520, 380), (0, 0, 0), -1)   # figure block
    for y in range(430, 760, 36):                              # text lines below
        cv2.rectangle(img, (90, y), (510, y + 14), (0, 0, 0), -1)
    sk = find_skew(img)
    assert abs(sk.angle_deg) < 0.3
    assert is_confident(sk)            # was flagged low-confidence before the fix


def test_structureless_page_not_confident():
    # random speckle has no line structure -> deskew is unreliable -> flag it
    rng = np.random.default_rng(0)
    noise = np.where(rng.random((1000, 800, 1)) < 0.15, 0, 255).astype(np.uint8)
    noise = np.repeat(noise, 3, axis=2)
    sk = find_skew(noise)
    assert not is_confident(sk)


def test_content_box_excludes_border_noise():
    img = np.full((800, 600, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (100, 150), (500, 650), (0, 0, 0), 3)  # body frame
    img[0:800, 0:4] = 0   # left scan-edge streak (touches border -> ignored)
    mg = find_content_box(img, Deskew())
    assert mg.content.x0 >= 90
    assert mg.content.x1 <= 510
    assert mg.content.y0 >= 140
    assert mg.confidence > 0


def test_content_box_excludes_inset_binding_shadow():
    # a near-solid dark bar a few px INSIDE the right edge (binding/ADF shadow,
    # not touching the border) must not blow the content box out to full width.
    img = np.full((800, 600, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (100, 150), (480, 650), (0, 0, 0), 3)   # real body frame
    img[0:800, 585:590] = 0   # inset vertical shadow bar near the right edge
    mg = find_content_box(img, Deskew())
    assert mg.content.x1 <= 500          # shadow bar excluded, not at ~589
    assert mg.content.width < 600 * 0.85  # not full-bleed


def test_remove_edge_shadows_keeps_text_dots():
    # sparse text near the edge = many small components (kept); a solid bar = one
    # tall component (whitened). Gray image: 0 = ink, 255 = background.
    img = np.full((400, 300), 255, dtype=np.uint8)
    img[::3, 20:40] = 0           # sparse text dots near the left edge
    img[:, 290:294] = 0           # solid shadow bar at the right edge
    out = remove_edge_shadows(img)
    assert (out[::3, 20:40] == 0).any()     # text kept
    assert (out[:, 290:294] == 255).all()   # shadow removed


def _book_pages(n, with_left_bar=True, bar_x=8, running_head=False, jitter=True):
    """n synthetic yokogaki pages (HxW = 300x400). Optional fixed left shadow
    bar (outer band), optional recurring running head, body ink that wanders."""
    rng = np.random.default_rng(0)
    pages = []
    for i in range(n):
        g = np.full((300, 400), 255, dtype=np.uint8)
        bx = 60 + (rng.integers(-20, 20) if jitter else 0)   # body left edge wanders
        for y in range(40, 270, 18):                          # body text lines
            g[y:y+8, bx:bx+260] = 0
        if with_left_bar:
            g[:, bar_x:bar_x+3] = 40                          # fixed thin edge shadow
        if running_head:
            g[18:22, 70:330] = 0                              # wide line at constant y
        pages.append(g)
    return pages


def test_detect_shadow_bands_finds_consistent_edge_line():
    pages = _book_pages(12, with_left_bar=True, bar_x=8)
    bands = detect_shadow_bands(pages)
    vbands = [b for b in bands if b[0] == 0]
    assert vbands, "should detect the fixed left edge bar"
    # the band covers x=8 (=0.02 of W=400)
    assert any(lo <= 8/400 <= hi for _, lo, hi in vbands)
    # applying it whitens the bar but keeps body ink
    out = apply_shadow_bands(pages[0].copy(), bands)
    assert (out[:, 8:11] == 255).all()                # bar removed
    assert (out[:, 60:320] < 128).any()               # body text kept


def test_detect_shadow_bands_ignores_wandering_content():
    # no fixed edge bar; body ink wanders -> no consistent column -> no band
    pages = _book_pages(12, with_left_bar=False, jitter=True)
    bands = detect_shadow_bands(pages)
    assert [b for b in bands if b[0] == 0] == []


def test_detect_shadow_bands_ignores_running_head():
    # a recurring horizontal running head must NOT be detected (vertical-only),
    # else it (and the nombre) would be whitened
    pages = _book_pages(12, with_left_bar=False, running_head=True, jitter=True)
    bands = detect_shadow_bands(pages)
    assert bands == []


def test_detect_shadow_bands_needs_minimum_pages():
    pages = _book_pages(4, with_left_bar=True)
    assert detect_shadow_bands(pages) == []


def test_ink_threshold_book_valley_handles_showthrough():
    from hokusai_press.geometry.margin import ink_threshold, document_ink_valley
    # a normal inked page: clear dark text on white -> Otsu valley in the middle
    normal = np.full((200, 200), 255, dtype=np.uint8)
    normal[40:160, 40:160] = 30
    valley = document_ink_valley([normal] * 10)
    assert valley is not None
    # the same normal page keeps its own Otsu (not the floor)
    assert ink_threshold(normal, valley) == ink_threshold(normal, None)
    # a show-through page: only faint gray bleed, no real dark ink -> its own
    # Otsu shoots high; with the book valley it must fall back to the valley
    show = np.full((200, 200), 245, dtype=np.uint8)
    show[::4, ::4] = 205     # faint bleed pattern, nothing genuinely dark
    with_valley = ink_threshold(show, valley)
    # show-through Otsu is well above the book valley -> clamped to it
    assert with_valley <= valley + 1


def test_document_ink_valley_ignores_bilevel_pages():
    from hokusai_press.geometry.margin import document_ink_valley
    bilevel = np.full((200, 200), 255, dtype=np.uint8)
    bilevel[40:160, 40:160] = 0
    gray = np.full((200, 200), 240, dtype=np.uint8)
    gray[40:160, 40:160] = 40
    # all 1-bit: no meaningful valley (was 0, which broke strokes up)
    assert document_ink_valley([bilevel] * 10) is None
    # mixed: the 1-bit majority must not drag the valley to 0
    v = document_ink_valley([bilevel] * 8 + [gray] * 2)
    assert v is not None and v > 30


def test_flag_skew_outliers_flags_large_book_relative_outlier():
    from hokusai_press.geometry.deskew import flag_skew_outliers
    # a mostly-straight book (angles ~0) with two genuinely skewed pages
    ds = [Deskew(angle_deg=a, confidence=5.0) for a in
          ([0.0, 0.1, -0.1, 0.05, 0.0, 0.1, -0.05, 0.0, 0.1, -0.1] + [0.8, -0.9])]
    flags = flag_skew_outliers(ds)
    assert flags[-1] and flags[-2]              # the 0.8 / -0.9 pages flagged
    assert not any(flags[:10])                  # the straight bulk not flagged


def test_flag_skew_outliers_spares_consistent_small_skew():
    from hokusai_press.geometry.deskew import flag_skew_outliers
    # every page has a small ~0.3deg skew (consistent) -> none is an outlier,
    # and all are below the absolute-review floor anyway
    ds = [Deskew(angle_deg=0.3, confidence=1.0) for _ in range(12)]
    assert not any(flag_skew_outliers(ds))


def test_flag_skew_outliers_small_book_falls_back_to_confidence():
    from hokusai_press.geometry.deskew import flag_skew_outliers, GOOD_CONFIDENCE
    # < SKEW_MIN_PAGES -> per-page rule: a tilted low-confidence page is flagged
    ds = [Deskew(angle_deg=1.0, confidence=GOOD_CONFIDENCE - 0.5)]
    assert flag_skew_outliers(ds) == [True]
    ds2 = [Deskew(angle_deg=0.0, confidence=0.0)]   # upright -> not flagged
    assert flag_skew_outliers(ds2) == [False]


def _txt(x0, y0, x1, y1):
    return Region(kind=RegionKind.TEXT, box=Box(x0, y0, x1, y1))


def test_region_shadow_removed_outside_text_box():
    # A thin near-full-height dark line in the left margin (outside the text box)
    # is a binding/ADF shadow -> removed. The body text is kept.
    g = np.full((400, 300), 255, dtype=np.uint8)
    g[:, 8:10] = 30                       # thin tall shadow line at x=8 (margin)
    for y in range(40, 360, 20):          # body text lines, left edge at x=80
        g[y:y+8, 80:250] = 0
    regions = [_txt(80, 40, 250, 360)]
    out = remove_region_shadows(g, regions)
    assert (out[:, 8:10] == 255).all()    # shadow line removed
    assert (out[:, 80:250] < 128).any()   # body text kept


def test_region_shadow_does_not_touch_figure():
    # A figure that bleeds into the left margin must be protected: a dark line
    # inside the figure's box is NOT whitened, even though it is left of the text.
    g = np.full((400, 300), 255, dtype=np.uint8)
    g[50:350, 5:120] = 60                 # a figure block reaching the left edge
    for y in range(40, 360, 20):
        g[y:y+8, 150:260] = 0             # text to the right of the figure
    regions = [
        _txt(150, 40, 260, 360),
        Region(kind=RegionKind.PHOTO, box=Box(5, 50, 120, 350)),
    ]
    out = remove_region_shadows(g, regions)
    # the figure interior is untouched (not whitened to 255)
    assert (out[60:340, 10:110] < 255).any()


def test_region_shadow_keeps_margin_text():
    # Sparse marginal text (no >=25%-tall consecutive run) in the margin must NOT
    # be removed -- only a solid tall line qualifies as a shadow.
    g = np.full((400, 300), 255, dtype=np.uint8)
    for y in range(40, 360, 40):          # sparse dots in the left margin
        g[y:y+6, 12:20] = 0
    for y in range(40, 360, 20):
        g[y:y+8, 80:250] = 0
    regions = [_txt(80, 40, 250, 360)]
    out = remove_region_shadows(g, regions)
    assert (out[:, 12:20] < 128).any()    # sparse margin marks kept (not a line)


def test_region_shadow_keeps_glyph_crossing_tight_text_boundary():
    # A vertical glyph can extend beyond the OCR box. Looking only outside the
    # box turns that clipped-off sliver into a tall/thin false shadow. Its
    # connection to ink inside the box must protect the whole glyph, while a
    # separate real margin line is still removed.
    g = np.full((400, 300), 255, dtype=np.uint8)
    g[80:320, 235:260] = 0                # glyph crosses right OCR edge x=250
    g[40:360, 285:288] = 30               # disconnected right-margin shadow
    regions = [_txt(80, 40, 250, 360)]

    out = remove_region_shadows(g, regions)

    assert (out[80:320, 235:260] == 0).all()
    assert (out[40:360, 285:288] == 255).all()


def test_region_shadow_keeps_a_vertical_text_column_missed_by_ocr():
    gray = np.full((800, 500), 255, dtype=np.uint8)
    gray[120:220, 100:320] = 0
    gray[:, 5:8] = 20
    for y in range(290, 455, 22):
        gray[y:y + 15, 465:480] = 0
    out = remove_region_shadows(gray, [_txt(100, 120, 320, 220)])
    assert np.array_equal(out[:, 460:], gray[:, 460:])
    assert (out[:, 5:8] == 255).all()


def _page_with_body(h=2000, w=1400):
    """A page whose type fills x 400..1000, y 300..1700; returns (gray, text region)."""
    g = np.full((h, w), 240, dtype=np.uint8)
    for y in range(300, 1700, 60):
        for x in range(400, 1000, 50):
            g[y:y + 34, x:x + 34] = 20
    return g, _txt(400, 300, 1000, 1700)


def test_region_shadow_keeps_strokes_of_an_unread_running_head():
    # A running head the OCR missed starts left of the type. The left stroke of
    # its glyphs stands alone, tall and thin like a shadow, but on a line of type.
    g, body = _page_with_body()
    g[150:180, 200:204] = 20                       # the stroke
    g[152:180, 210:228] = 20                       # rest of the glyph
    for x in (240, 280, 320):
        g[150:180, x:x + 30] = 20
    g[100:1900, 30:33] = 60                        # a binding shadow
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out[140:190], np.where(np.arange(1400) < 45, out[140:190], g[140:190]))
    assert (out[100:1900, 30:33] == 255).all()


def test_region_shadow_keeps_the_outer_rules_of_a_table():
    # Outer rules stand outside the read cells: one meets a cross rule, one only
    # starts level with an inner rule.
    g, body = _page_with_body()
    g[400:900, 345:348] = 20                       # left rule ...
    g[400:403, 350:398] = 20                       # ... with its cross rule
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out, g)

    g, body = _page_with_body()
    g[200:1800, 1100:1103] = 20                    # rules between and beside columns
    g[200:1800, 345:348] = 20
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out, g)


def test_region_shadow_keeps_a_dashed_frame():
    g, body = _page_with_body()
    for y in range(400, 900, 14):
        g[y:y + 8, 300:302] = 20
    for x in range(300, 395, 14):
        g[400:402, x:x + 8] = 20
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out, g)


def test_region_shadow_keeps_a_lone_rule_beside_the_type():
    g, body = _page_with_body()
    g[500:900, 1030:1034] = 20                     # sideline of the last column
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out, g)


def test_region_shadow_removes_a_page_stack_line_that_fades_out():
    # The darkest part of a page-stack line may end inside the sheet and lie
    # nearer to the type than to the edge; its faint tail tells it from a rule.
    g, body = _page_with_body()
    g[:, 250:253] = 222
    g[600:1100, 250:253] = 60
    out = remove_region_shadows(g, [body])
    assert (out[600:1100, 250:253] == 255).all()


def test_region_shadow_removes_lines_of_a_page_stack_side_by_side():
    # Short pieces of neighbouring stack lines are not the glyphs of a line of type.
    g, body = _page_with_body()
    g[:, :60] = 205
    for k, x in enumerate((100, 118, 136, 154, 172)):
        g[:, x:x + 3] = 220
        g[500 + 9 * k:600 + 9 * k, x:x + 3] = 60
    out = remove_region_shadows(g, [body])
    assert (out[540:600, 100:175] >= 220).all()


def test_region_shadow_removes_streaks_in_a_gray_gutter():
    g, body = _page_with_body()
    g[:, :160] = 200                               # gutter shadow
    for y in range(500, 700, 40):
        for x in (50, 80, 110):
            g[y:y + 24, x:x + 3] = 60
    out = remove_region_shadows(g, [body])
    assert not (out[480:720, 40:120] == 60).any()


def test_region_shadow_keeps_the_rule_beside_a_folio_near_the_sheet_edge():
    g, body = _page_with_body()
    g[1890:1975, 380:383] = 20                     # 25 px above the sheet edge
    g[1915:1950, 330:345] = 20                     # the folio
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out, g)


def test_region_shadow_keeps_the_dark_stretch_of_a_pale_frame():
    # Only part of a worn or gray frame is dark enough to be a candidate.
    g, body = _page_with_body()
    g[250:1750, 360:362] = 205
    g[250:252, 360:1040] = 205                     # rounds the corner
    g[700:760, 360:362] = 60
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out, g)


def test_region_shadow_removes_the_outline_of_a_photographed_leaf():
    # The leaf's own edges meet at corners like a frame, but far from the type.
    g, body = _page_with_body()
    g[100:1900, 250:252] = 205
    g[100:102, 250:1200] = 205
    g[600:1100, 250:252] = 60
    out = remove_region_shadows(g, [body])
    assert (out[600:1100, 250:252] == 255).all()


def test_region_shadow_keeps_a_wide_frame_around_the_type():
    # As far out as a leaf's edge, but no longer than the type it surrounds.
    g, body = _page_with_body()
    g[260:1740, 250:252] = 205
    g[260:262, 250:1150] = 205
    g[600:1100, 250:252] = 60
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out, g)


def test_region_shadow_keeps_a_dashed_rule_without_corners():
    g, body = _page_with_body()
    for y in range(500, 900, 30):
        g[y:y + 18, 300:302] = 20
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out, g)


def test_region_shadow_keeps_print_of_a_bilevel_scan():
    g, body = _page_with_body()
    g = np.where(g < 128, 0, 255).astype(np.uint8)
    g[150:180, 200:204] = 0                        # a stroke of a running head
    g[152:180, 210:228] = 0
    for x in (240, 280, 320):
        g[150:180, x:x + 30] = 0
    for k, y in enumerate(range(900, 1000, 7)):    # a screened ornament
        g[y:y + 2, 200 + 3 * (k % 2):300:7] = 0
    g[:, 40:43] = 0                                # a shadow line
    out = remove_region_shadows(g, [body])
    assert np.array_equal(out[:, 60:], g[:, 60:])
    assert (out[:, 40:43] == 255).all()


def test_fragmented_edge_cleanup_keeps_print_in_the_same_columns():
    gray = np.full((1000, 600), 255, dtype=np.uint8)
    gray[100:118, 563:581] = 0  # end of a text line
    gray[900:918, 566:578] = 0  # printed folio
    for y in range(130, 800, 30):
        gray[y:y + 12, 12:14] = 0  # stationary scanner streak
    out = remove_edge_shadows(gray)
    assert np.array_equal(out[:, 550:], gray[:, 550:])
    assert (out[:, 12:14] == 255).all()


def test_fragmented_edge_cleanup_keeps_a_short_vertical_text_column():
    gray = np.full((1000, 600), 255, dtype=np.uint8)
    for y in range(200, 400, 22):
        gray[y:y + 15, 562:579] = 0
    assert np.array_equal(remove_edge_shadows(gray), gray)


def test_content_box_keeps_a_row_of_small_glyphs_in_the_outer_margin():
    from hokusai_press.geometry.margin import content_ink_box

    gray = np.full((1000, 600), 255, dtype=np.uint8)
    gray[200:440, 130:470] = 0
    gray[7:15, 75:82] = 0  # isolated edge speck
    for x in range(275, 405, 13):
        gray[18:26, x:x + 7] = 0
    content = content_ink_box(gray, Deskew())
    assert content.y0 == 18
    assert content.x0 == 130


def test_compute_margin_keeps_text_no_region_covers():
    from hokusai_press.pipeline import compute_margin

    img = np.full((2000, 1400, 3), 255, np.uint8)
    cv2.rectangle(img, (300, 200), (700, 600), (60, 60, 60), -1)   # the detected picture
    for k in range(8):                                             # undetected title
        x = 300 + k * 60
        cv2.rectangle(img, (x, 900), (x + 45, 950), (140, 140, 140), -1)
    regions = [Region(kind=RegionKind.PHOTO, box=Box(300, 200, 700, 600))]
    _, mg = compute_margin(img, Deskew(0.0, 1.0), regions)
    assert mg.content.y1 >= 950
    assert mg.content.x1 >= 300 + 7 * 60 + 45 - 2


def test_content_ink_box_keeps_print_and_drops_scan_garbage():
    import cv2
    import numpy as np

    from hokusai_press.geometry.margin import content_ink_box
    from hokusai_press.model import Box, Deskew, Region, RegionKind

    img = np.full((2200, 1400, 3), 255, np.uint8)
    cv2.rectangle(img, (300, 300), (1100, 1800), (0, 0, 0), 3)      # body
    regions = [Region(kind=RegionKind.TEXT, box=Box(300, 300, 1100, 1800))]
    cv2.rectangle(img, (1150, 2000), (1210, 2060), (0, 0, 0), -1)   # page number on a black tab
    cv2.rectangle(img, (0, 500), (25, 700), (40, 40, 40), -1)       # scan surround at the edge
    cv2.circle(img, (700, 2160), 3, (0, 0, 0), -1)                  # dust in the outer band
    cv2.circle(img, (200, 1000), 4, (0, 0, 0), -1)                  # an isolated dot
    box = content_ink_box(img, Deskew(), regions)
    assert box.x1 >= 1210 and box.y1 >= 2060        # tab kept
    assert box.x0 >= 290                            # surround and dot dropped
    assert box.y1 < 2150                            # dust dropped


def test_edge_shadow_rule_spares_print_away_from_the_edge():
    import cv2
    import numpy as np

    from hokusai_press.geometry.margin import remove_edge_shadows

    img = np.full((2200, 1400), 255, np.uint8)
    cv2.rectangle(img, (5, 100), (25, 2100), 60, -1)       # shadow hugging the left edge
    cv2.rectangle(img, (150, 220), (1250, 228), 0, -1)     # rule under the running head (10% in)
    cv2.rectangle(img, (150, 250), (1250, 330), 0, -1)     # a black heading band
    out = remove_edge_shadows(img)
    assert out[1000, 15] == 255                             # shadow removed
    assert out[224, 700] == 0 and out[300, 700] == 0        # print kept


def test_content_ink_box_ignores_ocr_region_off_the_paper_or_over_no_ink():
    import cv2
    import numpy as np

    from hokusai_press.geometry.margin import content_ink_box
    from hokusai_press.model import Box, Deskew, Region, RegionKind

    # img20261121_0011 p30: a blank page where OCR reported a "0" line far
    # wider than the page; the crop then ran off the paper
    blank = np.full((2209, 1415, 3), 255, np.uint8)
    ghost = [Region(kind=RegionKind.TEXT, box=Box(262, 2136, 2021, 2160))]
    assert content_ink_box(blank, Deskew(), ghost) is None

    img = blank.copy()
    cv2.rectangle(img, (300, 300), (1100, 1800), (0, 0, 0), 3)
    regions = [Region(kind=RegionKind.TEXT, box=Box(300, 300, 1500, 1800))] + ghost
    box = content_ink_box(img, Deskew(), regions)
    assert box.x1 <= 1415 and box.y1 <= 1805       # clipped, ghost dropped


def _askew_sheet_on_bed(angle, fold=0.4, ncols=2, h=1200, w=840):
    """A sheet laid askew on the gray scanner bed with a folded-back corner,
    saved with the scanner's pure-white pad: img20261121_0010 p243 (a short
    closing paragraph, the bottom-right corner folded)."""
    img = np.full((h, w, 3), 250, np.uint8)
    for k in range(ncols):                       # tategaki columns of glyphs
        x = int(w * 0.8) - 26 * k
        for y in range(int(h * 0.25), int(h * 0.85), 18):
            cv2.rectangle(img, (x, y), (x + 11, y + 11), (0, 0, 0), 1)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, m, (w, h), borderValue=(123, 123, 123))
    fold_pts = np.array([[w, int(h * (1 - fold))], [w, h], [int(w * (1 - fold)), h]], np.int32)
    cv2.fillPoly(img, [fold_pts], (123, 123, 123))
    return cv2.copyMakeBorder(img, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def test_deskew_sheet_askew_on_scanner_bed_inside_white_pad():
    # The pad's edge against the bed is exactly axis-aligned and, with little
    # text on the page, used to outvote it: deskew returned 0 deg.
    sk = find_skew(_askew_sheet_on_bed(6.0))
    assert abs(sk.angle_deg + 6.0) < 0.3


def test_scanner_bed_mask_covers_bed_and_pad_only():
    from hokusai_press.source import scanner_bed_mask
    img = cv2.cvtColor(_askew_sheet_on_bed(6.0, fold=0.25), cv2.COLOR_BGR2GRAY)
    m = scanner_bed_mask(img)
    assert m is not None
    assert m[:16].all() and m[:, :16].all()                    # the pad
    assert m[img == 123].mean() > 0.95                          # the bed
    assert m[img == 250].mean() < 0.01 and m[img < 60].mean() < 0.01   # sheet, print
    #                                    (only blurred pixels along the sheet's edge)
    plain = np.full((600, 400), 250, np.uint8)                  # no bed: untouched
    cv2.rectangle(plain, (100, 100), (300, 120), 0, -1)
    assert scanner_bed_mask(cv2.copyMakeBorder(plain, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)) is None
    digital = np.full((2000, 1400), 255, np.uint8)              # flat white margin around
    digital[200:600, 300:700] = 123                             # flat gray print: no pad, no bed
    assert scanner_bed_mask(digital) is None


def test_deskew_thin_strip_does_not_crash():
    """C8: 1x2000 or 2000x1 image must not produce 0-sized cv2.resize target."""
    for shape in ((2000, 1, 3), (1, 2000, 3)):
        strip = np.full(shape, 255, np.uint8)
        sk = find_skew(strip)
        assert sk.angle_deg == 0.0


def test_npu_pipelined_propagates_producer_and_consumer_errors(monkeypatch):
    """C8: _analyze_pages_npu_pipelined must never hang when either _prep_page
    (producer) or _finish_page (consumer) raises."""
    import pytest
    import hokusai_press.pipeline as pipeline_mod

    # 1. Producer error
    def bad_prep(_args):
        raise ValueError("prep boom")

    monkeypatch.setattr(pipeline_mod, "_prep_page", bad_prep)
    with pytest.raises(ValueError, match="prep boom"):
        pipeline_mod._analyze_pages_npu_pipelined([1, 2, 3])

    # 2. Consumer error with >maxsize items so producer could block on queue.put
    monkeypatch.setattr(pipeline_mod, "_prep_page", lambda args: (None, None))

    def bad_finish(_args, _sk, _ocr_up):
        raise RuntimeError("finish boom")

    monkeypatch.setattr(pipeline_mod, "_finish_page", bad_finish)
    with pytest.raises(RuntimeError, match="finish boom"):
        pipeline_mod._analyze_pages_npu_pipelined([1, 2, 3, 4, 5])


def test_gray_band_glyphs_inside_bleeding_photo_survive_protection():
    from hokusai_press.geometry.margin import _protected_box
    from hokusai_press.model import Box, Deskew, PageParams, Region, RegionKind, SourceRef
    from hokusai_press.pipeline import compute_margin

    image = np.full((500, 400, 3), 255, np.uint8)
    image[50:120, :150] = 145
    for x in (16, 38, 60):
        cv2.rectangle(image, (x, 73), (x + 14, 91), (40, 40, 40), 2)
    regions = [Region(RegionKind.PHOTO, Box(0, 50, 150, 120)),
               Region(RegionKind.TEXT, Box(100, 160, 350, 400))]
    _, margin = compute_margin(image, Deskew(), regions, 150)
    page = PageParams(SourceRef("synthetic"), dpi=150, regions=regions, margin=margin)
    protected = _protected_box(page, page.dpi)
    assert 0 < protected.x0 <= 15
    assert 50 < protected.y0 <= 72
    assert margin.glyph_box.x1 >= 76
    assert margin.glyph_box.y1 >= 93
    assert protected.x1 == 350

def test_reversed_digit_pairs_with_dark_letter_below_tab():
    from hokusai_press.geometry.margin import glyph_components

    image = np.full((250, 240), 255, np.uint8)
    image[30:80, 145:] = 164
    cv2.putText(image, "1", (172, 73), cv2.FONT_HERSHEY_SIMPLEX, 1, 250, 2)
    cv2.putText(image, "A", (171, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 40, 2)
    glyphs = glyph_components(image, Deskew(), 150)
    assert any(170 < b.x0 < 185 and b.y0 < 60 and b.y1 > 70 for b in glyphs)
    assert any(165 < b.x0 < 180 and b.y0 > 75 and b.y1 >= 98 for b in glyphs)
    assert all(b.x1 < 205 for b in glyphs)


def test_solid_square_ornament_band_above_running_head_is_protected():
    from hokusai_press.geometry.margin import _protected_box
    from hokusai_press.model import Box, Deskew, PageParams, Region, RegionKind, SourceRef
    from hokusai_press.pipeline import compute_margin

    # 150 dpi synthetic page (~5.9 px/mm): running head text + solid square band above it,
    # plus an isolated large square elsewhere that must NOT be protected.
    image = np.full((400, 400, 3), 255, np.uint8)
    # Ornament band of solid filled squares at y=30..44 (height 14 px, ~2.4 mm)
    for x in (30, 56, 82, 108):
        cv2.rectangle(image, (x, 30), (x + 13, 43), (20, 20, 20), -1)
    # Running head characters below at y=60..80
    # Scale 0.9: OpenCV 5 Hershey glyphs render smaller than 4.x, and at 0.7
    # the blackhat response bridges the letters into one wide component.
    cv2.putText(image, "CH4", (35, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    # Isolated large solid square far from text (y=250..310, x=280..340)
    cv2.rectangle(image, (280, 250), (340, 310), (20, 20, 20), -1)

    regions = [Region(RegionKind.TEXT, Box(35, 58, 120, 82)),
               Region(RegionKind.TEXT, Box(60, 120, 260, 240))]
    _, margin = compute_margin(image, Deskew(), regions, 150)
    page = PageParams(SourceRef("synthetic"), dpi=150, regions=regions, margin=margin)
    protected = _protected_box(page, page.dpi)

    assert margin.glyph_box is not None
    assert margin.glyph_box.y0 <= 31
    assert margin.glyph_box.x0 <= 31
    assert protected.y0 <= 31
    assert protected.x0 <= 31
    # Isolated large square must not expand glyph_box or protected_box
    assert margin.glyph_box.x1 < 270
    assert margin.glyph_box.y1 < 240
    assert protected.x1 == 260
    assert protected.y1 == 240


def _tint_strip(g, x0, x1, y0, y1, rng):
    """A screen tint: gray field with dark dots on a 6 px grid, as scanned."""
    g[y0:y1, x0:x1] = 228
    noise = rng.integers(-12, 13, size=(y1 - y0, x1 - x0))
    g[y0:y1, x0:x1] = np.clip(g[y0:y1, x0:x1] + noise, 0, 255)
    for y in range(y0, y1 - 2, 6):
        for x in range(x0, x1 - 2, 6):
            g[y:y + 3, x:x + 2] = 120


def test_region_shadow_spares_screen_tint_in_margin():
    # The dots of a tint strip in the margin chain up under the gap-bridging
    # dilation into tall thin "lines"; whitening them cut white blocks out of
    # shaded bands. A real shadow line on blank paper is still removed.
    rng = np.random.default_rng(1)
    g = np.full((600, 500), 255, dtype=np.uint8)
    for y in range(60, 540, 20):
        g[y:y + 8, 150:400] = 0
    _tint_strip(g, 0, 110, 40, 560, rng)            # left: tint to the paper edge
    g[:, 470:472] = 30                              # right: binding shadow line
    out = remove_region_shadows(g, [_txt(150, 60, 400, 540)])
    assert np.count_nonzero((out[40:560, 0:110] == 255) & (g[40:560, 0:110] < 200)) == 0
    assert (out[:, 470:472] == 255).all()


def _page_with_text_block():
    gray = np.full((2000, 1400), 255, dtype=np.uint8)
    for y in range(300, 1700, 40):          # rows of glyphs, x 300..1100
        for x in range(300, 1100, 40):
            gray[y:y + 28, x:x + 28] = 0
    return gray


def test_content_box_keeps_a_few_thin_marks_near_the_edge():
    from hokusai_press.geometry.margin import content_ink_box

    gray = _page_with_text_block()
    for y in (900, 1000):                   # two short rules: not a line
        gray[y:y + 40, 48:54] = 0
    content = content_ink_box(gray, Deskew())
    assert content.x0 == 48


def test_content_box_ignores_a_figure_region_that_is_the_scan_edge():
    from hokusai_press.geometry.margin import content_ink_box

    gray = _page_with_text_block()
    gray[100:1900, 20:24] = 0                     # thin edge line under the region
    strip = Region(RegionKind.FIGURE, Box(8.0, 83.0, 57.0, 1853.0))
    content = content_ink_box(gray, Deskew(), [strip])
    assert content.x0 == 300
    picture = Region(RegionKind.FIGURE, Box(320.0, 400.0, 700.0, 800.0))
    assert content_ink_box(gray, Deskew(), [strip, picture]).x0 == 300


def test_content_box_drops_a_dark_band_down_the_outer_edge_and_its_debris():
    from hokusai_press.geometry.margin import content_ink_box

    gray = _page_with_text_block()
    gray[420:1840, 10:60] = 0                     # the page stack seen edge-on
    gray[90:420:3, 31:61] = 0                     # a sparse piece above it
    assert content_ink_box(gray, Deskew()).x0 == 300


def test_content_box_keeps_a_table_row_below_a_ruled_line_in_the_band():
    from hokusai_press.geometry.margin import content_ink_box

    gray = _page_with_text_block()
    gray[1890:1900, 0:1400] = 0                   # table rule across the page
    for x in range(300, 1100, 40):
        gray[1920:1950, x:x + 20] = 0             # the row under it
    assert content_ink_box(gray, Deskew()).y1 == 1950

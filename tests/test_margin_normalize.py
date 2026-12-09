import pytest

from hokusai_press.geometry.margin import normalize_margins, normalize_margins_pass1
from hokusai_press.model import Box, Deskew, Margin, PageParams, Region, RegionKind, SourceRef


def _page(idx, content, dpi=600, nombre=None):
    return PageParams(
        source=SourceRef(path="b.pdf", page_index=idx),
        dpi=dpi,
        deskew=Deskew(),
        margin=Margin(content=content, confidence=0.8, nombre_box=nombre),
    )


def _numbered_page(idx, content, page_w, page_h, nombre, dpi=600):
    """A page with page_w/page_h set -- only pages with this populated (real
    analyze_document output, not the bare _page() fixture above) feed the
    robust per-side margin statistic in normalize_margins."""
    p = _page(idx, content, dpi=dpi, nombre=nombre)
    p.margin.page_w, p.margin.page_h = page_w, page_h
    return p


def _outer_folio_pages(layout="outer"):
    pages = []
    for i in range(20):
        left = i % 2 == 1
        x0 = 580 if left else 120
        notes = Box(275, 150, 560, 750) if left else Box(1240, 150, 1525, 750)
        content = Box(min(x0, notes.x0), 150, max(x0 + 1100, notes.x1), 2200)
        cx = 280 if left else 1520
        if layout == "near" or (layout == "one_side" and left):
            cx = x0 - 40 if left else x0 + 1140
        elif layout == "center":
            cx = 900
        elif layout == "roomy":
            # outside the body (15 mm), but a centred body still leaves the
            # folio ~19 mm from the fore edge: no exception needed
            cx = x0 - 150 if left else x0 + 1250
        folio = Box(cx - 10, 2330, cx + 10, 2350) if i < 18 else None
        p = _numbered_page(i, content, 1800, 2500, folio, dpi=254)
        p.margin.nombre_source = ("geom" if layout == "geom" else "folio") if folio else None
        p.regions = [
            Region(RegionKind.TEXT, Box(x0, y, x0 + 1100, y + 30))
            for y in (250, 450, 650, 1700, 2170)
        ]
        if layout == "vertical":
            p.regions = [
                Region(RegionKind.TEXT, Box(x, 250, x + 30, 2200))
                for x in range(x0, x0 + 1100, 200)
            ]
        pages.append(p)
    return pages


def test_outer_folio_frame_centres_facing_pages_even_without_detected_folios():
    pages = _outer_folio_pages()
    pass1 = normalize_margins_pass1(pages)
    assert pass1["outer_frame_ids"] == {id(p) for p in pages}
    for i, p in enumerate(pages):
        assert p.margin.crop.x0 == pytest.approx(-75 if i % 2 == 0 else 75)
        assert p.margin.crop.width == pytest.approx(1800)

    normalize_margins(pages)
    for i, p in enumerate(pages):
        crop = p.margin.crop
        # Without regions for the marginal notes, the unified virtual type area
        # sees only the body (S = 23mm > 8mm) and preserves the original mirror
        # margins (270px fore-edge clearance) instead of centering to 195px.
        clearance = 270 - crop.x0 if i % 2 else crop.x1 - 1530
        assert clearance == pytest.approx(270)
        assert crop.x0 <= p.margin.content.x0 < p.margin.content.x1 <= crop.x1


@pytest.mark.parametrize("layout", ["near", "one_side", "center", "roomy", "geom", "vertical", "few"])
def test_outer_folio_frame_leaves_other_layouts_on_body_registration(layout):
    pages = _outer_folio_pages(layout)
    if layout == "few":
        for p in pages[10:]:
            p.margin.nombre_box = None
    baseline = _outer_folio_pages(layout)
    for p in baseline:
        p.margin.nombre_box = None
    assert not normalize_margins_pass1(pages)["outer_frame_ids"]
    normalize_margins_pass1(baseline)
    assert [p.margin.crop for p in pages] == [p.margin.crop for p in baseline]


def test_uniform_size_for_the_bulk_outlier_gets_own_size_no_clip():
    # The bulk of pages share ONE uniform size (an ADF book has one page size).
    # The uniform size is the P97.5 of content extents, so a single large
    # outlier page does NOT inflate every other page's crop; instead the
    # outlier gets its own (content+margin) crop and is never clipped.
    bulk = [
        _page(0, Box(100, 120, 480, 700)),   # ~380 x 580
        _page(1, Box(140, 110, 520, 690)),
        _page(2, Box(90, 130, 470, 710)),
        _page(3, Box(150, 100, 530, 680)),
        _page(5, Box(110, 120, 490, 700)),
        _page(7, Box(120, 110, 500, 690)),
    ]
    outlier = _page(9, Box(60, 80, 700, 1100))   # much larger than the bulk
    pages = bulk + [outlier]
    normalize_margins(pages, output_margin_mm=5.0)

    # the bulk pages all share one size
    w0 = bulk[0].margin.crop.width
    h0 = bulk[0].margin.crop.height
    for p in bulk:
        assert abs(p.margin.crop.width - w0) < 1e-6
        assert abs(p.margin.crop.height - h0) < 1e-6

    # the outlier is NOT clipped and is larger than the uniform size
    assert outlier.margin.crop.width > w0
    assert outlier.margin.crop.height > h0

    # no page's content is clipped by its crop
    for p in pages:
        crop, c = p.margin.crop, p.margin.content
        assert crop.x0 <= c.x0 + 1e-6 and crop.x1 >= c.x1 - 1e-6
        assert crop.y0 <= c.y0 + 1e-6 and crop.y1 >= c.y1 - 1e-6


def test_bad_nombre_does_not_clip_content():
    # a wildly wrong nombre (far below the content) must NOT shift the crop off
    # the content -- the no-clip clamp keeps the whole body inside the crop.
    pages = [
        _page(0, Box(100, 100, 500, 900), nombre=Box(280, 60, 300, 80)),
        _page(2, Box(100, 100, 500, 900), nombre=Box(280, 1500, 300, 1520)),
    ]
    normalize_margins(pages, output_margin_mm=5.0)
    for p in pages:
        crop, c = p.margin.crop, p.margin.content
        assert crop.x0 <= c.x0 + 1e-6 and crop.x1 >= c.x1 - 1e-6
        assert crop.y0 <= c.y0 + 1e-6 and crop.y1 >= c.y1 - 1e-6


def test_confident_nombre_anchored_else_fallback_all_keep_margin():
    margin_px = 5.0 / 25.4 * 600

    def conf(idx, content, nombre):
        p = _page(idx, content, dpi=600, nombre=nombre)
        p.page_number = 10 + idx           # mark as confidently numbered
        return p

    # two confident recto pages: nombre sits the same distance below content top
    pages = [
        conf(0, Box(200, 300, 600, 900), Box(380, 930, 420, 960)),
        conf(2, Box(200, 350, 600, 950), Box(380, 980, 420, 1010)),
        _page(4, Box(150, 200, 650, 1150)),   # tallest, low-confidence (no number)
    ]
    normalize_margins(pages, output_margin_mm=5.0)

    for p in pages:                           # >= margin on every side, always
        crop, c = p.margin.crop, p.margin.content
        assert c.x0 - crop.x0 >= margin_px - 1e-6
        assert crop.x1 - c.x1 >= margin_px - 1e-6
        assert c.y0 - crop.y0 >= margin_px - 1e-6
        assert crop.y1 - c.y1 >= margin_px - 1e-6

    # confident pages: the nombre lands at a consistent offset from the crop top
    o0 = pages[0].margin.nombre_box.y0 - pages[0].margin.crop.y0
    o1 = pages[1].margin.nombre_box.y0 - pages[1].margin.crop.y0
    assert abs(o0 - o1) < 1.0


def test_confident_nombre_anchored_horizontally_too():
    # Two confident recto pages whose content boxes differ slightly in WIDTH
    # (real-corpus-scale variation -- a few percent, not a redesigned book)
    # but whose nombre sits the same distance in from the content's left
    # edge. The nombre must land at a near-consistent horizontal offset
    # (small residual jitter is fine; it must NOT systematically drag every
    # page's content off-center the way pure content-edge anchoring did).
    def conf(idx, content, nombre):
        p = _page(idx, content, dpi=600, nombre=nombre)
        p.page_number = 10 + idx
        return p

    pages = [
        conf(0, Box(200, 300, 600, 900), Box(220, 930, 260, 960)),
        conf(2, Box(200, 300, 615, 900), Box(220, 930, 260, 960)),
    ]
    normalize_margins(pages, output_margin_mm=5.0)

    x0 = pages[0].margin.nombre_box.x0 - pages[0].margin.crop.x0
    x1 = pages[1].margin.nombre_box.x0 - pages[1].margin.crop.x0
    assert abs(x0 - x1) < 8.0


def test_nombre_vertical_anchor_is_shared_across_parity():
    # Real corpus finding: nombre.y0 in the RAW scan is ~identical for odd
    # and even pages (a real book prints the nombre at the same height on
    # recto and verso) -- only the horizontal side differs by parity. An
    # earlier version computed the vertical anchor PER PARITY (by analogy
    # with the horizontal one), which let the two parities' centered
    # baselines drift apart and reintroduced an ~80px recto/verso height
    # mismatch that doesn't exist in the source. The vertical anchor must
    # be shared across both parities.
    def conf(idx, content, nombre):
        p = _page(idx, content, dpi=600, nombre=nombre)
        p.page_number = 10 + idx
        return p

    pages = [
        conf(0, Box(200, 300, 600, 900), Box(220, 930, 260, 960)),
        conf(1, Box(250, 280, 650, 920), Box(610, 930, 650, 960)),
        conf(2, Box(200, 300, 600, 900), Box(220, 930, 260, 960)),
        conf(3, Box(250, 280, 650, 920), Box(610, 930, 650, 960)),
    ]
    normalize_margins(pages, output_margin_mm=5.0)

    y0_even = pages[0].margin.nombre_box.y0 - pages[0].margin.crop.y0
    y0_odd = pages[1].margin.nombre_box.y0 - pages[1].margin.crop.y0
    assert abs(y0_even - y0_odd) < 1.0


def test_margin_at_least_output_margin_on_all_sides():
    # the crop must sit >= output margin outside the content on every side
    # (never touching it) -- deterministic centered placement (both axes).
    dpi = 600
    margin_px = 5.0 / 25.4 * dpi
    pages = [
        _page(0, Box(200, 200, 600, 1000), dpi=dpi),
        _page(1, Box(180, 220, 560, 980), dpi=dpi),   # smaller content
    ]
    normalize_margins(pages, output_margin_mm=5.0)
    for p in pages:
        crop, c = p.margin.crop, p.margin.content
        assert c.x0 - crop.x0 >= margin_px - 1e-6      # left
        assert crop.x1 - c.x1 >= margin_px - 1e-6      # right
        assert c.y0 - crop.y0 >= margin_px - 1e-6      # top
        assert crop.y1 - c.y1 >= margin_px - 1e-6      # bottom
    # each page centered on its own content (the real per-page invariant;
    # uniform-vs-outlier sizing is covered by the dedicated test above)
    for p in pages:
        crop, c = p.margin.crop, p.margin.content
        left_margin = c.x0 - crop.x0
        right_margin = crop.x1 - c.x1
        top_margin = c.y0 - crop.y0
        bottom_margin = crop.y1 - c.y1
        assert abs(left_margin - right_margin) < 1.0   # centered horizontally
        assert abs(top_margin - bottom_margin) < 1.0    # centered vertically


def test_mixed_dpi_yields_equal_physical_size():
    # same physical content (2 inch wide) at different dpi -> equal output inches
    pages = [
        _page(0, Box(0, 0, 1200, 1800), dpi=600),  # 2.0 x 3.0 inch
        _page(2, Box(0, 0, 600, 900), dpi=300),    # 2.0 x 3.0 inch
    ]
    normalize_margins(pages, output_margin_mm=5.0)
    in0 = pages[0].margin.crop.width / 600
    in1 = pages[1].margin.crop.width / 300
    assert abs(in0 - in1) < 1e-6


def test_body_centered_symmetric_left_right_via_nombre():
    # No 柱 (no regions) so body box == content box. recto fore-edge = right
    # (nombre at x~665), verso fore-edge = left (nombre at x~335). The body
    # must end up horizontally CENTERED -- left margin == right margin on
    # every page -- with one uniform crop width, regardless of the raw
    # binding-side asymmetry (recto left gap 100 vs right 300, etc.).
    pages = [
        _numbered_page(0, Box(100, 250, 700, 1300), 1000, 1400,
                       Box(650, 1305, 680, 1325)),
        _numbered_page(1, Box(300, 250, 900, 1300), 1000, 1400,
                       Box(320, 1305, 350, 1325)),
        _numbered_page(2, Box(100, 250, 700, 1300), 1000, 1400,
                       Box(650, 1305, 680, 1325)),
        _numbered_page(3, Box(300, 250, 900, 1300), 1000, 1400,
                       Box(320, 1305, 350, 1325)),
    ]
    normalize_margins(pages, output_margin_mm=5.0)

    # crop width = body_w(600) + 2*side_margin, side_margin = mean of the L/R
    # body margins ((100+300)/2 = 200) -> 600 + 400 = 1000.
    for p in pages:
        assert abs(p.margin.crop.width - 1000.0) < 1.0
    widths = {round(p.margin.crop.width, 1) for p in pages}
    assert len(widths) == 1
    # the actual goal: each page's left margin equals its right margin
    # (clean centering -- what perfect deskew makes conspicuous if broken).
    for p in pages:
        c, crop = p.margin.content, p.margin.crop
        assert abs((c.x0 - crop.x0) - (crop.x1 - c.x1)) < 1.0


def test_robust_margin_keeps_top_bottom_asymmetric():
    # top gap (250px) and bottom gap (100px) are NOT a binding artifact (no
    # left/right flip with parity), so they must stay asymmetric -- unlike
    # left/right, there is no single "fore-edge" value to fall back on here.
    pages = [
        _numbered_page(0, Box(100, 250, 700, 1300), 1000, 1400,
                       Box(650, 1305, 680, 1325)),
        _numbered_page(1, Box(300, 250, 900, 1300), 1000, 1400,
                       Box(320, 1305, 350, 1325)),
        _numbered_page(2, Box(100, 250, 700, 1300), 1000, 1400,
                       Box(650, 1305, 680, 1325)),
        _numbered_page(3, Box(300, 250, 900, 1300), 1000, 1400,
                       Box(320, 1305, 350, 1325)),
    ]
    normalize_margins(pages, output_margin_mm=5.0)

    expected_h = 1050.0 + 250.0 + 100.0
    for p in pages:
        assert abs(p.margin.crop.height - expected_h) < 1.0
        assert p.margin.content.y0 - p.margin.crop.y0 == pytest.approx(250)


def test_divider_page_without_nombre_keeps_proportional_position():
    # numbered pages (with page_w/h + nombre) establish the robust-margin
    # statistic; a divider/cover page WITHOUT a nombre must still use the
    # old proportional baseline() -- its content sits in the upper-left of
    # the original page (fx, fy both small), and that relative position
    # must survive onto the new uniform-size page rather than being pulled
    # to the numbered pages' fore-edge/top/bottom margin scheme.
    numbered = [
        _numbered_page(0, Box(100, 250, 700, 1300), 1000, 1400,
                       Box(650, 1305, 680, 1325)),
        _numbered_page(1, Box(300, 250, 900, 1300), 1000, 1400,
                       Box(320, 1305, 350, 1325)),
        _numbered_page(2, Box(100, 250, 700, 1300), 1000, 1400,
                       Box(650, 1305, 680, 1325)),
        _numbered_page(3, Box(300, 250, 900, 1300), 1000, 1400,
                       Box(320, 1305, 350, 1325)),
    ]
    # off-centre but not glued to the paper edge (>5mm in on every side, so
    # the no-clip margin floor doesn't have to move it)
    divider_content = Box(150, 250, 450, 600)
    divider = _page(4, divider_content, dpi=600, nombre=None)
    divider.margin.page_w, divider.margin.page_h = 1000.0, 1400.0
    pages = numbered + [divider]

    normalize_margins(pages, output_margin_mm=5.0)

    c = divider.margin.content
    crop = divider.margin.crop
    orig_fx = (c.x0 + c.width / 2) / divider.margin.page_w
    orig_fy = (c.y0 + c.height / 2) / divider.margin.page_h
    new_cx = (c.x0 + c.width / 2 - crop.x0) / crop.width
    new_cy = (c.y0 + c.height / 2 - crop.y0) / crop.height
    assert abs(orig_fx - new_cx) < 0.05
    assert abs(orig_fy - new_cy) < 0.05


def _text(box):
    from hokusai_press.model import Region, RegionKind
    return Region(kind=RegionKind.TEXT, box=box)


def _tategaki_page(idx, dx, dy, ncols=10, page_w=1400, page_h=2200, extra=()):
    """Columns 40px wide, 76px pitch, 1600px tall; the type area's top-right
    corner at (1200+dx, 300+dy). Page number far from the body (bottom)."""
    cols = [Box(1160 + dx - 76 * k, 300 + dy, 1200 + dx - 76 * k, 1900 + dy) for k in range(ncols)]
    regions = [_text(b) for b in cols] + [_text(b) for b in extra]
    xs = [b.x0 for b in cols] + [b.x0 for b in extra]
    content = Box(min(xs), 300 + dy, 1200 + dx, 1900 + dy)
    p = _numbered_page(idx, content, page_w, page_h, None, dpi=300)
    p.regions = regions
    return p


def test_tategaki_pages_register_on_the_type_area_start_corner():
    # scan shift differs page to page (a few mm); short last page of a
    # chapter (3 columns) and a page with a stray mark as "nombre" too
    shifts = [(0, 0), (30, -20), (-25, 15), (10, 25), (-15, -10), (20, 5)]
    pages = [_tategaki_page(i, dx, dy) for i, (dx, dy) in enumerate(shifts)]
    pages.append(_tategaki_page(6, 12, -8, ncols=3))
    pages[2].margin.nombre_box = Box(1007, 162, 1011, 166)   # a speck read as "9"
    normalize_margins(pages, output_margin_mm=5.0)
    pos = {(round(p.margin.crop.x1 - (1200 + d[0]), 3), round((300 + d[1]) - p.margin.crop.y0, 3))
           for p, d in zip(pages, shifts + [(12, -8)])}
    assert len(pos) == 1          # start corner at one output position on every page
    w = {round(p.margin.crop.width, 3) for p in pages}
    assert len(w) == 1
    # equal left/right margins around the full type area
    p = pages[0]
    assert abs((p.margin.content.x0 - p.margin.crop.x0) - (p.margin.crop.x1 - p.margin.content.x1)) < 1.0


def test_part_title_page_is_not_registered_on_the_type_area():
    body = [_tategaki_page(i, 0, 0) for i in range(6)]
    title = _numbered_page(6, Box(650, 800, 700, 1300), 1400, 2200, None, dpi=300)
    title.regions = [_text(Box(650, 800, 700, 1300))]    # one short line, mid-page
    normalize_margins(body + [title], output_margin_mm=5.0)
    crop, c = title.margin.crop, title.margin.content
    # keeps its proportional place on the paper (centre ~0.48, ~0.48)
    assert abs(((c.x0 + c.x1) / 2 - crop.x0) / crop.width - 675 / 1400) < 0.01
    assert abs(((c.y0 + c.y1) / 2 - crop.y0) / crop.height - 1050 / 2200) < 0.01


def _yokogaki_page(idx, lines):
    p = _numbered_page(idx, Box(min(b.x0 for b in lines), min(b.y0 for b in lines),
                                max(b.x1 for b in lines), max(b.y1 for b in lines)),
                       1400, 2200, None, dpi=300)
    p.regions = [_text(b) for b in lines]
    return p


def test_minority_direction_pages_without_consensus_are_not_registered():
    # img20261121_0015: a tategaki book whose cover and colophon are the only
    # yokogaki pages. Two pages are no type area: the cover keeps its place.
    body = [_tategaki_page(i, 0, 0) for i in range(1, 12) if i != 2]
    cover = _yokogaki_page(0, [Box(400, 700 + 90 * k, 1000, 760 + 90 * k) for k in range(5)])
    colophon = _yokogaki_page(2, [Box(150, 1500 + 60 * k, 900, 1540 + 60 * k) for k in range(8)])
    normalize_margins([cover, colophon] + body, output_margin_mm=5.0)
    crop, c = cover.margin.crop, cover.margin.content
    assert abs(((c.x0 + c.x1) / 2 - crop.x0) / crop.width - 700 / 1400) < 0.01
    assert abs(((c.y0 + c.y1) / 2 - crop.y0) / crop.height - c.y0 / 2200 - (c.height / 2) / 2200) < 0.01


def test_full_bleed_sheet_larger_than_the_page_is_trimmed_not_shrunk():
    # img20261121_0010 p15: a black chapter-title page scanned past the trim
    # (4% wider than the book's page, its top and bottom cut by the scan).
    # Shrunk to fit it left white bands; the page is a trim-size window of it.
    body = [_tategaki_page(i, 0, 0) for i in range(1, 9)]
    normalize_margins(body, output_margin_mm=5.0)
    tw, th = body[0].margin.target_w, body[0].margin.target_h
    black = _numbered_page(9, Box(0, 0, tw * 1.04, th * 0.98), tw * 1.04, th * 0.98, None, dpi=300)
    black.regions = [_text(Box(tw * 0.4, th * 0.1, tw * 0.45, th * 0.4))]
    pages = body + [black]
    normalize_margins(pages, output_margin_mm=5.0)
    m = black.margin
    assert m.fill
    assert abs(m.crop.width / m.crop.height - tw / th) < 1e-6        # the page's shape
    assert m.crop.height <= m.content.height + 1e-6                  # all sheet, no white
    assert m.crop.width <= m.content.width + 1e-6
    assert abs((m.crop.x0 + m.crop.x1) - (m.content.x0 + m.content.x1)) < 1e-6   # centred
    from hokusai_press.model import Flag
    assert Flag.CONTENT_SCALED_DOWN not in black.flags
    assert not any(p.margin.fill for p in body)


def test_full_bleed_sheet_far_too_large_is_still_shrunk():
    body = [_tategaki_page(i, 0, 0) for i in range(1, 9)]
    normalize_margins(body, output_margin_mm=5.0)
    tw, th = body[0].margin.target_w, body[0].margin.target_h
    big = _numbered_page(9, Box(0, 0, tw * 1.6, th * 1.6), tw * 1.6, th * 1.6, None, dpi=300)
    normalize_margins(body + [big], output_margin_mm=5.0)
    assert not big.margin.fill


def test_image_without_dpi_keeps_requested_margin_mm_at_render():
    """A11: When dpi is None (e.g. PNG/JPEG without DPI metadata), normalize_margins
    and render.compose_transform must use the same DPI assumption so 5mm stays ~5mm."""
    import pytest
    from hokusai_press.model import RenderSettings
    from hokusai_press.render import compose_transform

    page = _numbered_page(0, Box(10, 10, 610, 1010), 620, 1020, None, dpi=None)
    normalize_margins([page], output_margin_mm=5.0)
    settings = RenderSettings(target_dpi=600, output_margin_mm=5.0)
    _, (out_w, out_h), _ = compose_transform((1020, 620), page, settings)
    # Content is 600x1000 at 600 dpi -> margin on each side should be ~5mm (not ~0.8mm)
    margin_x_mm = ((out_w - 600) / 2) / settings.target_dpi * 25.4
    margin_y_mm = ((out_h - 1000) / 2) / settings.target_dpi * 25.4
    assert margin_x_mm == pytest.approx(5.0, abs=0.2)
    assert margin_y_mm == pytest.approx(5.0, abs=0.2)



def _crop_page(idx, cx_off, cy_off, number=None, src=None, regions=()):
    # dpi 254: 1 px = 0.1 mm; a 1000 x 1500 sheet, a 900 x 1400 crop
    p = _numbered_page(idx, Box(100, 100, 900, 1400), 1000, 1500, None, dpi=254)
    x0, y0 = 500 + cx_off - 450, 750 + cy_off - 700
    p.margin.crop = Box(x0, y0, x0 + 900, y0 + 1400)
    p.page_number, p.page_number_source = number, src
    p.regions = list(regions)
    return p


def test_matter_page_gets_the_parity_correction_and_its_sheets_other_side():
    from hokusai_press.geometry.margin import place_matter_pages
    base = {0: (40.0, 5.0), 1: (-40.0, 5.0)}
    pages = []
    for i in range(1, 25):
        k = i // 2                                   # sheet (2k, 2k+1)
        rx, ry = ((k % 3) - 1) * 6.0, ((k % 3) - 1) * 4.0
        sx = rx if i % 2 == 0 else -rx               # turned over: mirrored
        pages.append(_crop_page(i, base[i % 2][0] + sx, base[i % 2][1] + ry, i, "folio"))
    cover = _crop_page(0, 300.0, 300.0)              # wherever Pass 1 put it
    colophon = _crop_page(25, -300.0, 0.0)
    pages = [cover] + pages + [colophon]
    pass1 = {"matter_ids": {id(cover), id(colophon)}, "use_dpi": True, "fallback_dpi": 600.0}
    assert place_matter_pages(pages, pass1) == 2

    def off(p):
        return ((p.margin.crop.x0 + p.margin.crop.x1) / 2 - 500,
                (p.margin.crop.y0 + p.margin.crop.y1) / 2 - 750)
    # cover: page 1 (other side) deviates by (+6, -4) from its parity median
    assert abs(off(cover)[0] - (40.0 - 6.0)) < 0.5
    assert abs(off(cover)[1] - (5.0 - 4.0)) < 0.5
    # colophon: page 24 (sheet 12, k%3=0) deviates by (-6, -4)
    assert abs(off(colophon)[0] - (-40.0 + 6.0)) < 0.5
    assert abs(off(colophon)[1] - (5.0 - 4.0)) < 0.5


def test_matter_page_never_clips_characters():
    from hokusai_press.geometry.margin import place_matter_pages
    pages = [_crop_page(i, (60.0 if i % 2 == 0 else -60.0), 0.0, i, "folio") for i in range(1, 25)]
    # a colophon whose text runs to x=960, 4 mm from the sheet edge (the crop
    # at the odd-parity correction -60 would end at 890 and clip it)
    col = _crop_page(25, 0.0, 0.0, regions=[_text(Box(600, 1200, 960, 1300))])
    pages.append(col)
    place_matter_pages(pages, {"matter_ids": {id(col)}, "use_dpi": True, "fallback_dpi": 600.0})
    assert col.margin.crop.x1 >= 960


@pytest.mark.parametrize("gap, expected", [(50, (325, 325)), (300, (300, 600))])
def test_pass1_merges_only_nearby_parity_baselines(gap, expected):
    pages = [_tategaki_page(i, 0, gap * (i % 2)) for i in range(12)]
    normalize_margins_pass1(pages, output_margin_mm=0)
    for i, p in enumerate(pages):
        assert 300 + gap * (i % 2) - p.margin.crop.y0 == pytest.approx(expected[i % 2])


def test_pass1_height_uses_per_sheet_sums():
    # Different parities contain different heights and top margins. The three
    # marginal medians add up to 2230, but each sheet is 2200 px tall.
    pages = []
    for i, (y0, y1) in enumerate([(200, 1600), (230, 1600), (230, 1630)] * 4):
        p = _tategaki_page(i, 0, 0)
        p.regions = [_text(Box(r.box.x0, y0, r.box.x1, y1)) for r in p.regions]
        p.margin.content = Box(476, y0, 1200, y1)
        pages.append(p)
    normalize_margins_pass1(pages, output_margin_mm=0)
    assert all(p.margin.target_h == pytest.approx(2200) for p in pages)


def _parity_folio_pages():
    pages = _outer_folio_pages(layout="near")
    for p in pages:
        p.page_number = p.source.page_index + 3
        p.page_number_source = "folio" if p.margin.nombre_box else "inferred"
    return pages


def test_folio_consensus_uses_original_positions_after_pass1_translation():
    from hokusai_press.geometry.margin import _refine_margins_with_nombre

    pages = _parity_folio_pages()
    pass1 = normalize_margins_pass1(pages)
    for i, p in enumerate(pages):
        c = p.margin.crop
        dx = 150 if i % 4 < 2 else -150
        p.margin.crop = Box(c.x0 + dx, c.y0, c.x1 + dx, c.y1)
    report = _refine_margins_with_nombre(pages, pass1)
    assert report.activation_mode == "sequence"
    assert report.n_adjusted_seq == 18


def test_missing_folio_uses_the_same_parity_body_mapping():
    from hokusai_press.geometry.margin import _refine_margins_with_nombre

    pages = _parity_folio_pages()
    pass1 = normalize_margins_pass1(pages)
    for p in pages[-2:]:
        c = p.margin.crop
        p.margin.crop = Box(c.x0 + 80, c.y0 - 70, c.x1 + 80, c.y1 - 70)
        pass1["anchored_ids"].discard(id(p))
    assert _refine_margins_with_nombre(pages, pass1).activated
    for i, p in enumerate(pages[-2:]):
        assert p.margin.crop.x0 == pytest.approx(pages[i].margin.crop.x0)
        assert p.margin.crop.y0 == pytest.approx(pages[i].margin.crop.y0)


def test_short_first_vertical_column_does_not_translate_the_page():
    pages = [_tategaki_page(i, 0, 0) for i in range(12)]
    p = pages[-1]
    p.regions[0] = _text(Box(1160, 300, 1200, 400))
    normalize_margins_pass1(pages)
    assert p.margin.crop == pages[-3].margin.crop


def test_body_mapping_keeps_a_text_line_reaching_into_the_bleed_band():
    from hokusai_press.geometry.margin import _refine_margins_with_nombre

    pages = _parity_folio_pages()
    p = pages[-1]
    b = p.regions[0].box
    p.regions[0] = _text(Box(10, b.y0, b.x1, b.y1))
    c = p.margin.content
    p.margin.content = Box(10, c.y0, c.x1, c.y1)
    pass1 = normalize_margins_pass1(pages)
    report = _refine_margins_with_nombre(pages, pass1)
    assert id(p) in report.mapped_body_ids
    assert p.margin.crop.x0 <= 10


def test_pass1_keeps_supplied_folio_outside_the_body_ink_box():
    pages = _outer_folio_pages(layout="near")
    p = pages[0]
    p.margin.nombre_box = Box(1690, 2300, 1720, 2330)
    normalize_margins_pass1(pages)
    crop, content, folio = p.margin.crop, p.margin.content, p.margin.nombre_box
    assert crop.x0 <= content.x0
    assert crop.x1 >= folio.x1
    assert crop.y1 >= folio.y1
    assert crop.width == pytest.approx(p.margin.target_w)


def test_unified_virtual_type_area_centers_when_s_le_8mm():
    # 300 DPI: 1 mm = 11.811 px; paper = 175 x 250 mm -> 2067 x 2953 px
    px_mm = 300.0 / 25.4
    pw, ph = round(175 * px_mm), round(250 * px_mm)
    pages = []
    for i in range(16):
        par = i % 2
        # Main body 110mm wide, gutter 10mm, plus repeated sidebar on fore-edge (total 145mm, fore=15mm, gut=10mm -> S=2.5mm <= 8mm)
        if par == 0:
            body_b = Box(50 * px_mm, 30 * px_mm, 165 * px_mm, 220 * px_mm)
            side_b = Box(15 * px_mm, 40 * px_mm, 45 * px_mm, 180 * px_mm)
            nb = Box(15 * px_mm, 230 * px_mm, 22 * px_mm, 235 * px_mm)
        else:
            body_b = Box(10 * px_mm, 30 * px_mm, 125 * px_mm, 220 * px_mm)
            side_b = Box(130 * px_mm, 40 * px_mm, 160 * px_mm, 180 * px_mm)
            nb = Box(153 * px_mm, 230 * px_mm, 160 * px_mm, 235 * px_mm)
        regs = [_text(body_b)] + ([_text(side_b)] if i % 3 != 0 else [])
        c = Box(
            min(r.box.x0 for r in regs),
            body_b.y0,
            max(r.box.x1 for r in regs),
            nb.y1,
        )
        p = PageParams(
            source=SourceRef(path="dummy.pdf", page_index=i),
            dpi=300,
            page_number=i + 1,
            page_number_source="folio",
            regions=regs,
            margin=Margin(content=c, page_w=pw, page_h=ph, nombre_box=nb, confidence=0.9),
        )
        pages.append(p)
    normalize_margins(pages)
    # Centering S=2.5mm shifts crop by <= 3mm, far below 10mm
    for p in pages:
        u_mm = abs(0.5 * p.margin.page_w - (p.margin.crop.x0 + 0.5 * p.margin.crop.width)) / px_mm
        assert u_mm <= 4.0


def test_unified_hard_10mm_limit_and_noclip_priority():
    px_mm = 300.0 / 25.4
    pw, ph = round(140 * px_mm), round(210 * px_mm)
    pages = []
    for i in range(16):
        par = i % 2
        body_b = Box(20 * px_mm, 25 * px_mm, 120 * px_mm, 185 * px_mm)
        nb = Box((15 if par == 0 else 120) * px_mm, 192 * px_mm, (20 if par == 0 else 125) * px_mm, 197 * px_mm)
        p = PageParams(
            source=SourceRef(path="dummy.pdf", page_index=i),
            dpi=300,
            page_number=i + 1,
            page_number_source="folio",
            regions=[_text(body_b)],
            margin=Margin(content=Box(body_b.x0, body_b.y0, body_b.x1, nb.y1), page_w=pw, page_h=ph, nombre_box=nb, confidence=0.9),
        )
        pages.append(p)
    # Outlier folio 25mm inward on page 2 -> must be rejected by gate, |u| <= 10mm
    pages[2].margin.nombre_box = Box(45 * px_mm, 192 * px_mm, 50 * px_mm, 197 * px_mm)
    # Wide content near edge on page 4 -> no-clip keeps content inside crop
    pages[4].margin.content = Box(2 * px_mm, 25 * px_mm, 138 * px_mm, 197 * px_mm)
    normalize_margins(pages)
    u2 = abs(0.5 * pw - (pages[2].margin.crop.x0 + 0.5 * pages[2].margin.crop.width)) / px_mm
    assert u2 <= 10.0
    assert pages[4].margin.crop.x0 <= pages[4].margin.content.x0 + 0.5
    assert pages[4].margin.crop.x1 >= pages[4].margin.content.x1 - 0.5


def test_unified_bottom_alignment_when_tops_differ():
    px_mm = 300.0 / 25.4
    pw, ph = round(150 * px_mm), round(220 * px_mm)
    pages = []
    for i in range(16):
        par = i % 2
        # par=0 has top band (y0=20mm), par=1 starts lower (y0=45mm), both end at y1=195mm
        y0 = (20 if par == 0 else 45) * px_mm
        body_b = Box(20 * px_mm, y0, 130 * px_mm, 195 * px_mm)
        nb = Box((15 if par == 0 else 130) * px_mm, 202 * px_mm, (20 if par == 0 else 135) * px_mm, 207 * px_mm)
        p = PageParams(
            source=SourceRef(path="dummy.pdf", page_index=i),
            dpi=300,
            page_number=i + 1,
            page_number_source="folio",
            regions=[_text(body_b)],
            margin=Margin(content=Box(body_b.x0, body_b.y0, body_b.x1, nb.y1), page_w=pw, page_h=ph, nombre_box=nb, confidence=0.9),
        )
        pages.append(p)
    normalize_margins(pages)
    # Folio y at bottom should match across parities within 1mm
    fy0 = (0.5 * (pages[0].margin.nombre_box.y0 + pages[0].margin.nombre_box.y1) - pages[0].margin.crop.y0) / px_mm
    fy1 = (0.5 * (pages[1].margin.nombre_box.y0 + pages[1].margin.nombre_box.y1) - pages[1].margin.crop.y0) / px_mm
    assert abs(fy0 - fy1) < 1.0


def test_unified_logical_parity_across_blank_flip():
    px_mm = 300.0 / 25.4
    pw, ph = round(150 * px_mm), round(220 * px_mm)
    pages = []
    for i in range(16):
        # Printed page_number skips 1 at i=8 (uninserted blank), flipping physical parity
        pn = i + 1 if i < 8 else i + 2
        par = pn % 2
        body_b = Box((18 if par == 0 else 22) * px_mm, 25 * px_mm, (128 if par == 0 else 132) * px_mm, 195 * px_mm)
        nb = Box((15 if par == 0 else 130) * px_mm, 202 * px_mm, (20 if par == 0 else 135) * px_mm, 207 * px_mm)
        p = PageParams(
            source=SourceRef(path="dummy.pdf", page_index=i),
            dpi=300,
            page_number=pn,
            page_number_source="folio",
            regions=[_text(body_b)],
            margin=Margin(content=Box(body_b.x0, body_b.y0, body_b.x1, nb.y1), page_w=pw, page_h=ph, nombre_box=nb, confidence=0.9),
        )
        pages.append(p)
    normalize_margins(pages)
    # Page 8 (pn=10, even) must match page 0 (pn=1? wait pn=2 is i=1 -> even)
    fx_i1 = (pages[1].margin.nombre_box.x0 - pages[1].margin.crop.x0) / px_mm
    fx_i8 = (pages[8].margin.nombre_box.x0 - pages[8].margin.crop.x0) / px_mm
    assert abs(fx_i1 - fx_i8) < 1.0


def test_insert_before_shifts_logical_parity_for_unnumbered_page_after_blank():
    from hokusai_press.geometry.margin import _logical_parities

    px_mm = 300.0 / 25.4
    pw, ph = round(150 * px_mm), round(220 * px_mm)
    pages = []
    for i in range(16):
        pn = i + 1 if i < 8 else i + 2
        par = pn % 2
        # Parity 0 (even) has body shifted +4mm left; parity 1 (odd) shifted +4mm right
        dx = -4.0 if par == 0 else 4.0
        body_b = Box((20 + dx) * px_mm, 25 * px_mm, (130 + dx) * px_mm, 195 * px_mm)
        nb = Box((15 if par == 0 else 130) * px_mm, 202 * px_mm, (20 if par == 0 else 135) * px_mm, 207 * px_mm)
        p = PageParams(
            source=SourceRef(path="dummy.pdf", page_index=i),
            dpi=300,
            page_number=pn,
            page_number_source="folio",
            regions=[_text(body_b)],
            margin=Margin(content=Box(body_b.x0, body_b.y0, body_b.x1, nb.y1), page_w=pw, page_h=ph, nombre_box=nb, confidence=0.9),
        )
        pages.append(p)

    # Make page 8 (right after the blank gap) an unnumbered chapter divider with no folio
    pages[8].page_number = None
    pages[8].page_number_source = None
    pages[8].margin.nombre_box = None
    pages[8].margin.nombre_source = None
    pages[8].margin.content = Box(65 * px_mm, 80 * px_mm, 85 * px_mm, 120 * px_mm)
    pages[8].regions = [_text(pages[8].margin.content)]

    parities = _logical_parities(pages, insert_before=[8])
    # Before gap (i=7 -> pn=8, par=0); blank inserted before i=8 -> i=8 is odd/even?
    # i=7 has slot=7, pn=8 -> par=0. i=8 has slot=9 -> par=(9 + 1) % 2 = 0 (matching pn=10)!
    assert parities[8] == 0
    assert parities[9] == 1

    normalize_margins(pages, insert_before=[8])
    # Page 8 must receive parity-0's net shift, not parity-1's opposite shift
    u_0 = (0.5 * pw - (pages[1].margin.crop.x0 + 0.5 * pages[1].margin.crop.width)) / px_mm
    u_1 = (0.5 * pw - (pages[0].margin.crop.x0 + 0.5 * pages[0].margin.crop.width)) / px_mm
    u_8 = (0.5 * pw - (pages[8].margin.crop.x0 + 0.5 * pages[8].margin.crop.width)) / px_mm
    assert abs(u_8 - u_0) < 0.2
    assert abs(u_8 - u_1) > 2.0


def test_unanchored_page_moves_by_same_side_median_with_noclip():
    px_mm = 300.0 / 25.4
    pw, ph = round(150 * px_mm), round(220 * px_mm)
    pages = []
    for i in range(16):
        par = (i + 1) % 2
        # Give par=0 and par=1 distinct systematic shifts (+4mm vs -4mm in x, +3mm in y)
        dx = -4.0 if par == 0 else 4.0
        dy = -3.0
        body_b = Box((20 + dx) * px_mm, (25 + dy) * px_mm, (130 + dx) * px_mm, (195 + dy) * px_mm)
        nb = Box(((15 if par == 0 else 130) + dx) * px_mm, (202 + dy) * px_mm,
                 ((20 if par == 0 else 135) + dx) * px_mm, (207 + dy) * px_mm)
        p = PageParams(
            source=SourceRef(path="dummy.pdf", page_index=i),
            dpi=300,
            page_number=i + 1,
            page_number_source="folio",
            regions=[_text(body_b)],
            margin=Margin(content=Box(body_b.x0, body_b.y0, body_b.x1, nb.y1), page_w=pw, page_h=ph, nombre_box=nb, confidence=0.9),
        )
        pages.append(p)

    # Page 16: unanchored part-title / colophon (par=1), small centered content
    p16 = PageParams(
        source=SourceRef(path="dummy.pdf", page_index=16),
        dpi=300,
        regions=[_text(Box(60 * px_mm, 80 * px_mm, 90 * px_mm, 120 * px_mm))],
        margin=Margin(content=Box(60 * px_mm, 80 * px_mm, 90 * px_mm, 120 * px_mm), page_w=pw, page_h=ph, confidence=0.9),
    )
    # Page 17: unanchored page (par=0) with content near left edge -> must be projected to no-clip
    p17 = PageParams(
        source=SourceRef(path="dummy.pdf", page_index=17),
        dpi=300,
        regions=[_text(Box(2 * px_mm, 80 * px_mm, 90 * px_mm, 120 * px_mm))],
        margin=Margin(content=Box(2 * px_mm, 80 * px_mm, 90 * px_mm, 120 * px_mm), page_w=pw, page_h=ph, confidence=0.9),
    )
    pages.extend([p16, p17])

    normalize_margins(pages)

    # p16 (par=1) should move by the same-side (par=1) median shift (u, v)
    u_par1 = (0.5 * pw - (pages[0].margin.crop.x0 + 0.5 * pages[0].margin.crop.width)) / px_mm
    v_par1 = (0.5 * ph - (pages[0].margin.crop.y0 + 0.5 * pages[0].margin.crop.height)) / px_mm
    u_16 = (0.5 * pw - (p16.margin.crop.x0 + 0.5 * p16.margin.crop.width)) / px_mm
    v_16 = (0.5 * ph - (p16.margin.crop.y0 + 0.5 * p16.margin.crop.height)) / px_mm
    assert abs(u_16 - u_par1) < 0.2
    assert abs(v_16 - v_par1) < 0.2

    # p17 (par=0) must never clip its left-edge content
    assert p17.margin.crop.x0 <= p17.margin.content.x0 + 0.5
    assert p17.margin.crop.x1 >= p17.margin.content.x1 - 0.5

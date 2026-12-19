"""Find book spreads and describe their halves in original raster coordinates."""

from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from math import isfinite
from statistics import median

import cv2
import numpy as np

from .model import SourceRef
from .source import _downscale_for_ocr, load_page, open_source, orient, pdf_page_sizes

AUTO_MIN_ASPECT = 1.25
LEAF_MAX_ASPECT = 0.95
# Paper found by its own whiteness: at least this light (not a dark cover),
# and pixels within this depth of it count as paper.
WHITE_MIN_PAPER = 200
WHITE_PAPER_DEPTH = 25
WHITE_SPREAD_MIN = 0.6
WHITE_BOARD_ABOVE = 8
WHITE_NEAR_WHITE = 240
AUTO_MIN_GUTTER_CONF = 8.0
ANALYSIS_WIDTH = 800
DEFAULT_LAYOUT_PROBE_PAGES = 16

LoadedPage = tuple[SourceRef, np.ndarray, np.ndarray, float | None]


@dataclass(frozen=True)
class LayoutDecision:
    layout: str
    method: str
    probe_pages: int = 0
    spread_votes: int = 0

    def summary(self) -> str:
        if self.method == "auto":
            return f"auto: {self.spread_votes}/{self.probe_pages} frames"
        return "forced"


@dataclass(frozen=True)
class SpreadOptions:
    mode: str = "auto"
    order: str = "auto"
    keep_color_chart: bool = False
    gutter_overlap_mm: float = 0.0
    probe_pages: int = DEFAULT_LAYOUT_PROBE_PAGES

    def __post_init__(self):
        if self.mode not in ("auto", "single", "spread", "always", "never"):
            raise ValueError(f"invalid spread mode: {self.mode!r}")
        if self.order not in ("auto", "rtl", "ltr"):
            raise ValueError(f"invalid spread order: {self.order!r}")
        if not isfinite(self.gutter_overlap_mm) or self.gutter_overlap_mm < 0:
            raise ValueError("gutter overlap must be finite and nonnegative")
        if self.probe_pages < 1:
            raise ValueError("layout probe pages must be >= 1")

    @property
    def layout_mode(self) -> str:
        return {"always": "spread", "never": "single"}.get(self.mode, self.mode)


@dataclass(frozen=True)
class Half:
    coverage: float
    width: int
    saturation: float
    dark: float
    box: tuple[int, int, int, int]
    chart_patches: bool


@dataclass(frozen=True)
class Measurement:
    raw_index: int
    width: int
    height: int
    dpi: float | None
    sheet: tuple[int, int, int, int]
    gutter: float
    confidence: float
    vote: float | None
    has_bed: bool
    left: Half
    right: Half
    # The sheet when the paper is darker than a white bed (see measure).
    light_sheet: tuple[int, int, int, int] | None = None
    # The white paper when no uniform bed was found (see measure).
    white_sheet: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class Spread:
    measurement: Measurement
    gutter: float
    repaired: bool
    excluded: str | None
    reason: str | None
    pages: tuple[tuple[str, tuple[int, int, int, int]], ...]
    # One upright page per frame (a bound thesis shot leaf by leaf).
    leaf: bool = False


def _span(valid: np.ndarray) -> tuple[int, int]:
    indices = np.flatnonzero(valid)
    return (int(indices[0]), int(indices[-1]) + 1) if indices.size else (0, len(valid))


def _runs(valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    padded = np.concatenate(([0], valid.astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(padded))
    return edges[::2], edges[1::2]


def _longest_run(valid: np.ndarray) -> tuple[int, int]:
    """[a, b) of the longest run of True values, or (0, 0) when there is none."""
    starts, ends = _runs(valid)
    if not starts.size:
        return 0, 0
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def _outer_runs(valid: np.ndarray, min_len: int) -> tuple[int, int]:
    """[a, b) from the first to the last run at least min_len long, so a short
    gap (a light fold between two pages) does not split the span."""
    starts, ends = _runs(valid)
    keep = ends - starts >= min_len
    if not keep.any():
        return 0, 0
    return int(starts[keep][0]), int(ends[keep][-1])


# A gray sheet photographed on a light bed: the bed must be light, even, and
# clearly brighter than the paper (937956: bed ~235, paper ~210, spread 6-9;
# 939227: bed ~213, paper ~204, spread 2-3).
LIGHT_BED_MIN_GRAY = 200
LIGHT_BED_MIN_CONTRAST = 8


def measure(ref: SourceRef, original: np.ndarray, dpi: float | None) -> Measurement:
    """Measure paper, fold shadow, and text direction on one reduced raster."""
    h, w = original.shape[:2]
    sw = min(w, ANALYSIS_WIDTH)
    sh = max(1, round(h * sw / w))
    image = cv2.resize(original, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    mx, my = max(1, round(.015 * sw)), max(1, round(.015 * sh))
    a, b = round(.40 * sw), round(.60 * sw)
    def perimeter(raster):
        channels = raster.shape[2:]
        return np.concatenate([part.reshape((-1, *channels)) for part in
                               (raster[:, :mx], raster[:, -mx:], raster[:my, :a],
                                raster[:my, b:], raster[-my:, :a], raster[-my:, b:])])

    edge = perimeter(gray)
    bed = float(np.median(edge))
    mad = 1.4826 * np.median(np.abs(edge - bed))
    paper = float(np.percentile(gray[int(.15 * sh):max(1, int(.85 * sh)),
                                     int(.15 * sw):max(1, int(.85 * sw))], 80))
    has_bed = (paper - bed >= 22 or (bed <= 220 and paper - bed >= 12)) and mad <= 15
    sx0, sy0, sx1, sy1 = 0, 0, sw, sh
    bright = gray >= bed + .45 * (paper - bed)
    saturated = np.zeros_like(gray, dtype=bool)
    hue = saturated
    if image.ndim == 3:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        saturated = (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 50)
        hue = hsv[:, :, 0]
        # Colored endpapers (12132165 p2-p3 and p99-p100) and dark covers
        # (3046010 p1) may be as dark as the neutral scanner bed.
        chroma = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 1:].astype(np.float32)
        bed_chroma = np.median(perimeter(chroma), axis=0)
        colored = np.max(np.abs(chroma - bed_chroma), axis=2) >= 8
        if not has_bed and mad <= 15 and colored.mean() > .20:
            bright = (gray >= bed + 12) | colored
            has_bed = True
        elif has_bed:
            bright |= colored
    if has_bed:
        sy0, sy1 = _span(bright.mean(axis=1) >= .25)
        sx0, sx1 = _span(bright[sy0:sy1].mean(axis=0) >= .35)
    sheet = (round(sx0 * w / sw), round(sy0 * h / sh),
             round(sx1 * w / sw), round(sy1 * h / sh))
    light_sheets = []
    if (not has_bed and mad <= 15 and bed >= LIGHT_BED_MIN_GRAY
            and bed - paper >= max(LIGHT_BED_MIN_CONTRAST, 2 * mad)):
        # Here the paper, not the bed, is the darker part. Its sides stand
        # clear of the bed in the middle rows; above and below it a shadow
        # fades into the bed, so the rows are taken only inside its columns.
        # The tighter cut comes first; a facing page that is only slightly
        # darker than the bed (939227) needs the looser one.
        for depth in (.5, .3):
            on = gray <= bed - depth * (bed - paper)
            lx0, lx1 = _outer_runs(on[int(.2 * sh):max(int(.2 * sh) + 1, int(.8 * sh))]
                                   .mean(axis=0) >= .6, max(2, round(.05 * sw)))
            ly0, ly1 = _longest_run(on[:, lx0:lx1].mean(axis=1) >= .6) if lx1 > lx0 else (0, 0)
            if lx1 - lx0 >= .3 * sw and ly1 - ly0 >= .5 * sh:
                light_sheets.append((round(lx0 * w / sw), round(ly0 * h / sh),
                                     round(lx1 * w / sw), round(ly1 * h / sh)))

    white_sheet = None
    if not has_bed and paper >= WHITE_MIN_PAPER:
        # No uniform bed: a leaf shot alone touches the frame on one side
        # (3188123), or the bed is dark above the book and light beside it
        # (3125995, 939161). The paper is the white area itself; the bed and the
        # page-block edges around it are darker.
        # Off-white paper may lie on a lighter board (939161): pixels clearly
        # brighter than such paper are board, not paper.
        white = ((gray >= paper - WHITE_PAPER_DEPTH)
                 & (gray <= (paper + WHITE_BOARD_ABOVE if paper < WHITE_NEAR_WHITE else 255)))
        min_len = max(2, round(.05 * sw))
        lx0, lx1 = _outer_runs(white[int(.2 * sh):max(int(.2 * sh) + 1, int(.8 * sh))]
                               .mean(axis=0) >= .5, min_len)
        ly0, ly1 = (_outer_runs(white[:, lx0:lx1].mean(axis=1) >= .5, min_len)
                    if lx1 > lx0 else (0, 0))
        if lx1 - lx0 >= .5 * sw and ly1 - ly0 >= .5 * sh:
            white_sheet = (round(lx0 * w / sw), round(ly0 * h / sh),
                          round(lx1 * w / sw), round(ly1 * h / sh))

    def half(x0, x1):
        rows = np.s_[sy0:sy1, x0:x1]
        mask = bright[rows]
        if not mask.size:
            return Half(0.0, 0, 0.0, 0.0, sheet, False)
        coverage = float(mask.mean()) if has_bed else 1.0
        cols = mask.mean(axis=0) >= .35
        left, right = _span(cols)
        top, bottom = _span(mask.mean(axis=1) >= .25)
        box = (round((x0 + left) * w / sw), round((sy0 + top) * h / sh),
               round((x0 + right) * w / sw), round((sy0 + bottom) * h / sh))
        # The narrow target in 3046010 p1 still has multiple patches stacked
        # in the same columns. A cover or library stamp seldom has that layout.
        patch_hues = ((0, 10), (20, 38), (40, 85), (86, 105), (106, 140), (141, 169))
        hue_counts = sum((((hue[rows] >= lo) & (hue[rows] <= hi) & saturated[rows])
                          .mean(axis=0) >= .025) for lo, hi in patch_hues)
        patches = bool(np.count_nonzero(hue_counts >= 4) >= max(2, round(.006 * sw)))
        width = int(cols.sum()) if has_bed else x1 - x0
        return Half(coverage, width, float(saturated[rows].mean()),
                    float((gray[rows] < 110).mean()), box, patches)

    mid = .5 * (sx0 + sx1)
    lo = max(round(sx0 + .32 * (sx1 - sx0)), a)
    hi = min(round(sx1 - .32 * (sx1 - sx0)), b)
    gutter, confidence = .5, 0.0
    if hi > lo and sy1 - sy0 >= 3:
        # Blur across the whole raster before slicing the search interval.
        # A nearby edge of the interval must not create its own shadow.
        band = gray[sy0:sy1].astype(np.float32)
        smoothed = cv2.GaussianBlur(band, (7, 1), 2)
        rim = max(1, round(.10 * len(band)))
        profile = smoothed.mean(axis=0)
        margins = (smoothed[:rim].mean(axis=0) + smoothed[-rim:].mean(axis=0)) / 2
        wide = max(3, round(.06 * sw) | 1)

        def valley(values):
            return cv2.GaussianBlur(values[None, :], (wide, 1), 0)[0] - values

        val_all, val_margin = valley(profile), valley(margins)
        inner = band[rim:-rim]
        ink = ((inner if len(inner) else band) < paper - 55).mean(axis=0)
        # The blur spreads a printed rule into adjacent columns. Apply its
        # penalty there too when the margins give little evidence of a fold.
        nearby_ink = cv2.dilate(ink[None, :], np.ones((1, 7), np.uint8))[0]
        ink = np.where(val_margin < .10 * val_all, nearby_ink, ink)
        score = (.55 * val_all + .45 * val_margin + .60 * np.minimum(val_all, val_margin)
                 - 140 * ink - .20 * np.abs(np.arange(sw) - mid) / (.08 * sw))
        best = lo + int(np.argmax(score[lo:hi]))
        gutter = best / sw
        confidence = float(val_all[best] + val_margin[best])

    # Both pages must lie inside the sheet: a lighter facing page that reads
    # as bed (939227) would otherwise be cut away.
    seam_x = gutter * w
    light_sheet = next((b for b in light_sheets
                        if b[0] <= seam_x - .2 * w and b[2] >= seam_x + .2 * w), None)

    dy = round(.12 * (sy1 - sy0))
    votes = []
    seam = round(gutter * sw)
    for left, right in ((sx0, seam), (seam, sx1)):
        dx = round(.10 * (right - left))
        body = gray[sy0 + dy:sy1 - dy, left + dx:right - dx]
        if min(body.shape) < 2:
            continue
        # Compare each glyph with nearby paper: the darker pages of
        # 3035925 p4-p10 otherwise vote for the binding shadow over the text.
        local_paper = cv2.GaussianBlur(body, (19, 19), 0).astype(np.float32)
        ink = local_paper - body > 14
        if ink.mean() <= .015:
            continue
        energy = []
        for axis in (1, 0):
            projection = ink.mean(axis=axis)[None, :].astype(np.float32)
            smooth = cv2.GaussianBlur(projection, (7, 1), 1.4)
            energy.append(float(np.square(np.diff(smooth)).mean()))
        row, col = energy
        if row + col > 0:
            votes.append((col - row) / (col + row))
    vote = median(votes) if votes else None
    return Measurement(ref.raw_page_index, w, h, dpi, sheet, gutter, confidence,
                       vote, bool(has_bed), half(0, sw // 2), half(sw // 2, sw), light_sheet,
                       white_sheet)


def is_leaf_frame(m: Measurement) -> bool:
    """A frame narrower than it is tall holds one page, not a spread: two
    upright pages side by side are about 1.4 times as wide as tall."""
    return m.height > 0 and m.width < LEAF_MAX_ASPECT * m.height


def is_spread_frame(m: Measurement) -> bool:
    """Return True if a single source frame looks like a two-page book spread."""
    if not (m.height > 0 and m.width / m.height >= AUTO_MIN_ASPECT and m.has_bed):
        return False
    if m.confidence >= AUTO_MIN_GUTTER_CONF:
        return True
    # Single-half spread scan on a scanner bed (e.g. back cover + empty bed)
    return (
        (m.left.coverage < 0.18 and m.right.coverage >= 0.45)
        or (m.right.coverage < 0.18 and m.left.coverage >= 0.45)
    )


def probe_scan_layout(
    path: str, options: SpreadOptions, *, exact_frame: bool = False,
) -> LayoutDecision:
    """Decide 'single' vs 'spread' by probing only the opening frames."""
    mode = options.layout_mode
    if mode in ("single", "spread"):
        return LayoutDecision(layout=mode, method="forced")
    with open_source(path) as src:
        sizes = src.page_sizes()
        if sizes:
            n_probe = min(options.probe_pages, len(sizes))
            wide_indices = {
                i for i in range(n_probe)
                if sizes[i][1] > 0 and (sizes[i][0] / sizes[i][1]) >= AUTO_MIN_ASPECT
            }
            votes = 0
            if wide_indices:
                for ref, orig, _, dpi in src.load_page(
                    pages=wide_indices, exact_frame=exact_frame, prepare_ocr=False,
                    max_width=ANALYSIS_WIDTH,
                ):
                    if is_spread_frame(measure(ref, orig, dpi)):
                        votes += 1
        else:
            frames = list(src.load_page(
                pages={0}, exact_frame=exact_frame, prepare_ocr=False,
                max_width=ANALYSIS_WIDTH,
            ))
            n_probe = len(frames)
            votes = sum(1 for ref, orig, _, dpi in frames if is_spread_frame(measure(ref, orig, dpi)))
    is_spread = n_probe > 0 and (2 * votes >= n_probe)
    return LayoutDecision(
        layout="spread" if is_spread else "single",
        method="auto",
        probe_pages=n_probe,
        spread_votes=votes,
    )


def is_spread_document(measurements: list[Measurement]) -> bool:
    """Require a repeated fold shadow as well as wide source frames."""
    wide = [m for m in measurements if m.width / m.height >= AUTO_MIN_ASPECT]
    return bool(wide and len(wide) >= .60 * len(measurements)
                and sum(m.has_bed for m in wide) >= .60 * len(wide)
                and median(m.confidence for m in wide) >= AUTO_MIN_GUTTER_CONF)


def plan_spreads(measurements: list[Measurement], options: SpreadOptions, *,
                 ndl_stamp: bool = False) -> list[Spread]:
    mode = options.layout_mode
    if mode == "single" or (mode == "auto" and not is_spread_document(measurements)):
        return []
    if not measurements:
        return []
    med_width = median(h.width for m in measurements for h in (m.left, m.right))
    decisions = []
    for i, m in enumerate(measurements):
        excluded, reason = None, None
        chart_side = None
        if is_leaf_frame(m):
            decisions.append((None, "leaf", None))
            continue
        for side, half, other in (("L", m.left, m.right), ("R", m.right, m.left)):
            if (i < 2 or i >= len(measurements) - 2) and (
                (half.chart_patches and not other.chart_patches and other.saturation < .06)
                or (half.saturation >= .06 and other.saturation < .03
                    and (half.width < .70 * med_width or half.dark >= .12))
            ):
                chart_side = side
                if not options.keep_color_chart:
                    excluded, reason = side, "color chart"
            elif m.has_bed and half.coverage < .18 and other.coverage >= .45:
                excluded, reason = side, "empty bed"
        decisions.append((excluded, reason, chart_side))

    pairs = [m for m, (side, reason, chart) in zip(measurements, decisions)
             if side is None and chart is None and reason != "leaf"]
    votes = [m.vote for m in pairs if m.vote is not None]
    order = options.order if options.order != "auto" else (
        "rtl" if not votes or median(votes) >= 0 else "ltr")
    floor = max(4.0, float(np.percentile([m.confidence for m in pairs], 20))) if pairs else 4.0
    anchors = sorted((m for m in pairs if m.confidence >= floor), key=lambda a: a.raw_index)
    anchor_indices = [a.raw_index for a in anchors]
    # Use the dark-sheet boxes only when most frames show a white bed. A frame
    # whose box is off the book's usual width (a blank white page reads as bed,
    # 937956 p3) takes the book's median box instead.
    lights = [m.light_sheet for m in measurements if m.light_sheet]
    use_light = len(lights) >= max(3, .6 * len(measurements))
    if use_light:
        light_box = tuple(round(median(b[k] for b in lights)) for k in range(4))
        light_width = light_box[2] - light_box[0]

    result = []
    for m, (excluded, reason, chart_side) in zip(measurements, decisions):
        if anchors:
            pos = bisect_left(anchor_indices, m.raw_index)
            window = anchors[max(0, pos - 9):min(len(anchors), pos + 9)]
            nearest = sorted(window, key=lambda a: abs(a.raw_index - m.raw_index))[:9]
            local = median(a.gutter for a in nearest)
        else:
            local = .5
        repaired = m.confidence < 6 or (m.confidence < 12 and abs(m.gutter - local) > .035)
        gutter = local if repaired else m.gutter
        w, h = m.width, m.height
        x0, y0, x1, y1 = m.sheet
        light = False
        if use_light:
            ls = m.light_sheet
            if not (ls and abs((ls[2] - ls[0]) - light_width) <= .08 * light_width):
                ls = light_box
            x0, y0, x1, y1 = max(0, ls[0]), max(0, ls[1]), min(w, ls[2]), min(h, ls[3])
            light = x1 - x0 >= 2 and y1 - y0 >= 2
            if not light:
                x0, y0, x1, y1 = m.sheet
        if x1 - x0 < 2:
            raise ValueError(f"source page {m.raw_index + 1} is too narrow to split")
        ws = m.white_sheet
        if (reason != "leaf" and not m.has_bed and not light and ws
                and ws[2] - ws[0] >= WHITE_SPREAD_MIN * w and ws[3] - ws[1] >= WHITE_SPREAD_MIN * h):
            # A spread that leaves only a little dark border: crop it like a
            # bed. A smaller white area is more likely a page with a dark
            # picture at its edge than paper on a bed.
            x0, y0, x1, y1 = ws
            light = True
        if reason == "leaf":
            # The whole sheet is the page; its page-block edge may lie on
            # either side (split_spreads trims both).
            if m.white_sheet:
                x0, y0, x1, y1 = m.white_sheet
            if m.has_bed or light or m.white_sheet:
                inset = max(1, round(h * .005))
                x0, x1 = min(x0 + inset, x1 - 1), max(x1 - inset, x0 + 1)
                y0, y1 = min(y0 + inset, y1 - 1), max(y1 - inset, y0 + 1)
            if ndl_stamp:
                y1 = min(y1, max(1, h - round(.027 * w)))
                y0 = min(y0, y1 - 1)
            side = "R" if order == "rtl" else "L"
            result.append(Spread(m, .5, False, None, None, ((side, (x0, y0, x1, y1)),), leaf=True))
            continue
        single = chart_side or excluded
        book_half = (m.left if single == "R" else m.right) if single else None
        # If bright-thresholding missed a dark/gray cover (e.g. 3046010 p1 where only
        # the white call-number label lit up, coverage < 0.45), fall back to the full
        # half-frame instead of cropping the cover down to the label.
        use_half_box = bool(single and m.has_bed and book_half is not None and book_half.coverage >= 0.45)
        if use_half_box:
            x0, y0, x1, y1 = book_half.box
            gutter = (x1 if single == "R" else x0) / w
        elif single and m.has_bed:
            x0, y0, x1, y1 = 0, 0, w, h
            gutter = local
        inset = max(1, round(h * .005))
        if (m.has_bed or light) and (not single or use_half_box):
            x0, x1 = min(x0 + inset, x1 - 1), max(x1 - inset, x0 + 1)
            y0, y1 = min(y0 + inset, y1 - 1), max(y1 - inset, y0 + 1)
        safe_bottom = h
        if ndl_stamp:
            # The NDL download stamp is placed on the scanner bed at a fixed
            # offset proportional to raster width: e.g. 12155404 p1 and
            # 3046010 p1 have different heights but the same bottom band.
            safe_bottom = max(1, h - round(.027 * w))
            y1 = min(y1, safe_bottom)
            y0 = min(y0, y1 - 1)
        cut = min(x1 - 1, max(x0 + 1, round(gutter * w)))
        dpi = m.dpi or h * .005 * 25.4
        overlap = round(options.gutter_overlap_mm * dpi / 25.4)
        if single:
            book = (x0, y0, x1, y1)
            chart = ((max(0, round(gutter * w) - overlap), 0, w, safe_bottom)
                     if single == "R" else
                     (0, 0, min(w, round(gutter * w) + overlap), safe_bottom))
            if not use_half_box:
                book = (x0, y0, cut, y1) if single == "R" else (cut, y0, x1, y1)
            boxes = {single: chart, ("L" if single == "R" else "R"): book}
        else:
            boxes = {"R": (max(x0, cut - overlap), y0, x1, y1),
                     "L": (x0, y0, min(x1, cut + overlap), y1)}
        sides = ("R", "L") if order == "rtl" else ("L", "R")
        pages = tuple((side, boxes[side]) for side in sides if side != excluded)
        result.append(Spread(m, gutter, repaired and not single, excluded, reason, pages))
    return result


def _rescale_box(box: tuple[int, int, int, int], sx: float, sy: float) -> tuple[int, int, int, int]:
    return (round(box[0] * sx), round(box[1] * sy), round(box[2] * sx), round(box[3] * sy))


def _rescale_measurement(m: Measurement, w: int, h: int, dpi: float | None) -> Measurement:
    """Scale analysis-resolution coordinates back to the original raster size."""
    if m.width == w and m.height == h:
        return m if m.dpi == dpi else replace(m, dpi=dpi)
    if m.width <= 0 or m.height <= 0:
        return replace(m, width=w, height=h, dpi=dpi)
    sx, sy = w / m.width, h / m.height
    return replace(
        m,
        width=w,
        height=h,
        dpi=dpi,
        sheet=_rescale_box(m.sheet, sx, sy),
        left=replace(m.left, box=_rescale_box(m.left.box, sx, sy)),
        right=replace(m.right, box=_rescale_box(m.right.box, sx, sy)),
        light_sheet=_rescale_box(m.light_sheet, sx, sy) if m.light_sheet is not None else None,
        white_sheet=_rescale_box(m.white_sheet, sx, sy) if m.white_sheet is not None else None,
    )


def inspect_source(path: str, options: SpreadOptions, *, exact_frame: bool = False) -> list[Spread]:
    """Build a whole-document plan without retaining the source rasters."""
    mode = options.layout_mode
    if mode == "single":
        return []
    sizes = pdf_page_sizes(path)
    if mode == "auto" and sizes:
        if sum(w / h >= AUTO_MIN_ASPECT for w, h in sizes) < .60 * len(sizes):
            return []
    ndl_stamp = False
    if sizes:
        from .source import OCR_DPI, _PDFIUM_LOCK, _can_extract_single_image

        orig_meta: dict[int, tuple[int, int, float | None]] = {}
        with open_source(path) as src:
            with _PDFIUM_LOCK:
                metadata = src._doc.get_metadata_dict()
                ndl_stamp = "dl.ndl.go.jp/pid/" in metadata.get("Keywords", "")
                for i in range(len(src)):
                    page = src._doc[i]
                    try:
                        pw_pt, ph_pt = page.get_size()
                        rotation = page.get_rotation() % 360
                        cand = _can_extract_single_image(page, exact_frame=exact_frame)
                        dims = None
                        if cand is not None:
                            img_obj, ctm_rot = cand
                            try:
                                iw, ih = img_obj.get_size()
                                if (rotation + ctm_rot) % 180 == 90:
                                    iw, ih = ih, iw
                                if iw > 0 and ih > 0:
                                    odpi = (iw / (pw_pt / 72.0)) if pw_pt else None
                                    dims = (iw, ih, odpi)
                            except Exception:
                                pass
                        if dims is None:
                            scale = OCR_DPI / 72.0
                            dims = (
                                max(1, round(pw_pt * scale)),
                                max(1, round(ph_pt * scale)),
                                float(OCR_DPI),
                            )
                        orig_meta[i] = dims
                    finally:
                        page.close()
            # These NDL downloads wrap the pixel raster at 96 DPI for screen viewing
            # without recording scanner resolution. A nominal 300 DPI yields a book
            # sized PDF and avoids treating a single leaf as a poster at export.
            measurements = []
            for ref, original, _, _ in src.load_page(
                prepare_ocr=False, max_width=ANALYSIS_WIDTH,
            ):
                ow, oh, odpi = orig_meta[ref.raw_page_index]
                eff_dpi = 300.0 if ndl_stamp and odpi == 96 else odpi
                m = measure(ref, original, eff_dpi)
                measurements.append(_rescale_measurement(m, ow, oh, eff_dpi))
        return plan_spreads(measurements, options, ndl_stamp=ndl_stamp)

    measurements = [measure(ref, original, dpi)
                    for ref, original, _, dpi in
                    load_page(path, exact_frame=exact_frame, prepare_ocr=False)]
    return plan_spreads(measurements, options, ndl_stamp=ndl_stamp)


def detect_fore_edge_trims(img: np.ndarray, spread_side: str) -> tuple[int, int, int, int]:
    """Detect paper-edge stripe/shadow bands on fore-edge, top, and bottom of a split page.

    Returns (trim_left, trim_top, trim_right, trim_bottom) in pixels. Never trims the
    gutter side and stops before glyph-like connected components so text and folios stay intact.
    A single leaf ("LR") has no gutter, so both sides are scanned.
    """
    if spread_side not in ("L", "R", "LR"):
        return (0, 0, 0, 0)
    from .geometry.margin import ink_threshold

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    if h < 100 or w < 100:
        return (0, 0, 0, 0)

    interior = gray[int(0.1 * h):int(0.9 * h), int(0.1 * w):int(0.9 * w)]
    if interior.dtype == np.uint8:
        cs = np.cumsum(np.bincount(interior.ravel(), minlength=256))
        pos = 0.75 * (interior.size - 1)
        lo_idx = int(pos)
        frac = pos - lo_idx
        v_lo = int(np.searchsorted(cs, lo_idx + 1))
        if frac == 0.0 or lo_idx + 1 >= interior.size:
            paper_med = float(v_lo)
        else:
            v_hi = int(np.searchsorted(cs, lo_idx + 2))
            paper_med = v_lo + frac * (v_hi - v_lo)
    else:
        paper_med = float(np.percentile(interior, 75))
    thr = min(ink_threshold(gray), max(120, int(paper_med - 28)))

    def _scan_side(axis: int, from_end: bool, max_trim: int) -> int:
        if max_trim <= 0:
            return 0
        scan_w = min(max_trim * 2, w if axis == 0 else h)
        if axis == 0:
            raw_ext = gray[:, w - scan_w:w] if from_end else gray[:, :scan_w]
            if from_end:
                raw_ext = raw_ext[:, ::-1]
            cross_len = h
        else:
            raw_ext = gray[h - scan_w:h, :] if from_end else gray[:scan_w, :]
            if from_end:
                raw_ext = raw_ext[::-1, :]
            cross_len = w

        # Threshold only the outer strip instead of the entire full-res page.
        ext_band = np.ascontiguousarray((raw_ext <= thr).astype(np.uint8))
        band = ext_band[:, :max_trim] if axis == 0 else ext_band[:max_trim, :]

        if axis == 0:
            counts = band.sum(axis=0)
            has_any = counts > 0
            first = np.argmax(band, axis=0)
            last = cross_len - 1 - np.argmax(band[::-1, :], axis=0)
        else:
            counts = band.sum(axis=1)
            has_any = counts > 0
            first = np.argmax(band, axis=1)
            last = cross_len - 1 - np.argmax(band[:, ::-1], axis=1)
        df = counts / cross_len
        sf = np.where(has_any, (last - first + 1) / cross_len, 0.0)
        is_stripe = has_any & (((df >= 0.005) & (sf >= 0.25)) | (df >= 0.08))

        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ext_band, connectivity=8)
        barrier = max_trim
        if n_cc > 1:
            st = stats[1:]
            depth0 = st[:, cv2.CC_STAT_LEFT if axis == 0 else cv2.CC_STAT_TOP]
            depth_span = st[:, cv2.CC_STAT_WIDTH if axis == 0 else cv2.CC_STAT_HEIGHT]
            along_span = st[:, cv2.CC_STAT_HEIGHT if axis == 0 else cv2.CC_STAT_WIDTH]
            area = st[:, cv2.CC_STAT_AREA]
            min_glyph = max(7, round(0.003 * max(h, w)))
            aspect = depth_span / np.maximum(1, along_span)
            cand_mask = (
                (depth0 > 2)
                & (along_span >= min_glyph)
                & (depth_span >= min_glyph)
                & (area >= 50)
                & (aspect >= 0.25)
                & (aspect <= 4.0)
            )
            if cand_mask.any():
                non_stripe_cs = np.concatenate(([0], np.cumsum(~is_stripe)))
                c_d0 = depth0[cand_mask]
                c_dend = np.minimum(max_trim, c_d0 + depth_span[cand_mask])
                c_d0_clamped = np.minimum(c_d0, max_trim)
                all_stripe = (
                    (c_d0 < max_trim)
                    & ((non_stripe_cs[c_dend] - non_stripe_cs[c_d0_clamped]) == 0)
                )
                blocking = c_d0[~all_stripe]
                if blocking.size:
                    barrier = min(barrier, max(0, int(blocking.min()) - 4))

        limit = min(max_trim, barrier)
        if limit <= 0:
            return 0

        trim = 0
        gap = 0
        max_gap = max(12, round(0.008 * (w if axis == 0 else h)))
        seen_edge = False
        for d in range(limit):
            if is_stripe[d]:
                seen_edge = True
                gap = 0
                trim = d + 1
            else:
                if seen_edge:
                    gap += 1
                    if gap > max_gap:
                        break
                elif d > max_gap:
                    break
        return trim

    max_x = round(0.05 * w)
    max_y = round(0.04 * h)
    tl = _scan_side(0, False, max_x) if "L" in spread_side else 0
    tr = _scan_side(0, True, max_x) if "R" in spread_side else 0
    tt = _scan_side(1, False, max_y)
    tb = _scan_side(1, True, max_y)
    return (tl, tt, tr, tb)


def split_spreads(loaded: Iterable[LoadedPage], plan: list[Spread]) -> Iterator[LoadedPage]:
    """Expand selected frames while indexing them in the complete book's order."""
    by_raw = {}
    logical = 0
    for spread in plan:
        by_raw[spread.measurement.raw_index] = (logical, spread.pages, spread.measurement.dpi,
                                                spread.leaf)
        logical += len(spread.pages)
    for ref, original, _, _ in loaded:
        first, halves, dpi, leaf = by_raw[ref.raw_page_index]
        for index, (side, crop) in enumerate(halves, first):
            split_ref = replace(ref, page_index=index, source_page_index=ref.raw_page_index,
                                spread_side=side, paper=list(crop))
            page = orient(original, split_ref)
            tl, tt, tr, tb = detect_fore_edge_trims(page, "LR" if leaf else side)
            if tl or tt or tr or tb:
                x0, y0, x1, y1 = crop
                trimmed = (x0 + tl, y0 + tt, x1 - tr, y1 - tb)
                if trimmed[2] - trimmed[0] >= 2 and trimmed[3] - trimmed[1] >= 2:
                    split_ref = replace(split_ref, paper=list(trimmed))
                    if (
                        not split_ref.rotate
                        and x0 >= 0
                        and y0 >= 0
                        and x1 <= original.shape[1]
                        and y1 <= original.shape[0]
                    ):
                        ph, pw = page.shape[:2]
                        page = np.ascontiguousarray(page[tt:ph - tb, tl:pw - tr])
                    else:
                        page = orient(original, split_ref)
            # Downsample after cropping so pixels outside the paper cannot
            # bleed into the raster passed to the OCR engine.
            ocr, split_ref.ocr_scale = _downscale_for_ocr(page, dpi)
            yield split_ref, page, ocr, dpi

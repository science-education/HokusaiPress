"""Detect translucent marker ribbons and restore the paper and ink beneath them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor

import cv2
import numpy as np

from .geometry.margin import ink_threshold

_FAST_SCAN_DPI = 45.0
_ANALYSIS_DPI = 135.0
_GAMMA_BOUNDS = (0.35, 2.80)
_SQUARE = np.ones((3, 3), np.uint8)


@dataclass(frozen=True)
class HighlighterResult:
    """Gate decision and work area in full-resolution output coordinates."""

    detected: bool = False
    mask: np.ndarray | None = None
    origin: tuple[int, int] = (0, 0)
    hues_deg: tuple[int, ...] = ()


def _ellipse(radius_mm: float, pixels_per_mm: float) -> np.ndarray:
    radius = max(1, round(radius_mm * pixels_per_mm))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _normalize_lut(paper: np.ndarray) -> np.ndarray:
    values = np.arange(256, dtype=np.uint16).reshape(-1, 1, 1)
    return np.minimum(values * 255 // paper, 255).astype(np.uint8)


def _normalize(bgr: np.ndarray, paper: np.ndarray) -> np.ndarray:
    if bgr.size == 0:
        return np.empty_like(bgr)
    lut = _normalize_lut(paper)
    if bgr.ndim == 2:
        return cv2.LUT(bgr.reshape(-1, 1, 3), lut).reshape(-1, 3)
    return cv2.LUT(bgr, lut)


def _extrema(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # OpenCV reduces three channels with vector operations on contiguous rows.
    blue, green, red = cv2.split(bgr)
    return cv2.max(cv2.max(blue, green), red), cv2.min(cv2.min(blue, green), red)


def _exclude(mask: np.ndarray, boxes: Sequence[tuple], sx: float, sy: float,
             x_offset: int = 0, y_offset: int = 0) -> None:
    h, w = mask.shape
    for x0, y0, x1, y1, *_ in boxes:
        left, top = max(0, floor(x0 * sx) - x_offset), max(0, floor(y0 * sy) - y_offset)
        right, bottom = min(w, ceil(x1 * sx) - x_offset), min(h, ceil(y1 * sy) - y_offset)
        if right > left and bottom > top:
            mask[top:bottom, left:right] = 0


def _gate_seed(norm: np.ndarray, chroma: np.ndarray, mx: np.ndarray,
               gray: np.ndarray) -> np.ndarray:
    blue, green, red = cv2.split(norm)
    red_ink = (red == mx) & (gray < 170) & (np.abs(blue.astype(np.int16) - green) < chroma * 0.20)
    return ((chroma >= 34) & (mx >= 220) & (gray >= 165) & ~red_ink).astype(np.uint8)


def _exclude_color_streaks(seed: np.ndarray, chroma: np.ndarray) -> None:
    # ADF artifacts can run down nearly the entire page at one x-coordinate
    # (img20260421_0004 p166), even if only a few segments survive the gate.
    streaks = np.mean(chroma >= 26, axis=0) >= 0.85
    seed[:, streaks] = 0


def _dark_ink_near(labels: np.ndarray, index: int, box: tuple[int, int, int, int],
                   norm: np.ndarray, gray: np.ndarray, mm: float) -> float:
    """Fraction of black-ink pixels in a 0.5 mm ring around one component."""
    x, y, w, h = box
    r = max(1, round(0.5 / mm))
    y0, x0 = max(0, y - r), max(0, x - r)
    y1, x1 = min(labels.shape[0], y + h + r), min(labels.shape[1], x + w + r)
    member = (labels[y0:y1, x0:x1] == index).astype(np.uint8)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = (cv2.dilate(member, disk) != 0) & (member == 0)
    dark = ring & (gray[y0:y1, x0:x1] < 140) & (norm[y0:y1, x0:x1].max(axis=2) < 170)
    return np.count_nonzero(dark) / max(1, np.count_nonzero(ring))


def _marker_components(
    mask: np.ndarray, seed: np.ndarray, norm: np.ndarray, gray: np.ndarray, mm: float,
    min_area_mm2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate marker bands and marked text blocks from printed color."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    accepted = np.zeros(n, dtype=bool)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        length, thickness = max(w, h), min(w, h)
        if (area * mm**2 < min_area_mm2 or length * mm < 5
                or w >= mask.shape[1] * 0.95 or h >= mask.shape[0] * 0.95):
            continue
        roi = np.s_[y:y+h, x:x+w]
        member = labels[roi] == i
        dye = member & (seed[roi] != 0)
        if np.count_nonzero(dye) < max(3, 0.04 * area):
            continue
        # Ink inside the band's bounding box can split the seed even after
        # closing, especially in short annotations and multicolumn text.
        inner = cv2.erode(cv2.dilate(member.astype(np.uint8), _SQUARE), _SQUARE)
        ink = (gray[roi] < 140) & (inner != 0)
        has_ink = np.count_nonzero(ink) >= 0.025 * area
        # A periwinkle printed glyph can itself have bright pixels that
        # bridge into short bands (img20260421_0005 p1). The dark interior of
        # its blue glyphs also differs from black text beneath a marker.
        ink_colors = norm[roi][ink]
        dark_ink = np.count_nonzero(np.max(ink_colors, axis=1) < 170)
        # A marker lays translucent dye over or right under the black text it
        # marks. Printed color does not: a colored label, rule or running-head
        # band keeps clear of black text, and colored type leaves most of its
        # blob off the dye. Hairline rules are thinner than any marker stroke
        # (img20260427_0010 labels and rules vs the bands and underlines of
        # img20260423_0001).
        if (thickness * mm < 1.0 or np.count_nonzero(dye) < 0.5 * area
                or (dark_ink < 0.01 * area
                    and _dark_ink_near(labels, i, (x, y, w, h), norm, gray, mm) < 0.01)):
            continue
        if dark_ink < max(2, 0.025 * area):
            blue, green, red = norm[roi][dye].astype(np.int16).T
            blue_range = blue - np.minimum(green, red)
            periwinkle = ((blue > green) & (blue > red)
                          & (np.abs(green - red) < 0.24 * blue_range))
            if np.mean(periwinkle) >= 0.5:
                continue
        if thickness * mm >= 7:
            # Broad fields need text and uneven edges. A solid rectangular
            # rule or panel can contain dark print but has straight borders.
            edge_fill = min(member[0].mean(), member[-1].mean(),
                            member[:, 0].mean(), member[:, -1].mean())
            if not has_ink or edge_fill >= 0.80:
                continue
            if thickness * mm >= 12 and length < 1.35 * thickness:
                # The scan of img20260423_0001 p78 includes an opaque,
                # rotated label at the edge of the page.
                _, (rw, rh), _ = cv2.minAreaRect(cv2.findNonZero(member.astype(np.uint8)))
                if area >= 0.80 * (rw + 1) * (rh + 1):
                    continue
        elif length < 2 * thickness and not has_ink:
            continue
        accepted[i] = True
    return labels, stats, accepted


def _fast_gate(bgr: np.ndarray, dpi: float, protected_boxes: Sequence[tuple]) -> np.ndarray | None:
    if bgr.ndim != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) < 3:
        return None
    h, w = bgr.shape[:2]
    y, x = int(h * 0.04), int(w * 0.04)
    stride = max(2, round(dpi / _FAST_SCAN_DPI))
    # Align the lattice with the trim so protection can use conservative bounds.
    x, y = ceil(x / stride) * stride, ceil(y / stride) * stride
    sub = bgr[y:h-y:stride, x:w-x:stride]
    if min(sub.shape[:2]) < 3:
        return None
    permitted = np.ones(sub.shape[:2], np.uint8)
    _exclude(permitted, protected_boxes, 1 / stride, 1 / stride, x // stride, y // stride)
    return _gate_sample(sub, permitted, 25.4 * stride / dpi)


def _gate_sample(sub: np.ndarray, permitted: np.ndarray, mm: float) -> np.ndarray | None:
    mx, mn = _extrema(sub)
    neutral = sub[(mx >= 210) & (mx - mn <= 22) & (permitted != 0)]
    if not neutral.size:
        return None
    paper = np.array([np.searchsorted(np.bincount(c, minlength=256).cumsum(),
                                     ceil(len(c) * 0.75)) for c in neutral.T], dtype=np.uint16)
    values = np.arange(256, dtype=np.uint16).reshape(-1, 1, 1)
    lut = np.minimum(values * 255 // paper, 255).astype(np.uint8)
    norm = cv2.LUT(sub, lut)
    mx, mn = _extrema(norm)
    chroma = mx - mn
    # Color editions can carry both pale panels and bright colored labels
    # (img20260427_0010 p20, p175, p207). A page-wide chromatic running
    # head is a cue to retain the printed palette, including those labels.
    top = chroma[:max(1, round(chroma.shape[0] * 0.12))]
    wide_rows = np.mean(top >= 26, axis=1) >= 0.72
    row_count = max(1, ceil(1.5 / mm))
    if len(wide_rows) >= row_count and np.any(
        np.convolve(wide_rows.astype(np.uint8), np.ones(row_count, np.uint8),
                    mode="valid") == row_count
    ):
        return None
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    seed = _gate_seed(norm, chroma, mx, gray) & permitted
    _exclude_color_streaks(seed, chroma)
    if not cv2.countNonZero(seed):
        return None
    bands = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, _SQUARE)
    bands = cv2.morphologyEx(bands, cv2.MORPH_OPEN, _SQUARE) & permitted
    if np.count_nonzero(bands) * mm**2 >= 1.5:
        _, _, accepted = _marker_components(bands, seed, norm, gray, mm, 1.5)
        if np.any(accepted):
            return paper
    return None


def detect_highlighter_fast(bgr: np.ndarray, dpi: float, *,
                            protected_boxes: Sequence[tuple] = ()) -> bool:
    """Return whether the sampled page contains a plausible marker ribbon."""
    return _fast_gate(bgr, dpi, protected_boxes) is not None


def _find_ribbons(norm: np.ndarray, ppm: float, protected_boxes: Sequence[tuple],
                  sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
    mx, mn = _extrema(norm)
    chroma = mx - mn
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    strong = ((chroma >= 32) & (mx >= 215) & (gray >= 165)).astype(np.uint8)
    _exclude_color_streaks(strong, chroma)
    _exclude(strong, protected_boxes, sx, sy)
    bridge = _ellipse(0.55, ppm)
    bridged = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, bridge)
    _exclude(bridged, protected_boxes, sx, sy)
    radius = cv2.distanceTransform(bridged, cv2.DIST_L2, 3)
    anchor = _gate_seed(norm, chroma, mx, gray) & strong
    labels, stats, accepted = _marker_components(bridged, anchor, norm, gray, 1 / ppm, 4.0)
    for i in np.flatnonzero(accepted):
        x, y, w, h, area = stats[i]
        roi = np.s_[y:y+h, x:x+w]
        member = labels[roi] == i
        accepted[i] = (radius[roi][member].max() >= 0.60 * ppm
                       and np.percentile(gray[roi][member & (strong[roi] != 0)], 75) >= 175)
    ribbon = accepted[labels].astype(np.uint8)
    fringe = (cv2.dilate(ribbon, bridge) != 0) & (chroma >= 8) & (mx >= 70)
    work = cv2.dilate(ribbon | fringe, _ellipse(0.45, ppm))
    _exclude(work, protected_boxes, sx, sy)
    support = (ribbon != 0) & (strong != 0) & (mx >= 225)
    return work, support


def _undo_dye(bgr: np.ndarray, paper: np.ndarray, dye: np.ndarray,
              mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = _normalize(bgr[mask], paper).astype(np.float32)
    background = dye[mask]
    delta = background.max(axis=1, keepdims=True) - background
    observed = pts.max(axis=1, keepdims=True) - pts
    alpha = np.clip(np.sum(observed * delta, axis=1)
                    / (np.sum(delta * delta, axis=1) + 1e-4), 0.0, 2.2)
    # A chromatic residual orthogonal to the dye belongs to printed ink.
    residual = np.max(np.abs(observed - alpha[:, None] * delta), axis=1)
    colored_ink = (residual > 22) & (residual > 0.35 * observed.max(axis=1))
    trans = np.exp(alpha[:, None] * np.log(np.clip(background / 255, 0.15, 0.975)))
    corrected = np.minimum(pts / trans, 255)
    neutral = cv2.cvtColor(_normalize(bgr, paper), cv2.COLOR_BGR2GRAY)
    middle = corrected.sum(axis=1) - corrected.max(axis=1) - corrected.min(axis=1)
    neutral[mask] = np.rint(middle).clip(0, 255).astype(np.uint8)
    editable = mask.copy()
    editable[mask] = ~colored_ink
    return neutral, editable


def measure_glyph_stroke_width(ink: np.ndarray, dpi: float,
                               allowed: np.ndarray) -> tuple[float, int]:
    """Measure median hydraulic width and count fully contained body glyphs."""
    ppm = dpi / 25.4
    ink = ink.astype(np.uint8, copy=False)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    w, h, area = stats[:, 2:5].T.astype(np.float64)
    fill = area / np.maximum(1, w * h)
    selected = ((w >= 1.2 * ppm) & (h >= 1.2 * ppm)
                & (w <= 6.5 * ppm) & (h <= 6.5 * ppm)
                & (area >= 0.35 * ppm**2) & (area <= 28 * ppm**2)
                & (fill >= 0.08) & (fill <= 0.78))
    selected[0] = False
    rejected = np.zeros(n, dtype=bool)
    rejected[labels[(ink != 0) & (allowed == 0)]] = True
    selected[rejected] = False
    if not np.any(selected):
        return 0.0, 0
    boundary = ink - cv2.erode(ink, _SQUARE, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    perimeter = np.bincount(labels[boundary != 0], minlength=n)
    widths = 2 * area[selected] / perimeter[selected]
    return float(np.median(widths)), len(widths)


def _stroke_gamma(bgr: np.ndarray, roi: tuple, luminance: np.ndarray,
                  editable: np.ndarray, mask: np.ndarray, paper: np.ndarray,
                  protected_boxes: Sequence[tuple], dpi: float, adjust: float,
                  auto: bool, book_valley: int | None) -> float:
    lo, hi = _GAMMA_BOUNDS
    fallback = float(np.exp(np.clip(2.2 * adjust, np.log(lo), np.log(hi))))
    if not auto:
        return fallback
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    paper_gray = int(cv2.cvtColor(paper.astype(np.uint8).reshape(1, 1, 3),
                                  cv2.COLOR_BGR2GRAY)[0, 0])
    # Use 300 DPI for both populations, bounding memory and dilation cost at high output DPI.
    px = min(1.0, 300.0 / dpi)
    h, w = gray.shape
    sw, sh = max(1, round(w * px)), max(1, round(h * px))
    sx, sy = sw / w, sh / h
    eff_dpi = dpi * px
    gray[roi][editable] = np.rint(luminance[editable] * (paper_gray / 255)).astype(np.uint8)
    if px < 1.0:
        gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    y0, x0 = roi[0].start, roi[1].start
    y1, x1 = roi[0].stop, roi[1].stop
    sy0 = max(0, int(round(y0 * sy)))
    sx0 = max(0, int(round(x0 * sx)))
    sy1 = min(sh, max(sy0 + 1, int(round(y1 * sy))))
    sx1 = min(sw, max(sx0 + 1, int(round(x1 * sx))))
    if px < 1.0:
        mask_s = cv2.resize(mask.astype(np.uint8), (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST)
        editable_s = cv2.resize(editable.astype(np.uint8), (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST)
    else:
        mask_s = mask.astype(np.uint8)
        editable_s = editable.astype(np.uint8)
    plain = np.ones((sh, sw), dtype=np.uint8)
    plain[sy0:sy1, sx0:sx1] = 1 - cv2.dilate(mask_s, _ellipse(0.55, eff_dpi / 25.4))
    _exclude(plain, protected_boxes, sx, sy)
    marked = np.zeros((sh, sw), dtype=np.uint8)
    marked[sy0:sy1, sx0:sx1] = editable_s
    if not np.any(marked):
        return fallback
    threshold = ink_threshold(gray, book_valley)
    binary = gray <= threshold
    width, count = measure_glyph_stroke_width(binary, dpi * px, plain)
    if count < 25:
        return fallback
    # Preserve one row of real context at each band boundary so any glyph
    # crossing out of the mask is rejected. A blank row separates distant bands.
    rows = np.any(marked, axis=1)
    context = rows.copy()
    context[1:] |= rows[:-1]
    context[:-1] |= rows[1:]
    boundaries = np.flatnonzero(np.diff(np.r_[False, context, False]))
    indices = np.concatenate([np.r_[np.arange(top, bottom), -1]
                              for top, bottom in boundaries.reshape(-1, 2)])[:-1]
    columns = np.flatnonzero(np.any(marked, axis=0))
    cols = slice(max(0, columns[0] - 1), columns[-1] + 2)
    sample = gray[indices, cols]
    allowed = marked[indices, cols]
    sample[indices == -1] = 255
    allowed[indices == -1] = 0
    target = width * (1 + adjust)
    baseline, count = measure_glyph_stroke_width(sample <= threshold, dpi * px, allowed)
    if count < 3:
        return fallback
    # A marked caption can use a different font from the reference body
    # text (img20260423_0001 p76). Bound the feedback around the requested
    # correction so a font mismatch cannot bleach the caption's ink cores.
    lower, upper = (0.65, 1.55) if count >= 40 else (0.85, 1.20)
    lo, hi = max(lo, lower * fallback), min(hi, upper * fallback)
    best_gamma, best_error = fallback, float("inf")
    if lo <= 1.0 <= hi:
        best_gamma, best_error = 1.0, abs(baseline - target)
    for _ in range(7):
        gamma = (lo + hi) / 2
        cutoff = paper_gray * (min(1.0, threshold / paper_gray) ** (1 / gamma))
        value, count = measure_glyph_stroke_width(
            sample <= np.where(allowed, cutoff, threshold), dpi * px, allowed)
        error = abs(value - target)
        if count >= 3 and error < best_error:
            best_gamma, best_error = gamma, error
        if value < target:
            lo = gamma
        else:
            hi = gamma
    return best_gamma


def remove_highlighter_two_stage(
    bgr: np.ndarray, dpi: float, *, protected_boxes: Sequence[tuple] = (),
    auto_calibrate_stroke: bool = True, stroke_adjust: float = 0.0,
    book_valley: int | None = None,
) -> HighlighterResult:
    """Restore marker bands in-place, returning their mask and measured hues."""
    paper = _fast_gate(bgr, dpi, protected_boxes)
    if paper is None:
        return HighlighterResult()
    h, w = bgr.shape[:2]
    scale = min(1.0, _ANALYSIS_DPI / dpi)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    sx, sy = sw / w, sh / h
    norm = _normalize(cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA), paper)
    ppm = dpi * scale / 25.4
    work, support = _find_ribbons(norm, ppm, protected_boxes, sx, sy)
    if not np.any(support):
        return HighlighterResult(detected=True)
    x, y, rw, rh = cv2.boundingRect(work)
    pad = ceil(0.55 * dpi / 25.4) + 2
    x0, y0 = max(0, floor(x / sx) - pad), max(0, floor(y / sy) - pad)
    x1, y1 = min(w, ceil((x + rw) / sx) + pad), min(h, ceil((y + rh) / sy) + pad)
    roi = np.s_[y0:y1, x0:x1]
    xx = (np.arange(x0, x1, dtype=np.float32) + 0.5) * sx - 0.5
    yy = (np.arange(y0, y1, dtype=np.float32) + 0.5) * sy - 0.5
    mask = work[np.rint(yy).astype(int)[:, None], np.rint(xx).astype(int)]
    _exclude(mask, protected_boxes, 1, 1, x0, y0)
    mask = mask.astype(bool)
    if not np.any(mask):
        return HighlighterResult(detected=True)
    weights = support.astype(np.float32)
    sigma = 1.2 * ppm
    den = cv2.GaussianBlur(weights, (0, 0), sigma)
    num = cv2.GaussianBlur(norm * weights[:, :, None], (0, 0), sigma)
    dye = np.divide(num, den[:, :, None], out=np.full_like(num, 255),
                    where=den[:, :, None] > 1e-6)
    neutral = np.empty(mask.shape, dtype=np.uint8)
    editable = np.empty(mask.shape, dtype=bool)
    # Bound the full-resolution float temporaries even when notes span the page.
    for start in range(0, len(yy), 128):
        rows = slice(start, start + 128)
        map_x, map_y = np.meshgrid(xx, yy[rows])
        local_dye = cv2.remap(dye, map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        neutral[rows], editable[rows] = _undo_dye(bgr[roi][rows], paper, local_dye, mask[rows])
    blur = cv2.GaussianBlur(neutral, (0, 0), 0.85 * dpi / 300)
    luminance = cv2.addWeighted(neutral, 1.20, blur, -0.20, 0)
    if np.any(editable):
        gamma = _stroke_gamma(bgr, roi, luminance, editable, mask, paper, protected_boxes,
                              dpi, stroke_adjust, auto_calibrate_stroke, book_valley)
        cal = (luminance[editable].astype(np.float32) / 255) ** gamma * 255
        t = np.clip((cal - 234) / 21, 0, 1)
        cal += (255 - cal) * t * t * (3 - 2 * t)
        bgr[roi][editable] = np.rint(cal[:, None] * (paper / 255)).astype(np.uint8)
    hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
    histogram = np.bincount(hsv[:, :, 0][support] // 10, minlength=18)
    hues = tuple(int(20 * i + 10) for i in np.flatnonzero(histogram >= histogram.max() * 0.15))
    return HighlighterResult(True, mask, (x0, y0), hues)

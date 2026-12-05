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


def _normalize(bgr: np.ndarray, paper: np.ndarray) -> np.ndarray:
    return np.minimum(bgr.astype(np.uint16) * 255 // paper, 255).astype(np.uint8)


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
    # The blue running heads on img20260427_0010 (p3 onward) have a lower
    # peak channel, and its pastel panels have lower chroma than the marker
    # paper between glyphs on img20260423_0001 p11 and p31.
    blue, green, red = cv2.split(norm)
    red_ink = (red == mx) & (np.abs(blue.astype(np.int16) - green) < chroma * 0.20)
    return ((chroma >= 48) & (mx >= 245) & (gray >= 162) & ~red_ink).astype(np.uint8)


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
    mm = 25.4 * stride / dpi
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
    if not cv2.countNonZero(seed):
        return None
    bands = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, _SQUARE)
    bands = cv2.morphologyEx(bands, cv2.MORPH_OPEN, _SQUARE) & permitted
    if np.count_nonzero(bands) * mm**2 >= 1.5:
        _, _, stats, _ = cv2.connectedComponentsWithStats(bands)
        wd, ht, area = stats[1:, 2:5].T
        length, thickness = np.maximum(wd, ht), np.minimum(wd, ht)
        panels = (thickness * mm >= 7) & (area >= 0.75 * wd * ht)
        if np.any((area * mm**2 >= 1.5) & (length * mm >= 5)
                  & (length >= 2 * thickness) & ~panels
                  & (wd < bands.shape[1] * 0.95) & (ht < bands.shape[0] * 0.95)):
            return paper
    return None


def detect_highlighter_fast(bgr: np.ndarray, dpi: float, *,
                            protected_boxes: Sequence[tuple] = ()) -> bool:
    """Return whether the sampled page contains a plausible marker ribbon."""
    return _fast_gate(bgr, dpi, protected_boxes) is not None


def _find_ribbons(norm: np.ndarray, ppm: float, protected_boxes: Sequence[tuple],
                  sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
    mx, mn = norm.max(axis=2), norm.min(axis=2)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    strong = ((mx - mn >= 32) & (mx >= 215) & (gray >= 165)).astype(np.uint8)
    _exclude(strong, protected_boxes, sx, sy)
    bridge = _ellipse(0.55, ppm)
    bridged = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, bridge)
    _exclude(bridged, protected_boxes, sx, sy)
    radius = cv2.distanceTransform(bridged, cv2.DIST_L2, 3)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bridged)
    anchor = _gate_seed(norm, mx - mn, mx, gray)
    accepted = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 4.0 * ppm**2:
            continue
        roi = np.s_[y:y+h, x:x+w]
        member = labels[roi] == i
        if radius[roi][member].max() < 0.60 * ppm:
            continue
        if np.count_nonzero(member & (anchor[roi] != 0)) < max(3, 0.04 * area):
            continue
        accepted[i] = np.percentile(gray[roi][member & (strong[roi] != 0)], 75) >= 175
    ribbon = accepted[labels].astype(np.uint8)
    fringe = (cv2.dilate(ribbon, bridge) != 0) & (mx - mn >= 8) & (mx >= 70)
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
    selected[np.unique(labels[(ink != 0) & (allowed == 0)])] = False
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
    # Use 300 DPI for both populations, bounding memory at high output DPI.
    px = min(1, 300 / dpi)
    h, w = gray.shape
    size = (max(1, round(w * px)), max(1, round(h * px)))
    plain = np.ones_like(gray)
    plain[roi] = 1 - cv2.dilate(mask.astype(np.uint8), _ellipse(0.55, dpi / 25.4))
    _exclude(plain, protected_boxes, 1, 1)
    marked = np.zeros_like(gray)
    marked[roi] = editable
    gray[roi][editable] = np.rint(luminance[editable] * (paper_gray / 255)).astype(np.uint8)
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    plain = cv2.resize(plain, size, interpolation=cv2.INTER_NEAREST)
    marked = cv2.resize(marked, size, interpolation=cv2.INTER_NEAREST)
    if not np.any(marked):
        return fallback
    threshold = ink_threshold(gray, book_valley)
    binary = gray <= threshold
    width, count = measure_glyph_stroke_width(binary, dpi * px, plain)
    if count < 25:
        return fallback
    y, x = np.nonzero(marked)
    crop = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    sample = gray[crop]
    allowed = marked[crop]
    target = width * (1 + adjust)
    baseline, count = measure_glyph_stroke_width(binary[crop], dpi * px, allowed)
    if count < 3:
        return fallback
    # A marked caption can use a different font from the reference body
    # text (img20260423_0001 p76). Bound the feedback around the requested
    # correction so a font mismatch cannot bleach the caption's ink cores.
    lo, hi = max(lo, 0.82 * fallback), min(hi, 1.24 * fallback)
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

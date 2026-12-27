"""Content box and margin normalization (margin v2, 2026-11-22).

Both produce parameters in ORIGINAL-image pixels:

1. content_ink_box(): every printed mark on the page, ScanTailor-style --
   all ink counts as content unless it is recognisably not print (scan
   surround touching the border, thin edge lines, dust in the outer band,
   isolated dots), plus the OCR/layout regions. The renderer whitens what
   lies outside, so this box must be inclusive.

2. normalize_margins(): one page size for the book, with the type area
   (版面) registered by writing direction and page parity. Long OCR lines
   estimate the type area. Trusted folios refine its position, while
   front and back matter can retain their proportional position on paper.

Shadow handling (remove_edge_shadows, region and cross-page bands) runs
before both. Earlier versions built the content box from OCR regions only
and anchored pages on the page number; both failed on real books (print
outside OCR regions whitened, misread page numbers pushing pages against the
edge) -- see docs/OCR_CONSOLIDATION_PLAN.md.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from ..model import Box, Deskew, Flag, Margin, RegionKind

SPECKLE_AREA_FRAC = 1e-5     # components smaller than this fraction are noise
NOMBRE_BAND_FRAC = 0.08      # top/bottom 8% of the page is the nombre band
NOMBRE_MAX_HEIGHT_FRAC = 0.04


# A shadow STARTS at the paper edge: measured on 9 books (tmp0613 + img20261121)
# every real one begins within 1.3% of the edge, while long thin marks that
# begin 4-14% in are print -- a heading band, the rule under a running head,
# the top border of a table, a band of white-on-black text -- and the old 15%
# window whitened them (img20260423_0001 p21/p127/p253, img20261121_0002 p268,
# 0013 p9).
SHADOW_EDGE_FRAC = 0.03
SHADOW_SIDE_FRAC = 0.5       # ... and runs >= half that side's length
SHADOW_THIN_FRAC = 0.15      # ... while staying thin (not a big figure)

# A binding/ADF shadow doesn't always run a clean >=50% of the side -- partial
# contact during the scan can leave it covering as little as ~15% (measured
# on real corpus pages: img20260427_0001 has a 1-6px line hugging the left
# edge at the SAME x across many pages, 15.6%-49.5% of page height). The
# SHADOW_SIDE_FRAC rule above misses these because requiring only "thin" at
# 15% width still risks eating real content. The fix is tightening the OTHER
# axis instead: within the truly extreme edge (not just outer 15%, but outer
# ~3% -- the scanner-bleed zone no real text ever starts in) a thin component
# is a shadow fragment regardless of how much of the side it covers.
EXTREME_EDGE_FRAC = 0.03
EXTREME_THIN_FRAC = 0.01
EXTREME_SIDE_FRAC = 0.12     # still need *some* length, to spare true speckle

# Binarization threshold for the bw output layer, shadow detection and the blank
# gate. Otsu finds the real ink/paper valley on a normal scan and must be used as
# is: on this ADF the text strokes span the ~130-218 gray band (they are NOT all
# darker than ~100), so the valley typically lands at 180-218. A fixed ceiling
# (the old min(Otsu, 130)) sat *below* that valley and dropped 38-53% of the ink
# on content pages -> faint, broken characters on every page, and it also blinded
# remove_edge_shadows to mid-gray shadow bands. Otsu is only untrustworthy in one
# regime: a near-blank page carrying nothing but show-through (裏移り) / shadow
# penumbra has no dark ink mode, so Otsu has nothing to lock onto and shoots up to
# ~250, which would turn that show-through black. Detect *that* regime by its
# signature -- a high Otsu AND essentially no genuinely dark pixels -- and only
# then clamp to INK_FLOOR so show-through is rejected and the blank gate can
# retire the page. Measured over 970 real pages: every inked page has Otsu <= 218
# with >= 1% of pixels darker than INK_FLOOR; the two show-through pages have
# Otsu ~250 with 0.000% that dark -- a clean, two-signal separation.
INK_VALLEY_MAX = 225        # Otsu above this *may* be a degenerate near-blank page
INK_FLOOR = 110             # ... confirmed if <0.1% of pixels are this dark; then
DARK_INK_MIN_FRAC = 0.001   #     only genuinely dark pixels count as ink
# When a document-wide valley is known (2-pass), a show-through page is one
# whose own Otsu sits well ABOVE the book's valley. The book's per-page Otsu is
# very stable (measured on tmp0613: std 2-9 within a book), so the book median
# is a robust valley and "own Otsu > book_valley + delta" is a cleaner
# show-through test than the standalone darkfrac magic below.
INK_SHOWTHROUGH_DELTA = 25


def document_ink_valley(grays) -> "int | None":
    """Robust per-document binarization valley: the median of each page's Otsu
    over an iterable of page grays. Used by the 2-pass binarization so a
    show-through page (no dark mode -> Otsu shoots high) can fall back to the
    book's normal valley instead of a fixed floor. None if no pages.

    Pages scanned as 1-bit (only 0 and 255) are left out: Otsu on them is 0,
    a valley with no meaning. A book scanned all 1-bit then got valley 0, so
    the resampled output kept only fully black pixels and strokes broke up;
    a book mixing 1-bit and color pages also got 0, and its color pages
    (Otsu ~100 > 0 + delta) clamped to 0 and came out blank
    (img20260421_0004 p150-232, every 2nd). None if every page is 1-bit."""
    return document_ink_profile(grays, measure_soft_edge=False)[0]


# Soft-edged ink: a JPEG frame of roughly 200-300 dpi upsampled to the output,
# gray ink on toned paper (NDL digital-collection frames of 1950s-60s print).
# The ramp between ink and paper is wide, global Otsu lands near the paper
# level and the ramp turns black -- strokes swell, counters fill, folios become
# blobs. A stroke's edge sits at half the ink-to-paper contrast, so such books
# are cut there, on paper-normalized gray. The measure is the edge ramp: pixels
# between that cut and Otsu, next to the ink core, per pixel of core perimeter
# (paper stains and show-through away from the strokes do not count). It is
# taken once per book (median over pages) so one book never mixes two cuts.
# Measured on oriented page crops at source resolution: NDL frames of 1950s-60s
# print 0.218-0.27 (20 books, 2026-12-16); NDL frames of 1980s-90s print
# 0.126-0.19; the user's own
# scans 0.00-0.14.
SOFT_EDGE_RAMP_PER_EDGE = 0.205
SOFT_EDGE_MIN_INK_FRAC = 0.003    # too little ink on a page to measure its core
SOFT_EDGE_MIN_PAGES = 5


def paper_normalized(gray: np.ndarray) -> np.ndarray:
    """gray / local paper level (paper -> 255), float32. The paper level is a
    closing on a 4x reduced image, wide enough to close over glyphs."""
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bg = cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, k), (15, 15), 0)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(gray.astype(np.float32) * (255.0 / np.maximum(bg, 1.0)), 0.0, 255.0)


def _uint8_percentile(arr: np.ndarray, q: float) -> float:
    """Exact-rank percentile for uint8 arrays via a 256-bin histogram."""
    flat = arr.ravel()
    n = flat.size
    if n == 0:
        return 0.0
    hist = np.bincount(flat, minlength=256)
    cdf = np.cumsum(hist)
    pos = (q / 100.0) * (n - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    v_lo = int(np.searchsorted(cdf, lo + 1))
    if hi == lo:
        return float(v_lo)
    v_hi = int(np.searchsorted(cdf, hi + 1))
    return v_lo + (pos - lo) * (v_hi - v_lo)


def half_contrast_cut(norm: np.ndarray, min_ink_px: int = 0) -> "tuple[float, float] | None":
    """(half-contrast cut, Otsu) on a paper-normalized page, or None when the
    page has too little ink to locate its core (under SOFT_EDGE_MIN_INK_FRAC
    of the page, or under min_ink_px pixels when that is given)."""
    norm_u8 = norm if norm.dtype == np.uint8 else norm.astype(np.uint8)
    otsu, _ = cv2.threshold(norm_u8, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_i = int(otsu)
    hist = np.bincount(norm_u8.ravel(), minlength=256)
    dark_count = int(hist[:otsu_i + 1].sum())
    need = min_ink_px if min_ink_px > 0 else SOFT_EDGE_MIN_INK_FRAC * norm.size
    if dark_count < need:
        return None
    cdf = np.cumsum(hist[:otsu_i + 1])
    pos = 0.10 * (dark_count - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    v_lo = int(np.searchsorted(cdf, lo + 1))
    if hi == lo:
        core = float(v_lo)
    else:
        v_hi = int(np.searchsorted(cdf, hi + 1))
        core = v_lo + (pos - lo) * (v_hi - v_lo)
    return (core + 255.0) / 2.0, float(otsu)


def _edge_ramp(gray: np.ndarray) -> "float | None":
    """Ramp pixels next to the ink core per core-perimeter pixel, or None."""
    h, w = gray.shape
    inner = gray[int(h * 0.08):int(h * 0.92), int(w * 0.08):int(w * 0.92)]
    if inner.size == 0:
        return None
    norm = paper_normalized(inner)
    cut = half_contrast_cut(norm)
    if cut is None:
        return None
    half, otsu = cut
    core = (norm <= half).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    dil3 = cv2.dilate(core, k3)
    perimeter = int(np.count_nonzero(dil3 - core))
    if perimeter == 0:
        return None
    # Two 3x3 square dilations equal one 5x5 square dilation.
    near = cv2.dilate(dil3, k3) > 0
    ramp = int(np.count_nonzero((norm > half) & (norm <= otsu) & near))
    return ramp / perimeter


def document_ink_profile(grays, measure_soft_edge: bool = True) -> "tuple[int | None, bool]":
    """(ink valley, soft-edged ink) for a book, from one pass over page grays.
    The valley: see below. Soft-edged: the median ramp ratio of the pages that
    carry ink reaches SOFT_EDGE_RAMP_PER_EDGE (at least SOFT_EDGE_MIN_PAGES)."""
    otsus, ratios = [], []
    for g in grays:
        if g is None or g.ndim != 2 or not g.size:
            continue
        sample = g[::8, ::8]
        if not np.any((sample > 0) & (sample < 255)) and not np.any((g > 0) & (g < 255)):
            continue
        o, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsus.append(int(o))
        r = _edge_ramp(g) if measure_soft_edge else None
        if r is not None:
            ratios.append(r)
    valley = int(np.median(otsus)) if otsus else None
    soft = len(ratios) >= SOFT_EDGE_MIN_PAGES and float(np.median(ratios)) >= SOFT_EDGE_RAMP_PER_EDGE
    return valley, soft


def ink_threshold(gray: np.ndarray, book_valley: "int | None" = None) -> int:
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = int(otsu)
    if book_valley is not None:
        # 2-pass: a page whose Otsu sits well above the book's stable valley has
        # no real dark ink (show-through / blank) -> use the book valley so its
        # bleed-through isn't turned black. Normal pages keep their own Otsu.
        if otsu > book_valley + INK_SHOWTHROUGH_DELTA:
            return book_valley
        return otsu
    # standalone fallback (no document context): the original two-signal test.
    if otsu > INK_VALLEY_MAX and float((gray <= INK_FLOOR).mean()) < DARK_INK_MIN_FRAC:
        return INK_FLOOR
    return otsu


def whiten_scanner_bed(img: np.ndarray) -> np.ndarray:
    """The scanner bed (and white pad) around a sheet laid askew, white
    (source.scanner_bed_mask). As ink it pinned deskew at 0 deg through its
    axis-aligned edge against the pad, and once the page is turned straight
    it lands inside the crop as a black triangle (img20261121_0010 p243-244).
    Continuing the bed into the pad instead left the sheet's own edge to
    outvote text printed askew on it (0002 p269: 0.65 -> -0.10 deg)."""
    from ..source import scanner_bed_mask
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bed = scanner_bed_mask(gray)
    if bed is None:
        return img
    out = img.copy()
    out[bed] = 255
    return out


def remove_edge_shadows(img: np.ndarray, *, protected: Box | None = None) -> np.ndarray:
    """Whiten dark binding/ADF shadow bands along the page edges (gray or BGR).

    Connected-component rule (deterministic, no ML): a single dark component that
    lives in the outer 15% of a side, runs for >= half that side, and stays thin
    is a scan shadow -> set its pixels white. Component-based (not whole-column)
    so a slanted/curved shadow is removed in full, not left as a triangular
    remnant. Otsu makes it catch soft gray shadows too. The renderer can
    protect a verified folio when it sits on a connected footer band.

    Used once on the original before everything (content detection, deskew,
    render) so a shadow can neither be mistaken for content nor survive into the
    output. The scanner bed around a sheet laid askew goes white first
    (whiten_scanner_bed), for the same reasons.
    """
    # Remove fragmented binding lines FIRST, from the pristine ink: the shadow
    # rule below would otherwise eat a line's solid core and leave short dashes
    # whose vertical extent no longer reads as a line (near-blank pages only).
    from ..source import scanner_bed_mask
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bed = scanner_bed_mask(gray)
    if bed is not None:
        img = img.copy()
        img[bed] = 255
        if img.ndim == 3:
            gray = gray.copy()
            gray[bed] = 255
        else:
            gray = img
    img, gray, binv = _remove_fragmented_edge_lines_with_gray(img, gray)
    h, w = gray.shape
    # absolute-floored "ink" mask (not raw Otsu): on a near-blank page this keeps
    # only the genuinely dark edge line as a component, so it is whitened cleanly
    # instead of drowning in show-through noise.
    if binv is None:
        binv = (gray <= ink_threshold(gray)).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(binv, connectivity=8)
    if n <= 1:
        return img
    ew, eh = w * SHADOW_EDGE_FRAC, h * SHADOW_EDGE_FRAC
    xew, xeh = w * EXTREME_EDGE_FRAC, h * EXTREME_EDGE_FRAC
    xs, ys, cws, chs = stats[1:, 0], stats[1:, 1], stats[1:, 2], stats[1:, 3]
    v = ((chs >= SHADOW_SIDE_FRAC * h) & (cws <= SHADOW_THIN_FRAC * w)
         & ((xs <= ew) | (xs + cws >= w - ew)))
    hsh = ((cws >= SHADOW_SIDE_FRAC * w) & (chs <= SHADOW_THIN_FRAC * h)
           & ((ys <= eh) | (ys + chs >= h - eh)))
    xv = ((chs >= EXTREME_SIDE_FRAC * h) & (cws <= EXTREME_THIN_FRAC * w)
          & ((xs <= xew) | (xs + cws >= w - xew)))
    xh = ((cws >= EXTREME_SIDE_FRAC * w) & (chs <= EXTREME_THIN_FRAC * h)
          & ((ys <= xeh) | (ys + chs >= h - xeh)))
    matched = np.flatnonzero(v | hsh | xv | xh) + 1
    if matched.size == 0:
        return img
    if protected is not None:
        x0 = max(0, int(np.floor(protected.x0)))
        y0 = max(0, int(np.floor(protected.y0)))
        x1 = min(w, int(np.ceil(protected.x1)))
        y1 = min(h, int(np.ceil(protected.y1)))
        if x0 < x1 and y0 < y1:
            protected_labels = set(np.unique(lbl[y0:y1, x0:x1]).tolist())
            matched = np.array([i for i in matched.tolist() if i not in protected_labels], dtype=np.int32)
            if matched.size == 0:
                return img
    out = img.copy()
    for i in matched.tolist():
        x, y, cw, ch = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])
        out[y:y + ch, x:x + cw][lbl[y:y + ch, x:x + cw] == i] = 255
    return out


# NOTE: a column/row-mean "bright, dark, recovers" profile rule was tried
# here to catch shadows that touch (and connected-component-merge with) real
# content on dense photo/diagram pages -- e.g. img20260427_0010, where the
# shadow merges into the page's dominant ink blob and the component rule
# above can't isolate it. It was reverted: real corpus content (sampled
# across all 5 books, ~135 of ~150 pages) produces the same bright/dark/
# bright column-mean shape often enough -- text blocks, photo edges, rules --
# that a width-only discriminator still misclassified real content as shadow
# on a book reported as having NO shadows (img20260525_0005). Don't re-add
# this without a discriminator validated against that negative case and a
# broad corpus sweep (diff-pixel count vs the unmodified image) showing no
# large-area false positives; see this commit's history for the failed
# attempt and the false-positive evidence.


# --- Cross-page (document-level) shadow-band detection -----------------------
# The per-page rules above cannot tell, on a single page, whether a dark column
# hugging the edge is a binding/ADF shadow or real content -- which is why the
# 2026-06-21 single-page attempt false-fired on dense text. The discriminating
# signal is CROSS-PAGE CONSISTENCY: an ADF shadow sits at the SAME absolute
# position on every sheet (fixed feed position), so it shows up as a dark column
# at a near-constant x on a large fraction of the book's pages, whereas a body/
# margin text column wanders page to page. Measured on tmp0613: the left shadow
# of img20260427_0010 is a dark column at x=31 with std 0.0 across all sampled
# pages. detect_shadow_bands() aggregates per-column dark frequency over the
# whole document and keeps only thin, outer-edge columns that recur on enough
# pages; apply_shadow_bands() whitens them. Positions are stored as fractions of
# width/height so the model transfers across the work-raster / original scales.
SHADOW_BAND_EDGE_FRAC = 0.07     # only consider the outer 7% of each side
SHADOW_BAND_MIN_H = 0.10         # a "dark column" has ink over >=10% of its height
SHADOW_BAND_PAGE_FRAC = 0.50     # ... and must recur on >=50% of pages to be a shadow
SHADOW_BAND_MAX_W = 0.05         # safety: a shadow band is < 5% of the page wide
SHADOW_BAND_MIN_PAGES = 8        # need at least this many pages to trust frequency
SHADOW_BAND_HALO_FRAC = 0.004    # whiten this much beyond the band (penumbra)


def _dark_columns(gray: np.ndarray, axis: int) -> np.ndarray:
    """Boolean profile over `axis` (0=columns/x, 1=rows/y): True where the line
    has ink (<= ink_threshold) spanning >= SHADOW_BAND_MIN_H of the cross extent,
    restricted to the outer SHADOW_BAND_EDGE_FRAC at either end."""
    h, w = gray.shape
    if axis == 0:
        ew = int(w * SHADOW_BAND_EDGE_FRAC)
        mask = np.zeros(w, dtype=bool)
        if ew > 0:
            thr = ink_threshold(gray)
            need = SHADOW_BAND_MIN_H * h
            mask[:ew] = (gray[:, :ew] <= thr).sum(axis=0) >= need
            mask[w - ew:] = (gray[:, w - ew:] <= thr).sum(axis=0) >= need
        return mask
    eh = int(h * SHADOW_BAND_EDGE_FRAC)
    mask = np.zeros(h, dtype=bool)
    if eh > 0:
        thr = ink_threshold(gray)
        need = SHADOW_BAND_MIN_H * w
        mask[:eh] = (gray[:eh, :] <= thr).sum(axis=1) >= need
        mask[h - eh:] = (gray[h - eh:, :] <= thr).sum(axis=1) >= need
    return mask


def detect_shadow_bands(grays) -> "list[tuple]":
    """Find binding/ADF shadow bands that recur at a consistent position across
    the document. `grays` is any iterable of single-channel page images (a
    generator is fine -- iterated once, one image held at a time, so a whole
    book's pages need not be materialized). Returns a list of
    (axis, lo_frac, hi_frac); axis 0 = a vertical band at x in [lo,hi]*W.
    Empty when no consistent thin edge band exists (the common case).

    VERTICAL bands only. ADF/binding shadows are left/right, and every shadow
    reported on the real corpus is vertical. A horizontal cross-page band
    almost always catches a RUNNING HEAD / footer instead -- e.g.
    img20260525_0005's "059  第3章 ..." chapter line recurs at a constant y and
    spans the text width, so horizontal detection would whiten it (and the
    nombre). Restricting to vertical removes that whole false-positive class
    while still catching every reported shadow.
    """
    BINS = 1000
    freq = np.zeros(BINS, dtype=np.float64)
    npages = 0
    for g in grays:
        if g is None or g.ndim != 2 or not g.size:
            continue
        mask = _dark_columns(g, 0)
        if mask.size != BINS:
            xs = np.linspace(0, 1, mask.size)
            binned = np.interp(np.linspace(0, 1, BINS), xs, mask.astype(float)) >= 0.5
        else:
            binned = mask
        freq += binned
        npages += 1
    if npages < SHADOW_BAND_MIN_PAGES:
        return []
    freq /= npages
    shadow_bins = freq >= SHADOW_BAND_PAGE_FRAC
    bands: "list[tuple]" = []
    i = 0
    while i < BINS:
        if not shadow_bins[i]:
            i += 1
            continue
        j = i
        while j < BINS and shadow_bins[j]:
            j += 1
        lo_frac, hi_frac = i / BINS, j / BINS
        if (hi_frac - lo_frac) <= SHADOW_BAND_MAX_W:
            bands.append((0, lo_frac, hi_frac))
        i = j
    return bands


def apply_shadow_bands(img: np.ndarray, bands: "list[tuple]") -> np.ndarray:
    """Whiten the document-level shadow bands (with a small halo) on one image."""
    if not bands:
        return img
    out = img.copy()
    h, w = img.shape[:2]
    for axis, lo, hi in bands:
        if axis == 0:
            halo = max(2, int(w * SHADOW_BAND_HALO_FRAC))
            a = max(0, int(lo * w) - halo); b = min(w, int(hi * w) + halo)
            out[:, a:b] = 255
        else:
            halo = max(2, int(h * SHADOW_BAND_HALO_FRAC))
            a = max(0, int(lo * h) - halo); b = min(h, int(hi * h) + halo)
            out[a:b, :] = 255
    return out


# --- Region-based (per-page) shadow removal -----------------------------------
# Replaces the position-magic "outer 7%" band: the boundary of where a shadow
# can be is derived from the page's own OCR text region, not a fixed fraction.
# A binding/ADF shadow is a thin, elongated dark STROKE in the LEFT/RIGHT margin
# -- i.e. OUTSIDE the text bounding box. Classified by SHAPE (tall and thin: a
# line segment), not by an absolute run-length: a long-run-length gate misses a
# shadow that's short, tapering, or fragmented into dashes by scan dust/a worn
# ADF roller (each dash individually still a thin elongated stroke, just not
# long enough on its own, and too far from its neighbors to bridge a gap into
# one run). Sparse marginal text -- isolated, roughly dot-shaped glyphs -- has a
# low height/width ratio and is kept. Detected figure/photo regions are
# SUBTRACTED from the result so a figure that bleeds to the edge is never
# whitened, while a shadow in the margin beside it still is. Validated on
# tmp0613 (all 5 books): catches every reported shadow page, zero pixels
# whitened inside any text or figure/photo region. No cross-page pass, no
# fixed-position constant.
SHADOW_MIN_HEIGHT_PX = 15    # below this height, a mark is noise/a text dot
SHADOW_ASPECT_MIN = 6        # height / width >= this to count as a "line"
# A binding/ADF shadow line is rarely perfectly straight -- it wobbles a few px
# side to side along its length (scan skew, a slightly bent original). A small
# halo leaves the wobble's far excursions as their own short, separate "line"-
# shaped slivers just outside the cleaned band (same physical line, missed).
SHADOW_COL_HALO_PX = 8       # whiten this many px around the detected line
# A shadow line lies on blank paper (or in a smooth gradient shadow); a chain
# of screen-tint dots lies in a gray, grainy field of like dots.
SHADOW_TINT_DROP = 12        # field median this far below the paper level ...
SHADOW_TINT_GRAIN = 6.0      # ... and this mean step between neighbouring pixels
#                              (screens 15-22; paper and gradient shadows < 1)
SHADOW_TINT_FLOOR = 80       # a side darker than paper - this is scan surround


def _text_bbox(regions):
    xs0, ys0, xs1, ys1 = [], [], [], []
    for r in regions or []:
        if r.kind != RegionKind.TEXT or r.box is None:
            continue
        xs0.append(r.box.x0); ys0.append(r.box.y0)
        xs1.append(r.box.x1); ys1.append(r.box.y1)
    if not xs0:
        return None
    return Box(min(xs0), min(ys0), max(xs1), max(ys1))


def _has_compact_glyphs(ink: np.ndarray, width: int) -> bool:
    """Distinguish a string of compact ink components from a thin stroke."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    widths, heights = stats[1:, 2:4].T
    compact = ((widths >= max(8, width * 0.35)) &
               (heights >= 8) & (heights <= 3 * widths))
    return np.count_nonzero(compact) >= 3


def _is_tint_field(field: np.ndarray, paper: float) -> bool:
    """Gray, grainy surroundings: a halftone screen, not paper or a smooth shadow."""
    f = field.astype(np.float32)
    if f.shape[1] < 2:
        return False
    med = float(np.median(f))
    if med >= 255 and np.isin(field, (0, 255)).all():
        # A bilevel scan: the dots of a screen stand apart in most stretches.
        ink = field == 0
        n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        dots = np.count_nonzero(stats[1:, 2:4].max(axis=1) <= 6) if n > 1 else 0
        rows = np.add.reduceat(ink.any(axis=1), np.arange(0, len(ink), 16)) > 0
        return bool(dots >= 6 and dots >= 0.8 * (n - 1) and rows.mean() >= 0.6)
    grain = float(np.abs(np.diff(f, axis=1)).mean())
    return bool(paper - SHADOW_TINT_FLOOR <= med <= paper - SHADOW_TINT_DROP
                and grain >= SHADOW_TINT_GRAIN)


# Print the OCR missed also stands outside the text box: a running head's glyphs,
# the outer rules of a table or an advertisement. A stroke of either is as tall
# and thin as a shadow, so look at what it belongs to. A glyph's stroke has other
# glyphs beside it on its line; a printed rule meets a cross rule, or starts and
# ends level with another rule of the same table, or stands alone beside the type
# (nearer to it than to the sheet's edge). A shadow does none of these; the gray
# of a gutter or a page stack lies beside it where print has bare paper, and its
# line fades out where a printed rule stops dead.
# The outline of a photographed leaf has corners like a frame, but a blank margin
# inside it, and it runs well past the first and last lines of type.
STROKE_REACH = 3.5           # look this many stroke heights along the line of type
STROKE_MAX_FRAC = 0.06       # a glyph's stroke is no taller than this (x page height)
STROKE_GAP = 0.8             # ... the nearest mark being within this many heights
RULE_MIN_FRAC = 0.02         # a printed rule is at least this tall (x page height)
RULE_CHAIN_GAP_FRAC = 0.05   # pieces of one worn or dashed rule are this close
RULE_CROSS_FRAC = 0.03       # a cross rule runs at least this far (x page width)
RULE_LEVEL_FRAC = 0.006      # ends of two rules of one table agree within this
RULE_FADE_DROP = 5           # a line this much darker than its sides beyond the end goes on
RULE_END_MARGIN_FRAC = 0.02  # a rule ends this far inside the sheet; a shadow runs off it
RULE_NEAR_TYPE_FRAC = 0.05   # a frame has print this close beside it (x page width); the
#                              outline of a leaf, corners and all, has its margin there
RULE_LEAN_MAX = 0.03         # a line followed farther aside than this has run into print
RULE_OVERSHOOT_FRAC = 0.06   # a leaf's edge runs this far past the first or last line of type
RULE_TALL_FRAC = 0.85        # the edge of a photographed leaf is longer than this (x image height)
RULE_TRACE_STEP = 16         # follow a worn rule in steps of this many rows
FOLIO_RULE_MAX_FRAC = 0.06   # an ornamental rule beside a folio is no taller than this
FOLIO_EDGE_PX = 16           # ... and may stand this close to the sheet edge
DASHES_MIN = 6               # a dashed rule shows at least this many like dashes
STROKE_CONTRAST = 30         # the core of a printed stroke is this much darker than the threshold
STROKE_CONTRAST_PALE = 15    # ... or this much, if it is one solid piece and no chain of specks


def _on_bare_paper(gray: np.ndarray, box, paper: float) -> bool:
    """Both sides of a page box are paper, not a gutter shadow, stack or edge."""
    x0, y0, x1, y1 = box
    rows = gray[y0:y1]
    for side in (rows[:, max(0, x0 - 40):max(0, x0 - 8)], rows[:, x1 + 8:x1 + 40]):
        if side.shape[1] < 8 or np.percentile(side, 75) < paper - SHADOW_TINT_DROP:
            return False
    return True


def _beside_glyphs(box, marks: np.ndarray) -> bool:
    """A stroke (x0, y0, x1, y1) in line with other glyph-sized marks."""
    x0, y0, x1, y1 = box
    s = y1 - y0
    mx0, my0, mx1, my1 = marks.T
    size = np.maximum(mx1 - mx0, my1 - my0)
    glyph = ((size >= 0.4 * s) & (size <= 1.8 * s)
             & ~((mx0 < x1) & (mx1 > x0) & (my0 < y1) & (my1 > y0)))
    cx = (mx0 + mx1) / 2
    cy = (my0 + my1) / 2
    gap = np.maximum(mx0 - x1, x0 - mx1)
    partner = glyph & (cy >= y0 - 0.2 * s) & (cy <= y1 + 0.2 * s) & (gap >= 0) & (gap <= STROKE_GAP * s)
    if not partner.any():
        return False
    # Then a line of type goes on, across or down, on either side of the stroke.
    row = glyph & (cy >= y0 - 0.3 * s) & (cy <= y1 + 0.3 * s) & (gap >= 0) & (gap <= STROKE_REACH * s)
    column = (glyph & (np.abs(cx - (x0 + x1) / 2) <= 1.3 * s)
              & (np.maximum(my0 - y1, y0 - my1) <= STROKE_REACH * s))
    # Lines of a page stack stand beside each other too, but none is compact.
    compact = 4 * np.minimum(mx1 - mx0, my1 - my0) >= size
    return any(np.count_nonzero(line) >= least and np.count_nonzero(line & compact) >= 2
               for line, least in ((row, 3), (column, 4)))


def _chain_rules(boxes: list, gap: float) -> list:
    """Group the pieces of one broken vertical line: [(box, member indices)]."""
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][1])
    chains = []
    for i in order:
        x0, y0, x1, _ = boxes[i]
        for c in reversed(chains):
            lx0, _, lx1, ly1 = boxes[c[-1]]
            if -12 <= y0 - ly1 <= gap and x0 <= lx1 + 4 and x1 >= lx0 - 4:
                c.append(i)
                break
        else:
            chains.append([i])
    out = []
    for c in chains:
        b = np.array([boxes[i] for i in c])
        out.append(((int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max())), c))
    return out


def _meets_cross_rule(ink: np.ndarray, box, reach: int) -> bool:
    """A thin horizontal rule starts at this vertical line and runs away from it."""
    h, w = ink.shape
    x0, y0, x1, y1 = box
    if x1 - x0 > reach:   # the cross rules are part of the piece: start at its spine
        columns = ink[y0:y1, x0:x1].sum(axis=0)
        x0 += int(columns.argmax())
        x1 = x0 + 1
        lean = 6
        x0, x1 = max(0, x0 - lean), min(w, x1 + lean)
    pad = 12
    a, b = max(0, y0 - pad), min(h, y1 + pad)
    for lo, hi in ((x1 + 1, x1 + 1 + reach), (x0 - 1 - reach, x0 - 1)):
        if lo < 0 or hi > w:
            continue
        side = ink[a:b, lo:hi]
        run = cv2.dilate(side, np.ones((7, 13), np.uint8))   # a dashed rule too
        level = run.mean(axis=1) >= 0.9
        if not level.any():
            continue
        # Nothing but the rule itself: a page stack or a dark bed is thick.
        dense = side.mean(axis=1)
        for y in np.flatnonzero(level):
            around = [d.mean() for d in (dense[max(0, y - 14):max(0, y - 7)], dense[y + 8:y + 15]) if d.size]
            if around and max(around) <= 0.15:
                return True
    return False


def _stops_dead(gray: np.ndarray, first, last) -> bool:
    """No fainter continuation of a vertical line past its first and last piece."""
    h, w = gray.shape
    for (x0, y0, x1, y1), step in ((first, -1), (last, 1)):
        l, r = max(0, x0 - 16), min(w, x1 + 16)
        end = y0 if step < 0 else y1
        at = []   # columns still darker than their surroundings, near and farther on
        for near, far in ((5, 25), (25, 50)):
            a, b = sorted((end + step * near, end + step * far))
            if a < 0 or b > h or r - l < 16:
                return False
            column = np.median(gray[a:b, l:r], axis=0)
            column = (column[:-1] + column[1:]) / 2
            at.append(np.flatnonzero(np.median(column) - column >= RULE_FADE_DROP))
        if at[0].size and at[1].size and np.abs(at[0][:, None] - at[1]).min() <= 3:
            return False
    return True


def _trace_line(gray: np.ndarray, box) -> tuple:
    """Follow a vertical line past both ends while a paler trace of it goes on."""
    h, w = gray.shape
    x0, y0, x1, y1 = box
    step = RULE_TRACE_STEP
    ends = []
    for way in (-1, 1):
        end = y0 if way < 0 else y1
        cx, missed, at = (x0 + x1) / 2, 0, end
        while missed < 3:
            a, b = (at - step, at) if way < 0 else (at, at + step)
            l, r = max(0, int(cx) - 14), min(w, int(cx) + 15)
            if a < 0 or b > h or r - l < 16:
                end = 0 if way < 0 else h
                break
            column = gray[a:b, l:r].mean(axis=0)
            drop = np.median(column) - column
            near = np.abs(l + np.arange(r - l) - cx) <= 4
            at += way * step
            if near.any() and drop[near].max() >= RULE_FADE_DROP:
                cx = l + int(np.flatnonzero(near)[drop[near].argmax()])
                x0, x1 = min(x0, cx), max(x1, cx + 1)
                end, missed = at, 0
            else:
                missed += 1
        ends.append(end)
    return int(x0), int(max(0, ends[0])), int(x1), int(min(h, ends[1]))


def _beside_print(ink: np.ndarray, box, marks: np.ndarray, reach: float,
                  tb: "Box | None") -> bool:
    """The type, or glyphs it leaves out, stand right beside a line: no blank margin."""
    h = ink.shape[0]
    x0, y0, x1, y1 = box
    if x1 - x0 > 20:   # a cross rule may be part of the piece: take the upright alone
        rows, columns = np.nonzero(ink[y0:y1, x0:x1])
        if rows.size:
            _, first = np.unique(rows, return_index=True)
            middle = columns[(first + np.r_[first[1:], rows.size]) // 2]
            x0, x1 = x0 + int(np.percentile(middle, 5)), x0 + int(np.percentile(middle, 95)) + 1
    if tb is not None and max(x0 - tb.x1, tb.x0 - x1) <= reach:
        return True
    mx0, my0, mx1, my1 = marks.T
    mw, mh = mx1 - mx0, my1 - my0
    size = np.maximum(mw, mh)
    gap = np.maximum(mx0 - x1, x0 - mx1)
    # Specks of a leaf's gray edge are narrow, upright and close to the line.
    near = ((size >= 0.004 * h) & (2.5 * np.minimum(mw, mh) >= size)
            & (gap >= 0.004 * h) & (gap <= reach) & (my1 > y0) & (my0 < y1))
    return np.count_nonzero(near) >= 3


def _within_type(box, tb: "Box | None", h: int) -> bool:
    """An upright no longer than the type, give or take: a frame, not a leaf's edge."""
    slack = RULE_OVERSHOOT_FRAC * h
    return tb is not None and box[1] >= tb.y0 - slack and box[3] <= tb.y1 + slack


def _is_dashed(ink: np.ndarray, box) -> bool:
    """Like dashes at like distances: a printed dashed or dotted rule."""
    x0, y0, x1, y1 = box
    dark = ink[y0:y1, max(0, x0 - 2):x1 + 2].any(axis=1).astype(np.int8)
    turns = np.flatnonzero(np.diff(np.r_[0, dark, 0]))
    starts, stops = turns[::2], turns[1::2]
    if len(starts) < DASHES_MIN:
        return False
    for runs in (stops - starts, starts[1:] - stops[:-1]):
        usual = np.median(runs)
        if usual < 3 or np.mean(np.abs(runs - usual) <= max(2, 0.3 * usual)) < 0.75:
            return False
    return True


def _beside_folio(gray: np.ndarray, box, marks: np.ndarray) -> bool:
    """A short upright rule with a folio (and nothing else) standing beside it."""
    h, w = gray.shape
    x0, y0, x1, y1 = box
    s = y1 - y0
    if s > FOLIO_RULE_MAX_FRAC * h or x1 - x0 > 0.1 * s:
        return False
    # The rule stops dead: clean paper above and below it, inside the sheet.
    for a, b in ((y0 - FOLIO_EDGE_PX, y0 - 6), (y1 + 6, y1 + FOLIO_EDGE_PX)):
        if a < 0 or b > h:
            return False
        column = gray[a:b, max(0, x0 - 12):x1 + 12].mean(axis=0)
        if np.median(column) - column.min() >= RULE_FADE_DROP:
            return False
    mx0, my0, mx1, my1 = marks.T
    size = np.maximum(mx1 - mx0, my1 - my0)
    gap = np.maximum(mx0 - x1, x0 - mx1)
    digit = ((size >= 0.15 * s) & (size <= 0.8 * s) & (gap >= 0) & (gap <= 1.5 * s)
             & (my0 >= y0) & (my1 <= y1))
    return bool(digit.any())


def _printed_strokes(gray: np.ndarray, thr: int, boxes: list, paper: float,
                     tb: "Box | None" = None) -> set:
    """Indices of the shadow candidates (page boxes) that belong to print."""
    h, w = gray.shape
    clean = [i for i, b in enumerate(boxes) if _on_bare_paper(gray, b, paper)]
    if not clean:
        return set()
    ink = (gray <= thr).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, cw, ch = stats[1:, :4].T
    marks = np.column_stack([x, y, x + cw, y + ch])
    core, pale = (max(0, thr - c) for c in (STROKE_CONTRAST, STROKE_CONTRAST_PALE))   # bilevel: 0
    keep = set()
    for i in clean:
        x0, y0, x1, y1 = boxes[i]
        s = y1 - y0
        darkest = gray[y0:y1, x0:x1].min()
        if s > STROKE_MAX_FRAC * h or darkest > pale:
            continue
        inside = (x >= x0) & (x + cw <= x1) & (y >= y0) & (y + ch <= y1)
        if darkest > core and not (inside & (ch >= 0.8 * s)).any():
            continue
        r = (STROKE_REACH + 2) * s
        near = marks[(marks[:, 0] <= x1 + r) & (marks[:, 2] >= x0 - r)
                     & (marks[:, 1] <= y1 + r) & (marks[:, 3] >= y0 - r)
                     & (np.maximum(cw, ch) >= 0.4 * s)]
        near = [m for m in near if gray[m[1]:m[3], m[0]:m[2]].min() <= pale]
        if near and _beside_glyphs(boxes[i], np.array(near)):
            keep.add(i)
    # Rules: judge a broken line as a whole, with the pieces that were never
    # candidates because they stand among the type.
    tall = [tuple(int(v) for v in m) for m in
            marks[(ch >= RULE_MIN_FRAC * h) & (ch >= SHADOW_ASPECT_MIN * cw)]]
    lines = [boxes[i] for i in clean]
    chains = _chain_rules(lines + tall, RULE_CHAIN_GAP_FRAC * h)
    edge = RULE_END_MARGIN_FRAC * h
    level = max(4.0, RULE_LEVEL_FRAC * h)
    reach = max(30, int(RULE_CROSS_FRAC * w))
    near = RULE_NEAR_TYPE_FRAC * w
    pieces = lines + tall
    faint = (gray <= paper - SHADOW_TINT_DROP).astype(np.uint8)
    rules = []
    for b, chain in chains:
        members = [clean[i] for i in chain if i < len(lines)]
        if members and _beside_folio(gray, b, marks):
            keep.update(members)
        elif members:
            # Only the darkest stretches of a pale frame are candidates.
            full = _trace_line(gray, b)
            if (full[3] - full[1] >= RULE_MIN_FRAC * h
                    and max(full[2] - b[2], b[0] - full[0]) <= RULE_LEAN_MAX * (full[3] - full[1]) + 20
                    and full[1] >= edge and full[3] <= h - edge
                    and (_is_dashed(faint, full)
                         or ((_within_type(full, tb, h) or _beside_print(faint, full, marks, near, tb))
                             and _meets_cross_rule(faint, full, reach)))):
                keep.update(members)
        if b[3] - b[1] >= RULE_MIN_FRAC * h and b[1] >= edge and b[3] <= h - edge:
            rules.append((b, chain))
    for b, chain in rules:
        members = [clean[i] for i in chain if i < len(lines)]
        if not members or keep.issuperset(members):
            continue
        by_print = _beside_print(ink, b, marks, near, tb)
        if (by_print or _within_type(b, tb, h)) and _meets_cross_rule(ink, b, reach):
            keep.update(members)
            continue
        beside_type = tb is not None and (b[2] > tb.x1 or b[0] < tb.x0) and (
            max(b[0] - tb.x1, tb.x0 - b[2]) < min(b[0], w - b[2]))
        # A line this long may be the leaf's own edge, level with the far one.
        sister = (by_print or b[3] - b[1] <= RULE_TALL_FRAC * h) and any(
            (abs(t[1] - b[1]) <= level or abs(t[3] - b[3]) <= level)
            and (t[0] - b[2] >= reach or b[0] - t[2] >= reach) for t, _ in rules)
        if ((beside_type and by_print) or sister) and _stops_dead(
                gray, min((pieces[i] for i in chain), key=lambda q: q[1]),
                max((pieces[i] for i in chain), key=lambda q: q[3])):
            keep.update(members)
    return keep


def region_shadow_mask(gray: np.ndarray, regions) -> np.ndarray:
    """Boolean mask of binding/ADF shadow pixels in the left/right margins
    (outside the OCR text box, excluding figure/photo regions)."""
    h, w = gray.shape
    tb = _text_bbox(regions)
    out = np.zeros((h, w), dtype=bool)
    # No TEXT region at all (a blank/near-blank leaf, or a page OCR found
    # nothing on) means there's no text box to scan OUTSIDE of -- but it also
    # means there's no real text to accidentally erase, so the whole page is
    # fair game. Returning empty here (the old behavior) left exactly these
    # pages' binding/ADF shadow lines undetected, which then leaked into
    # find_content_box's ink bbox (nothing else constrains it) and inflated
    # that page's crop -- the "page sizes aren't uniform" symptom.
    bands = ([(0, w)] if tb is None else
             ((0, max(0, int(tb.x0))), (min(w, int(tb.x1)), w)))
    thr = ink_threshold(gray)
    halo = SHADOW_COL_HALO_PX
    # Bridge tiny (a few px) vertical gaps before labeling components: a scan-
    # dust speck or anti-aliasing dip can break one physical stroke into 2-3
    # fragments a couple pixels apart. DILATE only (not a full close): closing's
    # erode half can eat into the genuine top/bottom tip of a long run (an
    # asymmetric-kernel artifact). Dilate is monotonic -- it only ever adds
    # coverage, never erodes a real pixel. The gap bridged here (10px) is far
    # smaller than the spacing between genuinely separate marginal marks (e.g.
    # sparse text dots, tens of px apart), so it never merges unrelated content.
    gap_kernel = np.ones((10, 1), np.uint8)
    paper = _uint8_percentile(gray, 90)
    found = []
    for a, b in bands:
        if b - a < 1:
            continue
        # Include a strip on the content side while labeling. OCR boxes can end
        # a few pixels inside a glyph; labeling only the nominal margin severs
        # that outside sliver from the rest of the glyph and makes the sliver
        # look exactly like a thin vertical shadow. A real shadow remains a
        # disconnected component, whereas real ink crossing the OCR boundary
        # is connected back into this guard strip and must be protected.
        guard = max(32, 2 * halo + 2)
        ea = max(0, a - guard) if a > 0 else a
        eb = min(w, b + guard) if b < w else b
        band_dark = (gray[:, ea:eb] <= thr).astype(np.uint8)
        band = cv2.dilate(band_dark, gap_kernel)
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
        if n <= 1:
            continue
        heights = stats[1:, 3]
        widths = stats[1:, 2]
        cand = (heights >= SHADOW_MIN_HEIGHT_PX) & (heights >= SHADOW_ASPECT_MIN * widths)
        if not np.any(cand):
            continue
        prot = np.zeros(n, dtype=bool)
        if a > ea:  # right margin: protect components reaching left into content
            prot[lbl[:, :a - ea]] = True
        if eb > b:  # left margin: protect components reaching right into content
            prot[lbl[:, b - ea:]] = True
        prot[0] = False
        line_labels = (np.flatnonzero(cand & ~prot[1:]) + 1).tolist()
        if not line_labels:
            continue
        # Vertical dilation can join a whole column of unrecognized type.
        # Inspect the original ink before accepting an elongated component.
        shadows = []
        bw = eb - ea
        for i in line_labels:
            x, y, cw, ch, _ = stats[i]
            member = lbl[y:y + ch, x:x + cw] == i
            ink = band_dark[y:y + ch, x:x + cw] * member
            if _has_compact_glyphs(ink, cw):
                continue
            # The dilated chain of a screen tint's dots is just as tall and
            # thin as a shadow line; whitening it cut white blocks out of
            # shaded bands. Look at the ink on either side of the candidate.
            # Each side alone: a tint strip may meet the paper edge.
            rows = gray[y:y + ch]
            left = rows[:, ea + max(0, x - 2 * halo):ea + x]
            right = rows[:, ea + x + cw:ea + min(bw, x + cw + 2 * halo)]
            if any(side.size and _is_tint_field(side, paper) for side in (left, right)):
                continue
            inked = np.flatnonzero(ink.any(axis=1))   # the ink itself, less the bridging
            shadows.append((i, (int(ea + x), int(y + inked[0]), int(ea + x + cw), int(y + inked[-1] + 1))))
        if shadows:
            found.append((a, b, ea, n, lbl, shadows))
    boxes = [box for *_, shadows in found for _, box in shadows]
    printed = _printed_strokes(gray, thr, boxes, paper, tb) if boxes else set()
    k = 0
    for a, b, ea, n, lbl, shadows in found:
        lut = np.zeros(n, dtype=np.uint8)
        for i, _ in shadows:
            lut[i] = k not in printed
            k += 1
        if not lut.any():
            continue
        comp = lut[lbl]
        comp = cv2.dilate(comp, np.ones((1, 2 * halo + 1), np.uint8)) > 0
        out[:, a:b] |= comp[:, a - ea:b - ea]
    # protect figures/photos: never whiten inside a non-text region
    for r in regions or []:
        if r.kind == RegionKind.TEXT or r.box is None:
            continue
        bx0 = max(0, int(r.box.x0)); by0 = max(0, int(r.box.y0))
        bx1 = min(w, int(r.box.x1)); by1 = min(h, int(r.box.y1))
        out[by0:by1, bx0:bx1] = False
    return out


def remove_region_shadows(img: np.ndarray, regions) -> np.ndarray:
    """Whiten region-based margin shadows on a gray or BGR image."""
    if not regions:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    mask = region_shadow_mask(gray, regions)
    if not mask.any():
        return img
    out = img.copy()
    out[mask] = 255
    return out


# A near-blank page (mostly empty leaf, part-title, show-through) can keep a thin
# binding/ADF line along a side that the single-component shadow rule above misses
# because the line is *fragmented* (broken into dashes with gaps too large for any
# morphological kernel). Detect it by column projection: a column whose ink spans
# >=25% of the height top-to-bottom (gaps notwithstanding) is a line column.
# The discriminator from real margin content is POSITION: a binding line hugs the
# extreme paper edge (outer ~5%), whereas margin text columns, running-head tabs
# and nombre sit further in. So detection is confined to the outer band, and short
# items (tabs/nombre, <25% tall) are excluded by the extent test, leaving only the
# edge line -- which is whitened (whole column + halo). Gated on near-blank so dense
# pages are never altered. (Validated on tmp0613: removes the binding lines on the
# near-blank pages, leaves the 縦書き text column on 0005 p7 intact.)
#
# REVERTED 2026-06-21: tried removing the density gate to catch the same
# fragmented pattern on dense pages too (img20260427_0001 p74/90/92/118) --
# a 5-book diff-pixel sweep showed catastrophic over-triggering (up to
# ~550,000 changed px/page on img20260427_0010, vs a true positive's few
# hundred), so the gate must stay. On a dense page, a column's "ink spans
# >=25% of height with gaps allowed" condition is satisfied constantly by
# ordinary running text (many short ink runs spread down a column of body
# text), not just by a binding line -- the density gate is what makes that
# condition mean "binding line" instead of "any column with text in it".
# Don't remove this gate without a per-column discriminator that works on
# dense pages specifically (validated against a broad corpus sweep first).
EDGE_LINE_TRIGGER_FRAC = 0.015   # only on pages with <=1.5% ink (near-blank)
EDGE_LINE_BAND_FRAC = 0.07       # detect only in the outer 7% (extreme edge), so
#                                  inner margin content is separated by position
#                                  (7% catches a skewed line's inward-drifting end
#                                  while still excluding margin text at >=10% in)
EDGE_LINE_MIN_H = 0.10           # a line column's ink spans >=10% of the page height
#                                  (low is safe: only the binding line lives this far
#                                  out -- catches a steep line's inward-drifting end)
EDGE_LINE_MIN_COL_INK = 5        # a candidate column has at least this many ink px
EDGE_LINE_MIN_OCCUPANCY = 0.20   # isolated print at distant heights is not a line
EDGE_LINE_MAX_GROUP = 0.05       # safety cap: a line group is < 5% of page width
EDGE_LINE_HALO_FRAC = 0.002      # whiten this many px BEYOND the group (penumbra)


def _remove_fragmented_edge_lines_with_gray(
    img: np.ndarray, gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Helper returning (img, gray, binv) where binv is None if edits were made."""
    thr = ink_threshold(gray)
    binv = (gray <= thr).astype(np.uint8)
    if binv.mean() > EDGE_LINE_TRIGGER_FRAC:        # not near-blank -> leave it
        return img, gray, binv
    h, w = gray.shape
    ew = int(w * EDGE_LINE_BAND_FRAC)
    halo = max(2, int(w * EDGE_LINE_HALO_FRAC))
    cols = list(range(0, ew)) + list(range(w - ew, w))
    line_cols = []
    for x in cols:
        ys = np.flatnonzero(binv[:, x])
        if ys.size < EDGE_LINE_MIN_COL_INK:
            continue
        span = int(ys[-1]) - int(ys[0]) + 1
        if span >= EDGE_LINE_MIN_H * h and ys.size >= EDGE_LINE_MIN_OCCUPANCY * span:
            line_cols.append(x)
    if not line_cols:
        return img, gray, binv
    # group consecutive line columns (bridge gaps up to the halo), whiten thin ones
    groups = []
    a = p = line_cols[0]
    for x in line_cols[1:]:
        if x - p <= halo:
            p = x
        else:
            groups.append((a, p)); a = p = x
    groups.append((a, p))
    slices = []
    for a, b in groups:
        width = b - a + 1
        if width > EDGE_LINE_MAX_GROUP * w:
            continue
        # Include the full neighborhood of a putative shadow column. The
        # column may cut through the center of a vertical line of type.
        guard = max(width, 2 * halo)
        if _has_compact_glyphs(binv[:, max(0, a - guard):min(w, b + 1 + guard)], width):
            continue
        slices.append((max(0, a - halo), min(w, b + 1 + halo)))
    if not slices:
        return img, gray, binv
    out = img.copy()
    for c0, c1 in slices:
        out[:, c0:c1] = 255
    if img.ndim == 3:
        out_gray = gray.copy()
        for c0, c1 in slices:
            out_gray[:, c0:c1] = 255
    else:
        out_gray = out
    return out, out_gray, None


def _remove_fragmented_edge_lines(img: np.ndarray) -> np.ndarray:
    """Whiten a thin binding/ADF line in the L/R margin of a near-blank page.

    Detection is by column projection (a column whose ink spans >=25% of the page
    height is a line column), and a grouped run of line columns is whitened (whole
    column + halo) only when its average horizontal ink thickness is small -- a
    slant-tolerant test that keeps a thin binding line while sparing a (much
    thicker) 縦書き text column. Gated on near-blank so dense pages are untouched.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    out, _, _ = _remove_fragmented_edge_lines_with_gray(img, gray)
    return out


# Paper background lying under the global cut over more than this share of
# the page (pure painted white aside) sends the page to local normalization.
SHADED_PAPER_MAX_FRAC = 0.02
# Paper this near above the cut is taken with it: its grain crosses the cut,
# which leaves the paper speckled and the print on it swollen.
SHADED_PAPER_GRAIN = 8
# How far under the cut background still counts as shaded paper; darker is
# printed solid ink (a black band, a reversed panel), not paper.
SHADED_PAPER_DEPTH = 60
# Shade fades into the paper around it (3-12 grey levels across its border on
# yellowed books); a printed grey or coloured panel, bar or photo stops at an
# edge (mostly 40 and up). A border step from here on marks print.
SHADED_PAPER_MAX_STEP = 14
# The local cut also covers paper up to this much lighter than the cut around
# the shade, where the global cut would leave it speckled.
SHADED_PAPER_FADE = 20
# On the local path, page pixels at or under this stay ink whatever their
# surroundings (a solid black area is its own background after the closing).
SOLID_INK_MAX = 110
# A mark on shaded paper is content when it is darker than this on gray whose
# paper is normalized to 255; the paper's own grain stays above it.
SHADED_CONTENT_MAX = 215


def shaded_paper(gray: np.ndarray, thr: int) -> "tuple[float, np.ndarray | None]":
    """(share, area) of shaded paper: the share of the page's own pixels whose paper background (text closed
    away, at quarter scale) lies under the cut but not so far under that it
    is printed solid ink. Areas with a sharp border are print, not shade:
    normalizing them would hollow out grey and coloured panels. The area is the
    shade with the slightly lighter paper it fades into."""
    small = cv2.resize(gray, (max(1, gray.shape[1] // 4), max(1, gray.shape[0] // 4)),
                       interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bg = cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, k), (9, 9), 0)
    own = small < 255
    n = int(own.sum())
    if not n:
        return 0.0, None
    edge = thr + SHADED_PAPER_GRAIN
    under = ((bg <= edge) & (bg > thr - SHADED_PAPER_DEPTH) & own).astype(np.uint8)
    if under.sum() <= SHADED_PAPER_MAX_FRAC * n:
        return float(under.sum()) / n, None
    count, lab, stats, _ = cv2.connectedComponentsWithStats(under, connectivity=8)
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    r = 9
    shaded = 0
    found = np.zeros(count, bool)
    for j in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[j])
        if area < 0.002 * n:
            continue            # shade is broad; specks this size are print
        win = np.s_[max(0, y - r):y + h + r, max(0, x - r):x + w + r]
        part = (lab[win] == j).astype(np.uint8)
        outside = (cv2.dilate(part, ring_k) > 0) & (part == 0) & (bg[win] > edge)
        # Painted white beside a shaded corner is no printed edge; it counts
        # only where the page itself hardly borders the area.
        page_side = outside & own[win]
        if page_side.any() and page_side.sum() >= 0.25 * outside.sum():
            outside = page_side
        # Its rim there, not where a gutter's darkest shade was left out.
        rim = (part > 0) & (cv2.dilate(outside.astype(np.uint8), ring_k) > 0)
        if outside.any() and (np.median(bg[win][outside])
                              - np.median(bg[win][rim])) >= SHADED_PAPER_MAX_STEP:
            continue
        shaded += area
        found[j] = True
    if not shaded:
        return 0.0, None
    # follow the shade into the paper just over the cut
    seed = found[lab]
    _, wide = cv2.connectedComponents(
        ((bg <= edge + SHADED_PAPER_FADE) | seed).astype(np.uint8), connectivity=8)
    ids = np.unique(wide[seed])
    area = cv2.dilate(np.isin(wide, ids[ids > 0]).astype(np.uint8), ring_k)
    area = cv2.resize(area, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return float(shaded) / n, area


def clear_shaded_paper(gray: np.ndarray, ink: np.ndarray, thr: int) -> None:
    """Take shaded paper out of the ink mask, in place, keeping the print on it.

    On a page lit unevenly the cut lies just under the paper, and the darker
    side of the sheet passes it as one blob joined to the page edge: the
    content became the whole sheet, and the folio in that corner was lost.
    The renderer cuts such areas locally already (render.binarize_bw)."""
    frac, area = shaded_paper(gray, thr)
    if frac <= SHADED_PAPER_MAX_FRAC:
        return
    norm = paper_normalized(gray)
    cut, _ = cv2.threshold(norm.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink[area & (norm > min(cut, SHADED_CONTENT_MAX)) & (gray > min(thr, SOLID_INK_MAX))] = 0


def _deskewed_binary(img_bgr: np.ndarray, deskew: Deskew, *, remove_shadows: bool = True) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    if remove_shadows:
        gray = remove_edge_shadows(gray)
    if abs(deskew.angle_deg) > 1e-3:
        h, w = gray.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), deskew.angle_deg, 1.0)
        gray = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR,
                              borderValue=255)
    # A raw per-page Otsu degenerates on a near-blank page: with almost no real
    # ink, Otsu finds its split point in the high-200s (splitting noise from
    # background, not ink from background), so faint anti-aliasing/scan noise
    # gets classified as content. ink_threshold's standalone fallback guards
    # exactly against this (falls back to a fixed safe floor when Otsu sits
    # high AND genuinely dark pixels are vanishingly rare).
    th = ink_threshold(gray)
    binary = np.where(gray <= th, 255, 0).astype(np.uint8)
    clear_shaded_paper(gray, binary, th)
    return binary


LINE_ASPECT_MAX = 15.0        # longer/shorter side above this = a rule/edge line
LINE_THIN_FRAC = 0.004        # ... when also thinner than this (x page side)


def find_content_box(img_bgr: np.ndarray, deskew: Deskew, *, remove_shadows: bool = True,
                     binary: np.ndarray | None = None, components=None) -> Margin:
    """`binary` may pass in _deskewed_binary(img_bgr, deskew) already made
    for content_ink_box, and `components` its 8-connected
    cv2.connectedComponentsWithStats, so a page is cleaned, thresholded and
    labelled once."""
    if binary is None:
        binary = _deskewed_binary(img_bgr, deskew, remove_shadows=remove_shadows)
    if components is None:
        components = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = binary.shape
    n, _, stats, _ = components
    min_area = SPECKLE_AREA_FRAC * h * w
    if n <= 1:
        return Margin(content=Box(0.0, 0.0, float(w), float(h)), confidence=0.0)
    xs, ys, cws, chs, areas = stats[1:].T
    # drop components touching the image border (scan surround)
    keep = (areas >= min_area) & (xs > 0) & (ys > 0) & (xs + cws < w) & (ys + chs < h)
    if not np.any(keep):
        return Margin(content=Box(0.0, 0.0, float(w), float(h)), confidence=0.0)
    kx, ky, kw, kh = xs[keep], ys[keep], cws[keep], chs[keep]
    content = Box(float(kx.min()), float(ky.min()),
                  float((kx + kw).max()), float((ky + kh).max()))
    # confidence: how much of the page the content fills (a sane scan fills a
    # large, central fraction; tiny or full-bleed boxes are suspicious)
    fill = (content.width * content.height) / (w * h)
    confidence = float(np.clip(fill * 1.5, 0.0, 1.0))
    nombre = _detect_nombre(binary, content, components)
    return Margin(
        content=content,
        confidence=confidence,
        nombre_box=nombre,
        nombre_source="geom" if nombre is not None else None,
    )


# Garbage rules for content_ink_box (ScanTailor-style: everything printed is
# content unless it is recognisably NOT print). Fractions of the page side.
BLEED_INWARD_FRAC = 0.08      # a border-touching blob reaching this far in is
BLEED_MIN_FRAC = 0.02         #   a bleed picture (if also this thick), not scan surround
BLEED_MIN_FILL = 0.25         #   and filled like a picture: the page stack at a fore-edge
                              #   (NDL frames) joined to a text column is thin lines that
                              #   ink 8% of their box (3044522 front matter p34-43)
EDGE_ZONE_FRAC = 0.03         # outer band where specks and rule fragments are dust
EDGE_LINE_ZONE_FRAC = 0.06    # outer band where a long thin line is a scan edge line
EDGE_STRIP_MAX_FRAC = 0.06     # a non-text region thinner than this down the outer band
STACK_MIN_SPAN = 0.5           # a sparse border blob this long along its edge is the
                               #   page stack; marks in that side's line zone are its
                               #   broken-off lines (3044522 p5 after shadow removal)
STACK_PIECE_MIN = 0.04         # pieces of an edge line at least this long (of the height)
STACK_PIECE_ASPECT = 8.0       #   and this much longer than wide, down one side,
STACK_PIECES_SPAN = 0.30       #   are one line when together they cover this much of it
TINY_AREA_FRAC = 3e-5         # a component this small is a dot ...
ISOLATED_FRAC = 0.02          # ... and garbage when nothing else is within this
HALFTONE_WIN_FRAC = 0.04      # window for counting dot centres (fraction of side)
HALFTONE_MIN_DOTS = 8         # a window this full of dots is a screen tint, not dust
HALFTONE_MIN_FRAC = 0.10      # ... when the dense field is at least this wide and tall
HALFTONE_FIELD_DOTS = 100     # ... and holds at least this many dots
HALFTONE_DOT_SPECKS = 0.25    # screen dots are at least this x a speck (median); paper
                              #   grain and scan noise are 3-5 px specks


def _halftone_boxes(stats: np.ndarray, centroids: np.ndarray, h: int, w: int) -> list[Box]:
    """Fields of evenly packed small dots: a printed screen tint.

    Each dot of a coarse halftone strip is smaller than a scan speck, so the
    speck and dust rules dropped it one by one and the renderer whitened the
    strip (02c776 chapter openers). Dust is scattered; a screen is a dense,
    wide field of dots of one size. Returns the bounding box of each field.
    """
    side = float(min(h, w))
    area = stats[1:, cv2.CC_STAT_AREA]
    small = (area >= 3) & (area < TINY_AREA_FRAC * h * w)
    if np.count_nonzero(small) < HALFTONE_MIN_DOTS * 4:
        return []
    pts = centroids[1:][small]
    a = area[small]
    cell = max(2, int(HALFTONE_WIN_FRAC * side / 4))
    gh, gw = h // cell + 1, w // cell + 1
    grid = np.zeros((gh, gw), np.float32)
    gx = np.clip((pts[:, 0] / cell).astype(int), 0, gw - 1)
    gy = np.clip((pts[:, 1] / cell).astype(int), 0, gh - 1)
    np.add.at(grid, (gy, gx), 1.0)
    count = cv2.boxFilter(grid, -1, (4, 4), normalize=False, borderType=cv2.BORDER_CONSTANT)
    dense = (count >= HALFTONE_MIN_DOTS).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dense, connectivity=8)
    out = []
    min_cells = HALFTONE_MIN_FRAC * side / cell
    for i in range(1, n):
        if st[i, cv2.CC_STAT_WIDTH] < min_cells or st[i, cv2.CC_STAT_HEIGHT] < min_cells:
            continue
        sel = lab[gy, gx] == i
        if np.count_nonzero(sel) < HALFTONE_MIN_DOTS * 4:
            continue
        sa = a[sel]
        if (np.count_nonzero(sel) < HALFTONE_FIELD_DOTS
                or np.median(sa) < HALFTONE_DOT_SPECKS * SPECKLE_AREA_FRAC * h * w):
            continue                       # too few, or paper grain
        if np.percentile(sa, 75) > 2.0 * np.percentile(sa, 25):
            continue                       # mixed sizes: noise, not a screen
        xs, ys = pts[sel, 0], pts[sel, 1]
        out.append(Box(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))
    return out


def _body_glyph_size(stats: np.ndarray, box: Box, h: int) -> float:
    """Median height of character-sized components inside the body box."""
    x, y, cw, ch, area = stats[1:].T
    inside = ((x >= box.x0) & (x + cw <= box.x1) & (y >= box.y0) & (y + ch <= box.y1)
              & (ch >= 0.007 * h) & (ch <= 0.045 * h)
              & (cw >= 0.4 * ch) & (cw <= 2.2 * ch) & (area >= 0.14 * cw * ch))
    if np.count_nonzero(inside) < 20:
        return 0.0
    return float(np.median(ch[inside]))


def _marginal_text_rows(
    stats: np.ndarray, w: int, h: int, top: float, bottom: float, body_h: float = 0.0,
) -> list[Box]:
    """Find short horizontal runs of glyphs in the outer top or bottom band."""
    if len(stats) <= 1:
        return []
    x, y, cw, ch, area = stats[1:].T
    edges = ((y + ch <= top) & (y < 0.12 * h)) | ((y >= bottom) & (y + ch > 0.88 * h))
    valid = ((x > 0) & (x + cw < w) & (y > 0) & (y + ch < h)
             & (ch >= 0.003 * h) & (ch <= 0.035 * h)
             & (cw >= 0.18 * ch) & (cw <= 4.5 * ch) & (area >= 0.14 * cw * ch) & edges)
    if not np.any(valid):
        return []
    gx0 = x[valid].astype(np.int64)
    gy0 = y[valid].astype(np.int64)
    gx1 = (x[valid] + cw[valid]).astype(np.int64)
    gy1 = (y[valid] + ch[valid]).astype(np.int64)
    gh = gy1 - gy0

    # Sort once by baseline y1 so each anchor queries only a local y1 window.
    by_y1 = np.argsort(gy1, kind="stable")
    gx0, gy0, gx1, gy1, gh = gx0[by_y1], gy0[by_y1], gx1[by_y1], gy1[by_y1], gh[by_y1]
    min_anchor_h = max(0.0075 * h, 0.55 * body_h)
    min_short_h = max(0.010 * h, 0.65 * body_h)

    anchor_order = np.argsort(-gh, kind="stable")
    used = np.zeros(gh.size, dtype=bool)
    rows = []
    for a_idx in anchor_order.tolist():
        if used[a_idx]:
            continue
        height = int(gh[a_idx])
        if height < min_anchor_h:
            break
        y1_a = int(gy1[a_idx])
        tol = 0.35 * height
        # Widen searchsorted bounds by 1 to preserve exact float boundary check.
        lo = int(np.searchsorted(gy1, y1_a - tol - 1.0, side="left"))
        hi = int(np.searchsorted(gy1, y1_a + tol + 1.0, side="right"))
        min_h = 0.55 * height
        sel = [
            i for i in range(lo, hi)
            if not used[i] and abs(int(gy1[i]) - y1_a) <= tol and gh[i] >= min_h
        ]
        for i in sel:
            used[i] = True
        line = sorted(
            ((int(gx0[i]), int(gy0[i]), int(gx1[i]), int(gy1[i])) for i in sel)
        )
        breaks = [i for i in range(1, len(line)) if line[i][0] - line[i - 1][2] > 4 * height]
        starts, ends = [0, *breaks], [*breaks, len(line)]
        for start, end in zip(starts, ends):
            n = end - start
            if n < 3:
                continue
            run = line[start:end]
            hs = sorted(t[3] - t[1] for t in run)
            med_h = hs[n // 2]
            if med_h < min_anchor_h:
                continue
            if n < 5:
                if med_h < min_short_h:
                    continue
                if any((t[2] - t[0]) > 3.5 * height for t in run):
                    continue
                if any(run[i][0] - run[i - 1][2] > 2.5 * height for i in range(1, n)):
                    continue
            rows.append(Box(run[0][0], min(t[1] for t in run),
                            max(t[2] for t in run), max(t[3] for t in run)))
    return rows


def marginal_text_lines(stats: np.ndarray, w: int, h: int, box: Box) -> list[Box]:
    """Find isolated horizontal and vertical text just outside a content boundary."""
    bh = _body_glyph_size(stats, box, h)
    bw = _body_glyph_size(stats[:, [1, 0, 3, 2, 4]], Box(box.y0, box.x0, box.y1, box.x1), w)
    lines = _marginal_text_rows(stats, w, h, box.y0, box.y1, bh)
    columns = _marginal_text_rows(stats[:, [1, 0, 3, 2, 4]], h, w, box.x0, box.x1, bw)
    lines.extend(Box(row.y0, row.x0, row.y1, row.x1) for row in columns)
    return lines


def content_ink_box(img_bgr: np.ndarray, deskew: Deskew, regions=(), *, remove_shadows: bool = True,
                    binary: np.ndarray | None = None, components=None) -> "Box | None":
    """Bounding box (deskewed frame) of every printed mark on the page.

    Inclusive by design, like ScanTailor's content box: all ink counts unless
    it is recognisably not print -- scanner surround touching the image border,
    thin edge lines, dust in the outer band, isolated dots. The OCR/layout
    regions are added on top. What lies outside this box is whitened by the
    renderer, so a page number on a black tab, a rule, an ornament or a
    running head that OCR did not report as text is kept (the old region-only
    box whitened them: img20261121_0012 p7). `binary`, `components`: see
    find_content_box."""
    if binary is None:
        binary = _deskewed_binary(img_bgr, deskew, remove_shadows=remove_shadows)
    if components is None:
        components = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = binary.shape
    side = float(min(h, w))
    n, labels, stats, centroids = components
    speck = SPECKLE_AREA_FRAC * h * w
    tiny = TINY_AREA_FRAC * h * w
    ez_x, ez_y = EDGE_ZONE_FRAC * w, EDGE_ZONE_FRAC * h
    lz_x, lz_y = EDGE_LINE_ZONE_FRAC * w, EDGE_LINE_ZONE_FRAC * h
    kept_arr = np.empty((0, 4), dtype=np.int64)
    dots_arr = np.empty((0, 4), dtype=np.int64)
    broken = _page_stack_debris_ids(stats, w, h, speck)
    if broken:
        stats = stats.copy()
        stats[list(broken), cv2.CC_STAT_AREA] = 0     # nor a text row, nor halftone
    if n > 1:
        xs, ys, cws, chs, areas = stats[1:].T
        x1s = xs + cws
        y1s = ys + chs
        ok = areas >= speck
        touches = (xs == 0) | (ys == 0) | (x1s == w) | (y1s == h)
        if np.any(ok & touches):
            reach = np.maximum.reduce([
                np.where(xs == 0, x1s, 0),
                np.where(x1s == w, w - xs, 0),
                np.where(ys == 0, y1s, 0),
                np.where(y1s == h, h - ys, 0),
            ])
            limit = BLEED_INWARD_FRAC * np.where((xs == 0) | (x1s == w), w, h)
            is_bleed = ((reach >= limit)
                        & (np.minimum(cws, chs) >= BLEED_MIN_FRAC * side)
                        & (areas >= BLEED_MIN_FILL * cws.astype(np.float64) * chs))
            ok &= (~touches) | is_bleed
        in_edge = (x1s <= ez_x) | (xs >= w - ez_x) | (y1s <= ez_y) | (ys >= h - ez_y)
        ok &= ~(in_edge & (areas < 4 * tiny))
        long_ = np.maximum(cws, chs)
        short = np.maximum(1, np.minimum(cws, chs))
        in_line_zone = (x1s <= lz_x) | (xs >= w - lz_x) | (y1s <= lz_y) | (ys >= h - lz_y)
        ok &= ~(in_line_zone & ((long_ / short) > LINE_ASPECT_MAX) & (short < LINE_THIN_FRAC * side))
        is_dot = ok & (areas < tiny)
        is_kept = ok & ~is_dot
        if np.any(is_kept):
            kept_arr = np.column_stack((xs[is_kept], ys[is_kept], x1s[is_kept], y1s[is_kept])).astype(np.int64)
        if np.any(is_dot):
            dots_arr = np.column_stack((xs[is_dot], ys[is_dot], x1s[is_dot], y1s[is_dot])).astype(np.int64)

    boxes = [Box(float(a), float(b), float(c), float(d)) for a, b, c, d in kept_arr.tolist()]
    # OCR regions count only clipped to the image and over printed ink: NDL
    # can report a text line on a blank page that runs off the paper
    # (img20261121_0011 p30, a "0" 1759 px wide on a 1415 px page), which
    # pushed the crop past the paper edge
    if kept_arr.size and dots_arr.size:
        all_boxes = np.vstack((kept_arr, dots_arr))
    elif kept_arr.size:
        all_boxes = kept_arr
    else:
        all_boxes = dots_arr
    regions = [r for r in (regions or ())
               if _region_overlaps_boxes(r.box, all_boxes, w, h)
               and not _is_edge_strip_region(r, w, h)]
    if dots_arr.size and kept_arr.size:
        # a dot counts only next to other print (punctuation, a diacritic,
        # the dot of a dotted rule); a lone one is dust.
        # Use a coarse spatial hash grid of cell size g with exact inclusive
        # box-to-box Chebyshev distance (<= g), equivalent to a (2g+1)x(2g+1) dilate.
        g = max(3, int(ISOLATED_FRAC * side))
        sources = kept_arr.tolist()
        for r in regions:
            bx = r.box
            rx0 = max(0, int(bx.x0))
            ry0 = max(0, int(bx.y0))
            rx1 = min(w, max(0, int(bx.x1)))
            ry1 = min(h, max(0, int(bx.y1)))
            if rx1 > rx0 and ry1 > ry0:
                sources.append((rx0, ry0, rx1, ry1))
        grid: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
        large_sources: list[tuple[int, int, int, int]] = []
        for a, b, c, d in sources:
            # Convert half-open [a, c) x [b, d) to inclusive pixel bounds [a, c-1] x [b, d-1].
            x0, y0, x1, y1 = a, b, c - 1, d - 1
            cx0, cx1 = x0 // g, x1 // g
            cy0, cy1 = y0 // g, y1 // g
            if (cx1 - cx0 + 1) * (cy1 - cy0 + 1) > 16:
                large_sources.append((x0, y0, x1, y1))
            else:
                entry = (x0, y0, x1, y1)
                for cy in range(cy0, cy1 + 1):
                    for cx in range(cx0, cx1 + 1):
                        grid[(cx, cy)].append(entry)
        for a, b, c, d in dots_arr.tolist():
            x0_a, y0_a, x1_a, y1_a = a, b, c - 1, d - 1
            hit = False
            for x0_b, y0_b, x1_b, y1_b in large_sources:
                if (max(0, max(x0_a - x1_b, x0_b - x1_a)) <= g
                        and max(0, max(y0_a - y1_b, y0_b - y1_a)) <= g):
                    hit = True
                    break
            if not hit:
                cx0, cx1 = x0_a // g - 1, x1_a // g + 1
                cy0, cy1 = y0_a // g - 1, y1_a // g + 1
                for cy in range(cy0, cy1 + 1):
                    for cx in range(cx0, cx1 + 1):
                        bucket = grid.get((cx, cy))
                        if not bucket:
                            continue
                        for x0_b, y0_b, x1_b, y1_b in bucket:
                            if (max(0, max(x0_a - x1_b, x0_b - x1_a)) <= g
                                    and max(0, max(y0_a - y1_b, y0_b - y1_a)) <= g):
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        break
            if hit:
                boxes.append(Box(float(a), float(b), float(c), float(d)))
    boxes += [_clip_box(r.box, w, h) for r in regions]
    boxes += _halftone_boxes(stats, centroids, h, w)
    # A small running head can be made entirely of components normally treated
    # as edge specks. A row of aligned glyphs is evidence of print.
    boxes += marginal_text_lines(stats, w, h, Box(ez_x, ez_y, w - ez_x, h - ez_y))
    if not boxes:
        return None
    return Box(min(b.x0 for b in boxes), min(b.y0 for b in boxes),
               max(b.x1 for b in boxes), max(b.y1 for b in boxes))


def _is_edge_strip_region(r, w: int, h: int) -> bool:
    """A non-text region that is a long thin strip down the outer band: the
    layout model reporting the scan edge / page stack as a figure (9541472
    p70: 49 x 1770 px at x 8-57), not a picture."""
    if r.kind == RegionKind.TEXT:
        return False
    b = r.box
    bw, bh = b.x1 - b.x0, b.y1 - b.y0
    side = float(min(h, w))
    long_, short = max(bw, bh), max(1.0, min(bw, bh))
    if long_ / short < LINE_ASPECT_MAX or short > EDGE_STRIP_MAX_FRAC * side:
        return False
    if bh < bw:
        return False
    lz_x = EDGE_LINE_ZONE_FRAC * w
    cx = 0.5 * (b.x0 + b.x1)
    return cx <= lz_x or cx >= w - lz_x


def _page_stack_debris_ids(stats, w: int, h: int, speck: float) -> set[int]:
    """Marks in the edge-line zone of a side where the page stack was seen.

    The page stack at an NDL fore-edge is thin lines that, joined up, make a
    border blob reaching far in but inked sparsely (not a bleed picture; see
    BLEED_MIN_FILL). Its lines also break off into short dashes and corner
    pieces of any width; on that side, a mark lying wholly in the edge-line
    zone is that debris, not print. Left and right only: the stack shows at
    the fore-edge and gutter, while the top and bottom bands hold folios and
    running heads (13218131 p149 lost its folio to a bottom rule)."""
    if len(stats) <= 1:
        return set()
    side = float(min(h, w))
    lz_x = EDGE_LINE_ZONE_FRAC * w
    xs, ys, cws, chs, areas = stats[1:].T
    x1s = xs + cws
    valid = areas >= speck
    if not np.any(valid):
        return set()
    # a dark band down the outer band (the stack seen edge-on, 9541472
    # p110: 50 x 1419 px), however thick, as long as it is a strip
    long_ = np.maximum(cws, chs)
    short = np.maximum(1, np.minimum(cws, chs))
    # thick, not a rule: a table's ruled line across the page lies in the
    # band too (13218120 p254, 10 px) and its row must stay
    strip = (valid & (long_ / short >= LINE_ASPECT_MAX)
             & (short >= BLEED_MIN_FRAC * side) & (short <= EDGE_STRIP_MAX_FRAC * side)
             & (chs >= STACK_MIN_SPAN * h))
    # sparse lines joined into a border blob that reaches far in (it may
    # take a text column with it: 9523942 p98, 1160 px wide)
    sparse_border = (valid & (areas < BLEED_MIN_FILL * cws.astype(np.float64) * chs)
                     & (np.minimum(cws, chs) >= BLEED_MIN_FRAC * side)
                     & (chs >= STACK_MIN_SPAN * h))
    # the same line broken up lengthwise: no piece is long enough by itself
    piece = valid & (chs >= STACK_PIECE_MIN * h) & (chs >= STACK_PIECE_ASPECT * cws)
    def broken_line(zone):
        rows = np.zeros(h, bool)
        for i in np.flatnonzero(piece & zone):
            rows[ys[i]:ys[i] + chs[i]] = True
        return rows.mean() >= STACK_PIECES_SPAN
    has_l = broken_line(x1s <= lz_x) or bool(np.any((strip & (x1s <= lz_x))
                        | (sparse_border & (xs == 0) & (x1s >= BLEED_INWARD_FRAC * w))))
    has_r = broken_line(xs >= w - lz_x) or bool(np.any((strip & (xs >= w - lz_x))
                        | (sparse_border & (x1s == w) & (w - xs >= BLEED_INWARD_FRAC * w))))
    if not (has_l or has_r):
        return set()
    debris = valid & ((has_l & (x1s <= lz_x)) | (has_r & (xs >= w - lz_x)))
    return set((np.flatnonzero(debris) + 1).tolist())


def _clip_box(b: Box, w: int, h: int) -> Box:
    return Box(min(max(b.x0, 0.0), w), min(max(b.y0, 0.0), h),
               min(max(b.x1, 0.0), w), min(max(b.y1, 0.0), h))


def _region_on_ink(b: Box, ink: np.ndarray) -> bool:
    h, w = ink.shape
    c = _clip_box(b, w, h)
    x0, y0, x1, y1 = int(c.x0), int(c.y0), int(np.ceil(c.x1)), int(np.ceil(c.y1))
    return x1 > x0 and y1 > y0 and bool(ink[y0:y1, x0:x1].any())


def _region_overlaps_boxes(b: Box, boxes: np.ndarray, w: int, h: int) -> bool:
    if boxes.size == 0:
        return False
    c = _clip_box(b, w, h)
    x0, y0, x1, y1 = int(c.x0), int(c.y0), int(np.ceil(c.x1)), int(np.ceil(c.y1))
    if x1 <= x0 or y1 <= y0:
        return False
    return bool(np.any(
        (boxes[:, 0] < x1) & (boxes[:, 2] > x0)
        & (boxes[:, 1] < y1) & (boxes[:, 3] > y0)
    ))


def _detect_nombre(binary: np.ndarray, content: Box, components=None) -> Box | None:
    """Small isolated text component in the top or bottom margin band."""
    h, w = binary.shape
    band = int(h * NOMBRE_BAND_FRAC)
    max_h = int(h * NOMBRE_MAX_HEIGHT_FRAC)
    if components is None:
        components = cv2.connectedComponentsWithStats(binary, connectivity=8)
    n, _, stats, _ = components
    if n <= 1:
        return None
    xs, ys, cws, chs, areas = stats[1:].T
    keep = ((chs <= max_h) & (cws <= w * 0.25) & (areas >= 10)
            & ((ys < band) | (ys + chs > h - band)))
    if not np.any(keep):
        return None
    kx, ky, kw, kh = xs[keep], ys[keep], cws[keep], chs[keep]
    dist = np.abs(kx + kw / 2.0 - w / 2.0)  # nombre is usually centered or in an outer corner
    idx = int(np.argmin(dist))
    bx, by, bcw, bch = int(kx[idx]), int(ky[idx]), int(kw[idx]), int(kh[idx])
    return Box(float(bx), float(by), float(bx + bcw), float(by + bch))


LINE_ASPECT = 1.5          # a text region this elongated is a line (else a lone glyph)
BODY_LINE_FRAC = 0.35      # a body line is >= this x the book's long-line length (P90)
FULL_TYPE_FRAC = 0.8       # a page whose body spans >= this x the P90 is a full page
ANCHOR_TOL_IN = 0.2        # start corner within this (inch) of the consensus = aligned
ANCHOR_TOL_FRAC = 0.03     # ... same, as a page fraction when dpi is unknown
ANCHOR_MIN_GROUP = 3       # below this many pages a group has no consensus to test
FRAME_MINOR_DIR_MIN = 20   # a minority-direction group needs this many pages to be a type area
FRAME_FULL_LINE_FRAC = 0.9  # a page shows the type area only with a line this close to full length


def _line_dir(b: Box) -> "str | None":
    if b.height >= LINE_ASPECT * b.width:
        return "v"
    if b.width >= LINE_ASPECT * b.height:
        return "h"
    return None


def type_area_bodies(pages) -> dict:
    """id(page) -> (direction, body Box, line count) for pages with body text.

    The body is the box of the page's long text lines in its main direction
    ("v" tategaki columns, "h" yokogaki lines); running heads, page numbers,
    captions and headings are shorter and drop out. A book with no text
    regions at all (--no-ocr) uses each content box as its body."""
    texts = {id(p): [r.box for r in (p.regions or []) if r.kind == RegionKind.TEXT]
             for p in pages}
    if not any(texts.values()):
        return {id(p): ("h", p.margin.content, 0) for p in pages
                if p.margin and p.margin.content}
    lens: dict = {"v": [], "h": []}
    for boxes in texts.values():
        for b in boxes:
            d = _line_dir(b)
            if d:
                lens[d].append(max(b.width, b.height))
    ref = {d: float(np.percentile(v, 90)) for d, v in lens.items() if len(v) >= 5}
    out = {}
    for p in pages:
        lines: dict = {"v": [], "h": []}
        for b in texts[id(p)]:
            d = _line_dir(b)
            if d in ref and max(b.width, b.height) >= BODY_LINE_FRAC * ref[d]:
                lines[d].append(b)
        d = max(lines, key=lambda k: sum(max(b.width, b.height) for b in lines[k]))
        if lines[d]:
            bs = lines[d]
            out[id(p)] = (d, Box(min(b.x0 for b in bs), min(b.y0 for b in bs),
                                 max(b.x1 for b in bs), max(b.y1 for b in bs)), len(bs))
    return out


def _start_corner(d: str, b: Box) -> tuple:
    # where the text starts: top-right for tategaki, top-left for yokogaki.
    # Line heads and the first line are fixed by the type area (版面) even on
    # a short page, while line ends and the last line are not.
    return (b.x1, b.y0) if d == "v" else (b.x0, b.y0)


def _type_frame(boxes: list[Box]) -> Box:
    """Estimate each edge independently so short lines do not set the frame."""
    edges = np.array([(b.x0, b.y0, b.x1, b.y1) for b in boxes])
    q1, q3 = np.percentile(edges, (25, 75), axis=0)
    spread = 1.5 * (q3 - q1)  # Tukey's inner fences
    return Box(*(float(np.median(values[(lo <= values) & (values <= hi)]))
                 for values, lo, hi in zip(edges.T, q1 - spread, q3 + spread)))


def _merge_parity_y(ys: dict[int, float], paper_h: float) -> dict[int, float]:
    # The reference uses twice its 2.5% paper-height matching margin:
    # offsets within that tolerance describe one shared baseline.
    if len(ys) == 2 and abs(ys[0] - ys[1]) < 0.05 * paper_h:
        return dict.fromkeys(ys, (ys[0] + ys[1]) / 2)
    return ys


FULL_BLEED_FILL = 0.96     # content over this much of the sheet = the sheet is the page
FULL_BLEED_MAX_CUT = 0.10  # ... trimmed to the page only within this much per axis

# --- Full-page tinted / halftone background page detection ---
TINTED_EDGE_TRIM_FRAC = 0.06
TINTED_BLUR_PX = 15
TINTED_TILE_PX = 32
TINTED_DARK_DELTA = 10.0
TINTED_DARK_FRAC_MIN = 0.90
TINTED_FLAT_TOL = 12.0
TINTED_FLAT_SD_MAX = 10.0
# A tinted sheet is tinted out to its edges; a shaded panel inside the type
# area leaves white margins. The band between these fractions of each side
# (inside the sheet, clear of the very edge) must be dark on most sides.
TINTED_EDGE_BAND_FRAC = (0.02, 0.06)
TINTED_EDGE_DARK_SIDES = 3


def compute_page_tint_stats(image_bgr: np.ndarray) -> tuple[float, float, np.ndarray, tuple[float, ...]]:
    """Return (median_level, flatness_sd, tile_medians, edge_levels) of the sheet.

    Downsamples 4x (when large enough) and blurs once to average out halftone
    dots, then takes medians over scaled non-overlapping tiles inside the outer
    6% trim. edge_levels are the blurred medians of the left, right, top and
    bottom bands at TINTED_EDGE_BAND_FRAC of the sheet.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    h, w = gray.shape[:2]
    if min(h, w) >= 4 * TINTED_TILE_PX:
        work = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        k = max(3, round(TINTED_BLUR_PX / 4))
        t = max(2, TINTED_TILE_PX // 4)
    else:
        work = gray
        k = TINTED_BLUR_PX
        t = TINTED_TILE_PX
    blurred = cv2.blur(work, (k, k))
    edge = _edge_band_levels(work, blurred=blurred)
    wh, ww = blurred.shape[:2]
    y0, y1 = int(wh * TINTED_EDGE_TRIM_FRAC), int(wh * (1.0 - TINTED_EDGE_TRIM_FRAC))
    x0, x1 = int(ww * TINTED_EDGE_TRIM_FRAC), int(ww * (1.0 - TINTED_EDGE_TRIM_FRAC))
    core = blurred[y0:y1, x0:x1] if (y1 > y0 and x1 > x0) else blurred
    ny = core.shape[0] // t
    nx = core.shape[1] // t
    if ny <= 0 or nx <= 0:
        lvl = _uint8_percentile(core, 50) if core.size else 255.0
        return lvl, 0.0, np.empty(0, dtype=np.float32), edge
    tiles = (
        core[:ny * t, :nx * t]
        .reshape(ny, t, nx, t)
        .transpose(0, 2, 1, 3)
        .reshape(ny * nx, t * t)
    )
    tm = np.median(tiles, axis=1).astype(np.float32)
    lvl = float(np.median(tm))
    near = tm[np.abs(tm - lvl) <= TINTED_FLAT_TOL]
    flat_sd = float(np.std(near)) if near.size else 0.0
    return lvl, flat_sd, tm, edge


def _edge_band_levels(gray: np.ndarray, blurred: np.ndarray | None = None) -> tuple[float, ...]:
    """Blurred median levels of the left, right, top and bottom edge bands."""
    if blurred is None:
        blurred = cv2.blur(gray, (TINTED_BLUR_PX, TINTED_BLUR_PX))
    h, w = blurred.shape[:2]
    a, b = TINTED_EDGE_BAND_FRAC
    xa, xb, ya, yb = int(w * a), max(int(w * a) + 1, int(w * b)), int(h * a), max(int(h * a) + 1, int(h * b))
    bands = (blurred[:, xa:xb], blurred[:, w - xb:w - xa], blurred[ya:yb, :], blurred[h - yb:h - ya, :])
    return tuple(_uint8_percentile(band, 50) if band.size else 255.0 for band in bands)


def detect_tinted_pages(
    pages,
    tile_stats: list[tuple[float, float, np.ndarray]],
) -> list[bool]:
    """Classify each page as full-sheet tinted relative to the book's paper tone."""
    from collections import Counter

    non_blank_lvls = [
        st[0] for p, st in zip(pages, tile_stats)
        if not p.blank and st[2].size > 0
    ]
    book_lvl = float(np.median(non_blank_lvls)) if non_blank_lvls else 255.0

    # Single-sided opening/closing frames in spread scans are front/back covers
    # whose colored/cream paper may be only 6-9 levels darker than aged body paper.
    spread_srcs = [
        p.source.source_page_index
        for p in pages
        if getattr(p, "source", None) and p.source.spread_side and p.source.source_page_index is not None
    ]
    src_counts = Counter(spread_srcs)
    cover_srcs = (
        {min(spread_srcs), max(spread_srcs)} if spread_srcs else set()
    )

    out: list[bool] = []
    for p, stats in zip(pages, tile_stats):
        lvl, flat_sd, tm = stats[:3]
        if p.blank or tm.size == 0:
            out.append(False)
            continue
        dark_frac = float((tm < book_lvl - TINTED_DARK_DELTA).mean())
        edge_dark = (
            sum(e <= book_lvl - TINTED_DARK_DELTA for e in stats[3]) >= TINTED_EDGE_DARK_SIDES
            if len(stats) > 3 else True
        )
        is_tinted = (
            lvl <= book_lvl - TINTED_DARK_DELTA
            and dark_frac >= TINTED_DARK_FRAC_MIN
            and flat_sd <= TINTED_FLAT_SD_MAX
            and edge_dark
        )
        if not is_tinted and getattr(p, "source", None) and p.source.spread_side:
            s_idx = p.source.source_page_index
            if s_idx in cover_srcs and src_counts[s_idx] == 1:
                if flat_sd <= TINTED_FLAT_SD_MAX:
                    is_tinted = True
        out.append(is_tinted)
    return out

# --- Pass 2 / Pass 3 nombre alignment constants (physical units: mm) ---
NOMBRE_MIN_GROUP_PAGES = 6           # min consistent pages per parity
NOMBRE_MIN_SEQ_SUPPORT_FRAC = 0.15   # sequential support >= max(8, 15% of pages)
NOMBRE_MAX_GROUP_MAD_X_MM = 3.5      # max original-position MAD_x for geometry
NOMBRE_MAX_GROUP_MAD_Y_MM = 2.5      # max original-position MAD_y for geometry
NOMBRE_MIRROR_TOL_FRAC = 0.12        # |fx_0 + fx_1 - 1.0| <= 0.12 for outer-corner mirror
NOMBRE_INLIER_MIN_FRAC = 0.75        # min fraction within +-10mm x +-8mm of consensus
NOMBRE_CENTER_P90_MAX_MM = 8.0       # max P90 x deviation for centered folios

NOMBRE_ACCEPT_SEQ_Y_MM = 14.0
NOMBRE_ACCEPT_X_MM = 10.0            # same original-position window as the book inlier check
NOMBRE_ACCEPT_POS_Y_MM = 7.0
NOMBRE_SIZE_MAX_RATIO = 2.5          # reject boxes >2.5x median folio height (running-head fusion)


@dataclass
class NombreAlignReport:
    activated: bool = False
    activation_mode: str = "none"    # "sequence" | "geometry" | "none"
    reason: str = ""
    dom_offset: Optional[int] = None
    dom_offset_count: int = 0
    nb_mode_x: str = "none"          # "outer" | "center"
    side_by_parity: dict[int, str] = field(default_factory=dict)
    target_x_mm: dict[int, float] = field(default_factory=dict)
    target_y_mm: Optional[float] = None
    target_y_by_parity_mm: dict[int, float] = field(default_factory=dict)
    n_adjusted: int = 0
    n_adjusted_seq: int = 0
    n_adjusted_pos: int = 0
    n_rejected_outlier: int = 0
    n_rejected_size: int = 0
    n_clamped_x: int = 0
    n_clamped_y: int = 0
    mapped_body_ids: set[int] = field(default_factory=set)


def _page_dpi(p, use_dpi: bool, fallback_dpi: float = 600.0) -> float:
    return float(p.dpi) if (use_dpi and p.dpi) else fallback_dpi


def _px_to_mm(px: float, dpi: float) -> float:
    return px / dpi * 25.4


def _mm_to_px(mm: float, dpi: float) -> float:
    return mm / 25.4 * dpi


def _crop_to_out_mm(box: Box, crop: Box, dpi: float) -> tuple[float, float, float, float]:
    return (
        _px_to_mm(box.x0 - crop.x0, dpi),
        _px_to_mm(box.y0 - crop.y0, dpi),
        _px_to_mm(box.x1 - crop.x0, dpi),
        _px_to_mm(box.y1 - crop.y0, dpi),
    )


def _x_anchor(x0: float, x1: float, side: str) -> float:
    if side == "left":
        return x0
    if side == "right":
        return x1
    return (x0 + x1) / 2.0


OUTER_FOLIO_MIN_GAP_MM = 8.0
OUTER_FOLIO_MIRROR_MM = 5.0
# apply the outer-folio frame only when centring the body alone would leave
# the folio column closer than this to the fore edge
OUTER_FOLIO_GATE_MM = 6.0


def _outer_folio_frame(pages, bodies, anchored) -> dict:
    """Return per-parity (left, inner inset, frame width, outer inset), in inches."""
    samples = {0: [], 1: []}
    for p in pages:
        m = p.margin
        n = m.nombre_box
        if (anchored.get(id(p)) != "h" or p.blank or m.tinted or n is None
                or m.nombre_source not in ("ocr", "folio", "manual")):
            continue
        b = bodies[id(p)][1]
        dpi = p.dpi
        cx, cy = (n.x0 + n.x1) / 2, (n.y0 + n.y1) / 2
        fx, fy = cx / m.page_w, cy / m.page_h
        if not (0 < fx < 0.25 or 0.75 < fx < 1):
            continue
        if not (0 < fy < 0.16 or 0.84 < fy < 1):
            continue
        if b.y0 <= cy <= b.y1:
            continue
        if not (0.2 < _px_to_mm(n.width, dpi) <= 30.0
                and 0.5 < _px_to_mm(n.height, dpi) <= 15.0):
            continue
        left = fx < 0.25
        gap = b.x0 - cx if left else cx - b.x1
        inner = m.page_w - b.x1 if left else b.x0
        span = b.x1 - n.x0 if left else n.x1 - b.x0
        outer = n.x0 if left else m.page_w - n.x1
        samples[p.source.page_index % 2].append(
            (left, fy < 0.16, gap / dpi, inner / dpi, span / dpi, outer / dpi)
        )

    tol = OUTER_FOLIO_MIRROR_MM / 25.4
    minimum = OUTER_FOLIO_MIN_GAP_MM / 25.4
    frames = {}
    for par, rows in samples.items():
        if len(rows) < NOMBRE_MIN_GROUP_PAGES:
            return {}
        left, top = Counter(row[:2] for row in rows).most_common(1)[0][0]
        same_corner = [row[2:] for row in rows if row[:2] == (left, top)]
        gap, inner, span, outer = np.median(same_corner, axis=0)
        inliers = sum(abs(g - gap) <= tol and abs(o - outer) <= tol
                      for g, _, _, o in same_corner)
        if gap < minimum or inliers < max(NOMBRE_MIN_GROUP_PAGES, NOMBRE_INLIER_MIN_FRAC * len(rows)):
            return {}
        frames[par] = (left, top, gap, inner, span, outer)

    l0, t0, g0, _, s0, o0 = frames[0]
    l1, t1, g1, _, s1, o1 = frames[1]
    if l0 == l1 or t0 != t1 or max(abs(g0 - g1), abs(s0 - s1), abs(o0 - o1)) > tol:
        return {}
    return {par: (left, inner, span, outer)
            for par, (left, _, _, inner, span, outer) in frames.items()}


def normalize_margins_pass1(pages, output_margin_mm: float = 5.0) -> dict:
    """Pass 1: Uniform page size with a type-area reference per parity.

    Sets margin.crop, margin.target_w/h, margin.fill, and Flag.CONTENT_SCALED_DOWN.
    Returns Pass-1 metadata for Pass 2/3 folio refinement (empty dict if no pages).
    """
    have = [p for p in pages if p.margin and p.margin.content]
    if not have:
        return {}
    use_dpi = all(p.dpi for p in have)
    # Match RenderSettings.target_dpi (600) when dpi is unknown so margin_px
    # and the renderer's physical page size share the same pixel-to-mm scale.
    fallback_dpi = 600.0

    def unit(p):  # pixels per output unit (inch, or pixel without dpi)
        return p.dpi if use_dpi else 1.0

    default_margin = output_margin_mm / 25.4 * (1.0 if use_dpi else fallback_dpi)
    reliable = [p for p in have if p.margin.confidence >= 0.2] or have
    UNIFORM_PCT = 97.5
    uni_w = float(np.percentile([p.margin.content.width / unit(p) for p in reliable], UNIFORM_PCT))
    uni_h = float(np.percentile([p.margin.content.height / unit(p) for p in reliable], UNIFORM_PCT))

    bodies = type_area_bodies(have)
    sized = [p for p in reliable if id(p) in bodies and p.margin.page_w and p.margin.page_h]

    # -- which pages are registered: start corner near the group consensus --
    groups: dict = {}
    for p in sized:
        d = bodies[id(p)][0]
        groups.setdefault((d, p.source.page_index % 2), []).append(p)
    frames = {}
    column_width = {}
    for key, ps in groups.items():
        samples = [bodies[id(p)][1] for p in ps]
        frames[key] = _type_frame([
            Box(b.x0 / unit(p), b.y0 / unit(p), b.x1 / unit(p), b.y1 / unit(p))
            for p, b in zip(ps, samples)
        ])
        if key[0] == "v":
            widths = [r.box.width / unit(p) for p in ps for r in p.regions or ()
                      if r.kind == RegionKind.TEXT and _line_dir(r.box) == "v"]
            column_width[key] = float(np.median(widths)) if widths else 0.0

    def body_point(p, d, frame):
        b = bodies[id(p)][1]
        if d == "v":
            u = unit(p)
            dl, dr = b.x0 / u - frame.x0, b.x1 / u - frame.x1
            # A missing first column moves the right edge inward by a
            # column pitch. Half a typical glyph width distinguishes that
            # displacement from variations in the ends of OCR boxes.
            width = column_width[d, p.source.page_index % 2]
            if abs(dr) - abs(dl) > width / 2:
                return (frame.x1 + dl) * u, b.y0
        return _start_corner(d, b)

    def anchor_tolerance(p):
        if use_dpi:
            return ANCHOR_TOL_IN
        return ANCHOR_TOL_FRAC * max(p.margin.page_w or 0, p.margin.page_h or 0)

    anchored: dict = {}
    per_dir = {d: sum(len(ps) for k, ps in groups.items() if k[0] == d) for d in ("v", "h")}
    main_dir = max(per_dir, key=per_dir.get)
    for key, ps in groups.items():
        if len(ps) < ANCHOR_MIN_GROUP and key[0] != main_dir:
            # two yokogaki pages in a tategaki book (the cover, the colophon)
            # are no type area: registering them pushed the cover's title
            # into a corner (img20261121_0015 p1). Only a short book's own
            # direction is trusted without a consensus.
            continue
        pos = [(body_point(p, key[0], frames[key]), p) for p in ps]
        if len(ps) >= ANCHOR_MIN_GROUP:
            mx = float(np.median([c[0] / unit(p) for c, p in pos]))
            my = float(np.median([c[1] / unit(p) for c, p in pos]))
        for (cx, cy), p in pos:
            if len(ps) >= ANCHOR_MIN_GROUP:
                tol = anchor_tolerance(p)
                if abs(cx / unit(p) - mx) > tol or abs(cy / unit(p) - my) > tol:
                    continue
            anchored[id(p)] = key[0]

    # -- type area size per direction, from full pages --
    def dims(d):
        ps = [p for p in sized if anchored.get(id(p)) == d]
        if not ps:
            return None
        ws = [bodies[id(p)][1].width / unit(p) for p in ps]
        hs = [bodies[id(p)][1].height / unit(p) for p in ps]
        fw = [w for w in ws if w >= FULL_TYPE_FRAC * float(np.percentile(ws, 90))]
        fh = [h for h in hs if h >= FULL_TYPE_FRAC * float(np.percentile(hs, 90))]
        full = [p for p, w, h in zip(ps, ws, hs)
                if w >= FULL_TYPE_FRAC * float(np.percentile(ws, 90))
                and h >= FULL_TYPE_FRAC * float(np.percentile(hs, 90))] or ps
        return float(np.median(fw)), float(np.median(fh)), ps, full

    tdims = {d: dims(d) for d in ("v", "h")}
    vertical_widths = []
    for key, ps in groups.items():
        if key[0] != "v":
            continue
        # Measure the frame width after removing the observed scan translation.
        # Otherwise its two edge medians can inherit different scan shifts.
        aligned_boxes = []
        for p in ps:
            b = bodies[id(p)][1]
            cx, cy = body_point(p, "v", frames[key])
            u = unit(p)
            aligned_boxes.append(Box((b.x0 - cx) / u, (b.y0 - cy) / u,
                                     (b.x1 - cx) / u, (b.y1 - cy) / u))
        vertical_widths.append(_type_frame(aligned_boxes).width)
    dom = max((d for d in tdims if tdims[d]), key=lambda d: len(tdims[d][2]), default=None)
    outer_frame = _outer_folio_frame(sized, bodies, anchored) if use_dpi and dom == "h" else {}
    outer_frame_ids: set = set()
    if dom is not None:
        tw, _, _, full = tdims[dom]
        side = float(np.median([(bodies[id(p)][1].x0 + p.margin.page_w - bodies[id(p)][1].x1)
                                / 2 / unit(p) for p in full]))
        W = tw + 2 * max(side, default_margin)
        # Keep each sheet's measurements paired. The sum equals page_h in
        # these paper-relative, deskewed coordinates.
        paper_h = float(np.median([p.margin.page_h / unit(p) for p in full]))
        heights = []
        for p in full:
            b = bodies[id(p)][1]
            u = unit(p)
            top, bottom = b.y0 / u, (p.margin.page_h - b.y1) / u
            if not use_dpi:
                # Without physical paper dimensions, keep the requested
                # margin under the renderer's fallback DPI.
                top, bottom = max(top, default_margin), max(bottom, default_margin)
            heights.append(top + b.height / u + bottom)
        H = max(paper_h, float(np.median(heights)))
    else:
        W, H = uni_w + 2 * default_margin, uni_h + 2 * default_margin
    if outer_frame and dom is not None:
        # Only an exception: keep the centred body unless that placement
        # would push the outer folio column against the paper edge. A book
        # whose folios already keep a fore-edge margin when the body is
        # centred (高等学校 教科と探究: ~12 mm vs ~10 mm in the scan) is left as is.
        centred_clear = min((W + tw) / 2 - frame[2] for frame in outer_frame.values())
        if centred_clear >= OUTER_FOLIO_GATE_MM / 25.4:
            outer_frame = {}
    if outer_frame:
        # Centre the virtual type area including the folio column, with one
        # shared outer clearance for the two facing pages.
        frame_w = sum(frame[2] for frame in outer_frame.values()) / 2
        W = max(W, frame_w + 2 * default_margin)
        outer_clearance = (W - frame_w) / 2

    anchors = {}
    for d in ("v", "h"):
        if tdims[d] is None:
            continue
        tw_d = float(np.median(vertical_widths)) if d == "v" else tdims[d][0]
        ys = {}
        for par in (0, 1):
            key = (d, par)
            if key not in frames:
                continue
            frame = frames[key]
            ps = [p for p in groups[key] if id(p) in anchored]
            if not ps:
                continue
            x = (W + tw_d) / 2 if d == "v" else (W - tw_d) / 2
            top = max(frame.y0, 0.0 if use_dpi else default_margin)
            bottom = max(float(np.median([p.margin.page_h / unit(p) for p in ps]))
                         - frame.y1, 0.0 if use_dpi else default_margin)
            height = frame.height
            ys[par] = (H - height) * top / (top + bottom) if top + bottom else (H - height) / 2
            anchors[key] = (x, ys[par])
        for par, y in _merge_parity_y(ys, H).items():
            anchors[d, par] = (anchors[d, par][0], y)

    points = {}

    matter: set = set()
    _nums = [p.source.page_index for p in have if p.page_number is not None]
    num_lo, num_hi = (min(_nums), max(_nums)) if _nums else (None, None)

    def frame_ok(p, d):  # does this page show the type area of direction d?
        td = tdims.get(d)
        if td is None or id(p) not in bodies:
            return False
        if d != main_dir and len(td[2]) < FRAME_MINOR_DIR_MIN:
            return False
        b = bodies[id(p)][1]
        long_, ref = (b.width, td[0]) if d == "h" else (b.height, td[1])
        return long_ / unit(p) >= FRAME_FULL_LINE_FRAC * ref

    for p in have:
        u = unit(p)
        tw_px, th_px = W * u, H * u
        c = p.margin.content
        margin_px = output_margin_mm / 25.4 * (p.dpi if use_dpi else fallback_dpi)
        # the crop only has to CONTAIN the content (print running close to
        # the paper edge -- a full-width rule, a cover -- is legitimate); it
        # grows, and the page is scaled down, only when the content itself
        # is larger than the page
        # (without paper statistics the page size is a guess, so keep the
        # output margin around the content as before)
        pad = 0.0 if dom is not None else 2 * margin_px
        if p.margin.confidence >= 0.2:
            crop_w, crop_h = max(tw_px, c.width + pad), max(th_px, c.height + pad)
        else:
            crop_w, crop_h = tw_px, th_px
        d = anchored.get(id(p))
        # a page inside the numbered run (from the first to the last page
        # with a folio read or inferred) belongs to the body; only the front
        # and back matter outside it (cover, title, colophon, advertisements)
        # fall to (3)
        numbered = num_lo is None or num_lo <= p.source.page_index <= num_hi
        par = p.source.page_index % 2
        body = bodies.get(id(p))
        if body and body[0] == main_dir and (body[0], par) in anchors and (id(p) in anchored or frame_ok(p, body[0])):
            direction = body[0]
            # (1) the virtual type area (版面, as if every line were full)
            # sits centred left-right at the book's top/bottom ratio
            ax, ay = anchors[direction, par]
            frame = frames[direction, par]
            cx, cy = body_point(p, direction, frame)
            gx, gy = _start_corner(direction, frame)
            tol = anchor_tolerance(p)
            # Transfer each edge with the same rule on every page. An edge
            # outside the registration tolerance uses the original group
            # position even when the other edge is well observed.
            if abs(cx / u - gx) > tol:
                cx = gx * u
            if abs(cy / u - gy) > tol:
                cy = gy * u
            points[id(p)] = (direction, cx, cy)
            x0, y0 = cx - ax * u, cy - ay * u
            floor = 0.0
        else:
            # proportional position on the paper; centred without a page size.
            # An unnumbered front/back-matter page without the type area
            # (cover, colophon, advertisement) is placed again after Pass 2 by
            # the pages' mean correction (place_matter_pages).
            if dom is not None and not numbered:
                matter.add(id(p))
            fx = (c.x0 + c.width / 2) / p.margin.page_w if p.margin.page_w else 0.5
            fy = (c.y0 + c.height / 2) / p.margin.page_h if p.margin.page_h else 0.5
            x0 = c.x0 + c.width / 2 - fx * crop_w
            y0 = c.y0 + c.height / 2 - fy * crop_h
            floor = margin_px
        if (outer_frame and not p.blank and not p.margin.tinted and p.margin.page_w
                and (numbered or (d == "h" and frame_ok(p, d)))):
            left, inner, span, outer = outer_frame[p.source.page_index % 2]
            # Register on the binding side. A short or unregistered text block
            # may not show that edge, so fall back to the scan's paper edge.
            body = bodies.get(id(p))
            inset = None
            if body and body[0] == "h":
                b = body[1]
                inset = p.margin.page_w - b.x1 if left else b.x0
            if inset is not None and abs(inset / u - inner) <= ANCHOR_TOL_IN:
                folio_edge = p.margin.page_w - inset - span * u if left else inset + span * u
            else:
                folio_edge = outer * u if left else p.margin.page_w - outer * u
            x0 = folio_edge - outer_clearance * u if left else folio_edge + outer_clearance * u - crop_w
            outer_frame_ids.add(id(p))
        p.margin.fill = False
        if getattr(p.margin, "tinted", False) and p.margin.page_w and p.margin.page_h:
            # Full-sheet tinted page: treat the entire sheet as content and
            # route to full-bleed trim when aspect/scale matches target size.
            c_sheet = Box(0.0, 0.0, p.margin.page_w, p.margin.page_h)
            s = min(c_sheet.width / tw_px, c_sheet.height / th_px)
            fw, fh = tw_px * s, th_px * s
            if abs(s - 1.0) <= FULL_BLEED_MAX_CUT and max(c_sheet.width / fw, c_sheet.height / fh) <= 1.0 + FULL_BLEED_MAX_CUT:
                x0 = c_sheet.x0 + (c_sheet.width - fw) / 2.0
                y0 = c_sheet.y0 + (c_sheet.height - fh) / 2.0
                p.margin.crop = Box(x0, y0, x0 + fw, y0 + fh)
                p.margin.target_w, p.margin.target_h = tw_px, th_px
                p.margin.fill = True
                p.flags = [f for f in p.flags if f != Flag.CONTENT_SCALED_DOWN]
                continue
            cw_t = max(tw_px, c_sheet.width)
            ch_t = max(th_px, c_sheet.height)
            x0 = c_sheet.x0 + (c_sheet.width - cw_t) / 2.0
            y0 = c_sheet.y0 + (c_sheet.height - ch_t) / 2.0
            p.margin.crop = Box(x0, y0, x0 + cw_t, y0 + ch_t)
            p.margin.target_w, p.margin.target_h = tw_px, th_px
            p.flags = [f for f in p.flags if f != Flag.CONTENT_SCALED_DOWN]
            if cw_t > tw_px * 1.001 or ch_t > th_px * 1.001:
                p.flags.append(Flag.CONTENT_SCALED_DOWN)
            continue
        if p.margin.confidence >= 0.2 and p.margin.page_w and p.margin.page_h and (
                crop_w > tw_px * 1.001 or crop_h > th_px * 1.001) and (
                c.width >= FULL_BLEED_FILL * p.margin.page_w
                and c.height >= FULL_BLEED_FILL * p.margin.page_h):
            # the content is the whole sheet (a black chapter-title page, a
            # cover) and larger than the book's page: a sheet scanned past
            # the trim (img20261121_0010 p15: the black paper 4% wider than
            # the book, its top and bottom cut by the scan). Shrinking it
            # left white bands; the trim-size window of the sheet is the page.
            s = min(c.width / tw_px, c.height / th_px)
            fw, fh = tw_px * s, th_px * s
            if abs(s - 1.0) <= FULL_BLEED_MAX_CUT and max(c.width / fw, c.height / fh) <= 1.0 + FULL_BLEED_MAX_CUT:
                x0 = c.x0 + (c.width - fw) / 2.0
                y0 = c.y0 + (c.height - fh) / 2.0
                p.margin.crop = Box(x0, y0, x0 + fw, y0 + fh)
                p.margin.target_w, p.margin.target_h = tw_px, th_px
                p.margin.fill = True
                p.flags = [f for f in p.flags if f != Flag.CONTENT_SCALED_DOWN]
                continue
        if p.margin.confidence >= 0.2:
            # never clip: shift the crop minimally to contain the content,
            # keeping up to `floor` of white around it where there is room
            fx_ = min(floor, max(0.0, (crop_w - c.width) / 2.0))
            fy_ = min(floor, max(0.0, (crop_h - c.height) / 2.0))
            x0 = max(min(x0, c.x0 - fx_), c.x1 + fx_ - crop_w)
            y0 = max(min(y0, c.y0 - fy_), c.y1 + fy_ - crop_h)
            n = p.margin.nombre_box
            if n is not None and p.margin.nombre_source in ("folio", "ocr", "manual"):
                # A supplied folio can be outside the ink box even when
                # Pass 2 cannot use it for alignment. Keep it in the crop
                # on each axis where it fits together with the content.
                left, right = min(c.x0, n.x0), max(c.x1, n.x1)
                top, bottom = min(c.y0, n.y0), max(c.y1, n.y1)
                if right - left <= crop_w:
                    x0 = max(min(x0, left), right - crop_w)
                if bottom - top <= crop_h:
                    y0 = max(min(y0, top), bottom - crop_h)
        p.margin.crop = Box(x0, y0, x0 + crop_w, y0 + crop_h)
        p.margin.target_w, p.margin.target_h = tw_px, th_px
        # recomputed every time (remargin re-runs this on stored params)
        p.flags = [f for f in p.flags if f != Flag.CONTENT_SCALED_DOWN]
        if crop_w > tw_px * 1.001 or crop_h > th_px * 1.001:
            p.flags.append(Flag.CONTENT_SCALED_DOWN)

    return {
        "have": have,
        "anchored_ids": set(anchored.keys()),
        "outer_frame_ids": outer_frame_ids,
        "matter_ids": matter,
        "bodies": bodies,
        "body_points": points,
        "main_dir": main_dir,
        "use_dpi": use_dpi,
        "fallback_dpi": fallback_dpi,
    }


NOMBRE_BLEED_MM = 3.0   # regions this close to the page image edge are bleed decoration
# Ink printed off the paper edge (tint bands, chapter-opener art, edge rules)
# may lose this much to keep the page aligned; text never does. Ink counts
# as printed off the edge when it comes within BLEED_EDGE_MM of it -- the
# same edge band the no-clip clamp keeps clear; a mark further in is content.
BLEED_TRIM_MM = 3.0
BLEED_EDGE_MM = 1.2


def glyph_components(image: np.ndarray, deskew: Deskew, dpi: float) -> list[Box]:
    """Find adjacent glyphs, including text printed over a tint or photo."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    scale = min(1.0, 150 / dpi)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    if abs(deskew.angle_deg) > 1e-3:
        matrix = cv2.getRotationMatrix2D((sw / 2, sh / 2), deskew.angle_deg, 1)
        gray = cv2.warpAffine(gray, matrix, (sw, sh), borderValue=255)
    # Average residual screen dots before measuring local contrast.
    gray = cv2.GaussianBlur(gray, (3, 3), 0.65)
    unit = dpi * scale / 25.4
    # A stroke is darker (or lighter for reversed type) than both sides
    # of its local background. Unlike a mean threshold this does not trace
    # the perimeter of a uniformly shaded rectangular chapter tab.
    window = max(3, round(1.6 * unit) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (window, window))
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel) >= 27
    light_window = max(3, round(2.2 * unit) | 1)
    light = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, light_window, -18)
    light[gray < 195] = 0
    candidates = []
    for mask, reversed_type in ((dark, False), (light, True)):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        xs, ys, widths, heights, areas = stats[1:].T
        keep = ((xs > 0) & (ys > 0) & (xs + widths < sw) & (ys + heights < sh)
                & (widths >= 0.5 * unit) & (heights >= 1.2 * unit)
                & (widths <= 10 * unit) & (heights <= 10 * unit)
                & (widths >= 0.16 * heights) & (widths <= 2.4 * heights)
                & (areas >= 0.15 * widths * heights) & (areas <= 0.91 * widths * heights))
        for x, y, bw, bh, _ in stats[1:][keep].tolist():
            if reversed_type:
                # A light glyph sits in a dark field. Exclude the white
                # counters and spaces between dark strokes on ordinary paper.
                pad = max(2, round(bh / 5))
                patch = gray[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad]
                borders = (gray[y:y + bh, x - 1], gray[y:y + bh, x + bw],
                           gray[y - 1, x:x + bw], gray[y + bh, x:x + bw])
                if cv2.mean(patch)[0] > 194 or any(
                    np.count_nonzero(edge > 225) * 2 >= edge.size for edge in borders
                ):
                    continue
            candidates.append((x, y, bw, bh, reversed_type))
    groups = defaultdict(list)
    paired = set()
    cell = max(1, round(18 * unit))
    for i, (x, y, bw, bh, light_ink) in enumerate(candidates):
        cx, cy = x + bw / 2, y + bh / 2
        col, row = int(cx // cell), int(cy // cell)
        for gx in range(col - 1, col + 2):
            for gy in range(row - 1, row + 2):
                for j, px, py, ph, other_light in groups.get((gx, gy), ()):
                    with_light = light_ink or other_light
                    if min(bh, ph) < (0.32 if with_light else 0.55) * max(bh, ph):
                        continue
                    dx, dy = abs(cx - px), abs(cy - py)
                    em = max(bh, ph)
                    same_baseline = with_light and abs(y + bh - (py + ph / 2)) < 0.3 * em
                    if ((dy <= 0.32 * em or same_baseline) and 0.4 * em <= dx <= 1.7 * em
                            or dx <= 0.32 * em and 0.65 * em <= dy <= 1.7 * em):
                        paired.update((i, j))
        groups[col, row].append((i, cx, cy, bh, light_ink))
    glyph_px = [candidates[i][:4] for i in paired]
    ornament_px = _ornament_boxes(gray, sw, sh, unit, glyph_px)
    return [Box(x * w / sw, y * h / sh, (x + bw) * w / sw, (y + bh) * h / sh)
            for x, y, bw, bh in glyph_px + ornament_px]


def _component_labels(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Connected-component label of each of n nodes joined by edges (i, j)."""
    label = np.arange(n)
    if len(i) == 0:
        return label
    while True:
        before = label.copy()
        np.minimum.at(label, i, label[j])
        np.minimum.at(label, j, label[i])
        while True:                      # pointer jumping to the root label
            nxt = label[label]
            if np.array_equal(nxt, label):
                break
            label = nxt
        if np.array_equal(label, before):
            return label


def _ornament_boxes(
    gray: np.ndarray, sw: int, sh: int, unit: float,
    glyph_px: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Find ornament bands (rows/columns of >=3 small marks) near protected glyphs."""
    if not glyph_px:
        return []
    orn_win = max(5, round(5.5 * unit) | 1)
    orn_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (orn_win, orn_win))
    orn_mask = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, orn_kernel) >= 27
    _, _, stats, _ = cv2.connectedComponentsWithStats(orn_mask.astype(np.uint8))
    if len(stats) <= 1:
        return []
    xs, ys, widths, heights, areas = stats[1:].T
    keep = ((xs > 0) & (ys > 0) & (xs + widths < sw) & (ys + heights < sh)
            & (widths >= 0.35 * unit) & (heights >= 0.35 * unit)
            & (np.maximum(widths, heights) >= 1.0 * unit)
            & (widths <= 6.0 * unit) & (heights <= 6.0 * unit)
            & (areas >= 4) & (areas >= 0.15 * widths * heights))
    cands = [tuple(row[:4]) for row in stats[1:][keep].tolist()]
    if len(cands) < 3:
        return []

    # Sort marks by `centre` so only neighbours within ±3.9 * unit are compared
    # (thick <= 6.0 * unit => 0.65 * max(thick) <= 3.9 * unit).
    box = np.asarray(cands, dtype=np.float64)
    bx, by, bw, bh = box.T
    bx1, by1 = bx + bw, by + bh
    reach = 4.5 * unit
    max_dc = 0.65 * 6.0 * unit + 1e-9
    g = np.asarray(glyph_px, dtype=np.float64)
    gx, gy, gw, gh = g.T
    gx1, gy1 = gx + gw, gy + gh
    n = len(cands)
    accepted: set[int] = set()
    for vertical in (False, True):
        if not vertical:
            centre, along0, along1, thick = by + bh / 2, bx, bx1, bh
        else:
            centre, along0, along1, thick = bx + bw / 2, by, by1, bw
        c_ord = np.argsort(centre, kind="mergesort")
        c_s = centre[c_ord]
        a0_s = along0[c_ord]
        a1_s = along1[c_ord]
        t_s = thick[c_ord]
        pairs_i, pairs_j = [], []
        k = 1
        while k < n:
            dc = c_s[k:] - c_s[:-k]
            active = dc <= max_dc
            if not np.any(active):
                break
            idx = np.flatnonzero(active)
            j_idx = idx + k
            t_max = np.maximum(t_s[idx], t_s[j_idx])
            gap = np.maximum(0.0, np.maximum(a0_s[idx], a0_s[j_idx])
                             - np.minimum(a1_s[idx], a1_s[j_idx]))
            ok = ((dc[idx] <= 0.65 * t_max)
                  & (gap <= np.maximum(reach, 2.2 * t_max)))
            if np.any(ok):
                pairs_i.append(c_ord[idx[ok]])
                pairs_j.append(c_ord[j_idx[ok]])
            k += 1
        if not pairs_i:
            continue
        label = _component_labels(n, np.concatenate(pairs_i), np.concatenate(pairs_j))
        ord_l = np.argsort(label)
        sorted_l = label[ord_l]
        splits = np.flatnonzero(np.diff(sorted_l)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [n]))
        for s, e in zip(starts.tolist(), ends.tolist()):
            if e - s < 3:
                continue
            comp = ord_l[s:e]
            x0, y0 = bx[comp].min(), by[comp].min()
            x1, y1 = bx1[comp].max(), by1[comp].max()
            bw_band, bh_band = x1 - x0, y1 - y0
            if (not vertical and bw_band <= bh_band) or (vertical and bh_band <= bw_band):
                continue
            if not vertical:
                near = ((bh_band <= 1.45 * gh)
                        & (np.minimum(x1, gx1) - np.maximum(x0, gx) >= -2.5 * gh)
                        & (np.maximum(0.0, np.maximum(y0, gy) - np.minimum(y1, gy1)) <= 1.8 * gh))
            else:
                near = ((bw_band <= 1.45 * gw)
                        & (np.minimum(y1, gy1) - np.maximum(y0, gy) >= -2.5 * gw)
                        & (np.maximum(0.0, np.maximum(x0, gx) - np.minimum(x1, gx1)) <= 1.8 * gw))
            if np.count_nonzero(near) >= 2:
                accepted.update(comp.tolist())

    return [cands[i] for i in sorted(accepted)]


def _is_false_nombre(p) -> bool:
    """True when nombre_box sits inside a figure or a multi-char body text line."""
    m = p.margin
    nb = m.nombre_box if m else None
    if nb is None:
        return False
    for r in p.regions or []:
        if nb.x0 >= r.box.x0 - 2 and nb.x1 <= r.box.x1 + 2 and nb.y0 >= r.box.y0 - 2 and nb.y1 <= r.box.y1 + 2:
            if r.kind == RegionKind.FIGURE:
                return True
            if r.kind == RegionKind.TEXT and len((r.ocr_text or "").strip()) >= 5:
                return True
    return False


def folio_not_found(p) -> bool:
    """True when normal folio search did not find a valid page number on this page."""
    return (
        p.page_number is None
        or p.page_number_source == "inferred"
        or _is_false_nombre(p)
    )


def _folio_band_glyphs(gray: np.ndarray, unit: float) -> list[tuple[int, int, int, int]]:
    """Find isolated dark digit-shaped strokes in the top/bottom folio bands."""
    sh, sw = gray.shape
    glyph_px = []
    band = max(1, round(sh * NOMBRE_BAND_FRAC))
    for y0 in (0, sh - band):
        strip = gray[y0:y0 + band]
        _, mask = cv2.threshold(strip, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, bw, bh, area in stats[1:].tolist():
            if not (0 < x and x + bw < sw and 0 < y and y + bh < band
                    and 1.2 * unit <= bh <= 5 * unit and 0.16 * bh <= bw <= 3 * bh
                    and 0.14 * bw * bh <= area <= 0.90 * bw * bh):
                continue
            if bw > 1.3 * bh:
                inset = max(1, bw // 4)
                core = mask[y:y + bh, x + inset:x + bw - inset]
                if np.count_nonzero(core, axis=0).min() > 0.4 * bh:
                    continue
            patch = strip[y - 1:y + bh + 1, x - 1:x + bw + 1]
            if patch.min() < 150 and np.median(patch[[0, -1], :]) > 200:
                glyph_px.append((x, y0 + y, bw, bh))
    return glyph_px


def detect_edge_folio_box(image: np.ndarray, p, dpi: float) -> Optional[Box]:
    """Fallback: find an edge/corner folio missed by normal folio search.

    Only runs on pages where normal search failed (folio_not_found(p)).
    Returns a bounding Box only when a digit-like stroke outside existing
    regions extends outside the current crop or content box.
    """
    m = p.margin
    if m is None or m.crop is None or p.blank or not folio_not_found(p):
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    scale = min(1.0, 150 / dpi)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    if abs(p.deskew.angle_deg) > 1e-3:
        matrix = cv2.getRotationMatrix2D((sw / 2, sh / 2), p.deskew.angle_deg, 1)
        gray = cv2.warpAffine(gray, matrix, (sw, sh), borderValue=255)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.65)
    unit = dpi * scale / 25.4
    raw = _folio_band_glyphs(gray, unit)
    if not raw:
        return None

    c = m.crop
    content = m.content
    edge = _mm_to_px(1.5, dpi)
    sx, sy = w / sw, h / sh
    cands = []
    for x, y, bw, bh in raw:
        bx0, by0, bx1, by1 = x * sx, y * sy, (x + bw) * sx, (y + bh) * sy
        if bx0 < edge or by0 < edge or bx1 > w - edge or by1 > h - edge:
            continue
        if any(r.box.x0 - 2 <= bx0 and bx1 <= r.box.x1 + 2
               and r.box.y0 - 2 <= by0 and by1 <= r.box.y1 + 2
               for r in (p.regions or [])):
            continue
        out_crop = (bx0 < c.x0 - 0.5 or bx1 > c.x1 + 0.5
                    or by0 < c.y0 - 0.5 or by1 > c.y1 + 0.5)
        out_content = content is not None and (
            bx0 < content.x0 - 0.5 or bx1 > content.x1 + 0.5
            or by0 < content.y0 - 0.5 or by1 > content.y1 + 0.5
        )
        if out_crop or out_content:
            cands.append((bx0, by0, bx1, by1, out_crop))
    if not cands:
        return None

    # Keep only the band (top vs bottom) and side cluster that needs protection.
    top = [b for b in cands if (b[1] + b[3]) / 2 < h / 2]
    bot = [b for b in cands if (b[1] + b[3]) / 2 >= h / 2]
    if top and bot:
        top_oc = sum(1 for b in top if b[4])
        bot_oc = sum(1 for b in bot if b[4])
        cands = bot if bot_oc >= top_oc else top

    if max(b[2] for b in cands) - min(b[0] for b in cands) > _mm_to_px(25.0, dpi):
        left = [b for b in cands if (b[0] + b[2]) / 2 < w / 2]
        right = [b for b in cands if (b[0] + b[2]) / 2 >= w / 2]
        if left and right:
            left_oc = sum(1 for b in left if b[4])
            right_oc = sum(1 for b in right if b[4])
            cands = left if left_oc > right_oc else right

    return Box(
        min(b[0] for b in cands) - sx,
        min(b[1] for b in cands) - sy,
        max(b[2] for b in cands) + sx,
        max(b[3] for b in cands) + sy,
    )


def detect_predicted_folio_box(
    image: np.ndarray,
    pages,
    idx: int,
    dpi: float,
) -> Optional[Box]:
    """Predict folio position from same-parity trusted pages and protect local digit ink.

    Only runs on ``folio_not_found(p)`` pages. Maps the median output-space
    ``nombre_box`` offset of same-parity trusted pages back into this page's
    deskewed coordinates, then searches a small local ROI (+-5mm X, +-4mm Y)
    at full resolution for isolated digit-sized strokes. Returns a Box only
    when such ink exists outside ``m.content`` (so margin-fill would otherwise
    whiten it away); returns None when no digit ink is found.
    """
    p = pages[idx]
    m = p.margin
    if m is None or m.crop is None or p.blank or not folio_not_found(p):
        return None

    par = idx % 2
    pts = []
    for k, pk in enumerate(pages):
        if k % 2 != par or pk.blank or folio_not_found(pk):
            continue
        mk = pk.margin
        if not (mk and mk.crop and mk.nombre_box and mk.nombre_source != "geom"):
            continue
        nb, cr = mk.nombre_box, mk.crop
        pts.append((nb.x0 - cr.x0, nb.y0 - cr.y0, nb.x1 - cr.x0, nb.y1 - cr.y0))
    if len(pts) < 3:
        return None

    med = np.median(pts, axis=0)
    pred = Box(
        m.crop.x0 + float(med[0]),
        m.crop.y0 + float(med[1]),
        m.crop.x0 + float(med[2]),
        m.crop.y0 + float(med[3]),
    )

    h, w = image.shape[:2]
    unit = dpi / 25.4
    pad_x, pad_y = 5.0 * unit, 4.0 * unit
    edge = 1.5 * unit
    rx0 = max(int(edge), int(np.floor(pred.x0 - pad_x)))
    ry0 = max(int(edge), int(np.floor(pred.y0 - pad_y)))
    rx1 = min(int(w - edge), int(np.ceil(pred.x1 + pad_x)))
    ry1 = min(int(h - edge), int(np.ceil(pred.y1 + pad_y)))
    if rx1 - rx0 < 4 or ry1 - ry0 < 4:
        return None

    if p.deskew and abs(p.deskew.angle_deg) > 1e-3:
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), p.deskew.angle_deg, 1)
        inv = cv2.invertAffineTransform(matrix)
        corners = np.array([
            [rx0, ry0, 1.0],
            [rx1, ry0, 1.0],
            [rx0, ry1, 1.0],
            [rx1, ry1, 1.0],
        ], dtype=np.float64)
        src_pts = corners @ inv.T
        sx0 = max(0, int(np.floor(src_pts[:, 0].min())) - 2)
        sy0 = max(0, int(np.floor(src_pts[:, 1].min())) - 2)
        sx1 = min(w, int(np.ceil(src_pts[:, 0].max())) + 2)
        sy1 = min(h, int(np.ceil(src_pts[:, 1].max())) + 2)
        if sx1 <= sx0 or sy1 <= sy0:
            return None
        patch = image[sy0:sy1, sx0:sx1]
        patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        m_roi = matrix.copy()
        m_roi[0, 2] = matrix[0, 0] * sx0 + matrix[0, 1] * sy0 + matrix[0, 2] - rx0
        m_roi[1, 2] = matrix[1, 0] * sx0 + matrix[1, 1] * sy0 + matrix[1, 2] - ry0
        roi = cv2.warpAffine(patch_gray, m_roi, (rx1 - rx0, ry1 - ry0), borderValue=255)
    else:
        patch = image[ry0:ry1, rx0:rx1]
        roi = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    if roi.min() >= 150:
        return None
    _, mask = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)

    ct = m.content
    glyphs: list[tuple[int, int, int, int]] = []
    for x, y, bw, bh, area in stats[1:].tolist():
        if not (
            1.2 * unit <= bh <= 5.0 * unit
            and 0.14 * bh <= bw <= 2.5 * bh
            and 0.14 * bw * bh <= area <= 0.90 * bw * bh
        ):
            continue
        if bw > 1.3 * bh:
            inset = max(1, bw // 4)
            core = mask[y:y + bh, x + inset:x + bw - inset]
            if np.count_nonzero(core, axis=0).min() > 0.4 * bh:
                continue
        py0, py1 = max(0, y - 1), min(roi.shape[0], y + bh + 1)
        px0, px1 = max(0, x - 1), min(roi.shape[1], x + bw + 1)
        patch = roi[py0:py1, px0:px1]
        if patch.min() < 150 and np.median(patch[[0, -1], :]) > 190:
            gx0, gy0, gx1, gy1 = rx0 + x, ry0 + y, rx0 + x + bw, ry0 + y + bh
            if (
                gx1 >= pred.x0 - 2.5 * unit
                and gx0 <= pred.x1 + 2.5 * unit
                and gy1 >= pred.y0 - 2.5 * unit
                and gy0 <= pred.y1 + 2.5 * unit
            ):
                glyphs.append((gx0, gy0, gx1, gy1))

    if not glyphs:
        return None

    # Only protect when at least one detected digit stroke lies outside content
    # (otherwise margin-fill already preserves it).
    if ct is not None:
        out_ct = [
            g for g in glyphs
            if (g[0] < ct.x0 - 0.5 or g[2] > ct.x1 + 0.5
                or g[1] < ct.y0 - 0.5 or g[3] > ct.y1 + 0.5)
        ]
        if not out_ct:
            return None
        glyphs = out_ct

    return Box(
        float(min(g[0] for g in glyphs) - 1),
        float(min(g[1] for g in glyphs) - 1),
        float(max(g[2] for g in glyphs) + 1),
        float(max(g[3] for g in glyphs) + 1),
    )


def protect_edge_folio(p, ef: Box) -> bool:
    """Protect an edge/corner folio by pure translation of crop (never scaling)."""
    m = p.margin
    if m is None or m.crop is None:
        return False
    m.edge_folio_box = ef
    c = m.crop
    cw, ch = c.width, c.height
    if (ef.x0 >= c.x0 - 0.5 and ef.x1 <= c.x1 + 0.5
            and ef.y0 >= c.y0 - 0.5 and ef.y1 <= c.y1 + 0.5):
        return False
    if ef.width > cw or ef.height > ch:
        return False
    x0 = max(min(c.x0, ef.x0), ef.x1 - cw)
    y0 = max(min(c.y0, ef.y0), ef.y1 - ch)
    m.crop = Box(x0, y0, x0 + cw, y0 + ch)
    return True


def _clips_interior_ocr_text(p, crop: Box, dpi: float) -> bool:
    """True if crop clips any interior region or bleed-safe content edge."""
    m = p.margin
    bleed = _mm_to_px(NOMBRE_BLEED_MM, dpi)
    pw, ph = m.page_w, m.page_h
    for r in p.regions or []:
        b = r.box
        if pw and ph and (
            b.x0 < bleed or b.y0 < bleed or b.x1 > pw - bleed or b.y1 > ph - bleed
        ):
            continue
        if (b.x0 < crop.x0 - 0.5 or b.x1 > crop.x1 + 0.5
                or b.y0 < crop.y0 - 0.5 or b.y1 > crop.y1 + 0.5):
            return True
    if m.content is not None:
        c = m.content
        if (not pw or c.x0 >= bleed) and c.x0 < crop.x0 - 0.5:
            return True
        if (not ph or c.y0 >= bleed) and c.y0 < crop.y0 - 0.5:
            return True
        if (not pw or c.x1 <= pw - bleed) and c.x1 > crop.x1 + 0.5:
            return True
        if (not ph or c.y1 <= ph - bleed) and c.y1 > crop.y1 + 0.5:
            return True
    return False


def _protected_box(p, dpi: float, type_box: Box | None = None) -> Box:
    """Box the Pass-3 translation must never clip: interior OCR regions, glyphs and the folio.

    Plain ink (tint panels, page-edge rules, chapter tabs) may be trimmed --
    only characters/figures must survive. Regions reaching within
    NOMBRE_BLEED_MM of the image edge are printed bleed (chapter-tab bars that
    OCR labels as running heads) and are not protected either. Falls back to
    the full content box when there are no usable regions.
    """
    m = p.margin
    bleed = _mm_to_px(NOMBRE_BLEED_MM, dpi)
    pw, ph = m.page_w, m.page_h
    boxes = []
    for r in p.regions or []:
        b = r.box
        if pw and ph and (
            b.x0 < bleed or b.y0 < bleed or b.x1 > pw - bleed or b.y1 > ph - bleed
        ):
            continue
        boxes.append(b)
    if m.nombre_box is not None:
        boxes.append(m.nombre_box)
    if not boxes:
        boxes.append(m.content)
    if type_box is not None:
        # The type area can contain a line printed in the nominal bleed band.
        boxes.append(type_box)
    if m.edge_folio_box is not None:
        boxes.append(m.edge_folio_box)
    if m.glyph_box is not None:
        boxes.append(m.glyph_box)
    return Box(
        min(b.x0 for b in boxes), min(b.y0 for b in boxes),
        max(b.x1 for b in boxes), max(b.y1 for b in boxes),
    )


def _text_core_box(p, dpi: float) -> Box | None:
    """Interior OCR regions and the folio: what trimming may never reach."""
    m = p.margin
    bleed = _mm_to_px(NOMBRE_BLEED_MM, dpi)
    pw, ph = m.page_w, m.page_h
    boxes = [r.box for r in p.regions or []
             if not (pw and ph and (r.box.x0 < bleed or r.box.y0 < bleed
                                    or r.box.x1 > pw - bleed or r.box.y1 > ph - bleed))]
    boxes += [b for b in (m.nombre_box, m.edge_folio_box) if b is not None]
    if not boxes:
        return None
    return Box(min(b.x0 for b in boxes), min(b.y0 for b in boxes),
               max(b.x1 for b in boxes), max(b.y1 for b in boxes))


def _trim_bleed(p, dpi: float, box: Box) -> Box:
    """Let a protected box give up to BLEED_TRIM_MM on each side that reaches
    the paper edge (ink printed to bleed), never past the text core.

    A side that stops inside the margin -- a framed figure or table -- is kept
    whole: that is real content, not bleed.
    """
    m = p.margin
    core = _text_core_box(p, dpi)
    if core is None or not (m.page_w and m.page_h):
        return box
    edge = _mm_to_px(BLEED_EDGE_MM, dpi)
    trim = _mm_to_px(BLEED_TRIM_MM, dpi)
    x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    if x0 < edge:
        x0 = max(x0, min(core.x0, x0 + trim))
    if y0 < edge:
        y0 = max(y0, min(core.y0, y0 + trim))
    if x1 > m.page_w - edge:
        x1 = min(x1, max(core.x1, x1 - trim))
    if y1 > m.page_h - edge:
        y1 = min(y1, max(core.y1, y1 - trim))
    return Box(x0, y0, x1, y1)


def _refine_margins_with_nombre(pages, pass1: dict) -> NombreAlignReport:
    """Pass 2b + Pass 3: Book-level folio consensus + pure-translation alignment
    with outlier caps and strict no-clip clamping.

    Only trusts folios whose provenance is not shape-only ("geom"). Legacy pages
    with nombre_source=None are only eligible when they participate in a valid
    sequential page-number run. Full-bleed fill pages, blank pages, scaled-down
    pages stay at their Pass-1 crop. Ordinary pages without a trusted folio
    use the same parity's body placement measured on the aligned pages.
    """
    report = NombreAlignReport()
    have = [
        p for p in pass1.get("have", [])
        if p.margin and p.margin.content and p.margin.crop
        and p.margin.target_w and p.margin.target_h
    ]
    if len(have) < 2 * NOMBRE_MIN_GROUP_PAGES:
        report.reason = "too_few_pages"
        return report

    use_dpi = pass1["use_dpi"]
    fallback_dpi = pass1["fallback_dpi"]
    bodies = pass1["bodies"]
    body_points = pass1.get("body_points", {})

    # Determine dominant sequential offset among trusted folios (never "geom")
    offs: Counter = Counter()
    for p in have:
        m = p.margin
        if m.nombre_box is None or m.nombre_source == "geom":
            continue
        if p.page_number is not None and p.page_number_source not in ("inferred", "inverted_folio", "folio_roman"):
            offs[p.page_number - p.source.page_index] += 1
    if offs:
        dom_off, dom_cnt = offs.most_common(1)[0]
    else:
        dom_off, dom_cnt = None, 0

    seq_ok_idx = {
        p.source.page_index
        for p in have
        if dom_off is not None
        and p.page_number is not None
        and p.page_number_source not in ("inferred", "inverted_folio", "folio_roman")
        and p.margin.nombre_box is not None
        and p.margin.nombre_source != "geom"
        and (p.page_number - p.source.page_index) == dom_off
    }
    report.dom_offset = dom_off
    report.dom_offset_count = dom_cnt

    obs_by_par: dict[int, list[dict]] = {0: [], 1: []}
    for p in have:
        m = p.margin
        if m.nombre_box is None or p.blank or m.fill or m.tinted or Flag.CONTENT_SCALED_DOWN in p.flags:
            continue
        src = getattr(m, "nombre_source", None)
        if src == "geom":
            continue
        if src is None and (p.page_number is None or p.page_number_source == "inferred"):
            continue

        dpi = _page_dpi(p, use_dpi, fallback_dpi)
        crop = m.crop
        tw_mm = _px_to_mm(m.target_w, dpi)
        th_mm = _px_to_mm(m.target_h, dpi)
        x0, y0, x1, y1 = _crop_to_out_mm(m.nombre_box, crop, dpi)
        rx0, ry0, rx1, ry1 = (_px_to_mm(v, dpi) for v in (
            m.nombre_box.x0, m.nombre_box.y0, m.nombre_box.x1, m.nombre_box.y1))
        raw_y = (ry0 + ry1) / 2
        fx = (rx0 + rx1) / 2 / (_px_to_mm(m.page_w, dpi) if m.page_w else tw_mm)
        fy = raw_y / (_px_to_mm(m.page_h, dpi) if m.page_h else th_mm)
        w_mm = x1 - x0
        h_mm = y1 - y0
        if w_mm <= 0.2 or h_mm <= 0.5 or w_mm > 30.0 or h_mm > 15.0:
            continue

        par = p.source.page_index % 2
        obs_by_par[par].append({
            "page": p,
            "source": src,
            "is_seq": p.source.page_index in seq_ok_idx,
            "x0": x0, "x1": x1,
            "cy": (y0 + y1) / 2, "fx": fx, "fy": fy,
            "raw_x0": rx0, "raw_x1": rx1, "raw_y": raw_y,
            "w": w_mm, "h": h_mm,
        })

    min_seq_needed = max(8, int(len(have) * NOMBRE_MIN_SEQ_SUPPORT_FRAC))
    seq_by_par = {par: [o for o in obs_by_par[par] if o["is_seq"]] for par in (0, 1)}
    use_seq_consensus = (
        dom_cnt >= min_seq_needed
        and len(seq_by_par[0]) >= NOMBRE_MIN_GROUP_PAGES
        and len(seq_by_par[1]) >= NOMBRE_MIN_GROUP_PAGES
    )

    body_bounds = {0: [], 1: []}
    for p in have:
        if id(p) in body_points and bodies[id(p)][0] == pass1["main_dir"]:
            dpi = _page_dpi(p, use_dpi, fallback_dpi)
            b = bodies[id(p)][1]
            body_bounds[p.source.page_index % 2].append((_px_to_mm(b.y0, dpi), _px_to_mm(b.y1, dpi)))

    def _consensus_check(pool_by_par: dict[int, list[dict]], strict_geom: bool) -> Optional[dict]:
        if len(pool_by_par[0]) < NOMBRE_MIN_GROUP_PAGES or len(pool_by_par[1]) < NOMBRE_MIN_GROUP_PAGES:
            return None
        mcy = {par: float(np.median([o["raw_y"] for o in pool_by_par[par]])) for par in (0, 1)}
        mfx = {par: float(np.median([o["fx"] for o in pool_by_par[par]])) for par in (0, 1)}
        mfy = {par: float(np.median([o["fy"] for o in pool_by_par[par]])) for par in (0, 1)}
        if not ((mfy[0] < 0.16 and mfy[1] < 0.16) or (mfy[0] > 0.84 and mfy[1] > 0.84)):
            return None
        for par, bounds in body_bounds.items():
            if bounds:
                y0, y1 = np.median(bounds, axis=0)
                if y0 - 0.5 <= mcy[par] <= y1 + 0.5:
                    return None

        is_mirror = abs((mfx[0] + mfx[1]) - 1.0) <= NOMBRE_MIRROR_TOL_FRAC and abs(mfx[0] - mfx[1]) >= 0.25
        is_center = abs(mfx[0] - 0.5) <= 0.10 and abs(mfx[1] - 0.5) <= 0.10
        if not (is_mirror or is_center):
            return None

        sides = {}
        for par in (0, 1):
            if is_mirror:
                sides[par] = "left" if mfx[par] < 0.5 else "right"
            else:
                sides[par] = "center"

        target_x = {}
        mad_x = {}
        mad_y = {}
        p80_x = {}
        inlier_frac = {}
        med_w = {}
        med_h = {}
        raw_x = {}
        target_y = {}
        for par in (0, 1):
            sub = pool_by_par[par]
            side = sides[par]
            xs = [_x_anchor(o["raw_x0"], o["raw_x1"], side) for o in sub]
            raw_x[par] = float(np.median(xs))
            target_x[par] = float(np.median([_x_anchor(o["x0"], o["x1"], side) for o in sub]))
            target_y[par] = float(np.median([o["cy"] for o in sub]))
            dxs = [abs(v - raw_x[par]) for v in xs]
            dys = [abs(o["raw_y"] - mcy[par]) for o in sub]
            mad_x[par] = float(np.median(dxs))
            mad_y[par] = float(np.median(dys))
            p80_x[par] = float(np.percentile(dxs, 80))
            p90_x_val = float(np.percentile(dxs, 90))
            inlier_frac[par] = sum(1 for dx, dy in zip(dxs, dys)
                                   if dx <= NOMBRE_ACCEPT_X_MM and dy <= 8.0) / len(sub)
            if is_center and p90_x_val > NOMBRE_CENTER_P90_MAX_MM:
                return None
            med_w[par] = float(np.median([o["w"] for o in sub]))
            med_h[par] = float(np.median([o["h"] for o in sub]))

        max_mad_x = NOMBRE_MAX_GROUP_MAD_X_MM if strict_geom else 6.0
        max_mad_y = NOMBRE_MAX_GROUP_MAD_Y_MM if strict_geom else 5.0
        if any(mad_x[par] > max_mad_x or mad_y[par] > max_mad_y for par in (0, 1)):
            return None
        if any(inlier_frac[par] < NOMBRE_INLIER_MIN_FRAC for par in (0, 1)):
            return None
        if is_center and any(p80_x[par] > (4.0 if strict_geom else 6.0) for par in (0, 1)):
            return None

        if is_mirror:
            # Mirror the outer-edge distance: a printed book places the left
            # and right folios at the same distance from their fore-edges, so
            # use one shared distance instead of two per-parity medians (those
            # differed by up to ~1.8 mm, inherited from the scan crop).
            tw = float(np.median([
                _px_to_mm(o["page"].margin.target_w,
                          _page_dpi(o["page"], use_dpi, fallback_dpi))
                for par in (0, 1) for o in pool_by_par[par]
            ]))
            dist = {
                par: (target_x[par] if sides[par] == "left" else tw - target_x[par])
                for par in (0, 1)
            }
            d = 0.5 * (dist[0] + dist[1])
            for par in (0, 1):
                target_x[par] = d if sides[par] == "left" else tw - d

        paper_h = float(np.median([
            _px_to_mm(o["page"].margin.page_h or o["page"].margin.target_h,
                      _page_dpi(o["page"], use_dpi, fallback_dpi))
            for sub in pool_by_par.values() for o in sub
        ]))
        return {
            "mode_x": "outer" if is_mirror else "center",
            "sides": sides,
            "target_x": target_x,
            "target_y": _merge_parity_y(target_y, paper_h),
            "med_w": med_w,
            "med_h": med_h,
            "raw_x": raw_x,
            "raw_y": mcy,
        }

    consensus = None
    if use_seq_consensus:
        consensus = _consensus_check(seq_by_par, strict_geom=False)
        if consensus is not None:
            report.activation_mode = "sequence"

    if consensus is None:
        # Geometric-only fallback (e.g. white-on-black tabs where digits aren't
        # read by ONNX): strictly restricted to trusted "folio"/"manual" sources.
        folio_by_par = {
            par: [o for o in obs_by_par[par] if o["source"] in ("folio", "manual")]
            for par in (0, 1)
        }
        min_geom = max(NOMBRE_MIN_GROUP_PAGES, int(len(have) * 0.15))
        if len(folio_by_par[0]) >= min_geom and len(folio_by_par[1]) >= min_geom:
            consensus = _consensus_check(folio_by_par, strict_geom=True)
            if consensus is not None:
                report.activation_mode = "geometry"

    if consensus is None:
        report.reason = "book_consensus_gate_rejected"
        return report

    report.activated = True
    report.nb_mode_x = consensus["mode_x"]
    report.side_by_parity = dict(consensus["sides"])
    report.target_x_mm = {k: round(v, 3) for k, v in consensus["target_x"].items()}
    report.target_y_by_parity_mm = {k: round(v, 3) for k, v in consensus["target_y"].items()}
    if consensus["target_y"][0] == consensus["target_y"][1]:
        report.target_y_mm = report.target_y_by_parity_mm[0]

    geom_only_mode = (report.activation_mode == "geometry")

    transfers = defaultdict(list)
    for par in (0, 1):
        side = consensus["sides"][par]
        tx_mm = consensus["target_x"][par]
        ty_mm = consensus["target_y"][par]
        mw = consensus["med_w"][par]
        mh = consensus["med_h"][par]

        for o in obs_by_par[par]:
            if geom_only_mode and o["source"] not in ("folio", "manual"):
                continue
            p = o["page"]
            m = p.margin
            if getattr(m, "tinted", False):
                continue
            dpi = _page_dpi(p, use_dpi, fallback_dpi)

            # Gate 1: Box dimension sanity (reject running-head fusion / huge blobs)
            if o["h"] > max(mh * NOMBRE_SIZE_MAX_RATIO, mh + 3.5) or o["w"] > max(mw * 3.5, mw + 8.0):
                report.n_rejected_size += 1
                continue

            cur_x_mm = _x_anchor(o["x0"], o["x1"], side)
            cur_y_mm = o["cy"]
            dx_mm = cur_x_mm - tx_mm
            dy_mm = cur_y_mm - ty_mm

            # Gate 2: Acceptance in the scan, with tighter vertical
            # agreement for candidates without a matching page number.
            acc_y = NOMBRE_ACCEPT_SEQ_Y_MM if o["is_seq"] else NOMBRE_ACCEPT_POS_Y_MM
            raw_x = _x_anchor(o["raw_x0"], o["raw_x1"], side)
            if (abs(raw_x - consensus["raw_x"][par]) > NOMBRE_ACCEPT_X_MM
                    or abs(o["raw_y"] - consensus["raw_y"][par]) > acc_y):
                report.n_rejected_outlier += 1
                continue

            # Pure translation only (crop_w and crop_h stay invariant -> no scaling)
            shift_x_px = _mm_to_px(dx_mm, dpi)
            shift_y_px = _mm_to_px(dy_mm, dpi)
            crop = m.crop
            crop_w, crop_h = crop.width, crop.height
            new_x0 = crop.x0 + shift_x_px
            new_y0 = crop.y0 + shift_y_px

            # Pass 3: Strict no-clip clamp (preserve the protected marks)
            if m.confidence >= 0.2 or m.glyph_box is not None:
                c_full = _protected_box(p, dpi)
                c = c_full
                # Nothing beyond the folio (toward the paper edge it sits
                # next to) is protected: once the folio is placed, marks
                # further out -- fore-edge tabs, rules -- may be trimmed by
                # the paper edge, but are not whitened (render keeps the
                # content box). This keeps the folio grid exact.
                nb = m.nombre_box
                if nb is not None and c is not m.content:
                    cx0, cy0, cx1, cy1 = c.x0, c.y0, c.x1, c.y1
                    if side == "left":
                        cx0 = max(cx0, nb.x0)
                    elif side == "right":
                        cx1 = min(cx1, nb.x1)
                    if ty_mm > 0.5 * _px_to_mm(crop_h, dpi):
                        cy1 = min(cy1, nb.y1)
                    else:
                        cy0 = max(cy0, nb.y0)
                    c = Box(cx0, cy0, cx1, cy1)
                # Keep the marginal notes and running head on outer-frame
                # pages even when they extend farther out than the folio.
                protect_x = c_full if id(p) in pass1.get("outer_frame_ids", ()) else c
                clamped_x0 = max(min(new_x0, protect_x.x0), protect_x.x1 - crop_w)
                clamped_y0 = max(min(new_y0, c.y0), c.y1 - crop_h)
                base_crop = Box(clamped_x0, clamped_y0, clamped_x0 + crop_w, clamped_y0 + crop_h)
                if c is not c_full and _clips_interior_ocr_text(p, base_crop, dpi):
                    # Exception: folio sits inside the text block (e.g. inset folio),
                    # so the relaxation clipped real OCR text; re-clamp to protect it.
                    clamped_x0 = max(min(new_x0, c_full.x0), c_full.x1 - crop_w)
                    clamped_y0 = max(min(new_y0, c_full.y0), c_full.y1 - crop_h)
                if abs(clamped_x0 - new_x0) > 0.5:
                    report.n_clamped_x += 1
                if abs(clamped_y0 - new_y0) > 0.5:
                    report.n_clamped_y += 1
                new_x0, new_y0 = clamped_x0, clamped_y0

            m.crop = Box(new_x0, new_y0, new_x0 + crop_w, new_y0 + crop_h)
            if m.edge_folio_box is not None:
                protect_edge_folio(p, m.edge_folio_box)
            if id(p) in body_points:
                d, x, y = body_points[id(p)]
                transfers[d, par].append((_px_to_mm(x - m.crop.x0, dpi),
                                           _px_to_mm(y - m.crop.y0, dpi)))
            report.n_adjusted += 1
            if o["is_seq"]:
                report.n_adjusted_seq += 1
            else:
                report.n_adjusted_pos += 1

    targets = {key: np.median(samples, axis=0) for key, samples in transfers.items()
               if len(samples) >= NOMBRE_MIN_GROUP_PAGES}
    indices = [p.source.page_index for p in have if p.page_number is not None]
    first, last = (min(indices), max(indices)) if indices else (-float("inf"), float("inf"))
    for p in have:
        m = p.margin
        if (m.nombre_box is not None or id(p) not in body_points
                or not first <= p.source.page_index <= last):
            continue
        if p.blank or m.fill or m.tinted or Flag.CONTENT_SCALED_DOWN in p.flags:
            continue
        d, x, y = body_points[id(p)]
        target = targets.get((d, p.source.page_index % 2))
        if target is None:
            continue
        dpi = _page_dpi(p, use_dpi, fallback_dpi)
        cw, ch = m.crop.width, m.crop.height
        x0, y0 = x - _mm_to_px(target[0], dpi), y - _mm_to_px(target[1], dpi)
        protected = _protected_box(p, dpi, bodies[id(p)][1])
        if protected.width <= cw:
            x0 = max(min(x0, protected.x0), protected.x1 - cw)
        else:
            x0 = m.crop.x0
        if protected.height <= ch:
            y0 = max(min(y0, protected.y0), protected.y1 - ch)
        else:
            y0 = m.crop.y0
        m.crop = Box(x0, y0, x0 + cw, y0 + ch)
        report.mapped_body_ids.add(id(p))
    return report


def _logical_parities(
    pages,
    insert_before: Optional[Sequence[int]] = None,
) -> dict[int, int]:
    """Assign logical printed-page parity (page_number % 2) with piecewise shift propagation.

    When ``insert_before`` is provided, each page's logical slot
    (``page_index + bisect_right(boundaries, page_index)``) is used so that
    detected blank-page gaps shift subsequent pages' parity consistently even
    when their folio digits are unreadable.
    """
    boundaries = sorted(set(insert_before)) if insert_before else []
    slot_of = {
        p.source.page_index: p.source.page_index + bisect_right(boundaries, p.source.page_index)
        for p in pages
    }
    arabic = [
        p for p in pages
        if p.page_number is not None and p.page_number_source in ("folio", "inverted_folio")
    ]
    left_votes = Counter()
    for p in arabic:
        m = p.margin
        if m and m.nombre_box and m.page_w:
            fx = 0.5 * (m.nombre_box.x0 + m.nombre_box.x1) / m.page_w
            if abs(fx - 0.5) >= 0.15:
                left_votes[(fx < 0.5, p.page_number % 2)] += 1
    par_for_left: Optional[int] = None
    if left_votes:
        # Check consistent mirror assignment (left->0/1, right->1/0)
        l0 = left_votes[(True, 0)] + left_votes[(False, 1)]
        l1 = left_votes[(True, 1)] + left_votes[(False, 0)]
        if max(l0, l1) >= 6 and max(l0, l1) >= 3 * min(l0, l1):
            par_for_left = 0 if l0 >= l1 else 1

    known_map: dict[int, int] = {}
    for p in pages:
        idx = p.source.page_index
        if p.page_number is not None and p.page_number_source in ("folio", "inverted_folio"):
            known_map[idx] = p.page_number % 2
        elif par_for_left is not None and p.margin and p.margin.nombre_box and p.margin.page_w:
            if getattr(p.margin, "nombre_source", None) in ("folio", "manual"):
                fx = 0.5 * (p.margin.nombre_box.x0 + p.margin.nombre_box.x1) / p.margin.page_w
                if abs(fx - 0.5) >= 0.15:
                    known_map[idx] = par_for_left if fx < 0.5 else (1 - par_for_left)

    known_shifts = sorted((slot_of[idx], (par - slot_of[idx]) % 2) for idx, par in known_map.items())
    out: dict[int, int] = {}
    for p in pages:
        idx = p.source.page_index
        if idx in known_map:
            out[idx] = known_map[idx]
        elif known_shifts:
            slot = slot_of[idx]
            prev = [sh for s0, sh in known_shifts if s0 <= slot]
            sh = prev[-1] if prev else known_shifts[0][1]
            out[idx] = (slot + sh) % 2
        else:
            out[idx] = slot_of[idx] % 2
    return out


def _virtual_frame_for_parity(ps_par, bodies, bf: Box) -> tuple[float, float]:
    """Virtual type-area horizontal bounds [vx0, vx1] in mm including repeated sidebars/notes/wide figures."""
    vx0s: list[float] = []
    vx1s: list[float] = []
    for p in ps_par:
        k = 25.4 / p.dpi
        pw = p.margin.page_w * k
        b = bodies[id(p)][1]
        by0, by1 = b.y0 * k, b.y1 * k
        xs0 = [b.x0 * k]
        xs1 = [b.x1 * k]
        nb = p.margin.nombre_box
        ef = p.margin.edge_folio_box
        for r in (p.regions or ()):
            if r.layout_label in ("page_number", "running_head"):
                continue
            rx0, ry0, rx1, ry1 = r.box.x0 * k, r.box.y0 * k, r.box.x1 * k, r.box.y1 * k
            if nb and abs(ry0 - nb.y0 * k) < 2.0 and abs(ry1 - nb.y1 * k) < 2.0:
                continue
            if ef and abs(ry0 - ef.y0 * k) < 2.0 and abs(ry1 - ef.y1 * k) < 2.0:
                continue
            if min(ry1, by1) > max(ry0, by0) and rx0 >= 1.5 and rx1 <= pw - 1.5:
                xs0.append(rx0)
                xs1.append(rx1)
        vx0s.append(min(xs0))
        vx1s.append(max(xs1))
    min_count = max(5, int(np.ceil(0.15 * len(ps_par))))
    protrude_l = [x for x in vx0s if x < bf.x0 - 3.0]
    protrude_r = [x for x in vx1s if x > bf.x1 + 3.0]
    vx0 = float(np.median(protrude_l)) if len(protrude_l) >= min_count else bf.x0
    vx1 = float(np.median(protrude_r)) if len(protrude_r) >= min_count else bf.x1
    return vx0, vx1


def _normalize_margins_unified(
    pages,
    have,
    output_margin_mm: float = 5.0,
    *,
    insert_before: Optional[Sequence[int]] = None,
) -> set[int]:
    """Unified placement solver: shared type area, virtual-frame centering (S <= 8mm)
    vs mirror preservation (S > 8mm), logical parity, outlier gates relative to S,
    hard |u|,|v| <= 10mm (16mm spread), and strict no-clip projection."""
    is_spread = any(getattr(p.source, "spread_side", None) for p in have)
    logical_par = _logical_parities(have, insert_before=insert_before)

    pws = [p.margin.page_w * 25.4 / p.dpi for p in have if p.margin.page_w]
    phs = [p.margin.page_h * 25.4 / p.dpi for p in have if p.margin.page_h]
    if not pws or not phs:
        return set()
    W = float(np.median(pws))
    H = float(np.median(phs))

    def is_sheet_anomaly(pw: float, ph: float, has_trusted_folio: bool) -> bool:
        if has_trusted_folio or is_spread:
            return False
        tol_w = max(10.0, 0.08 * W)
        tol_h = max(10.0, 0.08 * H)
        return abs(pw - W) > tol_w or abs(ph - H) > tol_h

    bodies = type_area_bodies(have)
    sized = [
        p for p in have
        if id(p) in bodies and p.margin.confidence >= 0.2
        and not is_sheet_anomaly(p.margin.page_w * 25.4 / p.dpi, p.margin.page_h * 25.4 / p.dpi, False)
    ]
    per_dir = {d: sum(1 for p in sized if bodies[id(p)][0] == d) for d in ("v", "h")}
    main_dir = max(per_dir, key=per_dir.get) if sized else "h"
    main_pages = [p for p in sized if bodies[id(p)][0] == main_dir]

    if main_pages:
        bws = [bodies[id(p)][1].width * 25.4 / p.dpi for p in main_pages]
        bhs = [bodies[id(p)][1].height * 25.4 / p.dpi for p in main_pages]
        wp90 = float(np.percentile(bws, 90))
        hp90 = float(np.percentile(bhs, 90))
        W_type = float(np.median([w for w in bws if w >= 0.80 * wp90]))
        H_type = float(np.median([h for h in bhs if h >= 0.80 * hp90]))
    else:
        W_type, H_type = 0.8 * W, 0.8 * H

    # --- Folio consensus & minimum-dispersion anchor selection ---
    folio_obs: dict[int, list] = {0: [], 1: []}
    for p in have:
        m = p.margin
        nb = m.nombre_box
        if getattr(m, "tinted", False) or getattr(m, "fill", False) or Flag.CONTENT_SCALED_DOWN in p.flags:
            continue
        if p.page_number_source == "folio_roman":
            continue
        trusted_num = (p.page_number is not None and p.page_number_source not in (None, "inferred"))
        nb_src = getattr(m, "nombre_source", None)
        trusted_src = (nb_src == "manual") or (
            nb_src == "folio" and p.page_number_source != "inferred"
        )
        if nb and (trusted_num or trusted_src):
            k = 25.4 / p.dpi
            pw, ph = m.page_w * k, m.page_h * k
            w_mm, h_mm = nb.width * k, nb.height * k
            if 0.2 < w_mm <= 30.0 and 0.5 < h_mm <= 15.0:
                par = logical_par[p.source.page_index]
                folio_obs[par].append((nb.x0 * k, nb.x1 * k, 0.5 * (nb.y0 + nb.y1) * k, pw, ph, p))

    has_folio_consensus = len(folio_obs[0]) >= 6 and len(folio_obs[1]) >= 6
    is_mirror_folio = False
    is_center_folio = False
    is_single_side_folio = False
    folio_side = {0: "center", 1: "center"}
    anchor_mode = {0: "center", 1: "center"}
    folio_tx: dict[int, float] = {}
    folio_ty: dict[int, float] = {}
    raw_ref_x: dict[int, float] = {}
    raw_ref_y: dict[int, float] = {}
    med_nb_w: dict[int, float] = {}
    med_nb_h: dict[int, float] = {}
    d_fore = 0.0

    iqr_outer_sum = 0.0
    iqr_center_sum = 0.0
    has_frame_badge = False
    frame_frac = 0.0
    digit_advs: list[dict] = []
    use_center_anchor = False

    if has_folio_consensus:
        mfx0 = float(np.median([0.5 * (x0 + x1) / pw for x0, x1, _, pw, _, _ in folio_obs[0]]))
        mfx1 = float(np.median([0.5 * (x0 + x1) / pw for x0, x1, _, pw, _, _ in folio_obs[1]]))
        mfy0 = float(np.median([cy / ph for _, _, cy, _, ph, _ in folio_obs[0]]))
        mfy1 = float(np.median([cy / ph for _, _, cy, _, ph, _ in folio_obs[1]]))
        same_band = (mfy0 < 0.16 and mfy1 < 0.16) or (mfy0 > 0.84 and mfy1 > 0.84)

        all_obs = folio_obs[0] + folio_obs[1]
        frame_count = sum(1 for *_, p in all_obs if getattr(p.margin, "nombre_in_frame", False))
        frame_frac = frame_count / len(all_obs) if all_obs else 0.0
        has_frame_badge = (frame_count >= 6 and frame_frac >= 0.40)

        if same_band and abs((mfx0 + mfx1) - 1.0) <= 0.14 and abs(mfx0 - mfx1) >= 0.25:
            is_mirror_folio = True
            folio_side[0] = "left" if mfx0 < 0.5 else "right"
            folio_side[1] = "right" if folio_side[0] == "left" else "left"

            for par in (0, 1):
                sub = folio_obs[par]
                if is_spread:
                    out_vals = [(pw - x0) if folio_side[par] == "left" else x1 for x0, x1, _, pw, _, _ in sub]
                    cen_vals = [(pw - 0.5 * (x0 + x1)) if folio_side[par] == "left" else 0.5 * (x0 + x1)
                                for x0, x1, _, pw, _, _ in sub]
                else:
                    out_vals = [x0 if folio_side[par] == "left" else (pw - x1) for x0, x1, _, pw, _, _ in sub]
                    cen_vals = [0.5 * (x0 + x1) if folio_side[par] == "left" else (pw - 0.5 * (x0 + x1))
                                for x0, x1, _, pw, _, _ in sub]
                iqr_outer_sum += float(np.subtract(*np.percentile(out_vals, [75, 25])))
                iqr_center_sum += float(np.subtract(*np.percentile(cen_vals, [75, 25])))

                by_digits: dict[int, list[int]] = {}
                for i, item in enumerate(sub):
                    pn = item[5].page_number
                    if pn is not None and pn >= 1:
                        by_digits.setdefault(len(str(pn)), []).append(i)
                eligible = sorted(d for d, idxs in by_digits.items() if len(idxs) >= 4)
                for a_idx in range(len(eligible)):
                    for b_idx in range(a_idx + 1, len(eligible)):
                        da, db = eligible[a_idx], eligible[b_idx]
                        ia, ib = by_digits[da], by_digits[db]
                        d_out = abs(float(np.median([out_vals[i] for i in ia])) - float(np.median([out_vals[i] for i in ib])))
                        d_cen = abs(float(np.median([cen_vals[i] for i in ia])) - float(np.median([cen_vals[i] for i in ib])))
                        digit_advs.append({
                            "par": par, "digits": [da, db],
                            "d_out_mm": round(d_out, 4),
                            "d_cen_mm": round(d_cen, 4),
                            "adv_mm": round(d_out - d_cen, 4),
                        })

            adv_vals = [d["adv_mm"] for d in digit_advs]
            digit_center_better = bool(adv_vals) and max(adv_vals) >= 0.50 and min(adv_vals) >= -0.25
            use_center_anchor = has_frame_badge and digit_center_better
            for par in (0, 1):
                anchor_mode[par] = "center" if use_center_anchor else folio_side[par]

            dists = {}
            for par in (0, 1):
                sub = folio_obs[par]
                am = anchor_mode[par]
                if is_spread:
                    g_dists = [
                        (pw - (0.5 * (x0 + x1) if am == "center" else x0)) if folio_side[par] == "left"
                        else (0.5 * (x0 + x1) if am == "center" else x1)
                        for x0, x1, _, pw, _, _ in sub
                    ]
                    dists[par] = W - float(np.median(g_dists))
                else:
                    f_dists = [
                        (0.5 * (x0 + x1) if am == "center" else x0) if folio_side[par] == "left"
                        else (pw - (0.5 * (x0 + x1) if am == "center" else x1))
                        for x0, x1, _, pw, _, _ in sub
                    ]
                    dists[par] = float(np.median(f_dists))
            d_fore = max(4.0, 0.5 * (dists[0] + dists[1]))
            for par in (0, 1):
                folio_tx[par] = d_fore if folio_side[par] == "left" else (W - d_fore)
        elif same_band and abs(mfx0 - 0.5) <= 0.10 and abs(mfx1 - 0.5) <= 0.10:
            is_center_folio = True
            anchor_mode = {0: "center", 1: "center"}
            cx0_med = float(np.median([0.5 * (x0 + x1) - 0.5 * (pw - W) for x0, x1, _, pw, _, _ in folio_obs[0]]))
            cx1_med = float(np.median([0.5 * (x0 + x1) - 0.5 * (pw - W) for x0, x1, _, pw, _, _ in folio_obs[1]]))
            if abs(cx0_med - cx1_med) <= 0.015 * W:
                c_shared = 0.5 * (cx0_med + cx1_med)
                folio_tx = {0: c_shared, 1: c_shared}
            else:
                folio_tx = {0: cx0_med, 1: cx1_med}
        elif same_band and abs(mfx0 - mfx1) <= 0.10 and abs(0.5 * (mfx0 + mfx1) - 0.5) >= 0.15:
            is_single_side_folio = True
            side = "left" if 0.5 * (mfx0 + mfx1) < 0.5 else "right"
            folio_side = {0: side, 1: side}
            anchor_mode = {0: side, 1: side}
            s_dists = {}
            for par in (0, 1):
                sub = folio_obs[par]
                vals = [x0 if side == "left" else (pw - x1) for x0, x1, _, pw, _, _ in sub]
                s_dists[par] = max(4.0, float(np.median(vals)))
            if abs(s_dists[0] - s_dists[1]) < 0.05 * W:
                d_s = 0.5 * (s_dists[0] + s_dists[1])
                folio_tx = {0: d_s if side == "left" else (W - d_s), 1: d_s if side == "left" else (W - d_s)}
            else:
                folio_tx = {par: (s_dists[par] if side == "left" else (W - s_dists[par])) for par in (0, 1)}
        else:
            has_folio_consensus = False

        if has_folio_consensus:
            is_top_band = (mfy0 < 0.5)
            tys = {}
            for par in (0, 1):
                sub = folio_obs[par]
                if is_top_band:
                    tys[par] = float(np.median([cy for _, _, cy, _, _, _ in sub]))
                else:
                    tys[par] = H - float(np.median([ph - cy for _, _, cy, _, ph, _ in sub]))
                med_nb_w[par] = float(np.median([x1 - x0 for x0, x1, *_ in sub]))
                med_nb_h[par] = float(np.median([p.margin.nombre_box.height * 25.4 / p.dpi for *_, p in sub]))
                am = anchor_mode[par]
                rxs = [0.5 * (x0 + x1) if am == "center" else (x0 if am == "left" else x1) for x0, x1, *_ in sub]
                raw_ref_x[par] = float(np.median(rxs))
                raw_ref_y[par] = float(np.median([cy for _, _, cy, *_ in sub]))

            if abs(tys[0] - tys[1]) < 0.05 * H:
                y_sh = 0.5 * (tys[0] + tys[1])
                folio_ty = {0: y_sh, 1: y_sh}
            else:
                folio_ty = tys

    if not has_folio_consensus:
        return set()
    # --- Virtual type area & book-level S <= 8mm (center) vs S > 8mm (mirror) ---
    arabic_folios = [
        p for p in have
        if p.page_number is not None and p.page_number_source in ("folio", "inverted_folio")
    ]
    if is_mirror_folio:
        par0_fore_left = (folio_side[0] == "left")
    elif arabic_folios:
        par0_fore_left = (main_dir == "h")
    else:
        par0_fore_left = (main_dir == "v")

    frames_par: dict[int, Box] = {}
    vbounds_par: dict[int, tuple[float, float]] = {}
    for par in (0, 1):
        ps_par = [p for p in main_pages if logical_par[p.source.page_index] == par]
        if len(ps_par) >= 3:
            bxs = [
                Box(
                    bodies[id(p)][1].x0 * 25.4 / p.dpi,
                    bodies[id(p)][1].y0 * 25.4 / p.dpi,
                    bodies[id(p)][1].x1 * 25.4 / p.dpi,
                    bodies[id(p)][1].y1 * 25.4 / p.dpi,
                )
                for p in ps_par
            ]
            bf = _type_frame(bxs)
            frames_par[par] = bf
            # A centred folio is printed on the body's centre line: centre the
            # body itself, a sidebar on one face does not move the page.
            vbounds_par[par] = ((bf.x0, bf.x1) if is_center_folio
                                else _virtual_frame_for_parity(ps_par, bodies, bf))

    if not has_folio_consensus and (0 not in frames_par or 1 not in frames_par):
        return set()

    use_mirror = False
    delta_center = 0.0
    f_star = 0.0
    g_star = 0.0
    W_virt = W_type
    S_book: Optional[float] = None
    if 0 in vbounds_par and 1 in vbounds_par:
        vx0_0, vx1_0 = vbounds_par[0]
        vx0_1, vx1_1 = vbounds_par[1]
        W_virt = 0.5 * ((vx1_0 - vx0_0) + (vx1_1 - vx0_1))
        f0 = vx0_0 if par0_fore_left else (W - vx1_0)
        g0 = (W - vx1_0) if par0_fore_left else vx0_0
        f1 = (W - vx1_1) if par0_fore_left else vx0_1
        g1 = vx0_1 if par0_fore_left else (W - vx1_1)
        S_book = 0.5 * (abs(g0 - f0) / 2.0 + abs(g1 - f1) / 2.0)

        if abs(g0 - g1) < abs(f0 - f1) and abs(f0 - f1) > 5.0:
            g_orig = 0.5 * (g0 + g1)
            f_orig = W - W_virt - g_orig
        else:
            f_orig = 0.5 * (f0 + f1)
            g_orig = W - W_virt - f_orig

        if is_spread or S_book <= 8.0:
            use_mirror = False
            f_star = 0.5 * (W - W_virt)
            g_star = f_star
            delta_center = f_star - f_orig
        else:
            use_mirror = True
            f_star = f_orig
            g_star = g_orig
            delta_center = 0.0

    # Clamp centering shift so that at least 75% of folio pages stay within
    # full-content no-clip bounds and don't split between clamped and unclamped.
    if not use_mirror and has_folio_consensus and is_mirror_folio and abs(delta_center) > 1e-6:
        dc_mins: list[float] = []
        dc_maxs: list[float] = []
        for par in (0, 1):
            am = anchor_mode[par]
            tx_orig = folio_tx[par]
            is_left = folio_side[par] == "left"
            for x0, x1, _, pw, ph, p in folio_obs[par]:
                k = 25.4 / p.dpi
                c_full = _protected_box(p, p.dpi)
                if p.margin.content is not None:
                    c_full = Box(
                        min(c_full.x0, p.margin.content.x0),
                        min(c_full.y0, p.margin.content.y0),
                        max(c_full.x1, p.margin.content.x1),
                        max(c_full.y1, p.margin.content.y1),
                    )
                c_full = _trim_bleed(p, p.dpi, c_full)
                px0 = c_full.x0 * k
                px1 = c_full.x1 * k
                px0_pad = max(0.0, px0 - min(1.2, max(0.0, px0)))
                px1_pad = min(pw, px1 + min(1.2, max(0.0, pw - px1)))
                tw_p = max(W, px1_pad - px0_pad)
                u_min_nc = 0.5 * pw - 0.5 * tw_p - px0_pad
                u_max_nc = 0.5 * pw + 0.5 * tw_p - px1_pad
                cur_x = 0.5 * (x0 + x1) if am == "center" else (x0 if am == "left" else x1)
                u_base = 0.5 * pw - (cur_x - tx_orig + 0.5 * W)
                if is_left:
                    dc_mins.append(u_min_nc - u_base)
                    dc_maxs.append(u_max_nc - u_base)
                else:
                    dc_mins.append(u_base - u_max_nc)
                    dc_maxs.append(u_base - u_min_nc)
        if dc_mins:
            if delta_center < 0.0:
                delta_center = min(0.0, max(delta_center, float(np.percentile(dc_mins, 75))))
            else:
                delta_center = max(0.0, min(delta_center, float(np.percentile(dc_maxs, 25))))

    # Shift folio target by delta_center when centering (S <= 8mm)
    if not use_mirror and has_folio_consensus and is_mirror_folio and abs(delta_center) > 1e-6:
        d_fore_eff = max(4.0, d_fore + delta_center)
        for par in (0, 1):
            folio_tx[par] = d_fore_eff if folio_side[par] == "left" else (W - d_fore_eff)

    # A centred folio is centred on the type area, not on the paper: the
    # original keeps the type area toward the gutter, so its offset from the
    # paper centre swaps sign between the two faces of a sheet. When the
    # virtual frame is centred, place the folio by its offset from that frame.
    # A page-by-page reading (the folio against that page's own full-width
    # body) is free of how each page sat on the scanner; the frame reading
    # (median folio against a frame built from other pages' bodies) is not,
    # but it holds where bodies are irregular. A centred folio sits at the
    # same place on both faces, so take the reading that agrees across them.
    if (not use_mirror and has_folio_consensus and is_center_folio
            and 0 in vbounds_par and 1 in vbounds_par):
        by_frame: dict[int, float] = {}
        by_page: dict[int, float] = {}
        for par in (0, 1):
            vc = 0.5 * (vbounds_par[par][0] + vbounds_par[par][1])
            by_frame[par] = float(np.median([0.5 * (x0 + x1) - vc for x0, x1, *_ in folio_obs[par]]))
            bf = frames_par[par]
            vc_from_bf = vc - 0.5 * (bf.x0 + bf.x1)
            per_page = []
            for x0, x1, *_, p in folio_obs[par]:
                body = bodies.get(id(p))
                if body is None:
                    continue
                k = 25.4 / p.dpi
                b = body[1]
                if abs(b.width * k - bf.width) <= 3.0:
                    per_page.append(0.5 * (x0 + x1) - 0.5 * (b.x0 + b.x1) * k - vc_from_bf)
            if len(per_page) >= 6:
                by_page[par] = float(np.median(per_page))
        offs = by_frame
        if len(by_page) == 2 and abs(by_page[0] - by_page[1]) < abs(by_frame[0] - by_frame[1]):
            offs = by_page
        if abs(offs[0] - offs[1]) <= 0.015 * W:
            # Agreeing faces: the folio is printed on the centre line, and the
            # last fraction of a mm between it and the body box is the box
            # (ragged line ends, hanging punctuation), not the print.
            offs = {0: 0.0, 1: 0.0}
        folio_tx = {par: 0.5 * W + offs[par] for par in (0, 1)}

    # Minimal canvas widening for outer-protruding folios/headers (only when centering, not S > 8mm)
    if has_folio_consensus and not is_spread and not use_mirror:
        req_ws = []
        for par in (0, 1):
            am = anchor_mode[par]
            tx = folio_tx[par]
            for x0, x1, _, _, _, p in folio_obs[par]:
                k = 25.4 / p.dpi
                c = p.margin.content
                cur_x = 0.5 * (x0 + x1) if am == "center" else (x0 if am == "left" else x1)
                cx0_want = cur_x - tx
                if cx0_want <= c.x0 * k:
                    req_ws.append(c.x1 * k - cx0_want)
        if req_ws:
            w_p85 = float(np.percentile(req_ws, 85))
            if W < w_p85 <= W + 6.0:
                delta_w = w_p85 - W
                W = w_p85
                if is_mirror_folio:
                    for par in (0, 1):
                        if folio_side[par] == "right":
                            folio_tx[par] += delta_w
                elif is_center_folio:
                    for par in (0, 1):
                        folio_tx[par] += 0.5 * delta_w
                elif is_single_side_folio and folio_side[0] == "right":
                    for par in (0, 1):
                        folio_tx[par] += delta_w

    body_tx: dict[int, float] = {}
    body_ty: dict[int, float] = {}
    body_use_x1: dict[int, bool] = {0: (main_dir == "v"), 1: (main_dir == "v")}
    use_bottom_y = False
    if 0 in frames_par and 1 in frames_par:
        for par in (0, 1):
            ps_par_full = [
                p for p in main_pages
                if logical_par[p.source.page_index] == par
                and (bodies[id(p)][1].width if main_dir == "h" else bodies[id(p)][1].height) * 25.4 / p.dpi
                >= 0.85 * (W_type if main_dir == "h" else H_type)
            ]
            if len(ps_par_full) >= 4:
                x0s = np.array([bodies[id(p)][1].x0 * 25.4 / p.dpi for p in ps_par_full])
                x1s = np.array([bodies[id(p)][1].x1 * 25.4 / p.dpi for p in ps_par_full])
                mad0 = float(np.median(np.abs(x0s - np.median(x0s))))
                mad1 = float(np.median(np.abs(x1s - np.median(x1s))))
                if mad1 + 0.3 < mad0:
                    body_use_x1[par] = True
                elif mad0 + 0.3 < mad1:
                    body_use_x1[par] = False
            fore_left = par0_fore_left if par == 0 else (not par0_fore_left)
            vx0_target = (0.5 * (W - W_virt)) if not use_mirror else (f_star if fore_left else g_star)
            x0_target = vx0_target + (frames_par[par].x0 - vbounds_par[par][0])
            x1_target = x0_target + W_type
            body_tx[par] = x1_target if body_use_x1[par] else x0_target

        dy0 = abs(frames_par[0].y0 - frames_par[1].y0)
        dy1 = abs(frames_par[0].y1 - frames_par[1].y1)
        if dy1 < 3.0 and dy0 > 5.0:
            use_bottom_y = True
            y1_star = 0.5 * (frames_par[0].y1 + frames_par[1].y1)
            body_ty = {0: y1_star, 1: y1_star}
        else:
            y0_0, y0_1 = frames_par[0].y0, frames_par[1].y0
            if abs(y0_0 - y0_1) < 0.05 * H:
                y_sh = 0.5 * (y0_0 + y0_1)
                body_ty = {0: y_sh, 1: y_sh}
            else:
                body_ty = {0: y0_0, 1: y0_1}

    # --- Per-page systematic reference, outlier gate G_anchor, and constrained placement ---
    def is_trusted_folio(p) -> bool:
        m = p.margin
        nb_src = getattr(m, "nombre_source", None)
        if nb_src == "manual":
            return True
        if p.page_number is None:
            return False
        if p.page_number_source in ("inferred", "folio_roman"):
            return False
        return p.page_number_source is not None or nb_src in ("folio", "ocr")

    trusted_ref_x: dict[int, float] = {}
    trusted_ref_y: dict[int, float] = {}
    trusted_mad_x: dict[int, float] = {}
    trusted_mad_y: dict[int, float] = {}
    trusted_nb_w: dict[int, float] = {}
    trusted_nb_h: dict[int, float] = {}
    has_trusted_stats: dict[int, bool] = {0: False, 1: False}
    for par in (0, 1):
        am = anchor_mode[par]
        t_obs = [item for item in folio_obs[par] if is_trusted_folio(item[5])]
        if len(t_obs) >= 4:
            txs = np.array([
                0.5 * (x0 + x1) if am == "center" else (x0 if am == "left" else x1)
                for x0, x1, *_ in t_obs
            ])
            tys_obs = np.array([cy for _, _, cy, *_ in t_obs])
            tws = np.array([x1 - x0 for x0, x1, *_ in t_obs])
            ths = np.array([p.margin.nombre_box.height * 25.4 / p.dpi for *_, p in t_obs])
            rx = float(np.median(txs))
            ry = float(np.median(tys_obs))
            trusted_ref_x[par] = rx
            trusted_ref_y[par] = ry
            trusted_mad_x[par] = float(np.median(np.abs(txs - rx)))
            trusted_mad_y[par] = float(np.median(np.abs(tys_obs - ry)))
            trusted_nb_w[par] = float(np.median(tws))
            trusted_nb_h[par] = float(np.median(ths))
            has_trusted_stats[par] = True

    trusted_idx = [p.source.page_index for p in have if is_trusted_folio(p)]
    first_trusted = min(trusted_idx) if trusted_idx else None

    def is_front_folio(p) -> bool:
        """A folio box on a page before the first trusted folio: front matter
        numbered apart from the body (3044522: "5 はしがき" .. "33 目次"), so
        its number is not read into the body sequence. Like a roman
        front-matter folio it is a real folio, gated by the trusted folios'
        band and size, not by their tight scatter -- front matter on an NDL
        frame sits a few mm off the body folios."""
        return (first_trusted is not None and p.source.page_index < first_trusted
                and getattr(p.margin, "nombre_source", None) in (None, "folio"))

    def raw_folio_desire(p, *, check_body: bool = True):
        m = p.margin
        nb = m.nombre_box
        if not (has_folio_consensus and nb):
            return None
        if getattr(m, "nombre_source", None) == "geom":
            return None
        if getattr(m, "tinted", False) or getattr(m, "fill", False) or Flag.CONTENT_SCALED_DOWN in p.flags:
            return None
        k = 25.4 / p.dpi
        pw, ph = m.page_w * k, m.page_h * k
        par = logical_par[p.source.page_index]
        nw, nh = nb.width * k, nb.height * k
        am = anchor_mode[par]
        cur_x = 0.5 * (nb.x0 + nb.x1) * k if am == "center" else (nb.x0 * k if am == "left" else nb.x1 * k)
        cur_y = 0.5 * (nb.y0 + nb.y1) * k
        u = 0.5 * pw - (cur_x - folio_tx[par] + 0.5 * W)
        v = 0.5 * ph - (cur_y - folio_ty[par] + 0.5 * H)
        # A roman front-matter folio is read as part of a verified sequence, so
        # it is a real folio, not a stray mark: it stays out of the consensus
        # (front matter may be set apart) but, once in the same band and side,
        # it anchors its page like a trusted folio. Front-matter text is set
        # differently from the body, so the body is no fallback for it.
        if (not is_trusted_folio(p) and p.page_number_source != "folio_roman"
                and not is_front_folio(p)):
            if not has_trusted_stats[par]:
                return None
            tw_med = trusted_nb_w[par]
            th_med = trusted_nb_h[par]
            if not (min(0.35 * tw_med, 0.5) <= nw <= max(1.8 * tw_med, tw_med + 2.5)):
                return None
            if not (0.60 * th_med <= nh <= max(1.5 * th_med, th_med + 1.2)):
                return None
            if not is_spread and (abs(cur_x - trusted_ref_x[par]) > 8.0 or abs(cur_y - trusted_ref_y[par]) > 10.0):
                return None
            if is_spread and abs(cur_y - trusted_ref_y[par]) > 14.0:
                return None
            tol_x = max(1.5, 4.0 * trusted_mad_x[par])
            tol_y = max(1.5, 4.0 * trusted_mad_y[par])
            if abs(cur_x - trusted_ref_x[par]) > tol_x or abs(cur_y - trusted_ref_y[par]) > tol_y:
                if not check_body:
                    return None
                bd = _raw_body_desire(p)
                if bd is None or abs(u - bd[0]) > 2.5 or (bd[1] is not None and abs(v - bd[1]) > 2.5):
                    return None
        else:
            if nh > max(med_nb_h[par] * 2.2, med_nb_h[par] + 3.5) or nw > max(med_nb_w[par] * 3.5, med_nb_w[par] + 8.0):
                return None
            if not is_spread and (abs(cur_x - raw_ref_x[par]) > 8.0 or abs(cur_y - raw_ref_y[par]) > 10.0):
                return None
            if is_spread and abs(cur_y - raw_ref_y[par]) > 14.0:
                return None
            if is_front_folio(p) and abs(cur_x - raw_ref_x[par]) > NOMBRE_ACCEPT_X_MM:
                return None              # same side of the page as the body folios
        return u, v

    folio_desires_by_par: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
    folio_body_x_out: dict[int, list[float]] = {0: [], 1: []}
    folio_body_y_out: dict[int, list[float]] = {0: [], 1: []}
    for p in have:
        if not is_trusted_folio(p):
            continue
        fd = raw_folio_desire(p)
        if fd is not None:
            par = logical_par[p.source.page_index]
            folio_desires_by_par[par].append(fd)
            if id(p) in bodies and bodies[id(p)][0] == main_dir:
                b = bodies[id(p)][1]
                k = 25.4 / p.dpi
                long_span = (b.width if main_dir == "h" else b.height) * k
                ref_span = W_type if main_dir == "h" else H_type
                if long_span >= 0.85 * ref_span and (not use_bottom_y or b.height * k >= 0.85 * H_type):
                    pw, ph = p.margin.page_w * k, p.margin.page_h * k
                    bx = (b.x1 if body_use_x1[par] else b.x0) * k
                    by = (b.y1 if use_bottom_y else b.y0) * k
                    folio_body_x_out[par].append(bx - (0.5 * pw - 0.5 * W - fd[0]))
                    folio_body_y_out[par].append(by - (0.5 * ph - 0.5 * H - fd[1]))

    # Calibrate body targets to match folio-aligned pages so un-folioed body pages
    # (e.g. page_number_source='inferred') never jump relative to folio-aligned pages.
    for par in (0, 1):
        if len(folio_body_x_out[par]) >= 4:
            body_tx[par] = float(np.median(folio_body_x_out[par]))
        if len(folio_body_y_out[par]) >= 4:
            body_ty[par] = float(np.median(folio_body_y_out[par]))

    def _raw_body_desire(p) -> Optional[tuple[float, float]]:
        par = logical_par[p.source.page_index]
        if id(p) not in bodies or bodies[id(p)][0] != main_dir or par not in body_tx:
            return None
        b = bodies[id(p)][1]
        k = 25.4 / p.dpi
        long_span = (b.width if main_dir == "h" else b.height) * k
        ref_span = W_type if main_dir == "h" else H_type
        if long_span < 0.85 * ref_span:
            return None
        pw, ph = p.margin.page_w * k, p.margin.page_h * k
        bx = (b.x1 if body_use_x1[par] else b.x0) * k
        by = (b.y1 if use_bottom_y else b.y0) * k
        bu = 0.5 * pw - (bx - body_tx[par] + 0.5 * W)
        if use_bottom_y and b.height * k < 0.85 * H_type:
            bv = None
        else:
            bv = 0.5 * ph - (by - body_ty[par] + 0.5 * H)
        return bu, bv

    body_desires_by_par: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
    for p in have:
        if getattr(p.margin, "tinted", False) or getattr(p.margin, "fill", False):
            continue
        bd = _raw_body_desire(p)
        if bd is not None and bd[1] is not None:
            body_desires_by_par[logical_par[p.source.page_index]].append((bd[0], bd[1]))

    # For books/parities with too few OCR-confirmed folios, allow consistent
    # nombre_source=='folio' detections if their offset relative to the body is tight.
    for par in (0, 1):
        if has_trusted_stats[par]:
            continue
        am = anchor_mode[par]
        f_obs = [
            item for item in folio_obs[par]
            if getattr(item[5].margin, "nombre_source", None) == "folio"
        ]
        if len(f_obs) < 6:
            continue
        dxs: list[float] = []
        dys: list[float] = []
        for x0, x1, cy, pw, ph, p in f_obs:
            bd = _raw_body_desire(p)
            if bd is None or bd[1] is None:
                continue
            cur_x = 0.5 * (x0 + x1) if am == "center" else (x0 if am == "left" else x1)
            u_f = 0.5 * pw - (cur_x - folio_tx[par] + 0.5 * W)
            v_f = 0.5 * ph - (cy - folio_ty[par] + 0.5 * H)
            dxs.append(u_f - bd[0])
            dys.append(v_f - bd[1])
        if len(dxs) >= 6:
            dx_arr = np.asarray(dxs)
            dy_arr = np.asarray(dys)
            dx_med = float(np.median(dx_arr))
            dy_med = float(np.median(dy_arr))
            mad_dx = float(np.median(np.abs(dx_arr - dx_med)))
            mad_dy = float(np.median(np.abs(dy_arr - dy_med)))
            iqr_dx = float(np.percentile(dx_arr, 75) - np.percentile(dx_arr, 25))
            iqr_dy = float(np.percentile(dy_arr, 75) - np.percentile(dy_arr, 25))
            p90_dx = float(np.percentile(np.abs(dx_arr - dx_med), 90))
            p90_dy = float(np.percentile(np.abs(dy_arr - dy_med), 90))
            tws_arr = np.array([x1 - x0 for x0, x1, *_ in f_obs])
            tw_med = float(np.median(tws_arr))
            tw_iqr = float(np.percentile(tws_arr, 75) - np.percentile(tws_arr, 25))
            if (mad_dx <= 1.2 and mad_dy <= 1.2
                    and iqr_dx <= 1.5 and iqr_dy <= 1.5
                    and p90_dx <= 1.8 and p90_dy <= 1.8
                    and tw_iqr <= max(0.5, 0.5 * tw_med)):
                txs = np.array([
                    0.5 * (x0 + x1) if am == "center" else (x0 if am == "left" else x1)
                    for x0, x1, *_ in f_obs
                ])
                tys_obs = np.array([cy for _, _, cy, *_ in f_obs])
                tws = np.array([x1 - x0 for x0, x1, *_ in f_obs])
                ths = np.array([p.margin.nombre_box.height * 25.4 / p.dpi for *_, p in f_obs])
                rx = float(np.median(txs))
                ry = float(np.median(tys_obs))
                trusted_ref_x[par] = rx
                trusted_ref_y[par] = ry
                trusted_mad_x[par] = float(np.median(np.abs(txs - rx)))
                trusted_mad_y[par] = float(np.median(np.abs(tys_obs - ry)))
                trusted_nb_w[par] = float(np.median(tws))
                trusted_nb_h[par] = float(np.median(ths))
                has_trusted_stats[par] = True
                for *_, p in f_obs:
                    fd = raw_folio_desire(p, check_body=True)
                    if fd is not None:
                        folio_desires_by_par[par].append(fd)

    u_sys: dict[int, float] = {}
    v_sys: dict[int, float] = {}
    g_anchor_x: dict[int, float] = {}
    for par in (0, 1):
        fore_left = par0_fore_left if par == 0 else (not par0_fore_left)
        ref_desires = (
            folio_desires_by_par[par]
            if len(folio_desires_by_par[par]) >= 4
            else body_desires_by_par[par]
        )
        if len(ref_desires) >= 4:
            u_sys[par] = float(np.median([x[0] for x in ref_desires]))
            v_sys[par] = float(np.median([x[1] for x in ref_desires]))
            res_u = [x[0] - u_sys[par] for x in ref_desires]
            mad = float(np.median(np.abs(np.asarray(res_u) - np.median(res_u))))
            g_anchor_x[par] = float(np.clip(6.0 * mad + 3.0, 5.0, 12.0 if is_spread else 10.0))
        else:
            # Systematic horizontal shift relative to original mirror position:
            # delta_center > 0 means move inward from fore-edge (+x if fore_left else -x).
            u_sys[par] = 0.0 if use_mirror else (delta_center if fore_left else -delta_center)
            v_sys[par] = 0.0
            g_anchor_x[par] = 10.0

    M_lim = 16.0 if is_spread else 10.0
    aligned_ids: set[int] = set()
    anchored_uv: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
    front_anchored_uv: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
    unanchored_pages: list = []

    def _place_with_shift(
        p, u_des: float, v_des: float, *, has_tf: bool = False,
    ) -> tuple[float, float]:
        m = p.margin
        k = 25.4 / p.dpi
        px_per_mm = p.dpi / 25.4
        pw, ph = m.page_w * k, m.page_h * k
        c_full = _protected_box(p, p.dpi)
        if not has_tf and m.content is not None:
            c_full = Box(
                min(c_full.x0, m.content.x0),
                min(c_full.y0, m.content.y0),
                max(c_full.x1, m.content.x1),
                max(c_full.y1, m.content.y1),
            )
        c_full = _trim_bleed(p, p.dpi, c_full)
        c_prot = c_full
        nb = m.nombre_box
        par = logical_par[p.source.page_index]
        if nb is not None and has_tf and has_folio_consensus:
            side = folio_side[par]
            cx0, cy0, cx1, cy1 = c_full.x0, c_full.y0, c_full.x1, c_full.y1
            if side == "left":
                cx0 = max(cx0, nb.x0)
            elif side == "right":
                cx1 = min(cx1, nb.x1)
            if folio_ty[par] > 0.5 * H:
                cy1 = min(cy1, nb.y1)
            else:
                cy0 = max(cy0, nb.y0)
            c_prot = Box(cx0, cy0, cx1, cy1)

        def _compute_crop(prot_box: Box) -> tuple[float, float, float, float, float, float]:
            px0, py0, px1, py1 = prot_box.x0 * k, prot_box.y0 * k, prot_box.x1 * k, prot_box.y1 * k
            # Keep at least 1.2mm edge clearance when the original page had >= 1.2mm,
            # preventing no-clip clamping from pushing marks into the 1.0mm edge band.
            px0_pad = max(0.0, px0 - min(1.2, max(0.0, px0)))
            py0_pad = max(0.0, py0 - min(1.2, max(0.0, py0)))
            px1_pad = min(pw, px1 + min(1.2, max(0.0, pw - px1)))
            py1_pad = min(ph, py1 + min(1.2, max(0.0, ph - py1)))

            tw = max(W, px1_pad - px0_pad)
            th = max(H, py1_pad - py0_pad)
            u_min_nc = 0.5 * pw - 0.5 * tw - px0_pad
            u_max_nc = 0.5 * pw + 0.5 * tw - px1_pad
            v_min_nc = 0.5 * ph - 0.5 * th - py0_pad
            v_max_nc = 0.5 * ph + 0.5 * th - py1_pad

            u = float(np.clip(u_des, -M_lim, M_lim))
            v = float(np.clip(v_des, -M_lim, M_lim))
            u = float(np.clip(u, u_min_nc, u_max_nc))
            v = float(np.clip(v, v_min_nc, v_max_nc))

            cx0 = (0.5 * pw - 0.5 * tw - u) * px_per_mm
            cy0 = (0.5 * ph - 0.5 * th - v) * px_per_mm
            return u, v, cx0, cy0, tw, th

        u, v, cx0, cy0, tw, th = _compute_crop(c_prot)
        tw_px = tw * px_per_mm
        th_px = th * px_per_mm
        if c_prot is not c_full and _clips_interior_ocr_text(p, Box(cx0, cy0, cx0 + tw_px, cy0 + th_px), p.dpi):
            u, v, cx0, cy0, tw, th = _compute_crop(c_full)
            tw_px = tw * px_per_mm
            th_px = th * px_per_mm

        m.target_w = int(round(W * px_per_mm))
        m.target_h = int(round(H * px_per_mm))
        m.crop = Box(cx0, cy0, cx0 + tw_px, cy0 + th_px)
        if tw > W + 0.05 or th > H + 0.05:
            if Flag.CONTENT_SCALED_DOWN not in p.flags:
                p.flags.append(Flag.CONTENT_SCALED_DOWN)
        else:
            p.flags = [f for f in p.flags if f != Flag.CONTENT_SCALED_DOWN]
        return u, v

    folio_layout = (
        "mirror" if is_mirror_folio
        else ("center" if is_center_folio else ("single_side" if is_single_side_folio else "none"))
    )
    adv_vals = [d["adv_mm"] for d in digit_advs]
    debug_base = {
        "folio_layout": folio_layout,
        "has_frame_badge": has_frame_badge,
        "frame_frac": round(frame_frac, 4),
        "digit_advs": digit_advs,
        "digit_max_adv_mm": round(max(adv_vals), 4) if adv_vals else None,
        "iqr_outer_sum_mm": round(iqr_outer_sum, 4),
        "iqr_center_sum_mm": round(iqr_center_sum, 4),
        "use_mirror": use_mirror,
        "s_book_mm": round(S_book, 4) if S_book is not None else None,
    }

    for p in have:
        m = p.margin
        if m.fill:
            aligned_ids.add(id(p))
            continue
        k = 25.4 / p.dpi
        pw, ph = m.page_w * k, m.page_h * k
        par = logical_par[p.source.page_index]
        p.placement_debug = {
            **debug_base,
            "logical_parity": par,
            "anchor_mode": anchor_mode[par],
        }
        has_tf = bool(m.nombre_box and is_trusted_folio(p))

        if is_sheet_anomaly(pw, ph, has_tf) or getattr(m, "tinted", False):
            _place_with_shift(p, 0.0, 0.0, has_tf=has_tf)
            continue

        fd = raw_folio_desire(p)
        if fd is not None and abs(fd[0] - u_sys[par]) <= g_anchor_x[par] and abs(fd[1] - v_sys[par]) <= (14.0 if is_spread else 10.0):
            u, v = _place_with_shift(p, fd[0], fd[1], has_tf=has_tf)
            anchored_uv[par].append((u, v))
            if is_front_folio(p):
                front_anchored_uv[par].append((u, v))
            aligned_ids.add(id(p))
            continue

        bd = _raw_body_desire(p)
        if bd is not None:
            bu = bd[0]
            bv = v_sys[par] if bd[1] is None else bd[1]
            if abs(bu - u_sys[par]) <= g_anchor_x[par] and abs(bv - v_sys[par]) <= (14.0 if is_spread else 10.0):
                u, v = _place_with_shift(p, bu, bv, has_tf=has_tf)
                anchored_uv[par].append((u, v))
                aligned_ids.add(id(p))
                continue

        unanchored_pages.append(p)

    # Pages without a folio or virtual-frame anchor move by the same-side median
    # net shift (including centering systematic shift), projected to no-clip.
    u_med: dict[int, float] = {}
    v_med: dict[int, float] = {}
    for par in (0, 1):
        if anchored_uv[par]:
            u_med[par] = float(np.median([uv[0] for uv in anchored_uv[par]]))
            v_med[par] = float(np.median([uv[1] for uv in anchored_uv[par]]))
        else:
            u_med[par] = u_sys[par]
            v_med[par] = v_sys[par]

    # Front matter is set and placed apart from the body: an unanchored
    # front-matter page (one-digit folio unread, text block too short for the
    # body rule) moves like the front-matter pages its folios anchored, not
    # like the body (3044522 "はしがき": 2.3 mm low).
    front_med = {par: (float(np.median([uv[0] for uv in front_anchored_uv[par]])),
                       float(np.median([uv[1] for uv in front_anchored_uv[par]])))
                 for par in (0, 1) if len(front_anchored_uv[par]) >= FRONT_MATTER_MIN_ANCHORS}

    for p in unanchored_pages:
        par = logical_par[p.source.page_index]
        if (par in front_med and first_trusted is not None
                and p.source.page_index < first_trusted):
            _place_with_shift(p, *front_med[par])
            continue
        _place_with_shift(p, u_med[par], v_med[par])

    return aligned_ids


FRONT_MATTER_MIN_ANCHORS = 4   # folio-anchored front-matter pages per side to place the rest


def normalize_margins(
    pages,
    output_margin_mm: float = 5.0,
    *,
    insert_before: Optional[Sequence[int]] = None,
) -> None:
    """Uniform page size with type-area registration (Pass 1) and robust
    folio-aligned refinement (Pass 2b/3) when trusted folios are present.

    Pass 1 registers pages on the type area's start corner (top-right in
    tategaki, top-left in yokogaki) and establishes uniform target_w/h.
    Pass 2b/3 aligns trusted folios (outer edge or center in X, and a
    parity-specific baseline in Y) via pure translation only, gated
    by book-level consensus, per-page outlier/size checks, and a strict
    no-clip clamp. Books without enough trusted folios stay at Pass 1.
    Idempotent: repeated calls produce identical crops."""
    pass1 = normalize_margins_pass1(pages, output_margin_mm=output_margin_mm)
    if pass1:
        have = [p for p in pages if not p.blank and p.margin and p.margin.content and p.dpi]
        if pass1.get("use_dpi") and len(have) >= 6:
            aligned_ids = _normalize_margins_unified(
                pages, have, output_margin_mm=output_margin_mm, insert_before=insert_before,
            )
            if aligned_ids:
                return
        report = _refine_margins_with_nombre(pages, pass1)
        place_matter_pages(pages, pass1)
        from ..duplex import apply_duplex_translation_exceptions
        apply_duplex_translation_exceptions(pages, skip_ids=report.mapped_body_ids)


MATTER_MIN_REF_PAGES = 6   # folio pages per parity needed to know the mean correction


def place_matter_pages(pages, pass1: dict) -> int:
    """Place unnumbered front/back matter without a type area (cover,
    colophon, advertisements) by the correction the folio pages received.

    Nothing on such a page tells where it belongs, and a scanner does not
    translate one sheet by centimetres, so the page gets the median shift of
    the same-parity folio pages (crop centre minus image centre). Both sides
    of a sheet are scanned together: when the other side of the sheet is a
    folio page its own deviation is added -- mirrored left-right (the sheet
    is turned over) unless the book shows otherwise, same sign vertically.
    Characters and the folio are never clipped. Returns pages placed."""
    ids = pass1.get("matter_ids") or set()
    if not ids:
        return 0
    use_dpi, fb = pass1["use_dpi"], pass1["fallback_dpi"]

    def centre_off(p):
        m = p.margin
        dpi = _page_dpi(p, use_dpi, fb)
        return (_px_to_mm((m.crop.x0 + m.crop.x1) / 2 - m.page_w / 2, dpi),
                _px_to_mm((m.crop.y0 + m.crop.y1) / 2 - m.page_h / 2, dpi))

    ref = {p.source.page_index: centre_off(p) for p in pages
           if p.page_number is not None and p.margin and p.margin.crop
           and p.margin.page_w and p.margin.page_h
           and p.page_number_source in ("folio", "inverted_folio", "folio_roman")}
    med = {}
    for par in (0, 1):
        v = [o for i, o in ref.items() if i % 2 == par]
        if len(v) < MATTER_MIN_REF_PAGES:
            return 0
        med[par] = (float(np.median([o[0] for o in v])), float(np.median([o[1] for o in v])))
    res = {i: (o[0] - med[i % 2][0], o[1] - med[i % 2][1]) for i, o in ref.items()}
    # sheet = page indices (2k, 2k+1); measure how a sheet's two sides co-move
    pairs = [(res[i], res[i + 1]) for i in range(0, max(res, default=0), 2)
             if i in res and i + 1 in res]
    sign = {0: -1.0, 1: 1.0}
    if len(pairs) >= 10:
        for ax in (0, 1):
            a = np.array([q[0][ax] for q in pairs]); b = np.array([q[1][ax] for q in pairs])
            if a.std() > 0 and b.std() > 0:
                r = float(np.corrcoef(a, b)[0, 1])
                sign[ax] = (1.0 if r > 0 else -1.0) if abs(r) >= 0.3 else 0.0
            else:
                sign[ax] = 0.0
    else:
        sign = {0: 0.0, 1: 0.0}
    n = 0
    for p in pages:
        if id(p) not in ids or not (p.margin and p.margin.crop and p.margin.page_w and p.margin.page_h):
            continue
        m = p.margin
        dpi = _page_dpi(p, use_dpi, fb)
        par = p.source.page_index % 2
        partner = res.get(p.source.page_index ^ 1)
        ox, oy = med[par]
        if partner is not None:
            ox += sign[0] * partner[0]
            oy += sign[1] * partner[1]
        cw, ch = m.crop.width, m.crop.height
        x0 = m.page_w / 2 + _mm_to_px(ox, dpi) - cw / 2
        y0 = m.page_h / 2 + _mm_to_px(oy, dpi) - ch / 2
        if m.confidence >= 0.2:
            g = _protected_box(p, dpi)
            if g.width <= cw:
                x0 = max(min(x0, g.x0), g.x1 - cw)
            if g.height <= ch:
                y0 = max(min(y0, g.y0), g.y1 - ch)
        m.crop = Box(x0, y0, x0 + cw, y0 + ch)
        n += 1
    return n


MARGIN_OUTLIER_RATIO = 1.30   # content >30% larger than the median = an outlier


def align_margins(margins: list[Margin]) -> list[Flag | None]:
    """Cross-page consistency check. Returns a per-page flag (or None).

    Uniform-size rendering + the >= margin clamp + margin fill make the output
    robust to ordinary content-box variation (a photo page is simply bigger), so
    we no longer flag every small departure -- that produced a flood of false
    reviews. The one residual risk is an OUTLIER-LARGE content box (a bad
    detection that bloats the whole document's uniform crop), so we flag only
    pages whose content is much larger than the median. (Tiny / failed boxes are
    caught earlier as MARGIN_NOT_FOUND via confidence.)
    """
    if not margins:
        return []
    widths = np.array([m.content.width for m in margins if m.content])
    heights = np.array([m.content.height for m in margins if m.content])
    med_w, med_h = float(np.median(widths)), float(np.median(heights))
    flags: list[Flag | None] = []
    for m in margins:
        if m.content is None or m.confidence < 0.2:
            flags.append(Flag.MARGIN_NOT_FOUND)
            continue
        if (m.content.width > MARGIN_OUTLIER_RATIO * med_w
                or m.content.height > MARGIN_OUTLIER_RATIO * med_h):
            flags.append(Flag.MARGIN_INCONSISTENT)
        else:
            flags.append(None)
    return flags

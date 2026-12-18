"""Scanner streaks: a line the whole length of the scan, from dust on the
scanner glass or sensor.

A sheet-fed scanner reads each page past a fixed line sensor, so a speck on
the glass draws the same thin line along the feed direction through
everything -- paper, print, the gray bed -- from the first scanned row to the
last. On img20261121_0014 the duplex back sensor drew one about 8 px wide
(on paper 245 -> 186 at its core; brighter on the gray bed) on the even pages
from p208 to p274. It is the straightest line on the page and can outvote
the text in deskew: p274, laid 6 deg askew, stayed at 0 deg; with the
streak painted out it deskews to 6.2 deg.

The page is flagged SCANNER_STREAK and the run warns to clean the scanner.
The line is also evened out of the page image (paint_out): dust lets a
fixed share of the light through, so each of its columns is divided by that
share, measured where it crosses paper. Otherwise the line survives as a
gray bar in pictures and tint boxes, and a text column it crosses is kept
as gray text (img20261217_0001 p18/p108).

A sheet-fed scanner draws the line at one place on every page that passed
the same sensor (one side of a duplex scan), but on a page full of pictures
or text it does not stand out over the whole length, and the strict test
above misses it (img20261217_0001: found on 58 of its 148 back pages).
book_streaks takes the places found on several pages of one side and looks
again at just those places on every page of that side, with a looser cover.
Where it is painted is stored in SourceRef.streaks, so every later load of
the page (source.orient) paints the same columns.

Detection (per page, along the feed axis): a column stands out from both
sides alike (a line, not the step at a paper edge) over most of the scanned
length AND within both its first and last 5% -- printed rules stop at the
margins, a streak runs to the ends of the scan -- AND, where it crosses
paper, keeps one value row after row (one sensor element): a rule printed
from edge to edge (a full-bleed ornament, img20261121_0007 p9) varies with
the ink.
"""

from __future__ import annotations

import cv2
import numpy as np

STREAK_MIN_DEV = 10        # gray levels the line differs from both sides
STREAK_MIN_COVER = 0.8     # ... over this share of the scanned length
STREAK_END_COVER = 0.9     # ... and of its first and last STREAK_END_FRAC
STREAK_END_FRAC = 0.05
STREAK_MAX_WIDTH = 16      # px at 300 dpi (measured: ~8)
STREAK_SIDE = 12           # px from the line to the sides it is compared with
STREAK_EDGE_SKIP = 16      # px next to the image (or pad) edge are not looked at
STREAK_MIN_PAPER = 0.2     # it crosses paper (both sides paper) over this share ...
STREAK_MAX_JITTER = 8.0    # ... where its core keeps one value: IQR (streak 2-5, print 11-29)
STREAK_BOOK_MIN_PAGES = 3  # a place found on this many pages of one side is that sensor's ...
STREAK_BOOK_SNAP = 0.006   # ... and is looked for again within this share of the width ...
STREAK_PAGE_COVER = 0.5    # ... standing out over this share of the length (text columns ~0.3)
STREAK_PAINT_PAD = 4       # px painted beyond the line's core: its faint edges (measured ~4-5)


def find_streaks(gray: np.ndarray, axis: int = 0) -> list[tuple[float, int]]:
    """Streaks running along `axis` (0: vertical lines, the feed direction of
    an upright page; 1: horizontal) as [(position as a fraction of the image
    width/height, width in px)]. `gray`: the page at about 300 dpi."""
    from .source import _white_pad

    g = gray.astype(np.float32)
    if axis == 1:
        g = g.T
    x0, x1 = _white_pad(g, 0)              # the scanner's pad is not scanned
    y0, y1 = _white_pad(g, 1)
    full_w = g.shape[1]
    g = g[y0:y1, x0:x1]
    h, w = g.shape
    m, s = STREAK_EDGE_SKIP, STREAK_SIDE
    if h < 100 or w <= 2 * (m + s):
        return []
    on = _deviation(g) > STREAK_MIN_DEV
    cover = on.mean(axis=0)
    cover[:m] = 0.0
    cover[w - m:] = 0.0
    xs = np.flatnonzero(cover >= STREAK_MIN_COVER)
    if xs.size == 0:
        return []
    e = max(1, int(STREAK_END_FRAC * h))
    level = float(np.percentile(g[::4, ::4], 90)) - 40.0   # paper, whatever its tone
    out = []
    for run in np.split(xs, np.flatnonzero(np.diff(xs) > 2) + 1):
        width = int(run[-1] - run[0] + 1)
        if width > STREAK_MAX_WIDTH:
            continue
        line = on[:, run].any(axis=1)
        if line[:e].mean() < STREAK_END_COVER or line[-e:].mean() < STREAK_END_COVER:
            continue
        if not _steady_on_paper(g, int(run[0]), int(run[-1]), level):
            continue
        out.append((float((x0 + (run[0] + run[-1]) / 2.0) / full_w), width))
    return out


def _steady_on_paper(g: np.ndarray, a: int, b: int, level: float) -> bool:
    """Where paper lies on both sides, a sensor streak darkens it by the same
    amount on every row (one sensor element); a printed rule varies with the
    ink (img20261121_0007 p9: IQR 23-29 against 2-5 for 0014's streak)."""
    h, w = g.shape
    lo, hi = max(0, a - 2), min(w, b + 3)
    core = g[:, lo:hi].min(axis=1)
    sl = g[:, max(0, a - 2 * STREAK_SIDE):max(1, a - STREAK_SIDE)]
    sr = g[:, min(w - 1, b + STREAK_SIDE):min(w, b + 2 * STREAK_SIDE)]
    if sl.size == 0 or sr.size == 0:
        return False
    paper = (sl.mean(axis=1) > level) & (sr.mean(axis=1) > level)
    if paper.mean() < STREAK_MIN_PAPER:
        return False
    q75, q25 = np.percentile(core[paper], [75, 25])
    return float(q75 - q25) <= STREAK_MAX_JITTER


def _deviation(g: np.ndarray) -> np.ndarray:
    """How far each pixel's column stands out from both sides alike."""
    s = STREAK_SIDE
    core = cv2.blur(g, (3, 1))
    side = cv2.blur(g, (7, 1))
    left = np.zeros_like(g)
    right = np.zeros_like(g)
    left[:, s:] = side[:, :-s]
    right[:, :-s] = side[:, s:]
    dl, dr = core - left, core - right
    return np.where(np.sign(dl) == np.sign(dr), np.minimum(np.abs(dl), np.abs(dr)), 0.0)


def streak_at(gray: np.ndarray, pos: float) -> "tuple[float, int] | None":
    """The vertical streak near `pos` (a fraction of the width) on this page,
    tested more loosely than find_streaks: it need only stand out over
    STREAK_PAGE_COVER of the length (pictures and text interrupt it) and be
    darker than the paper beside it. Used only where the same sensor drew a
    streak that passed the strict test on other pages."""
    g = gray.astype(np.float32)
    h, w = g.shape
    c, r = int(round(pos * w)), max(2, int(round(STREAK_BOOK_SNAP * w)))
    a, b = c - r - 2 * STREAK_SIDE - 8, c + r + 2 * STREAK_SIDE + 9
    if a < 0 or b > w or h < 100:
        return None
    sub = g[:, a:b]
    cover = (_deviation(sub) > STREAK_MIN_DEV).mean(axis=0)
    lo, hi = c - r - a, c + r + 1 - a
    best = lo + int(np.argmax(cover[lo:hi]))
    if cover[best] < STREAK_PAGE_COVER:
        return None
    x0 = x1 = best
    while x0 - 1 >= lo and cover[x0 - 1] >= STREAK_PAGE_COVER:
        x0 -= 1
    while x1 + 1 < hi and cover[x1 + 1] >= STREAK_PAGE_COVER:
        x1 += 1
    width = x1 - x0 + 1
    if width > STREAK_MAX_WIDTH:
        return None
    if not _darker_on_paper(sub, x0, x1, float(np.percentile(g[::4, ::4], 90)) - 40.0):
        return None
    return float((a + (x0 + x1) / 2.0) / w), int(width)


def _darker_on_paper(g: np.ndarray, a: int, b: int, level: float) -> bool:
    """Where paper lies on both sides, the line is darker than it on most
    rows. (The steadiness test of find_streaks is too strict here: on these
    pages text and pictures cross the line, img20261217_0001 p18 IQR 9.)"""
    h, w = g.shape
    core = g[:, max(0, a - 1):min(w, b + 2)].min(axis=1)
    sl = g[:, max(0, a - 2 * STREAK_SIDE):max(1, a - STREAK_SIDE)]
    sr = g[:, min(w - 1, b + STREAK_SIDE):min(w, b + 2 * STREAK_SIDE)]
    if sl.size == 0 or sr.size == 0:
        return False
    paper = (sl.mean(axis=1) > level) & (sr.mean(axis=1) > level)
    if paper.mean() < STREAK_MIN_PAPER:
        return False
    side = np.minimum(sl.mean(axis=1), sr.mean(axis=1))
    return float(np.median((side - core)[paper])) >= STREAK_MIN_DEV


def book_streaks(grays) -> dict[int, list[list[float]]]:
    """{page_index: [[position, width], ...]} for the pages of a book, each
    page given as (page_index, gray raw scan at about 300 dpi). A streak
    found by find_streaks on STREAK_BOOK_MIN_PAGES pages of one side (page
    index parity: the two sensors of a duplex scan) is looked for again with
    streak_at on every page of that side."""
    grays = list(grays)
    strict = {i: find_streaks(g) for i, g in grays}
    found: dict[int, list[list[float]]] = {i: [[p, w] for p, w in s] for i, s in strict.items() if s}
    for side in (0, 1):
        places = sorted(p for i, s in strict.items() if i % 2 == side for p, _w in s)
        groups: list[list[float]] = []
        for p in places:
            if groups and p - groups[-1][-1] <= STREAK_BOOK_SNAP:
                groups[-1].append(p)
            else:
                groups.append([p])
        for grp in groups:
            if len(grp) < STREAK_BOOK_MIN_PAGES:
                continue
            pos = float(np.median(grp))
            for i, g in grays:
                if i % 2 != side or any(abs(p - pos) <= STREAK_BOOK_SNAP for p, _w in found.get(i, [])):
                    continue
                hit = streak_at(g, pos)
                if hit is not None:
                    found.setdefault(i, []).append([hit[0], hit[1]])
    return found


def paint_out(img: np.ndarray, streaks, scale: float = 1.0) -> np.ndarray:
    """The raw page image with its vertical streaks ([position as a fraction
    of the width, width in raw px]) evened out. Dust over one sensor element
    lets through a fixed share of the light, so each column of the line is
    the true page times one gain: measured on the paper rows against the
    paper beside the line, and divided out -- ink keeps its shape (filling
    the line from its sides instead broke the characters it crossed,
    img20261217_0001 p108). `scale`: img's pixels per raw pixel
    (SourceRef.ocr_scale for the OCR raster)."""
    if not streaks:
        return img
    out = img.copy()
    h, w = out.shape[:2]
    gray = (cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out).astype(np.float32)
    side = max(2, int(round(STREAK_SIDE * scale)))
    for pos, width in streaks:
        half = (width / 2.0 + STREAK_PAINT_PAD) * scale
        a = int(np.floor(pos * w - half))
        b = int(np.ceil(pos * w + half))
        if a - side < 0 or b + side > w or b <= a:
            continue
        ref = np.minimum(gray[:, a - side:a].mean(axis=1), gray[:, b:b + side].mean(axis=1))
        level = float(np.percentile(gray[::4, ::4], 90)) - 40.0
        paper = (ref > level) & (gray[:, a - side:b + side].min(axis=1) > level - 60.0)
        if paper.sum() < max(20, STREAK_MIN_PAPER * h):
            continue
        gain = np.median(gray[paper, a:b] / ref[paper, None], axis=0)
        gain = np.clip(gain, 0.4, 1.0)
        shape = (1, -1) + (1,) * (out.ndim - 2)
        cols = out[:, a:b].astype(np.float32) / gain.reshape(shape)
        out[:, a:b] = np.clip(np.rint(cols), 0, 255).astype(out.dtype)
    return out


def page_streaks(img: np.ndarray, rotate: int = 0) -> list[tuple[float, int]]:
    """find_streaks along the scanner's feed axis of a page as the pipeline
    sees it: vertical in the scan, horizontal once turned 90/270 deg."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return find_streaks(gray, axis=1 if int(rotate or 0) % 180 else 0)


def _ranges(nums: list[int]) -> str:
    """'207-265 every 2nd, 273' -- runs with a step of 1 or 2 collapsed."""
    nums = sorted(nums)
    parts, i = [], 0
    while i < len(nums):
        j = i
        step = nums[i + 1] - nums[i] if i + 1 < len(nums) and nums[i + 1] - nums[i] in (1, 2) else 0
        while step and j + 1 < len(nums) and nums[j + 1] - nums[j] == step:
            j += 1
        if j - i >= 2:
            parts.append(f"p{nums[i]}-p{nums[j]}" + (" every 2nd" if step == 2 else ""))
            i = j + 1
        else:
            parts.append(f"p{nums[i]}")
            i += 1
    return ", ".join(parts)


def streak_warning(found: dict[int, list[tuple[float, int]]]) -> "str | None":
    """One warning line for a book: {page_index: streaks}, the pages named
    by their PDF page numbers (page_index + 1)."""
    found = {i: s for i, s in found.items() if s}
    if not found:
        return None
    where = sorted({round(pos * 100) for s in found.values() for pos, _w in s})
    return (f"scanner streak on {len(found)} page(s): {_ranges([i + 1 for i in found])} "
            f"(a line the full length of the scan at {', '.join(f'{p}%' for p in where)} "
            f"of the width), painted out -- dust on the scanner glass/sensor; "
            f"clean it before the next scan")

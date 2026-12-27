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

A wider speck draws a band (img20261217_0004: ~32 px, paper 249 -> 235, on
all 240 back pages). Its sides are farther than STREAK_SIDE, so the test
sees only its flat inside; book_streaks repeats the search on the page
squeezed STREAK_COARSE times across, where the band is a line again. The
scanner trims each page a little differently, so on that book the band sits
at 23-26% of the width: a place is the span of the positions found on its
side, not one position.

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
STREAK_LOOSE_MAX = 40      # ... but not as dark as a column of text (streaks: 10-35)
STREAK_LOOSE_STEADY = 0.4  # ... on this share of the rows within half of its median
STREAK_GROUP_GAP = 0.02    # places this close are one (the scanner trims each page differently)
STREAK_LOOSE_DEV = 7       # ... darker than the paper beside it by this much (band: 14, gaps between text: ~0)
STREAK_PAINT_PAD = 4       # px painted beyond the line's core: its faint edges (measured ~4-5)
STREAK_INK_MAX_GAIN = 6.0  # ink in the line is darkened by at most this much ...
STREAK_INK_MIN_GAIN = 1.3  # ... and left alone when it is nearly as dark as beside the line
STREAK_INK_FLOOR = 5.0     # gray levels below the paper that are noise, not faded ink
STREAK_INK_REACH = 16      # px beside the line within which a row has to carry ink
STREAK_COARSE = 4          # a wide band is looked for in the page squeezed this much across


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
    out = np.zeros_like(g)
    if g.shape[1] <= 2 * s:
        return out
    c = core[:, s:-s]
    dl = c - side[:, :-2 * s]
    dr = c - side[:, 2 * s:]
    out[:, s:-s] = np.where(
        np.sign(dl) == np.sign(dr), np.minimum(np.abs(dl), np.abs(dr)), 0.0
    )
    return out


def streak_at(gray: np.ndarray, lo_pos: float, hi_pos: float,
              width: int) -> "tuple[float, int] | None":
    """The vertical streak `width` px wide between `lo_pos` and `hi_pos`
    (fractions of the width) on this page, tested more loosely than
    find_streaks: on the rows where paper lies just beside it, it is darker
    than that paper by STREAK_LOOSE_DEV (median), and by about the same on
    most such rows (one sensor element: STREAK_LOOSE_STEADY of them within
    half of it; a text column is far darker than STREAK_LOOSE_MAX). Text and pictures crossing the line do not count against
    it (img20261217_0004: a band 14 levels dark stood out over only 40-50%
    of the length). Used only where the same sensor drew a streak that
    passed the strict test on other pages."""
    h, w = gray.shape
    wi, s = max(3, int(width)), STREAK_SIDE
    off = wi // 2 + 2 + s // 2                        # from the line's center to its sides' centers
    c0, c1 = int(round(lo_pos * w)), int(round(hi_pos * w))
    if c0 - off - s < 0 or c1 + off + s > w or h < 100:
        return None
    level = float(np.percentile(gray[::4, ::4], 90)) - 40.0
    strip_x0 = c0 - off - s
    strip_x1 = c1 + off + s
    strip = gray[:, strip_x0:strip_x1].astype(np.float32)
    inner = cv2.blur(strip, (wi, 1))
    side = cv2.blur(strip, (s, 1))
    best, at = -1.0, -1
    for x in range(c0, c1 + 1):
        xl = x - strip_x0
        left, right = side[:, xl - off], side[:, xl + off]
        paper = (left > level) & (right > level)
        if paper.mean() < STREAK_MIN_PAPER:
            continue
        dk = np.minimum(left, right)[paper] - inner[paper, xl]
        med = float(np.median(dk))
        steady = float(np.mean(np.abs(dk - med) <= 0.5 * med)) if med > 0 else 0.0
        if med > best and med <= STREAK_LOOSE_MAX and steady >= STREAK_LOOSE_STEADY:
            best, at = med, x
    if at < 0 or best < STREAK_LOOSE_DEV:
        return None
    return float(at / w), wi


def _extent(gray: np.ndarray, pos: float, width: float) -> "tuple[float, int]":
    """The edges of a band found on the squeezed page, measured on the page
    itself: on the rows where paper lies on both sides, the columns darker
    than that paper by half of STREAK_MIN_DEV, around `pos`."""
    h, w = gray.shape
    c, r = pos * w, max(width, STREAK_COARSE * STREAK_MAX_WIDTH / 2.0)
    a, b = int(c - r - 2), int(c + r + 3)
    sa, sb = a - 2 * STREAK_SIDE, b + 2 * STREAK_SIDE
    if sa < 0 or sb > w:
        return pos, int(round(width))
    level = float(np.percentile(gray[::4, ::4], 90)) - 40.0
    strip = gray[:, sa:sb].astype(np.float32)
    la, lb = a - sa, b - sa
    left = strip[:, :la].mean(axis=1)
    right = strip[:, lb:].mean(axis=1)
    paper = (left > level) & (np.abs(left - right) < STREAK_MIN_DEV)
    if paper.sum() < 20:
        return pos, int(round(width))
    ref = np.median(np.minimum(left, right)[paper])
    dark = (ref - np.median(strip[paper, la:lb], axis=0)) > STREAK_MIN_DEV / 2.0
    x = int(round(c)) - a
    if not (0 <= x < b - a) or not dark[x]:
        idx = np.flatnonzero(dark)
        if idx.size == 0:
            return pos, int(round(width))
        x = int(idx[np.argmin(np.abs(idx - x))])
    x0 = x1 = x
    while x0 - 1 >= 0 and dark[x0 - 1]:
        x0 -= 1
    while x1 + 1 < b - a and dark[x1 + 1]:
        x1 += 1
    return float((a + (x0 + x1) / 2.0) / w), int(x1 - x0 + 1)


def book_streaks(
    grays=None,
    *,
    page_indices=None,
    page_loader=None,
) -> dict[int, list[list[float]]]:
    """{page_index: [[position, width in px], ...]} for the pages of a book,
    each page given as (page_index, gray raw scan at about 300 dpi).
    find_streaks looks at each page as it is and squeezed STREAK_COARSE
    times across (for bands too wide for it). Streaks it finds on
    STREAK_BOOK_MIN_PAGES pages of one side (page index parity: the two
    sensors of a duplex scan) at about one place are that sensor's; they
    are looked for with streak_at on every page of that side, over the span
    of the places found and with their width.

    When `page_loader(page_index) -> gray` is provided, Pass 1 iterates
    `grays` (or `page_indices` via `page_loader`) one page at a time without
    holding the whole book in RAM, and Pass 2 re-reads only the pages that
    need `streak_at` (zero re-reads when no book-level streak group forms).
    """
    if page_loader is None:
        if grays is None:
            return {}
        if not isinstance(grays, (list, tuple)):
            grays = list(grays)
        pass1_iter = grays
    else:
        pass1_iter = (
            grays if grays is not None
            else ((i, page_loader(i)) for i in (page_indices or ()))
        )

    found: dict[int, list[list[float]]] = {}
    widths: dict[int, int] = {}
    all_indices: list[int] = []
    by_idx: dict[int, np.ndarray] | None = {} if page_loader is None else None

    def known(i, pos, width):
        return any(abs(p - pos) * widths[i] <= (wd + width) / 2.0 + 2 * STREAK_PAINT_PAD
                   for p, wd in found.get(i, []))

    hits = []
    # Both scales (1 and STREAK_COARSE) and known() are strictly per-page, so
    # running both inside a single pass over the pages is identical to two
    # separate loops while holding only one grayscale page in RAM at a time.
    for i, g in pass1_iter:
        widths[i] = g.shape[1]
        all_indices.append(i)
        if by_idx is not None:
            by_idx[i] = g
        for f in (1, STREAK_COARSE):
            gi = g if f == 1 else cv2.resize(g, (max(1, g.shape[1] // f), g.shape[0]),
                                             interpolation=cv2.INTER_AREA)
            for p, wd in find_streaks(gi):
                p, wd = (p, wd) if f == 1 else _extent(g, p, wd * f)
                if not known(i, p, wd):
                    found.setdefault(i, []).append([p, wd])
                    hits.append((i, p, wd))

    qual_by_side: dict[int, list[tuple[float, float, int]]] = {0: [], 1: []}
    for side in (0, 1):
        places = sorted((p, wd, i) for i, p, wd in hits if i % 2 == side)
        groups: list[list[tuple]] = []
        for hit in places:
            if groups and hit[0] - groups[-1][-1][0] <= STREAK_GROUP_GAP:
                groups[-1].append(hit)
            else:
                groups.append([hit])
        for grp in groups:
            if len({i for _p, _w, i in grp}) < STREAK_BOOK_MIN_PAGES:
                continue
            lo, hi = grp[0][0] - STREAK_BOOK_SNAP, grp[-1][0] + STREAK_BOOK_SNAP
            width = int(np.median([wd for _p, wd, _i in grp]))
            qual_by_side[side].append((lo, hi, width))

    if not qual_by_side[0] and not qual_by_side[1]:
        return found

    for i in all_indices:
        side_groups = qual_by_side[i % 2]
        if not side_groups:
            continue
        existing = found.get(i, [])
        if not any(not any(lo <= p <= hi for p, _w in existing) for lo, hi, _wd in side_groups):
            continue
        g = by_idx[i] if by_idx is not None else page_loader(i)
        for lo, hi, width in side_groups:
            if any(lo <= p <= hi for p, _w in found.get(i, [])):
                continue
            hit = streak_at(g, lo, hi, width)
            if hit is not None and not known(i, *hit):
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
    sample = out[::4, ::4]
    sample_gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY) if sample.ndim == 3 else sample
    level = float(np.percentile(sample_gray, 90)) - 40.0
    side = max(2, int(round(STREAK_SIDE * scale)))
    min_paper_rows = max(20, STREAK_MIN_PAPER * h)
    for pos, width in streaks:
        half = (width / 2.0 + STREAK_PAINT_PAD) * scale
        a = int(np.floor(pos * w - half))
        b = int(np.ceil(pos * w + half))
        if a - side < 0 or b + side > w or b <= a:
            continue
        strip = out[:, a - side:b + side]
        strip_gray = (
            cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) if strip.ndim == 3 else strip
        ).astype(np.float32)
        core_w = b - a
        ref = np.minimum(
            strip_gray[:, :side].mean(axis=1),
            strip_gray[:, side + core_w:].mean(axis=1),
        )
        paper = (ref > level) & (strip_gray.min(axis=1) > level - 60.0)
        if paper.sum() < min_paper_rows:
            continue
        gain = np.median(strip_gray[paper, side:side + core_w] / ref[paper, None], axis=0)
        gain = np.clip(gain, 0.4, 1.0)
        shape = (1, -1) + (1,) * (out.ndim - 2)
        cols = out[:, a:b].astype(np.float32) / gain.reshape(shape)
        cols = _restore_ink(cols, strip_gray, side, scale)
        out[:, a:b] = np.clip(np.rint(cols), 0, 255).astype(out.dtype)
    return out


def _restore_ink(cols: np.ndarray, strip_gray: np.ndarray, side: int,
                 scale: float) -> np.ndarray:
    """Dust that scatters light fades the ink as well as darkening the paper:
    evening out the paper alone leaves strokes in the line too pale to
    survive binarization (img20261226_0010 even pages). The ink is the second
    point of the calibration: each column whose darkest rows are paler than
    those of the columns beside the line is stretched away from the paper
    until they match, in rows that carry ink next to the line."""
    g = cols.mean(axis=2) if cols.ndim == 3 else cols
    h, core_w = g.shape
    k = max(3, h // 100)

    def ink_of(x: np.ndarray) -> np.ndarray:
        return np.partition(x, k, axis=0)[:k].mean(axis=0)

    beside = np.concatenate([strip_gray[:, :side], strip_gray[:, side + core_w:]], axis=1)
    paper = float(np.percentile(beside, 80))
    want = paper - float(np.median(ink_of(beside)))
    paper_col = np.percentile(g, 80, axis=0)
    have = paper_col - ink_of(g)
    if want < 60.0:                       # no print beside the line to match
        return cols
    gain = np.where(have > 2 * STREAK_INK_FLOOR, want / np.maximum(have, 1.0), 1.0)
    gain = np.where(gain >= STREAK_INK_MIN_GAIN, np.minimum(gain, STREAK_INK_MAX_GAIN), 1.0)
    if not (gain > 1.0).any():
        return cols
    faded = np.flatnonzero(gain > 1.0)
    a, b = int(faded[0]), int(faded[-1]) + 1
    reach = max(4, int(round(STREAK_INK_REACH * scale)))
    dark = strip_gray < paper - 0.55 * want
    dark[:, side + a:side + b] = False
    lo, hi = max(0, side + a - reach), side + b + reach
    rows = cv2.dilate(dark[:, lo:hi].any(axis=1).astype(np.uint8)[:, None],
                      np.ones((max(3, int(9 * scale)) | 1, 1), np.uint8))[:, 0] > 0
    depth = np.maximum(0.0, paper_col - g - np.where(gain > 1.0, STREAK_INK_FLOOR, 0.0))
    boosted = cv2.GaussianBlur((depth * gain).astype(np.float32), (0, 0), max(0.5, 0.9 * scale))
    new = np.where(gain > 1.0, paper_col - boosted, g)          # the noise was boosted too
    if a > 0 and b < core_w:              # a stroke seen on both sides runs through
        t = (np.arange(a, b) - a + 1) / (b - a + 1.0)
        left, right = g[:, a - 1], g[:, b]
        both = ((np.maximum(left, right) < paper - 0.45 * want)
                & ((paper_col - g)[:, a:b].mean(axis=1) > STREAK_INK_FLOOR))   # a gap stays a gap
        through = left[:, None] * (1 - t) + right[:, None] * t
        new[:, a:b] = np.where(both[:, None], np.minimum(new[:, a:b], through), new[:, a:b])
    new = np.where(rows[:, None], new, np.where(gain > 1.0, np.maximum(g, paper_col), g))
    delta = new - g
    return cols + (delta[:, :, None] if cols.ndim == 3 else delta)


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

"""Automatic deskew with a confidence score.

Algorithm (in the spirit of ScanTailor's imageproc/SkewFinder, GPLv3): for a
range of candidate angles, shear-rotate the binarized page and measure how
"peaky" its projection profile is — a correctly deskewed page of text has
sharp, well-separated text-line ridges, so the sum of squared first
differences of the projection is maximized at the true skew angle.

Writing-direction agnostic: the score is the better of the horizontal
(yokogaki rows) and vertical (tategaki columns) projection sharpness, so the
same routine deskews both. Coarse-to-fine search keeps it fast.

Confidence is how far the best angle's sharpness stands above the spread of
scores: (best - median) / (median - min). This is invariant to an additive
baseline, so a large illustration/halftone (which adds a roughly
angle-independent offset to every projection) no longer deflates the score of a
page whose text lines still peak sharply — fixing false "low confidence" flags
on figure+text pages. Below GOOD_CONFIDENCE the page is flagged for review.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..model import Deskew

MAX_ANGLE = 7.0          # degrees; OCR tolerates only a few degrees of skew
COARSE_STEP = 0.5
FINE_STEP = 0.05
GOOD_CONFIDENCE = 1.5    # (best-median)/(median-min) must exceed this to trust
NEGLIGIBLE_ANGLE = 0.2   # deg; below this the page is effectively upright already
WORK_MAX_SIDE = 1500     # downscale for the angle search (speed; angle is scale-free)
COARSE_MAX_SIDE = 600    # pyramid coarse-pass max side for the 29-angle scan


def _has_print_gray(gray: np.ndarray) -> bool:
    """Print-fraction check on an already-converted grayscale image."""
    h, w = gray.shape
    m = int(min(h, w) * 0.06)
    inner = gray[m:h - m, m:w - m]
    return inner.size > 0 and float((inner < PRINT_DARK_LEVEL).mean()) >= PRINT_MIN_FRACTION


def _binary_and_print(
    img_bgr: np.ndarray, *, remove_shadows: bool = True,
) -> tuple[np.ndarray, bool]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    has_print = _has_print_gray(gray)
    h, w = gray.shape
    if max(h, w) > WORK_MAX_SIDE:
        s = WORK_MAX_SIDE / max(h, w)
        gray = cv2.resize(
            gray,
            (max(1, int(w * s)), max(1, int(h * s))),
            interpolation=cv2.INTER_AREA,
        )
    # binding/ADF shadows and the scanner bed skew the profile (the bed's
    # axis-aligned edge against the white pad pinned img20261121_0010
    # p243-244 at 0 deg)
    from .margin import remove_edge_shadows
    if remove_shadows:
        gray = remove_edge_shadows(gray)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return (binary > 0).astype(np.uint8), has_print


def _binary(img_bgr: np.ndarray, *, remove_shadows: bool = True) -> np.ndarray:
    binary, _ = _binary_and_print(img_bgr, remove_shadows=remove_shadows)
    return binary


def _profile_sharpness(rotated: np.ndarray) -> float:
    """Max over both axes of the projection's squared-difference energy."""
    best = 0.0
    for axis in (1, 0):  # row profile (yokogaki), then column profile (tategaki)
        profile = cv2.reduce(rotated, axis, cv2.REDUCE_SUM, dtype=cv2.CV_64F).ravel()
        diff = np.diff(profile)
        energy = float(np.dot(diff, diff))
        if energy > best:
            best = energy
    return best


def _rotate(binary: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = binary.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST,
                          borderValue=0)


def _best_angle(scores: dict[float, float]) -> float:
    # Break exact ties (e.g. -0.05/0.0/+0.05 rounding to identity in OpenCV's
    # fixed-point warpAffine) toward 0.0.
    return max(scores, key=lambda k: (scores[k], -abs(k)))


def _coarse_binary(binary: np.ndarray) -> np.ndarray:
    """Downsample binary uint8 (0/1) mask to continuous 0..255 density (uint8).

    Keeping area-averaged density avoids the non-integer resampling moire that
    creates a spurious 0-deg spike when re-thresholding sparse binary masks.
    """
    h, w = binary.shape
    if max(h, w) <= COARSE_MAX_SIDE:
        return binary
    s = COARSE_MAX_SIDE / max(h, w)
    return cv2.resize(
        binary * 255,
        (max(1, int(w * s)), max(1, int(h * s))),
        interpolation=cv2.INTER_AREA,
    )


def find_skew(img_bgr: np.ndarray, *, remove_shadows: bool = True) -> Deskew:
    binary, has_print = _binary_and_print(img_bgr, remove_shadows=remove_shadows)
    if cv2.countNonZero(binary) < 50:  # essentially blank
        return Deskew(angle_deg=0.0, confidence=0.0)

    # 2-level uint8 warpAffine pyramid avoids the 0-deg grid-lock spike of
    # forward-splatting coordinates with np.rint while keeping the coarse sweep
    # small and fast.
    coarse_bin = _coarse_binary(binary)
    coarse_scores: dict[float, float] = {}
    coarse = np.arange(-MAX_ANGLE, MAX_ANGLE + 1e-9, COARSE_STEP)
    for a in coarse:
        key = round(float(a), 4)
        if key not in coarse_scores:
            coarse_scores[key] = _profile_sharpness(_rotate(coarse_bin, key))
    best_coarse = _best_angle(coarse_scores)

    fine = np.arange(best_coarse - COARSE_STEP, best_coarse + COARSE_STEP + 1e-9, FINE_STEP)
    if coarse_bin is binary:
        scores = coarse_scores
        for a in fine:
            key = round(float(a), 4)
            if key not in scores:
                scores[key] = _profile_sharpness(_rotate(binary, key))
        best_a = _best_angle(scores)
    else:
        fine_scores: dict[float, float] = {}
        for a in fine:
            key = round(float(a), 4)
            if key not in fine_scores:
                fine_scores[key] = _profile_sharpness(_rotate(binary, key))
        best_a = _best_angle(fine_scores)

        # Keep confidence scale-consistent across pyramid levels by rescaling
        # fine scores onto the coarse scale at the shared anchor `best_coarse`.
        fine_anchor = fine_scores.get(best_coarse, 0.0)
        coarse_anchor = coarse_scores[best_coarse]
        if fine_anchor > 0.0 and coarse_anchor > 0.0:
            scale = coarse_anchor / fine_anchor
            scores = dict(coarse_scores)
            for k, v in fine_scores.items():
                scores[k] = v * scale
        else:
            scores = coarse_scores
            best_a = best_coarse

    values = np.fromiter(scores.values(), dtype=np.float64, count=len(scores))
    median = float(np.median(values))
    spread = median - float(values.min())
    # baseline-invariant peakiness: how far the best angle stands above the
    # bulk, scaled by the spread (a constant offset from a figure cancels out)
    confidence = (scores[best_a] - median) / spread if spread > 0 else 0.0
    # ScanTailor convention: positive angle = clockwise skew to correct.
    angle = 0.0 if best_a == 0.0 else round(float(best_a), 3)
    if has_print:
        angle = recheck_skew(binary, angle)
    return Deskew(angle_deg=angle, confidence=round(confidence, 3))


# Exception: the text lines decide. The projection scores the whole page, so
# anything straight and dark can set the angle: on a page with little text (a
# title page, a chapter title) a false peak from where single strokes fall on
# the pixel grid -- 2910『博物学の世紀』p9, two upright title columns, was
# turned -1.6 deg -- and on old books a figure printed askew, whose rules and
# frame outweigh the text even with a confident peak -- 『文部省学習指導書
# 第9巻』p259, text upright, figures at 2 deg, was turned -1.95 deg. A second,
# independent measure checks every page: the straight line through the
# centres of the characters of each text column (row). Where it is reliable
# and disagrees by more than CENTERLINE_OVERRIDE_DEG, its angle replaces the
# projection's; otherwise the projection's angle stands. Reviewed by eye on
# the archive: 0 deg instead of an unreliable angle broke pages whose angle
# was right (a 6.5 deg plate, figure pages); 0.5 deg instead of 0.7 changed
# pages judged right (2 of 16); and of 246 pages (67,252 surveyed) where the
# text lines disagreed, 243 were better turned to them. The other 3 were
# title pages, which the edge band, the size ratio and whole glyphs below
# fix; the last two apply to title type only, as on body text they pulled in
# ruby and split columns of mixed kana and kanji (13 of the 305 pages judged
# by eye went wrong when they applied to all type, 4 marginal ones now).
CENTERLINE_OVERRIDE_DEG = 0.7  # deg the centre line must disagree by to win
CENTERLINE_MIN_CHARS = 8       # characters on the fitted lines, in all
CENTERLINE_MIN_SPAN = 0.25     # the longest line spans this much of the page
CENTERLINE_MAX_SPREAD = 0.35   # deg; the lines must agree (unless only one)
CENTERLINE_EDGE_BAND = 0.03    # columns this close to the image edge are ignored
CENTERLINE_SIZE_RATIO = 1.5    # pieces joined into one line differ in size by less
CENTERLINE_GLYPH_GAP = 0.15    # of the character width: a gap inside one glyph
CENTERLINE_TITLE_SIZE = 0.05   # of the page width: title type, the size the two above need
PRINT_DARK_LEVEL = 120         # grey level of real print (show-through is lighter)
PRINT_MIN_FRACTION = 0.0003    # of the page inside a 6% border: less is a blank page


def _has_print(img_bgr: np.ndarray) -> bool:
    """Any truly dark ink inside the page? A blank page's show-through and
    paper grain binarise into rows of specks that the centre lines read as
    text (a blank verso of 『小学校理科の指導』 measured 3.5 deg); the
    faintest real print in the archive has 0.08% of such pixels."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return _has_print_gray(gray)


def _runs(mask: np.ndarray, gap: int = 1) -> list:
    if gap <= 1:
        m = np.asarray(mask, dtype=np.bool_).view(np.int8)
        if m.size == 0:
            return []
        edges = np.flatnonzero(np.diff(np.concatenate(([0], m, [0]))))
        if edges.size == 0:
            return []
        return [(int(s), int(e) - 1) for s, e in zip(edges[0::2].tolist(), edges[1::2].tolist())]
    xs = np.flatnonzero(mask)
    if xs.size == 0:
        return []
    splits = np.flatnonzero(np.diff(xs) > gap)
    starts = np.concatenate(([xs[0]], xs[splits + 1]))
    ends = np.concatenate((xs[splits], [xs[-1]]))
    return [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist())]


def _whole_characters(ink: np.ndarray, pts: list) -> list:
    """Widen each character of a column to its whole glyph. The column is
    found by joining strokes downwards only, so a glyph whose left part stands
    apart (the 亻 of 価, the first stroke of け) enters with its right part
    alone and its centre sits too far right: on the chapter title of
    『道徳の評価で大切なこと』 p7 that read 0.44 deg on an upright column.
    The character grows sideways across gaps narrower than
    CENTERLINE_GLYPH_GAP of the column's character width (the gaps inside a
    glyph), never across the wider gap to the next column or its ruby."""
    w = ink.shape[1]
    width = float(np.median([x1 - x0 for _, _, x0, x1 in pts]))
    gap = max(1, int(round(CENTERLINE_GLYPH_GAP * width)))
    out = []
    for a, c, x0, x1 in pts:
        lo = max(0, int(x0) - int(width)); hi = min(w, int(x1) + int(width) + 1)
        cols = ink[a:c + 1, lo:hi].any(axis=0)
        l, r = int(x0) - lo, int(x1) - lo
        while True:
            left = np.where(cols[max(0, l - gap - 1):l])[0]
            right = np.where(cols[r + 1:r + gap + 2])[0]
            if not len(left) and not len(right):
                break
            if len(left):
                l = max(0, l - gap - 1) + int(left.min())
            if len(right):
                r = r + 1 + int(right.max())
            if r - l > 1.6 * width:        # grew into something else: keep as found
                l, r = int(x0) - lo, int(x1) - lo
                break
        out.append([a, c, lo + l, lo + r])
    return out


def _column_pieces(ink: np.ndarray) -> list:
    """Vertical runs of characters, each as rows of (y, x centre, width).
    Characters are joined downwards only (a one-character-gap dilation), so
    neighbouring columns stay apart."""
    h, w = ink.shape
    k = max(3, int(h * 0.012))
    tall = cv2.dilate(ink.astype(np.uint8), np.ones((k, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(tall, connectivity=8)
    pieces = []
    for i in range(1, n):
        x, y, cw, ch, _ = st[i]
        if cw < 3 or cw > w * 0.08 or ch < 2 * cw:
            continue
        m = (lab[y:y + ch, x:x + cw] == i) & ink[y:y + ch, x:x + cw]
        pts = []
        for a, c in _runs(m.any(axis=1)):
            if c - a < 2:
                continue
            xx = np.where(m[a:c + 1].any(axis=0))[0]
            pts.append([y + a, y + c, x + xx.min(), x + xx.max()])
        if len(pts) >= 2 and np.median([q[3] - q[2] for q in pts]) >= CENTERLINE_TITLE_SIZE * w:
            pts = _whole_characters(ink, pts)
        # the scan's own edge (dust, the page border) lines up like a column
        # of tiny characters: a 4 px-wide one along the top edge of
        # 『文部省学習指導書 第1巻』 p18 measured 1.3 deg on an upright title page
        xc = x + cw / 2.0
        if xc < w * CENTERLINE_EDGE_BAND or xc > w * (1 - CENTERLINE_EDGE_BAND):
            continue
        if len(pts) >= 2:
            p = np.array([((a + c) / 2.0, (x0 + x1) / 2.0, float(x1 - x0)) for a, c, x0, x1 in pts])
            # punctuation and small kana sit off the column's centre
            p = p[p[:, 2] >= 0.6 * np.median(p[:, 2])]
            if len(p) >= 2:
                pieces.append(p)
    return pieces


def _robust_line(p: np.ndarray):
    for _ in range(3):
        s = np.polyfit(p[:, 0], p[:, 1], 1)
        r = p[:, 1] - np.polyval(s, p[:, 0])
        mad = np.median(np.abs(r)) * 1.4826 + 0.5
        keep = np.abs(r) <= 3 * mad
        if keep.all() or keep.sum() < 4:
            break
        p = p[keep]
    return np.polyfit(p[:, 0], p[:, 1], 1), p


def _column_lines(ink: np.ndarray) -> list:
    """(slope dx/dy, characters, span px) per text column. Pieces lying on one
    straight line (a title and its subtitle, a column broken by a gap) are
    joined first: two 5-character pieces measured apart missed by 0.6 deg on
    『人民は弱し官吏は強し』 where the joined column is right."""
    pieces = sorted(_column_pieces(ink), key=lambda p: -(p[-1, 0] - p[0, 0]))
    title_min = CENTERLINE_TITLE_SIZE * ink.shape[1]
    p_sizes = [float(np.median(p[:, 2])) for p in pieces]
    p_xmin = [float(p[:, 1].min()) for p in pieces]
    p_xmax = [float(p[:, 1].max()) for p in pieces]
    p_ymin = [float(p[:, 0].min()) for p in pieces]
    p_ymax = [float(p[:, 0].max()) for p in pieces]
    used = [False] * len(pieces)
    lines = []
    for i, cur in enumerate(pieces):
        if used[i]:
            continue
        used[i] = True
        grown = True
        while grown:
            grown = False
            if cur[-1, 0] - cur[0, 0] > 0:
                s = np.polyfit(cur[:, 0], cur[:, 1], 1)
            else:
                s = np.array([0.0, float(cur[:, 1].mean())])
            m, b = float(s[0]), float(s[1])
            size = float(np.median(cur[:, 2]))
            tol = 0.3 * size
            for j, q in enumerate(pieces):
                if used[j]:
                    continue
                # only characters of one size: centres of small and large type
                # set on a common baseline do not line up (『文部省 学習指導書』
                # on the title page of 第13巻 read 1.3 deg when joined)
                qs = p_sizes[j]
                if (max(qs, size) >= title_min
                        and max(qs, size) > CENTERLINE_SIZE_RATIO * min(qs, size)):
                    continue
                # Reject distant pieces before evaluating residuals/median.
                x_at_lo = m * p_ymin[j] + b
                x_at_hi = m * p_ymax[j] + b
                x_lo = x_at_lo if x_at_lo <= x_at_hi else x_at_hi
                x_hi = x_at_hi if x_at_lo <= x_at_hi else x_at_lo
                if p_xmax[j] < x_lo - tol or p_xmin[j] > x_hi + tol:
                    continue
                if float(np.median(np.abs(q[:, 1] - (m * q[:, 0] + b)))) <= tol:
                    used[j] = True; cur = np.vstack([cur, q]); grown = True
        cur = cur[cur[:, 0].argsort()]
        if len(cur) >= 4:
            s, kept = _robust_line(cur)
            lines.append((float(s[0]), len(kept), float(kept[-1, 0] - kept[0, 0])))
    return lines


def centerline_skew(binary: np.ndarray):
    """Correcting angle from the character centre lines, as
    (angle_deg, characters, lines, spread_deg, span_fraction), or None.
    Tried as tategaki columns and as yokogaki rows; the reading with more
    characters on its lines wins."""
    ink = binary > 0
    best = None
    for vertical in (True, False):
        img = ink if vertical else ink.T
        lines = _column_lines(img)
        if not lines:
            continue
        ang = np.degrees(np.arctan([ln[0] for ln in lines]))
        wt = np.array([max(ln[1] - 2, 1) * ln[2] ** 2 for ln in lines])
        order = np.argsort(ang)
        cum = np.cumsum(wt[order])
        med = float(ang[order][np.searchsorted(cum, cum[-1] / 2)])
        spread = float(np.sqrt(np.average((ang - med) ** 2, weights=wt)))
        chars = int(sum(ln[1] for ln in lines))
        span = max(ln[2] for ln in lines) / img.shape[0]
        # rotating by A moves a column's slope by +A; transposing mirrors it
        angle = -med if vertical else med
        cand = (angle, chars, len(lines), spread, span)
        if best is None or chars > best[1]:
            best = cand
    return best


def recheck_skew(binary: np.ndarray, angle: float) -> float:
    """The angle to apply: the projection's, unless the text lines say otherwise."""
    cl = centerline_skew(binary)
    if cl is None:
        return angle
    cl_angle, chars, lines, spread, span = cl
    reliable = (chars >= CENTERLINE_MIN_CHARS and span >= CENTERLINE_MIN_SPAN
                and (spread <= CENTERLINE_MAX_SPREAD or lines == 1))
    if not reliable or abs(cl_angle - angle) <= CENTERLINE_OVERRIDE_DEG:
        return angle
    return 0.0 if abs(cl_angle) < NEGLIGIBLE_ANGLE else round(cl_angle, 2)


def is_confident(deskew: Deskew) -> bool:
    # A page left effectively upright needs no review even when its projection
    # peak is dull: dense yokogaki text legitimately scores low confidence while
    # being perfectly straight, so flagging it is a false positive. Only a
    # non-negligible applied rotation with low confidence is worth a human look.
    if abs(deskew.angle_deg) < NEGLIGIBLE_ANGLE:
        return True
    return deskew.confidence >= GOOD_CONFIDENCE


# Document-level deskew review flagging. The per-page `confidence` is not
# comparable across books -- its scale swings wildly (measured on tmp0613:
# per-book mean 6.5..19.9, std up to 33, max 310), so a fixed threshold means
# something different on every book and both over-flags (dense straight pages)
# and under-flags (it flagged 0 pages on img20260427_0010 despite that book
# having genuine deskew failures). The robust signal is the APPLIED ANGLE
# relative to the book's own distribution: a page whose correction angle is
# both large in absolute terms AND a statistical outlier from the book centre
# is the one likely mis-deskewed. (Per-book angle is tight: std 0.15-0.29deg.)
SKEW_REVIEW_MIN_ABS = 0.5   # below this an applied angle is visually negligible
SKEW_OUTLIER_K = 2.0        # ... flag only beyond this many robust sigma, and
SKEW_SIGMA_FLOOR = 0.10     # ... with a sigma floor (MAD collapses to 0 on a
#                             book that is mostly perfectly straight)
SKEW_MIN_PAGES = 8          # too few pages for a distribution -> per-page rule


def flag_skew_outliers(deskews: "list[Deskew]") -> "list[bool]":
    """Document-level: True for each page whose deskew should go to review.
    A page is flagged when its applied angle is both >= SKEW_REVIEW_MIN_ABS
    and an outlier (> K robust-sigma) from the book's median angle. Falls back
    to the per-page is_confident rule when there are too few pages to form a
    distribution."""
    if len(deskews) < SKEW_MIN_PAGES:
        return [not is_confident(d) for d in deskews]
    ang = np.array([d.angle_deg for d in deskews], dtype=np.float64)
    m = float(np.median(ang))
    sigma = max(float(np.median(np.abs(ang - m))) * 1.4826, SKEW_SIGMA_FLOOR)
    return [
        (abs(a - m) > SKEW_OUTLIER_K * sigma) and (abs(a) >= SKEW_REVIEW_MIN_ABS)
        for a in ang
    ]

"""Duplex sheet-pair utilities (A: pairing, B: translation, C: skew, D: blank insertion).

Follows the base-then-exception principle: standard per-page processing runs
first; these routines only intervene on pages that fail a duplex-pair check.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Callable, Collection, Optional

import cv2
import numpy as np

from .model import Box, Deskew, Flag, PageParams, RegionKind

TRUSTED_FOLIO_SOURCES = frozenset({"folio", "inverted_folio", "folio_roman"})
ARABIC_FOLIO_SOURCES = frozenset({"folio", "inverted_folio"})
MIN_DUPLEX_PAIRS = 10
MIN_DUPLEX_CORR_X = -0.5
SKEW_PAIR_DIFF_DEG = 0.5
SKEW_INDEP_MIN_DIFF_DEG = 0.3
SKEW_INDEP_MAX_RESIDUAL_DEG = 0.6


@dataclass
class DuplexPairing:
    """Book-level duplex sheet pairing determined from folio parity and shift correlation."""

    known: bool
    parity: int  # 0: sheets are (2k, 2k+1); 1: shifted (2k+1, 2k+2)
    status: str  # "通常" | "ずれ" | "不明"
    pair_count: int
    corr_x: float
    med: Optional[dict[int, tuple[float, float]]]
    trusted: list[bool]
    n_pages: int
    logical_indices: Optional[list[int]] = None

    def partner_of(self, index: int) -> Optional[int]:
        """Return the partner page index on the same physical sheet, or None."""
        if self.logical_indices is not None:
            slot = self.logical_indices[index]
            partner = slot + 1 if slot % 2 == self.parity else slot - 1
            j = bisect_left(self.logical_indices, partner)
            if j < self.n_pages and self.logical_indices[j] == partner:
                return j
            return None
        j = index + 1 if (index % 2 == self.parity) else index - 1
        return j if 0 <= j < self.n_pages else None


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _crop_center_offset_mm(p: PageParams) -> Optional[tuple[float, float]]:
    m = p.margin
    if not (m and m.crop and m.page_w and m.page_h):
        return None
    dpi = p.dpi if p.dpi and p.dpi > 0 else 300.0
    mm = 25.4 / dpi
    return (
        ((m.crop.x0 + m.crop.x1) / 2.0 - m.page_w / 2.0) * mm,
        ((m.crop.y0 + m.crop.y1) / 2.0 - m.page_h / 2.0) * mm,
    )


def _is_trusted_folio(p: PageParams) -> bool:
    m = p.margin
    return bool(
        m and m.crop and m.page_w and m.page_h and not p.blank
        # A tinted (full-sheet ground) page is cropped as the whole sheet,
        # not by its type area, so its offset is no reference for its partner.
        and not getattr(m, "tinted", False)
        and p.page_number is not None
        and p.page_number_source in TRUSTED_FOLIO_SOURCES
        and m.nombre_box is not None
        and m.nombre_source != "geom"
    )


def determine_duplex_pairing(
    pages: list[PageParams],
    min_pairs: int = MIN_DUPLEX_PAIRS,
    min_corr_x: float = MIN_DUPLEX_CORR_X,
    logical_indices: Optional[list[int]] = None,
) -> DuplexPairing:
    """Part A: determine physical sheet pairing for a book.

    Uses Arabic folio parity vs page_index to detect normal (2k, 2k+1) vs
    shifted (2k+1, 2k+2) pairing, then verifies that trusted pairs show
    mirrored horizontal crop-center residuals (Spearman corr <= min_corr_x).
    """
    n = len(pages)
    slots = logical_indices if logical_indices is not None else list(range(n))
    positions = {slot: i for i, slot in enumerate(slots)}
    trusted = [_is_trusted_folio(p) for p in pages]

    c_norm = 0
    c_shift = 0
    for i, p in enumerate(pages):
        if p.blank or p.page_number is None or p.page_number_source not in ARABIC_FOLIO_SOURCES:
            continue
        if (p.page_number + slots[i]) % 2 == 1:
            c_norm += 1
        else:
            c_shift += 1
    parity = 0 if c_norm >= c_shift else 1

    offsets = [_crop_center_offset_mm(p) for p in pages]
    med: dict[int, tuple[float, float]] = {}
    for par in (0, 1):
        pts = [offsets[i] for i in range(n) if trusted[i] and slots[i] % 2 == par and offsets[i] is not None]
        if len(pts) < 5:
            return DuplexPairing(
                known=False, parity=parity, status="不明",
                pair_count=0, corr_x=0.0, med=None, trusted=trusted, n_pages=n,
            )
        med[par] = (
            float(np.median([pt[0] for pt in pts])),
            float(np.median([pt[1] for pt in pts])),
        )

    pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for i in range(n):
        slot = slots[i]
        j = positions.get(slot + 1 if slot % 2 == parity else slot - 1)
        if j is not None and i < j and trusted[i] and trusted[j]:
            oi, oj = offsets[i], offsets[j]
            if oi is not None and oj is not None:
                ri = (oi[0] - med[slots[i] % 2][0], oi[1] - med[slots[i] % 2][1])
                rj = (oj[0] - med[slots[j] % 2][0], oj[1] - med[slots[j] % 2][1])
                pairs.append((ri, rj))

    if len(pairs) < min_pairs:
        return DuplexPairing(
            known=False, parity=parity, status="不明",
            pair_count=len(pairs), corr_x=0.0, med=med, trusted=trusted, n_pages=n,
        )

    ax = np.array([q[0][0] for q in pairs], dtype=np.float64)
    bx = np.array([q[1][0] for q in pairs], dtype=np.float64)
    corr_x = _spearman(ax, bx)
    if corr_x > min_corr_x:
        return DuplexPairing(
            known=False, parity=parity, status="不明",
            pair_count=len(pairs), corr_x=corr_x, med=med, trusted=trusted, n_pages=n,
        )

    return DuplexPairing(
        known=True,
        parity=parity,
        status="通常" if parity == 0 else "ずれ",
        pair_count=len(pairs),
        corr_x=corr_x,
        med=med,
        trusted=trusted,
        n_pages=n,
        logical_indices=logical_indices,
    )


def apply_duplex_translation_exceptions(
    pages: list[PageParams],
    pairing: Optional[DuplexPairing] = None,
    *,
    skip_ids: Collection[int] = (),
) -> dict:
    """Part B: 3-stage translation exception for body pages with unreliable folio.

    Stages:
      1. Copy partner's residual (negate X, keep Y) around same-parity median.
      2. If that clips interior OCR text, fall back to same-parity median.
      3. If that also clips, revert to base crop (uncorrected) and record warning.

    Pages already placed from a folio-derived body position are skipped.
    """
    from .geometry.margin import _clips_interior_ocr_text, folio_not_found

    if pairing is None:
        pairing = determine_duplex_pairing(pages)
    result = {"applied": False, "partner": [], "median": [], "uncorrected": []}
    if not pairing.known or pairing.med is None:
        return result

    slots = pairing.logical_indices if pairing.logical_indices is not None else range(len(pages))
    folio_indices = [i for i, p in enumerate(pages) if p.page_number is not None]
    if not folio_indices:
        return result
    lo, hi = min(folio_indices), max(folio_indices)
    result["applied"] = True

    trusted_cws = [
        pages[k].margin.content.width
        for k in range(len(pages))
        if pairing.trusted[k] and pages[k].margin and pages[k].margin.content
    ]
    trusted_chs = [
        pages[k].margin.content.height
        for k in range(len(pages))
        if pairing.trusted[k] and pages[k].margin and pages[k].margin.content
    ]
    med_cw = float(np.median(trusted_cws)) if trusted_cws else 0.0
    med_ch = float(np.median(trusted_chs)) if trusted_chs else 0.0
    is_spread = any(getattr(q.source, "spread_side", None) for q in pages if not q.blank)
    m_lim = 16.0 if is_spread else 10.0

    for i in range(lo, hi + 1):
        p = pages[i]
        m = p.margin
        if id(p) in skip_ids:
            continue
        if p.blank or not (m and m.crop and m.page_w and m.page_h):
            continue
        if m.fill or getattr(m, "tinted", False) or Flag.CONTENT_SCALED_DOWN in p.flags:
            continue
        if getattr(m, "bg_tint_frac", 0.0) >= 0.45:
            continue
        if not folio_not_found(p):
            continue
        j = pairing.partner_of(i)
        if j is None or not pairing.trusted[j] or folio_not_found(pages[j]):
            continue
        oj = _crop_center_offset_mm(pages[j])
        if oj is None:
            continue

        dpi = p.dpi if p.dpi and p.dpi > 0 else 300.0
        px_per_mm = dpi / 25.4
        cw, ch = m.crop.width, m.crop.height
        base_crop = Box(m.crop.x0, m.crop.y0, m.crop.x1, m.crop.y1)

        rj_x = oj[0] - pairing.med[slots[j] % 2][0]
        rj_y = oj[1] - pairing.med[slots[j] % 2][1]
        ox_p = float(np.clip(pairing.med[slots[i] % 2][0] - rj_x, -m_lim, m_lim))
        oy_p = float(np.clip(pairing.med[slots[i] % 2][1] + rj_y, -m_lim, m_lim))
        x0 = m.page_w / 2.0 + ox_p * px_per_mm - cw / 2.0
        y0 = m.page_h / 2.0 + oy_p * px_per_mm - ch / 2.0
        cand_partner = Box(x0, y0, x0 + cw, y0 + ch)

        # Skip non-body layout pages (chapter title / plate pages with small
        # off-type-area content where Pass 1 placed them independently).
        if (
            med_cw > 0 and med_ch > 0 and m.content is not None
            and m.content.width < 0.35 * med_cw
            and m.content.height < 0.75 * med_ch
            and sum(1 for r in (p.regions or []) if r.ocr_text) <= 5
            and max(abs(cand_partner.x0 - base_crop.x0), abs(cand_partner.y0 - base_crop.y0)) > 20.0 * px_per_mm
        ):
            continue
        if not _clips_interior_ocr_text(p, cand_partner, dpi):
            m.crop = cand_partner
            result["partner"].append(i)
            continue

        ox_m = float(np.clip(pairing.med[slots[i] % 2][0], -m_lim, m_lim))
        oy_m = float(np.clip(pairing.med[slots[i] % 2][1], -m_lim, m_lim))
        x0_m = m.page_w / 2.0 + ox_m * px_per_mm - cw / 2.0
        y0_m = m.page_h / 2.0 + oy_m * px_per_mm - ch / 2.0
        cand_median = Box(x0_m, y0_m, x0_m + cw, y0_m + ch)
        if not _clips_interior_ocr_text(p, cand_median, dpi):
            m.crop = cand_median
            result["median"].append(i)
            continue

        m.crop = base_crop
        result["uncorrected"].append(i)
        if Flag.MARGIN_INCONSISTENT not in p.flags:
            p.flags.append(Flag.MARGIN_INCONSISTENT)

    return result


def _binary_without_streaks(img_bgr: np.ndarray, rotate: int = 0, *,
                            remove_shadows: bool = True) -> tuple[np.ndarray, list]:
    """Binarize for deskew scoring and zero out detected scanner streaks."""
    from .geometry.deskew import _binary
    from .streak import page_streaks

    b = _binary(img_bgr, remove_shadows=remove_shadows)
    bh, bw = b.shape
    ih, iw = img_bgr.shape[:2]
    scale = bw / max(1, iw)
    streaks = page_streaks(img_bgr, rotate)
    if streaks:
        axis = 1 if int(rotate or 0) % 180 else 0
        for pos_frac, width_px in streaks:
            pad = max(2, int(np.ceil(width_px * scale / 2.0)) + 2)
            if axis == 0:
                cx = int(round(pos_frac * bw))
                b[:, max(0, cx - pad):min(bw, cx + pad + 1)] = 0.0
            else:
                cy = int(round(pos_frac * bh))
                b[max(0, cy - pad):min(bh, cy + pad + 1), :] = 0.0
    return b, streaks


def score_skew_pair(
    img_a: np.ndarray,
    rot_a: int,
    ang_a: float,
    img_b: np.ndarray,
    rot_b: int,
    ang_b: float,
) -> tuple[float, float, tuple[float, float], tuple[float, float]]:
    """Score (ang_a, -ang_a) vs (-ang_b, ang_b) with scanner streaks removed."""
    from .geometry.deskew import _profile_sharpness, _rotate

    ba, _ = _binary_without_streaks(img_a, rot_a)
    bb, _ = _binary_without_streaks(img_b, rot_b)
    sa_1 = _profile_sharpness(_rotate(ba, ang_a))
    sa_2 = _profile_sharpness(_rotate(ba, -ang_b))
    sb_1 = _profile_sharpness(_rotate(bb, -ang_a))
    sb_2 = _profile_sharpness(_rotate(bb, ang_b))

    na_1 = sa_1 / max(sa_1, sa_2, 1e-9)
    na_2 = sa_2 / max(sa_1, sa_2, 1e-9)
    nb_1 = sb_1 / max(sb_1, sb_2, 1e-9)
    nb_2 = sb_2 / max(sb_1, sb_2, 1e-9)
    return (na_1 + nb_1, na_2 + nb_2, (sa_1, sa_2), (sb_1, sb_2))


def _rotate_box(box: Box, delta_deg: float, cx: float, cy: float) -> Box:
    """Rotate an axis-aligned Box by delta_deg (OpenCV CCW) around (cx, cy)."""
    M = cv2.getRotationMatrix2D((cx, cy), delta_deg, 1.0)
    pts = np.array([
        [box.x0, box.y0, 1.0],
        [box.x1, box.y0, 1.0],
        [box.x0, box.y1, 1.0],
        [box.x1, box.y1, 1.0],
    ], dtype=np.float64)
    rot = pts @ M.T
    return Box(
        float(rot[:, 0].min()),
        float(rot[:, 1].min()),
        float(rot[:, 0].max()),
        float(rot[:, 1].max()),
    )


def rotate_page_geometry(p: PageParams, delta_deg: float, w: int, h: int) -> None:
    """Transform stored regions and margin boxes when deskew angle changes by delta_deg."""
    if abs(delta_deg) < 1e-4:
        return
    cx, cy = w / 2.0, h / 2.0
    for r in p.regions or []:
        r.box = _rotate_box(r.box, delta_deg, cx, cy)
    if p.margin:
        if p.margin.nombre_box is not None:
            p.margin.nombre_box = _rotate_box(p.margin.nombre_box, delta_deg, cx, cy)
        if p.margin.glyph_box is not None:
            p.margin.glyph_box = _rotate_box(p.margin.glyph_box, delta_deg, cx, cy)


def _fit_line_angle_robust(xs: np.ndarray, ys: np.ndarray, vertical: bool) -> Optional[float]:
    """Fit a Huber line to boundary points and return residual skew angle in degrees."""
    if len(xs) < 6:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    vx, vy, _, _ = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
    vx, vy = float(vx[0]), float(vy[0])
    if vertical:
        if vy < 0:
            vx, vy = -vx, -vy
        ang = float(np.degrees(np.arctan2(-vx, vy)))
    else:
        if vx < 0:
            vx, vy = -vx, -vy
        ang = float(np.degrees(np.arctan2(vy, vx)))
    return ang if abs(ang) <= 12.0 else None


def measure_residual_skew_independent(
    img_bgr: np.ndarray,
    angle_deg: float,
    rotate: int = 0,
    *, remove_shadows: bool = True,
    _binary: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Measure residual skew (deg) after rotating by ``angle_deg``, independent of projection sharpness.

    Combines boundary line fits of smeared text columns (tategaki) and rows (yokogaki)
    with Hough line segments on thin ruled lines/borders (after masking out thick
    solid/photo regions and scanner streaks). Returns ``None`` if too few lines exist.
    """
    from .geometry.deskew import _rotate

    if _binary is not None:
        b = _binary
    else:
        b, _ = _binary_without_streaks(img_bgr, rotate, remove_shadows=remove_shadows)
    if float(b.sum()) < 150.0:
        return None

    b_rot = _rotate(b, angle_deg)
    bh, bw = b_rot.shape
    u8 = (b_rot > 0).astype(np.uint8) * 255

    # 1. Ruled lines / borders via HoughLinesP on thin components (masking out thick photo/solid blobs)
    thick = cv2.erode(u8, np.ones((9, 9), np.uint8))
    thick_mask = cv2.dilate(thick, np.ones((17, 17), np.uint8))
    thin_u8 = cv2.bitwise_and(u8, cv2.bitwise_not(thick_mask))
    min_len = max(120, int(min(bh, bw) * 0.14))
    lines = cv2.HoughLinesP(
        thin_u8, 1, np.pi / 1800.0, threshold=90, minLineLength=min_len, maxLineGap=3
    )
    hough_angs: list[float] = []
    hough_weights: list[float] = []
    if lines is not None:
        # OpenCV 4 returns (N, 1, 4); OpenCV 5 returns (N, 4).
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = float(x2 - x1), float(y2 - y1)
            length = float(np.hypot(dx, dy))
            if length < min_len:
                continue
            if abs(dx) >= abs(dy):
                if dx < 0:
                    dx, dy = -dx, -dy
                ang = float(np.degrees(np.arctan2(dy, dx)))
            else:
                if dy < 0:
                    dx, dy = -dx, -dy
                ang = float(np.degrees(np.arctan2(-dx, dy)))
            if abs(ang) <= 10.0:
                hough_angs.append(ang)
                hough_weights.append(length)

    # 2. Text column (tategaki) and row (yokogaki) boundary fits
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(u8)
    cw_arr = stats[:, cv2.CC_STAT_WIDTH]
    ch_arr = stats[:, cv2.CC_STAT_HEIGHT]
    area_arr = stats[:, cv2.CC_STAT_AREA]
    valid = (
        (area_arr >= 6)
        & (cw_arr <= bw * 0.25)
        & (ch_arr <= bh * 0.25)
        & ((cw_arr >= 2) | (ch_arr >= 2))
    )
    valid[0] = False
    char_count = int(valid.sum())
    keep_lut = np.zeros(n_lbl, dtype=np.uint8)
    keep_lut[valid] = 255
    clean = keep_lut[labels]

    col_angs: list[float] = []
    col_weights: list[float] = []
    row_angs: list[float] = []
    row_weights: list[float] = []
    if char_count >= 10:
        k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 25))
        v_smear = cv2.dilate(clean, k_v)
        nv, lv, sv, _ = cv2.connectedComponentsWithStats(v_smear)
        min_col_h = max(120, int(bh * 0.10))
        for k in range(1, nv):
            cw, ch = sv[k, cv2.CC_STAT_WIDTH], sv[k, cv2.CC_STAT_HEIGHT]
            if ch < min_col_h or cw > 90 or cw < 5:
                continue
            x0, y0 = sv[k, cv2.CC_STAT_LEFT], sv[k, cv2.CC_STAT_TOP]
            sub = np.where(lv[y0:y0 + ch, x0:x0 + cw] == k, clean[y0:y0 + ch, x0:x0 + cw], 0)
            lx, ly, rx, ry = [], [], [], []
            for yy in range(0, ch, 8):
                band = sub[yy:min(ch, yy + 8), :]
                xs_on = np.flatnonzero(band.any(axis=0))
                if xs_on.size > 0:
                    ymid = float(yy + band.shape[0] / 2.0)
                    lx.append(float(xs_on[0]))
                    ly.append(ymid)
                    rx.append(float(xs_on[-1]))
                    ry.append(ymid)
            a_l = _fit_line_angle_robust(np.array(lx), np.array(ly), vertical=True)
            a_r = _fit_line_angle_robust(np.array(rx), np.array(ry), vertical=True)
            if a_l is not None and a_r is not None and abs(a_l - a_r) <= 2.2:
                col_angs.append((a_l + a_r) / 2.0)
                col_weights.append(float(ch))

        k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        h_smear = cv2.dilate(clean, k_h)
        nh, lh, sh, _ = cv2.connectedComponentsWithStats(h_smear)
        min_row_w = max(120, int(bw * 0.10))
        for k in range(1, nh):
            cw, ch = sh[k, cv2.CC_STAT_WIDTH], sh[k, cv2.CC_STAT_HEIGHT]
            if cw < min_row_w or ch > 90 or ch < 5:
                continue
            x0, y0 = sh[k, cv2.CC_STAT_LEFT], sh[k, cv2.CC_STAT_TOP]
            sub = np.where(lh[y0:y0 + ch, x0:x0 + cw] == k, clean[y0:y0 + ch, x0:x0 + cw], 0)
            tx, ty, bx, by = [], [], [], []
            for xx in range(0, cw, 8):
                band = sub[:, xx:min(cw, xx + 8)]
                ys_on = np.flatnonzero(band.any(axis=1))
                if ys_on.size > 0:
                    xmid = float(xx + band.shape[1] / 2.0)
                    tx.append(xmid)
                    ty.append(float(ys_on[0]))
                    bx.append(xmid)
                    by.append(float(ys_on[-1]))
            a_t = _fit_line_angle_robust(np.array(tx), np.array(ty), vertical=False)
            a_b = _fit_line_angle_robust(np.array(bx), np.array(by), vertical=False)
            if a_t is not None and a_b is not None and abs(a_t - a_b) <= 2.2:
                row_angs.append((a_t + a_b) / 2.0)
                row_weights.append(float(cw))

    all_angs: list[float] = []
    all_weights: list[float] = []
    col_len = sum(col_weights)
    row_len = sum(row_weights)
    if col_angs and col_len >= row_len * 0.8:
        all_angs.extend(col_angs)
        all_weights.extend(col_weights)
    elif row_angs and row_len > col_len * 0.8:
        all_angs.extend(row_angs)
        all_weights.extend(row_weights)

    if len(hough_angs) >= 2:
        if len(hough_angs) > 80:
            top_idx = np.argsort(hough_weights)[-80:]
            hough_angs = [hough_angs[idx] for idx in top_idx]
            hough_weights = [hough_weights[idx] for idx in top_idx]
        all_angs.extend(hough_angs)
        all_weights.extend([w * 1.2 for w in hough_weights])

    strong_single = len(all_angs) == 1 and all_weights[0] >= 180.0
    if len(all_angs) < 2 and not strong_single:
        return None

    order = np.argsort(all_angs)
    s_ang = np.array(all_angs)[order]
    s_w = np.array(all_weights)[order]
    cdf = np.cumsum(s_w) / s_w.sum()
    return round(float(s_ang[np.searchsorted(cdf, 0.5)]), 3)


def apply_duplex_skew_exceptions(
    pages: list[PageParams],
    pairing: DuplexPairing,
    load_image_fn: Callable[[int], Optional[np.ndarray]],
    threshold_deg: float = SKEW_PAIR_DIFF_DEG,
    min_diff_deg: float = SKEW_INDEP_MIN_DIFF_DEG,
    max_residual_deg: float = SKEW_INDEP_MAX_RESIDUAL_DEG,
    *, remove_shadows: bool = True,
) -> list[dict]:
    """Part C: evaluate discrepant pairs (|theta_a + theta_b| > threshold_deg) using
    the independent residual skew metric.

    Each page is updated independently only when both its current angle and the
    partner-mirrored angle are measurable, the partner-mirrored angle reduces
    |residual| by at least ``min_diff_deg``, and the resulting |residual| is
    within ``max_residual_deg``.
    """
    if not pairing.known:
        return []
    changes: list[dict] = []
    shadow_options = {} if remove_shadows else {"remove_shadows": False}
    n = len(pages)
    for i in range(n):
        j = pairing.partner_of(i)
        if j is None or i >= j:
            continue
        pa, pb = pages[i], pages[j]
        if pa.blank or pb.blank:
            continue
        ang_a = pa.deskew.angle_deg if pa.deskew else 0.0
        ang_b = pb.deskew.angle_deg if pb.deskew else 0.0
        if abs(ang_a + ang_b) <= threshold_deg:
            continue

        img_a = load_image_fn(pa.source.page_index)
        img_b = load_image_fn(pb.source.page_index)
        rot_a = pa.source.rotate if pa.source else 0
        rot_b = pb.source.rotate if pb.source else 0

        for p, partner_p, img, rot, old_ang, cand_ang in (
            (pa, pb, img_a, rot_a, ang_a, -ang_b),
            (pb, pa, img_b, rot_b, ang_b, -ang_a),
        ):
            if img is None:
                continue  # a partial run may have only the stored partner angle
            b, _ = _binary_without_streaks(img, rot, **shadow_options)
            res_curr = measure_residual_skew_independent(
                img, old_ang, rot, **shadow_options, _binary=b,
            )
            if res_curr is None:
                continue
            # Small-angle additivity: rotating CCW by delta shifts measured
            # residual angle by -delta. Skip the second rotation when the
            # estimate clearly cannot beat old_ang (with conservative margin).
            res_cand_est = res_curr - (cand_ang - old_ang)
            est_diff = abs(res_curr) - abs(res_cand_est)
            tol = 0.6
            if est_diff < min_diff_deg - tol or abs(res_cand_est) > max_residual_deg + tol:
                continue
            res_cand = measure_residual_skew_independent(
                img, cand_ang, rot, **shadow_options, _binary=b,
            )
            if res_cand is None:
                continue
            diff = abs(res_curr) - abs(res_cand)
            if diff >= min_diff_deg and abs(res_cand) <= max_residual_deg:
                new_ang = cand_ang
                if abs(new_ang - old_ang) > 1e-3:
                    h, w = img.shape[:2]
                    conf = p.deskew.confidence if p.deskew else 0.0
                    p.deskew = Deskew(angle_deg=round(float(new_ang), 3), confidence=conf)
                    rotate_page_geometry(p, new_ang - old_ang, w, h)
                    changes.append({
                        "page_index": p.source.page_index,
                        "partner_index": partner_p.source.page_index,
                        "old_angle": old_ang,
                        "new_angle": round(float(new_ang), 3),
                        "res_curr": res_curr,
                        "res_cand": res_cand,
                        "res_diff": round(float(diff), 3),
                    })
    return changes


def _legacy_blank_insertions(
    pages: list[PageParams],
    pairing: DuplexPairing,
) -> dict:
    """Part D: detect unambiguous blank-skip insertion position for shifted books.

    Condition (a): pairing.known and pairing.parity == 1 (odd folios on shifted side).
    Condition (b): unique transition index s in [1, first_folio_idx] (s odd) where
    pairing switches from (2k, 2k+1) to (2k+1, 2k+2). Only inserts when unique.
    """
    if not pairing.known or pairing.parity != 1:
        return {"insert_before": [], "reason": "not_shifted", "candidates": []}

    folio_indices = [i for i, p in enumerate(pages) if p.page_number is not None]
    if not folio_indices:
        return {"insert_before": [], "reason": "no_folios", "candidates": []}
    first_fn = min(folio_indices)
    candidates = list(range(1, first_fn + 1, 2))
    if len(candidates) == 1:
        return {
            "insert_before": candidates,
            "reason": "unique_before_first_folio",
            "candidates": candidates,
        }
    return {
        "insert_before": [],
        "reason": "ambiguous_interval",
        "candidates": candidates,
    }


def _sheet_content(p: PageParams) -> Optional[np.ndarray]:
    m = p.margin
    if p.blank or not (m and m.content and m.page_w and m.page_h) or m.tinted:
        return None
    c = m.content
    return np.array([c.x0 / m.page_w, c.x1 / m.page_w, c.y1 / m.page_h])


def _folio_geometry(pages: list[PageParams]) -> Optional[np.ndarray]:
    """Learn the two scan-space folio locations from independently read folios."""
    refs = [[], []]
    for p in pages:
        if not _is_trusted_folio(p):
            continue
        m = p.margin
        b = m.nombre_box
        refs[p.page_number % 2].append(
            (b.x0 / m.page_w, b.y0 / m.page_h, b.x1 / m.page_w, b.y1 / m.page_h)
        )
    if min(map(len, refs)) < 6:
        return None
    grid = np.array([np.median(group, axis=0) for group in refs])
    x = (grid[:, 0] + grid[:, 2]) / 2
    if abs(x[0] - x[1]) < 0.40 or abs(grid[0, 1] - grid[1, 1]) > 0.02:
        return None
    return grid


def _scan_folio_box(
    image: np.ndarray, p: PageParams, grid, side: int, *, expected_digits: Optional[int] = None,
) -> Optional[Box]:
    """Locate digit-sized ink at a known folio location without recognizing text."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = grid[side] * np.array([w, h, w, h])
    dh = y1 - y0
    pad_x = min(w * 0.018, dh)
    pad_y = dh * 0.9
    left, top = max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y))
    right, bottom = min(w, int(x1 + pad_x)), min(h, int(y1 + pad_y))
    roi_w, roi_h = right - left, bottom - top
    if roi_w <= 0 or roi_h <= 0:
        return None
    angle = p.deskew.angle_deg
    if abs(angle) > 1e-3:
        # Inverse-map the 4 ROI corners into source coords and warp only that patch.
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        inv_mat = cv2.invertAffineTransform(mat)
        corners = np.array([
            [left, top, 1.0],
            [right, top, 1.0],
            [left, bottom, 1.0],
            [right, bottom, 1.0],
        ], dtype=np.float64)
        src_pts = corners @ inv_mat.T
        sx0 = max(0, int(np.floor(src_pts[:, 0].min())) - 2)
        sy0 = max(0, int(np.floor(src_pts[:, 1].min())) - 2)
        sx1 = min(w, int(np.ceil(src_pts[:, 0].max())) + 3)
        sy1 = min(h, int(np.ceil(src_pts[:, 1].max())) + 3)
        if sx1 <= sx0 or sy1 <= sy0:
            return None
        patch = image[sy0:sy1, sx0:sx1]
        patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        patch_mat = mat.copy()
        patch_mat[0, 2] = mat[0, 0] * sx0 + mat[0, 1] * sy0 + mat[0, 2] - left
        patch_mat[1, 2] = mat[1, 0] * sx0 + mat[1, 1] * sy0 + mat[1, 2] - top
        roi = cv2.warpAffine(patch_gray, patch_mat, (roi_w, roi_h), borderValue=255)
    else:
        patch = image[top:bottom, left:right]
        roi = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    if not roi.size or roi.min() >= 145:
        return None
    _, mask = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    glyphs = [
        (x, y, x + bw, y + bh)
        for x, y, bw, bh, area in stats[1:]
        if 0 < x < x + bw < roi.shape[1] and 0 < y < y + bh < roi.shape[0]
        and dh * 0.55 <= bh <= dh * 1.45 and 0.18 * bh <= bw <= 1.15 * bh
        and area >= bw * bh * 0.16
    ]
    if not glyphs:
        return None
    y = min(glyphs, key=lambda g: abs(top + (g[1] + g[3]) / 2 - (y0 + y1) / 2))[1]
    glyphs = [g for g in glyphs if abs(g[1] - y) <= dh * 0.22]
    if expected_digits is not None and len(glyphs) != expected_digits:
        return None
    return Box(
        float(left + min(g[0] for g in glyphs)), float(top + min(g[1] for g in glyphs)),
        float(left + max(g[2] for g in glyphs)), float(top + max(g[3] for g in glyphs)),
    )


def align_illustrated_folios(
    pages: list[PageParams], load_image: Callable[[int], Optional[np.ndarray]],
) -> list[int]:
    """Align a read folio with missing geometry on a page dominated by a plate.

    Run after normal alignment. Use the local numbered run for the scan and
    output positions, and keep the recovered box out of the reference pool.
    """
    from .geometry.margin import folio_not_found

    refs = {
        p.source.page_index: p for p in pages
        if _is_trusted_folio(p) and p.page_number_source in ARABIC_FOLIO_SOURCES
        and not folio_not_found(p) and not p.margin.fill and Flag.CONTENT_SCALED_DOWN not in p.flags
    }
    changed = []
    for p in pages:
        m = p.margin
        if (p.blank or p.page_number_source not in ARABIC_FOLIO_SOURCES or not p.page_number
                or not (m and m.crop and m.content and m.page_w and m.page_h)
                or m.nombre_box is not None or m.nombre_source == "manual" or m.tinted or m.fill
                or Flag.CONTENT_SCALED_DOWN in p.flags):
            continue
        c = m.content
        if not any(
            r.kind in (RegionKind.PHOTO, RegionKind.FIGURE)
            and max(0, min(c.x1, r.box.x1) - max(c.x0, r.box.x0))
            * max(0, min(c.y1, r.box.y1) - max(c.y0, r.box.y0)) > c.width * c.height / 2
            for r in p.regions
        ):
            continue
        idx = p.source.page_index
        offset = p.page_number - idx
        local = {
            k: q for k in range(idx - 16, idx + 17)
            if (q := refs.get(k)) is not None and q.page_number - k == offset
        }
        if idx - 1 not in local or idx + 1 not in local:
            continue
        grid = _folio_geometry(list(local.values()))
        if grid is None:
            continue
        side = p.page_number % 2
        left = grid[side, 0] < 0.5
        targets = []
        for q in local.values():
            if q.page_number % 2 == side:
                b, crop = q.margin.nombre_box, q.margin.crop
                edge = b.x0 - crop.x0 if left else crop.x1 - b.x1
                targets.append((edge / crop.width, ((b.y0 + b.y1) / 2 - crop.y0) / crop.height))
        target = np.median(targets, axis=0)
        # Require the output grid to agree locally, even when the scan
        # positions vary. Half a percent is about 0.6 mm on a 120 mm page.
        if np.count_nonzero(np.all(np.abs(np.asarray(targets) - target) <= 0.005, axis=1)) < 6:
            continue
        image = load_image(idx)
        if image is None:
            continue
        b = _scan_folio_box(image, p, grid, side, expected_digits=len(str(p.page_number)))
        if b is None or any(
            b.x0 < r.box.x1 and r.box.x0 < b.x1 and b.y0 < r.box.y1 and r.box.y0 < b.y1
            for r in p.regions
        ):
            continue

        crop = m.crop
        tx, ty = map(float, target)
        x = b.x0 - tx * crop.width if left else b.x1 - (1 - tx) * crop.width
        y = (b.y0 + b.y1) / 2 - ty * crop.height
        shift = max(abs(x - crop.x0), abs(y - crop.y0))
        dpi = p.dpi or 300.0
        if shift > 12 * dpi / 25.4:
            continue
        candidate = Box(x, y, x + crop.width, y + crop.height)
        protected = [c, b, *(r.box for r in p.regions)]
        if m.edge_folio_box is not None:
            protected.append(m.edge_folio_box)
        if any(
            box.x0 < candidate.x0 or box.y0 < candidate.y0
            or box.x1 > candidate.x1 or box.y1 > candidate.y1
            for box in protected
        ):
            continue
        protect_folio = m.edge_folio_box is None and (
            b.x0 < c.x0 - 0.5 or b.y0 < c.y0 - 0.5 or b.x1 > c.x1 + 0.5 or b.y1 > c.y1 + 0.5
        )
        if protect_folio:
            m.edge_folio_box = b
        if shift > 0.5 or protect_folio:
            m.crop = candidate
            changed.append(idx)
    return changed


def _scan_content_sides(pages, grid) -> tuple[list, set[int]]:
    """Recognize mirrored type areas plus matching single-column chapter dividers."""
    shapes = [_sheet_content(p) for p in pages]
    refs = [[e for p, e in zip(pages, shapes) if e is not None
             and _is_trusted_folio(p) and p.page_number % 2 == side] for side in (0, 1)]
    if min(map(len, refs)) < 6:
        return [], set()
    med = np.array([np.median(group, axis=0) for group in refs])
    delta = med[1] - med[0]
    if (
        min(abs(delta[:2])) < 0.025 or delta[0] * delta[1] <= 0
        or abs(delta[2]) > 0.025 or not np.all(med[:, 0] < 0.28)
        or not np.all(med[:, 1] > 0.72)
    ):
        return [], set()

    sides = [None] * len(pages)
    dividers = set()
    for i, (p, shape) in enumerate(zip(pages, shapes)):
        if _is_trusted_folio(p):
            sides[i] = p.page_number % 2
        elif shape is not None:
            dist = np.max(abs(med - shape), axis=1)
            side = int(np.argmin(dist))
            if dist[side] < 0.026 and dist[1 - side] - dist[side] > 0.018:
                sides[i] = side
            elif (
                grid[1, 0] < 0.30 and len(p.regions) == 1 and p.regions[0].ocr_text
                and 0.14 < shape[0] < 0.30 and shape[1] - shape[0] < 0.065
                and 0.30 < shape[2] < 0.55
                and 0.10 < p.margin.content.y0 / p.margin.page_h < 0.25
            ):
                dividers.add(i)
    return sides, dividers


def _alternates(sides, start: int, step: int, length: int = 3) -> bool:
    indices = range(start, start + step * length, step)
    return all(0 <= i < len(sides) and sides[i] is not None
               and sides[i] == (sides[start] + abs(i - start)) % 2 for i in indices)


def _parity_breaks(pages: list[PageParams]) -> list[int]:
    """Scans whose other side of the leaf before them is missing.

    A leaf's front is odd and its back even, so two consecutive read folios
    of one parity -- "v" then "1" where front matter ends on a front, or
    227 then 229 -- lost the side between them. Each folio must agree with
    its own neighbour (the last read folio of the book needs only the one
    before it) so that a single misread cannot place a blank.
    """
    def namespace(p: PageParams) -> str:
        source = p.page_number_source or ""
        return "arabic" if source in ARABIC_FOLIO_SOURCES else source

    trusted = {i for i, p in enumerate(pages) if _is_trusted_folio(p)}

    def agrees(i: int, step: int) -> bool:
        j = i + step
        return (j in trusted and namespace(pages[j]) == namespace(pages[i])
                and pages[j].page_number - pages[i].page_number == step)

    last = max(trusted, default=-1)
    breaks = []
    for i in sorted(trusted):
        if i - 1 not in trusted:
            continue
        before, page = pages[i - 1], pages[i]
        if (page.page_number - before.page_number) % 2:
            continue
        if namespace(page) == namespace(before) and page.page_number != before.page_number + 2:
            continue
        if agrees(i - 1, -1) and (agrees(i, 1) or i == last):
            breaks.append(i)
    return breaks


# One missing side flips the parity of every later scan. A flip must be paid
# for by more folios than a single misread (cost 1 each) can explain.
PHASE_FLIP_COST = 2.5
# The first scan is the front of a leaf (an odd side); one flip outweighs it
# only if no folio supports it.
PHASE_FRONT_WEIGHT = PHASE_FLIP_COST + 1.0
# Where the numbering itself shows one page missing between two neighbouring
# folios (or another detector located a gap), a flip there is cheap.
PHASE_GAP_FLIP_COST = 0.5
MIN_PHASE_FOLIOS = 4


def _phase_insertions(pages: list[PageParams], hints: dict) -> Optional[list[int]]:
    """Blank insertions that leave the fewest read folios on the wrong side.

    Fronts are odd: a page in output slot s (0 = the first scan) printed n
    needs n - s odd. Each inserted blank shifts every later slot by one, so
    the insertions are the flips of a two-state sequence over the read
    folios, chosen by dynamic programming to minimise contradicted folios
    plus PHASE_FLIP_COST per blank. Within the scans between the last folio
    before a flip and the first after it, the blank goes where it is an even
    (back) side -- the blank verso before a chapter opening -- unless another
    detector already located the gap there. None when too few folios are read.
    """
    trusted = [i for i, p in enumerate(pages) if _is_trusted_folio(p)]
    if len(trusted) < MIN_PHASE_FOLIOS:
        return None
    # (scan index, printed number or None, wanted flip state, weight)
    obs = [] if trusted[0] == 0 else [(0, None, 0, PHASE_FRONT_WEIGHT)]
    obs += [(i, pages[i].page_number, (pages[i].page_number - i + 1) % 2, 1.0) for i in trusted]

    inf = float("inf")
    # state 1 at the first observation means a blank before the first scan
    cost = [(0.0 if obs[0][2] == s else obs[0][3]) + PHASE_FLIP_COST * s for s in (0, 1)]
    back = []

    def flip_cost(ia: int, na, ib: int, nb) -> float:
        one_missing = (na is not None and nb is not None
                       and pages[ia].page_number_source == pages[ib].page_number_source
                       and nb - na == ib - ia + 1)
        if one_missing or any(ia < k <= ib for k in hints):
            return PHASE_GAP_FLIP_COST
        return PHASE_FLIP_COST

    for (ia, na, _, _), (ib, nb, want, weight) in zip(obs, obs[1:]):
        flip = flip_cost(ia, na, ib, nb)
        step, choice = [inf, inf], [0, 0]
        for s in (0, 1):
            for prev in (0, 1):
                c = cost[prev] + (flip if prev != s else 0.0)
                if c < step[s]:
                    step[s], choice[s] = c, prev
            step[s] += 0.0 if want == s else weight
        back.append(choice)
        cost = step
    state = 0 if cost[0] <= cost[1] else 1
    states = [state]
    for choice in reversed(back):
        state = choice[state]
        states.append(state)
    states.reverse()

    inserts = []
    if states[0] == 1:
        inserts.append(0)
    for (a, n_a, _, _), (b, _, _, _), s_a, s_b in zip(obs, obs[1:], states, states[1:]):
        if s_a == s_b:
            continue
        span = range(a + 1, b + 1)
        hinted = [k for k in span if k in hints]
        if hinted:
            inserts.append(hinted[0])
            continue
        start = 1 if n_a is None else n_a  # the first scan is an odd side
        even = [k for k in span if (start + k - a) % 2 == 0]
        inserts.append(even[0] if even else b)
    return inserts


def detect_blank_insertions(
    pages: list[PageParams], pairing: DuplexPairing,
    load_image: Optional[Callable[[int], np.ndarray]] = None,
) -> dict:
    """Find single missing sides using corroborated folio runs or scan geometry.

    Return source indices for the renderer. Geometry-only candidates need
    alternating runs on both sides. An unread page at the boundary needs
    a visible folio on exactly one side or the recurring chapter-divider layout.
    """
    legacy = _legacy_blank_insertions(pages, pairing)
    if pages and any(p.source.page_index != i for i, p in enumerate(pages)):
        return {"insert_before": [], "reason": "noncontiguous_scan", "candidates": []}
    found = {}
    arabic = [i for i, p in enumerate(pages)
             if _is_trusted_folio(p) and p.page_number_source in ARABIC_FOLIO_SOURCES]
    offsets = {i: pages[i].page_number - i for i in arabic}
    for i in arabic:
        if (
            i - 1 in offsets and offsets[i] == offsets[i - 1] + 1
            and offsets.get(i - 2) == offsets.get(i - 3) == offsets[i - 1]
            and offsets.get(i + 1) == offsets.get(i + 2) == offsets[i]
        ):
            found[i] = "folio_sequence"
    for i in _parity_breaks(pages):
        found.setdefault(i, "folio_parity")

    grid = _folio_geometry(pages) if pairing.known else None
    sides, dividers = _scan_content_sides(pages, grid) if grid is not None else ([], set())
    # Learn where a divider sits from intact runs whose folios bracket it.
    # A title's placement alone is insufficient evidence for an omitted side.
    divider_refs = [
        _sheet_content(pages[i])[0] for i in dividers
        if i - 1 in offsets and offsets.get(i + 1) == offsets[i - 1]
        and sides[i - 1] == sides[i + 1] == 0
    ]
    if divider_refs:
        divider_x = float(np.median(divider_refs))
        for i in sorted(dividers):
            if abs(_sheet_content(pages[i])[0] - divider_x) > 0.025:
                continue
            if _alternates(sides, i - 1, -1) and _alternates(sides, i + 1, 1):
                sides[i] = 1
                if sides[i - 1] == 1 and sides[i + 1] == 0:
                    found[i] = "chapter_divider"

    if load_image is not None:
        for i in range(1, len(sides) - 1):
            if sides[i] is not None or pages[i].blank or _sheet_content(pages[i]) is None:
                continue
            if sides[i - 1] is None or sides[i + 1] is None or sides[i - 1] == sides[i + 1]:
                continue
            if not (_alternates(sides, i - 1, -1) and _alternates(sides, i + 1, 1, 4)):
                continue
            p = pages[i]
            img = load_image(p.source.page_index)
            matches = [side for side in (0, 1) if _scan_folio_box(img, p, grid, side)]
            if len(matches) == 1:
                sides[i] = matches[0]

    for i in range(1, len(sides)):
        if (
            sides[i - 1] is not None and sides[i - 1] == sides[i]
            and _alternates(sides, i - 1, -1, 4) and _alternates(sides, i, 1, 4)
        ):
            found.setdefault(i, "mirrored_type_area")

    # A pair of trusted Arabic folios bounds how many scans can be missing.
    # Remove ambiguous geometry guesses within the entire contradictory interval.
    for a, b in zip(arabic, arabic[1:]):
        guesses = [i for i in found if a < i <= b]
        if guesses and len(guesses) != offsets[b] - offsets[a]:
            for i in guesses:
                del found[i]

    phase = _phase_insertions(pages, found)
    if phase is not None:
        return {"insert_before": phase, "reason": "folio_phase", "candidates": phase,
                "gaps": {i: found.get(i, "folio_phase") for i in phase}}

    if not found:
        return legacy

    # Interior gaps can account for a shifted book on their own. Preserve the
    # established front insertion only when the first observed phase needs it.
    first = next((i for i, p in enumerate(pages) if _is_trusted_folio(p)), None)
    front = legacy["insert_before"] if first is None or (
        pages[first].page_number + first
    ) % 2 == 0 else []
    indices = sorted(set(front) | found.keys())
    return {"insert_before": indices, "reason": "supported_gaps", "candidates": indices,
            "gaps": found}


def logical_page_indices(pages: list[PageParams], insert_before: list[int]) -> list[int]:
    """Map each scan to its output slot while retaining its source index."""
    boundaries = sorted(set(insert_before))
    return [p.source.page_index + bisect_right(boundaries, p.source.page_index) for p in pages]

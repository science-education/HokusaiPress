"""Automatic tone restoration for diagram regions degraded by binarization.

Compares the pre-binarization rendered image (``out_bgr``) against the
actual composited output (bilevel + photo overlays + vector fills + tint
zones) in the exact same output coordinate frame, detects continuous-tone
diagram components lost to black crush or whiteout, groups related parts
using OCR body-line boundaries and paper whitespace, and produces an alpha
mask for single-pass grayscale/color overlay compositing.

Thresholds and grouping rules are derived from the validated ``release``
prototype (``hp-diagram-trial/audit-20261127/auto.py`` and
``auto_group.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np


# Analysis runs at ~144 dpi equivalent so thresholds are invariant to target_dpi.
_ANALYSIS_DPI: float = 144.0

# --- Candidate detection thresholds (prototype release mode) ---
_INTERIOR_Y0: float = 0.035
_INTERIOR_Y1: float = 0.965
_INTERIOR_X0: float = 0.045
_INTERIOR_X1: float = 0.955
_PAPER_PERCENTILE: float = 94.0

_MID_MIN_LOCAL: float = 45.0
_MID_PAPER_MARGIN: float = 11.0
_MID_MAX_STD: float = 16.0

_LOSS_WHITE_MARGIN: float = 8.0
_LOSS_WHITE_DELTA: float = 15.0
_LOSS_BLACK_MAX: float = 42.0
_LOSS_BLACK_DELTA: float = 26.0

_CORE_PAPER_MARGIN: float = 13.0
_OFFWHITE_SCAN_MIN: float = 195.0
_OFFWHITE_SCAN_MAX: float = 250.0
_OFFWHITE_PAPER_MARGIN: float = 40.0
_OFFWHITE_YELLOW_RB_MIN: float = 10.0
_OFFWHITE_PAPER_MASK_MIN: int = 175
_WHITE_FILL_MIN: int = 253

_MIN_AREA_PX: int = 120
_MIN_AREA_FRAC: float = 0.00014
_MIN_SIDE_PX: int = 5
_TINY_W_FRAC: float = 0.046
_TINY_H_FRAC: float = 0.041
_FULLPAGE_W_FRAC: float = 0.91
_FULLPAGE_H_FRAC: float = 0.84
_BORDER_X0_FRAC: float = 0.02
_BORDER_Y0_FRAC: float = 0.027
_BORDER_X1_FRAC: float = 0.98
_BORDER_Y1_FRAC: float = 0.976

_MIN_CHANGED_PX: int = 64
_MIN_CHANGED_FRAC: float = 0.000055
_MIN_STABLE_PX: int = 105
_MIN_STABLE_AREA_FRAC: float = 0.23
_LONG_LOSS_FRAC: float = 0.10
_MIN_CHANGED_STABLE_FRAC: float = 0.17

_MIN_SUPPORT_PX: int = 45
_MIN_SUPPORT_AREA_FRAC: float = 0.10
_MIN_LONG_SIDE_FRAC: float = 0.068

# Release shape filters (reject vertical text columns, long rules, body rows)
_TALL_ASPECT_RATIO: float = 6.0
_TALL_MAX_W_FRAC: float = 0.057
_WIDE_ASPECT_RATIO: float = 8.0
_WIDE_MAX_H_FRAC: float = 0.017
_RELEASE_TALL_ASPECT: float = 2.75
_RELEASE_TALL_MAX_W_FRAC: float = 0.038
_BODY_ROW_ASPECT: float = 6.0
_BODY_ROW_MAX_H_FRAC: float = 0.032
_BODY_ROW_OVERLAP_FRAC: float = 0.28

_SILHOUETTE_AREA_MULT: int = 5
_SILHOUETTE_PAGE_FRAC: float = 0.085
_SILHOUETTE_BBOX_FRAC: float = 0.20
_HOLLOW_FRAME_AREA_FRAC: float = 0.65

_NO_BODY_MIN_W_FRAC: float = 0.32
_NO_BODY_MIN_H_FRAC: float = 0.28
_NO_BODY_SOLID_AREA_FRAC: float = 0.0012
_NO_BODY_SOLID_MIN_AREA: int = 1000
_NO_BODY_SOLID_MIN_CHANGED: int = 300
_NO_BODY_SOLID_STABLE_FRAC: float = 0.35

_FULLPAGE_SOLID_MAX_AREA_FRAC: float = 0.65
_FULLPAGE_SOLID_MIN_CHANGED: int = 5000
_SOLID_STABLE_FRAC: float = 0.40
_SOLID_MIN_STABLE_PX: int = 250
_SOLID_SUPPORT_FRAC: float = 0.13
_SOLID_MIN_SUPPORT_PX: int = 180
_SOLID_CHANGED_STABLE_FRAC: float = 0.30

_SMALL_LABEL_AREA_FRAC: float = 0.0008
_SMALL_LABEL_MIN_AREA: int = 900
_SMALL_LABEL_MIN_SIDE_FRAC: float = 0.025
_SMALL_LABEL_CHANGED_STABLE_FRAC: float = 0.50

_THIN_WIDE_MAX_H_FRAC: float = 0.008
_THICK_WIDE_SUPPORT_FRAC: float = 0.15
_THICK_WIDE_MIN_SUPPORT_PX: int = 200

_FILLED_BANNER_STABLE_FRAC: float = 0.45
_FILLED_BANNER_SUPPORT_FRAC: float = 0.25
_FILLED_BANNER_CHANGED_STABLE_FRAC: float = 0.70

# --- OCR body-line detection thresholds (auto_group.py) ---
_BODY_MIN_CHARS: int = 15
_BODY_VERT_MIN_H_FRAC: float = 0.22
_BODY_HORIZ_MIN_W_FRAC: float = 0.25
_BODY_LINE_ASPECT: float = 7.0
_BODY_CORR_GAP_MIN: float = 0.005
_BODY_CORR_GAP_MAX: float = 0.045
_BODY_CORR_OVERLAP_FRAC: float = 0.68

# --- Diagram grouping thresholds (auto_group.py) ---
_GROUP_REACH_X_FRAC: float = 0.125
_GROUP_REACH_Y_FRAC: float = 0.10
_GROUP_MIN_W_FRAC: float = 0.26
_GROUP_MIN_H_FRAC: float = 0.085
_GROUP_MAX_AREA_FRAC: float = 0.44
_GROUP_MAX_SINGLE_FRAC: float = 0.83
_GROW_PAD_X_FRAC: float = 0.065
_GROW_PAD_Y_FRAC: float = 0.195
_GROW_CLAMP_X0_FRAC: float = 0.022
_GROW_CLAMP_X1_FRAC: float = 0.978
_GROW_CLAMP_Y0_FRAC: float = 0.03
_GROW_CLAMP_Y1_FRAC: float = 0.966
_GROW_MAX_EXPANDED_FRAC: float = 0.40
_GROW_BODY_OVERLAP_FRAC: float = 0.30
_INK_PAPER_MARGIN: float = 16.0
_INK_DENSITY_FRAC: float = 0.009
_SAFE_ROW_FRAC: float = 0.028
_CUT_ROW_MAX_FRAC: float = 0.055

# --- Color saturation detection within restored regions ---
_COLOR_MIN_AB_DIST: float = 10.0
_COLOR_MIN_RGB_SPAN: int = 18
_COLOR_MIN_FRAC: float = 0.03
_COLOR_MIN_SAMPLE_PX: int = 1000


@dataclass
class ToneRestoreResult:
    """Result of automatic tone-restoration analysis for one page."""

    alpha_mask: np.ndarray | None = None  # float32 (H, W) in [0, 1], or None
    zones: list[tuple[int, int, int, int]] = field(default_factory=list)
    expanded_regions: list[tuple[int, int, int, int]] = field(default_factory=list)
    loss_before: int = 0
    loss_after: int = 0
    adopted: bool = False
    reason: str = "no_candidates"
    is_color: bool = False


def has_significant_color(bgr: np.ndarray, mask: np.ndarray | None = None) -> bool:
    """Return True if the masked region of ``bgr`` has significant color saturation."""
    if bgr.ndim != 3 or bgr.shape[2] < 3:
        return False
    if mask is not None:
        row_any = np.flatnonzero(mask.any(axis=1))
        if row_any.size == 0:
            return False
        col_any = np.flatnonzero(mask.any(axis=0))
        r0, r1 = int(row_any[0]), int(row_any[-1]) + 1
        c0, c1 = int(col_any[0]), int(col_any[-1]) + 1
        bgr_sub = bgr[r0:r1, c0:c1]
        mask_sub = mask[r0:r1, c0:c1]
        n_px = bgr_sub.shape[0] * bgr_sub.shape[1]
        if n_px > 200_000:
            step = max(2, int(np.ceil(np.sqrt(n_px / 200_000))))
            bgr_ds = bgr_sub[::step, ::step]
            mask_ds = mask_sub[::step, ::step]
            if np.any(mask_ds):
                pts = bgr_ds[mask_ds]
            else:
                pts = bgr_sub[mask_sub]
        else:
            pts = bgr_sub[mask_sub]
    else:
        n_px = bgr.shape[0] * bgr.shape[1]
        if n_px > 200_000:
            step = max(2, int(np.ceil(np.sqrt(n_px / 200_000))))
            pts = bgr[::step, ::step].reshape(-1, bgr.shape[2])
        else:
            pts = bgr.reshape(-1, bgr.shape[2])
    if pts.shape[0] > 200_000:
        step = max(1, pts.shape[0] // 200_000)
        pts = pts[::step]
    pts_bgr = pts[:, :3]
    span = pts_bgr.max(axis=1).astype(np.int32) - pts_bgr.min(axis=1).astype(np.int32)
    if int(span.max()) < _COLOR_MIN_RGB_SPAN:
        return False
    lab = cv2.cvtColor(pts_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    ab_dist = np.hypot(lab[:, 1] - 128.0, lab[:, 2] - 128.0)
    colored = (ab_dist >= _COLOR_MIN_AB_DIST) & (span >= _COLOR_MIN_RGB_SPAN)
    return float(colored.mean()) >= _COLOR_MIN_FRAC or int(colored.sum()) >= _COLOR_MIN_SAMPLE_PX


def _build_photo_mask(shape: tuple[int, int], photo_boxes: list[tuple] | None) -> np.ndarray | None:
    """Build a boolean mask of valid photo overlay boxes in output pixel coordinates."""
    if not photo_boxes:
        return None
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    has_any = False
    for box in photo_boxes:
        x0, y0, x1, y1 = box[:4]
        x0i, y0i = max(0, int(x0)), max(0, int(y0))
        x1i, y1i = min(w, int(x1)), min(h, int(y1))
        if x1i - x0i < 4 or y1i - y0i < 4:
            continue
        mask[y0i:y1i, x0i:x1i] = True
        has_any = True
    return mask if has_any else None


def _ellipse(radius: int) -> np.ndarray:
    side = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))


def _box_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    u = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    v = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return u * v


def extract_body_lines(
    lines: list[dict],
    scale_x: float,
    scale_y: float,
    width: int,
    height: int,
) -> list[tuple[tuple[int, int, int, int], bool]]:
    """Identify corroborated horizontal/vertical body-text lines in analysis space."""
    if not lines:
        return []
    candidates: list[tuple[tuple[float, float, float, float], bool]] = []
    for ln in lines:
        text = (ln.get("text") or "").strip()
        if len(text) < _BODY_MIN_CHARS:
            continue
        bx0, by0, bx1, by1 = ln["box"]
        rect = (bx0 * scale_x, by0 * scale_y, bx1 * scale_x, by1 * scale_y)
        w = rect[2] - rect[0]
        h = rect[3] - rect[1]
        if w <= 0 or h <= 0:
            continue
        vertical = ln.get("direction") == "v" or h > w
        if (vertical and h > _BODY_VERT_MIN_H_FRAC * height and h > _BODY_LINE_ASPECT * w) or (
            not vertical and w > _BODY_HORIZ_MIN_W_FRAC * width and w > _BODY_LINE_ASPECT * h
        ):
            candidates.append((rect, vertical))

    def _corroborated(box: tuple[float, float, float, float], vertical: bool) -> bool:
        along = (1, 3) if vertical else (0, 2)
        across = 0 if vertical else 1
        dim = width if vertical else height
        u, v = along
        for other, same_dir in candidates:
            if vertical != same_dir:
                continue
            gap = abs(box[across] - other[across])
            ov = min(box[v], other[v]) - max(box[u], other[u])
            required = _BODY_CORR_OVERLAP_FRAC * min(box[v] - box[u], other[v] - other[u])
            if _BODY_CORR_GAP_MIN * dim < gap < _BODY_CORR_GAP_MAX * dim and ov > required:
                return True
        return False

    return [(tuple(int(round(c)) for c in b), v) for b, v in candidates if _corroborated(b, v)]


def _build_photo_mask_small(
    full_shape: tuple[int, int],
    small_shape: tuple[int, int],
    photo_boxes: list[tuple] | None,
) -> np.ndarray | None:
    """Build a boolean mask of valid photo overlay boxes directly in analysis space."""
    if not photo_boxes:
        return None
    fh, fw = full_shape
    sh, sw = small_shape
    sx = sw / float(fw)
    sy = sh / float(fh)
    mask = np.zeros((sh, sw), dtype=bool)
    has_any = False
    for box in photo_boxes:
        x0, y0, x1, y1 = box[:4]
        x0f, y0f = max(0, int(x0)), max(0, int(y0))
        x1f, y1f = min(fw, int(x1)), min(fh, int(y1))
        if x1f - x0f < 4 or y1f - y0f < 4:
            continue
        if sw == fw and sh == fh:
            x0s, y0s, x1s, y1s = x0f, y0f, x1f, y1f
        else:
            x0s = max(0, min(sw, int(round(x0f * sx))))
            y0s = max(0, min(sh, int(round(y0f * sy))))
            x1s = max(0, min(sw, int(round(x1f * sx))))
            y1s = max(0, min(sh, int(round(y1f * sy))))
        if x1s > x0s and y1s > y0s:
            mask[y0s:y1s, x0s:x1s] = True
            has_any = True
    return mask if has_any else None


def _find_tone_candidates(
    original_gray: np.ndarray,
    current_gray: np.ndarray,
    body: list[tuple[tuple[int, int, int, int], bool]],
    original_bgr: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    list[tuple[int, int, int, int, int, int, int, int]],
    np.ndarray,
    tuple[np.ndarray, np.ndarray],
]:
    """Detect connected diagram components where continuous tone was lost."""
    height, width = original_gray.shape
    page_area = height * width
    interior = np.s_[
        int(_INTERIOR_Y0 * height):int(_INTERIOR_Y1 * height),
        int(_INTERIOR_X0 * width):int(_INTERIOR_X1 * width),
    ]
    interior_px = (
        original_gray[interior]
        if interior[0].stop > interior[0].start and interior[1].stop > interior[1].start
        else original_gray
    )
    paper = float(np.percentile(interior_px, _PAPER_PERCENTILE))
    # Margin normalization fills outer margins with pure white (255). On yellowed
    # or off-white paper, this pulls the 94th percentile to 255 so the content-box
    # paper looks like a midtone fill. Measure the actual scanned paper level
    # excluding white-fill pixels; white-paper books (>= 246) take the exact
    # original path unchanged.
    scan_px = interior_px[interior_px < _WHITE_FILL_MIN]
    is_offwhite_paper = False
    if scan_px.size >= max(500, int(0.005 * interior_px.size)):
        scan_paper = float(np.percentile(scan_px, _PAPER_PERCENTILE))
        if _OFFWHITE_SCAN_MIN <= scan_paper < _OFFWHITE_SCAN_MAX:
            if original_bgr is not None and original_bgr.ndim == 3 and original_bgr.shape[2] >= 3:
                int_bgr = (
                    original_bgr[interior]
                    if interior[0].stop > interior[0].start and interior[1].stop > interior[1].start
                    else original_bgr
                )
                paper_mask = (interior_px >= _OFFWHITE_PAPER_MASK_MIN) & (interior_px < _WHITE_FILL_MIN)
                if int(paper_mask.sum()) >= 500:
                    pts = int_bgr[paper_mask]
                    rb_diff = float(np.median(pts[:, 2].astype(np.float32) - pts[:, 0].astype(np.float32)))
                    gb_diff = float(np.median(pts[:, 1].astype(np.float32) - pts[:, 0].astype(np.float32)))
                    if rb_diff >= _OFFWHITE_YELLOW_RB_MIN or (
                        paper < 246.0 and gb_diff >= _OFFWHITE_YELLOW_RB_MIN
                    ):
                        is_offwhite_paper = True
                        paper = min(paper, scan_paper)
            else:
                is_offwhite_paper = True
                paper = min(paper, scan_paper)

    mid_margin = _OFFWHITE_PAPER_MARGIN if is_offwhite_paper else _MID_PAPER_MARGIN
    core_margin = _OFFWHITE_PAPER_MARGIN if is_offwhite_paper else _CORE_PAPER_MARGIN

    source = original_gray.astype(np.float32)
    local = cv2.boxFilter(source, -1, (5, 5))
    std = np.sqrt(np.maximum(0.0, cv2.boxFilter(source * source, -1, (5, 5)) - local * local))
    final = cv2.boxFilter(current_gray.astype(np.float32), -1, (3, 3))

    mid = (local >= _MID_MIN_LOCAL) & (local <= paper - mid_margin) & (std <= _MID_MAX_STD)
    loss = mid & (
        ((final >= paper - _LOSS_WHITE_MARGIN) & (final - local >= _LOSS_WHITE_DELTA))
        | ((final <= _LOSS_BLACK_MAX) & (local - final >= _LOSS_BLACK_DELTA))
    )

    core = cv2.GaussianBlur(source, (3, 3), 0.65) < (paper - core_margin)
    core8 = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(1))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core8)

    chosen = np.zeros(original_gray.shape, np.uint8)
    rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    skipped_adjacent: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    min_dim = min(width, height)

    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if area < max(_MIN_AREA_PX, page_area * _MIN_AREA_FRAC) or min(w, h) < _MIN_SIDE_PX:
            continue

        is_tiny = w < width * _TINY_W_FRAC and h < height * _TINY_H_FRAC
        is_fullpage = w >= _FULLPAGE_W_FRAC * width and h >= _FULLPAGE_H_FRAC * height
        at_border = (
            x < _BORDER_X0_FRAC * width
            or y < _BORDER_Y0_FRAC * height
            or x + w > _BORDER_X1_FRAC * width
            or y + h > _BORDER_Y1_FRAC * height
        )

        patch = np.s_[y:y + h, x:x + w]
        label = labels[patch] == i
        core_loss = loss[patch] & label
        core_mid = mid[patch] & label
        changed = int(core_loss.sum())
        stable = int(core_mid.sum())
        if changed < max(_MIN_CHANGED_PX, page_area * _MIN_CHANGED_FRAC):
            continue

        strips = max(int(core_loss.sum(axis=0).max()), int(core_loss.sum(axis=1).max()))
        long_loss = strips >= min_dim * _LONG_LOSS_FRAC
        adj_ok = (
            not is_fullpage
            and not at_border
            and area >= max(_SMALL_LABEL_MIN_AREA, page_area * _SMALL_LABEL_AREA_FRAC)
            and min(w, h) >= min_dim * _SMALL_LABEL_MIN_SIDE_FRAC
            and changed >= stable * _SMALL_LABEL_CHANGED_STABLE_FRAC
            and not (h > _RELEASE_TALL_ASPECT * w and w < width * _RELEASE_TALL_MAX_W_FRAC)
            and not (w > _WIDE_ASPECT_RATIO * h and h < height * _WIDE_MAX_H_FRAC)
        )
        if stable < max(_MIN_STABLE_PX, _MIN_STABLE_AREA_FRAC * area):
            if adj_ok:
                skipped_adjacent.append((i, x, y, w, h, area, stable, changed, strips))
            continue

        if changed < stable * _MIN_CHANGED_STABLE_FRAC and not long_loss:
            continue

        solid_core = cv2.erode(core_mid.astype(np.uint8), _ellipse(2))
        support = int(solid_core.sum())
        long_side = max(w / width, h / height)
        if support < max(_MIN_SUPPORT_PX, _MIN_SUPPORT_AREA_FRAC * area):
            if adj_ok:
                skipped_adjacent.append((i, x, y, w, h, area, stable, changed, strips))
            continue

        # Strong uniform midtone fill (distinguishes solid banners/labels/frames from scan edges & thin lines).
        is_solid_tone = (
            stable >= max(_SOLID_MIN_STABLE_PX, _SOLID_STABLE_FRAC * area)
            and support >= max(_SOLID_MIN_SUPPORT_PX, _SOLID_SUPPORT_FRAC * area)
            and (changed >= stable * _SOLID_CHANGED_STABLE_FRAC or long_loss)
        )

        if is_fullpage and not (
            is_solid_tone and area < _FULLPAGE_SOLID_MAX_AREA_FRAC * page_area and changed >= _FULLPAGE_SOLID_MIN_CHANGED
        ):
            continue
        if at_border and (is_offwhite_paper or not is_solid_tone):
            continue

        is_solid_small_label = (
            is_solid_tone
            and area >= max(_SMALL_LABEL_MIN_AREA, page_area * _SMALL_LABEL_AREA_FRAC)
            and min(w, h) >= min_dim * _SMALL_LABEL_MIN_SIDE_FRAC
            and changed >= stable * _SMALL_LABEL_CHANGED_STABLE_FRAC
        )
        if (is_tiny or long_side < _MIN_LONG_SIDE_FRAC) and not is_solid_small_label:
            continue

        bbox = (x, y, x + w, y + h)
        if h > _TALL_ASPECT_RATIO * w and w < width * _TALL_MAX_W_FRAC:
            continue
        if w > _WIDE_ASPECT_RATIO * h and h < height * _WIDE_MAX_H_FRAC:
            # Reject thin horizontal rules; keep thick solid decorative bars.
            if h < height * _THIN_WIDE_MAX_H_FRAC or support < max(_THICK_WIDE_MIN_SUPPORT_PX, _THICK_WIDE_SUPPORT_FRAC * area):
                continue
        if h > _RELEASE_TALL_ASPECT * w and w < width * _RELEASE_TALL_MAX_W_FRAC:
            continue
        if w > _BODY_ROW_ASPECT * h and h < height * _BODY_ROW_MAX_H_FRAC:
            is_filled_banner = (
                stable >= _FILLED_BANNER_STABLE_FRAC * area
                and support >= _FILLED_BANNER_SUPPORT_FRAC * area
                and changed >= _FILLED_BANNER_CHANGED_STABLE_FRAC * stable
            )
            if not is_filled_banner and any(
                not vertical and _box_overlap_area(bbox, b) > _BODY_ROW_OVERLAP_FRAC * w * h for b, vertical in body
            ):
                continue

        contours, _ = cv2.findContours(label.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        silhouette = cv2.drawContours(np.zeros(label.shape, np.uint8), contours, -1, 1, cv2.FILLED)
        sil_area = int(silhouette.sum())
        if (
            sil_area > max(area * _SILHOUETTE_AREA_MULT, page_area * _SILHOUETTE_PAGE_FRAC)
            or area < _HOLLOW_FRAME_AREA_FRAC * sil_area
        ) and (w * h > page_area * _SILHOUETTE_BBOX_FRAC):
            silhouette = label.astype(np.uint8)

        if is_offwhite_paper:
            # On yellowed paper, dense small text (e.g. footnote columns) can blur
            # into a connected component whose filled silhouette is mostly bare
            # paper.  Reject candidates whose median brightness stays close to paper.
            sil_vals = original_gray[patch][silhouette > 0]
            if sil_vals.size > 0 and float(np.median(sil_vals)) >= paper - 26.0:
                continue

        chosen[patch] |= silhouette
        rows.append((x, y, w, h, area, stable, changed, strips))

    # Recover adjacent label boxes in the same horizontal row (e.g. "第" "2" "章") whose
    # knockout text reduced 5x5 eroded support below the standalone threshold.
    if skipped_adjacent and rows:
        max_gap = max(8, round(0.025 * width))
        added = True
        while added:
            added = False
            remaining: list[tuple[int, int, int, int, int, int, int, int, int]] = []
            for item in skipped_adjacent:
                i, x, y, w, h, area, stable, changed, strips = item
                near = False
                for rx, ry, rw, rh, *_ in rows:
                    h_gap = max(x - (rx + rw), rx - (x + w), 0)
                    v_ov = min(y + h, ry + rh) - max(y, ry)
                    if h_gap <= max_gap and v_ov >= 0.70 * min(h, rh) and 0.75 <= (h / max(1, rh)) <= 1.33:
                        near = True
                        break
                if near:
                    patch = np.s_[y:y + h, x:x + w]
                    chosen[patch] |= (labels[patch] == i).astype(np.uint8)
                    rows.append((x, y, w, h, area, stable, changed, strips))
                    added = True
                else:
                    remaining.append(item)
            skipped_adjacent = remaining

    if not body and rows:
        has_strong_anchor = any(
            w >= width * _NO_BODY_MIN_W_FRAC
            or h >= height * _NO_BODY_MIN_H_FRAC
            or (
                area >= max(_NO_BODY_SOLID_MIN_AREA, page_area * _NO_BODY_SOLID_AREA_FRAC)
                and chg >= _NO_BODY_SOLID_MIN_CHANGED
                and stable >= _NO_BODY_SOLID_STABLE_FRAC * area
            )
            for _, _, w, h, area, stable, chg, _ in rows
        )
        if not has_strong_anchor:
            return np.zeros_like(chosen), [], loss, (labels, stats)

    return chosen, rows, loss, (labels, stats)


# A text line whose ink is mostly restored is restored whole: the small strokes
# of a large gray title ("言" of "読") fall under the per-component size floor
# and would stay crushed black beside their restored neighbours.
_LINE_COMPLETE_FRAC: float = 0.6     # restored share of the line's ink to complete it
_LINE_INSIDE_FRAC: float = 0.8       # a component belongs to a line when this much is inside
_LINE_PAD_FRAC: float = 0.1          # line box padding (fraction of its short side)


def _complete_text_lines(
    mask: np.ndarray,
    source_gray: np.ndarray,
    lines: list[dict],
    scale_x: float,
    scale_y: float,
    core_cc: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Add the unrestored ink of OCR lines whose ink is mostly restored already."""
    if not lines or not mask.any():
        return mask
    h, w = source_gray.shape
    if core_cc is not None:
        labels, stats = core_cc
        count = int(stats.shape[0])
    else:
        paper = float(np.percentile(source_gray, _PAPER_PERCENTILE))
        core = cv2.GaussianBlur(source_gray.astype(np.float32), (3, 3), 0.65) < (paper - _CORE_PAPER_MARGIN)
        core8 = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(1))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(core8)
    if count <= 1:
        return mask
    chosen_px = np.bincount(labels[mask > 0], minlength=count)
    add_label = np.zeros(count, dtype=bool)
    sx, sy, sw, sh, area = (stats[1:, k] for k in range(5))
    for ln in lines:
        box = ln.get("box")
        if not box:
            continue
        x0, y0, x1, y1 = box[0] * scale_x, box[1] * scale_y, box[2] * scale_x, box[3] * scale_y
        pad = _LINE_PAD_FRAC * max(1.0, min(x1 - x0, y1 - y0))
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        ix = np.clip(np.minimum(sx + sw, x1) - np.maximum(sx, x0), 0, None)
        iy = np.clip(np.minimum(sy + sh, y1) - np.maximum(sy, y0), 0, None)
        inside = ix * iy >= _LINE_INSIDE_FRAC * sw * sh
        ids = np.flatnonzero(inside) + 1
        if ids.size == 0:
            continue
        total = int(stats[ids, cv2.CC_STAT_AREA].sum())
        restored = int(np.minimum(chosen_px[ids], stats[ids, cv2.CC_STAT_AREA]).sum())
        if total == 0 or restored < _LINE_COMPLETE_FRAC * total:
            continue
        missing = ids[chosen_px[ids] == 0]
        if missing.size:
            add_label[missing] = True
    if add_label.any():
        out = mask.copy()
        out[add_label[labels]] = 1
        return out
    return mask


def _grow_diagrams(
    mask: np.ndarray,
    zones: list[tuple[int, int, int, int, int, int, int, int]],
    source_gray: np.ndarray,
    body: list[tuple[tuple[int, int, int, int], bool]],
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Group nearby diagram components bounded by OCR body lines and paper gaps."""
    h, w = source_gray.shape
    if len(zones) < 2:
        return mask, []

    rectangles = [(x, y, x + ww, y + hh) for x, y, ww, hh, *_ in zones]
    regions: list[tuple[int, int, int, int]] = []
    pending = list(rectangles)
    paper: float | None = None
    dark: np.ndarray | None = None

    while pending:
        group = [pending.pop(0)]
        for other in group:
            ax, ay, bx, by = other
            reachable = []
            for box in pending:
                x, y, x1, y1 = box
                dx = max(ax - x1, x - bx, 0)
                dy = max(ay - y1, y - by, 0)
                if (dx / (_GROUP_REACH_X_FRAC * w)) ** 2 + (dy / (_GROUP_REACH_Y_FRAC * h)) ** 2 < 1.0:
                    reachable.append(box)
            for item in reachable:
                pending.remove(item)
                group.append(item)

        if len(group) < 2:
            continue

        x = min(b[0] for b in group)
        y = min(b[1] for b in group)
        x1 = max(b[2] for b in group)
        y1 = max(b[3] for b in group)
        zone_area = (x1 - x) * (y1 - y)
        greatest = max((b[2] - b[0]) * (b[3] - b[1]) for b in group)
        if (
            x1 - x < _GROUP_MIN_W_FRAC * w
            or y1 - y < _GROUP_MIN_H_FRAC * h
            or zone_area > _GROUP_MAX_AREA_FRAC * w * h
            or greatest > _GROUP_MAX_SINGLE_FRAC * zone_area
        ):
            continue

        xlow = max(round(_GROW_CLAMP_X0_FRAC * w), x - round(_GROW_PAD_X_FRAC * w))
        xhigh = min(round(_GROW_CLAMP_X1_FRAC * w), x1 + round(_GROW_PAD_X_FRAC * w))
        lower = max(round(_GROW_CLAMP_Y0_FRAC * h), y - round(_GROW_PAD_Y_FRAC * h))
        upper = min(round(_GROW_CLAMP_Y1_FRAC * h), y1 + round(_GROW_PAD_Y_FRAC * h))

        for clip, vertical in body:
            bx, by, bx1, by1 = clip
            if vertical:
                if by >= y1 or by1 <= y:
                    continue
                if bx1 <= x:
                    xlow = max(xlow, bx1 + 3)
                if bx >= x1:
                    xhigh = min(xhigh, bx - 3)
                continue
            if min(x1, bx1) - max(x, bx) < 0.23 * (x1 - x):
                continue
            if by1 <= y:
                lower = max(lower, by1 + 3)
            if by >= y1:
                upper = min(upper, by - 3)

        for other in rectangles:
            if other in group:
                continue
            bx, by, bx1, by1 = other
            if min(x1, bx1) - max(x, bx) <= 0.12 * (x1 - x):
                continue
            if by1 < y:
                lower = max(lower, (by1 + y) // 2)
            elif by > y1:
                upper = min(upper, (y1 + by) // 2)

        if lower > y or upper < y1 or xlow > x or xhigh < x1:
            continue
        proposed = (xlow, lower, xhigh, upper)
        if (xhigh - xlow) * (upper - lower) > _GROW_MAX_EXPANDED_FRAC * w * h:
            continue
        if any(_box_overlap_area(proposed, b) > _GROW_BODY_OVERLAP_FRAC * (b[2] - b[0]) * (b[3] - b[1]) for b, _ in body):
            continue

        if dark is None:
            paper = float(
                np.percentile(
                    source_gray[round(h * 0.08):round(h * 0.92), round(w * 0.08):round(w * 0.92)],
                    _PAPER_PERCENTILE,
                )
            )
            dark = source_gray < (paper - _INK_PAPER_MARGIN)
        pr = dark[lower:upper, xlow:xhigh].sum(axis=1)
        ink = np.flatnonzero(pr >= max(2, round(_INK_DENSITY_FRAC * (xhigh - xlow))))
        if not len(ink):
            continue
        low = max(lower, min(y - 2, lower + int(ink[0]) - 2))
        high = min(upper, max(y1 + 2, lower + int(ink[-1]) + 3))
        safe_rows = pr <= _SAFE_ROW_FRAC * (xhigh - xlow)
        first = np.flatnonzero(safe_rows[low - lower:y - lower])
        last = np.flatnonzero(safe_rows[y1 - lower:high - lower])
        if not len(first) or not len(last):
            continue
        low += int(first[0])
        high = y1 + int(last[-1]) + 1
        cols = dark[low:high, xlow:xhigh].sum(axis=0)
        active = np.flatnonzero(cols >= max(2, round(_INK_DENSITY_FRAC * (high - low))))
        if not len(active):
            continue
        left = max(xlow, min(x - 2, xlow + int(active[0]) - 2))
        right = min(xhigh, max(x1 + 2, xlow + int(active[-1]) + 3))
        if pr[low - lower] > _CUT_ROW_MAX_FRAC * (xhigh - xlow) or pr[high - lower - 1] > _CUT_ROW_MAX_FRAC * (xhigh - xlow):
            continue

        mask[low:high, left:right] = 1
        regions.append((left, low, right, high))

    return mask, regions


def _build_soft_alpha(mask: np.ndarray) -> np.ndarray:
    """Create a feathered [0, 1] alpha mask in analysis resolution."""
    fixed = cv2.dilate(mask, _ellipse(1))
    alpha = cv2.GaussianBlur(cv2.dilate(fixed, _ellipse(1)).astype(np.float32), (5, 5), 0.9)
    alpha[fixed != 0] = 1.0
    return np.clip(alpha, 0.0, 1.0)


def filter_overlapping_fills(
    alpha_mask: np.ndarray | None,
    vecfills: list[dict],
    tint_zones: list,
) -> tuple[list[dict], list]:
    """Drop vector fills and tint zones that overlap with the restored tone mask."""
    if alpha_mask is None or not np.any(alpha_mask > 0):
        return vecfills, tint_zones

    h, w = alpha_mask.shape[:2]
    active = alpha_mask > 0

    kept_fills: list[dict] = []
    for fill in vecfills:
        x0, y0, x1, y1 = fill["rect"]
        x0i, y0i = max(0, int(x0)), max(0, int(y0))
        x1i, y1i = min(w, int(x1)), min(h, int(y1))
        if x1i > x0i and y1i > y0i and np.any(active[y0i:y1i, x0i:x1i]):
            continue
        kept_fills.append(fill)

    kept_zones: list = []
    for zone in tint_zones:
        x0, y0, x1, y1 = zone.rect
        x0i, y0i = max(0, int(x0)), max(0, int(y0))
        x1i, y1i = min(w, int(x1)), min(h, int(y1))
        if x1i > x0i and y1i > y0i and np.any(active[y0i:y1i, x0i:x1i]):
            continue
        kept_zones.append(zone)

    return kept_fills, kept_zones


def detect_tone_restore(
    out_bgr: np.ndarray,
    current_bgr: np.ndarray,
    lines: list[dict],
    target_dpi: int,
    *,
    photo_boxes: list[tuple] | None = None,
    is_gray_or_color: bool = False,
    is_blank: bool = False,
    is_tinted: bool = False,
) -> ToneRestoreResult:
    """Detect diagram regions needing tone restoration and verify improvement."""
    if is_gray_or_color:
        return ToneRestoreResult(reason="manual_gray_or_color")
    if is_blank:
        return ToneRestoreResult(reason="blank_page")
    if is_tinted:
        return ToneRestoreResult(reason="tinted_page")

    h, w = out_bgr.shape[:2]
    if h < 64 or w < 64:
        return ToneRestoreResult(reason="too_small")

    scale = min(1.0, _ANALYSIS_DPI / float(max(1, target_dpi)))
    aw = max(1, int(round(w * scale)))
    ah = max(1, int(round(h * scale)))
    if aw < 150 or ah < 150:
        return ToneRestoreResult(reason="too_small")

    photo_mask_small = _build_photo_mask_small((h, w), (ah, aw), photo_boxes)

    # Downsample BEFORE BGR2GRAY to avoid converting full-resolution buffers.
    if aw != w or ah != h:
        if out_bgr.ndim == 3:
            src_bgr: np.ndarray | None = cv2.resize(out_bgr, (aw, ah), interpolation=cv2.INTER_AREA)
            src_gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
        else:
            src_bgr = None
            src_gray = cv2.resize(out_bgr, (aw, ah), interpolation=cv2.INTER_AREA)
        cur_small = cv2.resize(current_bgr, (aw, ah), interpolation=cv2.INTER_AREA)
        cur_gray = cv2.cvtColor(cur_small, cv2.COLOR_BGR2GRAY) if cur_small.ndim == 3 else cur_small
    else:
        src_bgr = out_bgr if out_bgr.ndim == 3 else None
        src_gray = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY) if out_bgr.ndim == 3 else out_bgr
        cur_gray = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2GRAY) if current_bgr.ndim == 3 else current_bgr

    body = extract_body_lines(lines, aw / float(w), ah / float(h), aw, ah)
    mask, zones, loss, core_cc = _find_tone_candidates(src_gray, cur_gray, body, original_bgr=src_bgr)
    if not zones:
        return ToneRestoreResult(loss_before=int(loss.sum()), loss_after=int(loss.sum()), reason="no_candidates")

    mask, expanded = _grow_diagrams(mask, zones, src_gray, body)
    mask = _complete_text_lines(mask, src_gray, lines, aw / float(w), ah / float(h), core_cc=core_cc)
    alpha_small = _build_soft_alpha(mask)
    if photo_mask_small is not None:
        loss[photo_mask_small] = False
        loss_after = int((loss & (alpha_small < 1.0)).sum())
    else:
        loss_after = int((loss & (alpha_small < 1.0)).sum())

    loss_before = int(loss.sum())
    if loss_after >= loss_before:
        return ToneRestoreResult(
            zones=[(z[0], z[1], z[2], z[3]) for z in zones],
            expanded_regions=expanded,
            loss_before=loss_before,
            loss_after=loss_after,
            adopted=False,
            reason="no_loss_reduction",
        )

    if aw != w or ah != h:
        alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        alpha_full = alpha_small
    alpha_full = np.clip(alpha_full, 0.0, 1.0).astype(np.float32)
    if photo_boxes:
        for box in photo_boxes:
            x0, y0, x1, y1 = box[:4]
            x0i, y0i = max(0, int(x0)), max(0, int(y0))
            x1i, y1i = min(w, int(x1)), min(h, int(y1))
            if x1i - x0i < 4 or y1i - y0i < 4:
                continue
            alpha_full[y0i:y1i, x0i:x1i] = 0.0
    alpha_full[alpha_full < (1.0 / 255.0)] = 0.0

    if not np.any(alpha_full > 0):
        return ToneRestoreResult(reason="empty_alpha")

    # Restore in color only when the restored region itself has significant chroma;
    # otherwise keep grayscale so neutral pages remain byte-identical.
    # Use the already-downsampled 144 DPI src_bgr (excluding photo boxes).
    if src_bgr is not None:
        color_mask = alpha_small >= (1.0 / 255.0)
        if photo_mask_small is not None:
            color_mask = color_mask & ~photo_mask_small
        is_color = has_significant_color(src_bgr, color_mask)
    else:
        is_color = False

    return ToneRestoreResult(
        alpha_mask=alpha_full,
        zones=[(z[0], z[1], z[2], z[3]) for z in zones],
        expanded_regions=expanded,
        loss_before=loss_before,
        loss_after=loss_after,
        adopted=True,
        reason="adopted",
        is_color=is_color,
    )

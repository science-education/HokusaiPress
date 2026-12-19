"""Remove show-through: the verso's print seen faintly through thin paper.

A scanned page carries a mirrored, blurred and faint copy of the print on the
other side of its leaf. Binarization drops most of it, but tone restoration
keeps a colored ghost (a label or chapter number from the back) as a pale
patch, and text lying over the ghost comes out tinted. The leaf's other side
is one of the page's scan neighbours, so the ghost can be predicted: mirror
the neighbour, register it to the page, and the page's darkening there is a
fixed fraction ``k`` of the neighbour's ink. Brightening the page by that
fraction removes the ghost while print of the page's own -- black text, a
pale printed panel -- stays, because none of it follows the verso's shape.

Analysis (``estimate_document``) picks the neighbour, the registration and
``k`` once per page and stores them as ``PageParams.show_through``; rendering
(``remove_show_through``) applies them to the full-resolution original, so a
rebuild from stored parameters reproduces the same pixels.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from .model import PageParams, ShowThrough

# Registration and the strength fit run at this resolution: the ghost is
# blurred by the paper, so finer pixels add cost and no information.
_WORK_DPI = 75.0
_PAPER_PERCENTILE = 90.0
# Darker than paper by this much is the page's own print, not a ghost.
_OWN_PRINT_DELTA = 70.0
# Registration search around the angle the two pages' deskew predicts.
_ANGLE_SPAN = 0.2
_ANGLE_STEP = 0.1
# A verso is accepted only when the mirrored neighbour registers clearly
# (TOK: true verso 0.09-0.22, the other neighbour 0.01-0.03) and clearly
# better than the other neighbour.
_MIN_RESPONSE = 0.06
_MIN_RESPONSE_RATIO = 2.0
# Verso ink this dark (out of 255) marks where the ghost is strong.
_STRONG_INK = 80.0
_MIN_FIT_PIXELS = 300
_MIN_K = 0.02
_MAX_K = 0.5
# The ghost is blurred by the paper; blur the predicted ink alike (mm).
_GHOST_BLUR_MM = 0.25


def _paper(img: np.ndarray) -> np.ndarray:
    # Every few pixels suffice for a percentile of a full-resolution page.
    step = max(1, int(np.sqrt(img.shape[0] * img.shape[1] / 1_000_000)))
    img = img[::step, ::step]
    flat = img.reshape(-1, img.shape[2]) if img.ndim == 3 else img.reshape(-1, 1)
    return np.percentile(flat, _PAPER_PERCENTILE, axis=0).astype(np.float32)


def _small(img: np.ndarray, dpi: float) -> np.ndarray:
    s = min(1.0, _WORK_DPI / float(dpi or 300.0))
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def _mirror_matrix(verso_w: int, angle: float, dx: float, dy: float,
                   center: tuple[float, float]) -> np.ndarray:
    """Affine map from verso pixels to recto pixels: mirror, rotate, shift."""
    flip = np.array([[-1.0, 0.0, verso_w - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    rot = np.vstack([cv2.getRotationMatrix2D(center, angle, 1.0), [0.0, 0.0, 1.0]])
    rot[0, 2] += dx
    rot[1, 2] += dy
    return (rot @ flip)[:2]


class _Prepared:
    """One page at the work resolution."""

    def __init__(self, img: np.ndarray, dpi: float, deskew: float):
        self.dpi = float(dpi or 300.0)
        self.scale = min(1.0, _WORK_DPI / self.dpi)
        small = _small(img, self.dpi).astype(np.float32)
        if small.ndim == 2:
            small = np.dstack([small] * 3)
        self.bgr = small
        self.gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.paper = _paper(small)
        self.paper_gray = float(np.percentile(self.gray, _PAPER_PERCENTILE))
        self.own = cv2.dilate((self.gray < self.paper_gray - _OWN_PRINT_DELTA).astype(np.uint8),
                              np.ones((3, 3), np.uint8)) > 0
        faint = np.clip(self.paper_gray - self.gray, 0, 60)
        faint[self.own] = 0
        self.faint = faint
        self.ink = np.clip(self.paper - small, 0, 255)
        self.deskew = float(deskew or 0.0)


def _register(recto: _Prepared, verso: _Prepared) -> tuple[float, float, float, float]:
    """Return (response, angle, dx, dy) at the work resolution."""
    h, w = recto.gray.shape
    ink = cv2.GaussianBlur(verso.ink.mean(axis=2), (0, 0), 1.0)
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    # Mirroring turns the verso's clockwise skew counter-clockwise, so the
    # two scans' deskew angles predict the residual rotation.
    centre_angle = recto.deskew - verso.deskew
    best = (0.0, 0.0, 0.0, 0.0)
    for step in np.arange(-_ANGLE_SPAN, _ANGLE_SPAN + 1e-9, _ANGLE_STEP):
        angle = float(round(centre_angle + step, 3))
        M = _mirror_matrix(ink.shape[1], angle, 0.0, 0.0, (w / 2.0, h / 2.0))
        moved = cv2.warpAffine(ink, M, (w, h))
        (dx, dy), response = cv2.phaseCorrelate(moved, recto.faint, window)
        if response > best[0]:
            best = (float(response), angle, float(dx), float(dy))
    return best


def _fit_strength(recto: _Prepared, verso: _Prepared, angle: float, dx: float,
                  dy: float) -> Optional[tuple[float, float, float]]:
    """Per-channel fraction of verso ink that darkens the recto."""
    h, w = recto.gray.shape
    M = _mirror_matrix(verso.ink.shape[1], angle, dx, dy, (w / 2.0, h / 2.0))
    ink = cv2.GaussianBlur(cv2.warpAffine(verso.ink, M, (w, h)), (0, 0), 1.0)
    dark = np.clip(recto.paper - recto.bgr, 0, 255)
    usable = ~recto.own & (dark.max(axis=2) < 60)
    strength = ink.mean(axis=2)
    strong = usable & (strength >= _STRONG_INK)
    weak = usable & (strength < 10) & (cv2.dilate(strong.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    if np.count_nonzero(strong) < _MIN_FIT_PIXELS or np.count_nonzero(weak) < _MIN_FIT_PIXELS:
        return None
    # A slope between strong and weak verso ink nearby cancels any printed
    # tint of the recto under both.
    k = []
    for c in range(3):
        rise = float(np.median(dark[..., c][strong]) - np.median(dark[..., c][weak]))
        run = float(np.median(ink[..., c][strong]) - np.median(ink[..., c][weak]))
        k.append(0.0 if run <= 1.0 else float(np.clip(rise / run, 0.0, _MAX_K)))
    if max(k) < _MIN_K:
        return None
    return tuple(round(v, 4) for v in k)


def estimate_page(recto: _Prepared, neighbours: Sequence[tuple[int, _Prepared]]) -> Optional[ShowThrough]:
    """Pick the verso among the scan neighbours and measure its ghost."""
    scored = []
    for index, verso in neighbours:
        if abs(verso.dpi - recto.dpi) > 0.01 * recto.dpi:
            continue
        scored.append((_register(recto, verso), index, verso))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0][0], reverse=True)
    (response, angle, dx, dy), index, verso = scored[0]
    runner_up = scored[1][0][0] if len(scored) > 1 else 0.0
    if response < _MIN_RESPONSE or response < _MIN_RESPONSE_RATIO * runner_up:
        return None
    k = _fit_strength(recto, verso, angle, dx, dy)
    if k is None:
        return None
    return ShowThrough(verso=index, angle_deg=angle, dx=round(dx / recto.scale, 2),
                       dy=round(dy / recto.scale, 2), k=k, response=round(response, 4))


def remove_show_through(recto_bgr: np.ndarray, verso_bgr: np.ndarray,
                        show: ShowThrough, dpi: float) -> np.ndarray:
    """Brighten the recto by the registered fraction of the verso's ink."""
    if verso_bgr.ndim == 2:
        verso_bgr = cv2.cvtColor(verso_bgr, cv2.COLOR_GRAY2BGR)
    if recto_bgr.ndim == 2:
        out = remove_show_through(cv2.cvtColor(recto_bgr, cv2.COLOR_GRAY2BGR), verso_bgr, show, dpi)
        return cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    h, w = recto_bgr.shape[:2]
    eff_dpi = float(dpi or 300.0)
    verso_paper = np.rint(_paper(verso_bgr)).astype(np.uint8)
    vp_scalar = (float(verso_paper[0]), float(verso_paper[1]), float(verso_paper[2]), 0.0)

    # The ghost lift field is inherently low-frequency (blurred by the paper).
    # Compute it at ~180 DPI when input resolution is high, then bilinear-upsample.
    if eff_dpi > 220.0:
        scale = min(1.0, 180.0 / eff_dpi)
        vw, vh = verso_bgr.shape[1], verso_bgr.shape[0]
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        svw, svh = max(1, int(round(vw * scale))), max(1, int(round(vh * scale)))
        sx, sy = sw / float(w), sh / float(h)
        vsx, vsy = svw / float(vw), svh / float(vh)
        verso_small = cv2.resize(verso_bgr, (svw, svh), interpolation=cv2.INTER_AREA)
        ink = cv2.subtract(vp_scalar, verso_small)
        M_full = np.vstack([
            _mirror_matrix(vw, show.angle_deg, show.dx, show.dy, (w / 2.0, h / 2.0)),
            [0.0, 0.0, 1.0],
        ])
        M_small = (
            np.diag([sx, sy, 1.0]) @ M_full @ np.diag([1.0 / vsx, 1.0 / vsy, 1.0])
        )[:2]
        ink = cv2.warpAffine(ink, M_small, (sw, sh)).astype(np.float32)
        sigma = max(0.5, _GHOST_BLUR_MM * eff_dpi * scale / 25.4)
        ink = cv2.GaussianBlur(ink, (0, 0), sigma)
        lift_small = np.rint(cv2.multiply(ink, (*map(float, show.k), 0.0))).astype(np.uint8)
        lift = cv2.resize(lift_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        M = _mirror_matrix(verso_bgr.shape[1], show.angle_deg, show.dx, show.dy, (w / 2.0, h / 2.0))
        ink = cv2.subtract(vp_scalar, verso_bgr)
        ink = cv2.warpAffine(ink, M, (w, h)).astype(np.float32)
        sigma = max(0.5, _GHOST_BLUR_MM * eff_dpi / 25.4)
        ink = cv2.GaussianBlur(ink, (0, 0), sigma)
        lift = np.rint(cv2.multiply(ink, (*map(float, show.k), 0.0))).astype(np.uint8)

    # Keep the own-print mask at full resolution so recto text edges stay crisp.
    gray = cv2.cvtColor(recto_bgr, cv2.COLOR_BGR2GRAY)
    own = (gray < float(_paper(gray)[0]) - _OWN_PRINT_DELTA).astype(np.uint8)
    keep = (cv2.dilate(own, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8)
    lift = cv2.bitwise_and(lift, lift, mask=keep)
    paper = np.rint(_paper(recto_bgr)).astype(np.uint8)
    ceiling = np.maximum(recto_bgr, paper)
    return cv2.min(cv2.add(recto_bgr, lift), ceiling)


def estimate_document(pages: Sequence[PageParams],
                      load: Callable[[int], np.ndarray]) -> int:
    """Set ``show_through`` on every page whose verso ghost is measurable.

    ``load(i)`` returns the oriented original of ``pages[i]``. Each page is
    loaded once; only the work-resolution copies of a page and its two scan
    neighbours are kept. Returns the number of pages with a ghost.
    """
    prepared: dict[int, Optional[_Prepared]] = {}

    def get(i: int) -> Optional[_Prepared]:
        if i not in prepared:
            p = pages[i]
            prepared[i] = (None if p.blank or p.source.spread_side
                           else _Prepared(load(i), p.dpi or 300.0, p.deskew.angle_deg))
        return prepared[i]

    found = 0
    for i, page in enumerate(pages):
        page.show_through = None
        recto = get(i)
        for stale in [j for j in prepared if j < i - 1]:
            del prepared[stale]
        if recto is None:
            continue
        neighbours = [(pages[j].source.page_index, get(j)) for j in (i - 1, i + 1)
                      if 0 <= j < len(pages)
                      and abs(pages[j].source.page_index - page.source.page_index) == 1]
        neighbours = [(idx, v) for idx, v in neighbours if v is not None]
        page.show_through = estimate_page(recto, neighbours)
        found += page.show_through is not None
    return found

"""Keep the gray levels of figures whose shades carry meaning.

A chart that tells its series apart by gray dots, a bar chart with gray bars,
a table with screened cells: binarizing them turns every shade to black (or
drops a light one), and the figure stops saying what it said. Whether that
happens is measured on the figure itself: stretched so its own black is 0 and
its paper 255 (a faint scan prints black at 100 or more), it is compared with
its binarized self, both slightly out of focus so a halftone screen and the
stroke-width change of binarization average out. Where they differ over an
area, not just along edges, binarizing loses a shade, and the figure is
carried at full resolution instead -- paper white, black black, the shades
between rounded to 16 levels, 4-bit lossless -- so lines stay as sharp as in
the bilevel layer. Figures binarizing reproduces stay bilevel.

Choices for RenderSettings.figure_tone (CLI --figure-tone):

- "auto" (default): the test above.
- "tone": every figure region is kept as a continuous-tone image like a photo.
- "bilevel": every figure is binarized (the behaviour before this module).
"""

from __future__ import annotations

import cv2
import numpy as np

FIGURE_TONE_CHOICES = ("auto", "tone", "bilevel")

# The figure is first stretched so its own black is 0 and its paper 255 -- a
# faint scan prints black at 100 or more -- and then compared with its
# binarized self, both seen out of focus by this much (a halftone screen and
# the stroke-width change of binarization average out; a gray dot does not).
_BLACK_PERCENTILE = 2.0  # of the ink pixels
# Ink is darker than the paper by this much.
_INK_DELTA = 30.0
_PAPER_PERCENTILE = 90.0
# A figure darker than this even there shows no paper to speak of (a photo of
# something on a black ground): its brightest pixels stand in for the paper,
# or its black would be taken for paper and the whole figure turn white.
_PAPER_MIN = 128.0
_BRIGHT_PERCENTILE = 99.5
_VIEW_MM = 0.15
# Where the two views differ by more than this, the shade is lost ...
_LOST_DELTA = 30
# ... over areas, not along edges (shrunk by this much) ...
_LOST_CORE_MM = 0.1
# ... of at least this size.
_LOST_AREA_MM2 = 2.0
# Output: everything this close to the paper becomes white; the rest is
# rounded to this many levels from black to white.
_PAPER_DELTA = 18.0
_LEVELS = 16


def _gray(crop: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop


def _hist_percentile(hist: np.ndarray, q: float) -> float:
    """Exact numpy linear percentile computed from a 256-bin histogram."""
    total = int(hist.sum())
    if total == 0:
        return 0.0
    cdf = np.cumsum(hist)
    pos = (total - 1) * (q / 100.0)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    v_lo = int(np.searchsorted(cdf, lo + 1))
    if lo == hi:
        return float(v_lo)
    v_hi = int(np.searchsorted(cdf, hi + 1))
    return float(v_lo + (v_hi - v_lo) * (pos - lo))


def _paper_and_black(gray: np.ndarray) -> tuple[float, float]:
    """Compute paper and black reference levels from a single 256-bin histogram."""
    hist = np.bincount(gray.ravel(), minlength=256)
    paper = _hist_percentile(hist, _PAPER_PERCENTILE)
    if paper < _PAPER_MIN:
        paper = max(_PAPER_MIN, _hist_percentile(hist, _BRIGHT_PERCENTILE))
    ink_limit = max(0, min(256, int(np.ceil(paper - _INK_DELTA))))
    ink_hist = hist[:ink_limit]
    black = _hist_percentile(ink_hist, _BLACK_PERCENTILE) if ink_hist.sum() else 0.0
    black = min(black, paper - 2 * _INK_DELTA)
    return paper, black


def _paper(gray: np.ndarray) -> float:
    return float(np.percentile(gray, _PAPER_PERCENTILE))


def _stretched(gray: np.ndarray) -> np.ndarray:
    paper, black = _paper_and_black(gray)
    out = (gray.astype(np.float32) - black) * (255.0 / (paper - black))
    return np.clip(out, 0, 255)


def lost_tone_mask(crop: np.ndarray, dpi: float) -> np.ndarray:
    """Where binarizing the figure visibly changes its shade."""
    stretched = _stretched(_gray(crop))
    binary = np.where(stretched < 128, 0.0, 255.0).astype(np.float32)
    px_mm = dpi / 25.4
    sigma = max(0.5, _VIEW_MM * px_mm)
    # By linearity of Gaussian blur: blur(a) - blur(b) == blur(a - b).
    diff = np.abs(cv2.GaussianBlur(stretched - binary, (0, 0), sigma))
    lost = (diff > _LOST_DELTA).astype(np.uint8)
    r = max(1, int(round(_LOST_CORE_MM * px_mm)))
    return cv2.erode(lost, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0


# The test needs no more than scan resolution.
_TEST_DPI = 300.0


def figure_has_tone(crop: np.ndarray, dpi: float) -> bool:
    """True when binarizing the figure loses shades over a real area."""
    gray = _gray(crop)
    if gray.size == 0 or min(gray.shape) < 8:
        return False
    if dpi > _TEST_DPI * 1.05:
        f = _TEST_DPI / dpi
        gray = cv2.resize(gray, (max(1, round(gray.shape[1] * f)), max(1, round(gray.shape[0] * f))),
                          interpolation=cv2.INTER_AREA)
        dpi = _TEST_DPI
    px_mm = dpi / 25.4
    return int(lost_tone_mask(gray, dpi).sum()) >= _LOST_AREA_MM2 * px_mm * px_mm


# Uneven light on the paper: it must darken this share of the paper beside the
# figure, and of the paper further out as well (printed shades that reach a
# little past the box end before that).
_RIM_MM = 2.0
_RIM_FAR_MM = 6.0
_RIM_SHADED = 0.10
# The size of printed shades that must not be taken for it.
_LIGHT_VIEW_MM = 12.0
# A shadow leaves the paper at most this much darker (grey levels); beyond is
# print (a heading bar), which tells nothing about the light.
_SHADOW_DEPTH = 60.0


def without_shadow(page: np.ndarray, box: tuple[int, int, int, int], dpi: float,
                   others: "list[tuple[int, int, int, int]] | None" = None) -> "np.ndarray | None":
    """The figure in `box` with a shadow of the scan taken off, None when no
    shadow lies across it. A table in a corner the light did not reach has
    blotches of gray that look printed; but a printed shade ends with the
    figure, a shadow goes on over the paper around it, and that decides.
    `others`: boxes of the page's other figures and photos, which are neither
    paper to judge by nor to be changed."""
    x0, y0, x1, y1 = box
    ph, pw = page.shape[:2]
    m = max(4, int(round(_RIM_FAR_MM * dpi / 25.4)))
    ox0, oy0, ox1, oy1 = max(0, x0 - m), max(0, y0 - m), min(pw, x1 + m), min(ph, y1 + m)
    gray = _gray(page[oy0:oy1, ox0:ox1])
    f = 100.0 / dpi
    small = cv2.resize(gray, (max(1, round(gray.shape[1] * f)), max(1, round(gray.shape[0] * f))),
                       interpolation=cv2.INTER_AREA)
    if min(small.shape) < 16:
        return None
    ground = cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    # pure white was painted beside the page and says nothing about the light
    own = cv2.erode((ground < 255).astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1) > 0
    inside = np.zeros(small.shape, np.uint8)
    inside[round((y0 - oy0) * f):round((y1 - oy0) * f), round((x0 - ox0) * f):round((x1 - ox0) * f)] = 1
    away = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 3) * (25.4 / 100.0)    # mm
    pad = _RIM_MM * dpi / 25.4
    for kx0, ky0, kx1, ky1 in others or ():
        own[max(0, round((ky0 - pad - oy0) * f)):max(0, round((ky1 + pad - oy0) * f)),
            max(0, round((kx0 - pad - ox0) * f)):max(0, round((kx1 + pad - ox0) * f))] &= inside[
                max(0, round((ky0 - pad - oy0) * f)):max(0, round((ky1 + pad - oy0) * f)),
                max(0, round((kx0 - pad - ox0) * f)):max(0, round((kx1 + pad - ox0) * f))] > 0
    if not own.any():
        return None
    paper = float(np.percentile(ground[own], _PAPER_PERCENTILE))
    if paper < _PAPER_MIN:
        return None
    lit = own & (ground > paper - _SHADOW_DEPTH)
    dark = lit & (ground < paper - _PAPER_DELTA / 2)
    for ring in (own & (away > 0) & (away <= _RIM_MM), own & (away > _RIM_MM) & (away <= _RIM_FAR_MM)):
        if ring.sum() < 50 or float((dark & ring).sum()) < _RIM_SHADED * ring.sum():
            return None
    # the light falls off over centimetres: smaller shades are closed away
    k = int(round(_LIGHT_VIEW_MM * 100.0 / 25.4)) | 1
    base = np.where(lit, ground, 0).astype(np.uint8)
    light = cv2.morphologyEx(base, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)).astype(np.float32)
    seen = lit.astype(np.float32)
    weight = cv2.GaussianBlur(seen, (0, 0), k / 4)
    light = cv2.GaussianBlur(light * seen, (0, 0), k / 4) / np.maximum(weight, 1e-3)
    light = np.where(weight > 0.02, light, paper)
    gain = np.clip(paper / np.maximum(light, 1.0), 1.0, 1.5).astype(np.float32)
    gain = cv2.resize(gain, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    for kx0, ky0, kx1, ky1 in others or ():
        gain[max(0, ky0 - oy0):max(0, ky1 - oy0), max(0, kx0 - ox0):max(0, kx1 - ox0)] = 1.0
    gain = gain[y0 - oy0:y1 - oy0, x0 - ox0:x1 - ox0]
    crop = page[y0:y1, x0:x1].astype(np.float32)
    return np.clip(crop * (gain[..., None] if crop.ndim == 3 else gain), 0, 255).astype(np.uint8)


# Closed over the width of a stroke, a table shows its paper over at least this
# share; a photo shows its own tones.
_PLAIN_PAPER = 0.95


def is_strokes_on_paper(crop: np.ndarray, dpi: float) -> bool:
    """True when the figure is lines and text only, without any toned area."""
    gray = _gray(crop)
    f = 100.0 / dpi
    small = cv2.resize(gray, (max(1, round(gray.shape[1] * f)), max(1, round(gray.shape[0] * f))),
                       interpolation=cv2.INTER_AREA)
    ground = cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return float((ground >= _paper(gray) - 2 * _PAPER_DELTA).mean()) >= _PLAIN_PAPER


class ShadowFreeLevels(str):
    """The box tone "levels" with the figure to draw in the box: the page itself
    keeps its shadow, so the paper around the figure is cut as on any page."""

    crop: np.ndarray

    def __new__(cls, crop: np.ndarray) -> "ShadowFreeLevels":
        self = super().__new__(cls, "levels")
        self.crop = crop
        return self


def posterize_figure(crop: np.ndarray) -> np.ndarray:
    """The figure in gray: its paper white, its black black, the shades between
    rounded to _LEVELS steps (values 0, 17, ..., 255)."""
    # scan grain would make every flat gray a speckle of neighbouring levels
    # (and the image large); a 3x3 median flattens it and keeps edges
    gray = cv2.medianBlur(_gray(crop), 3)
    paper, black = _paper_and_black(gray)
    vals = np.arange(256, dtype=np.float32)
    out = np.clip((vals - black) * (255.0 / (paper - black)), 0.0, 255.0)
    out[vals >= paper - _PAPER_DELTA] = 255.0
    step = 255.0 / (_LEVELS - 1)
    lut = (np.round(out / step) * step).astype(np.uint8)
    return cv2.LUT(gray, lut)


def encode_levels_pdf(levels: np.ndarray) -> bytes:
    """Single-page PDF with ``levels`` (from posterize_figure) as a 4-bit
    DeviceGray Flate image: 16 levels need no more, at half the 8-bit size."""
    from io import BytesIO
    import zlib

    import pikepdf

    h, w = levels.shape
    idx = (levels.astype(np.uint16) * (_LEVELS - 1) + 127) // 255
    if w % 2:
        idx = np.pad(idx, ((0, 0), (0, 1)), constant_values=_LEVELS - 1)
    packed = ((idx[:, 0::2] << 4) | idx[:, 1::2]).astype(np.uint8)
    pdf = pikepdf.new()
    image = pikepdf.Stream(pdf, zlib.compress(packed.tobytes(), 9))
    image.Filter = pikepdf.Name("/FlateDecode")
    image.Type = pikepdf.Name("/XObject")
    image.Subtype = pikepdf.Name("/Image")
    image.Width, image.Height = w, h
    image.ColorSpace = pikepdf.Name("/DeviceGray")
    image.BitsPerComponent = 4
    page = pdf.add_blank_page(page_size=(w, h))
    page.obj.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=pdf.make_indirect(image)))
    page.obj.Contents = pdf.make_indirect(pikepdf.Stream(pdf, f"q {w} 0 0 {h} 0 0 cm /Im0 Do Q".encode()))
    buf = BytesIO()
    pdf.save(buf)
    return buf.getvalue()

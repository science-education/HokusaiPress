"""Engine-independent folio (nombre) detection and recognition.

This stage deliberately uses page pixels, not OCR engine output, to find small
isolated text in the top/bottom margin bands.  The text crop is then read by a
small CTC digit recognizer exported to ONNX.
"""

from __future__ import annotations

import logging
import os
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .geometry.margin import clear_shaded_paper, ink_threshold, remove_edge_shadows
from .model import Box
from .nombre import parse_numeral, parse_roman

NOMBRE_BAND_FRAC = 0.14
MAX_HEIGHT_FRAC = 0.045
MAX_WIDTH_FRAC = 0.28
MIN_AREA_FRAC = 2.0e-6
PAD_FRAC = 0.45
MAX_CANDIDATES_PER_BAND = 12
BINARIZE_METHODS = {"adaptive_gaussian", "sauvola", "otsu"}

IMG_H = 32
IMG_W = 128
CHARSET = "0123456789ivx一二三四五六七八九十〇"
BLANK_IDX = 0
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARSET)}
_ONE_IDX = CHARSET.index("1") + 1
_ROMAN_I_IDX = CHARSET.index("i") + 1
_DIGIT_BLANK_IDX = np.array([BLANK_IDX] + [CHARSET.index(c) + 1 for c in "0123456789"], dtype=np.intp)


def _uint8_percentiles(arr: np.ndarray, qs: tuple[float, ...]) -> tuple[float, ...]:
    """Fast exact percentiles for uint8 arrays via a 256-bin histogram."""
    if arr.size == 0:
        return tuple(0.0 for _ in qs)
    if arr.dtype != np.uint8:
        return tuple(float(v) for v in np.percentile(arr, qs))
    hist = np.bincount(arr.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    last = arr.size - 1
    out: list[float] = []
    for q in qs:
        pos = (q / 100.0) * last
        lo_rank = int(pos)
        hi_rank = lo_rank + 1 if lo_rank < last else lo_rank
        lo_val = int(np.searchsorted(cdf, lo_rank, side="right"))
        if hi_rank == lo_rank:
            out.append(float(lo_val))
        else:
            hi_val = int(np.searchsorted(cdf, hi_rank, side="right"))
            out.append(lo_val + (hi_val - lo_val) * (pos - lo_rank))
    return tuple(out)


def _uint8_percentile(arr: np.ndarray, q: float) -> float:
    return _uint8_percentiles(arr, (q,))[0]


@dataclass(frozen=True)
class Cand:
    band: str
    value: int | None
    kind: str
    box: Box
    pos: tuple[float, float, float]
    conf: float
    text: str


def read_folio_candidates(
    deskewed_bgr: np.ndarray,
    content_box: Box,
    page_h: int | float,
    page_w: int | float,
    extra_boxes: list[Box] | None = None,
    model_path: str | os.PathLike[str] | None = None,
) -> list[Cand]:
    """Return readable folio candidates from page pixels.

    `deskewed_bgr` and `content_box` are expected to be in the same coordinate
    space.  `extra_boxes` may contain optional layout engine page_number boxes;
    they are treated only as additional crop proposals.
    """
    boxes = _rank_candidate_boxes(
        _detect_candidate_boxes(deskewed_bgr, content_box, page_h, page_w),
        page_h,
        page_w,
    )
    if extra_boxes:
        boxes.extend(_clamp_box(b, page_w, page_h) for b in extra_boxes)
    boxes = _dedupe_boxes([b for b in boxes if b.width > 0 and b.height > 0])
    if not boxes:
        return []

    recognizer = _Recognizer(model_path)
    methods = _binarize_methods() or [None]
    out: list[Cand] = []
    for box in boxes:
        crop = _crop_with_padding(deskewed_bgr, box, page_w, page_h)
        if crop.size == 0:
            continue
        band = "top" if (box.y0 + box.y1) / 2.0 <= page_h / 2.0 else "bottom"
        cx = (box.x0 + box.x1) / 2.0 / max(1.0, float(page_w))
        cy = (box.y0 + box.y1) / 2.0 / max(1.0, float(page_h))
        content_cx = (content_box.x0 + content_box.x1) / 2.0
        side = -1.0 if (box.x0 + box.x1) / 2.0 < content_cx else 1.0
        # A box is one digit token = one true value, so read it under each active
        # binarization and keep only the single highest-confidence reading rather
        # than emitting one candidate per method: union'd readings inject the
        # weaker method's competing misreading into the cross-page vote (it
        # regressed otsu-strong books). Per-box best-confidence lets sauvola win a
        # faint corner crop and otsu win a clean one without doubling the vote.
        best: tuple[float, int | None, str, str] | None = None
        for method in methods:
            text, conf = recognizer.predict(crop, method)
            value = parse_numeral(text)
            kind = "num"
            if value is None:
                value = parse_roman(text)
                kind = "roman"
            if value is None or value <= 0:
                # Keep unparsed strings for fuzzy matching later, but set value to None
                value = None
                kind = "unparsed"
            if best is None or conf > best[0]:
                best = (conf, value, kind, text)
        if best is None:
            continue
        conf, value, kind, text = best
        out.append(Cand(band=band, value=value, kind=kind, box=box,
                        pos=(cx, cy, side), conf=conf, text=text))
    return out


def _detect_candidate_boxes(
    img_bgr: np.ndarray, content: Box, page_h: int | float, page_w: int | float
) -> list[Box]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    gray = remove_edge_shadows(gray)
    boxes: list[Box] = []
    for method in (_binarize_methods() or [None]):
        boxes.extend(_detect_boxes_for_method(gray, method))
    boxes.extend(_corner_probe_boxes(content, page_h, page_w))
    return boxes


def _detect_boxes_for_method(gray: np.ndarray, method: str | None) -> list[Box]:
    h, w = gray.shape
    band_h = max(1, int(h * NOMBRE_BAND_FRAC))
    max_h = max(2, int(h * MAX_HEIGHT_FRAC))
    max_w = max(2, int(w * MAX_WIDTH_FRAC))
    min_area = max(6, int(h * w * MIN_AREA_FRAC))
    thr = None if method else ink_threshold(gray)

    kx = max(3, int(w * 0.006))
    ky = max(2, int(h * 0.0025))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))

    boxes: list[Box] = []
    for band_name, y0, y1 in (("top", 0, band_h), ("bottom", h - band_h, h)):
        if y1 <= y0:
            continue
        band_gray = gray[y0:y1, :]
        if method:
            band = (_binarize(band_gray, method) == 0).astype(np.uint8)
        else:
            band = (band_gray <= thr).astype(np.uint8)
        # Join adjacent glyph components inside one short folio token while
        # keeping running heads and page body out through size and band gates.
        joined = cv2.dilate(band, kernel, iterations=1)
        n, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for i in range(1, n):
            x, yy, cw, ch, area = stats[i]
            if area < min_area or ch > max_h or cw > max_w:
                continue
            if cw < 3 or ch < 3:
                continue
            bx = Box(float(x), float(y0 + yy), float(x + cw), float(y0 + yy + ch))
            boxes.append(_tighten_to_ink(band, bx, y_offset=y0))
    return boxes


def _corner_probe_boxes(content: Box, page_h: int | float, page_w: int | float) -> list[Box]:
    """Fallback proposals for faint corner folios swallowed by page texture.

    Some books print the folio as a very light one- or two-digit token near the
    top outside corner.  On textured scans the thresholded background can join
    the whole top band into one huge component, so connected-components never
    yields the digit.  Small fixed corner probes keep those pages available to
    the recognizer; cross-page position+offset resolution rejects empty/noisy
    probes.
    """
    w = float(page_w)
    h = float(page_h)
    probe_w = max(28.0, min(46.0, w * 0.020))
    probe_h = max(32.0, min(54.0, h * 0.016))
    y0 = max(0.0, min(h * 0.026, content.y0 - probe_h * 0.60))
    y1 = min(h, y0 + probe_h)
    inset = max(92.0, w * 0.055)
    return [
        _clamp_box(Box(inset, y0, inset + probe_w, y1), w, h),
        _clamp_box(Box(w - inset - probe_w, y0, w - inset, y1), w, h),
    ]


def _tighten_to_ink(binary: np.ndarray, box: Box, y_offset: int = 0) -> Box:
    h, w = binary.shape
    x0 = max(0, int(np.floor(box.x0)))
    y0 = max(0, int(np.floor(box.y0 - y_offset)))
    x1 = min(w, int(np.ceil(box.x1)))
    y1 = min(h, int(np.ceil(box.y1 - y_offset)))
    ys, xs = np.nonzero(binary[y0:y1, x0:x1])
    if xs.size == 0:
        return box
    return Box(float(x0 + xs.min()), float(y_offset + y0 + ys.min()),
               float(x0 + xs.max() + 1), float(y_offset + y0 + ys.max() + 1))


def _clamp_box(box: Box, page_w: int | float, page_h: int | float) -> Box:
    return Box(float(max(0, min(page_w, box.x0))),
               float(max(0, min(page_h, box.y0))),
               float(max(0, min(page_w, box.x1))),
               float(max(0, min(page_h, box.y1))))


def _dedupe_boxes(boxes: list[Box]) -> list[Box]:
    out: list[Box] = []
    for b in sorted(boxes, key=lambda x: (x.y0, x.x0, x.width * x.height)):
        if any(_iou(b, kept) > 0.55 for kept in out):
            continue
        out.append(b)
    return out


def _rank_candidate_boxes(
    boxes: list[Box], page_h: int | float, page_w: int | float
) -> list[Box]:
    ranked: list[Box] = []
    for is_bottom in (True, False):
        band_boxes = [
            b for b in boxes
            if ((b.y0 + b.y1) / 2.0 > page_h / 2.0) == is_bottom
        ]
        if not band_boxes:
            continue
        def score(b: Box):
            cy = (b.y0 + b.y1) / 2.0
            cx = (b.x0 + b.x1) / 2.0
            edge_y = page_h - cy if is_bottom else cy
            x_anchor = min(abs(cx - page_w / 2.0), cx, page_w - cx)
            return (edge_y, abs(b.height - page_h * 0.010),
                    min(x_anchor, page_w * 0.18), b.width * b.height)
        ranked.extend(sorted(band_boxes, key=score)[:MAX_CANDIDATES_PER_BAND])
    return ranked


def _iou(a: Box, b: Box) -> float:
    x0, y0 = max(a.x0, b.x0), max(a.y0, b.y0)
    x1, y1 = min(a.x1, b.x1), min(a.y1, b.y1)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area = a.width * a.height + b.width * b.height - inter
    return inter / max(area, 1.0)


def _crop_with_padding(img: np.ndarray, box: Box, page_w, page_h) -> np.ndarray:
    pad = max(4, int(max(box.width, box.height) * PAD_FRAC))
    b = _clamp_box(Box(box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad),
                   page_w, page_h)
    return img[int(b.y0):int(b.y1), int(b.x0):int(b.x1)]


def _default_model_path() -> Path:
    """The shipped digit recognizer, bundled in-package (small, in-house
    trained -- no third-party model license applies, unlike the OCR engine
    models in models/, which stay external/gitignored for that reason).

    HOKUSAI_FOLIO_DIGIT_ONNX overrides this with a path to an alternate
    checkpoint (e.g. one of the training run's other variants) for local
    experiments, without needing to touch this default.
    """
    env = os.environ.get("HOKUSAI_FOLIO_DIGIT_ONNX")
    if env:
        return Path(env)
    return Path(__file__).parent / "data" / "folio_digit.onnx"


class _Recognizer:
    def __init__(self, model_path: str | os.PathLike[str] | None = None):
        self.model_path = Path(model_path) if model_path else _default_model_path()
        self.session = _session(self.model_path)

    def predict(self, image: np.ndarray, method: str | None, *,
                page_label: str = "", badge: np.ndarray | None = None) -> tuple[str, float]:
        probs = self.probabilities(image, method, page_label=page_label, badge=badge)
        idx = np.argmax(probs, axis=1)
        return _ctc_decode(idx), _ctc_confidence(idx, probs)

    def probabilities(self, image: np.ndarray, method: str | None, *,
                      page_label: str = "", badge: np.ndarray | None = None) -> np.ndarray:
        x = _image_to_tensor(image, method, page_label=page_label, badge=badge)
        logits = self.session.run(None, {"image": x})[0][0]
        return _softmax(logits, axis=1)


@lru_cache(maxsize=4)
def _session(model_path: Path):
    import onnxruntime as ort

    providers = ort.get_available_providers()
    use = []
    if "CoreMLExecutionProvider" in providers:
        use.append("CoreMLExecutionProvider")
    if "CPUExecutionProvider" in providers:
        use.append("CPUExecutionProvider")
    if not use:
        use = providers[:1]
    options = ort.SessionOptions()
    # The model reads one small crop at a time. The guided reader parallelizes
    # across pages, so a separate CPU pool per inference only adds contention.
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=options, providers=use)


def _image_to_tensor(image: np.ndarray, method: str | None, *,
                     page_label: str = "", badge: np.ndarray | None = None) -> np.ndarray:
    if method == "badge":
        if badge is not None:
            gray = badge
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            inside = _badge_interior(gray)
            gray = inside if inside is not None else gray
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if method:
            gray = _binarize(gray, method, page_label=page_label)
    im = _normalize_image(gray)
    arr = im.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return arr[None, None, :, :]


def _badge_interior(gray: np.ndarray) -> np.ndarray | None:
    """Return a folio printed light on a dark filled shape as dark-on-white.

    Some books print the folio in a dark disc or tab. The shape is kept
    and inverted, and everything outside it becomes paper, so the digits
    read like ordinary ink. Returns None when the crop has no such shape.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h < 6 or w < 6:
        return None
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (gray < thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, cw, ch, area = (int(v) for v in stats[k])
    if area < 0.15 * h * w or not (0.5 <= cw / ch <= 2.0):
        return None
    contours, _ = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(dark)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    shape_area = int(filled.sum())
    hull = cv2.convexHull(np.vstack(contours))
    if shape_area < 0.85 * cv2.contourArea(hull):
        return None
    # A dark shape around light marks: mostly ink, with real holes inside.
    holes = (filled > 0) & (labels != k)
    if not (0.01 * shape_area <= int(holes.sum()) <= 0.25 * shape_area):
        return None
    # Map the shape's own tone to paper and its light marks to ink.
    shade = float(np.median(gray[labels == k]))
    light = _uint8_percentile(gray[holes], 90) if holes.any() else 255.0
    span = max(20.0, light - shade)
    level = np.clip((gray.astype(np.float32) - shade) / span, 0.0, 1.0)
    level[level < 0.25] = 0.0  # screen dots in the shape
    # Drop the anti-aliased rim so it does not read as a ring of ink.
    rim = max(1, round(min(cw, ch) * 0.06))
    core = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1)))
    out = np.full_like(gray, 255)
    inside = core > 0
    out[inside] = np.round(255.0 * (1.0 - level[inside])).astype(np.uint8)
    # A light speck in the shape is neither digit-sized nor digit-tall;
    # left in, it stretches the recognizer's tight crop.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((out < 220).astype(np.uint8), connectivity=8)
    if n > 2:
        big_area = stats[1:, cv2.CC_STAT_AREA].max()
        big_h = stats[1:, cv2.CC_STAT_HEIGHT].max()
        remove_lut = np.zeros(n, dtype=np.bool_)
        remove_lut[1:] = (
            (stats[1:, cv2.CC_STAT_AREA] < 0.1 * big_area)
            & (stats[1:, cv2.CC_STAT_HEIGHT] < 0.3 * big_h)
        )
        if remove_lut.any():
            out[remove_lut[labels]] = 255
    return out


def _normalize_image(gray: np.ndarray) -> np.ndarray:
    arr = gray.astype(np.uint8)
    if arr.mean() < 128:
        arr = 255 - arr
    fg, bg = _uint8_percentiles(arr, (5, 90))
    delta = max(14.0, min(36.0, (bg - fg) * 0.30))
    ink = arr < max(0.0, bg - delta)
    ys, xs = np.nonzero(ink)
    if xs.size:
        l, r = xs.min(), xs.max() + 1
        t, b = ys.min(), ys.max() + 1
        pad_x = max(1, int((r - l) * 0.18))
        pad_y = max(1, int((b - t) * 0.25))
        arr = arr[max(0, t - pad_y):min(arr.shape[0], b + pad_y),
                  max(0, l - pad_x):min(arr.shape[1], r + pad_x)]
        local_fg, local_bg = _uint8_percentiles(arr, (5, 90))
        local_delta = max(14.0, min(36.0, (local_bg - local_fg) * 0.30))
        local_ink = arr < max(0.0, local_bg - local_delta)
        arr = np.where(local_ink, arr, 255).astype(np.uint8)
    h, w = arr.shape[:2]
    scale = min((IMG_W - 8) / max(1, w), (IMG_H - 6) / max(1, h))
    new_w = max(1, min(IMG_W - 2, int(round(w * scale))))
    new_h = max(1, min(IMG_H - 2, int(round(h * scale))))
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((IMG_H, IMG_W), 255, dtype=np.uint8)
    x = max(0, (IMG_W - new_w) // 2)
    y = max(0, (IMG_H - new_h) // 2)
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def _ctc_decode(indices: np.ndarray | list[int]) -> str:
    out: list[str] = []
    prev = BLANK_IDX
    for raw in indices:
        idx = int(raw)
        if idx != BLANK_IDX and idx != prev:
            out.append(IDX_TO_CHAR.get(idx, ""))
        prev = idx
    return "".join(out)


def _ctc_targets(texts: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    """Build a shared prefix tree so related strings reuse CTC states."""
    indices = {char: idx for idx, char in IDX_TO_CHAR.items()}
    children = {}
    parents = []
    labels = [BLANK_IDX]
    ends = []
    for text in texts:
        parent = 0
        for char in text:
            label = indices[char]
            edge = (parent, label)
            if edge not in children:
                children[edge] = len(labels)
                parents.append(parent)
                labels.append(label)
            parent = children[edge]
        ends.append(parent)
    parents = np.array(parents, dtype=np.intp)
    labels = np.array(labels, dtype=np.intp)
    repeated = labels[1:] == labels[parents]
    return parents, labels[1:], repeated, np.array(ends, dtype=np.intp)


def _ctc_rep_data(parents: np.ndarray, repeated: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rep_idx = np.flatnonzero(repeated)
    nonrep_idx = np.flatnonzero(~repeated)
    return rep_idx, nonrep_idx, parents[rep_idx], parents[nonrep_idx]


def _ctc_forward_all(
    probs: np.ndarray,
    targets: tuple[np.ndarray, ...],
    rep_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Sum all CTC alignments for every trie state, in double precision."""
    parents, labels, repeated, _ends = targets
    n_labels = len(labels)
    n_states = n_labels + 1
    blank = np.zeros(n_states, dtype=np.float64)
    blank[0] = 1.0
    if n_labels == 0:
        for frame in probs:
            blank[0] *= float(frame[BLANK_IDX])
        return blank
    nonblank = np.zeros(n_labels, dtype=np.float64)
    total = np.zeros(n_states, dtype=np.float64)
    total[0] = 1.0
    incoming = np.empty(n_labels, dtype=np.float64)
    emit = np.empty(n_labels, dtype=np.float64)
    if rep_data is None:
        rep_idx, nonrep_idx, rep_parents, nonrep_parents = _ctc_rep_data(parents, repeated)
    else:
        rep_idx, nonrep_idx, rep_parents, nonrep_parents = rep_data
    rep_buf = np.empty(rep_idx.size, dtype=np.float64) if rep_idx.size else None
    nonrep_buf = np.empty(nonrep_idx.size, dtype=np.float64) if nonrep_idx.size else None
    # The model emits 32 frames. Float64 can represent probabilities far below
    # the sequence floor across that many frames. Keeping the recurrence in
    # probability space lets one pass score all shifts with array operations,
    # reusing preallocated buffers across frames.
    for frame in probs:
        # Extending a prefix by the same label needs a separating blank.
        if nonrep_buf is not None:
            np.take(total, nonrep_parents, out=nonrep_buf)
            incoming[nonrep_idx] = nonrep_buf
        if rep_buf is not None:
            np.take(blank, rep_parents, out=rep_buf)
            incoming[rep_idx] = rep_buf
        nonblank += incoming
        np.take(frame, labels, out=emit)
        nonblank *= emit
        np.multiply(total, float(frame[BLANK_IDX]), out=blank)
        np.copyto(total, blank)
        total[1:] += nonblank
    return total


def _ctc_forward(probs: np.ndarray, targets: tuple[np.ndarray, ...]) -> np.ndarray:
    """Sum all CTC alignments for each target, in double precision."""
    return _ctc_forward_all(probs, targets)[targets[3]]


def _ctc_string_probability(probs: np.ndarray, text: str) -> float:
    """P(text | crop) for any string in the model's alphabet, including empty."""
    if any(c not in CHARSET for c in text):
        return 0.0
    return float(_ctc_forward(probs, _ctc_targets((text,)))[0])


def _ctc_confidence(indices: np.ndarray, probs: np.ndarray) -> float:
    vals = []
    prev = BLANK_IDX
    for t, raw in enumerate(indices):
        idx = int(raw)
        if idx != BLANK_IDX and idx != prev:
            vals.append(float(probs[t, idx]))
        prev = idx
    return float(np.prod(vals) ** (1.0 / max(1, len(vals)))) if vals else 0.0


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def _binarize_methods() -> list[str]:
    """Active binarization method(s) for detection and recognition.

    Returns an empty list when binarization is disabled (the recognizer then
    reads the raw crop), a single-element list for one method, or
    ``["otsu", "sauvola"]`` for fusion. otsu and sauvola are complementary
    (otsu wins on some books, sauvola on faint-gray corner folios); fusion runs
    both, unions the detected boxes and emits a candidate per method so the
    cross-page offset vote in ``nombre.resolve`` keeps the consistent reading.
    """
    flag = os.environ.get("HOKUSAI_NOMBRE_BINARIZE", "1").strip().lower()
    if flag in {"0", "false", "off", "no"}:
        return []
    method = os.environ.get("HOKUSAI_NOMBRE_BINARIZE_METHOD", "otsu").strip().lower()
    if method in {"", "none", "off"}:
        return []
    if method in {"fusion", "both", "multi"}:
        return ["otsu", "sauvola"]
    if method not in BINARIZE_METHODS:
        return ["otsu"]
    return [method]


def _binarize(gray_or_bgr: np.ndarray, method: str, *, page_label: str = "") -> np.ndarray:
    gray = _as_white_bg_gray(gray_or_bgr)
    if gray.size == 0:
        return gray.copy()
    if method == "sauvola":
        return _sauvola(gray)
    work = _blur_folio_token(gray, f"{page_label or 'folio reader'} ({method} binarization)")
    if method == "adaptive_gaussian":
        win = _odd_window(gray.shape, frac=0.62, minimum=15, maximum=39)
        out = cv2.adaptiveThreshold(
            work, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, win, 2
        )
        return _clean_binary(out)
    out = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return _clean_binary(out)


def _as_white_bg_gray(gray_or_bgr: np.ndarray) -> np.ndarray:
    if gray_or_bgr.ndim == 3:
        gray = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_or_bgr
    gray = gray.astype(np.uint8, copy=False)
    if float(gray.mean()) < 128.0:
        gray = 255 - gray
    return gray


def _odd_window(shape: tuple[int, int], frac: float, minimum: int, maximum: int) -> int:
    h, w = shape[:2]
    win = int(round(min(h, w) * frac))
    win = max(minimum, min(maximum, win))
    if win % 2 == 0:
        win += 1
    return max(3, win)


def _clean_binary(binary: np.ndarray) -> np.ndarray:
    black = (binary == 0).astype(np.uint8)
    if min(binary.shape[:2]) >= 18:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        black = cv2.morphologyEx(black, cv2.MORPH_OPEN, kernel, iterations=1)
    return np.where(black > 0, 0, 255).astype(np.uint8)


def _sauvola(gray: np.ndarray) -> np.ndarray:
    win = _odd_window(gray.shape, frac=0.72, minimum=15, maximum=41)
    src = gray.astype(np.float32)
    mean = cv2.boxFilter(src, ddepth=-1, ksize=(win, win), normalize=True, borderType=cv2.BORDER_REPLICATE)
    sqmean = cv2.boxFilter(src * src, ddepth=-1, ksize=(win, win), normalize=True, borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(sqmean - mean * mean, 0.0))
    threshold = np.clip(mean * (1.0 + 0.10 * (std / 128.0 - 1.0)) + 3.0, 0.0, 255.0)
    return _clean_binary(np.where(src <= threshold, 0, 255).astype(np.uint8))


# =============================================================================
# Pass-2a: Pass-1-guided margin-band folio localization + sequence verification
# =============================================================================
GUIDED_WORK_DPI = 150
GUIDED_PX_PER_MM = GUIDED_WORK_DPI / 25.4
# A book whose run cannot be established at the work resolution is read
# once more from finer pixels. There a halftone screen (dotted ornaments
# flanking a folio) breaks into dots thinner than any printed stroke, so an
# opening of this width removes it while the digits survive.
GUIDED_FALLBACK_DPI = 300
GUIDED_SCREEN_OPEN_MM = 0.25
GUIDED_MIN_MATCH_PAGES = 5
GUIDED_SEQ_CONF_FLOOR = 0.45


def _blur_folio_token(gray: np.ndarray, page_label: str = "") -> np.ndarray:
    """Apply the 3x3 binomial blur with reflect-101 borders."""
    try:
        return cv2.GaussianBlur(gray, (3, 3), 0)
    except cv2.error as exc:
        # The native Gaussian path can throw on a small, strided token ROI.
        # Keep the same kernel and uint8 rounding without calling it again.
        logging.getLogger(__name__).warning(
            "%s: using NumPy for folio GaussianBlur (shape=%s, dtype=%s, strides=%s): %s",
            page_label or "folio reader", gray.shape, gray.dtype, gray.strides, exc,
        )
        padded = np.pad(gray.astype(np.uint16), 1, mode="reflect")
        horizontal = padded[:, :-2] + 2 * padded[:, 1:-1] + padded[:, 2:]
        return ((horizontal[:-2] + 2 * horizontal[1:-1] + horizontal[2:] + 8) >> 4).astype(np.uint8)


def _remove_band_edge_components(dark: np.ndarray, top: bool, px_per_mm: float) -> None:
    """Clear paper-edge lines and shadows without clearing a strip of ink."""
    h, w = dark.shape
    # Allow for a small white wedge after deskew. A component must also extend
    # along the paper edge: half the usable span and longer than a folio glyph.
    edge = max(1, round(1.5 * px_per_mm))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        touches_horizontal = y <= edge if top else y + ch >= h - edge
        touches_vertical = x <= edge or x + cw >= w - edge
        horizontal = touches_horizontal and cw >= w * 0.5 and cw >= 5 * ch
        vertical = (touches_vertical and ch >= max(h * 0.5, 12 * px_per_mm)
                    and ch >= 5 * cw)
        if horizontal or vertical:
            region = dark[y:y + ch, x:x + cw]
            region[labels[y:y + ch, x:x + cw] == i] = 0


def _strip_rule_components(
    mask: np.ndarray, px_per_mm: float, min_h: float,
) -> np.ndarray | None:
    """Remove thin rules and T-bar ornaments bridging folios to headers."""
    n_cc, labels, cc_stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8,
    )
    if n_cc <= 2:
        return None
    digit_heights = [
        int(cc_stats[k, cv2.CC_STAT_HEIGHT])
        for k in range(1, n_cc)
        if cc_stats[k, cv2.CC_STAT_HEIGHT] >= min_h
        and cc_stats[k, cv2.CC_STAT_WIDTH] <= 2.5 * px_per_mm
    ]
    med_h = float(np.median(digit_heights)) if digit_heights else 0.0
    remove = []
    for k in range(1, n_cc):
        cx, cy, ccw, cch, carea = (int(v) for v in cc_stats[k])
        if ccw == 0 or cch == 0:
            continue
        is_h_rule = cch <= max(2.0, 0.8 * px_per_mm) and ccw >= 3.0 * px_per_mm
        comp = labels[cy:cy + cch, cx:cx + ccw] == k
        is_t_bar = (
            ccw >= 2.0 * px_per_mm
            and carea / (ccw * cch) <= 0.30
            and float(np.median(comp.sum(axis=0))) <= max(2.0, 0.6 * px_per_mm)
        )
        is_v_bar = (
            med_h > 0.0
            and ccw <= 1.2 * px_per_mm
            and cch >= max(2.8 * px_per_mm, 1.4 * med_h)
            and float(np.median(comp.sum(axis=1))) <= max(2.0, 0.7 * px_per_mm)
        )
        if is_h_rule or is_t_bar or is_v_bar:
            remove.append(k)
    if not remove:
        return None
    lut = np.zeros(n_cc, dtype=np.bool_)
    lut[remove] = True
    cleaned = mask.astype(np.uint8).copy()
    cleaned[lut[labels]] = 0
    return cleaned


def _suppress_screen(gray: np.ndarray, px_per_mm: float, open_mm: float) -> np.ndarray:
    """Whiten halftone screens, keeping strokes thicker than open_mm.

    A grayscale closing lifts every dark mark thinner than the kernel toward
    its surroundings: a screen turns pale while strokes stay dark. The
    original pixels are kept only where the closed image is still ink.
    """
    k = max(2, int(round(open_mm * px_per_mm)))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cleaned = gray.copy()
    cleaned[closed > min(ink_threshold(closed), 200)] = 255
    return cleaned


# Paper scatters this far (grey levels) below its bright end.
PAPER_GRAIN = 6


def _detect_band_tokens(
    gray_band: np.ndarray,
    y_offset: int,
    px_per_mm: float = GUIDED_PX_PER_MM,
    *,
    page_label: str = "",
    screen_open_mm: float = 0.0,
    cleaned_band: np.ndarray | None = None,
) -> list[tuple[float, float, float, float]]:
    """Extract candidate folio token boxes (x0, y0, x1, y1) in WORK_DPI output coords.

    Handles both normal white-margin pages and halftone/screened (網掛け)
    chapter-opening panels: any connected component larger than a folio token
    is re-binarized over its own dark-mask pixels with a darker threshold
    (min(Otsu(blob_pixels), median - 45)) so dark digits sitting on light gray
    screens split cleanly out of the tint panel.
    """
    bh, bw = gray_band.shape
    if bh < 4 or bw < 4:
        return []
    if screen_open_mm > 0:
        # Also search a copy with halftone dots erased; keep both so a thin
        # glyph the opening would remove is still found in the original.
        found = _detect_band_tokens(gray_band, y_offset, px_per_mm, page_label=page_label)
        cleaned = (cleaned_band if cleaned_band is not None
                   else _suppress_screen(gray_band, px_per_mm, screen_open_mm))
        for t in _detect_band_tokens(cleaned, y_offset, px_per_mm, page_label=page_label):
            if not any(_iou(Box(*t), Box(*f)) > 0.55 for f in found):
                found.append(t)
        return found

    thr = min(ink_threshold(gray_band), 215)
    bg = _uint8_percentile(gray_band, 90)
    if bg > 180.0:
        # A cut within the paper's own tones (a dim scan with a white wedge
        # left by deskew) takes the whole band for ink.
        thr = max(thr if thr < bg - PAPER_GRAIN else 0, int(max(100.0, bg - 38.0)))
    dark = (gray_band <= thr).astype(np.uint8)
    clear_shaded_paper(gray_band, dark, thr)

    _remove_band_edge_components(dark, y_offset == 0, px_per_mm)

    kx = max(3, int(round(1.4 * px_per_mm)))
    ky = max(1, int(round(0.4 * px_per_mm)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    joined = cv2.dilate(dark, kernel)
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)

    # Old-style 0, 1 and 2 stand only x-height tall.
    min_h = 0.8 * px_per_mm
    max_h = 11.5 * px_per_mm
    min_w = 0.6 * px_per_mm
    max_w = 16.0 * px_per_mm
    min_area = 6

    def _tighten_halftone_box(bx0: float, by0: float, bx1: float, by1: float) -> list[tuple[float, float, float, float]]:
        """Re-threshold a token box when it sits on a halftone/screened panel.

        A halftone screen whose connected blob stays below max_w/max_h skips
        the oversized-blob branch and leaves the box bloated with dots (e.g.
        13 mm wide around a 3.2 mm '88'). Smoothing suppresses the screen dots
        so adaptive background thresholding tightens the box onto the digits.
        """
        ix0 = max(0, int(np.floor(bx0)))
        iy0 = max(0, int(np.floor(by0 - y_offset)))
        ix1 = min(bw, int(np.ceil(bx1)))
        iy1 = min(bh, int(np.ceil(by1 - y_offset)))
        if ix1 - ix0 < 4 or iy1 - iy0 < 4:
            return [(bx0, by0, bx1, by1)]
        roi = gray_band[iy0:iy1, ix0:ix1]
        sm = _blur_folio_token(roi, page_label)
        fg, bg = _uint8_percentiles(sm, (5, 75))
        if not (140.0 <= bg <= 232.0 and (bg - float(sm.min())) >= 30.0 and (bg - fg) >= 25.0):
            return [(bx0, by0, bx1, by1)]
        sub_thr = bg - max(25.0, (bg - fg) * 0.45)
        sub_mask = (sm <= sub_thr).astype(np.uint8)
        if float(sub_mask.mean()) > 0.65:
            return [(bx0, by0, bx1, by1)]
        j2 = cv2.dilate(sub_mask, kernel)
        n2, _, st2, _ = cv2.connectedComponentsWithStats(j2, connectivity=8)
        tight: list[tuple[float, float, float, float]] = []
        for j in range(1, n2):
            rx, ry, rcw, rch, rarea = (int(v) for v in st2[j])
            if rarea < min_area or rch < min_h or rch > max_h or rcw < min_w or rcw > max_w:
                continue
            sub = sub_mask[ry:ry + rch, rx:rx + rcw]
            ys, xs = np.nonzero(sub)
            if xs.size < 4:
                continue
            tx0 = float(ix0 + rx + int(xs.min()))
            ty0 = float(y_offset + iy0 + ry + int(ys.min()))
            tx1 = float(ix0 + rx + int(xs.max()) + 1)
            ty1 = float(y_offset + iy0 + ry + int(ys.max()) + 1)
            tw, th = tx1 - tx0, ty1 - ty0
            if th < min_h or th > max_h or tw < min_w or tw > max_w:
                continue
            tight.append((tx0, ty0, tx1, ty1))
        if len(tight) == 1:
            # Dots bloat a box both ways. Same width at a lower height is a
            # number whose faint middle strokes fell under the finer cut.
            tx0, ty0, tx1, ty1 = tight[0]
            if tx1 - tx0 >= 0.85 * (bx1 - bx0) and ty1 - ty0 < 0.75 * (by1 - by0):
                return [(bx0, by0, bx1, by1)]
        return tight if tight else [(bx0, by0, bx1, by1)]

    tokens: list[tuple[float, float, float, float]] = []

    def _collect_from_mask(mask: np.ndarray, ox: int, oy: int) -> None:
        j2 = cv2.dilate(mask, kernel)
        n2, _, st2, _ = cv2.connectedComponentsWithStats(j2, connectivity=8)
        for j in range(1, n2):
            rx, ry, rcw, rch, rarea = (int(v) for v in st2[j])
            if rarea < min_area or rch < min_h or rch > max_h or rcw < min_w or rcw > max_w:
                continue
            sub = mask[ry:ry + rch, rx:rx + rcw]
            ys, xs = np.nonzero(sub)
            if xs.size < 4:
                continue
            tx0 = float(ox + rx + int(xs.min()))
            ty0 = float(oy + ry + int(ys.min()))
            tx1 = float(ox + rx + int(xs.max()) + 1)
            ty1 = float(oy + ry + int(ys.max()) + 1)
            tw, th = tx1 - tx0, ty1 - ty0
            if th < min_h or th > max_h or tw < min_w or tw > max_w:
                continue
            tokens.extend(_tighten_halftone_box(tx0, ty0, tx1, ty1))

    for i in range(1, n):
        x, y, cw, ch, area = (int(v) for v in stats[i])
        if area < min_area:
            continue
        if ch > max_h or cw > max_w:
            # Oversized blob: check for dark digits printed over a lighter
            # halftone/screened background (網掛け) by re-binarizing the blob's
            # own foreground pixels with a darker threshold.
            roi = gray_band[y:y + ch, x:x + cw]
            roi_mask = dark[y:y + ch, x:x + cw] > 0
            vals = roi[roi_mask]
            if vals.size >= 16:
                v_med = float(np.median(vals))
                v_min = float(vals.min())
                if v_med - v_min >= 40.0:
                    o_val, _ = cv2.threshold(
                        vals.reshape(-1, 1), 0, 255,
                        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                    )
                    sub_thr = min(float(o_val), v_med - 45.0)
                    sub_dark = ((roi <= sub_thr) & roi_mask).astype(np.uint8)
                    _collect_from_mask(sub_dark, x, y_offset + y)
                    continue
            cleaned = _strip_rule_components(roi_mask, px_per_mm, min_h)
            if cleaned is not None:
                _collect_from_mask(cleaned, x, y_offset + y)
            continue
        if ch < min_h or cw < min_w:
            continue
        sub = dark[y:y + ch, x:x + cw]
        if cw > 3.0 * px_per_mm:
            cleaned = _strip_rule_components(sub, px_per_mm, min_h)
            if cleaned is not None:
                _collect_from_mask(cleaned, x, y_offset + y)
                continue
        ys, xs = np.nonzero(sub)
        if xs.size < 4:
            continue
        tx0 = float(x + int(xs.min()))
        ty0 = float(y_offset + y + int(ys.min()))
        tx1 = float(x + int(xs.max()) + 1)
        ty1 = float(y_offset + y + int(ys.max()) + 1)
        tw, th = tx1 - tx0, ty1 - ty0
        if th < min_h or th > max_h or tw < min_w or tw > max_w:
            continue
        tokens.extend(_tighten_halftone_box(tx0, ty0, tx1, ty1))

    if len(tokens) > 1:
        deduped: list[tuple[float, float, float, float]] = []
        for t in sorted(tokens, key=lambda b: (b[1], b[0], (b[2] - b[0]) * (b[3] - b[1]))):
            tb = Box(*t)
            if any(_iou(tb, Box(*k)) > 0.55 for k in deduped):
                continue
            deduped.append(t)
        return deduped
    return tokens


def _solid_glyph(img: np.ndarray, y_off: float, box) -> bool:
    """True when the box holds printed strokes, not halftone grain or a gradient.

    A printed figure has one connected stroke spanning most of the box height
    and strokes thick enough to survive a 2x2 opening. Screen dots and
    show-through are many isolated specks; both tests fail on them.
    """
    x0, y0, x1, y1 = box
    r0 = max(0, int(np.floor(y0 - y_off)) - 1)
    r1 = min(img.shape[0], int(np.ceil(y1 - y_off)) + 1)
    c0 = max(0, int(np.floor(x0)) - 1)
    c1 = min(img.shape[1], int(np.ceil(x1)) + 1)
    c = img[r0:r1, c0:c1]
    if c.size == 0 or min(c.shape) < 3:
        return True
    t, _ = cv2.threshold(c, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    bg = _uint8_percentile(c, 90)
    dark = (c <= min(t, bg - 40)).astype(np.uint8)
    if not dark.any():
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if stats[1:, 3].max() < 0.35 * (r1 - r0 - 2):
        return False
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return opened.sum() >= 0.05 * dark.sum()


def _token_crop(
    strip: np.ndarray,
    y_off: int,
    box: tuple[float, float, float, float],
) -> np.ndarray:
    """Pad by token height so wide numbers do not pull in extra clutter."""
    x0, y0, x1, y1 = box
    th = max(1.0, y1 - y0)
    pad_x = max(3, int(round(th * 0.45)))
    pad_y = max(2, int(round(th * 0.35)))
    cx0 = max(0, int(np.floor(x0)) - pad_x)
    cy0 = max(0, int(np.floor(y0 - y_off)) - pad_y)
    cx1 = min(strip.shape[1], int(np.ceil(x1)) + pad_x)
    cy1 = min(strip.shape[0], int(np.ceil(y1 - y_off)) + pad_y)
    return strip[cy0:cy1, cx0:cx1]


def _extract_page_fast(
    pdf, page_index: int, source_path: str, p, *, grayscale: bool = False,
) -> np.ndarray:
    """Fast raw JPEG extraction matching source.load_single + orient; falls back safely."""
    from .source import load_single, orient

    if pdf is not None:
        try:
            import pikepdf

            pg = pdf.pages[page_index]
            xobjs = pg.Resources.get("/XObject")
            if xobjs is not None and len(xobjs) == 1:
                obj = next(iter(xobjs.values()))
                if obj.get("/Filter") == pikepdf.Name("/DCTDecode"):
                    raw = bytes(obj.read_raw_bytes())
                    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
                    img = cv2.imdecode(np.frombuffer(raw, np.uint8), flag)
                    if img is not None:
                        rot = int(pg.get("/Rotate", 0)) % 360
                        if rot == 90:
                            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                        elif rot == 180:
                            img = cv2.rotate(img, cv2.ROTATE_180)
                        elif rot == 270:
                            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        img = orient(img, p.source)
                        m = p.margin
                        if m and m.page_w and m.page_h:
                            if abs(img.shape[1] - m.page_w) <= 2 and abs(img.shape[0] - m.page_h) <= 2:
                                return img
        except Exception:
            pass
    img, _ = load_single(source_path, page_index)
    img = orient(img, p.source)
    if grayscale and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _extract_page_bgr_fast(pdf, page_index: int, source_path: str, p) -> np.ndarray:
    return _extract_page_fast(pdf, page_index, source_path, p, grayscale=False)


def _extract_page_gray_fast(pdf, page_index: int, source_path: str, p) -> np.ndarray:
    return _extract_page_fast(pdf, page_index, source_path, p, grayscale=True)


def _clear_unlocated_nombre(p, *, keep_roman: bool = True) -> None:
    """Drop a stale nombre on a page where the guided pass found no folio.

    Only called for unverified sources (None / "geom"): their page_number /
    nombre_text are leftovers of an earlier heuristic run and showed up as
    one-page outliers in otherwise continuous sequences. Roman front-matter
    numerals that agree with their text are kept.
    """
    p.margin.nombre_box = None
    p.margin.nombre_source = None
    is_roman = bool(
        keep_roman and p.nombre_text and parse_roman(p.nombre_text) == p.page_number
        and parse_numeral(p.nombre_text) is None
    )
    if not is_roman:
        p.page_number = p.page_number_source = None
        p.nombre_text = None


def _spaced_glyphs(strip, y_off, box):
    """Extract separated, similarly tall glyphs from a single baseline."""
    x, y, right, bottom = map(round, box)
    crop = strip[y-y_off:bottom-y_off, x:right]
    if min(crop.shape) < 4:
        return []
    _, mask = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    edges = np.flatnonzero(np.diff(np.r_[False, mask.any(axis=0), False]))
    if not 4 <= len(edges) <= 12:
        return []
    glyphs = []
    for left, end in edges.reshape(-1, 2):
        part = mask[:, left:end]
        rows = np.flatnonzero(part.any(axis=1))
        height = rows[-1] - rows[0] + 1
        if height < 0.75 * len(mask) or end - left > 0.85 * height:
            return []
        # Average grayscale strokes retain details lost in the segmentation mask.
        ink = 255 - crop[rows[0]:rows[-1]+1, left:end]
        glyphs.append(cv2.resize(ink, (10, 24), interpolation=cv2.INTER_AREA))
    return glyphs


def _read_spaced_pages(records, offset, rec):
    """Learn per-digit shapes only from independent, sequence-verified OCR."""
    samples = {}
    padded_widths = []
    for p, strip, y_off, box, confirmed, _ in records:
        if not confirmed or not (p.nombre_text or "").isascii() or not p.nombre_text.isdigit():
            continue
        parts = _spaced_glyphs(strip, y_off, box)
        if len(parts) == len(p.nombre_text):
            if p.nombre_text.startswith("0"):
                padded_widths.append(len(parts))
            for char, glyph in zip(p.nombre_text, parts):
                samples.setdefault(char, []).append(glyph)
    exemplars = {c: np.stack(items).astype(np.float32) / 255
                 for c, items in samples.items() if len(items) >= 2}
    if len(exemplars) < 5:
        return 0
    added = 0
    for p, strip, y_off, box, confirmed, neighbors in records:
        if confirmed or p.page_number is not None:
            continue
        # Join same-height fragments only when their baselines and gaps agree.
        x, y, right, bottom = box
        height = bottom - y
        line = [b for b in neighbors if abs(b[1]-y) <= height*.2
                and abs(b[3]-bottom) <= height*.2]
        group = [box]
        for b in sorted(line, reverse=True):
            if 0 < group[0][0]-b[2] <= height:
                group.insert(0, b)
        for b in sorted(line):
            if 0 < b[0]-group[-1][2] <= height:
                group.append(b)
        merged = (group[0][0], min(b[1] for b in group),
                  group[-1][2], max(b[3] for b in group))
        parts = _spaced_glyphs(strip, y_off, merged)
        digits = []
        for part in parts:
            scores = sorted((float(np.min(np.mean(np.abs(bank - part / 255.0),
                                                   axis=(1, 2)))), c)
                            for c, bank in exemplars.items())
            if scores[0][0] > .19:
                break
            if scores[1][0] - scores[0][0] < .012:
                # In fixed-width padded folios, an independent single-digit
                # OCR read can disambiguate a narrow 8 from a similar 0.
                if padded_widths.count(len(parts)) < 4:
                    break
                glyph = np.pad(255 - cv2.resize(part, (15, 24)), 5, constant_values=255)
                char, conf = rec.predict(glyph, None)
                if char != scores[0][1] or conf < GUIDED_SEQ_CONF_FLOOR:
                    break
            digits.append(scores[0][1])
        text = "".join(digits)
        if text and len(text) == len(parts) and int(text) == p.source.page_index + offset:
            old = p.margin.nombre_box
            sx = old.width / (right-x)
            sy = old.height / height
            p.margin.nombre_box = Box(old.x0+(merged[0]-x)*sx, old.y0+(merged[1]-y)*sy,
                                      old.x1+(merged[2]-right)*sx, old.y1+(merged[3]-bottom)*sy)
            p.page_number, p.nombre_text, p.page_number_source = int(text), text, "folio"
            added += 1
    return added


def _read_inverted_tabs(records, rec, max_v):
    """Read central light digits on a screened tab at the agreed folio position."""
    from collections import defaultdict

    votes = defaultdict(list)
    for p, strip, y_off, box, _, _ in records:
        if p.page_number is not None:
            continue
        x, y, right, bottom = map(round, box)
        tab = strip[y-y_off:bottom-y_off, x:right]
        h, w = tab.shape
        if h < 16 or w < 10 or np.median(tab) > 215:
            continue
        core = 255 - tab[round(.29*h):round(.72*h), round(.08*w):round(.92*w)]
        smooth = cv2.GaussianBlur(core, (3, 3), .75)
        lo, hi = np.percentile(smooth, (3, 75))
        if hi - lo < 12:
            continue
        contrast = np.uint8(np.clip((smooth-lo)*255/(hi-lo), 0, 255))
        text, conf = rec.predict(contrast, "otsu")
        value = parse_numeral(text)
        if value and value <= max_v and conf >= GUIDED_SEQ_CONF_FLOOR:
            votes[value-p.source.page_index].append((p, text, value))
    ranked = sorted(votes.values(), key=len, reverse=True)
    if (not ranked or len(ranked[0]) < 6 or
            (len(ranked) > 1 and len(ranked[0]) < 2*len(ranked[1])) or
            len({p.source.page_index % 2 for p, _, _ in ranked[0]}) < 2):
        return 0
    for p, text, value in ranked[0]:
        p.page_number, p.nombre_text, p.page_number_source = value, text, "inverted_folio"
    return len(ranked[0])


def _to_roman(n: int) -> str:
    """Convert a positive integer (1..3999) to lowercase canonical Roman numeral."""
    if n <= 0 or n >= 4000:
        return ""
    table = (
        (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
        (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
    )
    out: list[str] = []
    rem = n
    for v, sym in table:
        while rem >= v:
            out.append(sym)
            rem -= v
    return "".join(out)


def _parse_roman_token(text: str) -> tuple[int, str, bool, bool] | None:
    """Parse ONNX output as a lowercase Roman numeral, allowing '1'<->'i' confusion.

    Returns (value, canonical_roman, is_canonical, has_explicit_roman_char) or None.
    """
    if not text:
        return None
    s = "".join(text.split()).lower()
    if not s or len(s) > 8 or any(c not in "ivx1" for c in s):
        return None
    has_roman_char = any(c in "ivx" for c in s)
    norm = s.replace("1", "i")
    val = parse_roman(norm)
    if val is None or val <= 0 or val > 50:
        return None
    canonical = _to_roman(val)
    return val, canonical, (norm == canonical), has_roman_char


def _detect_thin_roman_tokens(
    strip: np.ndarray,
    y_off: int,
    mcx_mm: float,
    mcy_mm: float,
    px_per_mm: float = GUIDED_PX_PER_MM,
) -> list[tuple[float, float, float, float]]:
    """Detect narrow folio tokens (such as single 'i') near the consensus slot."""
    sh, sw = strip.shape
    cx = int(round(mcx_mm * px_per_mm))
    cy = int(round(mcy_mm * px_per_mm)) - y_off
    rx = int(round(14.0 * px_per_mm))
    ry = int(round(8.0 * px_per_mm))
    x0, x1 = max(0, cx - rx), min(sw, cx + rx)
    y0, y1 = max(0, cy - ry), min(sh, cy + ry)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []

    thr = min(ink_threshold(strip), 215)
    bg = _uint8_percentile(strip, 90)
    patch = strip[y0:y1, x0:x1]
    if bg > 180.0:
        dark = (patch <= max(float(thr), bg - 38.0)).astype(np.uint8)
    else:
        dark = (patch <= thr).astype(np.uint8)

    kx = max(2, int(round(0.8 * px_per_mm)))
    ky = max(2, int(round(0.6 * px_per_mm)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    joined = cv2.dilate(dark, kernel)
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)

    # Old-style 0, 1 and 2 stand only x-height tall.
    min_h = 0.8 * px_per_mm
    max_h = 11.5 * px_per_mm
    min_w = 0.2 * px_per_mm
    max_w = 16.0 * px_per_mm
    out: list[tuple[float, float, float, float]] = []
    for i in range(1, n):
        bx, by, cw, ch, area = (int(v) for v in stats[i])
        if area < 4 or ch < min_h or ch > max_h or cw < min_w or cw > max_w:
            continue
        sub = dark[by:by + ch, bx:bx + cw]
        ys, xs = np.nonzero(sub)
        if xs.size < 4:
            continue
        tx0 = float(x0 + bx + int(xs.min()))
        ty0 = float(y_off + y0 + by + int(ys.min()))
        tx1 = float(x0 + bx + int(xs.max()) + 1)
        ty1 = float(y_off + y0 + by + int(ys.max()) + 1)
        tw, th = tx1 - tx0, ty1 - ty0
        if min_h <= th <= max_h and min_w <= tw <= max_w:
            out.append((tx0, ty0, tx1, ty1))
    return out


# How far a numeral may stand off the edge (or centre) and the baseline its
# neighbours share; the paper shifts sideways about 1 mm from page to page.
FOLIO_SLOT_TOL_X_MM = 1.2
FOLIO_SLOT_TOL_Y_MM = 0.8


def _expand_to_word(strip, y_off, box):
    """Grow a one-glyph box to the whole numeral on its baseline.

    Wide-set Roman folios ("i i i", "i v") are often tokenized glyph by
    glyph; the outer-edge alignment needs the full word. Extends left/right
    across ink columns while gaps stay below ~1.25 x glyph height, then
    re-fits the vertical extent (keeps the dots of "i"). For "v" or "x" the
    glyph height is only an x-height, and the parentheses of "(v)" stand
    about that far off the numeral; they belong to the folio's outer edge.
    """
    x0, y0, x1, y1 = box
    th = max(2.0, y1 - y0)
    r0 = max(0, int(np.floor(y0 - y_off - 0.45 * th)))
    r1 = min(strip.shape[0], int(np.ceil(y1 - y_off + 0.1 * th)))
    c0 = max(0, int(np.floor(x0 - 4 * th)))
    c1 = min(strip.shape[1], int(np.ceil(x1 + 4 * th)))
    win = strip[r0:r1, c0:c1]
    if win.size == 0 or r1 - r0 < 3:
        return box
    _, mask = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if win.std() < 8:
        return box
    cols = mask.any(axis=0)
    gap_max = max(2, int(round(1.25 * th)))
    left = max(0, int(np.floor(x0)) - c0)
    right = min(mask.shape[1] - 1, int(np.ceil(x1)) - c0)
    gap = 0
    j = left - 1
    while j >= 0 and gap <= gap_max:
        if cols[j]:
            left, gap = j, 0
        else:
            gap += 1
        j -= 1
    gap = 0
    j = right + 1
    while j < mask.shape[1] and gap <= gap_max:
        if cols[j]:
            right, gap = j, 0
        else:
            gap += 1
        j += 1
    if (right - left + 1) > 6 * th:      # swallowed neighbouring text: keep as is
        return box
    rows = np.flatnonzero(mask[:, left:right + 1].any(axis=1))
    if rows.size == 0:
        return box
    return (
        float(min(x0, c0 + left)),
        float(min(y0, r0 + rows[0] + y_off)),
        float(max(x1, c0 + right + 1)),
        float(max(y1, r0 + rows[-1] + 1 + y_off)),
    )


def _word_in_folio_slot(strip, y_off, boxes, peers, numeral: str, px_per_mm: float):
    """The one printed word standing where the neighbours carry their numeral.

    For a page inside a verified Roman run whose own numeral was not read: "v"
    is too small for the recognizer in some books, and a wide-set "i i i" is
    read stroke by stroke. `peers` are the numerals taken on the pages of the
    same parity. The word must share their baseline and one of their edges (or
    their centre) and be no larger than the expected numeral can be.
    """
    if len(peers) < 2:
        return None
    ref = np.median(np.asarray(peers, dtype=float), axis=0)
    ref_h = float(max(p[3] - p[1] for p in peers))
    words: list[tuple[float, float, float, float]] = []
    for box in boxes:
        x0, y0, x1, y1 = word = _expand_to_word(strip, y_off, box)
        w, h = x1 - x0, y1 - y0
        off_x = min(abs(x0 - ref[0]), abs(x1 - ref[2]), abs((x0 + x1 - ref[0] - ref[2]) / 2.0))
        if (off_x > FOLIO_SLOT_TOL_X_MM * px_per_mm
                or abs(y1 - ref[3]) > FOLIO_SLOT_TOL_Y_MM * px_per_mm
                or not 0.5 * ref_h <= h <= 1.3 * ref_h or w > 1.2 * ref_h * len(numeral)):
            continue
        if not any(_iou(Box(*word), Box(*o)) > 0.5 for o in words):
            words.append(word)
    return words[0] if len(words) == 1 else None


def _read_roman_front_matter(
    pages: list,
    page_tokens: list[dict],
    band_grays_cache: dict[int, tuple[np.ndarray, np.ndarray]],
    band_by_parity: dict[int, str],
    centers: dict[int, tuple[float, float]],
    rec: _Recognizer,
    px_per_mm: float = GUIDED_PX_PER_MM,
) -> int:
    """Detect and sequence-verify Roman folio runs near the body folio slot.

    Roman runs live wherever the Arabic folios do not: front matter, and
    back matter such as an index or a horizontally set reference section
    that counts down from the back cover. Each run is a straight line
    value = sign * page_index + offset with sign +1 or -1.
    """
    import difflib
    from collections import defaultdict

    def arabic(p):
        return (
            p.page_number is not None
            and p.page_number_source == "folio"
            and parse_numeral(p.nombre_text or "") is not None
        )

    arabic_idx = sorted(p.source.page_index for p in pages if arabic(p))
    if not arabic_idx or not centers:
        return 0
    first_arabic, last_arabic = arabic_idx[0], arabic_idx[-1]

    cands_by_idx: dict[int, list[tuple[float, float, tuple[float, float, float, float], list[tuple[str, float]]]]] = {}
    pages_by_idx = {p.source.page_index: (p, pt) for p, pt in zip(pages, page_tokens)}

    for idx, (p, pt) in pages_by_idx.items():
        if first_arabic <= idx <= last_arabic or arabic(p):
            continue
        if p.blank or not p.margin or p.margin.nombre_source == "manual" or pt["box_M"] is None:
            continue
        if idx not in band_grays_cache:
            continue
        page_cands = []
        # Both slots: the parity of a back-matter run may differ from the body's.
        for par in sorted(centers, key=lambda q: q != idx % 2):
            band = band_by_parity[par]
            mcx, mcy = centers[par]
            strip = band_grays_cache[idx][0 if band == "top" else 1]
            y_off = 0 if band == "top" else pt["bot_y0"]
            if strip.size == 0:
                continue
            boxes: list[tuple[float, float, float, float]] = []
            for box in pt[band]:
                cx_mm = (box[0] + box[2]) / 2.0 / px_per_mm
                cy_mm = (box[1] + box[3]) / 2.0 / px_per_mm
                if abs(cx_mm - mcx) <= 14.0 and abs(cy_mm - mcy) <= 8.0:
                    boxes.append(box)
            for tbox in _detect_thin_roman_tokens(strip, y_off, mcx, mcy, px_per_mm):
                tb = Box(*tbox)
                if not any(_iou(tb, Box(*b)) > 0.55 for b in boxes):
                    boxes.append(tbox)
            for box in boxes:
                bx0, by0, bx1, by1 = box
                th = max(1.0, by1 - by0)
                pad_x = max(4, int(round(th * 0.45)))
                pad_y = max(2, int(round(th * 0.35)))
                cx0 = max(0, int(np.floor(bx0)) - pad_x)
                cy0 = max(0, int(np.floor(by0 - y_off)) - pad_y)
                cx1 = min(strip.shape[1], int(np.ceil(bx1)) + pad_x)
                cy1 = min(strip.shape[0], int(np.ceil(by1 - y_off)) + pad_y)
                crop = strip[cy0:cy1, cx0:cx1]
                if crop.size == 0:
                    continue
                methods = [None, "otsu", "sauvola"]
                badge = _badge_interior(crop)
                if badge is not None:
                    methods.append("badge")
                readings = [rec.predict(crop, meth, badge=badge if meth == "badge" else None) for meth in methods]
                cx_mm = (bx0 + bx1) / 2.0 / px_per_mm
                cy_mm = (by0 + by1) / 2.0 / px_per_mm
                page_cands.append((abs(cx_mm - mcx), abs(cy_mm - mcy), box, readings, band))
        if page_cands:
            cands_by_idx[idx] = page_cands

    if not cands_by_idx:
        return 0

    votes: dict[tuple[int, int], dict[int, tuple[float, bool]]] = defaultdict(dict)
    for idx, page_cands in cands_by_idx.items():
        for dx, dy, _, readings, _ in page_cands:
            if dx > 10.0 or dy > 6.0:
                continue
            for txt, conf in readings:
                if conf < 0.50:
                    continue
                parsed = _parse_roman_token(txt)
                if parsed is None:
                    continue
                val, _, is_canon, has_rom = parsed
                if not is_canon:
                    continue
                for sign in (1, -1):
                    key = (sign, val - sign * idx)
                    d = dx + dy
                    prev = votes[key].get(idx)
                    if prev is None or d < prev[0] or (d == prev[0] and has_rom and not prev[1]):
                        votes[key][idx] = (d, (prev[1] if prev else False) or has_rom)

    runs = []
    for (sign, off), pg_map in votes.items():
        n_rom = sum(1 for _, hr in pg_map.values() if hr)
        if len(pg_map) < 3 or n_rom < 2:
            continue
        # A single numeral read twice does not tell the direction.
        vals = {sign * i + off for i in pg_map}
        if len(vals) < 3:
            continue
        runs.append((len(pg_map), n_rom, sign, off, pg_map))
    if not runs:
        return 0
    runs.sort(key=lambda t: (t[0], t[1]), reverse=True)

    def segment(idxs):
        lo, hi = min(idxs), max(idxs)
        return lo, hi

    accepted = []
    for i, (cnt, nr, sign, off, pg_map) in enumerate(runs):
        lo, hi = segment(pg_map)
        if any(not (hi < alo or lo > ahi) for _, _, alo, ahi, _ in accepted):
            continue
        rival = any(
            j != i and c2 == cnt and not (hi < min(m2) or lo > max(m2))
            for j, (c2, _, _, _, m2) in enumerate(runs)
        )
        if rival:
            continue
        accepted.append((sign, off, lo, hi, pg_map))

    added = 0
    taken: set[int] = set()
    for sign, off, lo, hi, _ in accepted:
        if hi < first_arabic:
            lo_idx, hi_idx = max(0, lo - 2), min(first_arabic - 1, hi + 2)
        else:
            lo_idx, hi_idx = max(last_arabic + 1, lo - 2), hi + 2
        # Inner pages first, then outward from each end. Outside the run a
        # page lost from the scan leaves a gap, so a clear numeral that keeps
        # the order is taken there even if it is not the next value.
        order = [(i, None) for i in range(max(lo_idx, lo), min(hi_idx, hi) + 1)]
        order += [(i, "before") for i in range(lo - 1, lo_idx - 1, -1)]
        order += [(i, "after") for i in range(hi + 1, hi_idx + 1)]
        bound = {"before": sign * lo + off, "after": sign * hi + off}
        placed: dict[int, tuple[str, tuple[float, float, float, float]]] = {}
        for idx, side in order:
            expected_v = sign * idx + off
            if idx in taken or idx not in cands_by_idx:
                continue
            p, pt = pages_by_idx[idx]
            if side is not None and not (0 < expected_v <= 50):
                expected_v = 0
            elif not (0 < expected_v <= 50):
                continue
            if side is not None:
                gap = []
                for dx, dy, box, readings, band in cands_by_idx[idx]:
                    if dx > 5.0 or dy > 3.0:
                        continue
                    for txt, conf in readings:
                        parsed = _parse_roman_token(txt)
                        if parsed is None or not parsed[2] or not parsed[3] or conf < 0.9:
                            continue
                        v = parsed[0]
                        smaller = (side == "before") == (sign > 0)
                        if (v < bound[side]) if smaller else (v > bound[side]):
                            gap.append((abs(v - expected_v), dx + dy, -conf, v))
                if gap and not any(
                    _parse_roman_token(t) is not None and _parse_roman_token(t)[0] == expected_v
                    for _, _, _, rd, _ in cands_by_idx[idx] for t, _ in rd
                ):
                    expected_v = min(gap)[3]
                if expected_v <= 0:
                    continue
                bound[side] = expected_v
            exp_str = _to_roman(expected_v)

            exact_hits = []
            fuzzy_hits = []
            for dx, dy, box, readings, band in cands_by_idx[idx]:
                if dx > 12.0 or dy > 6.0:
                    continue
                for txt, conf in readings:
                    s = "".join(txt.split()).lower().replace("1", "i")
                    parsed = _parse_roman_token(txt)
                    if parsed is not None and parsed[2] and parsed[0] == expected_v and conf >= 0.45:
                        exact_hits.append((dx + dy, -conf, box, band))
                    elif dx <= 5.0 and dy <= 3.0 and s and all(c in "ivx" for c in s):
                        sim = difflib.SequenceMatcher(None, exp_str, s).ratio()
                        if (sim >= 0.66 and conf >= 0.45) or (expected_v == 1 and s == "i" and conf >= 0.35):
                            fuzzy_hits.append((dx + dy, -sim, -conf, box, band))

            if exact_hits:
                exact_hits.sort(key=lambda t: t[:2])
                chosen_box, band = exact_hits[0][2], exact_hits[0][3]
            elif fuzzy_hits:
                fuzzy_hits.sort(key=lambda t: t[:3])
                chosen_box, band = fuzzy_hits[0][3], fuzzy_hits[0][4]
            else:
                continue
            strip = band_grays_cache[idx][0 if band == "top" else 1]
            y_off = 0 if band == "top" else pt["bot_y0"]
            chosen_box = _expand_to_word(strip, y_off, chosen_box)

            A = pt["box_M"]
            sx, tx = float(A[0, 0]), float(A[0, 2])
            sy, ty = float(A[1, 1]), float(A[1, 2])
            p.margin.nombre_box = Box(
                (chosen_box[0] - tx) / sx,
                (chosen_box[1] - ty) / sy,
                (chosen_box[2] - tx) / sx,
                (chosen_box[3] - ty) / sy,
            )
            p.margin.nombre_source = "folio"
            p.page_number = expected_v
            p.nombre_text = exp_str
            p.page_number_source = "folio_roman"
            taken.add(idx)
            added += 1
            placed[idx] = (band, chosen_box)

        for idx in range(max(lo_idx, lo), min(hi_idx, hi) + 1):
            value = sign * idx + off
            if idx in placed or idx in taken or idx not in cands_by_idx or not 0 < value <= 50:
                continue
            same_side = [placed[i] for i in placed if i % 2 == idx % 2]
            if not same_side:
                continue
            band = same_side[0][0]
            p, pt = pages_by_idx[idx]
            y_off = 0 if band == "top" else pt["bot_y0"]
            word = _word_in_folio_slot(
                band_grays_cache[idx][0 if band == "top" else 1], y_off,
                [c[2] for c in cands_by_idx[idx] if c[4] == band],
                [b for bd, b in same_side if bd == band], _to_roman(value), px_per_mm,
            )
            if word is None:
                continue
            A = pt["box_M"]
            sx, tx = float(A[0, 0]), float(A[0, 2])
            sy, ty = float(A[1, 1]), float(A[1, 2])
            p.margin.nombre_box = Box((word[0] - tx) / sx, (word[1] - ty) / sy,
                                      (word[2] - tx) / sx, (word[3] - ty) / sy)
            p.margin.nombre_source = "folio"
            p.page_number = value
            p.nombre_text = _to_roman(value)
            p.page_number_source = "folio_roman"
            taken.add(idx)
            added += 1

    return added


# Search the reference reader's ±300-page range, using one-based physical pages.
def _is_folio_in_frame(
    strip: Optional[np.ndarray],
    y_offset: int,
    box: Box,
    px_per_mm: float,
) -> bool:
    """Return True if the folio box sits inside a gray/halftone frame or dark badge."""
    if strip is None or strip.ndim != 2:
        return False
    sh, sw = strip.shape
    pad = max(2, int(round(1.5 * px_per_mm)))
    x0 = max(0, int(np.floor(box.x0)) - pad)
    y0 = max(0, int(np.floor(box.y0 - y_offset)) - pad)
    x1 = min(sw, int(np.ceil(box.x1)) + pad)
    y1 = min(sh, int(np.ceil(box.y1 - y_offset)) + pad)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return False
    ix0 = max(x0, int(np.floor(box.x0))) - x0
    iy0 = max(y0, int(np.floor(box.y0 - y_offset))) - y0
    ix1 = min(x1, int(np.ceil(box.x1))) - x0
    iy1 = min(y1, int(np.ceil(box.y1 - y_offset))) - y0
    roi = strip[y0:y1, x0:x1]
    ring = np.ones(roi.shape, dtype=bool)
    if ix1 > ix0 and iy1 > iy0:
        ring[iy0:iy1, ix0:ix1] = False
    ring_vals = roi[ring]
    if ring_vals.size < 16:
        return False
    # Gray/halftone frame or dark badge surrounding the digits has substantial non-white ink.
    return float(np.mean(ring_vals <= 225)) >= 0.25


GUIDED_MAX_SHIFT = 300
# The missing-observation model lets an unprinted or unreadable page pass
# through the sequence without rewarding a wholly unsupported shift.
GUIDED_MISSING_LOGP = -13.8
# On the eleven-book ledger a token in the folio slot of a page without a
# folio never scored its expected number above 2e-5, while faint true folios
# scored 0.02 and up; the floor sits between with a wide margin.
GUIDED_MATCH_PROBABILITY = 0.01
# The reread searches a wider window outside the primary tokens, so it asks
# for the expected number to outweigh every other reading of the token.
GUIDED_REREAD_PROBABILITY = 0.5


def _best_folio_shifts(scores: np.ndarray, shifts: np.ndarray) -> tuple[np.ndarray, int]:
    """Return the best piecewise-constant path and best constant shift.

    Rows are in physical order. Each state's evidence is the sum of its even
    and odd observations over a segment. One shared path lets a missing leaf
    change the mapping for both parities at the same physical boundary.
    """
    constant = int(shifts[np.argmax(scores.sum(axis=0))])
    best = scores[0].copy()
    back = np.empty(scores.shape, dtype=np.intp)
    states = np.arange(len(shifts))
    # Large renumberings need evidence across a substantial part of the book.
    # A fixed, small cost can be overwhelmed by the same missing leading
    # glyph repeated across an entire range of printed numbers.
    restart_cost = 100.0 + 3.0 * len(scores)
    for i, row in enumerate(scores[1:], 1):
        # With the missing log probability above, even two perfect pages
        # cannot pay for a round trip. Give ±1/±2 changes (missing sheets)
        # a lower cost than renumbering, which requires sustained evidence.
        strongest = int(np.argmax(best))
        updated = best.copy()
        previous = states.copy()
        for delta, cost in ((-2, 22.0), (-1, 20.0), (1, 20.0), (2, 22.0)):
            src = slice(max(0, -delta), min(len(shifts), len(shifts) - delta))
            dest = slice(max(0, delta), min(len(shifts), len(shifts) + delta))
            better = best[src] - cost > updated[dest]
            updated[dest][better] = best[src][better] - cost
            previous[dest][better] = states[src][better]
        better = best[strongest] - restart_cost > updated
        updated[better] = best[strongest] - restart_cost
        previous[better] = strongest
        back[i] = previous
        best = updated + row

    path = np.empty(len(scores), dtype=np.intp)
    state = int(np.argmax(best))
    for row in range(len(scores) - 1, -1, -1):
        path[row] = shifts[state]
        if row > 0:
            state = back[row, state]
    return path, constant


@dataclass(frozen=True)
class _SequenceCandidate:
    box: Box
    probabilities: np.ndarray
    region_point: tuple[float, float]


@dataclass(frozen=True)
class _FolioRegion:
    center: np.ndarray

    def distance(self, point: tuple[float, float]) -> float:
        # Reference reader's scan tolerances as fractions of paper width/height.
        x, y = np.abs(np.asarray(point) - self.center) / (0.03, 0.025)
        return float(x * x + y * y) if x <= 1.0 and y <= 1.0 else float("inf")


def _folio_region(points: list[tuple[float, float]]) -> _FolioRegion | None:
    """Choose the location with the most overlapping per-page windows."""
    if not points:
        return None
    xy = np.asarray(points)
    tolerances = np.array([0.03, 0.025])
    # Evaluate containment of actual matches, once per page. The median of the
    # winning neighborhood locates the center without giving outliers a vote.
    counts = np.fromiter(
        (np.count_nonzero(np.all(np.abs(xy - point) <= tolerances, axis=1))
         for point in xy),
        dtype=np.intp, count=len(xy),
    )
    seed = xy[np.argmax(counts)]
    local = xy[np.all(np.abs(xy - seed) <= tolerances, axis=1)]
    return _FolioRegion(np.median(local, axis=0))


def _additional_folio_regions(
    points: list[tuple[float, float]], primary: _FolioRegion | None,
) -> list[_FolioRegion]:
    """Find other recurring slots, for example at chapter openings."""
    regions = []
    while primary is not None:
        points = [point for point in points if not np.isfinite(primary.distance(point))]
        if len(points) < GUIDED_MIN_MATCH_PAGES:
            break
        primary = _folio_region(points)
        if sum(np.isfinite(primary.distance(point)) for point in points) < GUIDED_MIN_MATCH_PAGES:
            break
        regions.append(primary)
    return regions


def _folio_separated_from_body(
    gray: np.ndarray, box: Box, *, top: bool, px_per_mm: float,
) -> bool:
    """Look inward from a running head for its gap to the type area."""
    w = gray.shape[1]
    edge = int(np.ceil(box.y1)) if top else int(np.floor(box.y0))
    # A header/footer gap must be wider than ordinary interline whitespace.
    gap = max(1, round(2.5 * px_per_mm))
    # Start the gap within one glyph height of the folio's inner edge.
    reach = gap + int(np.ceil(box.height))
    if top:
        strip = gray[edge:edge + reach, w // 10:9 * w // 10]
    else:
        strip = gray[max(0, edge - reach):edge, w // 10:9 * w // 10]
    if len(strip) < gap:
        return False
    # Ignore isolated specks and narrow rules spanning the gutter.
    empty = np.mean(strip <= min(ink_threshold(strip), 215), axis=1) < 0.01
    return bool(np.any(np.convolve(empty, np.ones(gap, dtype=int), "valid") == gap))


def _previous_arabic_folio(page, number: int) -> Box | None:
    """A prior image-based reading can corroborate the current numbered run."""
    if (number > 0 and page.page_number == number and page.page_number_source == "folio"
            and page.margin is not None and page.margin.nombre_source == "folio"
            and parse_numeral(page.nombre_text or "") == number):
        return page.margin.nombre_box
    return None


def _preserved_folio_candidate(
    saved: Box, candidates: list[_SequenceCandidate], region: _FolioRegion,
    top_end: int, bottom_start: int,
) -> _SequenceCandidate | None:
    if saved.y1 > top_end and saved.y0 < bottom_start:
        return None
    # The current detector must independently locate the same ink outside
    # the body, in the same band (top/bottom) as the current run.
    in_band = [
        c for c in candidates
        if (c.region_point[1] < 0.5) == (region.center[1] < 0.5)
    ]
    candidate = max(in_band, key=lambda c: _iou(c.box, saved), default=None)
    if candidate is None or _iou(candidate.box, saved) < .5:
        return None
    # The component can omit a narrow first or last digit. Keep the full token
    # that was previously read so the renderer can protect all its glyphs.
    return _SequenceCandidate(saved, candidate.probabilities, candidate.region_point)


@dataclass(frozen=True)
class _SharedNumberTrie:
    targets: tuple[np.ndarray, ...]
    rep_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    owners: np.ndarray
    offsets: np.ndarray


@lru_cache(maxsize=16)
def _book_number_trie(max_high: int, glyph_count: int, pad_width: int) -> _SharedNumberTrie:
    """Build a single shared CTC prefix trie covering [1, max_high]."""
    texts: list[str] = []
    owners: list[int] = []
    offsets = np.zeros(max_high + 1, dtype=np.intp)
    for n in range(1, max_high + 1):
        number = str(n)
        widths = sorted({glyph_count, len(number)}) if glyph_count else range(len(number), pad_width + 1)
        for digits in widths:
            if digits < len(number):
                continue
            texts.append(number.zfill(digits))
            owners.append(n - 1)
        offsets[n] = len(texts)
    targets = _ctc_targets(tuple(texts))
    rep_data = _ctc_rep_data(targets[0], targets[2])
    return _SharedNumberTrie(targets, rep_data, np.array(owners, dtype=np.intp), offsets)


def _single_number_targets(number: int, glyph_count: int, pad_width: int) -> tuple[np.ndarray, ...]:
    s = str(number)
    widths = sorted({glyph_count, len(s)}) if glyph_count else range(len(s), pad_width + 1)
    texts = tuple(s.zfill(digits) for digits in widths if digits >= len(s))
    return _ctc_targets(texts)


def _number_bucket(high: int) -> tuple[int, int]:
    pad_width = max(3, len(str(high)))
    cap = 10 ** pad_width - 1
    bucket_high = cap if high <= 999 else min(((high + 511) // 512) * 512, cap)
    return bucket_high, pad_width


def _number_targets(
    low: int, high: int, glyph_count: int,
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Score usual printing and the same number with leading zeroes."""
    bucket_high, pad_width = _number_bucket(high)
    trie = _book_number_trie(bucket_high, glyph_count, pad_width)
    v0, v1 = int(trie.offsets[low - 1]), int(trie.offsets[high])
    parents, labels, repeated, ends = trie.targets
    sub_ends = ends[v0:v1]
    sub_owners = trie.owners[v0:v1] - (low - 1)
    return (parents, labels, repeated, sub_ends), sub_owners


def _number_probabilities(
    rec: "_Recognizer", crop: np.ndarray, low: int, high: int, glyph_count: int,
    methods: tuple[str | None, ...], *, page_label: str = "",
) -> np.ndarray:
    """P(number | crop) for each number in [low, high], best over methods."""
    gc = glyph_count if glyph_count >= len(str(low)) else 0
    count = high - low + 1
    probs = np.zeros(count)
    single_targets = None
    trie = None
    sub_ends = None
    sub_owners = None
    if low == high:
        pad_width = max(3, len(str(high)))
        single_targets = _single_number_targets(low, gc, pad_width)
    else:
        bucket_high, pad_width = _number_bucket(high)
        trie = _book_number_trie(bucket_high, gc, pad_width)
        v0, v1 = int(trie.offsets[low - 1]), int(trie.offsets[high])
        sub_ends = trie.targets[3][v0:v1]
        sub_owners = trie.owners[v0:v1] - (low - 1)

    badge = _badge_interior(crop)
    if badge is not None:
        methods += ("badge",)
    for method in methods:
        frame_probs = rec.probabilities(
            crop, method, page_label=page_label, badge=badge if method == "badge" else None
        )
        if glyph_count >= 2:
            # Old-style 1 and a serif i look alike. In a separated digit
            # run, marginalize that label ambiguity; the general CTC scorer
            # stays literal.
            frame_probs[:, _ONE_IDX] += frame_probs[:, _ROMAN_I_IDX]
            frame_probs[:, _ROMAN_I_IDX] = 0
        # Exact upper bound: any digit+blank alignment has probability <=
        # prod_t sum_{d in digits+blank} P_t(d). Skipping below 1e-6 is lossless
        # because GUIDED_MISSING_LOGP = -13.8 (exp(-13.8) ~= 1.016e-6).
        if float(np.prod(frame_probs[:, _DIGIT_BLANK_IDX].sum(axis=1), dtype=np.float64)) < 1e-6:
            continue
        if single_targets is not None:
            variant_probs = _ctc_forward(frame_probs, single_targets)
            probs[0] = max(probs[0], float(variant_probs.sum()))
        else:
            total = _ctc_forward_all(frame_probs, trie.targets, trie.rep_data)  # type: ignore[union-attr]
            variant_probs = total[sub_ends]
            probs = np.maximum(probs, np.bincount(sub_owners, weights=variant_probs, minlength=count))
    return probs


def _visible_glyph_count(strip: np.ndarray, y_off: int, box: tuple) -> int:
    """Count a short run of cleanly separated, digit-sized ink components."""
    x0, y0, x1, y1 = map(int, box)
    crop = strip[y0 - y_off:y1 - y_off, x0:x1]
    _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    edges = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False]))
    if not 4 <= len(edges) <= 8:
        return 0
    h = ink.shape[0]
    for left, right in edges.reshape(-1, 2):
        rows = np.flatnonzero(ink[:, left:right].any(axis=1))
        # Old-style ascenders and descenders can occupy different halves of
        # the line. Reject short specks and runs too broad to be a single digit.
        if rows[-1] - rows[0] + 1 < 0.55 * h or right - left > 0.95 * h:
            return 0
    return len(edges) // 2


def _body_limits(have: list, bodies: dict) -> dict[int, tuple[float, float]]:
    """Body Y limits as paper fractions, with a parity median for absent bodies."""
    limits = {}
    group = [[], []]
    for p in have:
        if p.blank or id(p) not in bodies or not p.margin.page_h:
            continue
        _, body, _ = bodies[id(p)]
        y = (body.y0 / p.margin.page_h, body.y1 / p.margin.page_h)
        limits[id(p)] = y
        group[p.source.page_index % 2].append(y)
    medians = [
        tuple(np.median(rows or group[1 - parity], axis=0))
        for parity, rows in enumerate(group)
    ] if any(group) else [(0.0, 1.0)] * 2
    return {
        id(p): limits.get(id(p), medians[p.source.page_index % 2])
        for p in have
    }


def _roman_outside_body(p, limits: dict[int, tuple[float, float]]) -> bool:
    box = p.margin.nombre_box
    if box is None:
        return True
    top, bottom = limits.get(id(p), (0.0, 1.0))
    height = p.margin.page_h or 0
    return box.y1 <= height * top or box.y0 >= height * bottom > 0


def _stands_alone(candidate, candidates) -> bool:
    """False when same-height glyphs sit beside the token on its line.

    Outside the folio slot a lone number is needed: one digit of a
    letter-spaced year or code ("1 8 8 4") is not a folio.
    """
    b = candidate.box
    h = max(1.0, b.y1 - b.y0)
    for other in candidates:
        o = other.box
        if other is candidate or o == b:
            continue
        oh = max(1.0, o.y1 - o.y0)
        overlap = min(b.y1, o.y1) - max(b.y0, o.y0)
        gap = max(o.x0 - b.x1, b.x0 - o.x1)
        if overlap >= 0.5 * min(h, oh) and 0.5 <= oh / h <= 2.0 and gap < 2.5 * h:
            return False
    return True


def localize_folios_guided(pages: list, **kwargs) -> dict:
    """Read folios outside the type area and fit numbered runs across the book.

    Boxes are searched on the original paper, in the same deskewed frame as
    the type area. The accepted result includes the shift at each verified
    Arabic folio and the two bounding observations of each shift change.
    A book whose run finds too little support is read once more at
    GUIDED_FALLBACK_DPI with halftone screens removed.
    """
    res = _localize_folios_guided_at(pages, **kwargs)
    if res.get("reason") != "insufficient_sequence_support":
        return res
    retry = _localize_folios_guided_at(pages, work_dpi=GUIDED_FALLBACK_DPI,
                                       screen_open_mm=GUIDED_SCREEN_OPEN_MM, **kwargs)
    retry["fallback_dpi"] = GUIDED_FALLBACK_DPI
    retry["elapsed_s"] = round(res.get("elapsed_s", 0.0) + retry.get("elapsed_s", 0.0), 3)
    if retry.get("applied"):
        return retry
    res["elapsed_s"] = retry["elapsed_s"]
    return res


def _localize_folios_guided_at(
    pages: list,
    *,
    originals: list[np.ndarray] | None = None,
    source_path: str | None = None,
    model_path: str | os.PathLike[str] | None = None,
    max_workers: int = 1,
    work_dpi: float = GUIDED_WORK_DPI,
    screen_open_mm: float = 0.0,
) -> dict:
    """Read folios outside the type area and fit numbered runs across the book.

    Boxes are searched on the original paper, in the same deskewed frame as
    the type area. The accepted result includes the shift at each verified
    Arabic folio and the two bounding observations of each shift change.
    """
    import threading
    import time
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    from .geometry.margin import type_area_bodies

    t0 = time.perf_counter()
    work_px_per_mm = work_dpi / 25.4

    def result(**fields):
        return {**fields, "elapsed_s": round(time.perf_counter() - t0, 3)}

    items = sorted(enumerate(pages), key=lambda item: item[1].source.page_index)
    ordered = [p for _, p in items]
    have = [p for p in ordered if p.margin and p.margin.content]
    if len(have) < GUIDED_MIN_MATCH_PAGES:
        return result(applied=False, reason="too_few_pages")
    if originals is None and not source_path:
        return result(applied=False, reason="no_image_source")
    mpath = Path(model_path) if model_path else _default_model_path()
    if not mpath.exists():
        return result(applied=False, reason="model_not_found")

    limits = _body_limits(have, type_area_bodies(have))
    shifts = np.arange(-GUIDED_MAX_SHIFT, GUIDED_MAX_SHIFT + 1)
    is_pdf = bool(source_path and source_path.lower().endswith(".pdf"))
    tls = threading.local()
    opened_pdfs = []
    pdf_lock = threading.Lock()
    rec = _Recognizer(mpath)

    def thread_pdf():
        if not is_pdf:
            return None
        if not hasattr(tls, "pdf"):
            import pikepdf

            try:
                tls.pdf = pikepdf.open(source_path)
            except (OSError, pikepdf.PdfError):
                tls.pdf = None
            if tls.pdf is not None:
                with pdf_lock:
                    opened_pdfs.append(tls.pdf)
        return tls.pdf

    def page_gray(i, p):
        if originals is not None:
            original = originals[i]
            return cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if original.ndim == 3 else original
        return _extract_page_gray_fast(thread_pdf(), p.source.raw_page_index, source_path, p)

    def extract(item):
        i, p = item
        missing = {"box_M": None, "top": [], "bottom": []}
        if (p.blank or id(p) not in limits or p.margin.nombre_source == "manual"
                or p.page_number_source == "manual"):
            return missing, None, [], 1
        try:
            gray = page_gray(i, p)
            h, w = gray.shape
            scale = work_dpi / (p.dpi or work_dpi)
            ow, oh = max(1, round(w * scale)), max(1, round(h * scale))
            box_M = np.array([[scale, 0, 0], [0, scale, 0]])
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), p.deskew.angle_deg, scale)
            # Keep the deskew center in the same frame as the stored body box.
            matrix[:, 2] += (scale - 1) * np.array([w / 2, h / 2])
            body_top, body_bottom = limits[id(p)]
            top_end = max(0, min(oh, int(np.floor(body_top * h * scale))))
            bot_start = max(0, min(oh, int(np.ceil(body_bottom * h * scale))))
            page_info = {**missing, "box_M": box_M, "bot_y0": bot_start}
            page_label = f"{p.source.path} p{p.source.page_index + 1}"
            physical = p.source.page_index + 1
            low, high = max(1, physical - GUIDED_MAX_SHIFT), physical + GUIDED_MAX_SHIFT
            candidates = []
            strips = []
            for band, y0, y1 in (("top", 0, top_end), ("bottom", bot_start, oh)):
                if y1 - y0 < 4:
                    strips.append(np.empty((0, ow), dtype=np.uint8))
                    continue
                M = matrix.copy()
                M[1, 2] -= y0
                strip = cv2.warpAffine(gray, M, (ow, y1 - y0), flags=cv2.INTER_LINEAR,
                                       borderValue=255)
                strips.append(strip)
                plain = (_suppress_screen(strip, work_px_per_mm, screen_open_mm)
                         if screen_open_mm > 0 else None)
                boxes = _detect_band_tokens(strip, y0, work_px_per_mm, page_label=page_label,
                                            screen_open_mm=screen_open_mm, cleaned_band=plain)
                page_info[band] = boxes
                # Boxes are found at the work resolution, but thin figures
                # lose their shape there. Read each one from the scan itself,
                # warping only the tight union bbox (with crop padding).
                fx0 = 0
                fy0 = int(np.floor(y0 / scale))
                full = None
                if boxes and scale < 1:
                    ux0, uy0, ux1, uy1 = w, h, 0, 0
                    for box in boxes:
                        bx0, by0, bx1, by1 = (v / scale for v in box)
                        th = max(1.0, by1 - by0)
                        px = max(4, int(round(th * 0.45)) + 2)
                        py = max(4, int(round(th * 0.35)) + 2)
                        ux0 = min(ux0, int(np.floor(bx0)) - px)
                        uy0 = min(uy0, int(np.floor(by0)) - py)
                        ux1 = max(ux1, int(np.ceil(bx1)) + px)
                        uy1 = max(uy1, int(np.ceil(by1)) + py)
                    fx0 = max(0, ux0)
                    fy0 = max(0, uy0)
                    fx1 = min(w, ux1)
                    fy1 = min(h, uy1)
                    if fx1 > fx0 and fy1 > fy0:
                        F = cv2.getRotationMatrix2D((w / 2, h / 2), p.deskew.angle_deg, 1)
                        F[0, 2] -= fx0
                        F[1, 2] -= fy0
                        full = cv2.warpAffine(gray, F, (fx1 - fx0, fy1 - fy0), flags=cv2.INTER_LINEAR,
                                              borderValue=255)
                for box in boxes:
                    if full is not None:
                        bx0, by0, bx1, by1 = (v / scale for v in box)
                        full_box = (bx0 - fx0, by0 - fy0, bx1 - fx0, by1 - fy0)
                        if not _solid_glyph(full, 0, full_box):
                            continue
                        crop = _token_crop(full, 0, full_box)
                    else:
                        if not _solid_glyph(strip, y0, box):
                            continue
                        crop = _token_crop(strip, y0, box)
                    count = _visible_glyph_count(strip, y0, box)
                    probs = _number_probabilities(rec, crop, low, high, count, (None, "otsu"),
                                                  page_label=page_label)
                    if plain is not None:
                        probs = np.maximum(probs, _number_probabilities(
                            rec, _token_crop(plain, y0, box), low, high, count, (None, "otsu"),
                            page_label=page_label))
                    b = Box(*box)
                    point = ((b.x0 + b.x1) / (2 * ow), (b.y0 + b.y1) / (2 * oh))
                    candidates.append(_SequenceCandidate(b, probs, point))
            return page_info, tuple(strips), candidates, low
        except cv2.error as exc:
            logging.getLogger(__name__).warning(
                "%s p%d: guided folio detection failed: %s",
                p.source.path, p.source.page_index + 1, exc,
            )
            return missing, None, [], 1

    try:
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                extracted = list(executor.map(extract, items))
        else:
            extracted = [extract(item) for item in items]
    finally:
        for pdf in opened_pdfs:
            pdf.close()

    scores = np.full((len(ordered), len(shifts)), GUIDED_MISSING_LOGP)
    for i, (p, (_, _, candidates, low)) in enumerate(zip(ordered, extracted)):
        if candidates:
            best = np.maximum.reduce([c.probabilities for c in candidates])
            with np.errstate(divide="ignore"):
                scores[i, :len(best)] = np.maximum(GUIDED_MISSING_LOGP, np.log(best[::-1]))
    path, constant = _best_folio_shifts(scores, shifts)

    def probability(candidate, number, low):
        offset = number - low
        return float(candidate.probabilities[offset]) if 0 <= offset < len(candidate.probabilities) else 0.0

    # Logical parity follows the printed side across an odd shift change. It
    # equals physical parity (possibly swapped) throughout any constant run.
    numbers = np.array([p.source.page_index + 1 for p in ordered]) - path
    matches = [[], []]
    for number, (_, _, candidates, low) in zip(numbers, extracted):
        if candidates:
            best = max(candidates, key=lambda c: probability(c, number, low))
            if probability(best, number, low) >= GUIDED_MATCH_PROBABILITY:
                matches[number % 2].append(best.region_point)
    regions = [_folio_region(points) for points in matches]

    selected = []
    for number, (_, _, candidates, low) in zip(numbers, extracted):
        region = regions[number % 2]
        within = (
            [(region.distance(c.region_point), probability(c, number, low), c)
             for c in candidates] if region is not None else []
        )
        within = [(d, prob, c) for d, prob, c in within if np.isfinite(d)]
        exact = [(d, prob, c) for d, prob, c in within if prob >= GUIDED_MATCH_PROBABILITY]
        if exact:
            _, _, candidate = max(exact, key=lambda item: np.log(item[1]) - item[0])
            selected.append((candidate, True))
        elif within:
            # Position alone may land on a heading glyph or a gradient; keep
            # only a token the recognizer takes for some number in the window.
            numeric = [(d, prob, c) for d, prob, c in within
                       if float(np.max(c.probabilities, initial=0.0)) >= 0.2]
            if numeric:
                _, _, candidate = min(numeric, key=lambda item: item[0])
                selected.append((candidate, False))
            else:
                selected.append((None, False))
        else:
            selected.append((None, False))

    verified = sum(ok for _, ok in selected)
    # Inherit the reference gate: five examples reject chance alignments in
    # short books, and one-third coverage rejects isolated hits in long ones.
    if verified < GUIDED_MIN_MATCH_PAGES or verified * 3 < len(ordered):
        return result(applied=False, reason="insufficient_sequence_support", seq_verified=verified)

    primary_selected = selected.copy()
    primary_dominant = Counter(shift for shift, (_, ok) in zip(path, primary_selected)
                               if ok).most_common(1)[0][0]
    extra_regions = [_additional_folio_regions(points, region)
                     for points, region in zip(matches, regions)]
    for i, (number, (_, _, candidates, low), (_, ok)) in enumerate(zip(numbers, extracted, selected)):
        if ok:
            continue
        eligible = [
            (probability(c, number, low), c) for c in candidates
            if any(np.isfinite(region.distance(c.region_point)) for region in extra_regions[number % 2])
        ]
        if eligible:
            prob, candidate = max(eligible, key=lambda hit: hit[0])
            if prob >= GUIDED_MATCH_PROBABILITY:
                selected[i] = (candidate, True)

    preserved = 0
    for i, (p, number, (pt, strips, candidates, _), (_, ok)) in enumerate(
        zip(ordered, numbers, extracted, selected)
    ):
        region = regions[number % 2]
        if ok or region is None or not candidates:
            continue
        saved = _previous_arabic_folio(p, number)
        if saved is None:
            continue
        scale = pt["box_M"][0, 0]
        saved_scaled = Box(saved.x0 * scale, saved.y0 * scale, saved.x1 * scale, saved.y1 * scale)
        carried = _preserved_folio_candidate(saved_scaled, candidates, region,
                                             strips[0].shape[0], pt["bot_y0"])
        if carried is not None:
            selected[i] = (carried, True)
            preserved += 1

    # Also accept a high-confidence CTC match in the same band (top/bottom)
    # outside the primary slot (e.g. a lone chapter-opening centered folio).
    for i, (number, (_, _, candidates, low), (_, ok)) in enumerate(
        zip(numbers, extracted, selected)
    ):
        region = regions[number % 2]
        if ok or region is None or not candidates or number <= 0:
            continue
        floor = 0.90 if number >= 10 else 0.98
        in_band = [
            (probability(c, number, low), c)
            for c in candidates
            if (c.region_point[1] < 0.5) == (region.center[1] < 0.5)
            and _stands_alone(c, candidates)
        ]
        if in_band:
            prob, candidate = max(in_band, key=lambda hit: hit[0])
            if prob >= floor:
                selected[i] = (candidate, True)

    # A page lost from the scan (or a duplicated one) shifts the run by one or
    # two. Near the ends the decoded path cannot pay for that change, so a
    # clear reading of a nearby number is accepted when it sits in that
    # number's slot and keeps the confirmed folios increasing.
    ok_rows = [i for i, (_, ok) in enumerate(selected) if ok]
    for i, (number, (_, _, candidates, low), (_, ok)) in enumerate(zip(numbers, extracted, selected)):
        if ok or not candidates:
            continue
        pos = bisect_left(ok_rows, i)
        before = numbers[ok_rows[pos - 1]] if pos > 0 else -np.inf
        after = numbers[ok_rows[pos]] if pos < len(ok_rows) else np.inf
        hits = []
        for n in range(int(number) - 2, int(number) + 3):
            if n == number or n <= 0 or not before < n < after or regions[n % 2] is None:
                continue
            for c in candidates:
                prob = probability(c, n, low)
                if prob >= 0.98 and np.isfinite(regions[n % 2].distance(c.region_point)):
                    hits.append((prob, n, c))
        if len({n for _, n, _ in hits}) == 1:
            _, n, candidate = max(hits, key=lambda h: h[0])
            path[i] += int(number) - n
            numbers[i] = n
            selected[i] = (candidate, True)
            ok_rows.insert(pos, i)

    def reread(row):
        i, p = items[row]
        number = int(numbers[row])
        region = regions[number % 2]
        if selected[row][1] or number <= 0 or region is None or extracted[row][0]["box_M"] is None:
            return None
        try:
            gray = page_gray(i, p)
        except cv2.error as exc:
            logging.getLogger(__name__).warning(
                "%s p%d: folio reread failed: %s", p.source.path, p.source.page_index + 1, exc,
            )
            return None
        h, w = gray.shape
        cx, cy = region.center
        # Retry only at the established slot, with enough room for the
        # reference reader's window and a number touching its perimeter.
        top = cy < 0.5
        x0, x1 = max(0, int((cx - .045) * w)), min(w, int(np.ceil((cx + .045) * w)))
        y0, y1 = max(0, int((cy - .04) * h)), min(h, int(np.ceil((cy + .04) * h)))
        if x1 <= x0 or y1 <= y0:
            return None
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), p.deskew.angle_deg, 1)
        matrix[:, 2] -= (x0, y0)
        crop = cv2.warpAffine(gray, matrix, (x1 - x0, y1 - y0), borderValue=255)
        px_per_mm = (p.dpi or GUIDED_WORK_DPI) / 25.4
        boxes = _detect_band_tokens(crop, 0 if top else y0, px_per_mm,
                                     screen_open_mm=screen_open_mm)
        edge = 0 if top else y0
        saved = _previous_arabic_folio(p, number)
        if (saved is not None and x0 <= saved.x0 < saved.x1 <= x1
                and y0 <= saved.y0 < saved.y1 <= y1):
            boxes.append((saved.x0 - x0, saved.y0 - y0 + edge,
                          saved.x1 - x0, saved.y1 - y0 + edge))
        body_top, body_bottom = limits[id(p)]
        sep_strip: tuple[int, np.ndarray] | None = None
        best = None
        best_score = -np.inf
        for box in boxes:
            b = Box(box[0] + x0, box[1] + y0 - edge, box[2] + x0, box[3] + y0 - edge)
            point = ((b.x0 + b.x1) / (2 * w), (b.y0 + b.y1) / (2 * h))
            distance = region.distance(point)
            if not np.isfinite(distance) or not _solid_glyph(crop, edge, box):
                continue
            # A tight reread must independently agree with the decoded run.
            # This stricter gate is for candidates outside the primary search.
            # Score the expected number itself rather than the greedy decode:
            # a badge or thin face may spread mass across frames while the
            # expected string still dominates.
            token = _token_crop(crop, edge, box)
            if token.size == 0:
                continue
            # The glyph count is tuned to the work resolution; this crop is
            # the scan itself, so every padding width is scored instead.
            confidence = float(_number_probabilities(
                rec, token, number, number, 0, (None, "otsu", "sauvola"))[0])
            if confidence < GUIDED_REREAD_PROBABILITY:
                continue
            score = np.log(confidence) - distance
            if score <= best_score:
                continue
            if b.y1 > h * body_top and b.y0 < h * body_bottom:
                # A long running header/footer sometimes extends the OCR body
                # box. Admit its folio only if there is a clear gap from body text.
                if sep_strip is None:
                    reach_max = max(1, round(2.5 * px_per_mm)) + int(np.ceil(max(bx[3] - bx[1] for bx in boxes)))
                    if top:
                        sy0 = y0
                        sy1 = min(h, max(y1, int(np.ceil(max(bx[3] for bx in boxes))) + y0 - edge + reach_max))
                    else:
                        sy0 = max(0, min(y0, int(np.floor(min(bx[1] for bx in boxes))) + y0 - edge - reach_max))
                        sy1 = y1
                    affine = matrix.copy()
                    affine[0, 2] += x0
                    affine[1, 2] += y0 - sy0
                    sep_strip = (sy0, cv2.warpAffine(gray, affine, (w, sy1 - sy0), borderValue=255))
                sy0, strip = sep_strip
                local = Box(b.x0, b.y0 - sy0, b.x1, b.y1 - sy0)
                if not _folio_separated_from_body(strip, local, top=top, px_per_mm=px_per_mm):
                    continue
            scale = extracted[row][0]["box_M"][0, 0]
            best = _SequenceCandidate(Box(b.x0 * scale, b.y0 * scale, b.x1 * scale, b.y1 * scale),
                                      np.empty(0), point)
            best_score = score
        return best

    # Reread only unverified pages. Files opened during the primary extraction
    # have already been closed, including the calling thread's reader.
    unverified_rows = [
        row for row in range(len(ordered))
        if not selected[row][1]
        and int(numbers[row]) > 0
        and regions[int(numbers[row]) % 2] is not None
        and extracted[row][0]["box_M"] is not None
    ]
    tls = threading.local()
    opened_pdfs.clear()
    try:
        if max_workers > 1 and unverified_rows:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                recovered = list(executor.map(reread, unverified_rows))
        else:
            recovered = [reread(row) for row in unverified_rows]
    finally:
        for pdf in opened_pdfs:
            pdf.close()
    for row, candidate in zip(unverified_rows, recovered):
        if candidate is not None:
            selected[row] = (candidate, True)

    verified = sum(ok for _, ok in selected)
    confirmed = []
    pos_only = 0
    for p, number, shift, (pt, strips, _, _), (candidate, ok) in zip(
        ordered, numbers, path, extracted, selected
    ):
        if not p.margin or p.margin.nombre_source == "manual" or p.page_number_source == "manual":
            continue
        p.folio_sequence_shift = None
        if (not ok and p.page_number is not None and p.nombre_text
                and parse_roman(p.nombre_text) == p.page_number
                and _roman_outside_body(p, limits)):
            continue
        _clear_unlocated_nombre(p, keep_roman=False)
        if candidate is None:
            continue
        scale = pt["box_M"][0, 0]
        b = candidate.box
        p.margin.nombre_box = Box(b.x0 / scale, b.y0 / scale, b.x1 / scale, b.y1 / scale)
        p.margin.nombre_source = "folio"
        if strips is not None:
            in_top = b.y1 <= strips[0].shape[0]
            strip = strips[0] if in_top else strips[1]
            y_off = 0 if in_top else int(pt.get("bot_y0", 0))
            p.margin.nombre_in_frame = _is_folio_in_frame(strip, y_off, b, work_px_per_mm)
        else:
            p.margin.nombre_in_frame = False
        if ok:
            p.page_number = int(number)
            p.nombre_text = str(number)
            p.page_number_source = "folio"
            p.folio_sequence_shift = int(shift)
            confirmed.append((p.source.page_index, int(shift)))
        else:
            pos_only += 1

    changes = [
        {"after_page_index": left, "before_page_index": right,
         "from_shift": old, "to_shift": new, "delta": new - old}
        for (left, old), (right, new) in zip(confirmed, confirmed[1:]) if old != new
    ]
    dominant = Counter(shift for _, shift in confirmed).most_common(1)[0][0]
    page_tokens = [pt for pt, _, _, _ in extracted]
    strips_by_idx = {p.source.page_index: strips for p, (_, strips, _, _) in zip(ordered, extracted)
                     if strips is not None}
    # Roman front matter has its own small run and may use the mirrored slot.
    # The existing reader works in mm and receives the Arabic slots projected
    # back onto the front matter's physical parity using the dominant mapping.
    centers = {}
    band_by_parity = {}
    for p, (pt, strips, _, _), (candidate, ok) in zip(ordered, extracted, primary_selected):
        if not ok or p.folio_sequence_shift != primary_dominant:
            continue
        parity = p.source.page_index % 2
        if parity in centers:
            continue
        cx, cy = regions[p.page_number % 2].center
        ow = strips[0].shape[1]
        oh = pt["bot_y0"] + strips[1].shape[0]
        centers[parity] = (cx * ow / work_px_per_mm, cy * oh / work_px_per_mm)
        band_by_parity[parity] = "top" if candidate.box.y1 <= strips[0].shape[0] else "bottom"
    roman_added = _read_roman_front_matter(
        ordered, page_tokens, strips_by_idx, band_by_parity, centers, rec, work_px_per_mm,
    )
    return result(
        applied=True, dom_off=1 - dominant, constant_shift=constant,
        band=Counter(band_by_parity.values()).most_common(1)[0][0],
        total_detected=verified + pos_only, seq_verified=verified, pos_only=pos_only,
        preserved_verified=preserved, roman_verified=roman_added, shift_changes=changes,
    )

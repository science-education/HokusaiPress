"""Learn page-kind decisions from the review log.

Once enough humans/AI have corrected page kinds, the hand-tuned auto
thresholds can be replaced by a model fit to those decisions. To stay
dependency-free this uses L2-regularized multinomial logistic regression
(Softmax) fit with pure-NumPy L-BFGS and backtracking line search.

Base feature vector per page (also used by the review UI):
  deskew_angle, deskew_conf, margin_conf, n_text, n_photo, photo_area_frac.

Optional tonal/chromatic features (included automatically when available):
  chroma_p95, saturated_pixel_frac, gray_hist_entropy, ink_contrast.

The model is a plain JSON blob, so it ships in the repo / db trivially and is
inspectable. Legacy nearest-centroid JSON models (with a ``"centroids"`` key)
remain supported by ``predict()``. When the model is absent or unsure, the
pipeline keeps the rule-based AUTO behavior and flags the page — never a
silent wrong guess.
"""

from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np

FEATURES = [
    "deskew_angle",
    "deskew_conf",
    "margin_conf",
    "n_text",
    "n_photo",
    "photo_area_frac",
]
OPTIONAL_FEATURES = [
    "chroma_p95",
    "saturated_pixel_frac",
    "gray_hist_entropy",
    "ink_contrast",
]
VALID_LABELS = ("bw", "gray", "color")

MIN_PER_CLASS = 3          # need at least this many examples of a class to learn it
CONFIDENT_MARGIN = 0.15    # legacy normalized centroid-distance margin threshold
CONFIDENT_PROB = 0.70      # calibrated posterior probability threshold to auto-apply
DEFAULT_L2 = 1.0           # L2 regularization strength (on weights only, not bias)
_LBFGS_M = 10              # history size for L-BFGS two-loop recursion
_CV_MIN_TOTAL = 9          # minimum total samples to run cross-validation sanity check
_LOOCV_MAX_N = 120         # switch from exact LOOCV to stratified 5-fold above this N
_OPTIONAL_MIN_PRESENT_FRAC = 0.5


def _hist_percentile(hist: np.ndarray, q: float, total: int) -> float:
    """Exact percentile from a 256-bin histogram."""
    if total <= 0:
        return 0.0
    cdf = np.cumsum(hist)
    pos = (q / 100.0) * (total - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    v_lo = int(np.searchsorted(cdf, lo + 1))
    if lo == hi:
        return float(v_lo)
    v_hi = int(np.searchsorted(cdf, hi + 1))
    return v_lo + (v_hi - v_lo) * (pos - lo)


def _image_tonal_features(image: np.ndarray) -> dict[str, float]:
    """Compute optional tonal/chromatic features from a BGR or grayscale image."""
    if image.ndim < 2 or image.size == 0:
        return {}
    h, w = image.shape[:2]
    step = max(1, max(h, w) // 512)
    sample = image[::step, ::step]

    if sample.ndim == 3 and sample.shape[2] >= 3:
        bgr = sample[..., :3]
        mx = bgr.max(axis=2)
        mn = bgr.min(axis=2)
        chroma = mx.astype(np.int16) - mn.astype(np.int16)
        chroma_hist = np.bincount(chroma.ravel(), minlength=256)
        chroma_total = int(chroma.size)
        chroma_p95 = _hist_percentile(chroma_hist, 95.0, chroma_total)

        # Match OpenCV uint8 HSV saturation/value definition (S >= 80, V >= 50).
        mx_i = mx.astype(np.int32)
        sat_mask = (mx >= 50) & (chroma.astype(np.int32) * 255 >= 80 * mx_i)
        saturated_frac = float(sat_mask.mean()) if chroma_total else 0.0

        gray = np.clip(
            np.rint(
                0.114 * bgr[..., 0].astype(np.float32)
                + 0.587 * bgr[..., 1].astype(np.float32)
                + 0.299 * bgr[..., 2].astype(np.float32)
            ),
            0,
            255,
        ).astype(np.uint8)
    else:
        gray = sample[..., 0] if sample.ndim == 3 else sample
        if gray.dtype != np.uint8:
            gray = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
        chroma_p95 = 0.0
        saturated_frac = 0.0

    gray_hist = np.bincount(gray.ravel(), minlength=256)
    gray_total = int(gray.size)
    if gray_total > 0:
        nz = gray_hist[gray_hist > 0].astype(np.float64)
        probs = nz / float(gray_total)
        entropy = float(-np.sum(probs * np.log2(probs)))
        ink_contrast = (
            _hist_percentile(gray_hist, 95.0, gray_total)
            - _hist_percentile(gray_hist, 5.0, gray_total)
        )
    else:
        entropy = 0.0
        ink_contrast = 0.0

    return {
        "chroma_p95": float(chroma_p95),
        "saturated_pixel_frac": float(saturated_frac),
        "gray_hist_entropy": float(entropy),
        "ink_contrast": float(ink_contrast),
    }


def page_features(params, image: Optional[np.ndarray] = None) -> dict:
    """Feature vector for a page (shared by the learner and the review UI)."""
    n_photo = sum(1 for r in params.regions if r.kind.value == "photo")
    photo_area = 0.0
    if params.margin and params.margin.content:
        page_area = max(params.margin.content.width * params.margin.content.height, 1)
        photo_area = sum(
            r.box.width * r.box.height for r in params.regions
            if r.kind.value == "photo"
        ) / page_area
    feats = {
        "deskew_angle": float(params.deskew.angle_deg),
        "deskew_conf": float(params.deskew.confidence),
        "margin_conf": float(params.margin.confidence) if params.margin else 0.0,
        "n_text": float(sum(1 for r in params.regions if r.kind.value == "text")),
        "n_photo": float(n_photo),
        "photo_area_frac": float(photo_area),
    }
    if image is not None:
        feats.update(_image_tonal_features(image))
    return feats


def _finite_float(val) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _vec(
    features: dict,
    feature_names: Optional[list[str]] = None,
    default: float | np.ndarray = 0.0,
) -> np.ndarray:
    names = FEATURES if feature_names is None else feature_names
    is_arr = isinstance(default, np.ndarray)
    out = np.empty(len(names), dtype=np.float64)
    for i, name in enumerate(names):
        val = _finite_float(features.get(name))
        if val is None:
            out[i] = float(default[i]) if is_arr else float(default)
        else:
            out[i] = val
    return out


def _select_features(
    rows: list[tuple[str, dict]],
    class_names: list[str],
) -> list[str]:
    """Always keep base FEATURES; add optional features when well-represented."""
    active = list(FEATURES)
    min_present = max(1, int(math.ceil(len(rows) * _OPTIONAL_MIN_PRESENT_FRAC)))
    for feat in OPTIONAL_FEATURES:
        present_total = 0
        present_by_class: dict[str, int] = {c: 0 for c in class_names}
        for label, feats in rows:
            if _finite_float(feats.get(feat)) is not None:
                present_total += 1
                present_by_class[label] += 1
        if present_total >= min_present and all(
            present_by_class[c] >= 1 for c in class_names
        ):
            active.append(feat)
    return active


def _build_matrix(
    rows: list[tuple[str, dict]],
    feature_names: list[str],
) -> np.ndarray:
    """Build float64 feature matrix with NaN for missing/non-finite entries."""
    x = np.full((len(rows), len(feature_names)), np.nan, dtype=np.float64)
    for i, (_, feats) in enumerate(rows):
        for j, name in enumerate(feature_names):
            val = _finite_float(feats.get(name))
            if val is not None:
                x[i, j] = val
    return x


def _standardize_fit(x_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impute NaNs with column means and standardize features."""
    has_vals = np.any(np.isfinite(x_raw), axis=0)
    mean = np.zeros(x_raw.shape[1], dtype=np.float64)
    if has_vals.any():
        mean[has_vals] = np.nanmean(x_raw[:, has_vals], axis=0)
    nan_mask = ~np.isfinite(x_raw)
    if nan_mask.any():
        x_filled = x_raw.copy()
        x_filled[nan_mask] = np.take(mean, np.nonzero(nan_mask)[1])
    else:
        x_filled = x_raw
    std = x_filled.std(axis=0)
    std[std < 1e-9] = 1.0
    z = (x_filled - mean) / std
    return z, mean, std


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _fit_multinomial_logistic(
    z: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    *,
    l2: float = DEFAULT_L2,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized multinomial logistic regression via pure-NumPy L-BFGS."""
    n_samples, n_features = z.shape
    w_size = n_classes * n_features
    row_idx = np.arange(n_samples)

    y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
    y_onehot[row_idx, y] = 1.0

    # Initialize bias from empirical log-priors (zero-meaned for identifiability).
    class_counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    b0 = np.log(np.maximum(class_counts, 1.0))
    b0 -= b0.mean()
    theta = np.zeros(w_size + n_classes, dtype=np.float64)
    theta[w_size:] = b0

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:w_size].reshape(n_classes, n_features)
        b = params[w_size:]
        logits = z @ w.T + b
        row_max = logits.max(axis=1, keepdims=True)
        shifted = logits - row_max
        exps = np.exp(shifted)
        sum_exp = exps.sum(axis=1, keepdims=True)
        probs = exps / sum_exp
        log_z = row_max.ravel() + np.log(sum_exp.ravel())
        nll = float(np.sum(log_z - logits[row_idx, y]))
        loss = nll + 0.5 * l2 * float(np.sum(w * w))
        diff = probs - y_onehot
        gw = diff.T @ z + l2 * w
        gb = diff.sum(axis=0)
        return loss, np.concatenate([gw.ravel(), gb])

    loss, grad = loss_and_grad(theta)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for _ in range(max_iter):
        if float(np.max(np.abs(grad))) <= tol:
            break

        # Two-loop recursion for L-BFGS search direction.
        q = grad.copy()
        m = len(s_hist)
        alphas = [0.0] * m
        for i in range(m - 1, -1, -1):
            a = rho_hist[i] * float(np.dot(s_hist[i], q))
            alphas[i] = a
            q -= a * y_hist[i]

        if m > 0:
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = float(np.dot(s_hist[-1], y_hist[-1])) / yy if yy > 1e-18 else 1.0
        else:
            gamma = 1.0
        r = gamma * q

        for i in range(m):
            beta = rho_hist[i] * float(np.dot(y_hist[i], r))
            r += s_hist[i] * (alphas[i] - beta)

        direction = -r
        gtd = float(np.dot(grad, direction))
        if not math.isfinite(gtd) or gtd >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            direction = -grad
            gtd = float(np.dot(grad, direction))

        # Armijo backtracking line search.
        step = 1.0
        accepted = False
        new_theta = theta
        new_loss = loss
        new_grad = grad
        for _ in range(25):
            cand = theta + step * direction
            cand_loss, cand_grad = loss_and_grad(cand)
            if math.isfinite(cand_loss) and cand_loss <= loss + 1e-4 * step * gtd:
                new_theta, new_loss, new_grad = cand, cand_loss, cand_grad
                accepted = True
                break
            step *= 0.5

        if not accepted:
            break

        s = new_theta - theta
        yv = new_grad - grad
        sy = float(np.dot(s, yv))
        theta, prev_loss, loss, grad = new_theta, loss, new_loss, new_grad

        if sy > 1e-12:
            if len(s_hist) == _LBFGS_M:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s)
            y_hist.append(yv)
            rho_hist.append(1.0 / sy)

        if abs(prev_loss - loss) <= 1e-12 * max(1.0, abs(prev_loss)):
            break

    w = theta[:w_size].reshape(n_classes, n_features)
    b = theta[w_size:]
    return w, b


def _cross_validate(
    x_raw: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    *,
    l2: float = DEFAULT_L2,
) -> tuple[Optional[float], Optional[str], int]:
    """Run LOOCV (for small/medium N) or stratified 5-fold CV sanity check.

    Standardization and imputation are fit inside each training fold to avoid
    data leakage. Returns ``(accuracy, method, n_evaluated)``.
    """
    n_samples = len(y)
    counts = np.bincount(y, minlength=n_classes)
    if n_samples < _CV_MIN_TOTAL or int(counts.min()) < MIN_PER_CLASS + 1:
        return None, None, 0

    if n_samples <= _LOOCV_MAX_N:
        method = "loocv"
        folds = [np.array([i], dtype=np.intp) for i in range(n_samples)]
    else:
        method = "kfold5"
        n_folds = 5
        fold_buckets: list[list[int]] = [[] for _ in range(n_folds)]
        for c in range(n_classes):
            c_idx = np.flatnonzero(y == c)
            for pos, idx in enumerate(c_idx):
                fold_buckets[pos % n_folds].append(int(idx))
        folds = [np.array(b, dtype=np.intp) for b in fold_buckets if b]

    all_idx = np.arange(n_samples)
    correct = 0
    evaluated = 0
    for val_idx in folds:
        val_mask = np.zeros(n_samples, dtype=bool)
        val_mask[val_idx] = True
        tr_idx = all_idx[~val_mask]
        y_tr = y[tr_idx]
        if len(np.unique(y_tr)) < n_classes:
            continue
        z_tr, mean_tr, std_tr = _standardize_fit(x_raw[tr_idx])
        w_f, b_f = _fit_multinomial_logistic(z_tr, y_tr, n_classes, l2=l2)

        x_val = x_raw[val_idx].copy()
        nan_mask = ~np.isfinite(x_val)
        if nan_mask.any():
            x_val[nan_mask] = np.take(mean_tr, np.nonzero(nan_mask)[1])
        z_val = (x_val - mean_tr) / std_tr
        preds = np.argmax(z_val @ w_f.T + b_f, axis=1)
        correct += int(np.sum(preds == y[val_idx]))
        evaluated += int(val_idx.size)

    if evaluated == 0:
        return None, None, 0
    return float(correct / evaluated), method, evaluated


def train(decisions: list[dict], *, l2: float = DEFAULT_L2) -> Optional[dict]:
    """decisions: rows with 'features' (JSON) and 'new_value' (JSON page kind).

    Returns a JSON-serializable multinomial logistic model dict, or None if
    there isn't enough labeled data.
    """
    parsed_by_class: dict[str, list[dict]] = {}
    for d in decisions:
        try:
            feats = json.loads(d["features"]) if isinstance(d["features"], str) \
                else d["features"]
            label = json.loads(d["new_value"]) if isinstance(d["new_value"], str) \
                else d["new_value"]
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(feats, dict) and label in VALID_LABELS:
            parsed_by_class.setdefault(label, []).append(feats)

    kept_classes = sorted(
        c for c, rows in parsed_by_class.items() if len(rows) >= MIN_PER_CLASS
    )
    if len(kept_classes) < 2:
        return None

    rows: list[tuple[str, dict]] = []
    y_list: list[int] = []
    for class_idx, label in enumerate(kept_classes):
        for feats in parsed_by_class[label]:
            rows.append((label, feats))
            y_list.append(class_idx)

    feature_names = _select_features(rows, kept_classes)
    x_raw = _build_matrix(rows, feature_names)
    y = np.asarray(y_list, dtype=np.intp)
    z, mean, std = _standardize_fit(x_raw)
    w, b = _fit_multinomial_logistic(z, y, len(kept_classes), l2=l2)
    cv_acc, cv_method, cv_n = _cross_validate(x_raw, y, len(kept_classes), l2=l2)

    return {
        "model_type": "multinomial_logistic",
        "version": 2,
        "features": feature_names,
        "classes": kept_classes,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w.tolist(),
        "bias": b.tolist(),
        "l2": float(l2),
        "counts": {c: len(parsed_by_class[c]) for c in kept_classes},
        "cv_accuracy": cv_acc,
        "cv_method": cv_method,
        "cv_n": int(cv_n),
    }


def _predict_legacy_centroid(model: dict, features: dict) -> tuple[Optional[str], float]:
    feat_names = model.get("features", FEATURES)
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    std = np.where(std < 1e-9, 1.0, std)
    x = (_vec(features, feat_names, default=0.0) - mean) / std
    dists = sorted(
        (float(np.linalg.norm(x - np.asarray(c, dtype=np.float64))), label)
        for label, c in model["centroids"].items()
    )
    if not dists:
        return None, 0.0
    best_d, best_label = dists[0]
    if len(dists) == 1:
        return best_label, 1.0
    second_d = dists[1][0]
    total = best_d + second_d
    conf = (second_d - best_d) / total if total > 0 else 0.0
    return best_label, float(conf)


def predict(model: dict, features: dict) -> tuple[Optional[str], float]:
    """Return (page_kind, confidence).

    For multinomial logistic models, confidence is the calibrated posterior
    probability ``P(y_hat | x)``. For legacy ``"centroids"`` models, confidence
    is the normalized distance margin to the runner-up centroid.
    """
    if not model:
        return None, 0.0

    if "weights" in model and "bias" in model and "classes" in model:
        classes = model["classes"]
        if not classes:
            return None, 0.0
        if len(classes) == 1:
            return classes[0], 1.0
        feat_names = model.get("features", FEATURES)
        mean = np.asarray(model["mean"], dtype=np.float64)
        std = np.asarray(model["std"], dtype=np.float64)
        std = np.where(std < 1e-9, 1.0, std)
        # Missing/non-finite features impute to training mean (standardized 0.0).
        x = _vec(features, feat_names, default=mean)
        z = (x - mean) / std
        w = np.asarray(model["weights"], dtype=np.float64)
        b = np.asarray(model["bias"], dtype=np.float64)
        probs = _softmax_1d(w @ z + b)
        best_idx = int(np.argmax(probs))
        return classes[best_idx], float(probs[best_idx])

    if "centroids" in model:
        return _predict_legacy_centroid(model, features)

    return None, 0.0


def is_confident(confidence: float, threshold: Optional[float] = None) -> bool:
    """Return whether prediction confidence clears the auto-apply threshold."""
    limit = CONFIDENT_PROB if threshold is None else threshold
    return confidence >= limit


def save(model: dict, path: str) -> None:
    from .model import ensure_parent_dir

    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=2)


def load(path: str) -> Optional[dict]:
    import os

    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)

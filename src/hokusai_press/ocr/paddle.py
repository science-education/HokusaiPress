"""PaddleOCR adapters.

PaddleOCR 3.x returns rich result objects whose exact keys differ between
PP-OCR and PaddleOCR-VL. This module normalizes the useful parts into the
small HokusaiPress OCR contract: text lines plus optional layout boxes.
"""

from __future__ import annotations

import inspect
import os
import platform
import sys
import threading
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from .base import LayoutBox, OCRLine, OCRResult

_LAYOUT_IMAGE_LABELS = {
    "image",
    "figure",
    "figure_title",
    "chart",
    "table",
    "formula",
    "algorithm",
    "seal",
    "header_image",
    "footer_image",
}

_LAYOUT_LABEL_MAP = {
    "text": "text",
    "vertical_text": "text",
    "paragraph": "text",
    "title": "title",
    "doc_title": "title",
    "section_title": "title",
    "section_heading": "title",
    "caption": "caption",
    "figure_title": "caption",
    "table_title": "caption",
    "header": "running_head",
    "page_header": "running_head",
    "footer": "note",
    "page_footer": "note",
    "footnote": "note",
    "aside_text": "note",
    "number": "page_number",
    "page_number": "page_number",
    "image": "figure",
    "header_image": "figure",
    "footer_image": "figure",
    "figure": "figure",
    "chart": "chart",
    "table": "table",
    "formula": "equation",
    "algorithm": "figure",
    "seal": "figure",
}


def _device_for_paddle(device: str) -> str | None:
    if device in ("", "auto", None):
        return None
    if device == "npu":
        return "npu:0"
    if device == "mps":
        # PaddlePaddle local inference on Apple Silicon is CPU-only. The
        # accelerated Apple path is a separate MLX-VLM server backend.
        return "cpu"
    if device in ("gpu", "xpu", "mlu", "dcu", "metax_gpu", "iluvatar_gpu"):
        return f"{device}:0"
    return device


def _existing_model_dir(model_dir: str | None) -> str | None:
    return model_dir if model_dir and os.path.isdir(model_dir) else None


_dll_dirs = []
_dll_dir_paths = set()


def _ensure_openvino_dll_path() -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    try:
        import openvino
    except ImportError:
        return
    libs_dir = os.path.join(os.path.dirname(openvino.__file__), "libs")
    if not os.path.isdir(libs_dir):
        return
    if libs_dir not in _dll_dir_paths:
        _dll_dirs.append(os.add_dll_directory(libs_dir))
        _dll_dir_paths.add(libs_dir)


def _runtime_kwargs(engine: str | None, device: str) -> dict[str, Any]:
    if engine != "onnxruntime":
        paddle_device = _device_for_paddle(device)
        return {"device": paddle_device} if paddle_device else {}

    if device == "npu":
        _ensure_openvino_dll_path()
        return {
            "device": "cpu",
            "engine_config": {
                "providers": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
                "provider_options": [{"device_type": "NPU"}, {}],
            },
        }
    return {"device": _device_for_paddle(device) or "cpu"}


def _result_mapping(obj: Any) -> Mapping[str, Any]:
    if isinstance(obj, Mapping):
        return obj.get("res", obj)
    if hasattr(obj, "res") and isinstance(obj.res, Mapping):
        return obj.res
    if hasattr(obj, "json"):
        js = obj.json
        if isinstance(js, Mapping):
            return js.get("res", js)
    return {}


def _iter_results(output: Any) -> Iterable[Any]:
    if output is None:
        return []
    if isinstance(output, (str, bytes, Mapping)):
        return [output]
    try:
        return list(output)
    except TypeError:
        return [output]


def _to_float(v: Any) -> float:
    if hasattr(v, "item"):
        v = v.item()
    return float(v)


def _poly_to_box(poly: Any) -> tuple[float, float, float, float]:
    arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)
    return (_to_float(mins[0]), _to_float(mins[1]),
            _to_float(maxs[0]), _to_float(maxs[1]))


def _box_to_poly(box: Any) -> list[list[float]]:
    x0, y0, x1, y1 = [_to_float(v) for v in box]
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _box_rows(boxes: Any) -> list[Any]:
    if boxes is None:
        return []
    arr = np.asarray(boxes)
    if arr.ndim == 1 and arr.size == 4:
        return [arr.tolist()]
    return list(boxes)


def _poly_rows(polys: Any) -> list[Any]:
    if polys is None:
        return []
    arr = np.asarray(polys)
    if arr.ndim == 2 and arr.shape[-1] == 2:
        return [arr.tolist()]
    return list(polys)


def _dedupe_lines(lines: list[OCRLine]) -> list[OCRLine]:
    seen = set()
    out: list[OCRLine] = []
    for line in lines:
        box = line.get("box")
        key = (
            tuple(round(float(v), 1) for v in box) if box else None,
            line.get("text"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out


def _dedupe_layout_boxes(boxes: list[LayoutBox]) -> list[LayoutBox]:
    seen = set()
    out: list[LayoutBox] = []
    for item in boxes:
        box = item.get("box")
        key = (
            tuple(round(float(v), 1) for v in box) if box else None,
            item.get("label"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _build(cls, kwargs: dict[str, Any]):
    """Instantiate a Paddle class across minor API drift.

    Current PaddleOCR docs expose `engine` and `device`, while older releases
    used narrower constructor signatures. Filter unsupported kwargs via
    ``inspect.signature`` first, then retry by dropping optional keywords so
    importing HokusaiPress does not bind us to one exact PaddleOCR release.
    """
    base_kwargs = kwargs
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        sig = None
    if sig is not None and not any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        accepted = {
            name
            for name, p in sig.parameters.items()
            if name != "self"
            and p.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        base_kwargs = {k: v for k, v in kwargs.items() if k in accepted}

    keys_to_drop = [
        (),
        ("engine",),
        ("engine", "device"),
        ("engine", "device", "text_detection_model_dir", "text_recognition_model_dir"),
        ("engine", "device", "layout_detection_model_dir", "vl_rec_model_dir"),
        ("engine", "device", "layout_detection_model_dir", "vl_rec_model_dir",
         "layout_shape_mode"),
        ("engine", "device", "text_detection_model_dir", "text_recognition_model_dir",
         "layout_detection_model_dir", "vl_rec_model_dir", "layout_shape_mode"),
        ("engine", "device", "text_detection_model_dir", "text_recognition_model_dir",
         "layout_detection_model_dir", "vl_rec_model_dir", "layout_shape_mode",
         "use_layout_detection"),
        ("engine", "device", "engine_config",
         "text_detection_model_dir", "text_recognition_model_dir",
         "layout_detection_model_dir", "vl_rec_model_dir", "layout_shape_mode",
         "use_layout_detection"),
    ]
    last_error = None
    for drop in keys_to_drop:
        filtered = {k: v for k, v in base_kwargs.items() if k not in drop}
        try:
            return cls(**filtered)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and "Unknown argument:" not in str(exc):
                raise
            last_error = exc
    raise last_error  # type: ignore[misc]


def _normalize_lines(data: Any, source: str) -> list[OCRLine]:
    lines: list[OCRLine] = []

    # PaddleOCR 2.x style fallback: [[[poly], (text, score)], ...]
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            poly, rec = item[0], item[1]
            text, score = (rec[0], rec[1]) if isinstance(rec, (list, tuple)) else (None, None)
            lines.append({
                "polygon": np.asarray(poly, dtype=np.float32).reshape(-1, 2).tolist(),
                "box": _poly_to_box(poly),
                "text": str(text) if text else None,
                "det_score": None if score is None else _to_float(score),
                "source": source,
            })
        return lines
    if not isinstance(data, Mapping):
        return lines

    polys = _poly_rows(data.get("rec_polys", data.get("dt_polys")))
    boxes = _box_rows(data.get("rec_boxes"))
    texts = data.get("rec_texts", [])
    scores = data.get("rec_scores", data.get("dt_scores", []))
    if polys or boxes:
        n = max(len(texts), len(scores), len(polys), len(boxes))
        for i in range(n):
            poly = None if i >= len(polys) else polys[i]
            box = None if i >= len(boxes) else boxes[i]
            if poly is None and box is None:
                continue
            if box is None:
                norm_box = _poly_to_box(poly)
                norm_poly = np.asarray(poly, dtype=np.float32).reshape(-1, 2).tolist()
            else:
                norm_box = tuple(_to_float(v) for v in box)
                norm_poly = (_box_to_poly(norm_box) if poly is None else
                             np.asarray(poly, dtype=np.float32).reshape(-1, 2).tolist())
            lines.append({
                "polygon": norm_poly,
                "box": norm_box,  # type: ignore[typeddict-item]
                "text": None if i >= len(texts) else str(texts[i]) or None,
                "det_score": None if i >= len(scores) else _to_float(scores[i]),
                "source": source,
            })
        return lines

    raw_lines = data.get("lines", [])
    if isinstance(raw_lines, list):
        for item in raw_lines:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            poly, rec = item[0], item[1]
            text, score = (rec[0], rec[1]) if isinstance(rec, (list, tuple)) else (None, None)
            lines.append({
                "polygon": np.asarray(poly, dtype=np.float32).reshape(-1, 2).tolist(),
                "box": _poly_to_box(poly),
                "text": str(text) if text else None,
                "det_score": None if score is None else _to_float(score),
                "source": source,
            })
    return lines


def _normalize_layout_boxes(data: Mapping[str, Any], source: str) -> list[LayoutBox]:
    layout = data.get("layout_det_res") or data.get("layout_res") or {}
    if isinstance(layout, Mapping):
        boxes = layout.get("boxes", [])
    else:
        boxes = []
    out: list[LayoutBox] = []
    for item in boxes:
        if not isinstance(item, Mapping):
            continue
        raw_label = str(item.get("label", "")).lower()
        label = _LAYOUT_LABEL_MAP.get(raw_label, raw_label)
        coord = item.get("coordinate") or item.get("box") or item.get("bbox")
        if not coord or len(coord) < 4:
            continue
        if raw_label not in _LAYOUT_IMAGE_LABELS:
            continue
        out.append({
            "box": tuple(_to_float(v) for v in coord[:4]),  # type: ignore[typeddict-item]
            "label": label,
            "score": None if item.get("score") is None else _to_float(item["score"]),
            "source": source,
        })
    return out


def _block_box(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float32)
    if arr.size == 4:
        return tuple(_to_float(v) for v in arr.reshape(-1))  # type: ignore[return-value]
    if arr.ndim >= 2 and arr.shape[-1] == 2:
        return _poly_to_box(arr)
    return None


def _normalize_parsing_blocks(
    data: Mapping[str, Any], source: str
) -> tuple[list[OCRLine], list[LayoutBox]]:
    """Normalize PaddleOCR-VL-1.6's official ``parsing_res_list`` schema."""
    lines: list[OCRLine] = []
    layout_boxes: list[LayoutBox] = []
    blocks = data.get("parsing_res_list", [])
    if not isinstance(blocks, Iterable) or isinstance(blocks, (str, bytes, Mapping)):
        return lines, layout_boxes

    for block in blocks:
        if isinstance(block, Mapping):
            bbox = block.get("block_bbox", block.get("bbox"))
            raw_label = str(
                block.get("block_label", block.get("label", "text"))
            ).lower()
            content = block.get("block_content", block.get("content"))
            score = block.get("block_score", block.get("score"))
            polygon = block.get("polygon_points")
        else:
            # PaddleOCR 3.7 exposes parsing_res_list as PaddleOCRVLBlock
            # instances. Their JSON field names differ from their attributes.
            bbox = getattr(block, "bbox", None)
            raw_label = str(getattr(block, "label", "text")).lower()
            content = getattr(block, "content", None)
            score = getattr(block, "score", None)
            polygon = getattr(block, "polygon_points", None)

        box = _block_box(bbox)
        if box is None:
            box = _block_box(polygon)
        if box is None:
            continue
        label = _LAYOUT_LABEL_MAP.get(raw_label, raw_label)
        layout_boxes.append({
            "box": box,
            "label": label,
            "raw_label": raw_label,
            "score": None if score is None else _to_float(score),
            "source": source,
        })

        if content is None or raw_label in _LAYOUT_IMAGE_LABELS:
            continue
        text = str(content).strip()
        if not text:
            continue
        lines.append({
            "polygon": _box_to_poly(box),
            "box": box,
            "text": text,
            "det_score": None if score is None else _to_float(score),
            "source": source,
        })
    return lines, layout_boxes


def normalize_paddle_ocr_result(output: Any, source: str = "ppocr-v6") -> OCRResult:
    lines: list[OCRLine] = []
    for res in _iter_results(output):
        data = _result_mapping(res)
        if data:
            lines.extend(_normalize_lines(data, source))
        elif isinstance(res, list):
            lines.extend(_normalize_lines(res, source))  # type: ignore[arg-type]
    return {"lines": _dedupe_lines(lines), "layout_boxes": [], "raw": output}


def normalize_paddle_vl_result(output: Any, source: str = "paddle-vl") -> OCRResult:
    lines: list[OCRLine] = []
    layout_boxes: list[LayoutBox] = []
    for res in _iter_results(output):
        data = _result_mapping(res)
        if not data:
            continue
        block_lines, block_layout = _normalize_parsing_blocks(data, source)
        lines.extend(block_lines)
        layout_boxes.extend(block_layout)
        top_lines = _normalize_lines(data, source)
        lines.extend(top_lines)
        layout_boxes.extend(_normalize_layout_boxes(data, source))
        # Some PaddleOCR-VL builds nest OCR output under named sub-results.
        if not top_lines:
            for key in ("overall_ocr_res", "ocr_res", "text_det_res"):
                sub = data.get(key)
                if isinstance(sub, Mapping):
                    lines.extend(_normalize_lines(sub, source))
    return {
        "lines": _dedupe_lines(lines),
        "layout_boxes": _dedupe_layout_boxes(layout_boxes),
        "raw": output,
    }


class PPOCRv6Engine:
    def __init__(self, model_dir: str | None = None, device: str = "auto",
                 engine: str | None = "paddle"):
        from paddleocr import PaddleOCR  # lazy, optional dependency

        kwargs: dict[str, Any] = {
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "ocr_version": "PP-OCRv6",
            "engine": engine,
        }
        kwargs.update(_runtime_kwargs(engine, device))
        if existing := _existing_model_dir(model_dir):
            kwargs["text_detection_model_dir"] = existing
            kwargs["text_recognition_model_dir"] = existing
        self._ocr = _build(PaddleOCR, {k: v for k, v in kwargs.items() if v is not None})
        self._lock = threading.Lock()

    def __call__(self, image_bgr) -> OCRResult:
        with self._lock:
            return normalize_paddle_ocr_result(self._ocr.predict(image_bgr))

    def recognize_text(self, image_bgr) -> list[OCRLine]:
        return self(image_bgr).get("lines", [])


class PPStructureV3LayoutEngine:
    def __init__(self, model_dir: str | None = None, device: str = "auto",
                 engine: str | None = "paddle"):
        from paddleocr import PPStructureV3  # lazy, optional dependency

        kwargs: dict[str, Any] = {
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_layout_detection": True,
            "use_table_recognition": False,
            "use_formula_recognition": False,
            "use_chart_recognition": False,
            "use_seal_recognition": False,
            "use_region_detection": False,
            "engine": engine,
        }
        if platform.machine() not in ("x86_64", "AMD64"):
            kwargs["enable_mkldnn"] = False
        kwargs.update(_runtime_kwargs(engine, device))
        if existing := _existing_model_dir(model_dir):
            kwargs["layout_detection_model_dir"] = existing
        self._pipeline = _build(
            PPStructureV3,
            {k: v for k, v in kwargs.items() if v is not None},
        )
        self._lock = threading.Lock()

    def analyze_layout(self, image_bgr) -> list[LayoutBox]:
        with self._lock:
            result = normalize_paddle_vl_result(
                self._pipeline.predict(input=image_bgr),
                source="pp-structurev3",
            )
        return result.get("layout_boxes", [])


class PaddleOCRVLEngine:
    def __init__(self, model_dir: str | None = None, device: str = "auto",
                 engine: str | None = "paddle"):
        from paddleocr import PaddleOCRVL  # lazy, optional dependency

        if engine == "onnxruntime":
            raise ValueError(
                "PaddleOCR-VL-1.6 does not support runtime='onnxruntime' for "
                "the VL recognition model; use runtime='transformers', "
                "runtime='paddle', or a genai/server backend."
            )

        mlx_server = engine == "mlx"
        kwargs: dict[str, Any] = {
            "pipeline_version": "v1.6",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_layout_detection": True,
            # MLX accelerates the VLM recognition stage through its server;
            # PP-DocLayoutV3 still runs locally with Paddle on Apple Silicon.
            "engine": "paddle" if mlx_server else engine,
        }
        kwargs.update(_runtime_kwargs("paddle" if mlx_server else engine, device))
        if mlx_server:
            kwargs.update({
                "vl_rec_backend": "mlx-vlm-server",
                "vl_rec_server_url": os.environ.get(
                    "HOKUSAI_MLX_SERVER_URL", "http://127.0.0.1:8111/"
                ),
                "vl_rec_api_model_name": os.environ.get(
                    "HOKUSAI_MLX_MODEL",
                    "huggingfinger0/PaddleOCR-VL-1.6-8bit",
                ),
            })
        # The shared default `models/` directory contains hybrid-ocr ONNX
        # files, not Paddle models. Only opt into local Paddle weights when
        # the caller supplies the two explicit subdirectories; otherwise let
        # PaddleOCR download the official v1.6 models.
        if existing := _existing_model_dir(model_dir):
            layout_dir = os.path.join(existing, "paddleocr-vl-layout")
            vl_dir = os.path.join(existing, "PaddleOCR-VL-1.6")
            if os.path.isdir(layout_dir):
                kwargs["layout_detection_model_dir"] = layout_dir
            if os.path.isdir(vl_dir):
                kwargs["vl_rec_model_dir"] = vl_dir
        self._pipeline = _build(
            PaddleOCRVL,
            {k: v for k, v in kwargs.items() if v is not None},
        )
        self._lock = threading.Lock()

    def __call__(self, image_bgr) -> OCRResult:
        with self._lock:
            return normalize_paddle_vl_result(self._pipeline.predict(input=image_bgr))

    def recognize_text(self, image_bgr) -> list[OCRLine]:
        return self(image_bgr).get("lines", [])

    def analyze_layout(self, image_bgr) -> list[LayoutBox]:
        return self(image_bgr).get("layout_boxes", [])

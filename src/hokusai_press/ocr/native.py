"""Adapters for the native Yomitoku and NDL-OCR Lite pipelines."""

from __future__ import annotations

import argparse
import importlib
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .base import LayoutBox, OCRLine, OCRResult


def _box_from_polygon(points: Any) -> tuple[float, float, float, float]:
    polygon = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    x0, y0 = polygon.min(axis=0)
    x1, y1 = polygon.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def _yomitoku_device(device: str) -> str:
    if device not in ("", "auto"):
        return device
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def _configure_yomitoku_runtime(engine, device: str) -> None:
    # Yomitoku defaults to four DataLoader processes. Console entry points can
    # support that, but embedded/web callers and macOS spawn cannot reliably do
    # so. OCR inference is already batched, so keep it in-process.
    engine.recognizer._cfg.data.num_workers = 0
    if device != "mps":
        return

    # Yomitoku 0.4.1's device setter recognizes CUDA only and otherwise falls
    # back to CPU. Its DBNet and PARSeq models work on MPS, so move both models
    # explicitly until upstream accepts the native device name.
    import torch

    mps = torch.device("mps")
    for module in (engine.detector, engine.recognizer):
        module._device = mps
        module.model.to(mps)


class YomitokuOCREngine:
    """Yomitoku's native DBNet detector plus PARSeq recognizer."""

    def __init__(self, device: str = "auto"):
        from yomitoku.ocr import OCR

        configs = {"text_detector": {}, "text_recognizer": {}}
        runtime_device = _yomitoku_device(device)
        self._engine = OCR(
            configs=configs,
            device=runtime_device,
            visualize=False,
        )
        _configure_yomitoku_runtime(self._engine, runtime_device)
        self._lock = threading.Lock()

    def __call__(self, image_bgr) -> OCRResult:
        with self._lock:
            result, _ = self._engine(image_bgr)
        lines: list[OCRLine] = []
        for word in result.words:
            polygon = [[float(x), float(y)] for x, y in word.points]
            lines.append({
                "polygon": polygon,
                "box": _box_from_polygon(polygon),
                "text": word.content or None,
                "det_score": float(word.det_score),
                "source": "yomitoku",
            })
        return {"lines": lines, "layout_boxes": [], "raw": result}

    def recognize_text(self, image_bgr) -> list[OCRLine]:
        return self(image_bgr).get("lines", [])


_NDL_LAYOUT_LABELS = {
    2: "caption",
    3: "advertisement",
    4: "note",
    5: "note",
    6: "figure",
    7: "advertisement",
    8: "running_head",
    9: "page_number",
    10: "rubi",
    11: "chart",
    12: "equation",
    13: "colophon",
    15: "table",
    16: "title",
}


class _RecordingDetector:
    def __init__(self, detector):
        self._detector = detector
        self.detections = []

    def detect(self, image):
        self.detections = self._detector.detect(image)
        return self.detections

    def __getattr__(self, name):
        return getattr(self._detector, name)


def _is_blank_page(image_bgr: Any) -> bool:
    """Fast blank-page check for full-size page images (zero ink)."""
    if image_bgr is None or getattr(image_bgr, "ndim", 0) < 2 or image_bgr.size == 0:
        return False
    h, w = image_bgr.shape[:2]
    # Guard against skipping small synthetic images used in unit tests.
    if min(h, w) < 200 or max(h, w) < 400:
        return False
    if int(image_bgr[::8, ::8].min()) < 245:
        return False
    return int(image_bgr.min()) >= 245


def _is_real_deim_detector(detector: Any) -> bool:
    try:
        import onnxruntime
    except ImportError:
        return False
    return (
        isinstance(getattr(detector, "session", None), onnxruntime.InferenceSession)
        and hasattr(detector, "model_path")
        and hasattr(detector, "postprocess")
        and hasattr(detector, "input_names")
        and hasattr(detector, "output_names")
        and hasattr(detector, "input_height")
        and hasattr(detector, "input_width")
        and hasattr(detector, "_mean")
        and hasattr(detector, "_inv_std")
    )


def _create_tuned_cpu_session(model_path: str, intra_op_num_threads: int) -> Any:
    import onnxruntime

    opt_session = onnxruntime.SessionOptions()
    opt_session.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    opt_session.intra_op_num_threads = intra_op_num_threads
    opt_session.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        model_path,
        opt_session,
        providers=["CPUExecutionProvider"],
    )


def _clone_deim_with_tuned_cpu_session(
    template: Any,
    intra_op_num_threads: int,
) -> Any:
    """Create a fresh DEIM instance with a thread-capped CPU ORT session."""
    det = template.__class__.__new__(template.__class__)
    det.model_path = template.model_path
    det.class_mapping_path = template.class_mapping_path
    det.image_width = template.image_width
    det.image_height = template.image_height
    det.device = template.device
    det.score_threshold = template.score_threshold
    det.conf_threshold = template.conf_threshold
    det.iou_threshold = template.iou_threshold
    det.overlap_threshold = template.overlap_threshold
    det.colorlist = template.colorlist
    det._mean = template._mean
    det._inv_std = template._inv_std
    det.classes = template.classes
    det.markdown_styles = getattr(template, "markdown_styles", {})
    det.color_palette = getattr(template, "color_palette", None)

    session = _create_tuned_cpu_session(template.model_path, intra_op_num_threads)
    det.session = session
    det.model_inputs = session.get_inputs()
    det.input_names = [inp.name for inp in det.model_inputs]
    det.input_shape = det.model_inputs[0].shape
    det.model_output = session.get_outputs()
    det.output_names = [out.name for out in det.model_output]
    det.input_height, det.input_width = det.input_shape[2:]
    return det


class _FastDEIMDetector:
    """OpenCV + LUT preprocessor wrapper around a real DEIM detector.

    Avoids allocating a full (max_wh, max_wh, 3) zero-padded buffer, converting
    through PIL, and doing float32 HWC->CHW copies on every page.
    """

    def __init__(self, detector: Any):
        self._detector = detector
        self._input_height = int(detector.input_height)
        self._input_width = int(detector.input_width)
        self._orig_size = np.array(
            [[self._input_height, self._input_width]], dtype=np.int64
        )
        mean = np.asarray(detector._mean, dtype=np.float32)
        inv_std = np.asarray(detector._inv_std, dtype=np.float32)
        values = np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0)
        self._lut = np.empty((256, 3), dtype=np.float32)
        for c in range(3):
            self._lut[:, c] = (values - mean[c]) * inv_std[c]
        # DEIM pads uint8 with 0 BEFORE normalizing, so padded pixels hold lut[0].
        self._pad_vals = self._lut[0].copy()

    def preprocess(self, img: np.ndarray) -> tuple[int, np.ndarray | None]:
        if (
            img is None
            or img.ndim != 3
            or img.shape[2] != 3
            or img.dtype != np.uint8
            or img.shape[0] == 0
            or img.shape[1] == 0
        ):
            return 0, None
        h, w = img.shape[:2]
        ih, iw = self._input_height, self._input_width
        max_wh = max(h, w)
        scale = iw / float(max_wh) if ih == iw else min(iw / float(w), ih / float(h))
        new_w = max(1, min(iw, int(round(w * scale))))
        new_h = max(1, min(ih, int(round(h * scale))))
        from PIL import Image

        resized = np.asarray(
            Image.fromarray(img).resize((new_w, new_h), Image.Resampling.BICUBIC)
        )

        tensor = np.empty((1, 3, ih, iw), dtype=np.float32)
        lut = self._lut
        pad_vals = self._pad_vals
        for c in range(3):
            tensor[0, c, :, :] = pad_vals[c]
            tensor[0, c, :new_h, :new_w] = lut[resized[:, :, c], c]
        return max_wh, tensor

    def detect(self, img: np.ndarray):
        max_wh, input_tensor = self.preprocess(img)
        if input_tensor is None:
            return self._detector.detect(img)
        det = self._detector
        # Pool guarantees exclusive ownership of this detector during detect().
        det.image_width = max_wh
        det.image_height = max_wh
        outputs = det.session.run(
            det.output_names,
            {
                det.input_names[0]: input_tensor,
                det.input_names[1]: self._orig_size,
            },
        )
        return det.postprocess(outputs)

    def __getattr__(self, name: str):
        return getattr(self._detector, name)


def _ndl_args(
    base_dir: Path,
    device: str,
    *,
    enable_tcy: bool = True,
) -> argparse.Namespace:
    model_dir = base_dir / "model"
    config_dir = base_dir / "config"
    args = argparse.Namespace(
        det_weights=None,
        det_classes=str(config_dir / "ndl.yaml"),
        det_score_threshold=0.2,
        det_conf_threshold=0.25,
        det_iou_threshold=0.2,
        det_overlap_threshold=0.9,
        rec_weights30=None,
        rec_weights50=None,
        rec_weights=None,
        rec_classes=str(config_dir / "NDLmoji.yaml"),
        device="cuda" if device == "cuda" else "cpu",
        enable_tcy=enable_tcy,
    )
    try:
        import model_download
    except ImportError:
        # Legacy ndlocr-lite v1.x bundled model filenames.
        args.det_weights = str(model_dir / "deim-s-1024x1024.onnx")
        args.rec_weights30 = str(
            model_dir / "parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx"
        )
        args.rec_weights50 = str(
            model_dir / "parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx"
        )
        args.rec_weights = str(
            model_dir / "parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx"
        )
    else:
        model_download.resolve_model_paths(args, model_dir)
    return args


def _detections_to_layout_boxes(detections: list[dict[str, Any]]) -> list[LayoutBox]:
    layout_boxes: list[LayoutBox] = []
    for item in detections:
        class_id = int(item["class_index"])
        label = _NDL_LAYOUT_LABELS.get(class_id)
        if label is None:
            continue
        x0, y0, x1, y1 = (float(v) for v in item["box"])
        layout_boxes.append({
            "box": (x0, y0, x1, y1),
            "label": label,
            "raw_label": str(item.get("class_name", "")),
            "class_id": class_id,
            "score": float(item.get("confidence", 0.0)),
            "source": "ndlocr-lite",
        })
    return layout_boxes


class NdlocrLiteEngine:
    """Official NDL-OCR Lite DEIMv2 detector plus PARSeq cascade."""

    def __init__(self, device: str = "auto", enable_tcy: bool = True):
        try:
            ndl = importlib.import_module("ocr")
        except ImportError as exc:
            raise ImportError(
                "NDL-OCR Lite is not installed; install the 'ocr' or 'mac-ocr' extra"
            ) from exc
        if not hasattr(ndl, "_run_ocr_on_image_array"):
            raise ImportError("the installed 'ocr' module is not NDL-OCR Lite")

        args = _ndl_args(
            Path(ndl.__file__).resolve().parent,
            device,
            enable_tcy=enable_tcy,
        )
        self._args = args
        self._ndl = ndl
        primary = ndl.get_detector(args)
        self._use_fast_deim = _is_real_deim_detector(primary)
        self._is_cpu = args.device != "cuda"
        cpu_count = os.cpu_count() or 4
        self._max_concurrency = min(4, max(1, cpu_count // 2))
        # Match PARSEQ (intra_op_num_threads=1) for pooled concurrent CPU DEIM
        # sessions: under real DEIM + multi-threaded PARSeq cascade load, t=1
        # avoids ORT spin-wait contention (measured 8.65s vs 9.94s for 20 pages
        # on 10 cores with workers=4).
        self._threads_per_det = 1
        wrapped_primary = _FastDEIMDetector(primary) if self._use_fast_deim else primary
        # Kept for backward compatibility with callers/tests inspecting _detector.
        self._detector = _RecordingDetector(wrapped_primary)
        self._primary_detector = wrapped_primary
        # Retune the primary CPU session lazily once real concurrency appears so
        # single-threaded callers keep full-core throughput with zero reload cost.
        self._primary_needs_retune = (
            self._use_fast_deim and self._is_cpu and self._max_concurrency > 1
        )
        self._concurrency_seen = False

        # PARSEQ and TateChuYokoWrapper are stateless with intra_op_num_threads=1
        # on CPU, so all worker threads share the three recognizers lock-free.
        self._recognizer30 = ndl.get_recognizer(args, args.rec_weights30)
        self._recognizer50 = ndl.get_recognizer(args, args.rec_weights50)
        self._recognizer100 = ndl.get_recognizer(args, args.rec_weights)
        self._run = ndl._run_ocr_on_image_array

        self._pool_cond = threading.Condition(threading.Lock())
        self._idle_detectors: list[Any] = [wrapped_primary]
        self._created_detectors = 1
        self._creating_detectors = 0

    def _create_pool_detector(self) -> Any:
        if self._use_fast_deim and self._is_cpu:
            det = _clone_deim_with_tuned_cpu_session(
                self._primary_detector._detector,
                self._threads_per_det,
            )
            return _FastDEIMDetector(det)
        det = self._ndl.get_detector(self._args)
        return _FastDEIMDetector(det) if _is_real_deim_detector(det) else det

    def _acquire_detector(self) -> Any:
        create = False
        with self._pool_cond:
            while True:
                if self._idle_detectors:
                    return self._idle_detectors.pop()
                if (
                    self._created_detectors + self._creating_detectors
                    < self._max_concurrency
                ):
                    self._creating_detectors += 1
                    self._concurrency_seen = True
                    create = True
                    break
                self._pool_cond.wait()

        if create:
            try:
                det = self._create_pool_detector()
            except BaseException:
                with self._pool_cond:
                    self._creating_detectors -= 1
                    self._pool_cond.notify()
                raise
            with self._pool_cond:
                self._creating_detectors -= 1
                self._created_detectors += 1
            return det

    def _release_detector(self, det: Any) -> None:
        needs_retune = False
        with self._pool_cond:
            if (
                det is self._primary_detector
                and self._concurrency_seen
                and self._primary_needs_retune
            ):
                self._primary_needs_retune = False
                needs_retune = True
            else:
                self._idle_detectors.append(det)
                self._pool_cond.notify()
                return

        if needs_retune:
            try:
                raw_det = det._detector
                raw_det.session = _create_tuned_cpu_session(
                    raw_det.model_path, self._threads_per_det
                )
            finally:
                with self._pool_cond:
                    self._idle_detectors.append(det)
                    self._pool_cond.notify()

    def __call__(self, image_bgr) -> OCRResult:
        if _is_blank_page(image_bgr):
            return {"lines": [], "layout_boxes": [], "raw": {}}
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        det = self._acquire_detector()
        try:
            recording_det = _RecordingDetector(det)
            result = self._run(
                detector=recording_det,
                recognizer30=self._recognizer30,
                recognizer50=self._recognizer50,
                recognizer100=self._recognizer100,
                inputname="page.png",
                img=image_rgb,
                outputpath=os.devnull,
                save_viz=False,
            )
            detections = [dict(item) for item in recording_det.detections]
        finally:
            self._release_detector(det)

        lines: list[OCRLine] = []
        for item in result.get("json_lines", []):
            x0, y0, x1, y1 = _box_from_polygon(item["boundingBox"])
            polygon = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            lines.append({
                "polygon": polygon,
                "box": (x0, y0, x1, y1),
                "text": item.get("text") or None,
                "det_score": float(item.get("confidence", 0.0)),
                "source": "ndlocr-lite",
            })

        return {
            "lines": lines,
            "layout_boxes": _detections_to_layout_boxes(detections),
            "raw": result,
        }

    def recognize_text(self, image_bgr) -> list[OCRLine]:
        return self(image_bgr).get("lines", [])

    def analyze_layout(self, image_bgr) -> list[LayoutBox]:
        if _is_blank_page(image_bgr):
            return []
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        det = self._acquire_detector()
        try:
            detections = [dict(item) for item in det.detect(image_rgb)]
        finally:
            self._release_detector(det)
        return _detections_to_layout_boxes(detections)

import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor

from pathlib import Path

import numpy as np

from hokusai_press.ocr.native import (
    NdlocrLiteEngine,
    YomitokuOCREngine,
    _ndl_args,
)


class _Word:
    points = [[1, 2], [11, 2], [11, 12], [1, 12]]
    content = "科学"
    det_score = 0.9
    rec_score = 0.8


class _YomitokuResult:
    words = [_Word()]


class _FakeYomitokuOCR:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.recognizer = types.SimpleNamespace(
            _cfg=types.SimpleNamespace(data=types.SimpleNamespace(num_workers=4))
        )
        self.detector = object()

    def __call__(self, image):
        return _YomitokuResult(), None


class _FakeDetector:
    def detect(self, image):
        return [{
            "box": [20, 30, 80, 90],
            "class_index": 6,
            "class_name": "block_fig",
            "confidence": 0.95,
        }]


class _FakeNdlModule(types.ModuleType):
    __file__ = "/tmp/ndlocr-lite/ocr.py"

    @staticmethod
    def get_detector(args):
        return _FakeDetector()

    @staticmethod
    def get_recognizer(args, weights_path=None):
        return object()

    @staticmethod
    def _run_ocr_on_image_array(**kwargs):
        kwargs["detector"].detect(kwargs["img"])
        return {
            "json_lines": [{
                "boundingBox": [[2, 3], [2, 13], [12, 3], [12, 13]],
                "text": "研究",
                "confidence": 0.85,
            }],
        }


def test_yomitoku_native_engine_normalizes_words(monkeypatch):
    module = types.ModuleType("yomitoku.ocr")
    module.OCR = _FakeYomitokuOCR
    monkeypatch.setitem(sys.modules, "yomitoku.ocr", module)

    engine = YomitokuOCREngine(device="cpu")
    result = engine(np.zeros((20, 20, 3), dtype=np.uint8))

    assert result["lines"] == [{
        "polygon": [[1.0, 2.0], [11.0, 2.0], [11.0, 12.0], [1.0, 12.0]],
        "box": (1.0, 2.0, 11.0, 12.0),
        "text": "科学",
        "det_score": 0.9,
        "source": "yomitoku",
    }]
    assert engine._engine.recognizer._cfg.data.num_workers == 0


def test_ndlocr_native_engine_normalizes_lines_and_layout(monkeypatch):
    monkeypatch.setitem(sys.modules, "ocr", _FakeNdlModule("ocr"))
    monkeypatch.setitem(sys.modules, "model_download", None)

    engine = NdlocrLiteEngine(device="cpu")
    result = engine(np.zeros((100, 100, 3), dtype=np.uint8))

    assert result["lines"][0]["text"] == "研究"
    assert result["lines"][0]["box"] == (2.0, 3.0, 12.0, 13.0)
    assert result["layout_boxes"] == [{
        "box": (20.0, 30.0, 80.0, 90.0),
        "label": "figure",
        "raw_label": "block_fig",
        "class_id": 6,
        "score": 0.95,
        "source": "ndlocr-lite",
    }]


def test_ndlocr_native_engine_does_not_mix_layout_boxes_across_threads(monkeypatch):
    page1_left_lock = threading.Event()
    page2_finished = threading.Event()

    class _SyncLines(list):
        def __init__(self, items, page_id):
            super().__init__(items)
            self._page_id = page_id

        def __iter__(self):
            if self._page_id == 1:
                page1_left_lock.set()
                assert page2_finished.wait(timeout=5.0)
            return super().__iter__()

    class _PerPageDetector:
        def detect(self, image):
            page_id = int(image[0, 0, 0])
            return [{
                "box": [page_id * 100, 10, page_id * 100 + 50, 60],
                "class_index": 6,
                "class_name": "block_fig",
                "confidence": 0.95,
            }]

    class _PerPageNdlModule(types.ModuleType):
        __file__ = "/tmp/ndlocr-lite/ocr.py"

        @staticmethod
        def get_detector(args):
            return _PerPageDetector()

        @staticmethod
        def get_recognizer(args, weights_path=None):
            return object()

        @staticmethod
        def _run_ocr_on_image_array(**kwargs):
            img = kwargs["img"]
            page_id = int(img[0, 0, 0])
            kwargs["detector"].detect(img)
            return {
                "json_lines": _SyncLines([{
                    "boundingBox": [[page_id, 0], [page_id + 10, 0], [page_id + 10, 10], [page_id, 10]],
                    "text": f"page-{page_id}",
                    "confidence": 0.9,
                }], page_id),
            }

    monkeypatch.setitem(sys.modules, "ocr", _PerPageNdlModule("ocr"))
    monkeypatch.setitem(sys.modules, "model_download", None)
    engine = NdlocrLiteEngine(device="cpu")

    def run_page1():
        img = np.full((10, 10, 3), 1, dtype=np.uint8)
        return engine(img)

    def run_page2():
        assert page1_left_lock.wait(timeout=5.0)
        img = np.full((10, 10, 3), 2, dtype=np.uint8)
        res = engine(img)
        page2_finished.set()
        return res

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(run_page1)
        f2 = pool.submit(run_page2)
        res1 = f1.result(timeout=5.0)
        res2 = f2.result(timeout=5.0)

    assert res1["lines"][0]["text"] == "page-1"
    assert res1["layout_boxes"][0]["box"] == (100.0, 10.0, 150.0, 60.0)
    assert res2["lines"][0]["text"] == "page-2"
    assert res2["layout_boxes"][0]["box"] == (200.0, 10.0, 250.0, 60.0)


def test_ndlocr_native_engine_parallel_threads_preserve_per_page_layout(monkeypatch):
    class _PerPageDetector:
        def detect(self, image):
            page_id = int(image[0, 0, 0])
            return [{
                "box": [page_id * 10, 0, page_id * 10 + 5, 5],
                "class_index": 6,
                "class_name": "block_fig",
                "confidence": 0.9,
            }]

    class _PerPageNdlModule(types.ModuleType):
        __file__ = "/tmp/ndlocr-lite/ocr.py"

        @staticmethod
        def get_detector(args):
            return _PerPageDetector()

        @staticmethod
        def get_recognizer(args, weights_path=None):
            return object()

        @staticmethod
        def _run_ocr_on_image_array(**kwargs):
            img = kwargs["img"]
            page_id = int(img[0, 0, 0])
            kwargs["detector"].detect(img)
            return {
                "json_lines": [{
                    "boundingBox": [[0, 0], [5, 0], [5, 5], [0, 5]],
                    "text": f"page-{page_id}",
                    "confidence": 0.9,
                }],
            }

    monkeypatch.setitem(sys.modules, "ocr", _PerPageNdlModule("ocr"))
    monkeypatch.setitem(sys.modules, "model_download", None)
    engine = NdlocrLiteEngine(device="cpu")

    def worker(page_id):
        img = np.full((8, 8, 3), page_id, dtype=np.uint8)
        res = engine(img)
        assert res["lines"][0]["text"] == f"page-{page_id}"
        assert res["layout_boxes"][0]["box"] == (page_id * 10.0, 0.0, page_id * 10.0 + 5.0, 5.0)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, i) for i in range(1, 25)]
        for f in futures:
            f.result(timeout=5.0)


def test_hybrid_engine_serializes_concurrent_calls(monkeypatch):
    from hokusai_press.ocr.hybrid import HybridOCREngine

    state_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    first_entered = threading.Event()

    class _FakeHybridOCR:
        def __init__(self, **kwargs):
            pass

        def __call__(self, image_bgr):
            nonlocal in_flight, max_in_flight
            with state_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                if int(image_bgr[0, 0, 0]) == 1:
                    first_entered.set()
                    threading.Event().wait(0.05)
                return {"lines": [{"text": f"p{int(image_bgr[0, 0, 0])}"}], "layout_boxes": []}
            finally:
                with state_lock:
                    in_flight -= 1

    fake_pipeline_mod = types.ModuleType("hybrid_ocr.pipeline")
    fake_pipeline_mod.HybridOCR = _FakeHybridOCR
    monkeypatch.setitem(sys.modules, "hybrid_ocr", types.ModuleType("hybrid_ocr"))
    monkeypatch.setitem(sys.modules, "hybrid_ocr.pipeline", fake_pipeline_mod)

    engine = HybridOCREngine(model_dir=".", device="cpu")

    def call1():
        return engine(np.full((4, 4, 3), 1, dtype=np.uint8))

    def call2():
        assert first_entered.wait(timeout=5.0)
        return engine(np.full((4, 4, 3), 2, dtype=np.uint8))

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(call1)
        f2 = pool.submit(call2)
        r1 = f1.result(timeout=5.0)
        r2 = f2.result(timeout=5.0)

    assert max_in_flight == 1
    assert r1["lines"][0]["text"] == "p1"
    assert r2["lines"][0]["text"] == "p2"


def test_oop_engine_serializes_concurrent_calls(tmp_path):
    import json
    import queue as queue_mod
    from hokusai_press.ocr.oop import OutOfProcessEngine

    engine = OutOfProcessEngine()
    req1_sent = threading.Event()
    in_flight_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    class _FakeStdin:
        def __init__(self, out_q):
            self._out_q = out_q

        def write(self, data):
            nonlocal in_flight, max_in_flight
            req = json.loads(data)
            img = np.load(req["image_npy"])
            page_id = int(img[0, 0, 0])
            with in_flight_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)

            def respond():
                nonlocal in_flight
                if page_id == 1:
                    req1_sent.set()
                    threading.Event().wait(0.05)
                resp = {
                    "lines": [{"box": [0, 0, 10, 10], "text": f"page-{page_id}", "score": 0.9}],
                    "layout_boxes": [{"box": [page_id * 10, 0, page_id * 10 + 5, 5], "label": "figure"}],
                }
                with in_flight_lock:
                    in_flight -= 1
                self._out_q.put(json.dumps(resp) + "\n")

            threading.Thread(target=respond, daemon=True).start()

        def flush(self):
            pass

        def close(self):
            pass

    class _FakeProc:
        def __init__(self, out_q):
            self.stdin = _FakeStdin(out_q)
            self.stdout = object()

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    engine._stdout_queue = queue_mod.Queue()
    engine._proc = _FakeProc(engine._stdout_queue)
    engine._start = lambda: None

    def call1():
        return engine(np.full((4, 4, 3), 1, dtype=np.uint8))

    def call2():
        assert req1_sent.wait(timeout=5.0)
        return engine(np.full((4, 4, 3), 2, dtype=np.uint8))

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(call1)
        f2 = pool.submit(call2)
        r1 = f1.result(timeout=5.0)
        r2 = f2.result(timeout=5.0)

    assert max_in_flight == 1
    assert r1["lines"][0]["text"] == "page-1"
    assert r1["layout_boxes"][0]["box"] == (10.0, 0.0, 15.0, 5.0)
    assert r2["lines"][0]["text"] == "page-2"
    assert r2["layout_boxes"][0]["box"] == (20.0, 0.0, 25.0, 5.0)


def test_ndl_args_resolves_v2_models_via_model_download(monkeypatch):
    calls = []
    fake_md = types.ModuleType("model_download")

    def resolve_model_paths(args, bundled_dir):
        calls.append((args, bundled_dir))
        assert args.det_weights is None
        assert args.rec_weights30 is None
        assert args.rec_weights50 is None
        assert args.rec_weights is None
        args.det_weights = "/cache/deim-s-1024x1024-261124.onnx"
        args.rec_weights30 = "/cache/parseq-ndl-24x256-30-tiny-499epoch-261124.onnx"
        args.rec_weights50 = "/cache/parseq-ndl-24x384-50-tiny-278epoch-261124.onnx"
        args.rec_weights = "/cache/parseq-ndl-24x768-100-tiny-153epoch-261124.onnx"

    fake_md.resolve_model_paths = resolve_model_paths
    monkeypatch.setitem(sys.modules, "model_download", fake_md)

    base_dir = Path("/opt/ndlocr-lite")
    args = _ndl_args(base_dir, "cuda")

    assert len(calls) == 1
    assert calls[0][1] == base_dir / "model"
    assert args.det_weights == "/cache/deim-s-1024x1024-261124.onnx"
    assert args.rec_weights30 == "/cache/parseq-ndl-24x256-30-tiny-499epoch-261124.onnx"
    assert args.rec_weights50 == "/cache/parseq-ndl-24x384-50-tiny-278epoch-261124.onnx"
    assert args.rec_weights == "/cache/parseq-ndl-24x768-100-tiny-153epoch-261124.onnx"
    assert args.det_classes == str(base_dir / "config" / "ndl.yaml")
    assert args.rec_classes == str(base_dir / "config" / "NDLmoji.yaml")
    assert args.det_overlap_threshold == 0.9
    assert args.device == "cuda"
    assert args.enable_tcy is True

    args_no_tcy = _ndl_args(base_dir, "mps", enable_tcy=False)
    assert args_no_tcy.device == "cpu"
    assert args_no_tcy.enable_tcy is False


def test_ndl_args_falls_back_to_v1_filenames_without_model_download(monkeypatch):
    monkeypatch.setitem(sys.modules, "model_download", None)

    base_dir = Path("/opt/ndlocr-lite")
    args = _ndl_args(base_dir, "cpu")

    model_dir = base_dir / "model"
    assert args.det_weights == str(model_dir / "deim-s-1024x1024.onnx")
    assert args.rec_weights30 == str(
        model_dir / "parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx"
    )
    assert args.rec_weights50 == str(
        model_dir / "parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx"
    )
    assert args.rec_weights == str(
        model_dir / "parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx"
    )
    assert args.det_classes == str(base_dir / "config" / "ndl.yaml")
    assert args.rec_classes == str(base_dir / "config" / "NDLmoji.yaml")
    assert args.det_overlap_threshold == 0.9
    assert args.device == "cpu"
    assert args.enable_tcy is True


def test_ndlocr_native_engine_runs_concurrent_calls_in_parallel(monkeypatch):
    barrier = threading.Barrier(2)
    created_detectors = []
    create_lock = threading.Lock()
    state_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    class _ConcurrentDetector:
        def __init__(self, det_id):
            self.det_id = det_id

        def detect(self, image):
            page_id = int(image[0, 0, 0])
            return [{
                "box": [page_id * 100, 10, page_id * 100 + 40, 50],
                "class_index": 6,
                "class_name": "block_fig",
                "confidence": 0.9,
            }]

    class _ConcurrentNdlModule(types.ModuleType):
        __file__ = "/tmp/ndlocr-lite/ocr.py"

        @staticmethod
        def get_detector(args):
            with create_lock:
                det = _ConcurrentDetector(len(created_detectors))
                created_detectors.append(det)
                return det

        @staticmethod
        def get_recognizer(args, weights_path=None):
            return object()

        @staticmethod
        def _run_ocr_on_image_array(**kwargs):
            nonlocal in_flight, max_in_flight
            img = kwargs["img"]
            page_id = int(img[0, 0, 0])
            with state_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                # Would deadlock if __call__ held a global lock.
                barrier.wait(timeout=5.0)
                kwargs["detector"].detect(img)
                barrier.wait(timeout=5.0)
                return {
                    "json_lines": [{
                        "boundingBox": [[0, 0], [10, 0], [10, 10], [0, 10]],
                        "text": f"page-{page_id}",
                        "confidence": 0.9,
                    }],
                }
            finally:
                with state_lock:
                    in_flight -= 1

    monkeypatch.setattr("hokusai_press.ocr.native.os.cpu_count", lambda: 8)
    monkeypatch.setitem(sys.modules, "ocr", _ConcurrentNdlModule("ocr"))
    monkeypatch.setitem(sys.modules, "model_download", None)

    engine = NdlocrLiteEngine(device="cpu")
    # Lazy pool creates only the primary detector at init.
    assert len(created_detectors) == 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(engine, np.full((12, 12, 3), 1, dtype=np.uint8))
        f2 = pool.submit(engine, np.full((12, 12, 3), 2, dtype=np.uint8))
        r1 = f1.result(timeout=5.0)
        r2 = f2.result(timeout=5.0)

    assert max_in_flight == 2
    assert len(created_detectors) == 2
    assert r1["lines"][0]["text"] == "page-1"
    assert r1["layout_boxes"][0]["box"] == (100.0, 10.0, 140.0, 50.0)
    assert r2["lines"][0]["text"] == "page-2"
    assert r2["layout_boxes"][0]["box"] == (200.0, 10.0, 240.0, 50.0)


def test_ndlocr_native_engine_skips_blank_full_page_only(monkeypatch):
    calls = []

    class _CountingDetector:
        def detect(self, image):
            calls.append(image.shape)
            return []

    class _CountingNdlModule(types.ModuleType):
        __file__ = "/tmp/ndlocr-lite/ocr.py"

        @staticmethod
        def get_detector(args):
            return _CountingDetector()

        @staticmethod
        def get_recognizer(args, weights_path=None):
            return object()

        @staticmethod
        def _run_ocr_on_image_array(**kwargs):
            kwargs["detector"].detect(kwargs["img"])
            return {"json_lines": []}

    monkeypatch.setitem(sys.modules, "ocr", _CountingNdlModule("ocr"))
    monkeypatch.setitem(sys.modules, "model_download", None)

    engine = NdlocrLiteEngine(device="cpu")

    blank = np.full((600, 400, 3), 255, dtype=np.uint8)
    assert engine(blank) == {"lines": [], "layout_boxes": [], "raw": {}}
    assert engine.analyze_layout(blank) == []
    assert calls == []

    # Single dark pixel off the ::8 stride must NOT be skipped.
    tiny_ink = blank.copy()
    tiny_ink[3, 5] = 0
    engine(tiny_ink)
    engine.analyze_layout(tiny_ink)
    assert len(calls) == 2


def test_fast_deim_preprocess_matches_zero_padded_normalization():
    from hokusai_press.ocr.native import _FastDEIMDetector

    fake_det = types.SimpleNamespace(
        input_height=64,
        input_width=64,
        _mean=np.array([0.485, 0.456, 0.406], dtype=np.float32),
        _inv_std=np.reciprocal(np.array([0.229, 0.224, 0.225], dtype=np.float32)),
    )
    fast = _FastDEIMDetector(fake_det)

    img = np.full((128, 64, 3), 255, dtype=np.uint8)
    max_wh, tensor = fast.preprocess(img)
    assert max_wh == 128
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous

    expected_white = (1.0 - fake_det._mean) * fake_det._inv_std
    expected_pad = (0.0 - fake_det._mean) * fake_det._inv_std
    for c in range(3):
        np.testing.assert_allclose(tensor[0, c, :64, :32], expected_white[c], atol=1e-6)
        np.testing.assert_allclose(tensor[0, c, :64, 32:], expected_pad[c], atol=1e-6)

    # Non-BGR/RGB uint8 inputs fall back cleanly.
    assert fast.preprocess(np.zeros((32, 32), dtype=np.uint8)) == (0, None)

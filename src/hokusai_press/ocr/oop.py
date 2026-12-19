"""Out-of-process OCR adapter for dependency-isolated engines."""

from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import weakref
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .base import LayoutBox, OCRLine, OCRResult


def _atexit_close_engine(engine_ref: weakref.ReferenceType[OutOfProcessEngine]) -> None:
    engine = engine_ref()
    if engine is not None:
        engine.close()


DEFAULT_WORKER_PYTHON = os.environ.get("HOKUSAI_DEIM_PYTHON", sys.executable)
DEFAULT_WORKER_SCRIPT = (
    Path(__file__).resolve().parents[3] / "engines" / "deim" / "deim_worker.py"
)


class OutOfProcessEngine:
    def __init__(
        self,
        worker_python: str | None = None,
        worker_script: str | Path | None = None,
        device: str = "cpu",
        response_timeout: float = 300.0,
    ):
        self.worker_python = str(worker_python or DEFAULT_WORKER_PYTHON)
        self.worker_script = str(worker_script or DEFAULT_WORKER_SCRIPT)
        self.device = device
        self.response_timeout = response_timeout
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stdout_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._shm: SharedMemory | None = None
        self._shm_size: int = 0
        # Enabled when _start() spawns our worker (which understands shm).
        # Legacy test fixtures that inject a fake _proc without calling _start()
        # fall back to image_npy automatically.
        self._shm_capable: bool = False
        self._atexit_cb = lambda ref=weakref.ref(self): _atexit_close_engine(ref)
        atexit.register(self._atexit_cb)

    def capabilities(self) -> dict[str, Any]:
        return {
            "name": "deim-oop",
            "role": "both",
            "speed_score": 0.5,
            "accuracy_score": 0.7,
            "supports": {
                "npu": False,
                "vertical": True,
                "layout_classes": True,
            },
            "license": "CC-BY-4.0",
        }

    def __call__(self, image_bgr: np.ndarray) -> OCRResult:
        result = self._infer(image_bgr)
        return {
            "lines": self._normalize_lines(result.get("lines", [])),
            "layout_boxes": self._normalize_layout_boxes(result.get("layout_boxes", [])),
            "raw": result,
        }

    def recognize_text(self, image_bgr: np.ndarray) -> list[OCRLine]:
        return self(image_bgr).get("lines", [])

    def analyze_layout(self, image_bgr: np.ndarray) -> list[LayoutBox]:
        result = self._infer(image_bgr, mode="layout")
        return self._normalize_layout_boxes(result.get("layout_boxes", []))

    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        cmd = [
            self.worker_python,
            self.worker_script,
            "--device",
            self.device,
        ]
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            env=env,
            text=True,
            encoding="utf-8",
            errors="strict",
            bufsize=1,
        )
        self._shm_capable = True
        self._stdout_queue = queue.Queue()
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stdout_thread.start()

    def _read_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            self._stdout_queue.put(line)
        self._stdout_queue.put(None)

    def _ensure_shm(self, nbytes: int) -> SharedMemory | None:
        """Return a reusable SharedMemory segment of at least ``nbytes`` bytes.

        Returns None if SharedMemory allocation fails so the caller can fall back
        to a temporary ``.npy`` file.
        """
        if self._shm is not None and self._shm_size >= nbytes:
            return self._shm
        self._release_shm()
        try:
            shm = SharedMemory(create=True, size=nbytes)
        except Exception:
            return None
        self._shm = shm
        self._shm_size = nbytes
        return shm

    def _release_shm(self) -> None:
        shm = self._shm
        self._shm = None
        self._shm_size = 0
        if shm is None:
            return
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass

    def _infer(self, image_bgr: np.ndarray, mode: str = "full") -> dict[str, Any]:
        with self._lock:
            self._start()
            if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("worker process is not available")

            tmp_path = None
            try:
                request: dict[str, Any] = {}
                img_u8 = np.ascontiguousarray(image_bgr, dtype=np.uint8)
                shm = (
                    self._ensure_shm(img_u8.nbytes)
                    if (
                        self._shm_capable
                        and img_u8.ndim == 3
                        and img_u8.shape[2] == 3
                        and img_u8.nbytes > 0
                    )
                    else None
                )
                if shm is not None:
                    h, w = img_u8.shape[:2]
                    # Write RGB directly into the reusable shm buffer so the worker
                    # avoids both disk I/O and a BGR->RGB copy.
                    dst = np.ndarray((h, w, 3), dtype=np.uint8, buffer=shm.buf[:img_u8.nbytes])
                    cv2.cvtColor(img_u8, cv2.COLOR_BGR2RGB, dst=dst)
                    request = {"shm": shm.name, "shape": [h, w, 3], "dtype": "uint8"}
                else:
                    with tempfile.NamedTemporaryFile(prefix="deim_oop_", suffix=".npy", delete=False) as tmp:
                        tmp_path = tmp.name
                        np.save(tmp, img_u8)
                    request = {"image_npy": str(Path(tmp_path).resolve())}
                if mode == "layout":
                    request["mode"] = "layout"

                self._proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
                try:
                    line = self._stdout_queue.get(timeout=self.response_timeout)
                except queue.Empty:
                    proc = self._proc
                    self._proc = None
                    self._shm_capable = False
                    if proc is not None:
                        try:
                            proc.kill()
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                    raise TimeoutError(f"worker response timed out after {self.response_timeout}s")
                if not line:
                    rc = self._proc.poll()
                    raise RuntimeError(f"worker exited without response; returncode={rc}")
                result = json.loads(line)
                if "error" in result:
                    raise RuntimeError(f"worker error: {result['error']}")
                return result
            finally:
                if tmp_path:
                    try:
                        Path(tmp_path).unlink(missing_ok=True)
                    except OSError:
                        pass

    def close(self) -> None:
        atexit.unregister(self._atexit_cb)
        with self._lock:
            proc = self._proc
            self._proc = None
            self._shm_capable = False
            try:
                if proc is not None:
                    try:
                        if proc.stdin:
                            proc.stdin.close()
                        proc.wait(timeout=10)
                    except Exception:
                        proc.kill()
                        proc.wait(timeout=5)
            finally:
                # Release shm only after the worker has terminated so it cannot
                # touch an unmapped/unlinked segment mid-inference.
                self._release_shm()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _normalize_lines(items: Any) -> list[OCRLine]:
        lines: list[OCRLine] = []
        for item in items or []:
            box = tuple(float(v) for v in item.get("box", ()))
            if len(box) != 4:
                continue
            lines.append({
                "box": box,  # type: ignore[typeddict-item]
                "text": item.get("text"),
                "det_score": None if item.get("score") is None else float(item.get("score")),
                "source": item.get("source", "deim"),
            })
        return lines

    @staticmethod
    def _normalize_layout_boxes(items: Any) -> list[LayoutBox]:
        boxes: list[LayoutBox] = []
        for item in items or []:
            box = tuple(float(v) for v in item.get("box", ()))
            if len(box) != 4:
                continue
            entry: LayoutBox = {
                "box": box,  # type: ignore[typeddict-item]
                "label": str(item.get("label", "figure")),
                "score": None if item.get("score") is None else float(item.get("score")),
                "source": item.get("source", "deim"),
            }
            if item.get("raw_label") is not None:
                entry["raw_label"] = str(item["raw_label"])
            if item.get("class_id") is not None:
                entry["class_id"] = int(item["class_id"])
            if item.get("text") is not None:
                entry["text"] = str(item["text"])  # furniture text (folio / running head)
            boxes.append(entry)
        return boxes

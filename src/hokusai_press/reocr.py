"""`hokusai-press ocr`: replace the text layer of finished PDFs.

For PDFs that are already corrected/binarized (by an earlier run, ScanTailor,
...): every page is rendered at `dpi`, OCR'd with the selected engine, and a
new invisible text layer is written over the UNCHANGED source pages, so the
G4/JBIG2/JPEG images are not re-encoded. The old text layer is removed first
(unless keep_existing_text).

One OCR engine instance (get_ocr_engine's process-wide cache) serves all
files, so models load once per command, not once per PDF.
"""

from __future__ import annotations

import os
import queue
import threading
import time

import cv2
import numpy as np

RENDER_DPI = 300
_EOF = object()


def _bitmap_to_bgr(bitmap) -> np.ndarray:
    """Convert a PdfBitmap to an owned contiguous uint8 BGR array."""
    arr = bitmap.to_numpy()
    mode = getattr(bitmap, "mode", None)
    if mode in ("BGRA", "BGRX") or (mode is None and arr.ndim == 3 and arr.shape[2] == 4):
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if mode == "BGR" or (mode is None and arr.ndim == 3 and arr.shape[2] == 3):
        return np.ascontiguousarray(arr).copy()
    if mode == "RGB":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if mode in ("RGBA", "RGBX"):
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if mode == "L" or arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
        gray = arr[:, :, 0] if arr.ndim == 3 else arr
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"unsupported pdfium bitmap mode={mode!r} shape={arr.shape}")


def _render_pages(path: str, dpi: int):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            bitmap = None
            try:
                bitmap = page.render(scale=dpi / 72.0)
                bgr = _bitmap_to_bgr(bitmap)
            finally:
                if bitmap is not None:
                    bitmap.close()
                page.close()
            yield bgr
    finally:
        pdf.close()


def ocr_pdf(src: str, dst: str, engine, dpi: int = RENDER_DPI,
            keep_existing_text: bool = False, text_out: str | None = None,
            progress=None) -> dict:
    """OCR src page by page and write dst with a fresh text layer.

    Returns {"pages", "lines", "chars", "seconds"}."""
    from .model import ensure_parent_dir, refuse_overwrite
    from .textlayer import check_no_rotated_pages, overlay_text

    refuse_overwrite(src, dst)
    if text_out:
        refuse_overwrite(src, text_out)
        refuse_overwrite(dst, text_out)
    check_no_rotated_pages(src)
    ensure_parent_dir(dst)
    if text_out:
        ensure_parent_dir(text_out)

    t0 = time.perf_counter()
    pages, texts = [], []
    n_lines = n_chars = 0

    # Keep pdfium.PdfDocument strictly confined to the producer thread while
    # overlapping rendering of the next 1-2 pages with OCR inference.
    prefetch: queue.Queue = queue.Queue(maxsize=2)
    stop_event = threading.Event()

    def _produce() -> None:
        try:
            for img in _render_pages(src, dpi):
                while not stop_event.is_set():
                    try:
                        prefetch.put((False, img), timeout=0.05)
                        break
                    except queue.Full:
                        continue
                if stop_event.is_set():
                    return
        except BaseException as exc:
            while not stop_event.is_set():
                try:
                    prefetch.put((True, exc), timeout=0.05)
                    return
                except queue.Full:
                    continue
        else:
            while not stop_event.is_set():
                try:
                    prefetch.put((False, _EOF), timeout=0.05)
                    return
                except queue.Full:
                    continue

    producer = threading.Thread(target=_produce, name="reocr-render", daemon=True)
    producer.start()
    try:
        i = 0
        while True:
            is_err, item = prefetch.get()
            if is_err:
                raise item
            if item is _EOF:
                break
            img = item
            result = engine(img)
            lines = []
            for ln in result.get("lines", []):
                text = ln.get("text") or ""
                x0, y0, x1, y1 = ln["box"]
                lines.append({"box": (x0, y0, x1, y1), "text": text})
                n_chars += len(text)
            n_lines += len(lines)
            h, w = img.shape[:2]
            pages.append((w, h, lines))
            texts.append("\n".join(ln["text"] for ln in lines))
            i += 1
            if progress:
                progress(i)
    finally:
        stop_event.set()
        while True:
            try:
                prefetch.get_nowait()
            except queue.Empty:
                break
        producer.join()

    overlay_text(src, pages, dst, strip_existing=not keep_existing_text)
    if text_out:
        with open(text_out, "w", encoding="utf-8") as f:
            f.write("\f".join(texts))
    return {"pages": len(pages), "lines": n_lines, "chars": n_chars,
            "seconds": time.perf_counter() - t0}


def output_path(out: str, src: str, suffix: str, is_folder: bool) -> str:
    if not is_folder:
        return out
    os.makedirs(out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    return os.path.join(out, stem + suffix + ".pdf")

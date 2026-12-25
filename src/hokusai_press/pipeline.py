"""Batch orchestration: ingest -> analyze (params only) -> flag -> store.

Per principle ①, this stage produces NO output images. It fills a
PageParams per page (deskew, margin, regions, page_kind) and decides which
pages are confident enough to render automatically vs. which go to the
review queue. Rendering happens later (render.build_pdf), reading the same
params, so a corrected page is just re-rendered.
"""

from __future__ import annotations

import os
import threading
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import groupby
from time import perf_counter
from typing import Optional

import numpy as np

from . import content as content_mod
from .geometry import deskew as deskew_mod
from .geometry import margin as margin_mod
from .model import (
    Box,
    Deskew,
    Document,
    OutputStages,
    Flag,
    Margin,
    PageKind,
    PageParams,
    ReviewStatus,
    SourceRef,
)
from .ocr.factory import DEFAULT_OCR_ENGINE
from .source import OCR_DPI
from .spread import LayoutDecision, SpreadOptions
from .store import Store

MIN_CONTENT_AREA_FRAC = 0.12   # content smaller than this share of the page =
#                                detection failed -> use the whole page + flag
BLANK_INK_FRAC = 0.001         # below this ink fraction (with no OCR content) =
#                                a blank / show-through page -> render white


@dataclass(frozen=True)
class StageOptions:
    crop_paper: bool = True
    deskew: bool = True
    clean_blanks: bool = True
    folio_reader: bool = True
    output: OutputStages = OutputStages()

    def resolve(self, path: str, use_ocr: bool) -> StageOptions:
        if self.output.keep_text_layer:
            if use_ocr or not self.output.corrected_input or not self.output.text_layer:
                raise ValueError(
                    "--keep-text-layer には --corrected-input と --no-ocr が必要です。"
                    "--no-text-layer とは併用できません。"
                )
            if os.path.splitext(path)[1].lower() != ".pdf":
                raise ValueError("--keep-text-layer の入力は PDF に限ります。")
        if self.output.corrected_input:
            return replace(
                self, crop_paper=False, deskew=False,
                clean_blanks=False, folio_reader=False,
                output=replace(self.output, normalize_margins=False, remove_shadows=False,
                               insert_blanks=False),
            )
        return self


def compute_margin(original: np.ndarray, sk, regions, dpi=None, *,
                   remove_shadows: bool = True) -> tuple[np.ndarray, Margin]:
    """Region-based shadow removal + content box for one page.

    Shared by analyze_document (OCR path) and recompute_shadows_and_margins
    (OCR-free fast path) so a margin/shadow-detection fix never needs OCR
    re-run to take effect -- regions are already known in both cases.

    find_content_box supplies the confidence signal; the box itself is
    margin.content_ink_box (all print minus recognisable scan garbage, plus
    the regions).
    """
    if remove_shadows:
        original = margin_mod.remove_region_shadows(original, regions)
    shadow_options = {} if remove_shadows else {"remove_shadows": False}
    import cv2
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if original.ndim == 3 else original
    # Both boxes start from the same cleaned, deskewed, thresholded page.
    binary = margin_mod._deskewed_binary(gray, sk, **shadow_options)
    components = cv2.connectedComponentsWithStats(binary, connectivity=8)
    mg = margin_mod.find_content_box(original, sk, binary=binary, components=components,
                                     **shadow_options)
    # Content = every printed mark that is not recognisably scan garbage
    # (ScanTailor-style, inclusive), plus the OCR/layout regions. Whatever lies
    # outside is whitened at render time, so this box must not miss real print
    # that OCR does not report as text (a page number on a black tab, a rule,
    # an ornament, part of a running head).
    box = margin_mod.content_ink_box(original, sk, regions, binary=binary,
                                     components=components, **shadow_options)
    if box is not None:
        mg.content = box
    if regions:
        # A region is real OCR/layout-detected content -- trust it however
        # small (a lone part-title line on a divider page is deliberate).
        mg.confidence = max(mg.confidence, 1.0)
    # detection-failed safety: if there's no region AND the page covers too
    # little of the page (near-blank page, or detection missed an undetected
    # figure that no region model classified), a sliver crop would drop real
    # content. Fall back to the whole (shadow-removed) page and flag it, so
    # nothing is cut and a human can check.
    ph, pw = original.shape[:2]
    c = mg.content
    if not regions and (not c or c.width * c.height < MIN_CONTENT_AREA_FRAC * pw * ph):
        mg.content = Box(0.0, 0.0, float(pw), float(ph))
        mg.confidence = 0.0           # -> MARGIN_NOT_FOUND via align_margins
    mg.page_w, mg.page_h = float(pw), float(ph)
    if gray.dtype == np.uint8:
        mg.bg_tint_frac = round(
            float(np.bincount(gray.ravel(), minlength=256)[100:246].sum()) / gray.size, 4
        )
    else:
        mg.bg_tint_frac = round(float(np.mean((gray >= 100) & (gray <= 245))), 4)
    glyphs = margin_mod.glyph_components(gray, sk, dpi if dpi and dpi > 0 else 600)
    if glyphs:
        mg.glyph_box = Box(min(b.x0 for b in glyphs), min(b.y0 for b in glyphs),
                           max(b.x1 for b in glyphs), max(b.y1 for b in glyphs))
    return original, mg


@dataclass
class AnalyzeResult:
    document: Document
    originals: list[np.ndarray]
    warnings: list[str] = None  # type: ignore[assignment]
    profile: dict = field(default_factory=dict)  # stage -> seconds
    layout_decision: Optional[LayoutDecision] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class _LazyPageLoader:
    """Thread-safe bounded-LRU loader for raw/oriented pages from a source file.

    Keeps one PdfSource handle open so multi-pass streaming (book_streaks,
    document_ink_profile, Phase B, show_through, build_pdf) holds only a small
    window of raw images in RAM instead of the entire book.
    """

    def __init__(self, source_path: str, *, exact_frame: bool = False, cache_cap: int = 8):
        self.source_path = source_path
        self.exact_frame = exact_frame
        self.cache_cap = max(1, cache_cap)
        self._src = None
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, tuple[np.ndarray, float | None]] = OrderedDict()

    def _ensure_src(self):
        with self._lock:
            if self._src is None:
                from .source import open_source
                self._src = open_source(self.source_path)
            return self._src

    def __len__(self) -> int:
        return len(self._ensure_src())

    def page_sizes(self) -> list[tuple[float, float]]:
        return self._ensure_src().page_sizes()

    def close(self) -> None:
        with self._lock:
            src = self._src
            self._src = None
            self._cache.clear()
        if src is not None:
            src.close()

    def __enter__(self) -> "_LazyPageLoader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def load_raw(self, raw_page_index: int) -> tuple[np.ndarray, float | None]:
        with self._lock:
            hit = self._cache.get(raw_page_index)
            if hit is not None:
                self._cache.move_to_end(raw_page_index)
                return hit
            if self._src is None:
                from .source import open_source
                self._src = open_source(self.source_path)
            src = self._src
        # load_single acquires _PDFIUM_LOCK internally; keep cache lock narrow
        # so cache hits never block behind unrelated decoding.
        img, dpi = src.load_single(raw_page_index, exact_frame=self.exact_frame)
        with self._lock:
            self._cache[raw_page_index] = (img, dpi)
            self._cache.move_to_end(raw_page_index)
            while len(self._cache) > self.cache_cap:
                self._cache.popitem(last=False)
        return img, dpi

    def load_oriented(self, ref: SourceRef) -> np.ndarray:
        from .source import orient
        raw, _ = self.load_raw(ref.raw_page_index)
        return orient(raw, ref)


class _LazyOriginals:
    """Sequence-compatible lazy view over oriented originals backed by _LazyPageLoader."""

    def __init__(
        self,
        loader: _LazyPageLoader,
        pages: list[PageParams],
        shapes: list[tuple[int, ...]] | None = None,
    ):
        self._loader = loader
        self._pages = pages
        self._shapes = shapes
        self._by_page_index = {p.source.page_index: i for i, p in enumerate(pages)}

    def __len__(self) -> int:
        return len(self._pages)

    def shape_at(self, pos: int) -> tuple[int, ...]:
        if self._shapes is not None and 0 <= pos < len(self._shapes):
            return self._shapes[pos]
        return self[pos].shape

    def _load(self, pos: int) -> np.ndarray:
        return self._loader.load_oriented(self._pages[pos].source)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self._load(i) for i in range(*idx.indices(len(self._pages)))]
        if idx < 0:
            idx += len(self._pages)
        if idx < 0 or idx >= len(self._pages):
            raise IndexError(idx)
        return self._load(idx)

    def __iter__(self):
        for i in range(len(self._pages)):
            yield self._load(i)

    def get_by_page_index(self, page_index: int) -> np.ndarray | None:
        pos = self._by_page_index.get(page_index)
        if pos is None:
            return None
        return self._load(pos)

    def as_mapping(self) -> "_LazyOriginalsByIndex":
        return _LazyOriginalsByIndex(self)

    def close(self) -> None:
        self._loader.close()


class _LazyOriginalsByIndex:
    """Mapping-like adapter (get / __getitem__) over _LazyOriginals keyed by page_index."""

    def __init__(self, lazy: _LazyOriginals):
        self._lazy = lazy

    def get(self, page_index: int) -> np.ndarray | None:
        return self._lazy.get_by_page_index(page_index)

    def __getitem__(self, page_index: int) -> np.ndarray:
        img = self._lazy.get_by_page_index(page_index)
        if img is None:
            raise KeyError(page_index)
        return img


def _ocr_scale_for(shape: tuple[int, ...], src_dpi: float | None) -> float:
    from .source import OCR_DPI as _OCR_DPI
    h, w = shape[:2]
    if src_dpi and src_dpi > _OCR_DPI:
        scale = _OCR_DPI / src_dpi
    elif max(h, w) > 3000:
        scale = 3000 / max(h, w)
    else:
        scale = 1.0
    return 1.0 if scale >= 0.999 else scale


def _prep_page(args, stages: StageOptions = StageOptions()):
    """CPU-only half of Phase B: deskew detection + upright (~0.24s, measured
    on tmp0613). Split out from _finish_page so the NPU pipeline (see
    _analyze_pages_npu_pipelined) can run this for the NEXT page on a
    background thread while the CURRENT page's OCR call -- the only part
    that touches the NPU -- is in flight, instead of the NPU sitting idle
    while the main thread deskews."""
    source, original, ocr_img, dpi = args[0], args[1], args[2], args[3]
    if not stages.deskew:
        return Deskew(), ocr_img
    sk = (deskew_mod.find_skew(ocr_img) if stages.output.remove_shadows
          else deskew_mod.find_skew(ocr_img, remove_shadows=False))
    ocr_up = _apply_deskew(ocr_img, sk.angle_deg)
    return sk, ocr_up


def _ocr_page(args, ocr_up, stages: StageOptions = StageOptions()):
    """OCR/layout call for one page (the only step that touches the NPU)."""
    (source, original, _ocr_img, dpi, _reoriented, model_dir, device,
     ocr_engine, layout_engine, text_engine, use_ocr, layout_provider,
     openvino_cache_dir, runtime) = args
    shadow_options = {} if stages.output.remove_shadows else {"remove_shadows": False}
    return content_mod.analyze(
        original, ocr_up, source, model_dir=model_dir,
        device=device, ocr_engine=ocr_engine, layout_engine=layout_engine,
        text_engine=text_engine, use_ocr=use_ocr,
        layout_provider=layout_provider,
        openvino_cache_dir=openvino_cache_dir, runtime=runtime, **shadow_options,
        remove_highlighter=stages.output.remove_highlighter,
        ocr_dpi=(dpi or OCR_DPI) * source.ocr_scale,
    )


def _postprocess_page(
    args, sk, regions, cflags, stages: StageOptions = StageOptions()
) -> tuple[PageParams, np.ndarray, Margin]:
    """CPU-only tail of Phase B: shadow removal, content box, blank check."""
    source, original, ocr_img, dpi, reoriented = args[0], args[1], args[2], args[3], args[4]
    use_ocr = args[10]
    shadow_options = {} if stages.output.remove_shadows else {"remove_shadows": False}

    if stages.output.corrected_input:
        h, w = original.shape[:2]
        mg = Margin(Box(0, 0, w, h), confidence=1.0, page_w=w, page_h=h)
    else:
        original, mg = compute_margin(original, sk, regions, dpi, **shadow_options)

    ocr_succeeded = use_ocr and (Flag.OCR_FAILED not in cflags)
    blank = False
    if stages.clean_blanks and ocr_succeeded and not regions:
        import cv2
        from .geometry.margin import ink_threshold, remove_edge_shadows
        cleaned = remove_edge_shadows(ocr_img) if stages.output.remove_shadows else ocr_img
        gg = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
        blank = float((gg <= ink_threshold(gg)).mean()) < BLANK_INK_FRAC

    page_flags = [f for f in cflags if not (blank and f == Flag.NO_TEXT)]
    if source.page_index in reoriented:
        page_flags.append(Flag.PAGE_REORIENTED)
    streaks = [tuple(x) for x in source.streaks or []]   # dust on the scanner, painted out
    if streaks:
        page_flags.append(Flag.SCANNER_STREAK)
    params = PageParams(
        source=source, dpi=dpi, deskew=sk, margin=mg, regions=regions,
        page_kind=PageKind.AUTO, flags=page_flags, blank=blank,
        output_stages=stages.output if stages.output != OutputStages() else None,
    )
    params._streaks = streaks          # for the book's warning (not stored)
    return params, original, mg


def _finish_page(args, sk, ocr_up, stages: StageOptions = StageOptions()) -> tuple[PageParams, np.ndarray, Margin]:
    """OCR + region-based shadow removal/content box/blank check, given this
    page's already-computed deskew (see _prep_page). The OCR engine call
    inside content_mod.analyze is the one step that must never overlap
    another in-flight call on an NPU-class device (concurrent NPU inference
    requests crash the Intel NPU driver -- see analyze_document)."""
    regions, cflags = _ocr_page(args, ocr_up, stages)
    return _postprocess_page(args, sk, regions, cflags, stages)


_ORIG_FINISH_PAGE = _finish_page


def _analyze_one_page(args, stages: StageOptions) -> tuple[PageParams, np.ndarray, Margin]:
    """Per-page Phase B body (steps 1-4 + blank check). Pure function of its
    arguments (no shared mutable state) so it can run on a thread pool --
    the OCR engine is documented thread-safe (one shared session, lazily
    built once under a lock; HybridOCR.__call__ only reads + ORT run()), and
    everything else here works on this page's own local arrays."""
    sk, ocr_up = _prep_page(args, stages)
    return _finish_page(args, sk, ocr_up, stages)


def _correct_half_turns(
    doc, originals, worker_args, norm_pages, stages, align_nombre,
    *, lazy_loader: "_LazyPageLoader | None" = None,
    ocr_config: tuple | None = None,
    reoriented: "set[int] | None" = None,
):
    """Use page furniture and isolated captions to check the initial OCR direction."""
    import cv2
    from copy import deepcopy
    from . import nombre, orientation
    from .source import _downscale_for_ocr, orient

    by_index = {p.source.page_index: p for p in norm_pages}
    captions = {
        i: c for i, p in by_index.items()
        if not p.blank and not p.source.rotate
        and (c := orientation.plate_caption(p, below=False)) is not None
    }
    caption_counts = Counter(c.ocr_text for c in captions.values())
    changes = {}
    is_lazy = worker_args is None and lazy_loader is not None
    items = (
        ((i, page, None) for i, page in enumerate(doc.pages))
        if is_lazy
        else ((i, page, args) for i, (page, args) in enumerate(zip(doc.pages, worker_args)))
    )
    for i, page, args in items:
        if page.blank:
            continue
        source = page.source if is_lazy else args[0]
        caption = None
        if source.rotate in (90, 270):
            position = orientation.folio_position(source.page_index, by_index)
            if position is None:
                continue
            if is_lazy:
                original = lazy_loader.load_oriented(source)
            else:
                original = args[1]
            gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            if not orientation.folio_points_to_half_turn(
                _apply_deskew(gray, page.deskew.angle_deg), position
            ):
                continue
        elif not source.rotate:
            caption = captions.get(source.page_index)
            if caption is None:
                continue
            text = caption.ocr_text or ""
            if (caption.ocr_conf is None or caption.ocr_conf >= 0.88
                    or caption_counts[text] > 1 or not orientation.mixed_japanese_caption(text)):
                continue
            original = lazy_loader.load_oriented(source) if is_lazy else args[1]
            # A folio in its place outweighs the reading of one caption (a
            # misread running head over a table taken for a plate).
            position = orientation.folio_position(source.page_index, by_index)
            if position is not None and orientation.folio_confirms_upright(
                _apply_deskew(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY), page.deskew.angle_deg),
                position,
            ):
                continue
        else:
            continue
        if is_lazy:
            raw, dpi = lazy_loader.load_raw(source.raw_page_index)
            raw_ocr, scale = _downscale_for_ocr(raw, dpi)
            ocr_img = orient(raw_ocr, source, scale)
            reor = reoriented or set()
            ocr_args = ocr_config or ()
        else:
            source, original, ocr_img, dpi, reor, *ocr_args = args
        rotated_source = replace(source, rotate=(source.rotate + 180) % 360)
        rotated_args = (rotated_source, cv2.rotate(original, cv2.ROTATE_180),
                        cv2.rotate(ocr_img, cv2.ROTATE_180), dpi,
                        reor | {source.page_index}, *ocr_args)
        rotated, image, _ = _analyze_one_page(rotated_args, stages)
        if Flag.OCR_FAILED in rotated.flags:
            continue
        if caption is not None:
            alternate = orientation.plate_caption(rotated, below=True)
            if alternate is None or not orientation.japanese_caption_points_to_half_turn(caption, alternate):
                continue
            a, b = caption.box, alternate.box
            h, w = original.shape[:2]
            if (abs((a.x0 + a.x1 + b.x0 + b.x1) / 2 - w) > 0.06 * w
                    or abs((a.y0 + a.y1 + b.y0 + b.y1) / 2 - h) > 0.06 * h):
                continue
        if page.margin and rotated.margin:
            rotated.margin.tinted = page.margin.tinted
        changes[source.page_index] = rotated
        doc.pages[i] = rotated
        if not is_lazy:
            originals[i] = image
    if not changes:
        return None
    # Fit the corrected scans in the existing book geometry. The reference
    # pages can be needed by normalization and remain untouched.
    context = [changes.get(i) or deepcopy(p) for i, p in sorted(by_index.items())]
    nombre.infer_folio_runs(context)
    if align_nombre:
        margin_mod.normalize_margins(
            context, doc.render.output_margin_mm, insert_before=doc.blank_insert_before,
        )
    elif stages.output.normalize_margins:
        margin_mod.normalize_margins_pass1(context, doc.render.output_margin_mm)
    if stages.output.normalize_margins:
        if is_lazy:
            changed_imgs = {
                p.source.page_index: originals[idx]
                for idx, p in enumerate(doc.pages)
                if p.source.page_index in changes
            }
        else:
            changed_imgs = {
                p.source.page_index: img for p, img in zip(doc.pages, originals)
                if p.source.page_index in changes
            }
        _apply_edge_folio_protection(context, originals_by_idx=changed_imgs)
    return nombre.refresh_gap_warnings(context)


def _analyze_pages_npu_pipelined(worker_args, stages: StageOptions | None = None, *, on_result=None):
    """Deskew-prefetch + postprocess pipeline for an NPU-class device: exactly
    ONE OCR call is ever in flight (the NPU driver crashes under concurrent
    inference requests -- see analyze_document), while CPU-only deskew of the
    next page and CPU-only margin/blank postprocessing of the previous page
    overlap with the current page's NPU OCR call."""
    import queue
    import threading
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    prep = _prep_page if stages is None else partial(_prep_page, stages=stages)
    ocr = _ocr_page if stages is None else partial(_ocr_page, stages=stages)
    post = _postprocess_page if stages is None else partial(_postprocess_page, stages=stages)
    finish = _finish_page if stages is None else partial(_finish_page, stages=stages)
    use_split_post = _finish_page is _ORIG_FINISH_PAGE
    prep_q: "queue.Queue" = queue.Queue(maxsize=2)
    stop = threading.Event()

    def _put_until_stopped(msg) -> bool:
        while not stop.is_set():
            try:
                prep_q.put(msg, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def producer():
        try:
            for args in worker_args:
                if stop.is_set():
                    return
                item = (args, *prep(args))
                if not _put_until_stopped(("ok", item)):
                    return
        except Exception as exc:
            _put_until_stopped(("error", exc))
        else:
            _put_until_stopped(("done", None))

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    try:
        results = [] if on_result is None else None
        emit = on_result if on_result is not None else results.append
        if not use_split_post:
            while True:
                kind, payload = prep_q.get()
                if kind == "done":
                    break
                if kind == "error":
                    raise payload
                args, sk, ocr_up = payload
                emit(finish(args, sk, ocr_up))
            return results

        pending: deque = deque()
        with ThreadPoolExecutor(max_workers=1) as post_ex:
            try:
                while True:
                    kind, payload = prep_q.get()
                    if kind == "done":
                        break
                    if kind == "error":
                        raise payload
                    args, sk, ocr_up = payload
                    regions, cflags = ocr(args, ocr_up)
                    while len(pending) >= 2:
                        emit(pending.popleft().result())
                    pending.append(post_ex.submit(post, args, sk, regions, cflags))
                while pending:
                    emit(pending.popleft().result())
            except Exception:
                while pending:
                    pending.popleft().cancel()
                raise
        return results
    finally:
        stop.set()
        th.join()


def _analyze_document_streaming(
    path: str,
    *,
    doc: Document,
    prof: dict,
    decision: LayoutDecision,
    model_dir: str,
    device: str,
    ocr_engine: str,
    layout_engine: str | None,
    text_engine: str | None,
    use_ocr: bool,
    learned_model: Optional[dict],
    layout_provider,
    openvino_cache_dir: Optional[str],
    runtime: str | None,
    pages: "set[int] | None",
    max_workers: int,
    keep_orientation: bool,
    stored_pages: "dict[int, PageParams] | list[PageParams] | None",
    align_nombre: bool,
    stages: StageOptions,
) -> AnalyzeResult:
    """Bounded-memory analyze_document() path for single-page documents.

    Holds only a small LRU window of raw pages and a bounded Phase B in-flight
    window, returning a _LazyOriginals view instead of all full-res arrays.
    """
    import statistics
    import cv2

    from . import nombre as nombre_mod
    from . import nombre_reader as nombre_reader_mod
    from . import orientation as orient_mod
    from .model import Region, RegionKind
    from .source import (
        _downscale_for_ocr,
        find_paper,
        find_paper_by_book_size,
        find_paper_on_black_bed,
        orient,
    )
    from .streak import book_streaks, streak_warning

    loader = _LazyPageLoader(path, exact_frame=stages.output.corrected_input)
    try:
        t = perf_counter()
        n_total = len(loader)
        selected_indices = (
            [i for i in range(n_total) if i in pages]
            if pages is not None else list(range(n_total))
        )
        page_sizes = loader.page_sizes()
        total_pages: int | None = (
            len(selected_indices) if pages is None else (len(page_sizes) if page_sizes else None)
        )
        raw_meta: dict[int, tuple[int, int, float | None]] = {}

        # Phase A1: streaming book-wide scanner-streak detection.
        found_streaks: dict[int, list[list[float]]] = {}
        if not stages.output.corrected_input:
            stored_streaks = {}
            if pages is not None and stored_pages:
                cands = stored_pages.values() if isinstance(stored_pages, dict) else stored_pages
                stored_streaks = {
                    p.source.page_index: p.source.streaks for p in cands if p.source.streaks
                }
            if stored_streaks:
                found_streaks = stored_streaks
            else:
                def _raw_gray_iter():
                    for i in selected_indices:
                        raw, dpi = loader.load_raw(i)
                        raw_meta[i] = (raw.shape[0], raw.shape[1], dpi)
                        yield i, (cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw)

                def _load_raw_gray(i: int):
                    raw, _ = loader.load_raw(i)
                    return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw

                found_streaks = book_streaks(_raw_gray_iter(), page_loader=_load_raw_gray)
        prof["raster"] += perf_counter() - t

        stored_map: dict[int, PageParams] | None = None
        if (pages is not None and stored_pages and stages.crop_paper
                and not stages.output.corrected_input):
            cand_map = (
                dict(stored_pages)
                if isinstance(stored_pages, dict)
                else {p.source.page_index: p for p in stored_pages}
            )
            if any(p.output_stages and not p.output_stages.normalize_margins for p in cand_map.values()):
                cand_map = {}
            if total_pages is not None and total_pages > 0:
                if all(i in cand_map for i in range(total_pages)):
                    stored_map = cand_map
            elif (
                len(cand_map) > len(selected_indices)
                and set(cand_map.keys()) == set(range(len(cand_map)))
            ):
                stored_map = cand_map
                total_pages = len(cand_map)

        # Ensure raw_meta is populated when book_streaks was skipped and we need dimensions.
        dominant_landscape: bool | None = None
        if len(page_sizes) >= 3:
            dominant_landscape = sum(pw > ph for pw, ph in page_sizes) * 2 > len(page_sizes)
        elif len(selected_indices) >= 3:
            for i in selected_indices:
                if i not in raw_meta:
                    raw, dpi = loader.load_raw(i)
                    raw_meta[i] = (raw.shape[0], raw.shape[1], dpi)
            is_landscape = [raw_meta[i][1] > raw_meta[i][0] for i in selected_indices]
            dominant_landscape = sum(is_landscape) * 2 > len(selected_indices)

        book_pt: tuple[float, float] | None = None
        if dominant_landscape is not None:
            pts = [
                (float(pw), float(ph)) for pw, ph in page_sizes
                if (pw > ph) == dominant_landscape and pw > 0 and ph > 0
            ]
            if len(pts) >= 3:
                book_pt = (statistics.median(p[0] for p in pts), statistics.median(p[1] for p in pts))
            else:
                for i in selected_indices:
                    if i not in raw_meta:
                        raw, dpi = loader.load_raw(i)
                        raw_meta[i] = (raw.shape[0], raw.shape[1], dpi)
                px_pts = [
                    (raw_meta[i][1] * 72.0 / raw_meta[i][2], raw_meta[i][0] * 72.0 / raw_meta[i][2])
                    for i in selected_indices
                    if (raw_meta[i][1] > raw_meta[i][0]) == dominant_landscape
                    and raw_meta[i][2] and raw_meta[i][2] > 0
                ]
                if len(px_pts) >= 3:
                    book_pt = (
                        statistics.median(p[0] for p in px_pts),
                        statistics.median(p[1] for p in px_pts),
                    )

        # Phase A2: per-page paper/orientation detection + streaming ink profile.
        sources_by_idx: dict[int, SourceRef] = {}
        dpis_by_idx: dict[int, float | None] = {}
        reoriented: set[int] = set()
        orient_engine = None
        t = perf_counter()

        def _oriented_gray_iter():
            nonlocal orient_engine
            for i in selected_indices:
                raw, dpi = loader.load_raw(i)
                raw_h, raw_w = raw.shape[:2]
                scale = _ocr_scale_for(raw.shape, dpi)
                s = SourceRef(path=path, page_index=i, ocr_scale=scale)
                st = found_streaks.get(i)
                if st:
                    s.streaks = [[float(p), int(wd)] for p, wd in st]
                if pages is not None and stored_map is not None:
                    sp = stored_map.get(i)
                    if sp is not None:
                        if stages.crop_paper and sp.source.paper is not None:
                            s.paper = list(sp.source.paper)
                        s.rotate = 0 if keep_orientation else int(sp.source.rotate or 0)
                        if sp.source.rotate in (90, 270) and sp.review_status in (
                            ReviewStatus.AUTO, ReviewStatus.NEEDS_REVIEW,
                        ):
                            exp_wh = _expected_px(book_pt, dpi)
                            paper = find_paper_on_black_bed(raw, *exp_wh) if exp_wh else None
                            if paper is not None:
                                s.paper = paper
                                s.rotate = 0
                        if s.rotate:
                            reoriented.add(i)
                elif dominant_landscape is not None and (stages.crop_paper or not keep_orientation):
                    landscape = raw_w > raw_h
                    exp_wh = _expected_px(book_pt, dpi)
                    box = None
                    used_size_fallback = False
                    # Match non-streaming behavior: paper detection sees streak-painted pixels.
                    raw_for_paper = orient(raw, SourceRef(path=path, page_index=i, streaks=s.streaks)) if s.streaks else raw
                    if stages.crop_paper and landscape != dominant_landscape:
                        if exp_wh is not None:
                            box = find_paper_on_black_bed(raw_for_paper, *exp_wh)
                        if box is None:
                            box = find_paper(raw_for_paper)
                    if stages.crop_paper and exp_wh is not None:
                        exp_w, exp_h = exp_wh
                        if box is None:
                            cur_w, cur_h = float(raw_w), float(raw_h)
                        else:
                            pw, ph = box[2] - box[0], box[3] - box[1]
                            cur_w, cur_h = (pw, ph) if ((pw > ph) == (exp_w > exp_h)) else (ph, pw)
                        if _needs_paper_size_fallback(raw_w, raw_h, cur_w, cur_h, exp_w, exp_h):
                            fb = find_paper_by_book_size(raw_for_paper, exp_w, exp_h)
                            if fb is not None:
                                box = fb
                                used_size_fallback = True
                    if box is not None:
                        s.paper = box
                        pw, ph = box[2] - box[0], box[3] - box[1]
                        landscape = pw > ph
                    if (landscape != dominant_landscape or used_size_fallback) and not keep_orientation:
                        cands = (0, 180) if landscape == dominant_landscape else (90, 270)
                        if use_ocr:
                            if orient_engine is None:
                                from .ocr import get_ocr_engine

                                orient_engine = get_ocr_engine(
                                    ocr_engine, model_dir=model_dir, device=device,
                                    openvino_cache_dir=openvino_cache_dir,
                                    runtime=runtime, layout_engine=layout_engine,
                                    text_engine=text_engine,
                                )
                            raw_ocr, scale = _downscale_for_ocr(raw, dpi)
                            s.ocr_scale = scale
                            s.rotate, _ = orient_mod.choose_rotation(
                                orient(raw_ocr, s, scale), orient_engine, candidates=cands,
                            )
                        else:
                            s.rotate = cands[0]
                        if s.rotate:
                            reoriented.add(i)
                sources_by_idx[i] = s
                dpis_by_idx[i] = dpi
                oriented = orient(raw, s)
                yield cv2.cvtColor(oriented, cv2.COLOR_BGR2GRAY) if oriented.ndim == 3 else oriented

        doc.render.ink_valley, doc.render.soft_edge_ink = margin_mod.document_ink_profile(
            _oriented_gray_iter()
        )
        prof["margin"] += perf_counter() - t

        # Phase B: bounded in-flight analysis; drop each full-res page immediately.
        npu_class = {"qnn", "npu", "openvino-auto", "mps"}
        is_npu = device.lower() in npu_class
        effective_workers = 1 if is_npu else max_workers
        reader_enabled = stages.folio_reader and os.environ.get("HOKUSAI_DISABLE_NOMBRE_READER") != "1"
        will_run_guided = (
            align_nombre
            and reader_enabled
            and pages is None
            and len(selected_indices) >= nombre_reader_mod.GUIDED_MIN_MATCH_PAGES
        )
        ocr_config = (
            model_dir, device, ocr_engine, layout_engine, text_engine,
            use_ocr, layout_provider, openvino_cache_dir, runtime,
        )

        def _load_phase_b_args(i: int):
            s = sources_by_idx[i]
            raw, dpi = loader.load_raw(i)
            original = orient(raw, s)
            raw_ocr, scale = _downscale_for_ocr(raw, dpi)
            s.ocr_scale = scale
            ocr_img = orient(raw_ocr, s, scale)
            return (s, original, ocr_img, dpi, reoriented, *ocr_config)

        def _load_and_analyze_one(i: int):
            return _analyze_one_page(_load_phase_b_args(i), stages)

        margins = []
        heights: list[int] = []
        widths: list[int] = []
        oriented_shapes: list[tuple[int, ...]] = []
        tint_stats = []

        def _read_legacy_nombre(params: PageParams, original: np.ndarray, h: int, w: int) -> None:
            if not params.margin or not params.margin.content:
                return
            deskewed = _apply_deskew(original, params.deskew.angle_deg)
            extra = [
                r.box for r in params.regions
                if getattr(r, "layout_label", None) == "page_number"
            ]
            try:
                rcands = nombre_reader_mod.read_folio_candidates(
                    deskewed, params.margin.content, h, w, extra_boxes=extra)
            except Exception:
                rcands = []
            params._nombre_candidates = [
                (
                    c.band,
                    c.kind,
                    c.value,
                    Region(kind=RegionKind.TEXT, box=c.box, source="nombre_reader",
                           ocr_text=c.text, ocr_conf=c.conf),
                )
                for c in rcands
            ]

        def _collect_page_result(item) -> None:
            params, original, mg = item
            h, w = original.shape[:2]
            if reader_enabled and not will_run_guided:
                _read_legacy_nombre(params, original, h, w)
            tint_stats.append(margin_mod.compute_page_tint_stats(original))
            heights.append(h)
            widths.append(w)
            oriented_shapes.append(original.shape)
            doc.pages.append(params)
            margins.append(mg)

        t = perf_counter()
        if is_npu and len(selected_indices) > 1:
            _analyze_pages_npu_pipelined(
                (_load_phase_b_args(i) for i in selected_indices),
                stages,
                on_result=_collect_page_result,
            )
        elif effective_workers > 1 and len(selected_indices) > 1:
            from concurrent.futures import ThreadPoolExecutor

            max_in_flight = max(1, effective_workers + 2)
            pending: deque = deque()
            with ThreadPoolExecutor(max_workers=effective_workers) as ex:
                try:
                    for i in selected_indices:
                        if len(pending) >= max_in_flight:
                            _collect_page_result(pending.popleft().result())
                        pending.append(ex.submit(_load_and_analyze_one, i))
                    while pending:
                        _collect_page_result(pending.popleft().result())
                except Exception:
                    while pending:
                        pending.popleft().cancel()
                    raise
        else:
            for i in selected_indices:
                _collect_page_result(_load_and_analyze_one(i))
        prof["phase_b"] += perf_counter() - t

        lazy_originals = _LazyOriginals(loader, doc.pages, shapes=oriented_shapes)
        orig_by_idx = lazy_originals.as_mapping()

        for params, is_out in zip(
            doc.pages, deskew_mod.flag_skew_outliers([p.deskew for p in doc.pages])
        ):
            if is_out:
                params.flags.append(Flag.DESKEW_LOW_CONF)

        t = perf_counter()
        warnings = []
        if not stages.output.corrected_input:
            warnings = nombre_mod.resolve(doc.pages, heights, widths, total_pages=total_pages)
        w = streak_warning({p.source.page_index: getattr(p, "_streaks", []) for p in doc.pages})
        if w:
            warnings.append(w)

        if stages.output.normalize_margins:
            for params, flag in zip(doc.pages, margin_mod.align_margins(margins)):
                if flag is not None and not params.blank:
                    params.flags.append(flag)
        for params, is_tinted in zip(doc.pages, margin_mod.detect_tinted_pages(doc.pages, tint_stats)):
            if params.margin is not None:
                params.margin.tinted = is_tinted
        if pages is not None and stored_map is not None:
            combined = dict(stored_map)
            for params in doc.pages:
                combined[params.source.page_index] = params
            norm_pages = [combined[idx] for idx in sorted(combined)]
        else:
            norm_pages = doc.pages

        if stages.output.normalize_margins:
            margin_mod.normalize_margins_pass1(norm_pages, doc.render.output_margin_mm)
            if align_nombre and will_run_guided:
                t_folio = perf_counter()
                guided = nombre_reader_mod.localize_folios_guided(
                    norm_pages,
                    source_path=path,
                    max_workers=effective_workers,
                )
                prof["folio_align"] += perf_counter() - t_folio
                if guided.get("applied"):
                    gap_w = nombre_mod.refresh_gap_warnings(norm_pages)
                    warnings = [msg for msg in warnings if "page(s) may be missing" not in msg] + gap_w
                else:
                    for params, h, w in zip(doc.pages, heights, widths):
                        _read_legacy_nombre(params, lazy_originals.get_by_page_index(params.source.page_index), h, w)
                    gap_w = nombre_mod.resolve(doc.pages, heights, widths, total_pages=total_pages)
                    warnings = [msg for msg in warnings if "page(s) may be missing" not in msg] + gap_w

        if stages.output.normalize_margins or (stages.output.insert_blanks and pages is None):
            from .duplex import (
                align_illustrated_folios,
                apply_duplex_skew_exceptions,
                detect_blank_insertions,
                determine_duplex_pairing,
                logical_page_indices,
            )
            pairing = determine_duplex_pairing(norm_pages)
            ins = None
            if stages.output.insert_blanks and pages is None:
                ins = detect_blank_insertions(norm_pages, pairing, orig_by_idx.__getitem__)
                doc.blank_insert_before = ins["insert_before"]
                if ins.get("gaps"):
                    slots = logical_page_indices(norm_pages, ins["insert_before"])
                    pairing = determine_duplex_pairing(norm_pages, logical_indices=slots)

            if stages.output.normalize_margins and stages.deskew and pairing.known:
                skew_changes = apply_duplex_skew_exceptions(
                    norm_pages, pairing, orig_by_idx.get,
                    remove_shadows=stages.output.remove_shadows,
                )
                if skew_changes:
                    changed_idxs = {c["page_index"] for c in skew_changes}
                    for p in doc.pages:
                        if p.source.page_index not in changed_idxs:
                            continue
                        img = orig_by_idx[p.source.page_index]
                        if use_ocr and not (ins and ins.get("gaps")):
                            ocr_up = _apply_deskew(img, p.deskew.angle_deg)
                            new_regs, _ = content_mod.analyze(
                                img, ocr_up, p.source, model_dir=model_dir,
                                device=device, ocr_engine=ocr_engine,
                                layout_engine=layout_engine, text_engine=text_engine,
                                use_ocr=use_ocr, layout_provider=layout_provider,
                                openvino_cache_dir=openvino_cache_dir, runtime=runtime,
                                remove_shadows=stages.output.remove_shadows,
                                remove_highlighter=stages.output.remove_highlighter,
                                ocr_dpi=p.dpi or OCR_DPI,
                            )
                            p.regions = new_regs
                        old_margin = p.margin
                        _, p.margin = compute_margin(
                            img, p.deskew, p.regions, p.dpi,
                            remove_shadows=stages.output.remove_shadows,
                        )
                        if old_margin is not None and p.margin is not None:
                            p.margin.tinted = old_margin.tinted
                            if old_margin.nombre_source != "geom":
                                p.margin.nombre_box = old_margin.nombre_box
                                p.margin.nombre_source = old_margin.nombre_source

            if stages.output.normalize_margins:
                if align_nombre:
                    margin_mod.normalize_margins(
                        norm_pages, doc.render.output_margin_mm, insert_before=doc.blank_insert_before,
                    )
                else:
                    margin_mod.normalize_margins_pass1(norm_pages, doc.render.output_margin_mm)
                _apply_edge_folio_protection(norm_pages, load_image=orig_by_idx.get)
                if align_nombre:
                    align_illustrated_folios(norm_pages, orig_by_idx.get)

        if use_ocr and not keep_orientation:
            updated_gaps = _correct_half_turns(
                doc, lazy_originals, None, norm_pages, stages, align_nombre,
                lazy_loader=loader, ocr_config=ocr_config, reoriented=reoriented,
            )
            if updated_gaps is not None:
                warnings = [w for w in warnings if "page(s) may be missing" not in w] + updated_gaps
        prof["nombre+normalize"] += perf_counter() - t

        if learned_model:
            from . import learn

            for params in doc.pages:
                label, conf = learn.predict(learned_model, learn.page_features(params))
                if label and learn.is_confident(conf):
                    params.page_kind = PageKind(label)
                elif Flag.KIND_BORDERLINE not in params.flags:
                    params.flags.append(Flag.KIND_BORDERLINE)

        for params in doc.pages:
            params.review_status = (
                ReviewStatus.NEEDS_REVIEW if params.flags else ReviewStatus.AUTO
            )
        from .review_detection import flag_positions

        flag_positions(norm_pages, doc.blank_insert_before)
        return AnalyzeResult(
            document=doc, originals=lazy_originals, warnings=warnings,
            profile=dict(prof), layout_decision=decision,
        )
    except Exception:
        loader.close()
        raise


def analyze_document(
    path: str,
    model_dir: str = "models",
    device: str = "auto",
    ocr_engine: str = DEFAULT_OCR_ENGINE,
    layout_engine: str | None = None,
    text_engine: str | None = None,
    use_ocr: bool = True,
    learned_model: Optional[dict] = None,
    layout_provider=None,
    openvino_cache_dir: Optional[str] = None,
    runtime: str | None = "paddle",
    pages: "set[int] | None" = None,
    max_workers: int = 4,
    keep_orientation: bool = False,
    stored_pages: "dict[int, PageParams] | list[PageParams] | None" = None,
    align_nombre: bool = True,
    stages: StageOptions = StageOptions(),
    spread: SpreadOptions = SpreadOptions(),
    spread_reference: tuple[SourceRef, ...] = (),
    stored_layout: str | None = None,
    stream_originals: bool = False,
) -> AnalyzeResult:
    from .source import load_page
    from .spread import inspect_source, probe_scan_layout, split_spreads

    import cv2

    stages = stages.resolve(path, use_ocr)
    keep_orientation = keep_orientation or stages.output.corrected_input
    align_nombre = align_nombre and stages.output.normalize_margins
    doc = Document(source_path=path)
    originals: list[np.ndarray] = []
    margins = []
    prof: dict = defaultdict(float)

    # Validate / build the OCR engine up front before loading pages or writing
    # outputs so missing OCR dependencies fail fast with an actionable error.
    if use_ocr:
        from .ocr import get_ocr_engine

        try:
            get_ocr_engine(
                ocr_engine,
                model_dir=model_dir,
                device=device,
                openvino_cache_dir=openvino_cache_dir,
                runtime=runtime,
                layout_engine=layout_engine,
                text_engine=text_engine,
            )
        except ImportError as exc:
            raise content_mod.wrap_ocr_import_error(exc, ocr_engine) from exc

    # Phase A: load every page first. A document-level binarization valley needs
    # all pages in hand; originals are retained and returned anyway, so this adds
    # no peak memory beyond the work rasters.
    t = perf_counter()
    if stored_layout is not None:
        if spread.layout_mode in ("single", "spread") and spread.layout_mode != stored_layout:
            raise ValueError(
                f"scan layout '{spread.layout_mode}' differs from stored '{stored_layout}'; "
                f"run the whole document"
            )
        decision = LayoutDecision(layout=stored_layout, method="stored")
    else:
        decision = probe_scan_layout(path, spread, exact_frame=stages.output.corrected_input)
    print(f"scan layout: {decision.layout} ({decision.summary()})", flush=True)
    plan = (
        inspect_source(path, replace(spread, mode="spread"), exact_frame=stages.output.corrected_input)
        if decision.layout == "spread" else []
    )
    if plan and stages.output.keep_text_layer:
        raise ValueError("spread splitting requires a new text layer")
    if pages is not None and (spread_reference or stored_pages):
        stored = stored_pages.values() if isinstance(stored_pages, dict) else stored_pages or ()
        refs = spread_reference or tuple(p.source for p in stored)
        planned = ([(s.measurement.raw_index, side, list(box))
                    for s in plan for side, box in s.pages] if plan else [])
        for ref in refs:
            if plan:
                idx = ref.page_index
                if idx < len(planned):
                    p_raw, p_side, p_box = planned[idx]
                    matches = (
                        ref.source_page_index == p_raw
                        and ref.spread_side == p_side
                        and ref.paper is not None
                        and len(ref.paper) == 4
                        and ref.paper[0] >= p_box[0]
                        and ref.paper[1] >= p_box[1]
                        and ref.paper[2] <= p_box[2]
                        and ref.paper[3] <= p_box[3]
                    )
                else:
                    matches = False
            else:
                matches = ref.source_page_index is None
            if not matches:
                raise ValueError("spread settings differ from stored pages; run the whole document")
    if stream_originals and not plan:
        return _analyze_document_streaming(
            path, doc=doc, prof=prof, decision=decision,
            model_dir=model_dir, device=device, ocr_engine=ocr_engine,
            layout_engine=layout_engine, text_engine=text_engine,
            use_ocr=use_ocr, learned_model=learned_model,
            layout_provider=layout_provider,
            openvino_cache_dir=openvino_cache_dir, runtime=runtime,
            pages=pages, max_workers=max_workers,
            keep_orientation=keep_orientation, stored_pages=stored_pages,
            align_nombre=align_nombre, stages=stages,
        )
    frames = load_page(path, pages, exact_frame=stages.output.corrected_input,
                       prepare_ocr=False) if plan else (
        load_page(path, pages, exact_frame=True) if stages.output.corrected_input
        else load_page(path, pages))
    loaded = list(split_spreads(frames, plan) if plan else frames)
    prof["raster"] += perf_counter() - t

    # Scanner streaks: found across the book (one sensor draws the same line
    # on every page of its side), recorded in SourceRef.streaks and painted
    # out of the page images here; source.orient paints them on every later
    # load. A partial run keeps what the stored pages recorded.
    if not plan and not stages.output.corrected_input:
        import cv2
        from .streak import book_streaks, paint_out
        stored_streaks = {}
        if pages is not None and stored_pages:
            cands = stored_pages.values() if isinstance(stored_pages, dict) else stored_pages
            stored_streaks = {p.source.page_index: p.source.streaks for p in cands if p.source.streaks}
        found = (stored_streaks if stored_streaks else book_streaks(
            (s.page_index, cv2.cvtColor(o, cv2.COLOR_BGR2GRAY) if o.ndim == 3 else o)
            for s, o, _w, _d in loaded))
        marked = []
        for s, o, w, d in loaded:
            st = found.get(s.page_index)
            if st:
                s.streaks = [[float(p), int(wd)] for p, wd in st]
                o, w = paint_out(o, s.streaks), paint_out(w, s.streaks, s.ocr_scale)
            marked.append((s, o, w, d))
        loaded = marked

    # One page orientation per book (a uniform page size is meaningless across
    # mixed portrait/landscape pages). A page whose image disagrees with the
    # book is first cropped to the sheet if the scan kept the gray scanner bed
    # around it (an upright black chapter page saved wide); only a sheet that
    # still disagrees was stored sideways, and it is turned the way its text
    # reads (orientation.choose_rotation). keep_orientation leaves pages as
    # stored. Both are recorded in SourceRef (paper, rotate) so every later
    # load (rebuild, remargin, review UI) sees the same page.
    from . import orientation as orient_mod
    from .source import (
        find_paper, find_paper_by_book_size, find_paper_on_black_bed, orient, pdf_page_sizes,
    )

    page_sizes = pdf_page_sizes(path) if pages is not None and not plan else []
    total_pages: int | None = (
        len(loaded) if pages is None else (len(page_sizes) if page_sizes else None)
    )
    stored_map: dict[int, PageParams] | None = None
    if plan:
        total_pages = sum(len(s.pages) for s in plan)
    elif (pages is not None and stored_pages and stages.crop_paper
            and not stages.output.corrected_input):
        cand_map = (
            dict(stored_pages)
            if isinstance(stored_pages, dict)
            else {p.source.page_index: p for p in stored_pages}
        )
        if any(p.output_stages and not p.output_stages.normalize_margins for p in cand_map.values()):
            cand_map = {}
        if total_pages is not None and total_pages > 0:
            if all(i in cand_map for i in range(total_pages)):
                stored_map = cand_map
        elif (
            len(cand_map) > len(loaded)
            and set(cand_map.keys()) == set(range(len(cand_map)))
        ):
            stored_map = cand_map
            total_pages = len(cand_map)

    dominant_landscape: bool | None = None
    if not plan:
        is_landscape = [o.shape[1] > o.shape[0] for (_s, o, _w, _d) in loaded]
        if len(page_sizes) >= 3:
            dominant_landscape = sum(pw > ph for pw, ph in page_sizes) * 2 > len(page_sizes)
        elif len(loaded) >= 3:
            dominant_landscape = sum(is_landscape) * 2 > len(loaded)
    book_pt = (
        _book_median_pt(page_sizes, loaded, dominant_landscape)
        if dominant_landscape is not None else None
    )

    reoriented: set[int] = set()
    if not plan and pages is not None and stored_map is not None:
        fixed = []
        for s, o, w, d in loaded:
            sp = stored_map.get(s.page_index)
            if sp is not None:
                if stages.crop_paper and sp.source.paper is not None:
                    s.paper = list(sp.source.paper)
                s.rotate = 0 if keep_orientation else int(sp.source.rotate or 0)
                # A partial rerun normally inherits geometry. Recheck automatic
                # quarter-turns because old runs could turn the entire black bed.
                if sp.source.rotate in (90, 270) and sp.review_status in (
                    ReviewStatus.AUTO, ReviewStatus.NEEDS_REVIEW,
                ):
                    exp_wh = _expected_px(book_pt, d)
                    paper = find_paper_on_black_bed(o, *exp_wh) if exp_wh else None
                    if paper is not None:
                        s.paper = paper
                        s.rotate = 0
                if s.rotate:
                    reoriented.add(s.page_index)
                if s.paper or s.rotate:
                    o = orient(o, s)
                    w = orient(w, s, s.ocr_scale)
            fixed.append((s, o, w, d))
        loaded = fixed
    elif dominant_landscape is not None:
        if stages.crop_paper or not keep_orientation:
            fixed = []
            engine = None
            for (s, o, w, d), landscape in zip(loaded, is_landscape):
                raw_h, raw_w = o.shape[:2]
                exp_wh = _expected_px(book_pt, d)
                box = None
                used_size_fallback = False
                if stages.crop_paper and landscape != dominant_landscape:
                    if exp_wh is not None:
                        box = find_paper_on_black_bed(o, *exp_wh)
                    if box is None:
                        box = find_paper(o)

                if stages.crop_paper and exp_wh is not None:
                    exp_w, exp_h = exp_wh
                    if box is None:
                        cur_w, cur_h = float(raw_w), float(raw_h)
                    else:
                        pw, ph = box[2] - box[0], box[3] - box[1]
                        cur_w, cur_h = (pw, ph) if ((pw > ph) == (exp_w > exp_h)) else (ph, pw)
                    if _needs_paper_size_fallback(raw_w, raw_h, cur_w, cur_h, exp_w, exp_h):
                        fb = find_paper_by_book_size(o, exp_w, exp_h)
                        if fb is not None:
                            box = fb
                            used_size_fallback = True

                if box is not None:
                    s.paper = box
                    pw, ph = box[2] - box[0], box[3] - box[1]
                    landscape = pw > ph

                if (landscape != dominant_landscape or used_size_fallback) and not keep_orientation:
                    cands = (0, 180) if landscape == dominant_landscape else (90, 270)
                    if use_ocr:
                        if engine is None:
                            from .ocr import get_ocr_engine

                            engine = get_ocr_engine(
                                ocr_engine, model_dir=model_dir, device=device,
                                openvino_cache_dir=openvino_cache_dir,
                                runtime=runtime, layout_engine=layout_engine,
                                text_engine=text_engine)
                        s.rotate, _ = orient_mod.choose_rotation(
                            orient(w, s, s.ocr_scale), engine, candidates=cands)
                    else:
                        s.rotate = cands[0]
                    if s.rotate:
                        reoriented.add(s.page_index)
                    o = orient(o, s)
                    w = orient(w, s, s.ocr_scale)
                elif box is not None:
                    o = orient(o, s)
                    w = orient(w, s, s.ocr_scale)
                fixed.append((s, o, w, d))
            loaded = fixed

    # 2-pass binarization valley: robust book-wide Otsu (median), so a
    # show-through page uses the book valley at render instead of a fixed floor.
    t = perf_counter()
    doc.render.ink_valley, doc.render.soft_edge_ink = margin_mod.document_ink_profile(
        cv2.cvtColor(o, cv2.COLOR_BGR2GRAY) if o.ndim == 3 else o
        for (_s, o, _w, _d) in loaded
    )
    prof["margin"] += perf_counter() - t

    # Phase B: per-page analysis (deskew, OCR/content, region-based shadow
    # removal, content box, blank check -- see _analyze_one_page). Binding/ADF
    # edge shadows are removed per page AFTER OCR, using the text region as
    # the boundary (margin.remove_region_shadows) -- a region-derived rule
    # with no fixed-position constant.
    #
    # Run on a thread pool: each page is otherwise-independent work, and the
    # OCR engine is the bottleneck (NPU/CPU inference dominates wall time --
    # see content.py's _get_ocr_engine) but leaves it under-saturated when
    # called one page at a time (measured ~1.7x throughput with 4 workers on
    # tmp0613, CPU device). max_workers=1 falls back to plain sequential
    # iteration (no thread pool at all) for an easy escape hatch / debugging.
    #
    # NPU-class devices never get a page-level thread pool, regardless of the
    # caller's request: concurrent OCR (inference) requests crashed the
    # Intel NPU driver outright (ZE_RESULT_ERROR_DEVICE_LOST, "device hung,
    # reset, was removed") under sustained multi-threaded load on tmp0613 --
    # every page after the crash then fails (each one safely flagged
    # OCR_FAILED, never silently fabricated, so no data corruption -- but the
    # whole rest of the run is wasted). A fresh process recovers fine (the
    # NPU itself wasn't permanently damaged), so this is a real driver
    # concurrency limitation, not a one-off fluke worth retrying around.
    # Instead they get the deskew-prefetch pipeline (_analyze_pages_npu_
    # pipelined): still exactly one OCR call in flight, but the NPU is kept
    # fed back-to-back instead of idling on the next page's CPU-only deskew
    # (measured ~0.24s deskew vs ~3.3s OCR on tmp0613 -- recovers most of
    # that gap "for free", with no risk to the NPU driver).
    npu_class = {"qnn", "npu", "openvino-auto", "mps"}
    is_npu = device.lower() in npu_class
    effective_workers = 1 if is_npu else max_workers
    t = perf_counter()
    worker_args = [
        (source, original, ocr_img, dpi, reoriented, model_dir, device,
         ocr_engine, layout_engine, text_engine, use_ocr, layout_provider,
         openvino_cache_dir, runtime)
        for source, original, ocr_img, dpi in loaded
    ]
    loaded = None
    if is_npu and len(worker_args) > 1:
        results = _analyze_pages_npu_pipelined(worker_args, stages)
    elif effective_workers > 1 and len(worker_args) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=effective_workers) as ex:
            results = list(ex.map(lambda args: _analyze_one_page(args, stages), worker_args))
    else:
        results = [_analyze_one_page(a, stages) for a in worker_args]
    prof["phase_b"] += perf_counter() - t

    for params, original, mg in results:
        # deskew review is decided document-level below (book-relative angle
        # outliers), not per-page -- the per-page confidence isn't comparable
        # across books.
        doc.pages.append(params)
        originals.append(original)
        margins.append(mg)
    results = None
    if not (use_ocr and not keep_orientation) and not plan:
        worker_args = None

    # deskew review: flag pages whose applied angle is a book-relative outlier
    for params, is_out in zip(
        doc.pages, deskew_mod.flag_skew_outliers([p.deskew for p in doc.pages])
    ):
        if is_out:
            params.flags.append(Flag.DESKEW_LOW_CONF)

    # 5. read page numbers from OCR and snap nombre to the real number (one
    # consistent band), so normalization anchors correctly and missing pages
    # can be detected. Runs before align/normalize so the better nombre feeds them.
    from . import nombre as nombre_mod
    from . import nombre_reader as nombre_reader_mod
    from .model import Region, RegionKind

    t = perf_counter()
    heights = [o.shape[0] for o in originals]
    widths = [o.shape[1] for o in originals]
    reader_enabled = stages.folio_reader and os.environ.get("HOKUSAI_DISABLE_NOMBRE_READER") != "1"
    will_run_guided = (
        align_nombre
        and reader_enabled
        and pages is None
        and len(doc.pages) >= nombre_reader_mod.GUIDED_MIN_MATCH_PAGES
    )

    def _run_legacy_nombre_reader() -> None:
        for params, original, h, w in zip(doc.pages, originals, heights, widths):
            if not params.margin or not params.margin.content:
                continue
            deskewed = _apply_deskew(original, params.deskew.angle_deg)
            extra = [
                r.box for r in params.regions
                if getattr(r, "layout_label", None) == "page_number"
            ]
            try:
                rcands = nombre_reader_mod.read_folio_candidates(
                    deskewed, params.margin.content, h, w, extra_boxes=extra)
            except Exception:
                rcands = []
            params._nombre_candidates = [
                (
                    c.band,
                    c.kind,
                    c.value,
                    Region(kind=RegionKind.TEXT, box=c.box, source="nombre_reader",
                           ocr_text=c.text, ocr_conf=c.conf),
                )
                for c in rcands
            ]

    if reader_enabled and not will_run_guided:
        _run_legacy_nombre_reader()
    warnings = []
    if not stages.output.corrected_input:
        warnings = nombre_mod.resolve(doc.pages, heights, widths, total_pages=total_pages)
    from .streak import streak_warning
    w = streak_warning({p.source.page_index: getattr(p, "_streaks", [])
                        for p in doc.pages})
    if w:
        warnings.append(w)

    # 6. cross-page margin consistency + 3-pass margin normalization.
    # A confirmed-blank page (rendered as pure white regardless of margin/
    # content -- see render_page_image's blank short-circuit) has nothing to
    # review: confidence=0.0 there just means "no ink to anchor on", not a
    # detection failure, so MARGIN_NOT_FOUND would only add noise to the queue.
    if stages.output.normalize_margins:
        for params, flag in zip(doc.pages, margin_mod.align_margins(margins)):
            if flag is not None and not params.blank:
                params.flags.append(flag)
    tint_stats = [margin_mod.compute_page_tint_stats(img) for img in originals]
    for params, is_tinted in zip(doc.pages, margin_mod.detect_tinted_pages(doc.pages, tint_stats)):
        if params.margin is not None:
            params.margin.tinted = is_tinted
    if pages is not None and stored_map is not None:
        combined = dict(stored_map)
        for params in doc.pages:
            combined[params.source.page_index] = params
        norm_pages = [combined[idx] for idx in sorted(combined)]
    else:
        norm_pages = doc.pages

    orig_by_idx = {p.source.page_index: img for p, img in zip(doc.pages, originals)}
    if stages.output.normalize_margins:
        # 1. Type-area estimation and Pass-1 crops for guided folio localization
        margin_mod.normalize_margins_pass1(norm_pages, doc.render.output_margin_mm)
        # 2. Guided folio localization
        if align_nombre and will_run_guided:
            t_folio = perf_counter()
            guided = nombre_reader_mod.localize_folios_guided(
                norm_pages,
                originals=originals,
                max_workers=effective_workers,
            )
            prof["folio_align"] += perf_counter() - t_folio
            if guided.get("applied"):
                gap_w = nombre_mod.refresh_gap_warnings(norm_pages)
                warnings = [msg for msg in warnings if "page(s) may be missing" not in msg] + gap_w
            else:
                # Fallback to per-page folio reader if guided pair didn't form
                _run_legacy_nombre_reader()
                gap_w = nombre_mod.resolve(doc.pages, heights, widths, total_pages=total_pages)
                warnings = [msg for msg in warnings if "page(s) may be missing" not in msg] + gap_w

    if stages.output.normalize_margins or (stages.output.insert_blanks and pages is None):
        from .duplex import (
            align_illustrated_folios,
            apply_duplex_skew_exceptions,
            detect_blank_insertions,
            determine_duplex_pairing,
            logical_page_indices,
        )
        # 3. Blank-insertion detection and logical slot assignment (before placement)
        pairing = determine_duplex_pairing(norm_pages)
        ins = None
        if stages.output.insert_blanks and pages is None:
            ins = detect_blank_insertions(norm_pages, pairing, orig_by_idx.__getitem__)
            doc.blank_insert_before = ins["insert_before"]
            if ins.get("gaps"):
                slots = logical_page_indices(norm_pages, ins["insert_before"])
                pairing = determine_duplex_pairing(norm_pages, logical_indices=slots)

        # 4. Duplex skew exceptions (re-analyze affected pages before final placement)
        if stages.output.normalize_margins and stages.deskew and pairing.known:
            skew_changes = apply_duplex_skew_exceptions(
                norm_pages, pairing, orig_by_idx.get,
                remove_shadows=stages.output.remove_shadows,
            )
            if skew_changes:
                changed_idxs = {c["page_index"] for c in skew_changes}
                for p in doc.pages:
                    if p.source.page_index not in changed_idxs:
                        continue
                    img = orig_by_idx[p.source.page_index]
                    if use_ocr and not (ins and ins.get("gaps")):
                        ocr_up = _apply_deskew(img, p.deskew.angle_deg)
                        new_regs, _ = content_mod.analyze(
                            img, ocr_up, p.source, model_dir=model_dir,
                            device=device, ocr_engine=ocr_engine,
                            layout_engine=layout_engine, text_engine=text_engine,
                            use_ocr=use_ocr, layout_provider=layout_provider,
                            openvino_cache_dir=openvino_cache_dir, runtime=runtime,
                            remove_shadows=stages.output.remove_shadows,
                            remove_highlighter=stages.output.remove_highlighter,
                            ocr_dpi=p.dpi or OCR_DPI,
                        )
                        p.regions = new_regs
                    old_margin = p.margin
                    _, p.margin = compute_margin(
                        img, p.deskew, p.regions, p.dpi,
                        remove_shadows=stages.output.remove_shadows,
                    )
                    if old_margin is not None and p.margin is not None:
                        p.margin.tinted = old_margin.tinted
                        if old_margin.nombre_source != "geom":
                            p.margin.nombre_box = old_margin.nombre_box
                            p.margin.nombre_source = old_margin.nombre_source

        # 5. Single-pass placement using post-insertion logical parity + 6. Edge folio protection
        if stages.output.normalize_margins:
            if align_nombre:
                margin_mod.normalize_margins(
                    norm_pages, doc.render.output_margin_mm, insert_before=doc.blank_insert_before,
                )
            else:
                margin_mod.normalize_margins_pass1(norm_pages, doc.render.output_margin_mm)
            _apply_edge_folio_protection(norm_pages, originals_by_idx=orig_by_idx)
            if align_nombre:
                align_illustrated_folios(norm_pages, orig_by_idx.get)
    if use_ocr and not keep_orientation:
        updated_gaps = _correct_half_turns(doc, originals, worker_args, norm_pages, stages, align_nombre)
        if updated_gaps is not None:
            warnings = [w for w in warnings if "page(s) may be missing" not in w] + updated_gaps
    if not plan:
        worker_args = None
    prof["nombre+normalize"] += perf_counter() - t

    # 6. learned page-kind override (from accumulated review decisions)
    if learned_model:
        from . import learn

        for params in doc.pages:
            label, conf = learn.predict(learned_model, learn.page_features(params))
            if label and learn.is_confident(conf):
                params.page_kind = PageKind(label)
            elif Flag.KIND_BORDERLINE not in params.flags:
                params.flags.append(Flag.KIND_BORDERLINE)

    # 8. assign review status
    for params in doc.pages:
        params.review_status = (
            ReviewStatus.NEEDS_REVIEW if params.flags else ReviewStatus.AUTO
        )
    from .review_detection import flag_positions

    flag_positions(norm_pages, doc.blank_insert_before)
    if plan:
        # The analysis buffers may already have had shadows whitened. Pass the
        # raw crop to the renderer, just as rebuild does with the saved ref.
        originals = [orient(args[1], replace(p.source, paper=None))
                     for p, args in zip(doc.pages, worker_args)]
        worker_args = None
    return AnalyzeResult(document=doc, originals=originals, warnings=warnings,
                         profile=dict(prof), layout_decision=decision)


def _apply_deskew(img: np.ndarray, angle: float) -> np.ndarray:
    import cv2

    if abs(angle) < 1e-3:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderValue=(255, 255, 255))


def check_doc_conflict(store: Store, path: str, doc_id: str | None = None) -> str | None:
    """Return an English error message if *doc_id* in *store* already refers to
    a different existing file on disk, else None."""
    if doc_id is None:
        doc_id = os.path.basename(path)
    from .model import same_path

    for stored_path in sorted(store.doc_source_paths(doc_id)):
        if stored_path and not same_path(stored_path, path) and os.path.exists(stored_path):
            return (
                f"error: doc_id '{doc_id}' in DB already refers to existing file "
                f"'{stored_path}', which conflicts with '{path}'; "
                f"use a separate --db or rename one of the files"
            )
    return None


def run(
    path: str,
    out_pdf: str,
    db_path: str = "hokusai.db",
    model_dir: str = "models",
    device: str = "auto",
    ocr_engine: str = DEFAULT_OCR_ENGINE,
    layout_engine: str | None = None,
    text_engine: str | None = None,
    use_ocr: bool = True,
    learned_model_path: Optional[str] = None,
    openvino_cache_dir: Optional[str] = None,
    runtime: str | None = "paddle",
    pages: "set[int] | None" = None,
    keep_orientation: bool = False,
    align_nombre: bool = True,
    show_through: bool = False,
    stages: StageOptions = StageOptions(),
    highlighter_stroke_adjust: float = 0.0,
    figure_tone: str = "auto",
    ink_restore: str = "sharpen",
    spread: SpreadOptions = SpreadOptions(),
    spread_reference: tuple[SourceRef, ...] = (),
    drop_pages: str | None = None,
    cover_image: str | None = None,
    cover_fit: str | None = None,
    cover_blank_back: bool | None = None,
) -> dict:
    """Full batch run: analyze, persist params, render the PDF.

    drop_pages / cover_image / cover_fit / cover_blank_back: the pages taken
    out of the PDF and the cover put in front (finish.py). A full run keeps
    exactly these with the book (none given: none kept); a --pages run takes
    none of them and leaves what is stored.
    """
    from . import finish, learn
    from .model import ensure_parent_dir, refuse_overwrite
    from .navigation import output_slots
    from .render import build_pdf

    if pages is not None and any(v is not None for v in
                                 (drop_pages, cover_image, cover_fit, cover_blank_back)):
        raise ValueError("--drop-pages and the cover options need the whole book (no --pages)")
    if cover_image is not None:
        finish.read_cover_image(cover_image)
    refuse_overwrite(path, out_pdf)
    ensure_parent_dir(out_pdf)
    doc_id = os.path.basename(path)
    existing_pages: dict[int, PageParams] | None = None
    stored_layout: str | None = None
    if os.path.exists(db_path):
        store = Store(db_path)
        try:
            if err := check_doc_conflict(store, path, doc_id):
                raise ValueError(err)
            if pages is not None:
                rows = store.list_pages(doc_id)
                existing_pages = {r.page_index: r.params for r in rows}
                existing_meta = store.get_doc_meta(doc_id)
                if rows or "scan_layout" in existing_meta:
                    stored_layout = existing_meta.get("scan_layout", {}).get("layout", "single")
        finally:
            store.close()

    learned = learn.load(learned_model_path) if learned_model_path else None
    result = analyze_document(path, model_dir=model_dir, device=device,
                              ocr_engine=ocr_engine,
                              layout_engine=layout_engine,
                              text_engine=text_engine,
                              use_ocr=use_ocr,
                              learned_model=learned,
                              openvino_cache_dir=openvino_cache_dir,
                              runtime=runtime, pages=pages,
                              keep_orientation=keep_orientation,
                              stored_pages=existing_pages,
                              align_nombre=align_nombre, stages=stages, spread=spread,
                              spread_reference=spread_reference,
                              stored_layout=stored_layout,
                              stream_originals=True)
    try:
        if show_through:
            from .show_through import estimate_document

            t = perf_counter()
            estimate_document(result.document.pages, lambda i: result.originals[i])
            result.profile["show_through"] = perf_counter() - t
        t = perf_counter()
        store = Store(db_path)
        try:
            meta = store.get_doc_meta(doc_id)
            saved_meta = dict(meta)
            cover_bytes = None
            if pages is None:
                finish.configure(store, doc_id, meta, output_slots(result.document, dropped=True),
                                 drop=drop_pages, cover_image=cover_image, cover_fit=cover_fit,
                                 blank_back=cover_blank_back, keep_unset=False)
                finish.apply_drop(result.document, meta)
                if meta.get(finish.COVER_KEY):
                    cover_bytes = store.get_doc_asset(doc_id, finish.COVER_ASSET)
                store.replace_doc_pages(doc_id, result.document.pages)
                # parameter-profile features (docs/PARAM_PROFILE_PLAN.md): geometry /
                # structure / statistics only, never OCR text. Only on a full run -- a
                # --pages subset must not overwrite the whole-book profile.
                _save_profile(store, doc_id, result)
                if result.document.blank_insert_before or "blank_insert_before" in meta:
                    meta["blank_insert_before"] = result.document.blank_insert_before
            else:
                # Keys retain the book-wide numbering in a --pages subset.
                store.upsert_pages(doc_id, result.document.pages)
            meta["highlighter_stroke_adjust"] = highlighter_stroke_adjust
            if figure_tone != "auto" or "figure_tone" in meta:
                meta["figure_tone"] = figure_tone
            if ink_restore != "sharpen" or "ink_restore" in meta:
                meta["ink_restore"] = ink_restore
            if result.layout_decision is not None and (pages is None or "scan_layout" not in meta):
                meta["scan_layout"] = {
                    "layout": result.layout_decision.layout,
                    "method": result.layout_decision.method,
                    "probe_pages": result.layout_decision.probe_pages,
                    "spread_votes": result.layout_decision.spread_votes,
                }
            if meta != saved_meta:
                store.set_doc_meta(doc_id, meta)
        finally:
            store.close()
        result.profile["db"] = perf_counter() - t

        t = perf_counter()
        result.document.render.highlighter_stroke_adjust = highlighter_stroke_adjust
        result.document.render.figure_tone = figure_tone
        result.document.render.ink_restore = ink_restore
        build_pdf(result.document, result.originals, out_pdf)
        if pages is None:
            finish.add_cover(out_pdf, meta, cover_bytes)
        result.profile["render+pdf"] = perf_counter() - t
    finally:
        if hasattr(result.originals, "close"):
            result.originals.close()
    flagged = [p.source.page_index for p in result.document.pages if p.needs_review()]
    return {
        "doc_id": doc_id,
        "pages": len(result.document.pages),
        "needs_review": flagged,
        "out_pdf": out_pdf,
        "warnings": result.warnings,
        "profile": result.profile,
        "finish": finish.describe(meta) if pages is None else [],
    }


def _save_profile(store, doc_id: str, result) -> None:
    """Persist copyright-safe per-book features + a posterior snapshot. page
    features for every page (cheap geometry tier); region features only for a
    representative subset (flagged + sampled) per the (b) granularity."""
    import dataclasses
    import json as _json

    from . import profile as profile_mod

    pages = result.document.pages
    if hasattr(result.originals, "shape_at"):
        shapes = [result.originals.shape_at(i) for i in range(len(result.originals))]
        widths = [s[1] for s in shapes]
        heights = [s[0] for s in shapes]
    else:
        widths = [o.shape[1] for o in result.originals]
        heights = [o.shape[0] for o in result.originals]
    pfeats, rfeats = profile_mod.extract_features(pages, widths, heights)
    bp = profile_mod.aggregate(pfeats, rfeats, widths, heights)
    front_end, body_end = profile_mod.segment_structure(
        pfeats, bp.dominant_offset)

    rep = {i for i, p in enumerate(pages) if p.needs_review()}
    rep |= set(range(0, len(pages), 25))
    rep_pidx = {pages[i].source.page_index for i in rep}
    rep_rfeats = [rf for rf in rfeats if rf.page_index in rep_pidx]

    store.save_book(doc_id, title=doc_id, writing_dir=bp.writing_dir,
                    binding=bp.binding, source="scan")
    store.save_page_features(doc_id, pfeats)
    store.save_region_features(doc_id, rep_rfeats)
    store.save_scan_profile(doc_id, None, front_end, body_end, bp.page_count,
                            bp.ocr_pages, _json.dumps(dataclasses.asdict(bp)))


def rebuild(doc_id: str, source_path: str, out_pdf: str,
            db_path: str = "hokusai.db", max_workers: int = 1,
            use_processes: bool = False,
            pages: "set[int] | None" = None,
            margin_mode: str = "normalize", *, remove_highlighter: bool | None = None,
            highlighter_stroke_adjust: float | None = None,
            figure_tone: str | None = None,
            ink_restore: str | None = None,
            drop_pages: str | None = None, cover_image: str | None = None,
            cover_fit: str | None = None,
            cover_blank_back: bool | None = None) -> dict:
    """Regenerate the PDF purely from stored (possibly corrected) parameters.

    margin_mode "none" renders the whole scanned page (deskew + binarize only,
    no crop / margin fill / shadow removal); see RenderSettings.margin_mode.

    The output is a pure function of the parameters + the original image, so a
    review correction is realized simply by re-rendering — no image was ever
    destructively edited. This is the non-destructive model paying off.

    max_workers > 1 parallelizes both the per-page original-image load (see
    recompute_shadows_and_margins) and build_pdf's render+encode (the
    dominant cost -- see build_pdf).

    pages, if given, restricts the OUTPUT to that subset of 0-based page
    indices (e.g. a fast preview of a few pages) -- it does not affect
    what's stored; the full book's params are untouched.

    The stored drops and cover (finish.py) are applied to a whole-book
    rebuild; drop_pages / cover_image / cover_fit / cover_blank_back change
    them first ('none' removes), and they are kept for later rebuilds.
    ink_restore, if given, is kept for later rebuilds too.
    """
    from . import finish
    from .model import refuse_overwrite
    from .navigation import output_slots
    from .render import build_pdf
    from .source import open_source, orient

    refuse_overwrite(source_path, out_pdf)

    store = Store(db_path)
    try:
        rows = store.list_pages(doc_id)
        doc_meta = store.get_doc_meta(doc_id)
        if rows and any(v is not None for v in
                        (drop_pages, cover_image, cover_fit, cover_blank_back)):
            whole = Document(source_path=source_path)
            whole.pages = [row.params for row in rows]
            whole.blank_insert_before = list(doc_meta.get("blank_insert_before", []))
            finish.configure(store, doc_id, doc_meta, output_slots(whole, dropped=True),
                             drop=drop_pages, cover_image=cover_image, cover_fit=cover_fit,
                             blank_back=cover_blank_back, keep_unset=True)
            store.set_doc_meta(doc_id, doc_meta)
        if rows and ink_restore is not None and doc_meta.get("ink_restore", "sharpen") != ink_restore:
            doc_meta["ink_restore"] = ink_restore
            store.set_doc_meta(doc_id, doc_meta)
        cover_bytes = (store.get_doc_asset(doc_id, finish.COVER_ASSET)
                       if pages is None and doc_meta.get(finish.COVER_KEY) else None)
    finally:
        store.close()
    all_rows = {r.page_index: r for r in rows}
    if pages is not None:
        rows = [r for r in rows if r.page_index in pages]
    if not rows:
        raise ValueError(f"no stored pages for doc_id={doc_id}")

    import cv2

    if margin_mode not in ("normalize", "none"):
        raise ValueError(f"margin_mode must be 'normalize' or 'none', not {margin_mode!r}")
    doc = Document(source_path=source_path)
    doc.render.margin_mode = margin_mode
    doc.pages = [row.params for row in rows]
    doc.render.highlighter_stroke_adjust = (
        doc_meta.get("highlighter_stroke_adjust", 0.0)
        if highlighter_stroke_adjust is None else highlighter_stroke_adjust
    )
    doc.render.figure_tone = figure_tone or doc_meta.get("figure_tone", "auto")
    doc.render.ink_restore = ink_restore or doc_meta.get("ink_restore", "sharpen")
    if remove_highlighter is not None:
        for page in doc.pages:
            page.output_stages = replace(page.output_stages or OutputStages(),
                                         remove_highlighter=remove_highlighter)
    doc.blank_insert_before = list(doc_meta.get("blank_insert_before", []))
    finish.apply_drop(doc, doc_meta)

    def frame_key(p: PageParams) -> tuple[int, bool]:
        return p.source.raw_page_index, bool(p.output_stages and p.output_stages.corrected_input)

    frames = [(key, list(group)) for key, group in groupby(doc.pages, frame_key)]

    with open_source(source_path) as src:
        def load(group) -> list[np.ndarray]:
            (index, exact_frame), refs = group
            raw = src.load_single(index, exact_frame=exact_frame)[0]
            return [orient(raw, p.source) for p in refs]

        if max_workers > 1 and len(doc.pages) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                originals = [img for group in ex.map(load, frames) for img in group]
        else:
            originals = [img for group in map(load, frames) for img in group]
        # Preserve legacy rebuild behavior for ordinary scans. Split pages match
        # the per-page shadow treatment used by run on the cropped rasters.
        stored_layout = doc_meta.get("scan_layout", {}).get("layout", "single")
        if stored_layout == "single" and not any(p.source.spread_side for p in doc.pages):
            doc.render.shadow_bands = margin_mod.detect_shadow_bands(
                cv2.cvtColor(o, cv2.COLOR_BGR2GRAY) if o.ndim == 3 else o for o in originals
            )
        doc.render.ink_valley, doc.render.soft_edge_ink = margin_mod.document_ink_profile(
            cv2.cvtColor(o, cv2.COLOR_BGR2GRAY) if o.ndim == 3 else o for o in originals
        )
        rendered = {p.source.page_index for p in doc.pages}
        versos = {}
        for p in doc.pages:
            show = p.show_through
            if show is not None and show.verso not in rendered and show.verso in all_rows:
                vs = all_rows[show.verso].params.source
                versos[show.verso] = orient(src.load_single(vs.raw_page_index)[0], vs)
    build_pdf(doc, originals, out_pdf, max_workers=max_workers,
              use_processes=use_processes, versos=versos)
    if pages is None:
        finish.add_cover(out_pdf, doc_meta, cover_bytes)
    return {"doc_id": doc_id, "pages": len(rows), "out_pdf": out_pdf,
            "finish": finish.describe(doc_meta) if pages is None else []}


_RECOMPUTED_MARGIN_FLAGS = frozenset({
    Flag.MARGIN_NOT_FOUND,
    Flag.MARGIN_INCONSISTENT,
    Flag.PAGE_NUMBER_GAP,
    Flag.CONTENT_SCALED_DOWN,
})


def _sync_review_status(pages: list[PageParams]) -> None:
    """Update review_status for auto/needs_review pages from current flags.

    Human-decided pages (approved / corrected) are never overwritten.
    """
    for p in pages:
        if p.review_status in (ReviewStatus.AUTO, ReviewStatus.NEEDS_REVIEW):
            p.review_status = (
                ReviewStatus.NEEDS_REVIEW if p.flags else ReviewStatus.AUTO
            )


def recompute_margins(store: Store, doc_id: str,
                      output_margin_mm: float = 5.0) -> int:
    """Re-run nombre-anchored margin normalization across a document's stored
    pages and persist the new crops. Returns the number of pages.

    Keep stored content boxes and manual folio overrides. If available, the
    source can supply missing folio geometry for illustrated pages without OCR.
    Recompute every page because the output size and folio grid are shared
    across the document.
    """
    from .duplex import align_illustrated_folios
    from .source import load_single, orient

    rows = store.list_pages(doc_id)
    pages = [r.params for r in rows]
    inserts = store.get_doc_meta(doc_id).get("blank_insert_before", [])
    margin_mod.normalize_margins(pages, output_margin_mm, insert_before=inserts)
    by_index = {p.source.page_index: p.source for p in pages}

    def load(idx: int) -> np.ndarray:
        ref = by_index[idx]
        return orient(load_single(ref.path, ref.raw_page_index)[0], ref)

    align_illustrated_folios(
        pages, lambda idx: load(idx) if os.path.isfile(by_index[idx].path or "") else None,
    )
    _sync_review_status(pages)
    store.upsert_pages(doc_id, pages)
    return len(pages)


def _load_and_compute_margin(args):
    if len(args) == 3:
        load_raw, p = args[1], args[2]
        original = load_raw(p.source.raw_page_index)
    else:
        source_path, p = args
        from .source import load_single

        original, _ = load_single(source_path, p.source.raw_page_index)
    from .source import orient

    oriented = orient(original, p.source)
    tint_stats = margin_mod.compute_page_tint_stats(oriented)
    cleaned, mg = compute_margin(oriented, p.deskew, p.regions, p.dpi)
    h, w = cleaned.shape[:2]
    return h, w, mg, tint_stats


def _apply_edge_folio_protection(pages: list[PageParams],
                                 source_path: Optional[str] = None,
                                 originals_by_idx: Optional[dict[int, np.ndarray]] = None,
                                 load_image=None) -> None:
    """Fallback: for pages where normal folio search missed the folio, scan the
    outer band and translate crop (never scale) + record edge_folio_box."""
    from .source import load_single, orient

    for idx, p in enumerate(pages):
        if p.blank or not (p.margin and p.margin.crop) or getattr(p.margin, "tinted", False):
            continue
        if not margin_mod.folio_not_found(p):
            continue
        if originals_by_idx is not None:
            img = originals_by_idx.get(p.source.page_index)
            if img is None:
                continue
        elif load_image is not None:
            img = load_image(p.source.page_index)
            if img is None:
                continue
        elif source_path is not None:
            img, _ = load_single(source_path, p.source.raw_page_index)
            img = orient(img, p.source)
        else:
            continue
        dpi = p.dpi if p.dpi and p.dpi > 0 else 600.0
        ef = margin_mod.detect_edge_folio_box(img, p, dpi)
        pf = margin_mod.detect_predicted_folio_box(img, pages, idx, dpi)
        if ef is not None and pf is not None:
            combined = margin_mod.Box(
                min(ef.x0, pf.x0), min(ef.y0, pf.y0),
                max(ef.x1, pf.x1), max(ef.y1, pf.y1),
            )
            margin_mod.protect_edge_folio(p, combined)
        elif ef is not None:
            margin_mod.protect_edge_folio(p, ef)
        elif pf is not None:
            margin_mod.protect_edge_folio(p, pf)


def _book_median_pt(page_sizes, loaded, dominant_landscape: bool) -> tuple[float, float] | None:
    """Median (w_pt, h_pt) of normal pages matching `dominant_landscape`."""
    import statistics

    pts = [
        (float(pw), float(ph)) for pw, ph in page_sizes
        if (pw > ph) == dominant_landscape and pw > 0 and ph > 0
    ]
    if len(pts) >= 3:
        return statistics.median(p[0] for p in pts), statistics.median(p[1] for p in pts)
    px_pts = [
        (o.shape[1] * 72.0 / d, o.shape[0] * 72.0 / d)
        for (_s, o, _w, d) in loaded
        if (o.shape[1] > o.shape[0]) == dominant_landscape and d and d > 0
    ]
    if len(px_pts) >= 3:
        return statistics.median(p[0] for p in px_pts), statistics.median(p[1] for p in px_pts)
    return None


def _expected_px(book_pt: tuple[float, float] | None, dpi: float | None) -> tuple[float, float] | None:
    if book_pt is None or not dpi or dpi <= 0:
        return None
    return book_pt[0] * dpi / 72.0, book_pt[1] * dpi / 72.0


def _needs_paper_size_fallback(
    raw_w: float, raw_h: float,
    cur_w: float, cur_h: float,
    exp_w: float, exp_h: float,
) -> bool:
    """True only when the raw scan is clearly larger than a normal book page
    AND the current paper/orientation dimensions do not match the book."""
    if exp_w <= 0 or exp_h <= 0:
        return False
    if raw_w * raw_h < 1.5 * exp_w * exp_h or max(raw_w / exp_w, raw_h / exp_h) < 1.4:
        return False
    if (cur_w > cur_h) != (exp_w > exp_h):
        return True
    return not (0.70 <= cur_w / exp_w <= 1.35 and 0.70 <= cur_h / exp_h <= 1.35)


def _fix_oversized_paper_pages(pages: list[PageParams], source_path: str, src=None) -> None:
    """Exception for remargin: re-detect paper & upright orientation (and remap
    stored OCR regions without re-running OCR) on oversized scans whose paper
    detection failed or yielded a wrong-aspect/wrong-size sheet."""
    import statistics
    from . import orientation as orient_mod
    from .source import find_paper_by_book_size, load_single, orient, pdf_page_sizes

    normal = [
        p for p in pages
        if not p.blank and (p.source.paper is None)
        and p.margin and p.margin.page_w and p.margin.page_h
    ]
    if len(normal) < 3:
        return
    dpis = [p.dpi for p in normal if p.dpi and p.dpi > 0]
    med_dpi = statistics.median(dpis) if dpis else None
    if med_dpi is not None:
        pts = [
            (p.margin.page_w * 72.0 / (p.dpi or med_dpi),
             p.margin.page_h * 72.0 / (p.dpi or med_dpi))
            for p in normal
        ]
        book_w_pt = statistics.median(x[0] for x in pts)
        book_h_pt = statistics.median(x[1] for x in pts)
    else:
        book_w_px = statistics.median(p.margin.page_w for p in normal)
        book_h_px = statistics.median(p.margin.page_h for p in normal)
        book_w_pt = book_h_pt = None

    pdf_sizes = src.page_sizes() if src is not None else pdf_page_sizes(source_path)
    for p in pages:
        if p.source.spread_side or not (p.margin and p.margin.page_w and p.margin.page_h):
            continue
        cur_w, cur_h = float(p.margin.page_w), float(p.margin.page_h)
        if med_dpi is not None and book_w_pt is not None:
            dpi_p = p.dpi if (p.dpi and p.dpi > 0) else med_dpi
            exp_w = book_w_pt * dpi_p / 72.0
            exp_h = book_h_pt * dpi_p / 72.0
        else:
            exp_w, exp_h = book_w_px, book_h_px

        # Fast pre-filter using PDF page size when available
        idx = p.source.raw_page_index
        if pdf_sizes and idx < len(pdf_sizes) and book_w_pt is not None:
            rw_pt, rh_pt = pdf_sizes[idx]
            if rw_pt * rh_pt < 1.4 * book_w_pt * book_h_pt:
                continue

        raw_img, _ = src.load_single(idx) if src is not None else load_single(source_path, idx)
        raw_h, raw_w = raw_img.shape[:2]
        if not _needs_paper_size_fallback(raw_w, raw_h, cur_w, cur_h, exp_w, exp_h):
            continue

        new_paper = find_paper_by_book_size(raw_img, exp_w, exp_h)
        if new_paper is None:
            continue
        pw = new_paper[2] - new_paper[0]
        ph = new_paper[3] - new_paper[1]
        if pw < exp_w * 0.92 or ph < exp_h * 0.92:
            # Mis-cropped paper (e.g. solid-fill divider): keep full raw frame.
            continue
        same_orient = (pw > ph) == (exp_w > exp_h)
        cands = (0, 180) if same_orient else (90, 270)
        if p.regions:
            new_rot, _ = orient_mod.choose_rotation_from_regions(
                p.regions, (float(raw_w), float(raw_h)),
                p.source.paper, int(p.source.rotate or 0),
                float(p.deskew.angle_deg if p.deskew else 0.0),
                new_paper, candidates=cands,
            )
        else:
            new_rot = cands[0]

        new_ref = SourceRef(
            path=p.source.path, page_index=p.source.page_index,
            embedded_image_id=p.source.embedded_image_id,
            ocr_scale=p.source.ocr_scale,
            paper=new_paper, rotate=new_rot,
        )
        new_oriented = orient(raw_img, new_ref)
        new_deskew = deskew_mod.find_skew(new_oriented)

        M = orient_mod.box_transform_matrix(
            (float(raw_w), float(raw_h)),
            p.source.paper, int(p.source.rotate or 0),
            float(p.deskew.angle_deg if p.deskew else 0.0),
            new_paper, new_rot, float(new_deskew.angle_deg),
        )
        for reg in p.regions:
            nx0, ny0, nx1, ny1 = orient_mod.map_box_coords(
                (reg.box.x0, reg.box.y0, reg.box.x1, reg.box.y1), M,
            )
            reg.box = Box(nx0, ny0, nx1, ny1)
        if p.margin.nombre_box is not None:
            nb = p.margin.nombre_box
            nx0, ny0, nx1, ny1 = orient_mod.map_box_coords(
                (nb.x0, nb.y0, nb.x1, nb.y1), M,
            )
            p.margin.nombre_box = Box(nx0, ny0, nx1, ny1)

        p.source.paper = new_paper
        p.source.rotate = new_rot
        p.deskew = new_deskew
        if new_rot and Flag.PAGE_REORIENTED not in p.flags:
            p.flags.append(Flag.PAGE_REORIENTED)
        elif not new_rot:
            p.flags = [f for f in p.flags if f != Flag.PAGE_REORIENTED]


def recompute_shadows_and_margins(store: Store, doc_id: str, source_path: str,
                                  output_margin_mm: float = 5.0,
                                  max_workers: int = 1,
                                  align_nombre: bool = True,
                                  show_through: bool = False) -> int:
    """Re-run shadow removal + content-box detection from STORED regions, with
    no OCR / layout re-run. Returns the number of pages.

    For iterating on margin.py's shadow/content-box logic (the usual reason to
    touch this code): regions (OCR text/figure/photo boxes) don't depend on
    that logic, so re-deriving the margin from already-stored regions + a
    freshly loaded original is enough -- OCR is the expensive 90%+ of a full
    analyze_document() run, and this path skips it entirely. Follow with
    rebuild() to render the result; that already recomputes ink_valley/
    shadow_bands from the (now re-cleaned) originals.

    Preserves previously verified nombre_box / page_number / nombre_text so
    compute_margin's shape-only _detect_nombre heuristic never clobbers them.
    When align_nombre is True (default), runs Pass 1 -> Pass 2a guided folio
    re-identification -> Pass 2b/3 margin alignment.

    max_workers > 1 runs load_single + compute_margin for each page on a
    thread pool: pdfium extraction is already serialized process-wide (see
    source._PDFIUM_LOCK), and compute_margin's cv2 work releases the GIL, so
    pages still overlap profitably even though every load_single call shares
    that one lock.

    show_through=True re-measures the verso ghost of every page (see
    show_through.estimate_document; one more load of each page). When False
    the stored measurements are kept as they are.
    """
    import threading
    from collections import OrderedDict
    from .source import open_source, orient

    rows = store.list_pages(doc_id)
    if err := check_doc_conflict(store, source_path, doc_id):
        raise ValueError(err)
    pages = [r.params for r in rows]

    with open_source(source_path) as src:
        raw_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        cache_lock = threading.Lock()
        cache_cap = 8

        def _load_raw(raw_idx: int) -> np.ndarray:
            with cache_lock:
                hit = raw_cache.get(raw_idx)
                if hit is not None:
                    raw_cache.move_to_end(raw_idx)
                    return hit
            img, _ = src.load_single(raw_idx)
            with cache_lock:
                raw_cache[raw_idx] = img
                raw_cache.move_to_end(raw_idx)
                while len(raw_cache) > cache_cap:
                    raw_cache.popitem(last=False)
            return img

        _fix_oversized_paper_pages(pages, source_path, src=src)
        prev_nombre = [
            (
                p.margin.nombre_box if p.margin else None,
                p.margin.nombre_source if p.margin else None,
                p.page_number,
                p.nombre_text,
            )
            for p in pages
        ]

        worker_args = [(source_path, _load_raw, p) for p in pages]
        if max_workers > 1 and len(worker_args) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                results = list(ex.map(_load_and_compute_margin, worker_args))
        else:
            results = [_load_and_compute_margin(a) for a in worker_args]
        heights: list[int] = []
        widths: list[int] = []
        tint_stats = []
        has_preserved_nombre = False
        for p, (h, w, mg, ts), (prev_nb, prev_src, prev_pnum, prev_ntxt) in zip(
            pages, results, prev_nombre
        ):
            # Bug fix: never overwrite OCR/folio/manual (or legacy verified)
            # nombre_box / page_number / nombre_text with _detect_nombre's guess.
            if (
                prev_src in ("folio", "ocr", "manual")
                or prev_pnum is not None
                or prev_ntxt is not None
                or (prev_nb is not None and prev_src != "geom")
            ):
                mg.nombre_box = prev_nb
                mg.nombre_source = prev_src
                p.page_number = prev_pnum
                p.nombre_text = prev_ntxt
                has_preserved_nombre = True
            p.margin = mg
            heights.append(h)
            widths.append(w)
            tint_stats.append(ts)

        for p, is_tinted in zip(pages, margin_mod.detect_tinted_pages(pages, tint_stats)):
            if p.margin is not None:
                p.margin.tinted = is_tinted

        for p in pages:
            p.flags = [f for f in p.flags if f not in _RECOMPUTED_MARGIN_FLAGS]

        from . import nombre as nombre_mod
        from . import nombre_reader as nombre_reader_mod

        if not has_preserved_nombre:
            nombre_mod.resolve(pages, heights, widths)
        else:
            nombre_mod.refresh_gap_warnings(pages)

        for p, flag in zip(pages, margin_mod.align_margins([p.margin for p in pages])):
            if flag is not None and not p.blank and flag not in p.flags:
                p.flags.append(flag)

        # 1. Type-area estimation + 2. Guided folio localization
        margin_mod.normalize_margins_pass1(pages, output_margin_mm)
        if align_nombre and os.environ.get("HOKUSAI_DISABLE_NOMBRE_READER") != "1":
            guided = nombre_reader_mod.localize_folios_guided(
                pages, source_path=source_path, max_workers=max_workers,
            )
            if guided.get("applied"):
                nombre_mod.refresh_gap_warnings(pages)

        from .duplex import (
            align_illustrated_folios,
            apply_duplex_skew_exceptions,
            detect_blank_insertions,
            determine_duplex_pairing,
            logical_page_indices,
        )
        pairing = determine_duplex_pairing(pages)
        by_index = {p.source.page_index: p for p in pages}

        def _load_oriented(idx: int) -> np.ndarray:
            p_ref = by_index[idx]
            return orient(_load_raw(p_ref.source.raw_page_index), p_ref.source)

        # 3. Blank-insertion detection and logical slot assignment (before placement)
        ins = detect_blank_insertions(pages, pairing, _load_oriented)
        if ins.get("gaps"):
            slots = logical_page_indices(pages, ins["insert_before"])
            pairing = determine_duplex_pairing(pages, logical_indices=slots)

        # 4. Duplex skew exceptions (re-analyze affected pages before final placement)
        if pairing.known:
            skew_changes = apply_duplex_skew_exceptions(pages, pairing, _load_oriented)
            if skew_changes:
                changed_idxs = {c["page_index"] for c in skew_changes}
                for p in pages:
                    if p.source.page_index in changed_idxs:
                        old_margin = p.margin
                        oriented = _load_oriented(p.source.page_index)
                        _, p.margin = compute_margin(oriented, p.deskew, p.regions, p.dpi)
                        if p.margin is not None and old_margin is not None:
                            p.margin.tinted = old_margin.tinted
                            if old_margin.nombre_source != "geom":
                                p.margin.nombre_box = old_margin.nombre_box
                                p.margin.nombre_source = old_margin.nombre_source

        # 5. Single-pass placement using post-insertion logical parity + 6. Edge folio protection
        if align_nombre:
            margin_mod.normalize_margins(
                pages, output_margin_mm, insert_before=ins["insert_before"],
            )
        else:
            margin_mod.normalize_margins_pass1(pages, output_margin_mm)
        _apply_edge_folio_protection(pages, load_image=_load_oriented)
        if align_nombre:
            align_illustrated_folios(pages, _load_oriented)
        meta = store.get_doc_meta(doc_id)
        if pairing.known or ins["insert_before"] or "blank_insert_before" in meta:
            meta["blank_insert_before"] = ins["insert_before"]
            store.set_doc_meta(doc_id, meta)

        if show_through:
            from .show_through import estimate_document

            estimate_document(pages, lambda i: _load_oriented(pages[i].source.page_index))

    _sync_review_status(pages)
    store.upsert_pages(doc_id, pages)
    return len(pages)

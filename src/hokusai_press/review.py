"""Reported issues, recommendations, and selective restoration of archive PDFs."""

from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Lock

import cv2
import numpy as np

from .geometry.margin import document_ink_profile
from .learn import page_features
from .model import Box, Document, Flag, OutputStages, PageKind, Region, RegionKind, RenderSettings, ReviewStatus
from .review_detection import consensus, placement

KINDS = {
    "shift": "版面のずれ", "binarize": "二値化失敗", "crush": "図版の黒つぶれ",
    "washout": "図版の白飛び", "clipped": "文字の欠け", "other": "その他",
}
DIRECTIONS = {"上": (0, -1), "下": (0, 1), "左": (-1, 0), "右": (1, 0)}
OCR_SUFFIX = "_HP（OCR済）"


def issue_label(report):
    label = KINDS[report["kind"]]
    if report["kind"] == "shift" and report.get("direction"):
        label = f'{report["amount"]:g}{report["unit"]}分{report["direction"]}ずれ'
    return label


def parse_issue(note: str) -> dict:
    normalized = unicodedata.normalize("NFKC", note)
    shift = re.search(r"(\d+(?:\.\d+)?)\s*(文字|行)\s*分\s*([上下左右])(?:に)?\s*(?:ずれ|ズレ)", normalized)
    if shift:
        amount, unit, direction = shift.groups()
        quantity = float(amount)
        if not 0 < quantity <= 50:
            raise ValueError("ずれの量は0より大きく50以下で入力してください。")
        return dict(kind="shift", amount=quantity, unit=unit, direction=direction, note=note)
    for pattern, kind in [
        (r"二値化", "binarize"), (r"黒\s*(?:つぶれ|潰れ)", "crush"),
        (r"白\s*飛び", "washout"), (r"文字.*(?:欠け|切れ)", "clipped"),
    ]:
        if re.search(pattern, normalized):
            return dict(kind=kind, note=note)
    return dict(kind="other", note=note)


def parse_reports(body: str) -> list[tuple[str, int, dict]]:
    body = body.lstrip("\ufeff").strip()
    if not body:
        raise ValueError("報告表を入力してください。")
    dialect = "excel-tab" if "\t" in body.splitlines()[0] else "excel"
    result = []
    for line, values in enumerate(csv.reader(io.StringIO(body), dialect), 1):
        if not values or not any(v.strip() for v in values):
            continue
        if line == 1 and values[0].strip() in ("ファイル名", "元データ(doc_id)", "filename", "doc_id"):
            continue
        try:
            filename, number, note = (v.strip() for v in values)
            page = int(unicodedata.normalize("NFKC", number))
            if not filename or page < 1 or not note:
                raise ValueError
        except ValueError:
            raise ValueError(f"{line}行目にファイル名、正のPDF頁番号、内容を入力してください。") from None
        try:
            result.append((filename, page, parse_issue(note)))
        except ValueError as error:
            raise ValueError(f"{line}行目: {error}") from error
    if not result:
        raise ValueError("報告表にデータ行がありません。")
    return result


@dataclass(frozen=True)
class PageNumbers:
    count: int
    leading: int = 0
    insert_before: tuple[int, ...] = ()
    # page indices taken out of the PDF (finish.py); insert_before then lists
    # only the blanks that stayed
    dropped: tuple[int, ...] = ()

    def _raw_pdf(self, index: int) -> int:
        return (index + 1 + self.leading + bisect_right(self.insert_before, index)
                - bisect_left(self.dropped, index))

    def _is_dropped(self, index: int) -> bool:
        if not self.dropped:
            return False
        pos = bisect_left(self.dropped, index)
        return pos < len(self.dropped) and self.dropped[pos] == index

    def to_pdf(self, index: int) -> int:
        if not 0 <= index < self.count:
            raise ValueError("本文頁の範囲外です。")
        if self._is_dropped(index):
            raise ValueError("この頁は出力から除いてあります。")
        return self._raw_pdf(index)

    def to_index(self, number: int) -> int:
        if self.dropped:
            # Find the largest index with _raw_pdf(index) <= number.
            # _raw_pdf is non-decreasing and strictly increases after every
            # kept index, so a kept index with value == number must be that max.
            lo, hi = 0, self.count
            while lo < hi:
                mid = (lo + hi) // 2
                if self._raw_pdf(mid) <= number:
                    lo = mid + 1
                else:
                    hi = mid
            index = lo - 1
            if index < 0 or self._is_dropped(index) or self._raw_pdf(index) != number:
                raise ValueError("本文の頁を指定してください。表紙や挿入された白紙は対象外です。")
            return index
        slot = number - 1 - self.leading
        inserted_slots = [index + offset for offset, index in enumerate(self.insert_before)]
        before = bisect_left(inserted_slots, slot)
        index = slot - before
        if not 0 <= index < self.count or self.to_pdf(index) != number:
            raise ValueError("本文の頁を指定してください。表紙や挿入された白紙は対象外です。")
        return index


def pdf_raster(path: Path, index: int, max_side: int = 1100) -> np.ndarray:
    import pypdfium2
    from .source import _PDFIUM_LOCK

    with _PDFIUM_LOCK:
        doc = pypdfium2.PdfDocument(path)
        page = None
        bitmap = None
        try:
            page = doc[index]
            bitmap = page.render(scale=max_side / max(page.get_size()), rev_byteorder=False)
            mode = bitmap.mode
            # Copy to an owned C-contiguous buffer before bitmap.close() frees native memory.
            raw = np.array(bitmap.to_numpy(), copy=True, order="C")
        finally:
            if bitmap is not None:
                bitmap.close()
            if page is not None:
                page.close()
            doc.close()

    if mode == "BGR":
        return raw
    if mode in ("BGRX", "BGRA"):
        return np.ascontiguousarray(raw[:, :, :3])
    if mode == "L" or raw.shape[2] == 1:
        return cv2.cvtColor(raw[:, :, 0], cv2.COLOR_GRAY2BGR)
    if mode == "RGB":
        return np.ascontiguousarray(raw[:, :, ::-1])
    if mode in ("RGBX", "RGBA"):
        return np.ascontiguousarray(raw[:, :, 2::-1])
    return np.ascontiguousarray(raw[:, :, :3])


def output_png(image, area=None) -> bytes:
    from .preview import _downscale

    image = _downscale(image)
    if area:
        h, w = image.shape[:2]
        x0, y0, x1, y1 = area.edges_mm
        cv2.rectangle(image, (round(x0 / area.width_mm * w), round(y0 / area.height_mm * h)),
                      (round(x1 / area.width_mm * w), round(y1 / area.height_mm * h)),
                      (194, 102, 24), 2)
    return cv2.imencode(".png", image)[1].tobytes()


class Archive:
    def __init__(self, store, library=None, ocr_dir=None, out_dir=None):
        self.store = store
        self.library = Path(library) if library else None
        self.ocr_dir = Path(ocr_dir) if ocr_dir else None
        self.out_dir = Path(out_dir or r"C:\tmp\hp_fixui\out")
        self.mapped_names = {}
        if self.library:
            mapping = self.library / "_HokusaiPress" / "対応表.csv"
            if mapping.is_file():
                with mapping.open(encoding="utf-8-sig", newline="") as source:
                    self.mapped_names = {row[0]: row[1] for row in csv.reader(source) if len(row) >= 2}
        self.ocr_files = {}
        if self.ocr_dir and self.ocr_dir.is_dir():
            self.ocr_files = {p.name: p for p in self.ocr_dir.glob("*.pdf")}
        self._numbers_lock = Lock()
        self._numbers_cache: OrderedDict[tuple[str, int], PageNumbers] = OrderedDict()
        self._numbers_maxsize = 512
        self._settings_lock = Lock()
        self._settings_cache: OrderedDict[str, RenderSettings] = OrderedDict()
        self._settings_inflight: dict[str, Lock] = {}
        self._settings_maxsize = 40
        self._orig_lock = Lock()
        self._orig_cache: OrderedDict[tuple[str, int, bool], np.ndarray] = OrderedDict()
        self._orig_maxsize = 6

    def filename(self, doc_id):
        return self.mapped_names.get(doc_id, Path(doc_id).stem + OCR_SUFFIX + ".pdf")

    def resolve(self, names, filename):
        key = unicodedata.normalize("NFKC", Path(filename).name).casefold().removesuffix(".pdf")
        matches = names.get(key, [])
        if len(matches) != 1:
            raise ValueError(f"書籍を一意に特定できません: {filename}")
        return matches[0]

    def numbers(self, doc_id, count):
        import pikepdf

        key = (doc_id, count)
        with self._numbers_lock:
            cached = self._numbers_cache.get(key)
            if cached is not None:
                self._numbers_cache.move_to_end(key)
                return cached
        path = self.ocr_files.get(self.filename(doc_id))
        if path is None:
            result = PageNumbers(count)
        else:
            with pikepdf.Pdf.open(path) as pdf:
                total = len(pdf.pages)
            meta = self.store.get_doc_meta(doc_id)
            drop = meta.get("drop") or {}
            inserted = tuple(sorted(set(meta.get("blank_insert_before", []))
                                    - set(drop.get("blanks_before", []))))
            dropped = tuple(sorted(drop.get("pages", [])))
            leading = total - count - len(inserted) + len(dropped)
            if leading < 0:
                raise ValueError(f"OCR済 PDFとDBの頁数が一致しません: {doc_id}")
            result = PageNumbers(count, leading, inserted, dropped)
        with self._numbers_lock:
            self._numbers_cache[key] = result
            self._numbers_cache.move_to_end(key)
            while len(self._numbers_cache) > self._numbers_maxsize:
                self._numbers_cache.popitem(last=False)
        return result

    def page(self, doc_id, number):
        count = self.store.page_count(doc_id)
        return self.store.get_page(doc_id, self.numbers(doc_id, count).to_index(number))

    def source_path(self, params):
        original = Path(params.source.path)
        return self.library / original.name if self.library else original

    def _load_raw(self, path: str, raw_page_index: int, exact_frame: bool, *, cache: bool = True):
        from .source import load_single

        key = (path, raw_page_index, exact_frame)
        if cache:
            with self._orig_lock:
                raw = self._orig_cache.get(key)
                if raw is not None:
                    self._orig_cache.move_to_end(key)
                    return raw
        raw = load_single(path, raw_page_index, exact_frame=exact_frame)[0]
        if cache:
            with self._orig_lock:
                self._orig_cache[key] = raw
                self._orig_cache.move_to_end(key)
                while len(self._orig_cache) > self._orig_maxsize:
                    self._orig_cache.popitem(last=False)
        return raw

    def original(self, params, *, cache: bool = True):
        from .source import orient

        exact = bool(params.output_stages and params.output_stages.corrected_input)
        raw = self._load_raw(str(self.source_path(params)), params.source.raw_page_index,
                             exact, cache=cache)
        return orient(raw, params.source)

    def settings(self, doc_id):
        with self._settings_lock:
            cached = self._settings_cache.get(doc_id)
            if cached is not None:
                self._settings_cache.move_to_end(doc_id)
                return cached
            key_lock = self._settings_inflight.get(doc_id)
            if key_lock is None:
                key_lock = Lock()
                self._settings_inflight[doc_id] = key_lock
        with key_lock:
            with self._settings_lock:
                cached = self._settings_cache.get(doc_id)
                if cached is not None:
                    self._settings_cache.move_to_end(doc_id)
                    return cached
            rows = self.store.list_pages(doc_id)
            # Sample evenly across the book to keep the page view responsive.
            sample = np.linspace(0, len(rows) - 1, min(16, len(rows)), dtype=int) if rows else ()

            def _grays():
                for i in sample:
                    img = self.original(rows[int(i)].params, cache=False)
                    yield cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

            valley, soft = document_ink_profile(_grays())
            result = RenderSettings(
                ink_valley=valley,
                soft_edge_ink=soft,
                highlighter_stroke_adjust=self.store.get_doc_meta(doc_id).get("highlighter_stroke_adjust", 0),
            )
            with self._settings_lock:
                self._settings_cache[doc_id] = result
                self._settings_cache.move_to_end(doc_id)
                while len(self._settings_cache) > self._settings_maxsize:
                    self._settings_cache.popitem(last=False)
                self._settings_inflight.pop(doc_id, None)
            return result

    def published(self, row, max_side=1100):
        path = self.ocr_files.get(self.filename(row.doc_id))
        if path:
            count = self.store.page_count(row.doc_id)
            return pdf_raster(path, self.numbers(row.doc_id, count).to_pdf(row.page_index) - 1, max_side)
        from .render import render_output_preview

        show = row.params.show_through
        other = self.store.get_page(row.doc_id, show.verso) if show is not None else None
        verso = self.original(other.params) if other is not None else None
        return render_output_preview(self.original(row.params), row.params,
                                     self.settings(row.doc_id), verso)

    def import_reports(self, body):
        names = {}
        counts = self.store.page_counts()
        for doc_id in counts:
            for name in {unicodedata.normalize("NFKC", alias).casefold().removesuffix(".pdf")
                         for alias in (doc_id, self.filename(doc_id))}:
                names.setdefault(name, []).append(doc_id)
        reports = []
        for filename, number, report in parse_reports(body):
            doc_id = self.resolve(names, filename)
            index = self.numbers(doc_id, counts[doc_id]).to_index(number)
            reports.append((doc_id, index, dict(report, pdf_page=number)))
        reports.sort(key=lambda item: item[:2])
        changes = []
        # Store multiple reports about a single page in order, without losing
        # the reports of different symptoms in the same import.
        for (doc_id, index), group in groupby(reports, key=lambda item: item[:2]):
            row = self.store.get_page(doc_id, index)
            for _, _, report in group:
                change = report_change(row, report)
                changes.append(change)
                row = replace(row, params=change[1], review_status=change[1].review_status.value)
        self.store.record_feedback(changes)
        return len(reports)

    def build_pages(self, doc_id, params, path):
        from .render import build_pdf

        source_path = str(self.source_path(params[0]))
        document = Document(source_path=source_path, pages=params, render=self.settings(doc_id))
        use_cache = len(params) <= self._orig_maxsize
        workers = min(4, len(params)) if len(params) > 1 else 1
        build_pdf(document, [self.original(p, cache=use_cache) for p in params], str(path), max_workers=workers)

    def rebuild(self, doc_id):
        """Replace changed page objects in the existing searchable PDF."""
        import pikepdf

        name = self.filename(doc_id)
        published = self.ocr_files.get(name)
        if published is None:
            raise ValueError("この本のOCR済 PDFが見つかりません。--ocr-dir を確認してください。")
        rows = self.store.list_pages(doc_id)
        saved = {entry["page_index"] for entry in self.store.feedback(doc_id)
                 if entry["field"] == "candidate"}
        changed = [row for row in rows if row.page_index in saved]
        if not changed:
            raise ValueError("この本には保存された修正がありません。")
        numbers = self.numbers(doc_id, len(rows))
        destination = self.out_dir / published.name
        if (destination.resolve().is_relative_to(self.ocr_dir.resolve())
                or (self.library and destination.resolve().is_relative_to(self.library.resolve()))):
            raise ValueError("出力先をOCR済の書庫と別にしてください。")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.out_dir) as temp:
            replaced_path = Path(temp) / "replaced.pdf"
            assembled = Path(temp) / "book.pdf"
            self.build_pages(doc_id, [row.params for row in changed], replaced_path)
            with pikepdf.Pdf.open(published) as base, pikepdf.Pdf.open(replaced_path) as fixed:
                for row, page in zip(changed, fixed.pages, strict=True):
                    # emplace retains the existing page's object identity, so
                    # bookmarks pointing at a replacement page still work.
                    original = base.pages[numbers.to_pdf(row.page_index) - 1]
                    base.pages.append(page)
                    original.emplace(base.pages[-1])
                    del base.pages[-1]
                base.save(assembled)
            assembled.replace(destination)
        return destination


def report_change(row, report):
    flags = list(dict.fromkeys([*row.params.flags, Flag.USER_REPORT]))
    params = replace(row.params, flags=flags, review_status=ReviewStatus.NEEDS_REVIEW)
    return row, params, "report", report, page_features(row.params)


def text_metrics(params):
    lines = [r for r in params.regions if r.kind == RegionKind.TEXT and len(r.ocr_text or "") >= 8]
    vertical = sum(r.box.height > r.box.width for r in lines) > len(lines) / 2
    lines = [r for r in lines if (r.box.height > r.box.width) == vertical]
    dpi = params.dpi or 300
    size = median(min(r.box.width, r.box.height) for r in lines) if lines else dpi * 3 / 25.4
    centers = sorted((r.box.x0 + r.box.x1 if vertical else r.box.y0 + r.box.y1) / 2 for r in lines)
    gaps = [b - a for a, b in zip(centers, centers[1:]) if size * .9 <= b - a <= size * 2.7]
    return size, median(gaps) if gaps else size * 1.6


def reported_shift(params, report):
    size, pitch = text_metrics(params)
    dx, dy = DIRECTIONS[report["direction"]]
    magnitude = report["amount"] * (pitch if report["unit"] == "行" else size)
    return -dx * magnitude, -dy * magnitude


@dataclass
class Candidate:
    id: str
    title: str
    reason: str
    params: object
    detail: dict


def recommendations(row, report, references, black_rate, original=None, figure_box=None):
    from .pipeline import compute_margin

    params = row.params
    kind = report["kind"]
    candidates = []

    def add(key, title, reason, detail=None, **updates):
        candidates.append(Candidate(key, title, reason, replace(params, **updates), detail or {}))

    def move(key, title, reason, dx, dy, **updates):
        sx, sy = params.review_shift or (0.0, 0.0)
        add(key, title, reason, {"dx": dx, "dy": dy},
            review_shift=(sx + dx, sy + dy), **updates)

    if kind == "shift":
        target = placement(params)
        axis = None
        expected = None
        if report.get("direction"):
            expected = reported_shift(params, report)
            axis = 0 if expected[0] else 1
        reference = []
        for i in range(2):
            match = consensus(target, references, i, minimum=2) if target else None
            reference.append(match[0] * target.source_px_per_mm if match and match[1] < 2.8
                             and (axis is None or axis == i) else 0.0)
        if any(abs(v) >= 2 for v in reference):
            move("align", "同じ側の頁の版面に揃える",
                 f"近傍の版面枠から横 {reference[0]:+.0f}、縦 {reference[1]:+.0f} px の補正を推定。",
                 *reference)
        if expected:
            move("reported", "報告された量だけ動かす",
                 f"本文の文字幅・行送りから横 {expected[0]:+.0f}、縦 {expected[1]:+.0f} px に換算。",
                 *expected)
            if len(candidates) >= 2:
                ratio = reference[axis] / expected[axis]
                if not .55 <= ratio <= 1.75:
                    candidates.reverse()

    if kind in ("shift", "clipped", "other") and original is not None and params.margin:
        stages = params.output_stages or OutputStages()
        _, detected = compute_margin(original, params.deskew, params.regions, params.dpi,
                                     remove_shadows=stages.remove_shadows)
        margin = replace(params.margin, content=detected.content, glyph_box=detected.glyph_box,
                         confidence=detected.confidence, fill=False)
        shift_x = shift_y = 0.0
        if params.margin.crop and detected.content:
            crop = params.margin.crop
            # Recenter only the reported axis. Preserve page format and the
            # other axis, which often carries the book's folio alignment.
            if kind == "shift":
                if axis in (None, 0):
                    shift_x = (crop.x0 + crop.x1 - detected.content.x0 - detected.content.x1) / 2
                if axis in (None, 1):
                    shift_y = (crop.y0 + crop.y1 - detected.content.y0 - detected.content.y1) / 2
        move("margin", "余白を再判定", "原本の内容枠を検出し直し、頁サイズを保ちます。",
             shift_x, shift_y, margin=margin)

    if kind in ("binarize", "other"):
        stages = replace(params.output_stages or OutputStages(), binarize=True)
        bilevel_stages = replace(stages, restore_tone=False)
        margin = replace(params.margin, tinted=False) if params.margin else None
        reason = f"現行出力の黒画素率は約 {black_rate:.1%}。局所的な紙色の差を補正します。"
        add("local", "局所背景を正規化して二値化", reason,
            page_kind=PageKind.BW, review_binarize="local", output_stages=bilevel_stages,
            margin=margin)
        add("gray", "頁全体をグレーにする", "階調を残して原本の薄い筆画を保持します。",
            page_kind=PageKind.GRAY, review_binarize=None, output_stages=stages)
        thresholds = [("lighter", "明るめ", "黒いにじみを減らします。"),
                      ("darker", "暗め", "薄い筆画を拾います。")]
        if black_rate < .035:
            thresholds.reverse()
        for key, label, reason in thresholds:
            add(key, f"閾値を{label}に調整", reason,
                page_kind=PageKind.BW, review_binarize=key, output_stages=bilevel_stages,
                margin=margin)
    if kind in ("crush", "washout") or figure_box:
        stages = replace(params.output_stages or OutputStages(), tone_overlays=True, binarize=True)
        figures = [r for r in params.regions if r.kind == RegionKind.FIGURE]
        if figures:
            photos = [replace(r, kind=RegionKind.PHOTO, source="manual") if r in figures else r
                      for r in params.regions]
            add("photo", "図版を写真として出力", "検出した図版の明暗を階調で残します。",
                {"boxes": [asdict(r.box) for r in figures]}, regions=photos,
                page_kind=PageKind.BW, output_stages=stages)
        if figure_box:
            # Remove solid-fill classification wherever a selected photo
            # intersects it, retaining any OCR associated with the old box.
            regions = []
            for r in params.regions:
                overlaps = (min(r.box.x1, figure_box.x1) > max(r.box.x0, figure_box.x0)
                            and min(r.box.y1, figure_box.y1) > max(r.box.y0, figure_box.y0))
                if r.kind == RegionKind.FIGURE and overlaps:
                    if r.ocr_text:
                        regions.append(replace(r, kind=RegionKind.TEXT))
                else:
                    regions.append(r)
            regions.append(Region(kind=RegionKind.PHOTO, box=figure_box, source="manual"))
            add("photo-box", "指定した図版領域を写真として出力", "指定した範囲の明暗を階調で残します。",
                {"boxes": [asdict(figure_box)]}, regions=regions,
                page_kind=PageKind.BW, output_stages=stages)
        if kind in ("crush", "washout"):
            add("gray", "頁全体をグレーにする", "図版と本文を含む頁全体の明暗を階調で保持します。",
                page_kind=PageKind.GRAY, output_stages=stages)
    return candidates


def latest_issue(entries, row):
    reports = [json.loads(entry["new_value"]) for entry in entries if entry["field"] == "report"]
    if reports:
        return reports[-1]
    if Flag.OUTPUT_POSITION in row.params.flags:
        return {"kind": "shift", "note": "同じ側の頁から版面位置がずれています。"}
    return {"kind": "other", "note": ""}


def export_feedback(store, stream):
    fields = ["id", "doc_id", "page_index", "decided_by", "field", "old_value",
              "new_value", "features", "created_at"]
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    writer.writerows(store.feedback())

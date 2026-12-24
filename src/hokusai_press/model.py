"""Parameter-driven document model — the backbone of HokusaiPress.

Design principle (inherited from ScanTailor): the original scan is never
destructively rewritten. Every processing stage records *parameters*
(angles, boxes, region classes, decisions) here as metadata; only the final
renderer reads the original image and produces output pixels, in a single
resampling pass. A human/AI correction in the review UI is an edit to these
parameters, never a re-edit of an image — so any page can be regenerated
from scratch at any time, losslessly.

All geometric coordinates are in ORIGINAL-image pixel space unless a field
says otherwise. The 300 dpi raster used for OCR is a work artifact; OCR
boxes are mapped back here via SourceRef.ocr_scale.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional


class PageKind(str, Enum):
    """How the image layer of a page should be encoded in the final PDF."""

    AUTO = "auto"      # decide from content regions at render time
    BW = "bw"          # bilevel everywhere (G4 / JBIG2)
    GRAY = "gray"      # grayscale JPEG
    COLOR = "color"    # color JPEG
    MRC = "mrc"        # mixed: bilevel text layer + image layer for figures


class RegionKind(str, Enum):
    TEXT = "text"        # characters / ruled lines -> bilevel
    FIGURE = "figure"    # line art / diagram -> bilevel-friendly, may stay gray
    PHOTO = "photo"      # halftone / continuous tone -> gray or color


class ReviewStatus(str, Enum):
    AUTO = "auto"                # passed batch, not flagged
    NEEDS_REVIEW = "needs_review"  # flagged, awaiting human/AI
    APPROVED = "approved"        # reviewer accepted the auto result
    CORRECTED = "corrected"      # reviewer overrode parameters


class DecidedBy(str, Enum):
    AUTO = "auto"
    HUMAN = "human"
    AI = "ai"


# Flag reasons that send a page to the review queue. Keep these stable; they
# are logged and later feed the decision-learning model.
class Flag(str, Enum):
    USER_REPORT = "user_report"
    OUTPUT_POSITION = "output_position_outlier"
    DESKEW_LOW_CONF = "deskew_low_confidence"
    MARGIN_NOT_FOUND = "margin_not_found"
    MARGIN_INCONSISTENT = "margin_inconsistent_with_neighbors"
    KIND_BORDERLINE = "page_kind_borderline"
    OCR_LOW_COVERAGE = "ocr_low_coverage"
    OCR_DROPOUT_RETRY = "ocr_dropout_retry_fired"
    DETECTION_DENSITY = "detection_density_anomaly"
    NO_TEXT = "no_text_detected"
    OCR_FAILED = "ocr_failed_on_page"            # recognition error on one page
    NOMBRE_UNREADABLE = "nombre_unreadable"      # no readable page number found
    PAGE_NUMBER_GAP = "page_number_gap"          # sequence break (possible miss)
    PAGE_REORIENTED = "page_reoriented_to_match_book"  # forced portrait<->landscape
    CONTENT_SCALED_DOWN = "content_scaled_down_to_match_book"  # outlier-large page
    SCANNER_STREAK = "scanner_streak"            # dust line the length of the scan


@dataclass
class SourceRef:
    """Where a page's original pixels come from."""

    path: str                       # source file (PDF or image)
    page_index: int = 0             # 0-based logical page / store key
    embedded_image_id: Optional[str] = None  # pikepdf XObject key, if extracted
    ocr_scale: float = 1.0          # original_px = ocr_px / ocr_scale
    # How the raw page image becomes the page the rest of the pipeline sees
    # (source.orient): first crop to `paper` [x0, y0, x1, y1] in raw pixels --
    # the sheet without the scanner bed around it, for a scan whose page size
    # detection failed (e.g. a black chapter page) -- then turn it clockwise
    # by `rotate` degrees (0/90/180/270), for a page stored sideways.
    paper: Optional[list] = None
    rotate: int = 0
    source_page_index: Optional[int] = None
    spread_side: Optional[str] = None
    # Scanner streaks painted out of the raw page before `paper` and `rotate`
    # (streak.paint_out): [[position as a fraction of the raw width, width
    # in raw px], ...], vertical lines along the scanner's feed.
    streaks: Optional[list] = None

    @property
    def raw_page_index(self) -> int:
        return self.page_index if self.source_page_index is None else self.source_page_index


@dataclass
class Deskew:
    angle_deg: float = 0.0          # positive = clockwise (ScanTailor convention)
    confidence: float = 0.0         # >= GOOD_CONFIDENCE means trustworthy


@dataclass
class Box:
    """Axis-aligned box in original-image pixels."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class Margin:
    """Content box plus the per-side output margin to normalize against."""

    content: Box
    confidence: float = 0.0
    # nombre (page-number) anchor used to align margins across pages, if found
    nombre_box: Optional[Box] = None
    # provenance of nombre_box: "folio" (guided / folio_digit.onnx), "ocr",
    # "geom" (shape-only _detect_nombre), "manual" (review UI), or None (legacy)
    nombre_source: Optional[str] = None
    # normalized output crop (deskewed coords), set by margin normalization so
    # every page in a parity group renders to the same size with the body in a
    # consistent position. Already includes the output margin. When present the
    # renderer crops to this instead of content+margin.
    crop: Optional[Box] = None
    # original (deskewed) page size in pixels, so normalize_margins can place
    # a real-but-small content box (e.g. a single part-title line) at its own
    # proportional position on the uniform-size page instead of dead-centering
    # it -- a deliberately off-center layout shouldn't be dragged to the
    # middle just because there's no nombre to anchor on.
    page_w: Optional[float] = None
    page_h: Optional[float] = None
    # Document-wide UNIFORM output size, in this page's own original-pixel
    # space (same space as `crop`). `crop` is allowed to be LARGER than this
    # for an outlier page (so its real content is never clipped -- see
    # normalize_margins' crop_size), but the final rendered page size must
    # still be exactly this value for every page in the book (page-format
    # uniformity is non-negotiable; a fold-out is the only real exception,
    # and even that should be an explicit, flagged decision -- not a silently
    # bigger page). compose_transform shrinks (never crops) an oversized
    # page's content down to fit this target instead of letting it inflate
    # the output canvas.
    target_w: Optional[float] = None
    target_h: Optional[float] = None
    # the sheet itself is the page (a black chapter-title page, a cover):
    # `crop` is a window of it with the target's aspect, rendered to fill the
    # target exactly (scaled up or down a little) instead of shrunk with white
    # bands around it.
    fill: bool = False
    # Bounds of locally dark, character-sized components in deskewed pixels.
    glyph_box: Optional[Box] = None
    # Edge/corner folio box detected as fallback when normal folio search missed it.
    edge_folio_box: Optional[Box] = None
    # Fraction of gray pixels in [100, 245] (screened/solid tint background).
    bg_tint_frac: float = 0.0
    # True when the whole sheet has a uniform tinted/halftone/solid background.
    tinted: bool = False
    # True when the folio digits sit inside a surrounding frame, badge, or halftone box.
    nombre_in_frame: bool = False


@dataclass
class Region:
    kind: RegionKind
    box: Box
    source: str = "dbnet"           # dbnet | rtdetr | residual | manual
    ocr_text: Optional[str] = None
    ocr_conf: Optional[float] = None
    # For PHOTO regions only: force the overlay's color treatment. None = auto
    # (decide gray vs color from the crop's chroma). This is how a grayscale
    # picture inside an otherwise bilevel ("bw") page is handled — the page
    # stays bw and just this region renders as a gray JPEG overlay.
    tone: Optional[str] = None       # None (auto) | "gray" | "color"
    layout_label: Optional[str] = None  # canonical layout hint from DEIM/OOP


@dataclass(frozen=True)
class OutputStages:
    """Render choices saved with a page so a partial run can be rebuilt."""

    normalize_margins: bool = True
    remove_shadows: bool = True
    binarize: bool = True
    restore_tone: bool = True
    tone_overlays: bool = True
    despeckle: bool = True
    text_layer: bool = True
    corrected_input: bool = False
    keep_text_layer: bool = False
    insert_blanks: bool = True
    remove_highlighter: bool = True
    remove_show_through: bool = True


@dataclass(frozen=True)
class ShowThrough:
    """The verso ghost to remove (show_through.py): which scan neighbour is the
    other side of the leaf, how its mirror registers to this page (rotation about
    the page centre, then a shift in this page's original pixels), and the
    per-channel (B, G, R) fraction of its ink that shows through."""

    verso: int                      # SourceRef.page_index of the other side
    angle_deg: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    k: tuple = (0.0, 0.0, 0.0)
    response: float = 0.0           # registration strength (phase correlation)


@dataclass
class PageParams:
    source: SourceRef
    dpi: Optional[float] = None     # original image dpi if known
    deskew: Deskew = field(default_factory=Deskew)
    margin: Optional[Margin] = None
    regions: list[Region] = field(default_factory=list)
    page_kind: PageKind = PageKind.AUTO
    flags: list[Flag] = field(default_factory=list)
    review_status: ReviewStatus = ReviewStatus.AUTO
    decided_by: Optional[DecidedBy] = None
    # page number read from the nombre region (OCR), and its parsed integer
    nombre_text: Optional[str] = None
    page_number: Optional[int] = None
    # OCR found no content and the page has no real ink -> render as blank white
    # (rejects show-through). Only set when OCR ran, so it never erases text.
    blank: bool = False
    page_number_source: Optional[str] = None
    output_stages: Optional[OutputStages] = None
    highlighter_stroke_adjust: Optional[float] = None
    review_shift: Optional[tuple[float, float]] = None  # deskewed source pixels
    review_binarize: Optional[str] = None
    # Physical (one-based) minus printed page number, on CTC-verified pages.
    folio_sequence_shift: Optional[int] = None
    # Diagnostic summary of placement / anchor_mode selection for pixel verification.
    placement_debug: Optional[dict] = None
    show_through: Optional[ShowThrough] = None

    def needs_review(self) -> bool:
        return self.review_status == ReviewStatus.NEEDS_REVIEW

    def reading_text(self) -> str:
        return "".join(r.ocr_text or "" for r in self.regions if r.ocr_text)


@dataclass
class RenderSettings:
    """Global, applied once at render time from the original image."""

    target_dpi: int = 600           # output resolution for the final image layer
    output_margin_mm: float = 5.0   # normalized margin added around content
    bilevel_codec: str = "g4"       # g4 | jbig2
    jpeg_quality: int = 85
    despeckle: bool = True          # applied to the bilevel layer only
    # Tint (halftone-background) overlays: k4-posterized Multiply layers that
    # preserve a gray screened background behind text. Disabled for now by
    # user direction (2026-06-21): defer tuning until deskew/margin/shadow are
    # settled. While off, a tint background simply goes through the bilevel
    # base layer (light screens threshold to white). The k4 code path is kept
    # and unit-tested directly; only its automatic per-page extraction is
    # gated here. Re-enable by setting this True.
    tint_overlay: bool = False
    # Document-level binding/ADF shadow bands, detected once across all pages
    # (margin.detect_shadow_bands) and re-applied at render. Each entry is
    # (axis, lo_frac, hi_frac); axis 0 = a vertical band at x in [lo,hi]*W.
    shadow_bands: list = field(default_factory=list)
    # Document-level binarization valley (median per-page Otsu). When set, the
    # output binarization uses it so a show-through page falls back to the
    # book's stable valley instead of a fixed floor (2-pass binarization).
    ink_valley: "int | None" = None
    # Book-level soft-edged ink (geometry.margin.document_ink_profile): cut the
    # folio boxes of the bilevel layer at half the ink-to-paper contrast.
    soft_edge_ink: bool = False
    # "normalize" (default): crop to the content, normalize margins to a
    # uniform book size, whiten the margin and edge shadows.
    # "none": keep the whole scanned page -- deskew and binarization only; no
    # crop, no margin fill, no shadow removal. For books where the margin
    # processing is not trusted yet; switchable later by `rebuild` because
    # every page's parameters are stored.
    margin_mode: str = "normalize"
    highlighter_stroke_auto: bool = True
    highlighter_stroke_adjust: float = 0.0
    # FIGURE regions: "auto" keeps a figure's gray levels when binarizing would
    # lose them (figure_tone.py), "tone" keeps every figure like a photo,
    # "bilevel" binarizes every figure.
    figure_tone: str = "auto"
    # How the stroke edges of a page drawn well above its scan resolution are
    # restored before the cut (render.upscale_restore): "sharpen" (default),
    # "deblur" for old letterpress scanned soft (counters fill, strokes
    # merge under any cut), or "esrgan" to enlarge such a book by 2x
    # super-resolution instead (superres.py).
    ink_restore: str = "sharpen"


@dataclass
class Document:
    source_path: str
    pages: list[PageParams] = field(default_factory=list)
    render: RenderSettings = field(default_factory=RenderSettings)
    # 0-based page_index values before which a blank page is inserted on render
    # (for duplex spread alignment when a front-matter blank was skipped).
    blank_insert_before: list[int] = field(default_factory=list)
    # Pages taken out of the built PDF (finish.py): page_index values of
    # scanned pages, and page_index values whose inserted blank is taken out.
    drop_pages: list[int] = field(default_factory=list)
    drop_blanks_before: list[int] = field(default_factory=list)

    # --- serialization: the whole document state is a single JSON blob ---
    def to_json(self) -> str:
        return json.dumps(asdict(self, dict_factory=_model_fields), ensure_ascii=False,
                          indent=2, default=_enc)

    @staticmethod
    def from_json(text: str) -> "Document":
        return _decode_document(json.loads(text))


def _model_fields(fields):
    """Keep the serialized payload of an unsplit page backward-compatible."""
    return {key: value for key, value in fields
            if value is not None or key not in (
                "source_page_index", "spread_side", "streaks", "review_shift", "review_binarize",
                "folio_sequence_shift", "placement_debug", "show_through")}


def _enc(obj):
    if isinstance(obj, Enum):
        return obj.value
    # numpy scalars (from OpenCV stats) -> native python numbers
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"not serializable: {type(obj)}")


# --- explicit decoders (dataclasses + enums are not auto-rehydrated) ---
def _box(d) -> Optional[Box]:
    return None if d is None else Box(**d)


def _decode_region(d) -> Region:
    return Region(
        kind=RegionKind(d["kind"]),
        box=_box(d["box"]),
        source=d.get("source", "dbnet"),
        ocr_text=d.get("ocr_text"),
        ocr_conf=d.get("ocr_conf"),
        tone=d.get("tone"),
        layout_label=d.get("layout_label"),
    )


def _decode_page(d) -> PageParams:
    margin = d.get("margin")
    src = dict(d["source"])
    if "rotate" not in src and "page_reoriented_to_match_book" in d.get("flags", []):
        src["rotate"] = 90          # params stored before SourceRef.rotate existed
    return PageParams(
        source=SourceRef(**src),
        dpi=d.get("dpi"),
        deskew=Deskew(**d.get("deskew", {})),
        margin=None
        if margin is None
        else Margin(
            content=_box(margin["content"]),
            confidence=margin.get("confidence", 0.0),
            nombre_box=_box(margin.get("nombre_box")),
            glyph_box=_box(margin.get("glyph_box")),
            edge_folio_box=_box(margin.get("edge_folio_box")),
            nombre_source=margin.get("nombre_source"),
            crop=_box(margin.get("crop")),
            page_w=margin.get("page_w"),
            page_h=margin.get("page_h"),
            target_w=margin.get("target_w"),
            target_h=margin.get("target_h"),
            fill=margin.get("fill", False),
            bg_tint_frac=float(margin.get("bg_tint_frac", 0.0) or 0.0),
            tinted=bool(margin.get("tinted", False)),
            nombre_in_frame=bool(margin.get("nombre_in_frame", False)),
        ),
        regions=[_decode_region(r) for r in d.get("regions", [])],
        page_kind=PageKind(d.get("page_kind", "auto")),
        flags=[Flag(f) for f in d.get("flags", [])],
        review_status=ReviewStatus(d.get("review_status", "auto")),
        decided_by=None if d.get("decided_by") is None else DecidedBy(d["decided_by"]),
        nombre_text=d.get("nombre_text"),
        page_number=d.get("page_number"),
        page_number_source=d.get("page_number_source", (margin or {}).get("nombre_source")
                                 if d.get("page_number") is not None else None),
        blank=d.get("blank", False),
        output_stages=OutputStages(**d["output_stages"]) if d.get("output_stages") else None,
        highlighter_stroke_adjust=d.get("highlighter_stroke_adjust"),
        review_shift=tuple(d["review_shift"]) if d.get("review_shift") else None,
        review_binarize=d.get("review_binarize"),
        folio_sequence_shift=d.get("folio_sequence_shift"),
        placement_debug=d.get("placement_debug"),
        show_through=(ShowThrough(**{**d["show_through"], "k": tuple(d["show_through"]["k"])})
                      if d.get("show_through") else None),
    )


def _decode_document(d) -> Document:
    return Document(
        source_path=d["source_path"],
        pages=[_decode_page(p) for p in d.get("pages", [])],
        render=RenderSettings(**d.get("render", {})),
        blank_insert_before=list(d.get("blank_insert_before", [])),
        drop_pages=list(d.get("drop_pages", [])),
        drop_blanks_before=list(d.get("drop_blanks_before", [])),
    )


def same_path(a: str, b: str) -> bool:
    """Return True if *a* and *b* resolve to the same filesystem path."""
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def refuse_overwrite(source_path: str | None, output_path: str) -> None:
    """Raise ValueError if *output_path* resolves to the same file as *source_path*."""
    if source_path and same_path(source_path, output_path):
        raise ValueError(
            f"refusing to overwrite source '{source_path}' with output '{output_path}'; "
            "use --suffix or a different output folder"
        )


def ensure_parent_dir(path: str) -> str:
    """Create the parent directory of *path* if it does not exist; return *path*."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path

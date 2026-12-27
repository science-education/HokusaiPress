"""Final rendering — the only stage that produces output pixels.

Principle (non-destructive, single resampling): deskew rotation, crop to the
normalized margin box, and rescale to the target dpi are composed into ONE
affine transform and applied to the ORIGINAL image in a single warp. Applying
them as separate steps would interpolate the image two or three times and
soften it; composing them means the original is sampled exactly once.

Coordinate convention: margin boxes and content regions are stored in the
deskewed-original frame (analysis already deskews the work raster). The
crop+scale half of the transform maps those boxes analytically into output
space, while the full composed transform (deskew + crop + scale) warps the
original image in one pass.

Image-layer encoding and the invisible searchable-text layer are delegated to
the validated hybrid-ocr pdf_export builder (CCITT G4 / JBIG2 / JPEG +
reading-order text). True multi-stream MRC (separate bilevel + photo layers
within one page) is the next step; v0 chooses the best per-page encoding,
which already gives small, searchable, clean output.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import cv2

from .geometry.margin import SHADED_PAPER_MAX_FRAC, SOLID_INK_MAX, shaded_paper
from .highlighter import remove_highlighter_two_stage
from .model import (
    Box,
    Document,
    OutputStages,
    PageKind,
    PageParams,
    RegionKind,
    RenderSettings,
    refuse_overwrite,
)


# The folio box hugs the digits; the soft edge of the outer strokes lies just outside.
FOLIO_RESTORE_PAD_MM = 0.25


def _crop_scale_transform(
    original_shape: tuple[int, int],
    params: PageParams,
    settings: RenderSettings,
) -> tuple[np.ndarray, tuple[int, int], float]:
    """Return (A 3x3 float64, output_size (w,h), scale) for deskewed -> output."""
    h, w = original_shape[:2]
    stages = params.output_stages or OutputStages()
    if stages.corrected_input and params.source.path.lower().endswith(".pdf"):
        transform = np.eye(3)
        if params.review_shift:
            transform[:2, 2] = params.review_shift
        return transform, (w, h), 1.0
    dpi = params.dpi or settings.target_dpi
    # crop box in deskewed frame. Prefer the normalized crop (uniform size,
    # nombre-anchored) when margin normalization has run; otherwise fall back
    # to the raw content box padded by the output margin.
    target_w = target_h = None
    if settings.margin_mode == "none" or not stages.normalize_margins:
        cx0, cy0, crop_w, crop_h = 0, 0, w, h
    elif params.margin and params.margin.crop:
        crop = params.margin.crop
        cx0, cy0, crop_w, crop_h = crop.x0, crop.y0, crop.width, crop.height
        target_w, target_h = params.margin.target_w, params.margin.target_h
    elif params.margin and params.margin.content:
        c = params.margin.content
        margin_px = settings.output_margin_mm / 25.4 * dpi
        cx0, cy0 = c.x0 - margin_px, c.y0 - margin_px
        crop_w, crop_h = c.width + 2 * margin_px, c.height + 2 * margin_px
    else:
        cx0, cy0, crop_w, crop_h = 0, 0, w, h

    # A verified folio can sit outside the Pass 1 crop even if tiny marks
    # were filtered out of content and Pass 2b skipped this page. Extend the
    # sampled area before scaling so neither the folio nor visible body clips.
    if params.folio_sequence_shift is not None and params.margin and params.margin.nombre_box:
        nb = params.margin.nombre_box
        right, bottom = max(cx0 + crop_w, nb.x1), max(cy0 + crop_h, nb.y1)
        cx0, cy0 = min(cx0, nb.x0), min(cy0, nb.y0)
        crop_w, crop_h = right - cx0, bottom - cy0

    base_scale = settings.target_dpi / dpi if dpi else 1.0
    # Page-format uniformity is non-negotiable: every page in the book must
    # render at the SAME output size (target_w/target_h, set by
    # normalize_margins). crop_w/crop_h CAN be larger than that for an
    # outlier page (its own real content didn't fit the uniform size, so
    # crop_size() floored the SOURCE region at its own content rather than
    # clip it -- see margin.py). Shrink (never enlarge) the scale so that
    # larger source region still maps into the fixed target_w x target_h
    # canvas, and center the result there (extra space lands evenly on
    # both sides, not all on one edge).
    extra_x = extra_y = 0.0
    if target_w and target_h:
        shrink = min(target_w / crop_w, target_h / crop_h)
        if not (params.margin and params.margin.fill):
            shrink = min(1.0, shrink)
        scale = base_scale * shrink
        out_w, out_h = max(1, round(target_w * base_scale)), max(1, round(target_h * base_scale))
        extra_x = (out_w - crop_w * scale) / 2.0
        extra_y = (out_h - crop_h * scale) / 2.0
    else:
        scale = base_scale
        out_w, out_h = max(1, round(crop_w * scale)), max(1, round(crop_h * scale))

    # scale + translate so (cx0,cy0) -> (extra_x,extra_y) and upscale to target dpi
    A = np.array([[scale, 0, -scale * cx0 + extra_x],
                  [0, scale, -scale * cy0 + extra_y],
                  [0, 0, 1]], dtype=np.float64)
    if params.review_shift:
        A[:2, 2] += np.asarray(params.review_shift) * scale
    out_size = (out_w, out_h)
    return A, out_size, scale


def compose_box_transform(
    original_shape: tuple[int, int],
    params: PageParams,
    settings: RenderSettings,
) -> tuple[np.ndarray, tuple[int, int], float]:
    """Return (A 2x3, output_size (w,h), scale).

    A maps deskewed-original pixels (the frame of stored margin boxes and
    content regions) directly to final output pixels (crop + scale only).
    """
    A, out_size, scale = _crop_scale_transform(original_shape, params, settings)
    return A[:2, :].astype(np.float32), out_size, scale


def compose_transform(
    original_shape: tuple[int, int],
    params: PageParams,
    settings: RenderSettings,
) -> tuple[np.ndarray, tuple[int, int], float]:
    """Return (M 2x3, output_size (w,h), scale).

    M maps original-image pixels directly to final output pixels.
    """
    h, w = original_shape[:2]
    angle = params.deskew.angle_deg
    # rotation about the original center (maps original -> deskewed frame)
    R = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    R_h = np.vstack([R, [0, 0, 1]])
    A, out_size, scale = _crop_scale_transform(original_shape, params, settings)
    M = (A @ R_h)[:2, :]
    return M.astype(np.float32), out_size, scale


def _map_box(box: Box, M: np.ndarray) -> Box:
    # All FOUR corners, not just the two diagonal ones: M can carry a deskew
    # rotation, under which a rotated rectangle's true bounding box is not
    # simply "transform the top-left and bottom-right corners" -- a corner
    # far from the rotation center (e.g. a text line near the very top of a
    # tall page) shifts sideways by several px more than the box's nominal
    # opposite corner does. Mapping only 2 corners under-covered exactly that
    # far corner, and the margin-fill step then whitened part of real text
    # past the (wrongly short) computed edge -- seen on real corpus data
    # (img20260427_0001 p11: deskew -0.4 deg clipped the right side of
    # characters in a text line near the page top, far from the rotation
    # center, while center-ish lines were unaffected).
    pts = np.array([
        [box.x0, box.y0, 1], [box.x1, box.y0, 1],
        [box.x0, box.y1, 1], [box.x1, box.y1, 1],
    ], dtype=np.float64).T
    out = M @ pts
    return Box(float(out[0].min()), float(out[1].min()),
               float(out[0].max()), float(out[1].max()))


def _expand_fill_box_to_connected_ink(
    image_bgr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[int, int, int, int]:
    """Keep whole ink components that cross a detected content boundary.

    OCR/content boxes are intentionally tight and can end a few pixels inside
    an antialiased glyph.  Using such a box directly as a destructive white-fill
    boundary slices the outside edge off that glyph.  Components which have any
    ink inside the box are real content, so grow the box to their full extent.
    An isolated running head also counts as content when its glyphs form a row.
    Disconnected scanner shadows and isolated specks remain outside.
    """
    from .geometry.margin import marginal_text_lines

    h, w = image_bgr.shape[:2]
    if x0 >= x1 or y0 >= y1:
        return x0, y0, x1, y1

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    ink = (gray < 200).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if count <= 1:
        return x0, y0, x1, y1

    inside_labels = np.unique(labels[y0:y1, x0:x1])
    inside_labels = inside_labels[inside_labels != 0]
    if inside_labels.size == 0:
        return x0, y0, x1, y1

    selected = stats[inside_labels]
    left = int(selected[:, cv2.CC_STAT_LEFT].min())
    top = int(selected[:, cv2.CC_STAT_TOP].min())
    right = int((selected[:, cv2.CC_STAT_LEFT] + selected[:, cv2.CC_STAT_WIDTH]).max())
    bottom = int((selected[:, cv2.CC_STAT_TOP] + selected[:, cv2.CC_STAT_HEIGHT]).max())
    for line in marginal_text_lines(stats, w, h, Box(x0, y0, x1, y1)):
        left, top = min(left, line.x0), min(top, line.y0)
        right, bottom = max(right, line.x1), max(bottom, line.y1)

    # One extra pixel protects the lighter antialias fringe around the dark
    # connected core without materially enlarging the retained margin.
    return (
        max(0, min(x0, left - 1)),
        max(0, min(y0, top - 1)),
        min(w, max(x1, right + 1)),
        min(h, max(y1, bottom + 1)),
    )


def _warp_page(img: np.ndarray, M: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    """Warp the page by M into out_size without aliasing.

    warpAffine has no area mode: INTER_AREA silently means bilinear, which on a
    reduction (300 dpi scan -> 150 dpi output) samples every other source line
    and drops thin strokes -- how many depends on the sub-pixel phase of the
    crop, so a 1/3 px crop change could halve a page's ink. Warp at (an integer
    multiple of) the output size instead, where the sub-pixel shift is tiny,
    then reduce by area averaging.
    """
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if scale >= 0.95:
        return cv2.warpAffine(img, M, out_size, flags=cv2.INTER_LINEAR,
                              borderValue=(255, 255, 255))
    k = max(1, int(round(1.0 / scale)))
    if k <= 1:
        return cv2.warpAffine(img, M, out_size, flags=cv2.INTER_LINEAR,
                              borderValue=(255, 255, 255))
    ow, oh = out_size
    # big pixel f covers output pixel o = floor(f / k): f = k*o + (k-1)/2 at centres
    T = np.array([[k, 0.0, (k - 1) / 2], [0.0, k, (k - 1) / 2], [0.0, 0.0, 1.0]])
    Mb = (T @ np.vstack([M, [0.0, 0.0, 1.0]]))[:2]
    big = cv2.warpAffine(img, Mb, (ow * k, oh * k), flags=cv2.INTER_LINEAR,
                         borderValue=(255, 255, 255))
    return cv2.resize(big, out_size, interpolation=cv2.INTER_AREA)


def _superres_page(params: PageParams, settings: RenderSettings, stages, tinted: bool) -> bool:
    """A book set to ink_restore "esrgan" enlarges its bilevel pages drawn
    well above their scan resolution by super-resolution (superres.py)."""
    if getattr(settings, "ink_restore", "sharpen") != "esrgan":
        return False
    if tinted or not stages.binarize or params.page_kind in (PageKind.GRAY, PageKind.COLOR):
        return False
    dpi = params.dpi
    target = _page_render_settings(params, settings).target_dpi
    return bool(dpi and target and target / dpi >= UPSCALE_RESTORE_MIN)


def _warp_superres(clean: np.ndarray, M: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    """_warp_page from a 2x super-resolved copy of the part of the page the
    output shows (the margins outside it are never drawn)."""
    from .superres import upscale2x

    h, w = clean.shape[:2]
    ow, oh = out_size
    A = np.vstack([M, [0.0, 0.0, 1.0]])
    inv = np.linalg.inv(A)
    corners = inv @ np.array([[0, ow, 0, ow], [0, 0, oh, oh], [1, 1, 1, 1]], dtype=np.float64)
    pad = 8
    x0 = int(max(0, np.floor(corners[0].min()) - pad))
    y0 = int(max(0, np.floor(corners[1].min()) - pad))
    x1 = int(min(w, np.ceil(corners[0].max()) + pad))
    y1 = int(min(h, np.ceil(corners[1].max()) + pad))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return _warp_page(clean, M, out_size)
    crop = clean[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    big = upscale2x(np.ascontiguousarray(gray))
    # super-resolved pixel X (centre) lies at crop pixel X/2 - 1/4
    S = np.array([[0.5, 0.0, x0 - 0.25], [0.0, 0.5, y0 - 0.25], [0.0, 0.0, 1.0]])
    M2 = (A @ S)[:2]
    out = _warp_page(big, M2, out_size)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if clean.ndim == 3 else out


def render_page_image(
    original_bgr: np.ndarray,
    params: PageParams,
    settings: RenderSettings,
    verso_bgr: "np.ndarray | None" = None,
) -> tuple[np.ndarray, list[dict], str, list[tuple]]:
    """Return (output_bgr, text_lines, page_mode, photo_boxes_px).

    output_bgr is the single-pass warped page. text_lines and photo_boxes are
    in OUTPUT pixels, ready for the searchable text overlay and MRC layering.
    Each photo box is a 5-tuple (x0, y0, x1, y1, tone) where tone is None
    (auto gray/color), "gray", or "color" — the per-region override that lets a
    grayscale picture live inside an otherwise bilevel page.

    verso_bgr is the original of the leaf's other side named by
    params.show_through; when given, its ghost is removed first.
    """
    from .geometry.margin import remove_edge_shadows, remove_region_shadows

    # whiten binding/ADF edge shadows on the FULL original first (robust, the
    # validated location) -- then warp the clean image, so no shadow survives
    # into the output and a wrong crop can't reintroduce one.
    M, out_size, _ = compose_transform(original_bgr.shape, params, settings)
    box_M, _, _ = compose_box_transform(original_bgr.shape, params, settings)
    # OCR-confident blank page: emit pure white (no warp needed), so neither
    # show-through nor any residual speck reaches the output.
    if getattr(params, "blank", False):
        white = np.full((out_size[1], out_size[0], 3), 255, dtype=np.uint8)
        return white, [], "bw", []

    # region-based margin shadow removal first (uses this page's OCR text/figure
    # regions: thin near-full-height dark line outside the text box, figures
    # protected), then the per-page component rule for wider shadows. On the
    # production run path the original is already region-cleaned (no-op here); on
    # the rebuild path the original is freshly loaded, so this is where it applies.
    stages = params.output_stages or OutputStages()
    if params.show_through is not None and verso_bgr is not None and stages.remove_show_through:
        from .show_through import remove_show_through

        original_bgr = remove_show_through(original_bgr, verso_bgr, params.show_through,
                                           params.dpi or 300.0)
    keep_page = settings.margin_mode == "none" or not stages.normalize_margins
    tinted = bool(params.margin and getattr(params.margin, "tinted", False))
    raw = original_bgr
    region_cleaned = False
    if params.source.spread_side and stages.remove_shadows and settings.margin_mode != "none":
        # Analysis uses this pass even on tinted paper. Apply it to the saved
        # crop here so run and rebuild start with the same pixels.
        original_bgr = remove_region_shadows(original_bgr, params.regions)
        region_cleaned = True
    if settings.margin_mode == "none" or not stages.remove_shadows or tinted:
        clean = original_bgr          # no shadow removal: the page as scanned
    else:
        clean = original_bgr if region_cleaned else remove_region_shadows(original_bgr, params.regions)
        margin = params.margin
        protected = None
        if margin and margin.nombre_box and margin.nombre_source in ("folio", "ocr", "manual"):
            h, w = clean.shape[:2]
            undo_deskew = cv2.getRotationMatrix2D((w / 2, h / 2), -params.deskew.angle_deg, 1.0)
            protected = _map_box(margin.nombre_box, undo_deskew)
        clean = remove_edge_shadows(clean, protected=protected) if protected else remove_edge_shadows(clean)
    # Region-based and fragmented-line cleanup can run before the edge
    # component protection. Restore the verified token itself from the scan.
    # A Roman folio is verified by its own run and carries no sequence shift;
    # its "i" is just what the region rule takes for a shadow line. A box that
    # was only located, not read, may hold a real shadow: leave it alone.
    verified = params.folio_sequence_shift is not None or params.page_number_source == "folio_roman"
    if clean is not raw and verified and params.margin and params.margin.nombre_box:
        h, w = raw.shape[:2]
        undo_deskew = cv2.getRotationMatrix2D((w / 2, h / 2), -params.deskew.angle_deg, 1.0)
        b = _map_box(params.margin.nombre_box, undo_deskew)
        pad = FOLIO_RESTORE_PAD_MM / 25.4 * (params.dpi or 300.0)
        roi = np.s_[max(0, int(np.floor(b.y0 - pad))):max(0, int(np.ceil(b.y1 + pad))),
                    max(0, int(np.floor(b.x0 - pad))):max(0, int(np.ceil(b.x1 + pad)))]
        clean[roi] = raw[roi]
    if (stages.corrected_input and out_size == clean.shape[1::-1]
            and not params.deskew.angle_deg and not params.review_shift):
        out = clean.copy()
    elif _superres_page(params, settings, stages, tinted):
        out = _warp_superres(clean, M, out_size)
        # Photographs keep the ordinary enlargement (the model is for print).
        plain = None
        for r in params.regions:
            if r.kind == RegionKind.PHOTO:
                b = _map_box(r.box, box_M)
                x0, y0 = max(0, int(np.floor(b.x0))), max(0, int(np.floor(b.y0)))
                x1, y1 = min(out_size[0], int(np.ceil(b.x1))), min(out_size[1], int(np.ceil(b.y1)))
                if x1 > x0 and y1 > y0:
                    if plain is None:
                        plain = _warp_page(clean, M, out_size)
                    out[y0:y1, x0:x1] = plain[y0:y1, x0:x1]
    else:
        out = _warp_page(clean, M, out_size)

    # Fill the margin (everything outside the content box) with white. The
    # content box already excludes edge lines/shadows, so this deterministically
    # removes any hard border the uniform-size crop pulled in (ADF scans: white
    # paper, a thin dark edge line outside the content). Text/figures/photos are
    # inside the content box, so nothing real is touched. ScanTailor's "fill
    # margins", and the right tool for uniform-illumination ADF scans.
    if params.margin and params.margin.content and not keep_page and not tinted:
        ow, oh = out_size
        # The fill region is the content box UNIONED with the nombre box grown
        # by a fraction of its own height. The page-number's OCR box bounds the
        # digits tightly, but its printed underline / rule sits a few px OUTSIDE
        # that box (and so outside the content box, whose bottom == the nombre's
        # on a numbered page) -- without this pad the margin fill would whiten
        # that underline away (real-corpus: every 0525 nombre lost its rule).
        fb = params.margin.content
        nb = params.margin.nombre_box
        if nb is not None:
            pad = 0.6 * nb.height        # enough for an underline/overline/rule
            fb = Box(min(fb.x0, nb.x0 - pad), min(fb.y0, nb.y0 - pad),
                     max(fb.x1, nb.x1 + pad), max(fb.y1, nb.y1 + pad))
        ef = params.margin.edge_folio_box
        if ef is not None:
            pad_ef = 0.6 * ef.height
            fb = Box(min(fb.x0, ef.x0 - pad_ef), min(fb.y0, ef.y0 - pad_ef),
                     max(fb.x1, ef.x1 + pad_ef), max(fb.y1, ef.y1 + pad_ef))
        for r in params.regions:
            if r.layout_label in ("running_head", "page_number"):
                fb = Box(min(fb.x0, r.box.x0), min(fb.y0, r.box.y0),
                         max(fb.x1, r.box.x1), max(fb.y1, r.box.y1))
        b = _map_box(fb, box_M)
        x0 = max(0, min(ow, int(round(b.x0))))
        y0 = max(0, min(oh, int(round(b.y0))))
        x1 = max(0, min(ow, int(round(b.x1))))
        y1 = max(0, min(oh, int(round(b.y1))))
        x0, y0, x1, y1 = _expand_fill_box_to_connected_ink(
            out, x0, y0, x1, y1
        )
        out[:y0, :] = 255
        out[y1:, :] = 255
        out[:, :x0] = 255
        out[:, x1:] = 255

    lines = []
    photo_boxes: list[tuple] = []
    ow, oh = out_size
    for r in params.regions:
        if r.kind == RegionKind.PHOTO:
            b = _map_box(r.box, box_M)
            x0, y0 = max(0.0, b.x0), max(0.0, b.y0)
            x1, y1 = min(float(ow), b.x1), min(float(oh), b.y1)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue   # clipped to nothing (box mapped outside the page)
            photo_boxes.append((x0, y0, x1, y1, r.tone))
        if r.ocr_text:
            b = _map_box(r.box, box_M)
            lines.append({
                "box": [b.x0, b.y0, b.x1, b.y1],
                "polygon": [[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]],
                "text": r.ocr_text,
                "direction": "h" if b.width >= b.height else "v",
            })

    if stages.remove_highlighter and not tinted:
        adjust = params.highlighter_stroke_adjust
        remove_highlighter_two_stage(
            out, _page_render_settings(params, settings).target_dpi,
            protected_boxes=photo_boxes, auto_calibrate_stroke=settings.highlighter_stroke_auto,
            stroke_adjust=settings.highlighter_stroke_adjust if adjust is None else adjust,
            book_valley=settings.ink_valley,
        )

    figure_tone = getattr(settings, "figure_tone", "auto")
    if (figure_tone != "bilevel" and stages.binarize and not tinted
            and params.page_kind not in (PageKind.GRAY, PageKind.COLOR)):
        photo_boxes = _figure_tone_boxes(out, params, box_M, figure_tone,
                                         _page_render_settings(params, settings).target_dpi,
                                         photo_boxes)

    if not stages.tone_overlays:
        photo_boxes = []
    elif tinted:
        photo_boxes = [(0.0, 0.0, float(ow), float(oh), None)]

    if not stages.binarize:
        mode = "color"
    elif params.page_kind in (PageKind.GRAY, PageKind.COLOR):
        mode = params.page_kind.value   # whole-page forced encoding
    else:
        # AUTO / BW / MRC -> bilevel base, photo regions become overlays
        mode = "bw"
    return out, lines, mode, photo_boxes


def _figure_tone_boxes(out: np.ndarray, params: PageParams, box_M, figure_tone: str,
                       dpi: float, photo_boxes: list[tuple]) -> list[tuple]:
    """`photo_boxes` and the overlay boxes for FIGURE regions kept in gray (see
    figure_tone.py): every figure with "tone" (treated like a photo), only those
    whose shades binarizing would lose with "auto" (carried as rounded gray
    levels). A shadow of the scan is not a shade of the figure: lines and text
    lying in one are drawn without it, also when the layout calls the table a
    photo as well."""
    from .figure_tone import (
        ShadowFreeLevels, figure_has_tone, is_strokes_on_paper, without_shadow,
    )

    oh, ow = out.shape[:2]
    figures = []
    for r in params.regions:
        if r.kind != RegionKind.FIGURE:
            continue
        b = _map_box(r.box, box_M)
        x0, y0 = max(0.0, b.x0), max(0.0, b.y0)
        x1, y1 = min(float(ow), b.x1), min(float(oh), b.y1)
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            figures.append((x0, y0, x1, y1))
    if figure_tone == "tone":
        return photo_boxes + [(*f, None) for f in figures]
    photos = list(photo_boxes)
    toned = [f for f in figures
             if figure_has_tone(out[int(f[1]):int(f[3]), int(f[0]):int(f[2])], dpi)]
    # A neighbour is no paper to judge the light by, unless it lies in the
    # shadow itself: then the shadow is followed across it.
    lifted: dict[tuple, np.ndarray] = {}
    for _ in range(len(toned)):
        found = {}
        for f in toned:
            if f in lifted:
                continue
            others = [tuple(int(v) for v in o[:4]) for o in photos + figures
                      if not _same_region(o, f) and not any(_same_region(o, g) for g in lifted)]
            crop = without_shadow(out, tuple(int(v) for v in f), dpi, others)
            if crop is not None and is_strokes_on_paper(crop, dpi):
                found[f] = crop
        if not found:
            break
        lifted.update(found)
    boxes = []
    for f in toned:
        same = [p for p in photos if _same_region(p, f)]
        if f not in lifted or any(p[4] for p in same):      # a tone set by hand stays
            boxes.append((*f, "levels"))
            continue
        photos = [p for p in photos if p not in same]
        if figure_has_tone(lifted[f], dpi):
            boxes.append((*f, ShadowFreeLevels(lifted[f])))
    # Overlays are drawn in this order: a part of a figure given a tone by hand
    # goes over the figure's levels (which speckle a pale halftone ground).
    by_hand = [p for p in photos if p[4] and not any(_same_region(p, f) for f in toned)]
    return [p for p in photos if p not in by_hand] + boxes + by_hand


def _same_region(a: tuple, b: tuple) -> bool:
    """Two boxes that each cover most of the other."""
    shared = (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
              * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))
    return shared > 0.8 * max((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


# A solid fill replaces the whole figure by one flat tone, so nothing in the
# figure may be lighter than that tone by more than this (reversed letters, the
# subject of a photo on a black ground) over more than this share of it. The
# rim is left out: the figure's box may reach into the paper around it.
FILL_LIGHTER_DELTA = 50
FILL_MAX_LIGHTER = 0.005
FILL_RIM_SHARE = 0.04


def _has_lighter_detail(gray: np.ndarray, tone: float) -> bool:
    h, w = gray.shape
    dy, dx = int(h * FILL_RIM_SHARE), int(w * FILL_RIM_SHARE)
    inner = gray[dy:h - dy, dx:w - dx]
    return float(np.mean(inner > tone + FILL_LIGHTER_DELTA)) > FILL_MAX_LIGHTER


def _figure_vecfills(
    out_bgr: np.ndarray,
    params: PageParams,
    settings: RenderSettings,
    original_shape: tuple[int, int],
) -> list[dict]:
    """Return vector fills for solid FIGURE regions in rendered pixel space."""
    from .region_class import classify_patch

    box_M, _, _ = compose_box_transform(original_shape, params, settings)
    h, w = out_bgr.shape[:2]
    fills = []
    for r in params.regions:
        if r.kind != RegionKind.FIGURE:
            continue
        b = _map_box(r.box, box_M)
        x0i = max(0, min(w, int(round(min(b.x0, b.x1)))))
        y0i = max(0, min(h, int(round(min(b.y0, b.y1)))))
        x1i = max(0, min(w, int(round(max(b.x0, b.x1)))))
        y1i = max(0, min(h, int(round(max(b.y0, b.y1)))))
        if x1i - x0i < 4 or y1i - y0i < 4:
            continue
        patch = out_bgr[y0i:y1i, x0i:x1i]
        if classify_patch(patch) != "solid_fill":
            continue
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        # Median is stable under small antialiasing or scan noise at the edge.
        tone = float(np.median(gray))
        if _has_lighter_detail(gray, tone):
            continue
        fills.append({"rect": (x0i, y0i, x1i, y1i), "gray": tone / 255.0})
    return fills


def _overlaps_any(rect: tuple, fills: list[dict]) -> bool:
    """True if rect shares >50% of its area with any existing fill."""
    x0, y0, x1, y1 = rect
    area = max(1, (x1 - x0) * (y1 - y0))
    for f in fills:
        fx0, fy0, fx1, fy1 = f["rect"]
        ix = max(0, min(x1, fx1) - max(x0, fx0))
        iy = max(0, min(y1, fy1) - max(y0, fy0))
        if ix * iy > area * 0.5:
            return True
    return False


def _raster_tint_fills(out_bgr: np.ndarray, existing: list[dict]) -> list[dict]:
    """Detect tint panels from the raster and return fills not already covered.

    Legacy flat-fill path kept for tests.  Production code uses _raster_tint_zones.
    """
    from .tint_panel import detect_tint_panels

    new_fills = []
    for fill in detect_tint_panels(out_bgr):
        if not _overlaps_any(fill["rect"], existing):
            new_fills.append(fill)
    return new_fills


def _raster_tint_zones(
    out_bgr: np.ndarray,
    existing_fills: list[dict],
    text_boxes: list[tuple[float, float, float, float]] | None = None,
):
    """Detect tint panels and return non-overlapping TintZone objects.

    Panels that overlap with already-placed vector fills are skipped.
    Column-projection results that overlap with row-projection results at their
    ends are clipped inside build_tint_zones (overlap deduplication).
    """
    from .tint_panel import detect_tint_panels
    from .tint_zone import build_tint_zones

    import cv2

    gray = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY) if out_bgr.ndim == 3 else out_bgr
    panels = [
        p for p in detect_tint_panels(out_bgr)
        if not _overlaps_any(p["rect"], existing_fills)
    ]
    return build_tint_zones(gray, panels, text_boxes)


# A page drawn at least this many times larger than it was scanned (a 300 dpi
# image rendered at 600 dpi) has its stroke edges restored before the cut.
UPSCALE_RESTORE_MIN = 1.5
# Unsharp-mask amount for such a page (sigma = one source pixel).
UPSCALE_SHARPEN_AMOUNT = 1.5
# Old letterpress (RenderSettings.ink_restore "deblur"): Richardson-Lucy
# iterations, the share of full ink density the cut keeps, the range of the
# measured blur (sigma, output px at 600 dpi), the smallest speck or hole kept
# (px at 600 dpi), and the paper-background kernel (px at 600 dpi).
DEBLUR_ITERATIONS = 15
DEBLUR_CUT = 0.45
DEBLUR_SIGMA_RANGE = (1.0, 3.5)
# Share of the measured edge spread taken as scanner blur (the rest is the
# ink's own spread on the paper, which stays).
DEBLUR_SIGMA_SHARE = 1.0
DEBLUR_SPECK_PX = 12
DEBLUR_PAPER_PX = 61
# How far the local paper may fall under the page's paper level (grey levels).
DEBLUR_PAPER_DROP = 25
# Ink no darker than this under the paper is too faint to deblur.
DEBLUR_MIN_CONTRAST = 60


def upscale_restore(params: PageParams, settings: RenderSettings) -> "tuple[str, float] | None":
    """How to restore the stroke edges of a page rendered well above its scan
    resolution: ("sharpen", unsharp sigma in output px) by default, ("deblur",
    output px per 600 dpi px) for a book set to ink_restore "deblur"; None for
    a page rendered near its scan resolution or one enlarged by
    super-resolution (ink_restore "esrgan")."""
    dpi = params.dpi
    target = _page_render_settings(params, settings).target_dpi
    if not dpi or not target or target / dpi < UPSCALE_RESTORE_MIN:
        return None
    restore = getattr(settings, "ink_restore", "sharpen")
    if restore == "esrgan":
        return None        # enlarged by super-resolution (render_page_image)
    if restore == "deblur":
        return ("deblur", float(target) / 600.0)
    return ("sharpen", float(target) / float(dpi))


def sharpen_for_cut(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Interpolation spreads each stroke edge over one source pixel, i.e.
    several output pixels, and on a soft low-contrast scan Otsu cuts near the
    paper level, so the whole ramp turns black: strokes swell and a Mincho
    face's thin horizontals reach the weight of its verticals (bold-gothic
    look). Restoring the edge contrast before the cut keeps thin strokes
    whole, which lowering the cut does not."""
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    a = UPSCALE_SHARPEN_AMOUNT
    return np.clip(gray.astype(np.float32) * (1.0 + a) - blur.astype(np.float32) * a,
                   0.0, 255.0).astype(np.uint8)


def deblur_cut(gray: np.ndarray, bw: np.ndarray, thr: int, scale: float) -> np.ndarray:
    """Old letterpress scanned soft: its edges are blurred over twice the width
    of a modern book's (sigma 2-3 output px against 1-1.5), so whatever the cut,
    counters fill and strokes merge into a bold blob; the ink itself is no
    darker than the page shows. Undo the blur (Richardson-Lucy on the ink
    density against the local paper, with the page's own measured blur) and
    cut at DEBLUR_CUT of full density. The result stays inside the ordinary
    cut's ink (grown by the blur), so noise on bare paper never turns black;
    lone specks and pinholes it leaves are cleaned. A page with too little
    ink contrast keeps the ordinary cut."""
    def px(v: float) -> int:
        return max(1, int(round(v * scale)))

    ink = bw == 0
    own = gray < 255
    if ink.sum() < 100 or not own.any():
        return bw
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px(DEBLUR_PAPER_PX),) * 2)
    paper = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k), (0, 0), px(5))
    # Heavy type set close fills the kernel and reads as dark paper; paper is
    # never far below the page's own paper level.
    page_paper = float(np.median(gray[own & ~ink]))
    paper = np.maximum(paper, np.uint8(max(0.0, page_paper - DEBLUR_PAPER_DROP)))
    core = float(np.percentile(gray[ink], 5))
    lift = float(np.median(paper[own])) - core
    if lift < DEBLUR_MIN_CONTRAST:
        return bw
    g = cv2.medianBlur(gray, 3).astype(np.float32)
    dens = np.clip((paper.astype(np.float32) - g) / lift, 0.0, 1.0) + 1e-3
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) / 8.0
    strong = mag >= np.percentile(mag[own], 99.5)
    # A Gaussian edge of contrast C rises at most C / (sigma * sqrt(2 pi)).
    sigma = DEBLUR_SIGMA_SHARE * lift / max(float(np.median(mag[strong])), 1e-3) / 2.5
    lo, hi = DEBLUR_SIGMA_RANGE
    sigma = float(np.clip(sigma, lo * scale, hi * scale))
    est = np.full_like(dens, float(dens.mean()))
    for _ in range(DEBLUR_ITERATIONS):
        est *= cv2.GaussianBlur(dens / np.maximum(cv2.GaussianBlur(est, (0, 0), sigma), 1e-3),
                                (0, 0), sigma)
    reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px(2) + 1,) * 2)
    keep = ((est > DEBLUR_CUT) & (cv2.dilate(ink.astype(np.uint8), reach) > 0)).astype(np.uint8)
    speck = px(DEBLUR_SPECK_PX) * px(1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(keep, connectivity=8)
    keep[np.isin(lab, np.flatnonzero(st[:, 4] < speck)) & (lab > 0)] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - keep, connectivity=4)
    keep[np.isin(lab, np.flatnonzero(st[:, 4] < speck))] = 1
    return np.where(keep > 0, 0, 255).astype(np.uint8)


def binarize_bw(bgr: np.ndarray, book_valley: "int | None" = None,
                method: str | None = None, soft_edge: bool = False,
                soft_boxes: "list[tuple[int, int, int, int]] | None" = None,
                restore: "tuple[str, float] | None" = None) -> np.ndarray:
    """{0,255} single-channel bw layer. Threshold is Otsu (the real ink/paper
    valley, kept as is so light strokes survive); on a degenerate near-blank page
    -- high Otsu with no genuinely dark pixels -- ink_threshold drops to the
    book's valley (2-pass, when book_valley is given) or a fixed floor so
    show-through / shadow penumbra stay white instead of turning black (see
    geometry.margin.ink_threshold). HokusaiPress owns its output binarization
    (the OCR side keeps its own global-Otsu binarize for recognition)."""
    from .geometry.margin import ink_threshold

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    page = gray
    filled = _continue_paper(gray)
    manual = method in ("lighter", "darker")
    plain = None
    shade = None
    if restore and restore[0] == "sharpen" and not manual:
        plain_thr = ink_threshold(gray, book_valley)
        plain = np.where(gray <= plain_thr, 0, 255).astype(np.uint8)
        # The sharpened page cuts lower: it blackens less of a shaded corner,
        # too little to be noticed below, but still blackens it.
        shade = _local_cut_area(gray, plain, plain_thr, method)
        if filled is None:
            gray = sharpen_for_cut(gray, restore[1])
        else:
            painted, base = filled
            base = sharpen_for_cut(base, restore[1])
            gray = np.where(painted, 255, base).astype(np.uint8)
            filled = painted, base
    thr = ink_threshold(gray, book_valley)
    if method in ("lighter", "darker"):
        thr = int(np.clip(thr + (-22 if method == "lighter" else 22), 1, 254))
    bw = np.where(gray <= thr, 0, 255).astype(np.uint8)
    # Deeply browned/unevenly illuminated paper (e.g. 3035925 p1-20) pulls global
    # Otsu into the paper range, turning darkened margins/shadows solid black.
    # Normalize local paper background only when global Otsu crushes >13% of an
    # aged-paper page (white-paper pages have p80 >= 245 and take the fast path).
    # The paper level leaves out the pure white the renderer painted over the
    # margins: on yellowed paper that fill alone lifted p80 to 245 and kept the
    # crushed page on the fast path (NDL 3043825: a third of each page black).
    # Paper that darkens under the cut in places (a corner in shadow, light
    # falling off across a page) turns black there under any global cut, even
    # when the page as a whole is not crushed; it takes the same path.
    own_shade = _local_cut_area(gray, bw, thr, method)
    if own_shade is not None:
        shade = own_shade if shade is None else shade | own_shade
    if plain is not None and (shade is None or not shade.all()):
        _keep_plain_ink(bw, plain, restore[1])
    if shade is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        base = gray if filled is None else filled[1]
        bg = cv2.GaussianBlur(cv2.morphologyEx(base, cv2.MORPH_CLOSE, k), (31, 31), 0)
        norm = np.clip(
            gray.astype(np.float32) * (255.0 / np.maximum(bg.astype(np.float32), 1.0)),
            0.0, 255.0,
        ).astype(np.uint8)
        thr_norm, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Solid ink wider than the kernel is its own background after the
        # closing; keep what is plainly dark on the page itself.
        local = (norm <= thr_norm) | (gray <= min(thr, SOLID_INK_MAX))
        bw = np.where(np.where(shade, local, bw == 0), 0, 255).astype(np.uint8)
    if filled is not None:
        bw[filled[0]] = 255
    # Old letterpress drawn up from a soft scan (not when the reviewer chose
    # a lighter or darker cut by hand).
    if restore and restore[0] == "deblur" and not manual:
        bw = deblur_cut(gray, bw, thr, restore[1])
    if method is None:
        _cut_grey_panels(bw, page, thr if plain is None else plain_thr, shade)
    if soft_edge and method is None and soft_boxes:
        _cut_soft_boxes(bw, gray, thr, soft_boxes)
    return bw


# White painted beside the page (margin fill) is at least this far across, and
# the paper next to it at least this much darker than white.
PAINTED_MIN_PX = 24
PAINTED_MIN_STEP = 8


def _continue_paper(gray: np.ndarray) -> "tuple[np.ndarray, np.ndarray] | None":
    """(painted white, page with the paper carried on into it), None when the
    page has no such white. On toned paper the edge of the margin fill is a
    step: sharpening and the local paper level both darken the paper along it,
    and the cut drew it as a thin frame around the page."""
    h, w = gray.shape
    small = gray[::4, ::4]
    k = np.ones((PAINTED_MIN_PX // 4,) * 2, np.uint8)
    white = cv2.morphologyEx((small == 255).astype(np.uint8), cv2.MORPH_OPEN, k)
    if not white.any() or white.all():
        return None
    # what the opening left out along the page's edge belongs to it
    painted = (cv2.resize(cv2.dilate(white, np.ones((3, 3), np.uint8)), (w, h),
                          interpolation=cv2.INTER_NEAREST) > 0) & (gray == 255)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # the step itself is smeared by resampling: read the paper past it
    inner = cv2.erode(1 - white, np.ones((5, 5), np.uint8), borderValue=1)
    inner &= cv2.erode((paper < 255).astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1)
    if not inner.any():
        return None
    _, near = cv2.distanceTransformWithLabels(
        1 - inner, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    level = np.zeros(int(near.max()) + 1, np.uint8)
    level[near[inner > 0]] = paper[inner > 0]
    rim = (white > 0) & (cv2.dilate(inner, np.ones((13, 13), np.uint8)) > 0)
    carried = level[near]
    if not rim.any() or float(np.median(carried[rim])) > 255 - PAINTED_MIN_STEP:
        return None
    carried = cv2.resize(carried, (w, h), interpolation=cv2.INTER_LINEAR)
    return painted, np.where(painted, carried, gray).astype(np.uint8)


# Dark print on a grey panel: the panel itself lies under the page's cut, and
# cut there it turns black together with its text. Such a panel is even in
# tone, has nothing lighter than the cut in it (reversed letters stand out on
# black) and carries marks at least this much darker than itself ...
PANEL_MIN_CONTRAST = 24
# ... covering this share of it: less is specks, more is a picture or a frame.
PANEL_MARK_SHARE = (0.03, 0.45)
PANEL_MAX_LIGHT = 0.01
PANEL_MAX_SPREAD = 24
PANEL_MIN_AREA = 0.0015     # share of the page


def _cut_grey_panels(bw: np.ndarray, gray: np.ndarray, thr: int,
                     shade: "np.ndarray | None" = None) -> None:
    """Cut grey panels that carry darker print between the panel and the print,
    in place, so that the text stays readable. Shaded paper (`shade`) has had
    its local cut already."""
    small = cv2.resize(gray, (max(1, gray.shape[1] // 4), max(1, gray.shape[0] // 4)),
                       interpolation=cv2.INTER_AREA)
    # the text closed away; a little over a stroke's width at this scale
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    count, lab, stats, _ = cv2.connectedComponentsWithStats(
        (bg <= thr).astype(np.uint8), connectivity=4)
    core_k = np.ones((5, 5), np.uint8)
    sy, sx = gray.shape[0] / small.shape[0], gray.shape[1] / small.shape[1]
    for j in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[j])
        if area < PANEL_MIN_AREA * small.size or min(w, h) < 12:
            continue
        win = np.s_[y:y + h, x:x + w]
        part = (lab[win] == j).astype(np.uint8)
        outline, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        whole = cv2.drawContours(np.zeros_like(part), outline, -1, 1, cv2.FILLED)
        core = cv2.erode(whole, core_k, borderValue=0) > 0
        if not core.any():
            continue
        px, ground = small[win][core], bg[win][core]
        tone = float(np.median(ground))
        lo, hi = np.percentile(ground, (10, 90))
        if tone <= SOLID_INK_MAX or hi - lo > PANEL_MAX_SPREAD or float((px > thr).mean()) > PANEL_MAX_LIGHT:
            continue
        marks = px < tone - PANEL_MIN_CONTRAST
        if not PANEL_MARK_SHARE[0] <= float(marks.mean()) <= PANEL_MARK_SHARE[1]:
            continue
        cut = (tone + float(np.median(px[marks]))) / 2
        x0, x1 = int(round(x * sx)), min(gray.shape[1], int(round((x + w) * sx)))
        y0, y1 = int(round(y * sy)), min(gray.shape[0], int(round((y + h) * sy)))
        if shade is not None and float(shade[y0:y1, x0:x1].mean()) > 0.2:
            continue
        area_full = cv2.resize(core.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
        soft = cv2.GaussianBlur(gray[y0:y1, x0:x1], (0, 0), 1.2)      # the print's grain
        bw[y0:y1, x0:x1][area_full] = np.where(soft <= cut, 0, 255)[area_full]


def _local_cut_area(gray: np.ndarray, bw: np.ndarray, thr: int,
                    method: "str | None") -> "np.ndarray | None":
    """Where the global cut would turn darkened paper black (see binarize_bw):
    the whole page when it is crushed or the reviewer asked for the local cut,
    the shaded areas otherwise, None when there are none. Print elsewhere on
    the page keeps the global cut, which does not hollow out its panels."""
    if method == "local":
        return np.ones(gray.shape, bool)
    if method is not None:
        return None
    if thr >= 150 and float((bw == 0).mean()) > 0.13 and _paper_p80(gray) < 245.0:
        return np.ones(gray.shape, bool)
    frac, area = shaded_paper(gray, thr)
    return area if frac > SHADED_PAPER_MAX_FRAC else None


# Sharpening may take ink only this near (source px) to the edge of the plain
# cut's ink; it thins black strokes by less.
SHARPEN_RIM_PX = 1.0
# A character keeps 0.75 and more of its plain-cut ink when sharpened; one
# printed in colour or grey near the cut breaks up and keeps less than this.
SHARPEN_MIN_KEPT = 0.7
# Smaller marks (source px) are specks: what sharpening clears stays cleared.
SHARPEN_MARK_PX = 40


def _keep_plain_ink(bw: np.ndarray, plain: np.ndarray, sigma: float) -> None:
    """Put the plain cut back into the sharpened cut `bw`, in place, where
    sharpening does harm. It is for stroke edges; on ink of an even grey near
    the cut (a heading bar, coloured type) it amplifies the print's grain
    across the cut. That mottles the areas and breaks up the characters."""
    count, lab, stats, _ = cv2.connectedComponentsWithStats(
        (plain == 0).astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    mark = area >= SHARPEN_MARK_PX * sigma ** 2
    mark[0] = False
    if not mark.any():
        return
    r = max(1, int(round(SHARPEN_RIM_PX * sigma)))
    # the grain's pinholes are no edge
    ink = cv2.morphologyEx((plain == 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    inside = (cv2.erode(ink, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0) & mark[lab]
    bw[inside] = 0
    kept = np.bincount(lab[bw == 0], minlength=count)
    broken = mark & (kept < SHARPEN_MIN_KEPT * area)
    if broken.any():
        bw[broken[lab]] = 0


def _paper_p80(gray: np.ndarray) -> float:
    """80th percentile of the page's own pixels, without the pure white the
    renderer paints (margin fill, whitened shadows). A page that is mostly that
    white keeps the plain percentile."""
    hist = np.bincount(gray.ravel(), minlength=256)
    n_own = gray.size - int(hist[255])
    if n_own >= gray.size // 2:
        hist_use = hist[:255]
        n = n_own
    else:
        hist_use = hist
        n = gray.size
    if n == 0:
        return 255.0
    cdf = np.cumsum(hist_use)
    pos = 0.8 * (n - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    v_lo = int(np.searchsorted(cdf, lo + 1))
    if lo == hi:
        return float(v_lo)
    v_hi = int(np.searchsorted(cdf, hi + 1))
    return v_lo + (v_hi - v_lo) * (pos - lo)


def _cut_soft_boxes(bw: np.ndarray, gray: np.ndarray, thr: int,
                    boxes: "list[tuple[int, int, int, int]]") -> None:
    """Soft-edged book (see geometry.margin.document_ink_profile): inside the
    folio boxes, ink is what lies below half the ink-to-paper contrast of the
    page on paper-normalized gray, so small page numbers stop filling in.
    Body text keeps the Otsu cut -- the half-contrast cut thins it too much to
    read comfortably (user review, 3044522). Ink must also pass thr, so a
    page that ink_threshold pulled down to the book valley keeps its ghost
    white. In place."""
    from .geometry.margin import half_contrast_cut, paper_normalized

    norm = paper_normalized(gray)
    cut = half_contrast_cut(norm, min_ink_px=SOFT_EDGE_RENDER_MIN_INK_PX)
    if cut is None:
        return
    h, w = gray.shape
    for x0, y0, x1, y1 in boxes:
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 <= x0 or y1 <= y0:
            continue
        roi = np.s_[y0:y1, x0:x1]
        bw[roi] = np.where((norm[roi] <= cut[0]) & (gray[roi] <= thr), 0, 255).astype(np.uint8)


def folio_boxes_px(original_shape, params: PageParams,
                   settings: RenderSettings) -> "list[tuple[int, int, int, int]]":
    """The page's folio boxes (nombre, edge folio, OCR page_number regions) in
    output pixels, padded by half their height, for the soft-edged cut. Empty
    unless the book is soft-edged."""
    if not settings.soft_edge_ink:
        return []
    boxes = []
    margin = params.margin
    if margin is not None:
        boxes += [b for b in (margin.nombre_box, margin.edge_folio_box) if b is not None]
    boxes += [r.box for r in params.regions if r.layout_label == "page_number"]
    if not boxes:
        return []
    box_M, _, _ = compose_box_transform(original_shape, params, settings)
    out = []
    for b in boxes:
        m = _map_box(b, box_M)
        pad = 0.5 * max(m.height, 1.0)
        out.append((int(np.floor(m.x0 - pad)), int(np.floor(m.y0 - pad)),
                    int(np.ceil(m.x1 + pad)), int(np.ceil(m.y1 + pad))))
    return out


# A page needs this much ink (output pixels at 600 dpi: a few characters)
# before its half-contrast cut is located; emptier pages keep the Otsu cut.
SOFT_EDGE_RENDER_MIN_INK_PX = 2000


def _binarize_for_preview(bgr: np.ndarray) -> np.ndarray:
    return binarize_bw(bgr)


def _compose_bilevel_canvas(
    out_bgr: np.ndarray,
    params: PageParams,
    settings: RenderSettings,
    photo_boxes: list[tuple],
    vecfills: list[dict],
    tint_zones: list,
    tone_alpha: np.ndarray | None = None,
    soft_boxes: "list[tuple[int, int, int, int]] | None" = None,
    precomputed_binary: np.ndarray | None = None,
) -> np.ndarray:
    """Composite bilevel base + photo overlays + vector fills + tone restore."""
    from .mrc import _despeckle_bilevel, _is_grayish, apply_vector_fills_to_bilevel

    h, w = out_bgr.shape[:2]
    if precomputed_binary is not None:
        binary = precomputed_binary.copy()
    else:
        binary = binarize_bw(out_bgr, settings.ink_valley, params.review_binarize,
                             soft_edge=settings.soft_edge_ink, soft_boxes=soft_boxes,
                             restore=upscale_restore(params, settings))
    valid_photos = []
    for (x0, y0, x1, y1, tone) in photo_boxes:
        x0i, y0i = max(0, int(x0)), max(0, int(y0))
        x1i, y1i = min(w, int(x1)), min(h, int(y1))
        if x1i - x0i < 4 or y1i - y0i < 4:
            continue
        binary[y0i:y1i, x0i:x1i] = 255
        valid_photos.append((x0i, y0i, x1i, y1i, tone))

    apply_vector_fills_to_bilevel(binary, out_bgr, vecfills)
    if tone_alpha is not None:
        active = tone_alpha > 0
        if np.any(active):
            binary[active] = 255
    if settings.despeckle and (params.output_stages is None or params.output_stages.despeckle):
        binary = _despeckle_bilevel(binary)

    canvas = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    for (x0i, y0i, x1i, y1i, tone) in valid_photos:
        crop = out_bgr[y0i:y1i, x0i:x1i]
        if tone == "levels":
            from .figure_tone import posterize_figure

            canvas[y0i:y1i, x0i:x1i] = cv2.cvtColor(
                posterize_figure(getattr(tone, "crop", crop)), cv2.COLOR_GRAY2BGR)
            continue
        cmode = tone or ("gray" if _is_grayish(crop) else "color")
        if cmode == "gray":
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            crop = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        canvas[y0i:y1i, x0i:x1i] = crop

    for zone in tint_zones:
        zx0, zy0, zx1, zy1 = zone.rect
        zx0i, zy0i = max(0, int(zx0)), max(0, int(zy0))
        zx1i, zy1i = min(w, int(zx1)), min(h, int(zy1))
        if zx1i <= zx0i or zy1i <= zy0i:
            continue
        ov = zone.overlay_img[:zy1i - zy0i, :zx1i - zx0i].astype(np.float32) / 255.0
        region = canvas[zy0i:zy1i, zx0i:zx1i].astype(np.float32)
        canvas[zy0i:zy1i, zx0i:zx1i] = np.clip(np.round(region * ov[..., None]), 0, 255).astype(np.uint8)

    for fill in vecfills:
        x0, y0, x1, y1 = fill["rect"]
        x0i, y0i = max(0, int(x0)), max(0, int(y0))
        x1i, y1i = min(w, int(x1)), min(h, int(y1))
        if x1i - x0i < 1 or y1i - y0i < 1:
            continue
        region = canvas[y0i:y1i, x0i:x1i]
        canvas[y0i:y1i, x0i:x1i] = np.clip(
            np.round(region.astype(np.float32) * float(fill["gray"])), 0, 255
        ).astype(np.uint8)

    if tone_alpha is not None and np.any(tone_alpha > 0):
        from .tone_restore import has_significant_color

        src = out_bgr
        if not has_significant_color(src, tone_alpha > 0):
            g = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
            src = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        a3 = tone_alpha[..., None]
        canvas = np.rint(
            canvas.astype(np.float32) * (1.0 - a3) + src.astype(np.float32) * a3
        ).astype(np.uint8)

    return canvas


def _prepare_bilevel_layers(
    out_bgr: np.ndarray,
    params: PageParams,
    settings: RenderSettings,
    lines: list[dict],
    photo_boxes: list[tuple],
    original_shape: tuple[int, int],
    *,
    need_final_canvas: bool = True,
    precomputed_binary: np.ndarray | None = None,
) -> tuple[list[dict], list, np.ndarray | None, np.ndarray | None, object]:
    """Compute vecfills, tint_zones, and automatic tone restoration consistently
    for both output preview and PDF encoding."""
    from .tone_restore import detect_tone_restore, filter_overlapping_fills

    soft_boxes = folio_boxes_px(original_shape, params, settings)
    if precomputed_binary is None and (
        need_final_canvas or not (params.output_stages and not params.output_stages.restore_tone)
    ):
        precomputed_binary = binarize_bw(
            out_bgr, settings.ink_valley, params.review_binarize,
            soft_edge=settings.soft_edge_ink, soft_boxes=soft_boxes,
            restore=upscale_restore(params, settings),
        )

    if params.output_stages and not params.output_stages.tone_overlays:
        if not need_final_canvas:
            return [], [], None, None, None
        canvas = _compose_bilevel_canvas(
            out_bgr, params, settings, [], [], [], tone_alpha=None,
            soft_boxes=soft_boxes, precomputed_binary=precomputed_binary,
        )
        return [], [], None, canvas, None
    tinted = bool(params.margin and getattr(params.margin, "tinted", False))
    vecfills = [] if tinted else _figure_vecfills(out_bgr, params, settings, original_shape)
    # a figure kept in gray is drawn by its overlay, not by a flat fill
    kept = [{"rect": tuple(int(v) for v in box[:4])} for box in photo_boxes]
    vecfills = [f for f in vecfills if not _overlaps_any(f["rect"], kept)]
    text_boxes = [tuple(line["box"]) for line in lines]
    tint_zones = (
        _raster_tint_zones(out_bgr, vecfills, text_boxes)
        if (settings.tint_overlay and not tinted) else []
    )
    if params.output_stages and not params.output_stages.restore_tone:
        if not need_final_canvas:
            return vecfills, tint_zones, None, None, None
        baseline_canvas = _compose_bilevel_canvas(
            out_bgr, params, settings, photo_boxes, vecfills, tint_zones, tone_alpha=None,
            soft_boxes=soft_boxes, precomputed_binary=precomputed_binary,
        )
        return vecfills, tint_zones, None, baseline_canvas, None
    baseline_canvas = _compose_bilevel_canvas(
        out_bgr, params, settings, photo_boxes, vecfills, tint_zones, tone_alpha=None,
        soft_boxes=soft_boxes, precomputed_binary=precomputed_binary,
    )
    restore = detect_tone_restore(
        out_bgr,
        baseline_canvas,
        lines,
        getattr(settings, "target_dpi", 600),
        photo_boxes=photo_boxes,
        is_gray_or_color=False,
        is_blank=bool(getattr(params, "blank", False)),
        is_tinted=tinted,
    )
    if restore.adopted and restore.alpha_mask is not None:
        vecfills, tint_zones = filter_overlapping_fills(
            restore.alpha_mask, vecfills, tint_zones
        )
        if need_final_canvas:
            final_canvas = _compose_bilevel_canvas(
                out_bgr, params, settings, photo_boxes, vecfills, tint_zones,
                tone_alpha=restore.alpha_mask, soft_boxes=soft_boxes,
                precomputed_binary=precomputed_binary,
            )
        else:
            final_canvas = None
        return vecfills, tint_zones, restore.alpha_mask, final_canvas, restore
    return vecfills, tint_zones, None, (baseline_canvas if need_final_canvas else None), restore


def render_output_preview(
    original_bgr: np.ndarray,
    params: PageParams,
    settings: RenderSettings,
    verso_bgr: "np.ndarray | None" = None,
) -> np.ndarray:
    """A BGR image that mirrors what the final PDF page will actually contain:
    deskewed + cropped + dpi-normalized, then encoded the way the MRC builder
    would — bilevel base with photo regions kept as gray/color overlays, or a
    whole-page gray/color image when page_kind forces it. This is what the
    review UI labels "output" (vs. the raw warped image, which hid binarization).
    """
    out, lines, mode, photo_boxes = render_page_image(original_bgr, params, settings, verso_bgr)
    if mode == "gray":
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if mode == "color":
        return out

    settings = _page_render_settings(params, settings)
    _, _, _, canvas, _ = _prepare_bilevel_layers(
        out, params, settings, lines, photo_boxes, original_bgr.shape
    )
    return canvas


def _page_render_settings(params: PageParams, settings: RenderSettings) -> RenderSettings:
    if (params.output_stages and params.output_stages.corrected_input
            and params.source.spread_side is None
            and params.dpi and params.source.path.lower().endswith(".pdf")):
        return replace(settings, target_dpi=params.dpi)
    return settings


def _render_and_encode_page(args) -> dict:
    """Per-page render (compose/warp/shadow-clean) + MRC encode (G4/JPEG/
    posterize), as one pure function of (params, original, settings, builder
    config) -- no shared state -- so build_pdf can run this on a thread pool.
    Measured ~80% of build_pdf's wall time (encode alone ~65%), making this
    the highest-value parallel target in the whole pipeline."""
    params, original, settings, encoder, *verso = args
    stages = params.output_stages or OutputStages()
    out_bgr, lines, mode, photo_boxes = render_page_image(original, params, settings,
                                                          verso[0] if verso else None)
    page_settings = _page_render_settings(params, settings)
    if page_settings is not settings:
        from .mrc import MrcPageBuilder

        settings = page_settings
        encoder = MrcPageBuilder(
            compress=settings.bilevel_codec, target_dpi=settings.target_dpi,
            jpeg_quality=settings.jpeg_quality, ink_valley=settings.ink_valley,
            soft_edge_ink=settings.soft_edge_ink,
        )
    vecfills, tint_zones, tone_alpha = [], [], None
    soft_boxes = folio_boxes_px(original.shape, params, settings)
    precomputed_binary = None
    if mode == "bw":
        precomputed_binary = binarize_bw(
            out_bgr, settings.ink_valley, params.review_binarize,
            soft_edge=settings.soft_edge_ink, soft_boxes=soft_boxes,
            restore=upscale_restore(params, settings),
        )
        vecfills, tint_zones, tone_alpha, _, _ = _prepare_bilevel_layers(
            out_bgr, params, settings, lines, photo_boxes, original.shape,
            need_final_canvas=False, precomputed_binary=precomputed_binary,
        )
    return encoder.encode_page(
        out_bgr, lines if stages.text_layer else [], photo_boxes, mode,
        vecfills, tint_zones, tone_alpha=tone_alpha,
        despeckle=settings.despeckle and stages.despeckle,
        binarization=params.review_binarize,
        soft_boxes=soft_boxes,
        precomputed_binary=precomputed_binary,
    )


def build_pdf(
    document: Document,
    originals: list[np.ndarray],
    out_path: str,
    max_workers: int = 1,
    use_processes: bool = False,
    versos: "dict[int, np.ndarray] | None" = None,
) -> str:
    """Assemble the searchable MRC PDF from per-page params + originals.

    A page with ``show_through`` gets the original of its verso page from
    ``originals`` or, when that page is not being rendered, from ``versos``
    (keyed by page_index).

    max_workers > 1 runs render+encode for each page on a pool (see
    _render_and_encode_page): every page is otherwise-independent work, and
    encode_page returns only plain bytes/tuples/lists (encode_page_pdf
    returns raw PDF bytes, never a pikepdf object), so the result is cheaply
    picklable across a process boundary too. Results are collected via
    Executor.map, which preserves page order, so the sequential
    add_encoded_page loop below is just the cheap bookkeeping half.

    use_processes selects ProcessPoolExecutor over ThreadPoolExecutor.
    Measured on tmp0613 (176 pages, 14 logical cores): threads plateau at
    ~2.8x around max_workers=14 and regress beyond it (oversubscription) --
    PIL's TIFF/group4 encode (the "bw" mode path, the common case) does not
    release the GIL for its full duration, so thread-level parallelism is
    capped by that. Processes pay numpy-array pickling cost per page instead,
    but get a real GIL each -- worth comparing on the actual workload size
    before picking a default.
    """
    from .mrc import MrcPageBuilder

    refuse_overwrite(document.source_path, out_path)
    builder = MrcPageBuilder(
        compress=document.render.bilevel_codec,
        target_dpi=document.render.target_dpi,
        jpeg_quality=document.render.jpeg_quality,
        ink_valley=getattr(document.render, "ink_valley", None),
        soft_edge_ink=getattr(document.render, "soft_edge_ink", False),
    )
    insert_set = set(getattr(document, "blank_insert_before", None) or [])
    drop_set = set(getattr(document, "drop_pages", None) or [])
    drop_blank_set = set(getattr(document, "drop_blanks_before", None) or [])

    pos_by_index = {params.source.page_index: pos for pos, params in enumerate(document.pages)}

    def _get_verso(params: PageParams):
        if not params.show_through:
            return None
        v_idx = params.show_through.verso
        v_pos = pos_by_index.get(v_idx)
        if v_pos is not None:
            return originals[v_pos]
        if versos:
            return versos.get(v_idx)
        return None

    def _get_shape(pos: int) -> tuple[int, ...]:
        if hasattr(originals, "shape_at"):
            return originals.shape_at(pos)
        return originals[pos].shape

    worker_pos: dict[int, int] = {}
    render_positions: list[int] = []
    for pos, params in enumerate(document.pages):
        if params.source.page_index in drop_set:
            continue
        worker_pos[pos] = len(render_positions)
        render_positions.append(pos)

    if max_workers > 1 and len(render_positions) > 1:
        from collections import deque
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

        if use_processes:
            chunk_size = max(1, max_workers * 2)
            encoded_pages = []
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                for start in range(0, len(render_positions), chunk_size):
                    chunk = [
                        (document.pages[pos], originals[pos], document.render, builder,
                         _get_verso(document.pages[pos]))
                        for pos in render_positions[start:start + chunk_size]
                    ]
                    encoded_pages.extend(ex.map(_render_and_encode_page, chunk))
                    del chunk
        else:
            def _encode_pos(pos: int) -> dict:
                params = document.pages[pos]
                orig = originals[pos]
                verso = _get_verso(params)
                return _render_and_encode_page(
                    (params, orig, document.render, builder, verso)
                )

            max_in_flight = max(1, max_workers * 2)
            encoded_pages = []
            pending: deque = deque()
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                try:
                    for pos in render_positions:
                        if len(pending) >= max_in_flight:
                            encoded_pages.append(pending.popleft().result())
                        pending.append(ex.submit(_encode_pos, pos))
                    while pending:
                        encoded_pages.append(pending.popleft().result())
                except Exception:
                    while pending:
                        pending.popleft().cancel()
                    raise
    else:
        encoded_pages = []
        for pos in render_positions:
            params = document.pages[pos]
            orig = originals[pos]
            verso = _get_verso(params)
            encoded_pages.append(
                _render_and_encode_page((params, orig, document.render, builder, verso))
            )
            del orig, verso

    blank_pages = {}
    page_sources = []
    for pos, params in enumerate(document.pages):
        stages = params.output_stages or OutputStages()
        idx = params.source.page_index
        encoded = encoded_pages[worker_pos[pos]] if pos in worker_pos else None
        if idx in insert_set and stages.insert_blanks and idx not in drop_blank_set:
            if encoded is not None:
                size = (encoded["h"], encoded["w"])
            else:
                _, (out_w, out_h), _ = compose_transform(
                    _get_shape(pos), params, _page_render_settings(params, document.render)
                )
                size = (out_h, out_w)
            if size not in blank_pages:
                white = np.full((*size, 3), 255, dtype=np.uint8)
                blank_pages[size] = builder.encode_page(white, [], [], "bw", [], [])
            builder.add_encoded_page(blank_pages[size])
            page_sources.append(None)
        if idx in drop_set:
            continue
        builder.add_encoded_page(encoded)
        page_sources.append(
            (params.source.page_index, stages.keep_text_layer)
            if (stages.corrected_input and params.source.spread_side is None
                and document.source_path.lower().endswith(".pdf"))
            else None
        )
    del encoded_pages, worker_pos, render_positions, pos_by_index
    if any(info is not None for info in page_sources):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from .model import ensure_parent_dir

        ensure_parent_dir(out_path)
        with TemporaryDirectory(dir=Path(out_path).resolve().parent) as tmp:
            raster = Path(tmp) / "raster.pdf"
            assembled = Path(tmp) / "corrected.pdf"
            builder.save(str(raster), source_path=document.source_path)
            _apply_source_page_geometry(
                raster, document.source_path, assembled, page_sources,
                document.render.target_dpi,
            )
            os.replace(assembled, out_path)
        _write_navigation(out_path, document)
    else:
        from .navigation import apply_navigation, navigation_for, output_slots

        slots = output_slots(document)
        nav = navigation_for(slots)
        has_nav = nav.labels is not None or nav.first_recto is not None or nav.direction is not None
        target_dpi = document.render.target_dpi

        def _postprocess(pdf) -> None:
            for page in pdf.pages:
                _scale_page_to_dpi(pdf, page, target_dpi)
            if has_nav and len(pdf.pages) == len(slots):
                apply_navigation(pdf, nav)

        builder.save(out_path, source_path=document.source_path or None, postprocess=_postprocess)
    return out_path


def _write_navigation(pdf_path: str, document: Document) -> None:
    """Page labels, spread layout and binding direction (navigation.py)."""
    import pikepdf

    from .navigation import apply_navigation, navigation_for, output_slots

    slots = output_slots(document)
    nav = navigation_for(slots)
    if nav.labels is None and nav.first_recto is None and nav.direction is None:
        return
    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        if len(pdf.pages) != len(slots):
            return
        apply_navigation(pdf, nav)
        pdf.save(deterministic_id=True)


def _set_physical_page_size(pdf_path: str, dpi: int) -> None:
    """Rewrite each page's MediaBox from pixels (1px=1pt) to physical points
    at `dpi`, wrapping the content in a scale so the image still fills the
    page and the searchable-text layer stays aligned. Without this an ebook
    page reports a giant point size (e.g. 2820pt instead of ~340pt)."""
    import pikepdf

    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        for page in pdf.pages:
            _scale_page_to_dpi(pdf, page, dpi)
        pdf.save(deterministic_id=True)


def _scale_page_to_dpi(pdf, page, dpi: int) -> None:
    import pikepdf

    scale = 72.0 / dpi
    mb = [float(v) for v in page.MediaBox]
    w_px, h_px = mb[2] - mb[0], mb[3] - mb[1]
    page.contents_add(
        pikepdf.Stream(pdf, f"q {scale} 0 0 {scale} 0 0 cm".encode()),
        prepend=True,
    )
    page.contents_add(pikepdf.Stream(pdf, b"Q"), prepend=False)
    page.MediaBox = [0, 0, round(w_px * scale, 3), round(h_px * scale, 3)]


def _apply_source_page_geometry(raster_path, source_path, out_path, page_sources, dpi: int) -> None:
    """Place corrected rasters in the source PDF coordinate system."""
    import pikepdf

    from .textlayer import _page_rotation, retain_text_objects

    with (pikepdf.open(raster_path) as generated, pikepdf.open(source_path) as src,
          pikepdf.new() as out):
        for raster, info in zip(generated.pages, page_sources, strict=True):
            if info is None:
                out.pages.append(raster)
                _scale_page_to_dpi(out, out.pages[-1], dpi)
                continue

            index, keep_text = info
            source = src.pages[index]
            media = tuple(source.mediabox)
            crop = tuple(source.cropbox)
            rotation = _page_rotation(source)
            # Match PDFium's visible box (CropBox intersected with MediaBox).
            l, b = max(media[0], crop[0]), max(media[1], crop[1])
            r, t = min(media[2], crop[2]), min(media[3], crop[3])
            if keep_text:
                out.pages.append(source)
                page = out.pages[-1]
                retain_text_objects(out, page)
                for key in ("/Annots", "/Thumb"):
                    if key in page.obj:
                        del page.obj[key]
            else:
                page = out.add_blank_page()
            page.obj.MediaBox = pikepdf.Array(media)
            page.obj.CropBox = pikepdf.Array(crop)
            page.obj.Rotate = rotation
            if "/UserUnit" in source.obj:
                page.obj.UserUnit = source.obj.UserUnit

            pw, ph = float(r - l), float(t - b)
            rw, rh = float(raster.mediabox[2]), float(raster.mediabox[3])
            matrix = {
                0: (pw / rw, 0, 0, ph / rh, l, b),
                90: (0, ph / rw, -pw / rh, 0, r, b),
                180: (-pw / rw, 0, 0, -ph / rh, r, t),
                270: (0, -ph / rw, pw / rh, 0, l, t),
            }[rotation]
            form = out.copy_foreign(raster.as_form_xobject())
            name = page.add_resource(form, pikepdf.Name.XObject, prefix="HPPage")
            data = pikepdf.unparse_content_stream([
                ([], pikepdf.Operator("q")),
                (matrix, pikepdf.Operator("cm")),
                ([name], pikepdf.Operator("Do")),
                ([], pikepdf.Operator("Q")),
            ])
            page.contents_add(data, prepend=True)
        out.save(out_path, deterministic_id=True)

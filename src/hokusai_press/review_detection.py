"""Compare the placement of printed content on nearby pages of the same side."""

from dataclasses import dataclass
import re
from statistics import median

from .model import Flag, PageParams, RenderSettings, ReviewStatus
from .render import _map_box, compose_box_transform


@dataclass(frozen=True)
class Placement:
    edges_mm: tuple[float, float, float, float]
    width_mm: float
    height_mm: float
    source_px_per_mm: float
    source_center_mm: tuple[float, float]


def placement(page: PageParams) -> Placement | None:
    margin = page.margin
    if page.blank or not margin or not margin.page_w or not margin.page_h:
        return None
    box = margin.glyph_box or margin.content
    if not box:
        return None
    settings = RenderSettings()
    matrix, (w, h), scale = compose_box_transform(
        (margin.page_h, margin.page_w), page, settings
    )
    # Corrected-input pages retain their source raster resolution.
    if page.output_stages and page.output_stages.corrected_input:
        dpi = page.dpi or settings.target_dpi
    else:
        dpi = settings.target_dpi
    mm = 25.4 / dpi
    out = _map_box(box, matrix)
    source_mm = 25.4 / (page.dpi or settings.target_dpi)
    return Placement((out.x0 * mm, out.y0 * mm, out.x1 * mm, out.y1 * mm),
                     w * mm, h * mm, 1 / (scale * mm),
                     ((box.x0 + box.x1) / 2 * source_mm, (box.y0 + box.y1) / 2 * source_mm))


def comparable(target: Placement, neighbor: Placement, axis: int) -> bool:
    return (abs(target.width_mm - neighbor.width_mm) < 3
            and abs(target.height_mm - neighbor.height_mm) < 3
            and abs((target.edges_mm[axis + 2] - target.edges_mm[axis])
                    - (neighbor.edges_mm[axis + 2] - neighbor.edges_mm[axis])) < 7)


def consensus(target: Placement, references: list[Placement], axis: int,
              *, minimum: int = 3) -> tuple[float, float, int] | None:
    """Return correction in mm, edge disagreement and agreeing sample size."""
    pairs = [(r.edges_mm[axis], r.edges_mm[axis + 2])
             for r in references if comparable(target, r, axis)]
    if len(pairs) < minimum:
        return None
    start = median(a for a, _ in pairs)
    end = median(b for _, b in pairs)
    agreeing = [(a, b) for a, b in pairs if abs(a - start) <= 2.2 and abs(b - end) <= 2.2]
    if len(agreeing) < max(minimum, (len(pairs) + 1) // 2):
        return None
    deltas = (median(a for a, _ in agreeing) - target.edges_mm[axis],
              median(b for _, b in agreeing) - target.edges_mm[axis + 2])
    return sum(deltas) / 2, abs(deltas[0] - deltas[1]), len(agreeing)


_SECTION_TITLE = re.compile(r"^(?:第[\d一二三四五六七八九十]*章|索\s*引|目\s*次|著者略歴)$")


def position_outliers(pages: list[PageParams], insert_before=()) -> dict[int, tuple[float, float]]:
    from bisect import bisect_right

    insertions = sorted(insert_before)
    slots = {p.source.page_index + bisect_right(insertions, p.source.page_index): placement(p)
             for p in pages}
    result = {}
    for page in pages:
        index = page.source.page_index
        slot = index + bisect_right(insertions, index)
        target = slots[slot]
        if target is None or any(_SECTION_TITLE.fullmatch((r.ocr_text or "").strip())
                                 for r in page.regions[:3]):
            continue
        references = [slots[i] for i in range(slot - 12, slot + 13, 2)
                      if i != slot and slots.get(i) is not None]
        # Require full-size content and two agreeing edges. Chapter headings
        # and page numbers alone do not provide a reliable body position.
        x0, y0, x1, y1 = target.edges_mm
        if x1 - x0 < .65 * target.width_mm or y1 - y0 < .60 * target.height_mm:
            continue
        shift = []
        for axis in range(2):
            match = consensus(target, references, axis, minimum=5)
            correction = 0.0
            if match and abs(match[0]) >= 4.0 and match[1] <= 2.3:
                target_edge = target.edges_mm[axis] + match[0]
                peers = [r.source_center_mm[axis] for r in references
                         if comparable(target, r, axis) and abs(r.edges_mm[axis] - target_edge) <= 3]
                # A printed layout change is already present in the source.
                # Require most of the displacement to develop during cropping.
                if peers and abs(median(peers) - target.source_center_mm[axis]) <= abs(match[0]) * .45:
                    correction = match[0]
            shift.append(correction)
        if any(shift):
            result[index] = tuple(shift)
    return result


def flag_positions(pages: list[PageParams], insert_before=()) -> dict:
    found = position_outliers(pages, insert_before)
    for page in pages:
        if page.review_status not in (ReviewStatus.AUTO, ReviewStatus.NEEDS_REVIEW):
            continue
        if page.source.page_index in found and Flag.OUTPUT_POSITION not in page.flags:
            page.flags.append(Flag.OUTPUT_POSITION)
            page.review_status = ReviewStatus.NEEDS_REVIEW
    return found

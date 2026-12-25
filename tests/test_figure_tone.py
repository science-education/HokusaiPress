"""Figures whose gray levels carry meaning keep them (figure_tone.py)."""

from io import BytesIO

import cv2
import numpy as np
import pikepdf
import pytest

from hokusai_press.figure_tone import encode_levels_pdf, figure_has_tone, posterize_figure
from hokusai_press.mrc import MrcPageBuilder
from hokusai_press.model import (
    Box, Deskew, Margin, PageKind, PageParams, Region, RegionKind, RenderSettings, SourceRef,
)
from hokusai_press.render import render_page_image

DPI = 300


def _chart(gray_dots: bool) -> np.ndarray:
    """A dot chart at 300 dpi: four 3 mm dots and black labels."""
    img = np.full((600, 900), 250, np.uint8)
    cv2.rectangle(img, (40, 40), (860, 560), 60, 2)
    shades = (60, 120, 170, 210) if gray_dots else (60, 60, 60, 60)
    for k, shade in enumerate(shades):
        cv2.circle(img, (150 + 180 * k, 300), 18, shade, -1)
        cv2.putText(img, f"{560 + k}", (130 + 180 * k, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 60, 2)
    noise = np.random.default_rng(0).normal(0, 3, img.shape)
    return cv2.cvtColor(np.clip(img + noise, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _table(ink: int) -> np.ndarray:
    """Dense text in a ruled table; ``ink`` is how dark the scan's black is."""
    img = np.full((600, 900), 250, np.uint8)
    for y in range(40, 600, 110):
        cv2.line(img, (20, y), (880, y), ink, 2)
        for x in range(40, 860, 120):
            cv2.putText(img, "8a#W", (x, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, ink, 3)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_gray_dots_are_tone_and_black_ones_are_not():
    assert figure_has_tone(_chart(gray_dots=True), DPI)
    assert not figure_has_tone(_chart(gray_dots=False), DPI)


@pytest.mark.parametrize("ink", [40, 110])
def test_text_table_stays_bilevel_even_in_a_faint_scan(ink):
    assert not figure_has_tone(_table(ink), DPI)


def test_posterize_whitens_paper_blackens_black_keeps_grays_apart():
    levels = posterize_figure(_chart(gray_dots=True))
    assert levels[10, 10] == 255
    centres = [int(levels[300, 150 + 180 * k]) for k in range(4)]
    assert centres[0] == 0
    assert centres == sorted(centres) and len(set(centres)) == 4
    assert set(np.unique(levels)) <= {round(17 * i) for i in range(16)}


def test_levels_pdf_decodes_to_the_same_levels():
    levels = posterize_figure(_chart(gray_dots=True))[:, :899]  # odd width
    pdf = pikepdf.open(BytesIO(encode_levels_pdf(levels)))
    image = pikepdf.PdfImage(next(iter(pdf.pages[0].images.values())))
    assert image.bits_per_component == 4
    decoded = np.array(image.as_pil_image().convert("L"))
    assert decoded.shape == levels.shape
    assert np.array_equal(decoded, levels)


def _params():
    return PageParams(
        source=SourceRef(path="x.png"), dpi=600,
        deskew=Deskew(angle_deg=0.0, confidence=5.0),
        margin=Margin(content=Box(0, 0, 900, 600), confidence=0.9),
        regions=[Region(kind=RegionKind.FIGURE, box=Box(20, 20, 880, 580))],
        page_kind=PageKind.AUTO,
    )


@pytest.mark.parametrize("mode,gray_dots,tone", [
    ("auto", True, "levels"), ("auto", False, None), ("tone", False, "photo"),
    ("bilevel", True, None),
])
def test_figure_tone_setting_picks_the_overlay(mode, gray_dots, tone):
    settings = RenderSettings(output_margin_mm=0.0, figure_tone=mode)
    _, _, _, boxes = render_page_image(_chart(gray_dots), _params(), settings)
    if tone is None:
        assert boxes == []
    else:
        assert len(boxes) == 1
        assert boxes[0][4] == ("levels" if tone == "levels" else None)


def test_levels_overlay_is_lossless_at_full_resolution():
    settings = RenderSettings(output_margin_mm=0.0)
    out, lines, mode, boxes = render_page_image(_chart(True), _params(), settings)
    encoded = MrcPageBuilder(target_dpi=600).encode_page(out, lines, boxes, mode, [], [])
    sizes = []
    for overlay in encoded["overlays"]:
        pdf = pikepdf.open(BytesIO(overlay["pdf"]))
        img = next(iter(pdf.pages[0].images.values()))
        sizes.append((int(img.Width), int(img.BitsPerComponent)))
    x0, _, x1, _, _ = boxes[0]
    assert sizes == [(int(x1) - int(x0), 4)]  # full resolution, 16 levels


def test_mostly_black_figure_is_not_taken_for_paper():
    """A small bright subject on a black ground (over 90 % black): the black is
    no paper, so neither route may wipe the figure white."""
    img = np.full((600, 900, 3), 12, np.uint8)
    cv2.circle(img, (450, 300), 60, (235, 235, 235), -1)
    cv2.circle(img, (200, 200), 30, (90, 90, 90), -1)
    out = posterize_figure(img)
    assert out[20, 20] <= 17
    assert out[300, 450] >= 238
    assert 50 <= out[200, 200] <= 130

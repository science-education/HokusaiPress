"""Book-level half-contrast binarization of folio boxes for soft-edged ink
(NDL frames): page numbers stop filling in, body text keeps the Otsu cut."""

import cv2
import numpy as np

from hokusai_press.geometry.margin import document_ink_profile
from hokusai_press.render import binarize_bw


def _page(seed: int, *, soft: bool) -> np.ndarray:
    """A text-like page: rows of short strokes. Soft = gray ink on toned paper,
    blurred (a low-resolution JPEG frame); crisp = black ink on white."""
    rng = np.random.default_rng(seed)
    paper, ink = (225, 140) if soft else (250, 20)
    img = np.full((600, 450), paper, np.uint8)
    for x in range(50, 400, 40):                 # vertical text columns
        y = 50
        while y < 540:
            h = int(rng.integers(10, 22))
            cv2.line(img, (x, y), (x, y + h), ink, 3)
            cv2.line(img, (x - 8, y + h // 2), (x + 8, y + h // 2), ink, 2)
            y += h + 14
    if soft:
        img = cv2.GaussianBlur(img, (0, 0), 1.6)
    return img


def test_profile_flags_soft_edged_book_only():
    soft = [_page(i, soft=True) for i in range(6)]
    crisp = [_page(i, soft=False) for i in range(6)]
    assert document_ink_profile(soft)[1] is True
    assert document_ink_profile(crisp)[1] is False


def test_too_few_pages_never_soft():
    assert document_ink_profile([_page(0, soft=True)])[1] is False


def test_soft_cut_thins_folio_box_only():
    page = cv2.resize(_page(1, soft=True), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    box = (80, 1000, 420, 1100)                 # a footer strip of the page
    otsu = binarize_bw(page)
    soft = binarize_bw(page, soft_edge=True, soft_boxes=[box])
    x0, y0, x1, y1 = box
    inside = np.zeros(page.shape, bool)
    inside[y0:y1, x0:x1] = True
    ink_otsu, ink_soft = (otsu[inside] == 0).mean(), (soft[inside] == 0).mean()
    assert ink_soft < 0.85 * ink_otsu           # the ramp no longer turns black
    assert ink_soft > 0.3 * ink_otsu            # strokes survive
    assert np.all(soft[otsu == 255] == 255)     # never darker than Otsu
    assert np.array_equal(soft[~inside], otsu[~inside])   # body text untouched


def test_soft_flag_without_boxes_keeps_otsu():
    page = cv2.resize(_page(1, soft=True), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    assert np.array_equal(binarize_bw(page), binarize_bw(page, soft_edge=True))


def test_soft_cut_keeps_show_through_page_white():
    """A page pulled down to the book valley keeps its ghost white."""
    ghost = np.full((800, 600), 235, np.uint8)
    cv2.putText(ghost, "ghost", (60, 400), cv2.FONT_HERSHEY_SIMPLEX, 5, 205, 12)
    bw = binarize_bw(ghost, book_valley=150, soft_edge=True, soft_boxes=[(0, 0, 600, 800)])
    assert (bw == 0).mean() == 0.0


def test_crisp_page_unchanged_without_flag():
    page = _page(2, soft=False)
    assert np.array_equal(binarize_bw(page), binarize_bw(page, soft_edge=False))

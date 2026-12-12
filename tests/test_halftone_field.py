import cv2
import numpy as np

from hokusai_press.geometry.margin import _halftone_boxes


def _boxes(binary):
    _, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return _halftone_boxes(stats, centroids, *binary.shape)


def test_screen_tint_strip_is_found():
    page = np.zeros((1400, 1000), np.uint8)
    for y in range(100, 700, 8):          # a 3x3-dot screen, 8 px pitch
        for x in range(700, 980, 8):
            page[y:y + 3, x:x + 3] = 255
    boxes = _boxes(page)
    assert len(boxes) == 1
    b = boxes[0]
    assert b.x0 < 710 and b.x1 > 970 and b.y0 < 110 and b.y1 > 690


def test_scattered_dust_of_mixed_sizes_is_not_a_screen():
    rng = np.random.default_rng(0)
    page = np.zeros((1400, 1000), np.uint8)
    for _ in range(600):                  # sparse specks, 1..6 px wide
        x, y = rng.integers(0, 990), rng.integers(0, 1390)
        s = int(rng.integers(1, 7))
        page[y:y + s, x:x + s] = 255
    assert _boxes(page) == []


def test_dense_paper_grain_is_not_a_screen():
    page = np.zeros((2800, 2000), np.uint8)
    for y in range(20, 400, 6):           # tightly packed 2x2 grain specks
        for x in range(20, 400, 6):
            page[y:y + 2, x:x + 2] = 255
    assert _boxes(page) == []

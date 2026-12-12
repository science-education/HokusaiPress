import cv2
import numpy as np

from hokusai_press.render import _warp_page


def _lines_page():
    img = np.full((400, 400, 3), 255, np.uint8)
    for x in range(40, 360, 23):          # 1 px vertical rules at 300 dpi
        img[20:380, x] = 0
    return img


def test_reduction_keeps_thin_rules_at_every_subpixel_phase():
    img = _lines_page()
    inks = []
    for shift in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        M = np.array([[0.5, 0.0, -shift * 0.5], [0.0, 0.5, 0.0]])
        out = cv2.cvtColor(_warp_page(img, M, (200, 200)), cv2.COLOR_BGR2GRAY)
        col = out[50:150].min(axis=0).astype(int)
        # every rule survives: a 1 px stroke at half scale is one 50% pixel or
        # two 75% ones, never a gap (point sampling drops every other rule)
        for x in range(40, 360, 23):
            c = int(round((x - shift) / 2))
            assert col[c - 1:c + 2].min() <= 200, (shift, x)
        inks.append(float((255 - out.astype(float)).sum()))
    # total darkness is conserved, so it cannot depend on the crop's phase
    assert max(inks) / min(inks) < 1.05


def test_unit_scale_warp_is_plain_bilinear():
    img = _lines_page()
    M = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -2.0]])
    ref = cv2.warpAffine(img, M, (400, 400), flags=cv2.INTER_LINEAR,
                         borderValue=(255, 255, 255))
    assert np.array_equal(_warp_page(img, M, (400, 400)), ref)

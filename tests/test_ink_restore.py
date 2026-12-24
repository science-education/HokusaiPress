"""Stroke edges of a page drawn well above its scan resolution: sharpened
before the cut by default, deblurred for old letterpress (ink_restore)."""

import cv2
import numpy as np

from hokusai_press.model import PageParams, RenderSettings, SourceRef
from hokusai_press.render import binarize_bw, upscale_restore


def _soft_letterpress(sigma: float) -> np.ndarray:
    """Heavy strokes with narrow counters, blurred like a soft 300 dpi scan
    drawn at 600 dpi: bars 14 px wide, 4 px apart."""
    img = np.full((300, 400), 205, np.uint8)
    for y in range(40, 260, 60):
        for x in range(40, 360, 40):
            img[y:y + 34, x:x + 14] = 40
            img[y:y + 34, x + 18:x + 32] = 40
    return cv2.GaussianBlur(img, (0, 0), sigma)


def test_deblur_reopens_counters_the_plain_cut_fills():
    gray = _soft_letterpress(3.0)
    plain = binarize_bw(gray)
    deblurred = binarize_bw(gray, restore=("deblur", 1.0))
    gap = np.s_[50:64, 55:57]          # inside the 4 px counter of the first pair
    assert (plain[gap] == 0).mean() > 0.9
    assert (deblurred[gap] == 255).mean() > 0.9
    # the strokes themselves stay
    assert (deblurred[50:64, 44:50] == 0).all()
    assert (deblurred[50:64, 62:68] == 0).all()


def test_deblur_adds_no_ink_on_bare_paper():
    rng = np.random.default_rng(0)
    gray = _soft_letterpress(3.0).astype(np.int16)
    gray = np.clip(gray + rng.normal(0, 6, gray.shape), 0, 255).astype(np.uint8)
    plain = binarize_bw(gray)
    deblurred = binarize_bw(gray, restore=("deblur", 1.0))
    assert ((deblurred == 0) & (plain == 255)).sum() < 0.001 * gray.size


def test_hand_chosen_cut_is_kept():
    gray = _soft_letterpress(3.0)
    for method in ("lighter", "darker"):
        assert np.array_equal(binarize_bw(gray, method=method),
                              binarize_bw(gray, method=method, restore=("deblur", 1.0)))


def test_restore_mode_follows_book_setting_and_upscale():
    params = PageParams(source=SourceRef(path="x.png"), dpi=300.0)
    assert upscale_restore(params, RenderSettings(target_dpi=600)) == ("sharpen", 2.0)
    assert upscale_restore(params, RenderSettings(target_dpi=600, ink_restore="deblur")) == ("deblur", 1.0)
    assert upscale_restore(PageParams(source=SourceRef(path="x.png"), dpi=600.0), RenderSettings(target_dpi=600)) is None


def test_esrgan_book_takes_no_cut_restore():
    params = PageParams(source=SourceRef(path="x.png"), dpi=300.0)
    assert upscale_restore(params, RenderSettings(target_dpi=600, ink_restore="esrgan")) is None


def test_superres_warp_lands_where_the_plain_warp_does(monkeypatch):
    """With the model replaced by plain 2x interpolation, the super-resolved
    path must put every stroke where the ordinary warp puts it (same crop,
    deskew and scale), only from a 2x copy of the shown part of the page."""
    import hokusai_press.superres as sr
    from hokusai_press.render import _warp_page, _warp_superres

    calls = []

    def fake(gray):
        calls.append(gray.shape)
        return cv2.resize(gray, (gray.shape[1] * 2, gray.shape[0] * 2), interpolation=cv2.INTER_LINEAR)

    monkeypatch.setattr(sr, "upscale2x", fake)
    img = np.full((500, 400, 3), 230, np.uint8)
    cv2.putText(img, "HOKUSAI", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 5)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    R = cv2.getRotationMatrix2D((200, 250), 1.5, 2.0)      # deskew + 300 -> 600 dpi
    R[:, 2] -= (100, 200)                                   # crop
    out_size = (560, 600)
    plain = _warp_page(img, R, out_size).astype(np.int16)
    sup = _warp_superres(img, R, out_size).astype(np.int16)
    assert sup.shape == plain.shape
    assert calls and calls[0][0] < 500 and calls[0][1] < 400   # only the shown part
    assert np.abs(sup - plain)[20:-20, 20:-20].mean() < 2.0


def test_superres_model_restores_a_soft_scan():
    """The real network (skipped without its weights): a soft 300 dpi bar
    pair comes back with the gap between the bars open."""
    import os

    import pytest

    import hokusai_press.superres as sr

    if not os.path.isfile(os.environ.get(sr.MODEL_ENV, "")):
        pytest.skip("Real-ESRGAN weights not configured")
    img = np.full((120, 160), 215, np.uint8)
    img[30:90, 40:47] = 40
    img[30:90, 50:57] = 40
    img = cv2.GaussianBlur(img, (0, 0), 1.3)
    big = sr.upscale2x(img)
    assert big.shape == (240, 320)
    assert big[120, 97] > big[120, 87] + 40          # gap (src x 48.5) lighter than bar


def test_superres_skips_blank_paper_tiles(monkeypatch):
    """Tiles of bare paper bypass the network (bicubic instead); a tile with
    ink, or ink within its overlap, still goes through it."""
    import pytest

    torch = pytest.importorskip("torch")

    import hokusai_press.superres as sr

    calls = []

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            calls.append(x.shape)
            return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")

    monkeypatch.setattr(sr, "_load", lambda: (Fake(), torch.device("cpu")))
    t = sr.TILE
    img = np.full((3 * t, 3 * t), 220, np.uint8)
    img[t + 40:t + 80, t + 40:t + 80] = 30          # ink in the centre tile only
    img[5, 5] = 30                                    # lone noise pixel: median removes it
    big = sr.upscale2x(img)
    assert big.shape == (6 * t, 6 * t)
    assert len(calls) == 1                            # just the centre tile
    assert all(s[-1] == t + 2 * sr.TILE_PAD for s in calls)
    assert big[2 * t + 120, 2 * t + 120] < 60         # the ink survives
    assert abs(int(big[20, 400]) - 220) <= 2          # bicubic paper keeps its level
    # ink inside the overlap of a neighbouring tile sends that tile through too
    img2 = np.full((2 * t, 2 * t), 220, np.uint8)
    img2[t + 2:t + 10, 40:60] = 30                    # just below the first tile's edge
    calls.clear()
    sr.upscale2x(img2)
    assert len(calls) == 2

"""2x super-resolution of a scanned page (Real-ESRGAN, RRDBNet x2).

Old letterpress scanned at about 300 dpi and drawn at 600 dpi comes out bold
under any cut of the interpolated image: its edges are blurred over several
output pixels, counters fill and a Mincho face's thin horizontals swell to
the weight of its verticals. A model trained to enlarge degraded photographs
restores the edges while it enlarges, so the cut of its output keeps the
face's own stroke contrast. RenderSettings.ink_restore "esrgan" selects it
(render.render_page_image).

The network is the published RRDBNet (Wang et al., Real-ESRGAN, BSD-3-Clause)
written out here so only PyTorch is needed. The weights are not shipped: set
HOKUSAI_ESRGAN_MODEL to the path of RealESRGAN_x2plus.pth (official release
v0.2.1). Runs on Apple MPS or CUDA when present, else on the CPU.
"""
from __future__ import annotations

import os
import threading

import numpy as np

MODEL_ENV = "HOKUSAI_ESRGAN_MODEL"
# Tile edge (input px) and the overlap read around each tile so its seams
# see the same context as the interior. Small enough that the paper around
# and between text blocks fills whole tiles (a 600 dpi page of old print:
# 20-37% of 256 px tiles), which skip the network (BLANK_DELTA).
TILE = 256
TILE_PAD = 16
# A tile (with its overlap) is blank paper when no pixel, after a 3x3 median
# against single-pixel noise, is this much darker than the page's paper
# level (its 90th percentile). Blank tiles take plain bicubic: the cut that
# follows turns their paper white either way.
BLANK_DELTA = 40

_model = None
_device = None
_lock = threading.Lock()
# One page at a time on the accelerator: render threads share the model.
_run_lock = threading.Lock()


def _build(num_in_ch: int = 12, num_feat: int = 64, num_block: int = 23, num_grow: int = 32):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class RDB(nn.Module):
        def __init__(self):
            super().__init__()
            c, g = num_feat, num_grow
            self.conv1 = nn.Conv2d(c, g, 3, 1, 1)
            self.conv2 = nn.Conv2d(c + g, g, 3, 1, 1)
            self.conv3 = nn.Conv2d(c + 2 * g, g, 3, 1, 1)
            self.conv4 = nn.Conv2d(c + 3 * g, g, 3, 1, 1)
            self.conv5 = nn.Conv2d(c + 4 * g, c, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = RDB(), RDB(), RDB()

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB() for _ in range(num_block)])
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            # x2 model: the image is folded 2x2 into channels first
            feat = self.conv_first(F.pixel_unshuffle(x, 2))
            feat = feat + self.conv_body(self.body(feat))
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    return RRDBNet()


def _load():
    global _model, _device
    with _lock:
        if _model is not None:
            return _model, _device
        import torch

        path = os.environ.get(MODEL_ENV, "")
        if not path or not os.path.isfile(path):
            raise RuntimeError(
                f"ink_restore 'esrgan' needs the Real-ESRGAN x2 weights: set {MODEL_ENV} "
                "to the path of RealESRGAN_x2plus.pth")
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("params_ema", state.get("params", state))
        net = _build()
        net.load_state_dict(state, strict=True)
        net.eval()
        if torch.backends.mps.is_available():
            dev = torch.device("mps")
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")
        if dev.type != "cpu":
            net = net.half()
        _model, _device = net.to(dev), dev
        return _model, _device


def upscale2x(gray: np.ndarray) -> np.ndarray:
    """2x super-resolved copy of a uint8 grayscale page (tiled, seamless).

    Tiles of blank paper are enlarged bicubically instead (BLANK_DELTA)."""
    import cv2
    import torch

    net, dev = _load()
    dtype = next(net.parameters()).dtype
    h, w = gray.shape[:2]
    out = np.empty((2 * h, 2 * w), np.uint8)
    paper = float(np.percentile(gray, 90))
    ink = cv2.medianBlur(gray, 3) < paper - BLANK_DELTA
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            y0, x0 = max(0, y - TILE_PAD), max(0, x - TILE_PAD)
            y1, x1 = min(h, y + TILE + TILE_PAD), min(w, x + TILE + TILE_PAD)
            tile = gray[y0:y1, x0:x1]
            if not ink[y0:y1, x0:x1].any():
                # same pixel-centre convention as the network's output
                r = cv2.resize(tile, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            else:
                # Every tile is fed at one fixed size: a new input shape makes
                # the accelerator build a new graph, which costs far more than
                # the padding (edge pixels repeated; their output is discarded).
                full = TILE + 2 * TILE_PAD
                tile = np.pad(tile, ((0, full - tile.shape[0]), (0, full - tile.shape[1])), mode="edge")
                t = torch.from_numpy(tile.astype(np.float32) / 255.0)[None, None].expand(1, 3, -1, -1)
                with _run_lock, torch.no_grad():
                    r = net(t.to(dev, dtype)).float().mean(1)[0].clamp_(0.0, 1.0).cpu().numpy()
                r = (r * 255.0 + 0.5).astype(np.uint8)
            ty, tx = 2 * (y - y0), 2 * (x - x0)
            th, tw = 2 * (min(h, y + TILE) - y), 2 * (min(w, x + TILE) - x)
            out[2 * y:2 * y + th, 2 * x:2 * x + tw] = r[ty:ty + th, tx:tx + tw]
    return out

"""Bit-for-bit parity, edge-case, fallback, and benchmark tests for Rust core."""

from __future__ import annotations

import time
import cv2
import numpy as np
import pytest

from hokusai_press import _rust_core
from hokusai_press.mrc import _despeckle_bilevel, _GLOBAL_DESPECKLE_MIN_PX
from hokusai_press.pdf_export.backend import _encode_g4_stream


def _opencv_despeckle_ref(binary: np.ndarray, max_area: int, max_dim: int) -> np.ndarray:
    """Reference 8-connected despeckle using OpenCV connectedComponentsWithStats."""
    if binary.size == 0 or max_area <= 0 or max_dim <= 0:
        return binary.copy()
    ink = (binary == 0).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    out = binary.copy()
    if n_labels > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        ws = stats[:, cv2.CC_STAT_WIDTH]
        hs = stats[:, cv2.CC_STAT_HEIGHT]
        drop = (areas <= max_area) & (ws <= max_dim) & (hs <= max_dim)
        drop[0] = False
        if drop.any():
            out[drop[labels]] = 255
    return out


@pytest.mark.skipif(not _rust_core.is_available(), reason="hokusai_core not built")
class TestRustCoreParity:
    def test_despeckle_random_masks(self):
        rng = np.random.default_rng(42)
        for h, w, density, max_area, max_dim in [
            (64, 64, 0.05, 7, 10),
            (127, 131, 0.15, 7, 131),
            (200, 300, 0.25, 12, 6),
            (100, 200, 0.45, 25, 50),
            (600, 600, 0.10, 7, 600),  # above PAR_THRESHOLD
            (512, 600, 0.35, 15, 8),   # above PAR_THRESHOLD, dense
        ]:
            binary = np.where(rng.random((h, w)) < density, 0, 255).astype(np.uint8)
            orig = binary.copy()
            got = _rust_core.despeckle_bilevel(binary, max_area, max_dim, inplace=False)
            exp = _opencv_despeckle_ref(orig, max_area, max_dim)
            np.testing.assert_array_equal(binary, orig)  # input untouched
            np.testing.assert_array_equal(got, exp)

    def test_despeckle_diagonal_u_and_spiral_components(self):
        # Diagonal 8-connected chain of length 8.
        diag = np.full((12, 12), 255, dtype=np.uint8)
        for i in range(8):
            diag[2 + i, 2 + i] = 0
        np.testing.assert_array_equal(
            _rust_core.despeckle_bilevel(diag, 7, 20),
            _opencv_despeckle_ref(diag, 7, 20),
        )
        np.testing.assert_array_equal(
            _rust_core.despeckle_bilevel(diag, 8, 20),
            np.full_like(diag, 255),
        )

        # U-shaped component: left and right arms merge only at the bottom row.
        ushape = np.full((10, 12), 255, dtype=np.uint8)
        ushape[1:8, 2] = 0
        ushape[1:8, 9] = 0
        ushape[8, 2:10] = 0
        # Total area = 7 + 7 + 8 = 22, bbox = 8x8.
        np.testing.assert_array_equal(
            _rust_core.despeckle_bilevel(ushape, 21, 10),
            ushape,
        )
        np.testing.assert_array_equal(
            _rust_core.despeckle_bilevel(ushape, 22, 8),
            np.full_like(ushape, 255),
        )
        np.testing.assert_array_equal(
            _rust_core.despeckle_bilevel(ushape, 22, 7),
            ushape,
        )

        # Spiral component testing repeated union-find merges and sliding pointer backup.
        spiral = np.full((25, 25), 255, dtype=np.uint8)
        top, bottom, left, right = 1, 23, 1, 23
        while top < bottom and left < right:
            spiral[top, left:right + 1] = 0
            spiral[top:bottom + 1, right] = 0
            spiral[bottom, left:right + 1] = 0
            spiral[top + 2:bottom + 1, left] = 0
            top += 2
            left += 2
            bottom -= 2
            right -= 2
        for max_area in (10, 500, 1000):
            np.testing.assert_array_equal(
                _rust_core.despeckle_bilevel(spiral, max_area, 30),
                _opencv_despeckle_ref(spiral, max_area, 30),
            )

    def test_despeckle_sliding_pointer_multi_branch(self):
        # Single wide run on row 0 touching multiple disjoint runs on row 1.
        img = np.full((4, 20), 255, dtype=np.uint8)
        img[0, 1:19] = 0
        img[1, 1:3] = 0
        img[1, 5:7] = 0
        img[1, 9:11] = 0
        img[1, 13:15] = 0
        img[1, 17:19] = 0
        # Also test reverse: multiple runs on row 2 touching one wide run on row 3.
        img[2, 2:4] = 0
        img[2, 8:10] = 0
        img[2, 16:18] = 0
        img[3, 1:19] = 0
        for max_area in (10, 30, 60):
            np.testing.assert_array_equal(
                _rust_core.despeckle_bilevel(img, max_area, 30),
                _opencv_despeckle_ref(img, max_area, 30),
            )

    def test_despeckle_edge_cases(self):
        # Empty / all-white / all-black / 1x1 / non-255 paper values.
        for arr in [
            np.empty((0, 10), dtype=np.uint8),
            np.empty((10, 0), dtype=np.uint8),
            np.full((1, 1), 0, dtype=np.uint8),
            np.full((1, 1), 255, dtype=np.uint8),
            np.full((32, 32), 255, dtype=np.uint8),
            np.full((32, 32), 0, dtype=np.uint8),
        ]:
            np.testing.assert_array_equal(
                _rust_core.despeckle_bilevel(arr, 7, 32),
                _opencv_despeckle_ref(arr, 7, 32),
            )

        # Boundary: area == max_area and dim == max_dim.
        box = np.full((10, 10), 255, dtype=np.uint8)
        box[2:5, 3:6] = 0  # 3x3 = 9 pixels
        np.testing.assert_array_equal(_rust_core.despeckle_bilevel(box, 8, 3), box)
        np.testing.assert_array_equal(_rust_core.despeckle_bilevel(box, 9, 2), box)
        np.testing.assert_array_equal(
            _rust_core.despeckle_bilevel(box, 9, 3),
            np.full_like(box, 255),
        )

        # Non-contiguous slice input.
        big = np.full((40, 40), 255, dtype=np.uint8)
        big[5:10:2, 5:10:2] = 0
        view = big[::2, ::2]
        assert not view.flags.c_contiguous
        np.testing.assert_array_equal(
            _rust_core.despeckle_bilevel(view, 7, 40),
            _opencv_despeckle_ref(view, 7, 40),
        )

        # In-place mode mutates directly.
        inp = np.full((8, 8), 255, dtype=np.uint8)
        inp[1, 1] = 0
        ret = _rust_core.despeckle_bilevel(inp, 1, 1, inplace=True)
        assert ret is inp
        assert inp[1, 1] == 255

        # Non-255 paper bytes remain untouched unless part of dropped ink run.
        mixed = np.full((6, 6), 128, dtype=np.uint8)
        mixed[2, 2] = 0
        got = _rust_core.despeckle_bilevel(mixed, 1, 1)
        assert got[2, 2] == 255
        assert got[0, 0] == 128

    def test_pack_bilevel_bits_parity(self):
        rng = np.random.default_rng(123)
        widths = list(range(1, 34)) + [257, 3500]
        for w in widths:
            h = 80 if w == 3500 else 17  # 80*3500=280_000 exercises rayon path
            # Mix 0 and arbitrary nonzero values (1, 127, 128, 255).
            vals = np.array([0, 1, 127, 128, 255], dtype=np.uint8)
            img = vals[rng.integers(0, len(vals), size=(h, w))]
            got = _rust_core.pack_bilevel_bits(img)
            exp = np.packbits(img > 0, axis=1).tobytes()
            assert got == exp, f"mismatch for shape=({h}, {w})"

        # Non-contiguous view.
        base = rng.choice(np.array([0, 255], dtype=np.uint8), size=(30, 50))
        view = base[:, ::2]
        assert not view.flags.c_contiguous
        assert _rust_core.pack_bilevel_bits(view) == np.packbits(view > 0, axis=1).tobytes()

        # Empty arrays.
        assert _rust_core.pack_bilevel_bits(np.empty((0, 16), dtype=np.uint8)) == b""
        assert _rust_core.pack_bilevel_bits(np.empty((16, 0), dtype=np.uint8)) == b""

    def test_binarize_and_despeckle_parity(self):
        rng = np.random.default_rng(7)
        for h, w, thr, max_area, max_dim in [
            (50, 75, 127, 7, 10),
            (120, 180, 0, 5, 180),
            (120, 180, 255, 5, 180),
            (600, 500, 180, 7, 600),  # above PAR_THRESHOLD
        ]:
            gray = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
            got = _rust_core.binarize_and_despeckle(gray, thr, max_area, max_dim)
            binary_ref = np.where(gray > thr, 255, 0).astype(np.uint8)
            exp = _opencv_despeckle_ref(binary_ref, max_area, max_dim)
            np.testing.assert_array_equal(got, exp)

        # In-place aliasing (out is gray).
        gray = rng.integers(0, 256, size=(600, 500), dtype=np.uint8)
        ref = _opencv_despeckle_ref(
            np.where(gray > 140, 255, 0).astype(np.uint8), 7, 600
        )
        ret = _rust_core.binarize_and_despeckle(gray, 140, 7, 600, out=gray)
        assert ret is gray
        np.testing.assert_array_equal(gray, ref)

    def test_mrc_despeckle_and_g4_fallback_parity(self, monkeypatch):
        rng = np.random.default_rng(99)
        binary = np.where(rng.random((200, 250)) < 0.08, 0, 255).astype(np.uint8)

        out_rust = _despeckle_bilevel(binary)
        g4_rust = _encode_g4_stream(binary)

        monkeypatch.setattr(_rust_core, "is_available", lambda: False)
        out_py = _despeckle_bilevel(binary)
        g4_py = _encode_g4_stream(binary)

        np.testing.assert_array_equal(out_rust, out_py)
        np.testing.assert_array_equal(
            out_rust,
            _opencv_despeckle_ref(binary, _GLOBAL_DESPECKLE_MIN_PX - 1, max(binary.shape)),
        )
        assert g4_rust.data == g4_py.data

    def test_microbenchmark_600dpi_page(self):
        rng = np.random.default_rng(2026)
        h, w = 5000, 3500
        # Realistic page: ~4% dark strokes/bars + scattered 1px/2px grain specks.
        page = np.full((h, w), 255, dtype=np.uint8)
        for y in range(200, h - 200, 60):
            page[y:y + 18, 250:w - 250] = 0
            # Punch word gaps
            for x in range(300, w - 300, 140):
                page[y:y + 18, x:x + 18] = 255
        speck_mask = rng.random((h, w)) < 0.002
        page[speck_mask] = 0

        # Warmup
        ref_d = _opencv_despeckle_ref(page, 7, max(h, w))
        rust_d = _rust_core.despeckle_bilevel(page, 7, max(h, w), inplace=False)
        np.testing.assert_array_equal(rust_d, ref_d)

        ref_p = np.packbits(page > 0, axis=1).tobytes()
        rust_p = _rust_core.pack_bilevel_bits(page)
        assert rust_p == ref_p

        t0 = time.perf_counter()
        _opencv_despeckle_ref(page, 7, max(h, w))
        t_cv = time.perf_counter() - t0

        t0 = time.perf_counter()
        _rust_core.despeckle_bilevel(page, 7, max(h, w), inplace=False)
        t_rs_copy = time.perf_counter() - t0

        work = page.copy()
        t0 = time.perf_counter()
        _rust_core.despeckle_bilevel(work, 7, max(h, w), inplace=True)
        t_rs_inplace = time.perf_counter() - t0

        t0 = time.perf_counter()
        np.packbits(page > 0, axis=1).tobytes()
        t_np_pack = time.perf_counter() - t0

        t0 = time.perf_counter()
        _rust_core.pack_bilevel_bits(page)
        t_rs_pack = time.perf_counter() - t0

        print(
            f"\n[600 DPI {h}x{w} micro-benchmark]\n"
            f"  despeckle OpenCV:        {t_cv * 1e3:7.2f} ms\n"
            f"  despeckle Rust (copy):   {t_rs_copy * 1e3:7.2f} ms ({t_cv / t_rs_copy:.2f}x)\n"
            f"  despeckle Rust (inplace):{t_rs_inplace * 1e3:7.2f} ms ({t_cv / t_rs_inplace:.2f}x)\n"
            f"  packbits NumPy:          {t_np_pack * 1e3:7.2f} ms\n"
            f"  packbits Rust:           {t_rs_pack * 1e3:7.2f} ms ({t_np_pack / t_rs_pack:.2f}x)"
        )

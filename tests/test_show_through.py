import cv2
import numpy as np

from hokusai_press.model import Box, Deskew, Margin, PageParams, ShowThrough, SourceRef
from hokusai_press.show_through import estimate_document, remove_show_through

H, W, DPI = 800, 600, 150.0
K = (0.10, 0.12, 0.15)


def _text_page(seed: int, color=(0, 0, 0)) -> np.ndarray:
    """White page with rows of word-like blocks and one colored label."""
    rng = np.random.default_rng(seed)
    page = np.full((H, W, 3), 255, np.uint8)
    y = 60
    while y < H - 80:
        x = int(rng.integers(50, 90))
        while x < W - 80:
            w = int(rng.integers(12, 60))
            page[y:y + 10, x:x + w] = color
            x += w + int(rng.integers(8, 24))
        y += int(rng.integers(20, 40))
    label_color = tuple(int(c) for c in rng.integers(0, 120, 3))
    page[100:150, 300:520] = label_color
    return page


def _with_ghost(clean: np.ndarray, verso: np.ndarray, dx: int, dy: int) -> np.ndarray:
    ink = 255.0 - verso[:, ::-1].astype(np.float32)
    ink = cv2.warpAffine(ink, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H))
    ink = cv2.GaussianBlur(ink, (0, 0), 1.5)
    return np.clip(clean.astype(np.float32) - ink * np.float32(K), 0, 255).astype(np.uint8)


def _params(i: int) -> PageParams:
    return PageParams(source=SourceRef(path="book.pdf", page_index=i), dpi=DPI,
                      deskew=Deskew(), margin=Margin(content=Box(40, 40, 520, 720)))


def _recto_clean() -> np.ndarray:
    recto = _text_page(1)
    # a pale printed panel of the recto's own: must survive the subtraction
    recto[500:700, 80:520] = np.minimum(recto[500:700, 80:520], np.uint8([200, 228, 238]))
    return recto


def test_ghost_from_the_verso_is_measured_and_removed():
    clean = _recto_clean()
    verso = _text_page(2)
    scanned = _with_ghost(clean, verso, dx=6, dy=-4)
    pages = [_params(0), _params(1)]
    images = [scanned, verso]

    assert estimate_document(pages, lambda i: images[i]) >= 1
    show = pages[0].show_through
    assert show is not None and show.verso == 1
    assert abs(show.dx - 6) <= 2 and abs(show.dy + 4) <= 2
    assert all(abs(k - t) < 0.05 for k, t in zip(show.k, K))

    out = remove_show_through(scanned, verso, show, DPI)
    own = cv2.dilate((cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY) < 150).astype(np.uint8),
                     np.ones((7, 7), np.uint8)) > 0
    before = np.abs(scanned.astype(int) - clean)[~own]
    after = np.abs(out.astype(int) - clean)[~own]
    assert after.mean() < 0.3 * before.mean()
    assert np.percentile(after, 99) <= 10
    # the panel keeps its tint (not lifted to paper)
    panel = out[560:640, 100:500].reshape(-1, 3)
    assert np.median(panel, axis=0)[0] < 215
    # the recto's own print is untouched
    assert np.array_equal(out[own & (cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY) < 50)],
                          scanned[own & (cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY) < 50)])


def test_unrelated_neighbour_is_not_taken_for_a_verso():
    pages = [_params(0), _params(1)]
    images = [_recto_clean(), _text_page(3)]
    estimate_document(pages, lambda i: images[i])
    assert pages[0].show_through is None and pages[1].show_through is None


def test_pages_that_are_not_scan_neighbours_are_not_paired():
    clean = _recto_clean()
    verso = _text_page(2)
    pages = [_params(0), _params(5)]
    images = [_with_ghost(clean, verso, 0, 0), verso]
    estimate_document(pages, lambda i: images[i])
    assert pages[0].show_through is None


def test_show_through_round_trips_through_the_store(tmp_path):
    from hokusai_press.store import Store

    store = Store(str(tmp_path / "db.sqlite"))
    try:
        params = _params(0)
        params.show_through = ShowThrough(verso=1, angle_deg=0.1, dx=2.5, dy=-1.0,
                                          k=(0.1, 0.2, 0.3), response=0.12)
        store.upsert_page("book.pdf", 0, params)
        store.upsert_page("book.pdf", 1, _params(1))
        rows = {r.page_index: r.params for r in store.list_pages("book.pdf")}
    finally:
        store.close()
    assert rows[0].show_through == params.show_through
    assert rows[1].show_through is None


def test_render_applies_the_stored_ghost_only_with_a_verso():
    from hokusai_press.model import RenderSettings
    from hokusai_press.render import render_page_image

    clean = _recto_clean()
    verso = _text_page(2)
    scanned = _with_ghost(clean, verso, 0, 0)
    params = _params(0)
    params.show_through = ShowThrough(verso=1, k=K, response=0.2)
    settings = RenderSettings()
    with_verso = render_page_image(scanned, params, settings, verso)[0]
    without = render_page_image(scanned, params, settings)[0]
    params.show_through = None
    plain = render_page_image(scanned, params, settings)[0]
    assert np.array_equal(without, plain)
    assert not np.array_equal(with_verso, plain)


def test_grayscale_scans_are_handled():
    clean = cv2.cvtColor(_recto_clean(), cv2.COLOR_BGR2GRAY)
    verso = cv2.cvtColor(_text_page(2), cv2.COLOR_BGR2GRAY)
    scanned = cv2.cvtColor(_with_ghost(cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR),
                                       cv2.cvtColor(verso, cv2.COLOR_GRAY2BGR), 0, 0),
                           cv2.COLOR_BGR2GRAY)
    pages = [_params(0), _params(1)]
    images = [scanned, verso]
    estimate_document(pages, lambda i: images[i])
    show = pages[0].show_through
    assert show is not None
    out = remove_show_through(scanned, verso, show, DPI)
    assert out.shape == scanned.shape
    paper = cv2.dilate((clean < 150).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    after = np.abs(out.astype(int) - clean)[paper]
    assert after.mean() < 0.3 * np.abs(scanned.astype(int) - clean)[paper].mean()

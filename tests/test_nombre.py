import pytest

from hokusai_press import nombre
from hokusai_press.model import (
    Box,
    Flag,
    Margin,
    PageParams,
    Region,
    RegionKind,
    SourceRef,
)


# ---- parsing -------------------------------------------------------------

def test_parse_arabic_halfwidth_and_fullwidth():
    assert nombre.parse_numeral("12") == 12
    assert nombre.parse_numeral("１２３") == 123
    assert nombre.parse_numeral(" 7 ") == 7


def test_parse_kanji_positional_and_structured():
    assert nombre.parse_numeral("一二三") == 123
    assert nombre.parse_numeral("十二") == 12
    assert nombre.parse_numeral("二百五") == 205
    assert nombre.parse_numeral("〇") == 0


def test_parse_roman():
    assert nombre.parse_roman("i") == 1
    assert nombre.parse_roman("iv") == 4
    assert nombre.parse_roman("viii") == 8
    assert nombre.parse_roman("xii") == 12
    assert nombre.parse_roman("Xl") == 40       # case-insensitive
    assert nombre.parse_roman("hello") is None


def test_parse_rejects_non_numbers():
    assert nombre.parse_numeral("はじめに") is None
    assert nombre.parse_numeral("") is None
    assert nombre.parse_numeral("1234567") is None     # too long for a nombre


# ---- resolution helpers --------------------------------------------------

def _num_box(h):                  # a box centered in the bottom band
    return Box(480, h * 0.95, 520, h * 0.95 + 24)


def _box_at(xc, yc, w=1000, h=1000):
    return Box(xc - 15, yc - 10, xc + 15, yc + 10)


def _page(idx, *, text=None, h=1000, body=True, extra=None):
    regions = []
    if body:
        regions.append(Region(kind=RegionKind.TEXT, box=Box(100, 400, 900, 430),
                              ocr_text="本文のテキスト行", source="dbnet"))
    if text is not None:
        regions.append(Region(kind=RegionKind.TEXT, box=_num_box(h),
                               ocr_text=text, source="dbnet"))
    if extra is not None:         # an extra (band) token, e.g. a running header
        box, t = extra
        regions.append(Region(kind=RegionKind.TEXT, box=box, ocr_text=t,
                               source="dbnet"))
    return PageParams(
        source=SourceRef(path="x.pdf", page_index=idx),
        margin=Margin(content=Box(80, 80, 920, 920), confidence=0.8),
        regions=regions,
    )


# ---- robust resolution ---------------------------------------------------

def test_resolve_arabic_run_sets_numbers():
    # a clean body run 1..10 (offset 0 from index)
    pages = [_page(i, text=str(i + 1)) for i in range(10)]
    warnings = nombre.resolve(pages, [1000] * 10, [1000] * 10)
    assert [p.page_number for p in pages] == list(range(1, 11))
    assert warnings == []
    assert all(p.margin.nombre_box is not None for p in pages)


def test_resolve_unnumbered_front_matter_stays_none():
    # 3 unnumbered front-matter pages, then body 1..8
    pages = [_page(i, text=None) for i in range(3)]
    pages += [_page(3 + i, text=str(i + 1)) for i in range(8)]
    nombre.resolve(pages, [1000] * len(pages), [1000] * len(pages))
    assert [p.page_number for p in pages[:3]] == [None, None, None]
    assert [p.page_number for p in pages[3:]] == list(range(1, 9))


def test_fused_header_digits_recovered():
    from hokusai_press.model import Box, Region, RegionKind
    from hokusai_press.nombre import _fused_digit_candidates

    # page number fused with the running header into one region
    r = Region(kind=RegionKind.TEXT, box=Box(100, 80, 700, 130),
               ocr_text="112第3部")
    cands = _fused_digit_candidates(r, 1000)
    assert 112 in [v for v, _ in cands]
    sub = next(b for v, b in cands if v == 112)
    assert sub.x0 == 100 and sub.x1 < 700      # sub-box hugs the left edge
    # a region with no edge digits yields nothing
    r2 = Region(kind=RegionKind.TEXT, box=Box(0, 0, 100, 20), ocr_text="第6章")
    assert _fused_digit_candidates(r2, 1000) == []


def test_resolve_roman_front_matter_then_arabic_body():
    roman = ["i", "ii", "iii", "iv", "v"]
    pages = [_page(i, text=roman[i]) for i in range(5)]
    pages += [_page(5 + i, text=str(i + 1)) for i in range(8)]
    nombre.resolve(pages, [1000] * len(pages), [1000] * len(pages))
    assert [p.page_number for p in pages[:5]] == [1, 2, 3, 4, 5]   # roman run
    assert [p.page_number for p in pages[5:]] == list(range(1, 9))  # arabic run


def test_resolve_rejects_running_header_and_stray_zero():
    # body run 1..10, but every page also has a running header "11" (a chapter
    # number), and one page has a stray "0". Neither must be taken as the nombre.
    pages = []
    for i in range(10):
        header = (Box(60, 30, 100, 54), "11")   # constant header, top band
        pages.append(_page(i, text=str(i + 1), extra=header))
    pages[4].regions.append(Region(kind=RegionKind.TEXT, box=_num_box(1000),
                                   ocr_text="0", source="dbnet"))
    warnings = nombre.resolve(pages, [1000] * 10, [1000] * 10)
    assert [p.page_number for p in pages] == list(range(1, 11))  # clean
    assert warnings == []                                        # no false gap


def test_resolve_warns_on_real_missing_pages():
    # body numbered 1..6 then jumps to 10..13 with contiguous indices => pages
    # 7,8,9 are physically missing (an offset shift between two supported runs).
    nums = [1, 2, 3, 4, 5, 6, 10, 11, 12, 13]
    pages = [_page(i, text=str(nums[i])) for i in range(len(nums))]
    warnings = nombre.resolve(pages, [1000] * len(nums), [1000] * len(nums))
    assert any("missing" in w for w in warnings)
    assert any(Flag.PAGE_NUMBER_GAP in p.flags for p in pages) or warnings


def test_resolve_clears_stale_nombre_on_unread_pages():
    # body run 1..10, but one page's number is unread; its (wrong) geometric
    # nombre box must be cleared, not left pointing at a stray spot.
    pages = [_page(i, text=str(i + 1)) for i in range(10)]
    pages[4].regions = [r for r in pages[4].regions if r.ocr_text != "5"]  # unread
    pages[4].margin.nombre_box = Box(900, 50, 950, 80)   # stale geometric guess
    nombre.resolve(pages, [1000] * 10, [1000] * 10)
    assert pages[4].page_number is None
    assert pages[4].margin.nombre_box is None            # stale box cleared


def test_resolve_no_numbers_leaves_pages_untouched():
    pages = [_page(i, text=None) for i in range(4)]
    assert nombre.resolve(pages, [1000] * 4, [1000] * 4) == []
    assert all(p.page_number is None for p in pages)


def test_resolve_position_model_accepts_alternating_corners():
    pages = []
    for i in range(20):
        xc = 850 if i % 2 == 0 else 80
        extra = (Box(470, 945, 500, 965), "40")  # centered distractor
        p = _page(i, text=None, extra=extra)
        p.regions.append(Region(kind=RegionKind.TEXT,
                                box=_box_at(xc, 950),
                                ocr_text=str(i + 1), source="dbnet"))
        pages.append(p)

    warnings = nombre.resolve(pages, [1000] * 20, [1000] * 20)

    assert warnings == []
    assert [p.page_number for p in pages] == list(range(1, 21))
    assert pages[0].margin.nombre_box.x0 > 800
    assert pages[1].margin.nombre_box.x1 < 120


def test_resolve_position_model_accepts_centered_layout():
    pages = []
    for i in range(20):
        p = _page(i, text=None)
        p.regions.append(Region(kind=RegionKind.TEXT,
                                box=_box_at(500, 950),
                                ocr_text=str(i + 1), source="dbnet"))
        pages.append(p)

    nombre.resolve(pages, [1000] * 20, [1000] * 20)

    assert [p.page_number for p in pages] == list(range(1, 21))
    assert all(480 <= p.margin.nombre_box.x0 <= 520 for p in pages)


def test_resolve_position_model_rejects_off_position_table_cluster():
    pages = []
    for i in range(20):
        p = _page(i, text=None)
        p.regions.append(Region(kind=RegionKind.TEXT,
                                box=_box_at(500, 950),
                                ocr_text=str(i + 1), source="dbnet"))
        p.regions.append(Region(kind=RegionKind.TEXT,
                                box=_box_at(160, 920),
                                ocr_text=str(i + 1), source="dbnet"))
        pages.append(p)

    nombre.resolve(pages, [1000] * 20, [1000] * 20)

    assert [p.page_number for p in pages] == list(range(1, 21))
    assert all(480 <= p.margin.nombre_box.x0 <= 520 for p in pages)


def test_resolve_position_model_corrects_ocr_misread_to_expected_number():
    pages = []
    for i in range(20):
        text = "14" if i == 9 else str(i + 1)
        p = _page(i, text=None)
        p.regions.append(Region(kind=RegionKind.TEXT,
                                box=_box_at(500, 950),
                                ocr_text=text, source="dbnet"))
        pages.append(p)

    warnings = nombre.resolve(pages, [1000] * 20, [1000] * 20)

    assert pages[9].page_number == 10
    assert pages[9].nombre_text == "14"
    assert warnings == []


def test_resolve_position_model_preserves_genuine_gap_warning():
    nums = list(range(1, 11)) + list(range(14, 24))
    pages = []
    for i, n in enumerate(nums):
        p = _page(i, text=None)
        p.regions.append(Region(kind=RegionKind.TEXT,
                                box=_box_at(500, 950),
                                ocr_text=str(n), source="dbnet"))
        pages.append(p)

    warnings = nombre.resolve(pages, [1000] * 20, [1000] * 20)

    assert any("missing" in w for w in warnings)
    assert any(Flag.PAGE_NUMBER_GAP in p.flags for p in pages)


def test_page_number_gap_warning_names_the_pdf_page():
    from hokusai_press.nombre import _gap_warnings
    w = _gap_warnings([(10, "arabic", 11), (20, "arabic", 40)], {})
    assert w == ["p21: page number 11 -> 40 (~19 page(s) may be missing)"]


def test_resolve_partial_pages_late_slice_and_non_contiguous():
    # C13/A2: --pages in the second half of a book (e.g. 101..104 -> indices 100..103)
    # and non-contiguous pages (e.g. 1,3,5,7 -> indices 0,2,4,6) must vote with
    # true page_index and not reject numbers > len(pages) + 50.
    late_pages = [_page(100 + k, text=str(101 + k)) for k in range(4)]
    warnings = nombre.resolve(late_pages, [1000] * 4, [1000] * 4)
    assert warnings == []
    assert [p.page_number for p in late_pages] == [101, 102, 103, 104]

    sparse_indices = [0, 2, 4, 6]
    sparse_pages = [_page(idx, text=str(idx + 1)) for idx in sparse_indices]
    warnings = nombre.resolve(sparse_pages, [1000] * 4, [1000] * 4)
    assert warnings == []
    assert [p.page_number for p in sparse_pages] == [1, 3, 5, 7]


def test_resolve_position_model_partial_late_pages_misread_and_similarity():
    # C13/A2: position-model Pass 1, Pass 2 (bracketed misread recovery), and
    # Pass 2.5 (similarity rescue) must all use p.source.page_index + dom_offset.
    pages = []
    for k in range(20):
        idx = 200 + k
        expected = idx + 1
        if k == 9:
            text = "214"        # Pass 2: bracketed OCR numeric misread (<= max_v)
        elif k == 14:
            text = "215."       # Pass 2.5: unparsed token similar to "215"
        else:
            text = str(expected)
        p = _page(idx, text=None)
        p.regions.append(Region(kind=RegionKind.TEXT,
                                box=_box_at(500, 950),
                                ocr_text=text, source="dbnet"))
        pages.append(p)

    warnings = nombre.resolve(pages, [1000] * 20, [1000] * 20)
    assert warnings == []
    assert [p.page_number for p in pages] == [201 + k for k in range(20)]



def test_infer_runs_rebuilds_only_bracketed_numeric_holes():
    pages = [_page(i) for i in range(26)]
    for i in (1, 2, 4, 10, 23, 24, 25):
        pages[i].page_number = i + 1
        pages[i].margin.nombre_source = "folio"
    pages[5].blank = True
    # an unlocated Roman reading inside an Arabic run is a misread mark
    # (img20261121_0018 p19: a chapter-title page read as "i"): overridden
    pages[6].page_number, pages[6].nombre_text = 4, "iv"
    pages[7].margin.nombre_source = "manual"
    expected = {3: 4, 6: 7, 8: 9, 9: 10}
    assert nombre.infer_folio_runs(pages[::-1]) == expected
    assert nombre.infer_folio_runs(pages) == expected
    assert all(pages[i].margin.nombre_box is None for i in expected)
    pages[10].page_number = None
    assert nombre.infer_folio_runs(pages) == {}
    assert all(pages[i].page_number is None for i in expected)


def test_infer_runs_keeps_located_roman_front_matter():
    pages = [_page(i) for i in range(12)]
    pages[0].page_number, pages[0].nombre_text = 1, "i"
    pages[0].page_number_source = "folio_roman"
    for i in range(2, 12, 2):
        pages[i].page_number = i - 1
        pages[i].margin.nombre_source = "folio"
    for i in range(3, 12, 2):
        pages[i].page_number = i - 1
        pages[i].margin.nombre_source = "folio"
    nombre.infer_folio_runs(pages)
    assert (pages[0].page_number, pages[0].nombre_text) == (1, "i")


def test_number_source_roundtrip_and_legacy_page():
    import json
    from hokusai_press.model import Document

    page = _page(3)
    page.page_number = 4
    page.page_number_source = "inferred"
    doc = Document(source_path="x.pdf", pages=[page])
    restored = Document.from_json(doc.to_json()).pages[0]
    assert (restored.page_number, restored.page_number_source) == (4, "inferred")
    legacy = json.loads(doc.to_json())
    del legacy["pages"][0]["page_number_source"]
    legacy["pages"][0]["margin"]["nombre_source"] = "folio"
    assert Document.from_json(json.dumps(legacy)).pages[0].page_number_source == "folio"


def test_inverted_tab_consensus_needs_both_parities_and_rejects_outlier():
    import numpy as np
    from hokusai_press.nombre_reader import _read_inverted_tabs

    class Reader:
        def __init__(self, values):
            self.values = iter(values)

        def predict(self, crop, method):
            return str(next(self.values)), .99

    tab = np.full((40, 30), 120, dtype=np.uint8)
    tab[12:28, 13:18] = 255
    pages = [_page(i) for i in range(12)]
    records = [(p, tab, 0, (0, 0, 30, 40), False, []) for p in pages]
    assert _read_inverted_tabs(records[::2], Reader(range(1, 13, 2)), 30) == 0
    assert _read_inverted_tabs(records, Reader([*range(1, 12), 20]), 30) == 11
    assert pages[10].page_number_source == "inverted_folio"
    assert pages[11].page_number is None


def test_folio_token_blur_can_recover_from_opencv_error(monkeypatch):
    import cv2
    import numpy as np
    from hokusai_press.nombre_reader import _blur_folio_token

    page = np.random.default_rng(0).integers(0, 256, (20, 40), dtype=np.uint8)
    token = page[2:16, 10:28]
    expected = cv2.GaussianBlur(token, (3, 3), 0)

    def fail(*args, **kwargs):
        raise cv2.error("Unknown C++ exception from OpenCV code")

    monkeypatch.setattr(cv2, "GaussianBlur", fail)
    np.testing.assert_array_equal(_blur_folio_token(token), expected)


@pytest.mark.parametrize("method", ["otsu", "adaptive_gaussian"])
def test_folio_recognizer_tensor_survives_gaussian_blur_exception(method, monkeypatch, caplog):
    import cv2
    import numpy as np
    from hokusai_press.nombre_reader import _image_to_tensor

    band = np.full((36, 80), 235, dtype=np.uint8)
    band[12:25, 22:25] = 25
    crop = band[4:32, 12:44]
    expected = _image_to_tensor(crop, method)
    assert expected.min() < expected.max()

    def fail(gray, kernel, sigma):
        assert gray.strides == (80, 1)
        assert kernel == (3, 3) and sigma == 0
        raise cv2.error("Unknown C++ exception from OpenCV code")

    monkeypatch.setattr(cv2, "GaussianBlur", fail)
    actual = _image_to_tensor(crop, method, page_label="scan.pdf p12")

    np.testing.assert_array_equal(actual, expected)
    assert f"scan.pdf p12 ({method} binarization): using NumPy for folio GaussianBlur" in caplog.text
    assert "shape=(28, 32), dtype=uint8, strides=(80, 1)" in caplog.text

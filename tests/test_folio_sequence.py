from itertools import product

import numpy as np
import pytest

from hokusai_press.nombre_reader import (
    CHARSET,
    _SequenceCandidate,
    _additional_folio_regions,
    _best_folio_shifts,
    _ctc_decode,
    _ctc_string_probability,
    _detect_band_tokens,
    _folio_region,
    _folio_separated_from_body,
    _preserved_folio_candidate,
    _previous_arabic_folio,
)
from hokusai_press.model import Box, Margin, PageParams, SourceRef


def test_ctc_strings_sum_paths_and_require_a_blank_between_repeated_digits():
    probabilities = np.zeros((3, len(CHARSET) + 1))
    probabilities[:, [0, 2, 3]] = [[.2, .6, .2], [.3, .5, .2], [.4, .15, .45]]
    for text in ("", "1", "12", "11", "21", "22", "x"):
        expected = sum(
            np.prod(probabilities[np.arange(3), alignment])
            for alignment in product([0, 2, 3], repeat=3)
            if _ctc_decode(alignment) == text
        )
        assert _ctc_string_probability(probabilities, text) == pytest.approx(expected)
    assert _ctc_string_probability(probabilities, "1a") == 0.0
    assert _ctc_string_probability(probabilities, "111") == 0.0


def test_shift_search_uses_combined_probability_across_both_parities():
    shifts = np.arange(-300, 301)
    scores = np.full((12, len(shifts)), -13.8)
    # The per-page winner is wrong every time, while shift -287 has
    # substantial probability on every observed page of both parities.
    for page in range(12):
        scores[page, page + 30] = -0.15
        scores[page, -287 - shifts[0]] = -0.65
    scores[3] = scores[8] = -13.8
    path, constant = _best_folio_shifts(scores, shifts)
    assert constant == -287
    np.testing.assert_array_equal(path, np.full(12, -287))


def test_viterbi_keeps_sustained_changes_through_unprinted_pages():
    shifts = np.arange(-10, 11)
    scores = np.full((38, len(shifts)), -13.8)
    scores[:12, 12] = -0.3  # shift 2
    scores[14:25, 11] = -0.3  # one missing page
    scores[25:, 9] = -0.3  # two missing pages
    scores[5, 12] = -13.8
    scores[5, 16] = -0.01  # a single convincing, incompatible reading
    path, _ = _best_folio_shifts(scores, shifts)
    assert set(path[12:14]) <= {1, 2}
    np.testing.assert_array_equal(path[:12], np.full(12, 2))
    np.testing.assert_array_equal(path[14:25], np.full(11, 1))
    np.testing.assert_array_equal(path[25:], np.full(13, -1))


def test_large_restart_requires_stronger_evidence_than_a_repeated_misread():
    shifts = np.arange(-100, 101)
    scores = np.full((120, len(shifts)), -13.8)
    scores[:50, 100] = -0.2
    scores[50:, 100] = -3.5
    scores[50:, 200] = -0.2
    path, _ = _best_folio_shifts(scores, shifts)
    np.testing.assert_array_equal(path, np.zeros(120))

    scores[50:, 100] = -13.8
    path, _ = _best_folio_shifts(scores, shifts)
    np.testing.assert_array_equal(path[:50], np.zeros(50))
    np.testing.assert_array_equal(path[50:], np.full(70, 100))


def test_secondary_folio_slots_require_recurring_run_matches():
    main = [(0.8, 0.91)] * 9
    alternate = [(0.46, 0.92)] * 5
    outliers = [(0.1, 0.15)] * 4
    regions = _additional_folio_regions(main + alternate + outliers, _folio_region(main))
    assert len(regions) == 1
    assert regions[0].distance(alternate[0]) == pytest.approx(0)


@pytest.mark.parametrize("top", [True, False])
def test_folio_reread_requires_a_gap_between_running_head_and_body(top):
    gray = np.full((80, 180), 255, dtype=np.uint8)
    gray[15:22, 30:150] = 0  # Running head, on the same line as the folio.
    gray[27:60, 30:150] = 0  # Body starts too close to the head.
    box = Box(153, 15, 170, 22)
    if not top:
        gray = np.flipud(gray).copy()
        box = Box(153, 58, 170, 65)
    assert not _folio_separated_from_body(gray, box, top=top, px_per_mm=4)
    if top:
        gray[22:36] = 255
    else:
        gray[44:58] = 255
    assert _folio_separated_from_body(gray, box, top=top, px_per_mm=4)


def test_saved_folio_must_be_an_image_based_reading_that_agrees_with_the_run():
    box = Box(153, 15, 170, 22)
    page = PageParams(source=SourceRef(path="scan.pdf", page_index=20))
    page.margin = Margin(Box(20, 25, 170, 70), nombre_box=box, nombre_source="folio")
    page.page_number = 17
    page.nombre_text = "017"
    page.page_number_source = "folio"
    assert _previous_arabic_folio(page, 17) == box
    assert _previous_arabic_folio(page, 18) is None
    page.page_number_source = "inferred"
    assert _previous_arabic_folio(page, 17) is None


def test_preserved_folio_keeps_all_digits_and_stays_outside_body():
    book_slot = _folio_region([(0.8, 0.1)])
    component = _SequenceCandidate(Box(160, 15, 170, 22), np.zeros(3), (0.8, 0.1))
    saved = Box(153, 15, 170, 22)
    selected = _preserved_folio_candidate(saved, [component], book_slot, 23, 75)
    assert selected is not None
    assert selected.box == saved
    assert _preserved_folio_candidate(saved, [component], book_slot, 21, 75) is None


@pytest.mark.parametrize("top", [True, False])
def test_edge_component_filter_keeps_token_touching_paper_edge(top):
    height, width = 150, 300
    band = np.full((height, width), 255, dtype=np.uint8)
    edge, token = slice(0, 2), slice(0, 12)
    if not top:
        edge, token = slice(-2, None), slice(-12, None)
    band[edge, 50:] = 0
    band[:, :2] = 0
    band[token, 15:19] = 0
    y_offset = 0 if top else 500
    y0 = y_offset if top else y_offset + height - 12
    assert _detect_band_tokens(band, y_offset) == [(15., y0, 19., y0 + 12)]


def test_detect_band_tokens_strips_adjacent_t_bar_and_horizontal_rule():
    band = np.full((60, 220), 255, dtype=np.uint8)
    # Two digit strokes (e.g. "18") next to a T-bar "|-" and running head.
    band[20:32, 20:24] = 0
    band[20:32, 28:35] = 0
    band[14:38, 39:41] = 0
    band[25:26, 41:65] = 0
    band[20:32, 68:140] = 0
    boxes = _detect_band_tokens(band, 0)
    assert (20., 20., 35., 32.) in boxes


def test_preserved_folio_allows_same_band_outside_slot_but_rejects_opposite_band():
    book_slot = _folio_region([(0.8, 0.1)])
    saved = Box(100, 15, 117, 22)
    same_band = _SequenceCandidate(Box(100, 15, 117, 22), np.zeros(3), (0.5, 0.1))
    assert _preserved_folio_candidate(saved, [same_band], book_slot, 25, 75) is not None
    opposite_band = _SequenceCandidate(Box(100, 85, 117, 92), np.zeros(3), (0.5, 0.9))
    assert _preserved_folio_candidate(Box(100, 85, 117, 92), [opposite_band], book_slot, 25, 75) is None

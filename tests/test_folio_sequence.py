from itertools import product

import numpy as np
import pytest

from hokusai_press.nombre_reader import (
    CHARSET,
    _best_folio_shifts,
    _ctc_decode,
    _ctc_string_probability,
    _detect_band_tokens,
)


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

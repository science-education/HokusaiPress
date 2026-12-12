import numpy as np

from hokusai_press.tone_restore import _complete_text_lines


def _page():
    g = np.full((300, 400), 255, np.uint8)
    g[100:160, 40:100] = 150      # big gray glyph, restored
    g[100:110, 110:130] = 150     # small strokes of the next glyph
    g[120:150, 112:118] = 150
    g[100:160, 140:200] = 150     # another big glyph, restored
    return g


def test_small_strokes_of_a_mostly_restored_line_are_restored_too():
    g = _page()
    mask = np.zeros(g.shape, np.uint8)
    mask[100:160, 40:100] = 1
    mask[100:160, 140:200] = 1
    out = _complete_text_lines(mask, g, [{"box": (30, 90, 210, 170)}], 1.0, 1.0)
    assert out[105, 120] and out[135, 115]
    assert not out[30, 300]                      # nothing outside the line


def test_line_with_little_restored_ink_is_left_alone():
    g = _page()
    mask = np.zeros(g.shape, np.uint8)
    mask[100:110, 110:130] = 1                   # only a small stroke restored
    out = _complete_text_lines(mask, g, [{"box": (30, 90, 210, 170)}], 1.0, 1.0)
    assert np.array_equal(out, mask)

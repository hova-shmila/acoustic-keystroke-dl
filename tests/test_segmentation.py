import numpy as np

from keystroke.segmentation.peaks import cut_window, find_peak


def test_find_peak_and_cut():
    x = np.zeros(9000, dtype=np.float32)
    x[5000:5100] = 1.0
    peak = find_peak(x, 256)
    assert abs(peak - 5050) <= 128  # within half the energy window of the burst
    window, start, pad_l, pad_r = cut_window(x, peak, 3300, 8064)
    assert len(window) == 8064 and pad_l == pad_r == 0
    assert start == 9000 - 8064  # slid back inside the clip


def test_short_clip_is_padded_evenly():
    window, start, pad_l, pad_r = cut_window(np.ones(8000, dtype=np.float32), 4000, 3300, 8064)
    assert len(window) == 8064 and (pad_l, pad_r) == (32, 32) and start == -32

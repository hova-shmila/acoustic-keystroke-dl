"""Find the keystroke in a clip (short-time energy peak) and cut a fixed-length window around it."""

import numpy as np


def energy_curve(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average of x^2."""
    return np.convolve(x.astype(np.float64) ** 2, np.ones(window) / window, mode="same")


def find_peak(x: np.ndarray, window: int) -> int:
    """Index of the highest short-time energy."""
    return int(np.argmax(energy_curve(x, window)))


def contrast_db(energy: np.ndarray, peak: int) -> float:
    """How far the peak rises above the clip's typical level: 10*log10(energy[peak] / median energy)."""
    return float(10 * np.log10(energy[peak] / (np.median(energy) + 1e-20) + 1e-20))


def cut_window(x: np.ndarray, peak: int, pre_peak: int, length: int) -> tuple[np.ndarray, int, int, int]:
    """Cut `length` samples with the peak ideally `pre_peak` from the start.

    The window is slid to stay inside the clip; zero padding (split evenly on both
    sides) is used only when the clip itself is shorter than `length`.
    Returns (window, start, pad_left, pad_right); start is in clip samples.
    """
    if len(x) >= length:
        start = min(max(0, peak - pre_peak), len(x) - length)
        return x[start:start + length].astype(np.float32), start, 0, 0
    missing = length - len(x)
    pad_left = missing // 2
    pad_right = missing - pad_left
    return np.pad(x, (pad_left, pad_right)).astype(np.float32), -pad_left, pad_left, pad_right

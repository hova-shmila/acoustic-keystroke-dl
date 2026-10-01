"""Cut every clip in the manifest to one fixed-length waveform around its keystroke.

For each row of <processed_dir>/manifest.csv:
  1. load the clip (must be mono at preprocess.sample_rate),
  2. find the keystroke as the peak of a moving-average energy curve,
  3. place the window so the peak sits pre_peak_samples from its start, then
     slide it back inside the clip if it would run past either edge,
  4. pad with zeros (silence) only when the clip is shorter than clip_samples.

Writes, in <processed_dir>:
  waveforms.npy          float32 array (N, clip_samples), row i = manifest row i
  manifest_processed.csv the manifest plus row, peak_sample, start, peak_in_window,
                         pad_left, pad_right

No normalization is done here; statistics must come from the train split later.

Usage:
    python scripts/preprocess.py [--config configs/data.yaml]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml


def find_peak(x: np.ndarray, window: int) -> int:
    """Index of the highest short-time energy, using a centered moving average of x^2."""
    energy = np.convolve(x.astype(np.float64) ** 2, np.ones(window) / window, mode="same")
    return int(np.argmax(energy))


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    p = cfg["preprocess"]
    out_dir = Path(cfg["processed_dir"])
    manifest_path = out_dir / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found; run scripts/build_manifest.py first")

    df = pd.read_csv(manifest_path)
    waves = np.zeros((len(df), p["clip_samples"]), dtype=np.float32)
    peaks, starts, pads_left, pads_right = [], [], [], []

    for i, path in enumerate(df["path"]):
        x, sr = sf.read(str(path), dtype="float32")
        if sr != p["sample_rate"]:
            raise ValueError(f"{path}: sample rate {sr}, expected {p['sample_rate']}")
        if x.ndim != 1:
            raise ValueError(f"{path}: expected mono, got shape {x.shape}")

        peak = find_peak(x, p["energy_window"])
        waves[i], start, pad_l, pad_r = cut_window(x, peak, p["pre_peak_samples"], p["clip_samples"])
        peaks.append(peak)
        starts.append(start)
        pads_left.append(pad_l)
        pads_right.append(pad_r)

    df.insert(0, "row", np.arange(len(df)))
    df["peak_sample"] = peaks
    df["start"] = starts
    df["peak_in_window"] = df["peak_sample"] - df["start"]
    df["pad_left"] = pads_left
    df["pad_right"] = pads_right

    np.save(out_dir / "waveforms.npy", waves) # Every processed clip in one NumPy array of shape (5335, 8064): 5,335 clips × 8,064 samples each
    df.to_csv(out_dir / "manifest_processed.csv", index=False)

    padded = (df["pad_left"] > 0) | (df["pad_right"] > 0)
    print(f"Clips: {len(df)}, window: {p['clip_samples']} samples "
          f"({p['clip_samples'] / p['sample_rate']:.3f} s)")
    print(f"Clips needing padding: {padded.sum()} "
          f"(left: {(df['pad_left'] > 0).sum()}, right: {(df['pad_right'] > 0).sum()})")
    print(f"Peak position inside the window (s), target {p['pre_peak_samples'] / p['sample_rate']:.3f}:")
    pos = df.groupby(["dataset", "environment"])["peak_in_window"].describe()[["min", "50%", "max"]]
    print((pos / p["sample_rate"]).round(3).to_string())
    print(f"\nWrote {out_dir / 'waveforms.npy'} {waves.shape} and {out_dir / 'manifest_processed.csv'}")


if __name__ == "__main__":
    main()

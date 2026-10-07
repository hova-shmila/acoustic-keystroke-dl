"""Cut every clip in the manifest to one fixed-length waveform around its keystroke.

For each row of <processed_dir>/manifest.csv:
  1. load the clip (must be mono); resample it to preprocess.sample_rate if needed
     (noiseless is 44.1 kHz),
  2. find the keystroke as the peak of a moving-average energy curve,
  3. place the window so the peak sits pre_peak_samples from its start, then
     slide it back inside the clip if it would run past either edge,
  4. pad with zeros (silence) only when the clip is shorter than clip_samples.

Writes, in <processed_dir>:
  waveforms.npy          float32 array (N, clip_samples), row i = manifest row i
  manifest_processed.csv the manifest plus row, peak_sample, start, peak_in_window,
                         pad_left, pad_right, contrast_db (peak energy over the
                         clip's median energy, dB; low = weak or masked keystroke)

No normalization is done here; statistics must come from the train split later.

Usage:
    python scripts/preprocess.py [--config configs/data.yaml]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF
import yaml

from keystroke.segmentation.peaks import contrast_db, cut_window, energy_curve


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
    lengths, peaks, starts, pads_left, pads_right, contrasts = [], [], [], [], [], []

    for i, path in enumerate(df["path"]):
        x, sr = sf.read(str(path), dtype="float32")
        if x.ndim != 1:
            raise ValueError(f"{path}: expected mono, got shape {x.shape}")
        if sr != p["sample_rate"]:
            x = AF.resample(torch.from_numpy(x), sr, p["sample_rate"]).numpy()
        lengths.append(len(x))

        energy = energy_curve(x, p["energy_window"])
        peak = int(np.argmax(energy))
        waves[i], start, pad_l, pad_r = cut_window(x, peak, p["pre_peak_samples"], p["clip_samples"])
        peaks.append(peak)
        starts.append(start)
        pads_left.append(pad_l)
        pads_right.append(pad_r)
        contrasts.append(round(contrast_db(energy, peak), 2))

    df.insert(0, "row", np.arange(len(df)))
    df["n_samples_resampled"] = lengths  # length at preprocess.sample_rate; differs from n_samples only if resampled
    df["peak_sample"] = peaks
    df["start"] = starts
    df["peak_in_window"] = df["peak_sample"] - df["start"]
    df["pad_left"] = pads_left
    df["pad_right"] = pads_right
    df["contrast_db"] = contrasts

    np.save(out_dir / "waveforms.npy", waves) # Every processed clip in one NumPy array of shape (5335, 8064): 5,335 clips × 8,064 samples each
    df.to_csv(out_dir / "manifest_processed.csv", index=False)

    padded = (df["pad_left"] > 0) | (df["pad_right"] > 0)
    print(f"Clips: {len(df)} ({(df['sample_rate'] != p['sample_rate']).sum()} resampled), window: {p['clip_samples']} samples "
          f"({p['clip_samples'] / p['sample_rate']:.3f} s)")
    print(f"Clips needing padding: {padded.sum()} "
          f"(left: {(df['pad_left'] > 0).sum()}, right: {(df['pad_right'] > 0).sum()})")
    print(f"Peak position inside the window (s), target {p['pre_peak_samples'] / p['sample_rate']:.3f}:")
    pos = df.groupby(["dataset", "environment"])["peak_in_window"].describe()[["min", "50%", "max"]]
    print((pos / p["sample_rate"]).round(3).to_string())
    print(f"\nWrote {out_dir / 'waveforms.npy'} {waves.shape} and {out_dir / 'manifest_processed.csv'}")


if __name__ == "__main__":
    main()

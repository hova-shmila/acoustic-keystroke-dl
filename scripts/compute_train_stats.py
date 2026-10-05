"""Compute global log-mel mean/std on the train split of each subset, for global normalization.

For every subset in configs/data.yaml, every class set and every split scheme,
takes only the train rows, computes their log-mel spectrograms (no augmentation)
and writes <stats_dir>/<subset>__<class_set>[__<scheme>].json with the mean, std
and the spectrogram settings used. Val and test clips are never read.

Usage:
    python scripts/compute_train_stats.py [--data-config configs/data.yaml]
                                          [--features-config configs/features.yaml]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from keystroke.data.labels import CLASS_SETS
from keystroke.data.subsets import SPLIT_SCHEMES, load_manifest, select_rows
from keystroke.features.normalize import compute_global_stats, save_stats, stats_path
from keystroke.features.spectrogram import LogMel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--features-config", default="configs/features.yaml")
    args = parser.parse_args()

    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    feat_cfg = yaml.safe_load(Path(args.features_config).read_text())
    processed = Path(data_cfg["processed_dir"])
    manifest = load_manifest(processed)
    waves = np.load(processed / "waveforms.npy", mmap_mode="r")
    logmel = LogMel.from_config(feat_cfg["spectrogram"])
    stats_dir = feat_cfg["normalization"]["stats_dir"]

    for scheme in SPLIT_SCHEMES:
        for subset, spec in data_cfg["subsets"].items():
            for class_set in CLASS_SETS:
                rows = select_rows(manifest, spec, class_set, "train", split_scheme=scheme)
                with torch.no_grad():
                    specs = logmel(torch.from_numpy(np.asarray(waves[rows])))
                mean, std = compute_global_stats(specs)
                path = stats_path(stats_dir, subset, class_set, scheme)
                save_stats(path, mean, std, feat_cfg["spectrogram"], subset=subset,
                           class_set=class_set, split="train", split_scheme=scheme, n_clips=len(rows))
                print(f"{scheme:12s} {subset:15s} {class_set:8s} train clips {len(rows):5d}  "
                      f"mean {mean:8.3f}  std {std:7.3f}  -> {path.name}")


if __name__ == "__main__":
    main()

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from keystroke.data.labels import load_labels, key_to_index
from keystroke.features.normalize import Normalizer, compute_global_stats, per_clip_normalize
from keystroke.features.spectrogram import LogMel

FEATURES = yaml.safe_load(Path("configs/features.yaml").read_text())
DATA = yaml.safe_load(Path("configs/data.yaml").read_text())
PROCESSED = Path(DATA["processed_dir"])


def test_label_sets():
    alnum, full = load_labels("alnum36"), load_labels("all63")
    assert len(alnum) == 36 and len(full) == 63
    assert full[:36] == alnum
    assert key_to_index("all63")["space"] == 36


def test_labels_cover_manifest():
    manifest = PROCESSED / "manifest.csv"
    if not manifest.exists():
        pytest.skip("run scripts/build_manifest.py first")
    keys = set(pd.read_csv(manifest, dtype={"key": str})["key"])
    assert keys == set(load_labels("all63"))


def test_logmel_shape_and_values():
    spec_cfg = FEATURES["spectrogram"]
    logmel = LogMel.from_config(spec_cfg)
    wave = torch.randn(4, DATA["preprocess"]["clip_samples"]) * 0.01
    spec = logmel(wave)
    assert spec.shape == (4, spec_cfg["n_mels"], 64)
    assert torch.isfinite(spec).all()
    # silence must stay finite thanks to eps
    assert torch.isfinite(logmel(torch.zeros(1, DATA["preprocess"]["clip_samples"]))).all()


def test_per_clip_normalize_removes_loudness():
    logmel = LogMel.from_config(FEATURES["spectrogram"])
    wave = torch.randn(1, DATA["preprocess"]["clip_samples"])
    quiet, loud = per_clip_normalize(logmel(wave * 0.01)), per_clip_normalize(logmel(wave))
    assert torch.allclose(quiet, loud, atol=1e-3)
    assert abs(loud.mean().item()) < 1e-4 and abs(loud.std().item() - 1) < 1e-3


def test_global_normalizer():
    train = torch.randn(10, 64, 64) * 3 + 5
    mean, std = compute_global_stats(train)
    out = Normalizer("global", mean, std)(train)
    assert abs(out.mean().item()) < 1e-4 and abs(out.std().item() - 1) < 1e-3
    with pytest.raises(ValueError):
        Normalizer("global")


def test_real_clips():
    waves_path = PROCESSED / "waveforms.npy"
    if not waves_path.exists():
        pytest.skip("run scripts/preprocess.py first")
    waves = torch.from_numpy(np.load(waves_path, mmap_mode="r")[:32].copy())
    spec = per_clip_normalize(LogMel.from_config(FEATURES["spectrogram"])(waves))
    assert spec.shape == (32, 64, 64)
    assert torch.isfinite(spec).all()

"""Tests of our own pipeline (fixed window, LogMel, normalization, augmentation, Gaussian noise).
Moved to draft/ on Nov 29 2026 together with the code; they do not run from here."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from keystroke.data.dataset import build_dataset
from keystroke.data.labels import load_labels, key_to_index
from keystroke.data.subsets import load_manifest, select_rows
from keystroke.data.dataset import make_augment, make_normalizer
from keystroke.features.authors import pad_or_crop, stretch
from keystroke.features.augment import Augment, random_masks, random_time_shift, time_stretch
from keystroke.features.noise import GaussianNoise, add_noise_snr
from keystroke.features.normalize import (Normalizer, compute_global_stats, load_stats,
                                          per_clip_normalize, save_stats, stats_path)
from keystroke.features.spectrogram import LogMel

FEATURES = yaml.safe_load(Path("configs/features.yaml").read_text())
DATA = yaml.safe_load(Path("configs/data.yaml").read_text())
PROCESSED = Path(DATA["processed_dir"])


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


AUG = FEATURES["augmentation"]


def test_time_shift_is_circular_and_bounded():
    wave = torch.arange(8064, dtype=torch.float32)
    max_shift = int(AUG["time_shift_max"] * 8064)
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        out = random_time_shift(wave, AUG["time_shift_max"], g)
        shift = (8064 - int(out[0])) % 8064
        assert torch.equal(torch.sort(out).values, wave)  # nothing lost, only rolled
        assert min(shift, 8064 - shift) <= max_shift


def test_masks_bounded_and_zero_filled():
    spec = torch.ones(64, 64)
    g = torch.Generator().manual_seed(0)
    out = random_masks(spec, -1, n_masks=2, max_width=AUG["time_mask_max"], p=1.0, generator=g)
    masked_cols = (out == 0).all(dim=0).sum().item()
    assert 1 <= masked_cols <= 2 * AUG["time_mask_max"]
    assert set(out.unique().tolist()) <= {0.0, 1.0}
    assert torch.equal(random_masks(spec, -2, 2, 6, p=0.0), spec)
    assert torch.equal(spec, torch.ones(64, 64))  # input not modified in place


def test_time_stretch_keeps_anchor_and_scales_gaps():
    mel = torch.full((64, 64), 1e-6)
    mel[:, 20] = mel[:, 40] = 1.0                          # two events, 20 frames apart
    assert torch.equal(time_stretch(mel, 1.0, 20), mel)
    for rate, gap in ((0.8, 25), (1.25, 16)):
        out = time_stretch(mel, rate, 20)
        assert out.shape == mel.shape
        assert out[0, 20] == 1.0                           # the anchor frame stays in place
        assert int(out[0, 21:].argmax()) + 21 == 20 + gap  # the gap becomes 20 / rate
        assert out.max() == 1.0                            # levels are interpolated, never raised


def test_augment_defaults_and_on_off_by_config():
    assert AUG["time_stretch"] == {"p": 0.8, "max_rate_change": 0.2}  # the papers' recipe
    assert AUG["noise"]["p"] == 0                                    # its own experiment
    wave = 0.01 * torch.randn(8064, generator=torch.Generator().manual_seed(0))
    no_shift = {**AUG, "time_shift_max": 0.0}
    off = Augment.from_config({**no_shift, "time_stretch": {"p": 0.0}})
    assert torch.equal(off.wave(wave), wave)
    mel = torch.rand(64, 64)
    assert torch.equal(off.mel(mel), mel)
    noisy = Augment.from_config({**no_shift, "noise": {"p": 1.0, "snr_db": [10.0, 10.0]}},
                                torch.Generator().manual_seed(0)).wave(wave)
    snr = 10 * torch.log10(wave.pow(2).mean() / (noisy - wave).pow(2).mean())
    assert abs(snr.item() - 10.0) < 0.5
    on = Augment.from_config({**no_shift, "time_stretch": {"p": 1.0, "max_rate_change": 0.2}},
                             torch.Generator().manual_seed(0))
    stretched = on.mel(mel)
    assert stretched.shape == mel.shape and not torch.equal(stretched, mel)


def test_stats_round_trip(tmp_path):
    spec_cfg = FEATURES["spectrogram"]
    path = stats_path(tmp_path, "rasca_all", "all63")
    save_stats(path, -45.0, 15.0, spec_cfg, n_clips=3)
    assert load_stats(path, spec_cfg) == (-45.0, 15.0)
    with pytest.raises(ValueError):
        load_stats(path, {**spec_cfg, "n_mels": 128})


def test_dataset_items():
    m = _manifest_or_skip()
    waves = np.load(PROCESSED / "waveforms.npy", mmap_mode="r")
    norm = Normalizer("per_clip")
    args = (m, waves, DATA["subsets"], FEATURES, "rasca_clean", "alnum36")
    test_ds = build_dataset(*args, "test", norm)
    spec, label = test_ds[0]
    assert spec.shape == (1, 64, 64) and 0 <= label < 36
    assert torch.equal(test_ds[0][0], spec)  # eval items are deterministic
    assert test_ds.labels.max() < 36 and len(set(test_ds.labels)) == 36
    aug = Augment.from_config(AUG, torch.Generator().manual_seed(0))
    train_ds = build_dataset(*args, "train", norm, aug)
    assert train_ds[0][0].shape == (1, 64, 64)
    with pytest.raises(ValueError):
        build_dataset(*args, "val", norm, aug)


def test_noise_snr_and_reproducible():
    wave = torch.randn(8064, generator=torch.Generator().manual_seed(0))
    noisy = add_noise_snr(wave, 20.0, torch.Generator().manual_seed(1))
    snr = 10 * torch.log10(wave.pow(2).mean() / (noisy - wave).pow(2).mean())
    assert abs(snr.item() - 20.0) < 0.5
    noise = GaussianNoise.from_config(FEATURES["gaussian_noise"], "harrison_zoom", "high")
    assert torch.equal(noise(wave, 7), noise(wave, 7))  # same clip -> same noise
    assert not torch.equal(noise(wave, 7), noise(wave, 8))
    with pytest.raises(ValueError):
        GaussianNoise.from_config(FEATURES["gaussian_noise"], "rasca_all", "high")



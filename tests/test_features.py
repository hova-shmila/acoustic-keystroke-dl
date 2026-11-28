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
    # every all63 key exists; the only keys outside it are mka's fn and start
    assert keys - set(load_labels("all63")) == {"fn", "start"}
    assert set(load_labels("all63")) <= keys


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


# --- augmentation ----------------------------------------------------------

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


# --- subsets, stats, dataset ----------------------------------------------

def _manifest_or_skip():
    if not (PROCESSED / "manifest_processed.csv").exists():
        pytest.skip("run scripts/preprocess.py first")
    return load_manifest(PROCESSED)


def test_subsets_and_splits():
    m = _manifest_or_skip()
    subsets = DATA["subsets"]
    sizes = {s: len(select_rows(m, subsets[s], "all63", "train"))
             for s in ("rasca_clean", "rasca_noisy", "rasca_all")}
    assert sizes == {"rasca_clean": 580, "rasca_noisy": 1778, "rasca_all": 2358}
    clean = set(select_rows(m, subsets["rasca_clean"], "all63", "train"))
    noisy = set(select_rows(m, subsets["rasca_noisy"], "all63", "train"))
    assert not clean & noisy
    train = set(select_rows(m, subsets["rasca_all"], "all63", "train"))
    test = set(select_rows(m, subsets["rasca_all"], "all63", "test"))
    assert not train & test
    alnum = select_rows(m, subsets["rasca_all"], "alnum36", "train")
    assert set(m.set_index("row").loc[alnum, "key"]) == set(load_labels("alnum36"))
    with pytest.raises(ValueError):
        select_rows(m, {"dataset": "r_asca", "environments": ["custom_mac"]}, "all63", "train")


def test_no_test_clip_in_train_or_val():
    """Training only ever reads train and val (scripts/train.py); none of those rows may be a test clip,
    for any subset, class set or split scheme, and no file may be in two splits."""
    m = _manifest_or_skip()
    by_row = m.set_index("row")
    for scheme, col in (("repo", "split"), ("time_ordered", "split_time_ordered")):
        test_paths = set(m.loc[m[col] == "test", "path"])
        for name, spec in DATA["subsets"].items():
            for class_set in ("alnum36", "all63"):
                for split in ("train", "val"):
                    rows = select_rows(m, spec, class_set, split, split_scheme=scheme)
                    assert (by_row.loc[rows, col] == split).all(), (scheme, name, class_set, split)
                    assert not set(by_row.loc[rows, "path"]) & test_paths, (scheme, name, class_set, split)
    assert not m.duplicated("path").any()


def test_combined_subsets():
    m = _manifest_or_skip()
    subsets = DATA["subsets"]
    def train(name, class_set="all63"):
        return set(select_rows(m, subsets[name], class_set, "train"))
    # the authors' groups are unions of the single-dataset subsets
    public = train("mka") | train("harrison_phone") | train("harrison_zoom") | train("noiseless")
    assert train("public") == public
    assert train("public_rasca_clean") == public | train("rasca_clean")
    assert train("public_rasca_all") == public | train("rasca_all")
    # lctrl (mka) is stored as ctrl; fn and start are in no class set
    mka = m[m["dataset"] == "mka"]
    assert "lctrl" not in set(mka["key"]) and (mka["raw_key"] == "lctrl").any()
    assert not set(m.set_index("row").loc[list(train("mka")), "key"]) & {"fn", "start"}
    # noiseless is resampled from 44.1 kHz to 22 kHz
    noiseless = m[m["dataset"] == "noiseless"]
    assert (noiseless["sample_rate"] == 44100).all()
    assert (noiseless["n_samples_resampled"] < noiseless["n_samples"]).all()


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


# --- synthetic noise, time-ordered split -------------------------------------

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


def test_time_ordered_split():
    m = _manifest_or_skip()
    rec = ["dataset", "environment", "key"]
    assert not m.duplicated(rec + ["index"]).any()  # index = press number within a recording
    assert (m.groupby(rec + ["split"]).size() == m.groupby(rec + ["split_time_ordered"]).size()).all()
    first = m.sort_values("index").groupby(rec).head(1)
    last = m.sort_values("index").groupby(rec).tail(1)
    assert (first["split_time_ordered"] == "train").all() and (last["split_time_ordered"] == "test").all()
    sub = DATA["subsets"]["rasca_all"]
    assert len(select_rows(m, sub, "all63", "train", split_scheme="time_ordered")) == 2358


# --- the authors' pipeline (features_rasca.yaml) ------------------------------

RASCA = yaml.safe_load(Path("configs/features_rasca.yaml").read_text())


def test_authors_stretch_matches_torchaudio():
    import torchaudio
    mel = torch.rand(1, 64, 71)
    for rate in (0.85, 1.25):
        theirs = torchaudio.transforms.TimeStretch(fixed_rate=rate, n_freq=64)(mel).to(torch.float32)
        ours = stretch(mel, rate)
        assert ours.shape == theirs.shape and torch.allclose(ours, theirs, atol=1e-4)


def test_authors_pad_crop_and_fixed_draws():
    assert pad_or_crop(torch.ones(1, 64, 80), 64).shape == (1, 64, 64)
    padded = pad_or_crop(torch.ones(1, 64, 63), 64)
    assert padded[..., -1].sum() == 0 and padded[..., :63].all()
    a, b, c = (make_augment(RASCA, seed) for seed in (1, 1, 2))
    assert a.rates == b.rates and a.masks == b.masks and a.rates != c.rates  # once per run, from the seed
    assert 0.8 <= a.rates[0] <= 0.9 and 1.2 <= a.rates[1] <= 1.3


def test_authors_dataset():
    m = _manifest_or_skip()
    stats = make_normalizer(RASCA, "public", "all63")
    assert stats("phone") == stats("mka")                                    # training: the subset's row
    own = make_normalizer(RASCA, "public", "all63", evaluation=True)
    assert own("phone") != own("mka")                                        # evaluation: each folder's row
    args = (m, None, DATA["subsets"], RASCA, "public", "all63")
    val = build_dataset(*args, "val", stats)
    for i in range(0, len(val), 25):
        spec, label = val[i]
        assert spec.shape == (1, 64, 64) and torch.isfinite(spec).all() and 0 <= label < 63
    assert torch.equal(val[0][0], val[0][0])
    train = build_dataset(*args, "train", stats, make_augment(RASCA, 0))
    assert train[0][0].shape == (1, 64, 64) and not torch.equal(train[0][0], train[0][0])
    with pytest.raises(ValueError):
        build_dataset(*args, "test", stats, make_augment(RASCA, 0))

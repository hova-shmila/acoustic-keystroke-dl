from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from keystroke.data.dataset import build_dataset, make_augment, make_normalizer
from keystroke.data.labels import load_labels, key_to_index
from keystroke.data.subsets import load_manifest, select_rows
from keystroke.features.authors import pad_or_crop, stretch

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
    args = (m, DATA["subsets"], RASCA, "public", "all63")
    val = build_dataset(*args, "val", stats)
    for i in range(0, len(val), 25):
        spec, label = val[i]
        assert spec.shape == (1, 64, 64) and torch.isfinite(spec).all() and 0 <= label < 63
    assert torch.equal(val[0][0], val[0][0])
    train = build_dataset(*args, "train", stats, make_augment(RASCA, 0))
    assert train[0][0].shape == (1, 64, 64)
    # augmentation is random per item (one draw can leave a clip unchanged, so try several)
    assert any(not torch.equal(train[0][0], train[0][0]) for _ in range(10))
    with pytest.raises(ValueError):
        build_dataset(*args, "test", stats, make_augment(RASCA, 0))


def test_own_pipeline_is_not_in_src():
    with pytest.raises(ValueError, match="draft"):
        make_normalizer({"frontend": "own"}, "public")

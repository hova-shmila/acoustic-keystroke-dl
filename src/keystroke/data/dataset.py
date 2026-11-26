"""PyTorch Dataset: fixed-length waveform -> normalized log-mel spectrogram + class index.

Spectrograms are computed in __getitem__, so the train split can be time-shifted
in waveform space before the STFT. Pass `augment` only for the train split.
`noise` (synthetic Gaussian noise, a test condition) may be used on any split.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from keystroke.data.labels import key_to_index
from keystroke.data.subsets import select_rows
from keystroke.features.augment import Augment
from keystroke.features.authors import AuthorsAugment, AuthorsFrontEnd, AuthorsStats
from keystroke.features.noise import GaussianNoise
from keystroke.features.normalize import Normalizer
from keystroke.features.spectrogram import LogMel


class KeystrokeDataset(Dataset):
    """Items are (spec of shape (1, n_mels, n_frames), class index)."""

    def __init__(self, waves: np.ndarray, rows: np.ndarray, labels: np.ndarray,
                 logmel: LogMel, normalizer: Normalizer, augment: Augment | None = None,
                 noise: GaussianNoise | None = None):
        if len(rows) != len(labels):
            raise ValueError("rows and labels must have the same length")
        self.waves, self.rows, self.labels = waves, rows, labels
        self.logmel, self.normalizer, self.augment, self.noise = logmel, normalizer, augment, noise

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        wave = torch.from_numpy(np.array(self.waves[self.rows[i]], dtype=np.float32))
        if self.noise is not None:
            wave = self.noise(wave, self.rows[i])
        if self.augment is not None:
            wave = self.augment.wave(wave)
        with torch.no_grad():
            mel = self.logmel.power(wave)
            if self.augment is not None:
                mel = self.augment.mel(mel)
            spec = self.normalizer(self.logmel.to_db(mel))
        if self.augment is not None:
            spec = self.augment.spec(spec)
        return spec.unsqueeze(0), int(self.labels[i])


@lru_cache(maxsize=None)
def _read_clip(path: str) -> tuple[torch.Tensor, int]:
    x, sr = sf.read(path, dtype="float32")
    return torch.from_numpy(x), sr


class AuthorsDataset(Dataset):
    """Items as in KeystrokeDataset, through the authors' pipeline on whole clips (features/authors.py)."""

    def __init__(self, rows: np.ndarray, clips: pd.DataFrame, labels: np.ndarray, frontend: AuthorsFrontEnd,
                 stats: AuthorsStats):
        self.rows, self.labels, self.frontend = rows, labels, frontend
        self.paths = clips["path"].tolist()
        self.stats = [stats(env) for env in clips["environment"]]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.frontend(*_read_clip(self.paths[i]), *self.stats[i]), int(self.labels[i])


def make_normalizer(features_cfg: dict, subset: str, class_set: str, split_scheme: str = "repo",
                    evaluation: bool = False) -> Normalizer | AuthorsStats:
    """Normalization of a features config, for models trained on `subset`."""
    if features_cfg.get("frontend") == "authors":
        return AuthorsStats(features_cfg["authors"], subset, per_folder=evaluation)
    return Normalizer.from_config(features_cfg, subset, class_set, split_scheme)


def make_augment(features_cfg: dict, seed: int) -> Augment | AuthorsAugment:
    if features_cfg.get("frontend") == "authors":
        return AuthorsAugment(features_cfg["augmentation"], seed)
    return Augment.from_config(features_cfg["augmentation"])


def build_dataset(manifest: pd.DataFrame, waves: np.ndarray, subsets_cfg: dict, features_cfg: dict,
                  subset: str, class_set: str, split: str, normalizer: Normalizer | AuthorsStats,
                  augment: Augment | AuthorsAugment | None = None, noise: GaussianNoise | None = None,
                  labels_path: str | Path = "configs/labels.yaml",
                  split_scheme: str = "repo") -> Dataset:
    """Dataset for one split of a named subset (`subsets` in configs/data.yaml).

    The normalizer is passed in, not built here, so the stats of the *training*
    subset can be applied to any evaluation subset.
    """
    if augment is not None and split != "train":
        raise ValueError(f"augmentation is for the train split only, got split '{split}'")
    rows = select_rows(manifest, subsets_cfg[subset], class_set, split, labels_path, split_scheme)
    index = key_to_index(class_set, labels_path)
    keys = manifest.set_index("row").loc[rows, "key"]
    labels = keys.map(index).to_numpy()
    if features_cfg.get("frontend") == "authors":
        if noise is not None:
            raise ValueError("Gaussian noise is not implemented for the authors' pipeline")
        clips = manifest.set_index("row").loc[rows]
        return AuthorsDataset(rows, clips, labels, AuthorsFrontEnd(features_cfg["authors"], augment), normalizer)
    logmel = LogMel.from_config(features_cfg["spectrogram"])
    return KeystrokeDataset(waves, rows, labels, logmel, normalizer, augment, noise)

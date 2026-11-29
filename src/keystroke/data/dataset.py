"""PyTorch Dataset for the Paper B reproduction: whole clip -> the authors' spectrogram + class index.

Only the authors' pipeline (`frontend: authors`, configs/features_rasca.yaml, features/authors.py) is
in src/. Our own pipeline (fixed window, LogMel, our normalization, augmentation and Gaussian noise)
was moved to draft/ on Nov 29 2026. Pass `augment` only for the train split.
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
from keystroke.features.authors import AuthorsAugment, AuthorsFrontEnd, AuthorsStats


@lru_cache(maxsize=None)
def _read_clip(path: str) -> tuple[torch.Tensor, int]:
    x, sr = sf.read(path, dtype="float32")
    return torch.from_numpy(x), sr


class AuthorsDataset(Dataset):
    """Items are (spec of shape (1, 64, 64), class index), through the authors' pipeline on whole clips."""

    def __init__(self, rows: np.ndarray, clips: pd.DataFrame, labels: np.ndarray, frontend: AuthorsFrontEnd,
                 stats: AuthorsStats):
        self.rows, self.labels, self.frontend = rows, labels, frontend
        self.paths = clips["path"].tolist()
        self.stats = [stats(env) for env in clips["environment"]]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.frontend(*_read_clip(self.paths[i]), *self.stats[i]), int(self.labels[i])


def _check_frontend(features_cfg: dict) -> None:
    if features_cfg.get("frontend") != "authors":
        raise ValueError("only the authors' pipeline (frontend: authors, configs/features_rasca.yaml) is in src/; "
                         "our own pipeline is in draft/")


def make_normalizer(features_cfg: dict, subset: str, class_set: str = "", split_scheme: str = "repo",
                    evaluation: bool = False) -> AuthorsStats:
    """Waveform mean/std of the authors' stats file, for models trained on `subset`.

    Training and the val loss use the training subset's row; evaluation (`evaluation=True`) uses each
    clip's own folder row, as the authors' test loaders do. class_set and split_scheme are not used.
    """
    _check_frontend(features_cfg)
    return AuthorsStats(features_cfg["authors"], subset, per_folder=evaluation)


def make_augment(features_cfg: dict, seed: int) -> AuthorsAugment:
    _check_frontend(features_cfg)
    return AuthorsAugment(features_cfg["augmentation"], seed)


def build_dataset(manifest: pd.DataFrame, subsets_cfg: dict, features_cfg: dict,
                  subset: str, class_set: str, split: str, normalizer: AuthorsStats,
                  augment: AuthorsAugment | None = None, labels_path: str | Path = "configs/labels.yaml",
                  split_scheme: str = "repo") -> Dataset:
    """Dataset for one split of a named subset (`subsets` in configs/data.yaml).

    The normalizer is passed in, not built here, so the stats of the *training*
    subset can be applied to any evaluation subset.
    """
    _check_frontend(features_cfg)
    if augment is not None and split != "train":
        raise ValueError(f"augmentation is for the train split only, got split '{split}'")
    rows = select_rows(manifest, subsets_cfg[subset], class_set, split, labels_path, split_scheme)
    index = key_to_index(class_set, labels_path)
    clips = manifest.set_index("row").loc[rows]
    labels = clips["key"].map(index).to_numpy()
    return AuthorsDataset(rows, clips, labels, AuthorsFrontEnd(features_cfg["authors"], augment), normalizer)

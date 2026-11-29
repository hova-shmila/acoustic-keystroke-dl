"""Spectrogram normalization.

per_clip: each spectrogram is z-scored by its own mean and std.
global: one mean and std, computed on the training split only, applied to every split.
"""

import json
from pathlib import Path

import torch


def per_clip_normalize(spec: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Z-score over the last two dims (mel, time) of each spectrogram."""
    mean = spec.mean(dim=(-2, -1), keepdim=True)
    std = spec.std(dim=(-2, -1), keepdim=True)
    return (spec - mean) / (std + eps)


def compute_global_stats(train_specs: torch.Tensor) -> tuple[float, float]:
    """Mean and std over all values of the training spectrograms. Pass train data only."""
    x = train_specs.double()
    return x.mean().item(), x.std().item()


def stats_path(stats_dir: str | Path, subset: str, class_set: str, split_scheme: str = "repo") -> Path:
    suffix = "" if split_scheme == "repo" else f"__{split_scheme}"
    return Path(stats_dir) / f"{subset}__{class_set}{suffix}.json"


def save_stats(path: str | Path, mean: float, std: float, spectrogram_cfg: dict, **info) -> None:
    """Write train statistics with the spectrogram settings they were computed with."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"mean": mean, "std": std, **info, "spectrogram": spectrogram_cfg}
    path.write_text(json.dumps(record, indent=2))


def load_stats(path: str | Path, spectrogram_cfg: dict) -> tuple[float, float]:
    """Read (mean, std); refuses stats computed with different spectrogram settings."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/compute_train_stats.py")
    record = json.loads(path.read_text())
    if record["spectrogram"] != spectrogram_cfg:
        raise ValueError(f"{path} was computed with spectrogram settings {record['spectrogram']}, "
                         f"current settings are {spectrogram_cfg}; recompute it")
    return record["mean"], record["std"]


class Normalizer:
    """Applies the normalization chosen in configs/features.yaml."""

    def __init__(self, mode: str, mean: float | None = None, std: float | None = None):
        if mode not in ("per_clip", "global"):
            raise ValueError(f"Unknown normalization mode '{mode}'")
        if mode == "global" and (mean is None or std is None):
            raise ValueError("global normalization needs mean and std from the train split")
        self.mode, self.mean, self.std = mode, mean, std

    @classmethod
    def from_config(cls, features_cfg: dict, subset: str, class_set: str,
                    split_scheme: str = "repo") -> "Normalizer":
        """Build from configs/features.yaml; global mode loads the subset's train stats."""
        norm = features_cfg["normalization"]
        if norm["mode"] != "global":
            return cls(norm["mode"])
        path = stats_path(norm["stats_dir"], subset, class_set, split_scheme)
        return cls("global", *load_stats(path, features_cfg["spectrogram"]))

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        if self.mode == "per_clip":
            return per_clip_normalize(spec)
        return (spec - self.mean) / self.std

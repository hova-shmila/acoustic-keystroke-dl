"""Spectrogram normalization.

per_clip: each spectrogram is z-scored by its own mean and std.
global: one mean and std, computed on the training split only, applied to every split.
"""

import torch


def per_clip_normalize(spec: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Z-score over the last two dims (mel, time) of each spectrogram."""
    mean = spec.mean(dim=(-2, -1), keepdim=True)
    std = spec.std(dim=(-2, -1), keepdim=True)
    return (spec - mean) / (std + eps)


def compute_global_stats(train_specs: torch.Tensor) -> tuple[float, float]:
    """Mean and std over all values of the training spectrograms. Pass train data only."""
    return train_specs.mean().item(), train_specs.std().item()


class Normalizer:
    """Applies the normalization chosen in configs/features.yaml."""

    def __init__(self, mode: str, mean: float | None = None, std: float | None = None):
        if mode not in ("per_clip", "global"):
            raise ValueError(f"Unknown normalization mode '{mode}'")
        if mode == "global" and (mean is None or std is None):
            raise ValueError("global normalization needs mean and std from the train split")
        self.mode, self.mean, self.std = mode, mean, std

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        if self.mode == "per_clip":
            return per_clip_normalize(spec)
        return (spec - self.mean) / self.std

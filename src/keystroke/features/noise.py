"""Additive white Gaussian noise at a set signal-to-noise ratio (Paper A's synthetic noise).

EchoCrypt adds eta * std(S) * N(0, 1) to each waveform S; that is the same as an
SNR of -20 * log10(eta) dB relative to the clip's own power, which is what is used
here so the levels mean the same thing on any dataset.

This is a test condition, not augmentation: it can be applied to any split, and
each clip gets the same noise every time (seeded by the clip's row).
"""

import torch


def add_noise_snr(wave: torch.Tensor, snr_db: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """wave + Gaussian noise with power = power(wave) / 10^(snr_db / 10)."""
    noise_std = wave.std() * 10 ** (-snr_db / 20)
    noise = torch.randn(wave.shape, generator=generator, dtype=wave.dtype)
    return wave + noise_std * noise


class GaussianNoise:
    """Fixed-SNR noise with reproducible per-clip draws."""

    def __init__(self, snr_db: float, seed: int = 0):
        self.snr_db, self.seed = snr_db, seed

    @classmethod
    def from_config(cls, cfg: dict, subset: str, level: str) -> "GaussianNoise":
        """Build from `gaussian_noise` in configs/features.yaml, e.g. ('harrison_phone', 'high')."""
        levels = cfg["snr_db"]
        if subset not in levels or level not in levels[subset]:
            raise ValueError(f"No SNR configured for subset '{subset}', level '{level}'")
        return cls(levels[subset][level], cfg["seed"])

    def __call__(self, wave: torch.Tensor, row: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + int(row))
        return add_noise_snr(wave, self.snr_db, generator)

"""On-the-fly training augmentation: waveform time shift and SpecAugment masks.

Used by the Dataset for the train split only. Masks are applied after
normalization and filled with 0, which is the mean there; filling a log-mel
spectrogram with 0 before normalization would look like a loud burst, not silence.
"""

import torch


def _randint(low: int, high: int, generator: torch.Generator | None) -> int:
    """Uniform integer in [low, high]."""
    return int(torch.randint(low, high + 1, (1,), generator=generator))


def random_time_shift(wave: torch.Tensor, max_frac: float,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """Circularly shift the last dim by a uniform number of samples in +-max_frac of its length."""
    max_shift = int(max_frac * wave.shape[-1])
    if max_shift == 0:
        return wave
    return torch.roll(wave, _randint(-max_shift, max_shift, generator), dims=-1)


def random_masks(spec: torch.Tensor, dim: int, n_masks: int, max_width: int, p: float,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Zero up to n_masks bands along `dim`, each applied with probability p, width 1..max_width."""
    spec = spec.clone()
    size = spec.shape[dim]
    for _ in range(n_masks):
        if torch.rand(1, generator=generator).item() >= p:
            continue
        width = _randint(1, min(max_width, size), generator)
        start = _randint(0, size - width, generator)
        spec.narrow(dim, start, width).zero_()
    return spec


class Augment:
    """Holds the `augmentation` section of configs/features.yaml.

    Call .wave() before the spectrogram and .spec() after normalization.
    Spectrograms are (..., n_mels, n_frames).
    """

    def __init__(self, time_shift_max: float, mask_p: float, time_masks: int, time_mask_max: int,
                 freq_masks: int, freq_mask_max: int, generator: torch.Generator | None = None):
        self.time_shift_max, self.mask_p = time_shift_max, mask_p
        self.time_masks, self.time_mask_max = time_masks, time_mask_max
        self.freq_masks, self.freq_mask_max = freq_masks, freq_mask_max
        self.generator = generator

    @classmethod
    def from_config(cls, cfg: dict, generator: torch.Generator | None = None) -> "Augment":
        return cls(**cfg, generator=generator)

    def wave(self, wave: torch.Tensor) -> torch.Tensor:
        return random_time_shift(wave, self.time_shift_max, self.generator)

    def spec(self, spec: torch.Tensor) -> torch.Tensor:
        spec = random_masks(spec, -1, self.time_masks, self.time_mask_max, self.mask_p, self.generator)
        return random_masks(spec, -2, self.freq_masks, self.freq_mask_max, self.mask_p, self.generator)

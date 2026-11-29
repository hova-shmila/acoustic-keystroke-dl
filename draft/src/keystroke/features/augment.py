"""On-the-fly training augmentation: waveform time shift and Gaussian noise, mel time
stretch, and SpecAugment masks.

Used by the Dataset for the train split only. Order: time shift -> noise -> mel power ->
time stretch -> log -> normalization -> masks. Masks are applied after normalization and
filled with 0, which is the mean there; filling a log-mel spectrogram with 0 before
normalization would look like a loud burst, not silence.
"""

import torch

from keystroke.features.noise import add_noise_snr


def _randint(low: int, high: int, generator: torch.Generator | None) -> int:
    """Uniform integer in [low, high]."""
    return int(torch.randint(low, high + 1, (1,), generator=generator))


def _uniform(low: float, high: float, generator: torch.Generator | None) -> float:
    return low + (high - low) * torch.rand(1, generator=generator).item()


def random_time_shift(wave: torch.Tensor, max_frac: float,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """Circularly shift the last dim by a uniform number of samples in +-max_frac of its length."""
    max_shift = int(max_frac * wave.shape[-1])
    if max_shift == 0:
        return wave
    return torch.roll(wave, _randint(-max_shift, max_shift, generator), dims=-1)


def time_stretch(mel: torch.Tensor, rate: float, anchor: int) -> torch.Tensor:
    """Resample the frames of a mel power spectrogram (..., n_mels, n_frames) in time.

    rate > 1 is faster (events closer together), < 1 slower. Frame `anchor` stays in place,
    the frame count is kept, and frames past either edge wrap around, as in the circular
    time shift. Linear interpolation between frames, which is what the authors'
    torchaudio TimeStretch does on a real-valued mel spectrogram.
    """
    n = mel.shape[-1]
    pos = (anchor + (torch.arange(n, dtype=torch.float64) - anchor) * rate) % n
    i0 = pos.floor().long()
    a = (pos - i0).to(mel.dtype)
    return (1 - a) * mel[..., i0] + a * mel[..., (i0 + 1) % n]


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

    Call .wave() before the spectrogram, .mel() on the mel power spectrogram (before the
    log) and .spec() after normalization. Spectrograms are (..., n_mels, n_frames).
    `time_stretch` and `noise` are the nested sections of the same name; p = 0 turns either off.
    """

    def __init__(self, time_shift_max: float, mask_p: float, time_masks: int, time_mask_max: int,
                 freq_masks: int, freq_mask_max: int, time_stretch: dict | None = None,
                 noise: dict | None = None, generator: torch.Generator | None = None):
        self.time_shift_max, self.mask_p = time_shift_max, mask_p
        self.time_masks, self.time_mask_max = time_masks, time_mask_max
        self.freq_masks, self.freq_mask_max = freq_masks, freq_mask_max
        self.stretch = time_stretch or {"p": 0.0}
        self.noise = noise or {"p": 0.0}
        self.generator = generator

    @classmethod
    def from_config(cls, cfg: dict, generator: torch.Generator | None = None) -> "Augment":
        return cls(**cfg, generator=generator)

    def _happens(self, p: float) -> bool:
        return p > 0 and torch.rand(1, generator=self.generator).item() < p

    def wave(self, wave: torch.Tensor) -> torch.Tensor:
        wave = random_time_shift(wave, self.time_shift_max, self.generator)
        if self._happens(self.noise["p"]):
            wave = add_noise_snr(wave, _uniform(*self.noise["snr_db"], self.generator), self.generator)
        return wave

    def mel(self, mel: torch.Tensor) -> torch.Tensor:
        if not self._happens(self.stretch["p"]):
            return mel
        change = self.stretch["max_rate_change"]
        rate = _uniform(1 - change, 1 + change, self.generator)
        anchor = int(mel.sum(dim=-2).argmax())  # loudest frame = the keystroke
        return time_stretch(mel, rate, anchor)

    def spec(self, spec: torch.Tensor) -> torch.Tensor:
        spec = random_masks(spec, -1, self.time_masks, self.time_mask_max, self.mask_p, self.generator)
        return random_masks(spec, -2, self.freq_masks, self.freq_mask_max, self.mask_p, self.generator)

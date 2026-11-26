"""The R-ASCA authors' audio -> spectrogram pipeline (KeystrokeDetection/src/utils/loading.py),
for the reproduction. Used when a features config has `frontend: authors`
(configs/features_rasca.yaml).

whole clip -> waveform z-score (one mean/std per dataset group, from their stats file) ->
64-mel power spectrogram -> [train: time stretch] -> log2 -> pad/crop to 64 frames ->
[train: masks filled with 0]. Clips over 0.5 s use a longer FFT. Nothing is resampled: the
44.1 kHz Noiseless clips are treated as 22 kHz, as in their code.

Their quirks are kept on purpose: zero padding and zero-filled masks after the log (0 is not
silence there), no spectrogram normalization, two stretch rates and two time-mask widths drawn
once per run, alphanumeric-key stats used for every class set. Their time shift is never used.
"""

import csv
from pathlib import Path

import torch
import torchaudio


def load_stats_file(path: str | Path) -> dict[str, tuple[float, float]]:
    """Rows of the authors' waveform_stats CSV: {dataset or group name: (mean, std)}."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/fetch_data.py")
    with open(path, newline="") as f:
        return {r["dataset"]: (float(r["mean"]), float(r["std"])) for r in csv.DictReader(f)}


class AuthorsStats:
    """Waveform mean/std per clip.

    Training and the validation loss use the row of the training subset for every clip. Evaluation
    sets use the row of each clip's own folder (`per_folder`), as their test loaders do.
    """

    def __init__(self, cfg: dict, subset: str, per_folder: bool = False):
        self.rows, self.folders, self.per_folder = load_stats_file(cfg["stats_file"]), cfg["stats_folder"], per_folder
        self.group = cfg["stats_group"][subset]

    def __call__(self, environment: str) -> tuple[float, float]:
        return self.rows[self.folders[environment] if self.per_folder else self.group]


def pad_or_crop(spec: torch.Tensor, frames: int) -> torch.Tensor:
    """First `frames` frames of a log spectrogram (..., n_mels, T), zero-padded on the right."""
    spec = spec[..., :frames]
    return torch.nn.functional.pad(spec, (0, frames - spec.shape[-1]))


def stretch(mel: torch.Tensor, rate: float) -> torch.Tensor:
    """What torchaudio's TimeStretch does to a real, non-negative mel spectrogram: linear
    interpolation between frames at steps of `rate`, starting at frame 0 (length T / rate)."""
    n = mel.shape[-1]
    pos = torch.arange(0, n, rate, dtype=torch.float64)
    i0 = pos.floor().long()
    a = (pos - i0).to(mel.dtype)
    padded = torch.nn.functional.pad(mel, (0, 2))
    return (1 - a) * padded[..., i0] + a * padded[..., i0 + 1]


class AuthorsAugment:
    """Train-split augmentation; `augmentation` section of configs/features_rasca.yaml.

    Stretch rates and the widths given as [low, high] are drawn once here, from `seed`;
    everything else is drawn per clip from torch's global RNG.
    """

    def __init__(self, cfg: dict, seed: int):
        g = torch.Generator().manual_seed(seed)

        def draw(x):
            return x if not isinstance(x, list) else x[0] + (x[1] - x[0]) * torch.rand(1, generator=g).item()

        self.stretch_p = cfg["time_stretch"]["p"]
        self.rates = [draw(r) for r in cfg["time_stretch"]["rates"]]
        self.mask_p = cfg["mask_p"]
        self.masks = [({"freq": -2, "time": -1}[m["axis"]], draw(m["width"])) for m in cfg["masks"]]

    def mel(self, mel: torch.Tensor) -> torch.Tensor:
        r = torch.rand(1).item()
        if r >= self.stretch_p:
            return mel
        return stretch(mel, self.rates[0] if r < self.stretch_p / 2 else self.rates[1])

    def spec(self, spec: torch.Tensor) -> torch.Tensor:
        for axis, width in self.masks:
            if torch.rand(1).item() < self.mask_p:
                spec = torchaudio.functional.mask_along_axis(spec, width, 0.0, spec.dim() + axis)
        return spec


class AuthorsFrontEnd:
    """(waveform, native sample rate, mean, std) -> (1, n_mels, n_frames)."""

    def __init__(self, cfg: dict, augment: AuthorsAugment | None = None):
        self.cfg, self.augment = cfg, augment
        self.mels = {name: torchaudio.transforms.MelSpectrogram(
            cfg["sample_rate"], n_mels=cfg["n_mels"], n_fft=cfg[name]["n_fft"], hop_length=cfg[name]["hop_length"])
            for name in ("short", "long")}

    @torch.no_grad()
    def __call__(self, wave: torch.Tensor, sample_rate: int, mean: float, std: float) -> torch.Tensor:
        kind = "long" if wave.shape[-1] / sample_rate > self.cfg["long_over_s"] else "short"
        mel = self.mels[kind]((wave.unsqueeze(0) - mean) / std)
        if self.augment is not None:
            mel = self.augment.mel(mel)
        spec = pad_or_crop(mel.log2(), self.cfg["n_frames"])
        return self.augment.spec(spec) if self.augment is not None else spec

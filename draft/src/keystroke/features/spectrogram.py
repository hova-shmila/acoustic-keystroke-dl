"""Waveform -> log-mel spectrogram (dB)."""

import torch
import torchaudio


class LogMel(torch.nn.Module):
    """Maps waveforms of shape (..., n_samples) to log-mel spectrograms (..., n_mels, n_frames).

    With center=True the number of frames is 1 + n_samples // hop_length, so an
    8,064-sample clip with hop 128 gives 64 frames.
    """

    def __init__(self, sample_rate: int, n_fft: int, hop_length: int, n_mels: int,
                 f_min: float = 0.0, f_max: float | None = None, eps: float = 1e-10):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
            n_mels=n_mels, f_min=f_min, f_max=f_max, power=2.0, center=True,
        )
        self.eps = eps

    @classmethod
    def from_config(cls, cfg: dict) -> "LogMel":
        """Build from the `spectrogram` section of configs/features.yaml."""
        return cls(**cfg)

    def power(self, wave: torch.Tensor) -> torch.Tensor:
        """Mel power spectrogram (before the log); time stretch is applied here."""
        return self.mel(wave)

    def to_db(self, mel: torch.Tensor) -> torch.Tensor:
        return 10.0 * torch.log10(mel + self.eps)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return self.to_db(self.power(wave))

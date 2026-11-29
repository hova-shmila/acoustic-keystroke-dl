"""Our own pipeline's Dataset (fixed-length waveform -> log-mel), moved out of src/ (Nov 29 2026).
Not used by the Paper B reproduction. Needs draft/src/keystroke/features/* and waveforms.npy."""

import numpy as np
import torch
from torch.utils.data import Dataset

from keystroke.features.augment import Augment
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

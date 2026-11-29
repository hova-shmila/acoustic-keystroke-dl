"""Small CNN baseline: proves the train/eval loop end to end before CoAtNet-3.

Input (B, 1, n_mels, n_frames). Each stage is two 3x3 conv + batch norm + ReLU,
then 2x2 max pooling; global average pooling, dropout and a linear head at the end.
"""

from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int, channels: list[int] = (32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:
            layers += [
                nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.head(self.features(x))

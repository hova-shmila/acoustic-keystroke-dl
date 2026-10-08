"""CoAtNet for 1x64x64 log-mel input, following Paper B's code (KeystrokeDetection/src/models/coatnet.py).

Stages: s0 stem (two 3x3 convs, 64 -> 30), s1-s2 MBConv (-> 15 -> 8), s3-s4 relative
self-attention transformer blocks (-> 4 -> 2), then global average pooling and a linear
head. The first block of s1-s4 downsamples; its shortcut is max pooling + 1x1 conv.
Module names match the authors' code, so their state_dict loads into this model.

Differences from their code, all deliberate:
* Attention and feed-forward work on proper (batch, positions, channels) tokens. The
  authors reshape (B, C, H, W) to (B, H*W, C) and split heads with .view() without
  permuting, so each "token" mixes channels of different positions. `authors_layout=True`
  reproduces their reshapes exactly (same outputs for the same weights).
* The relative position bias is computed on every call instead of being cached when
  switching to eval mode (their cache goes stale after loading new weights in eval mode).
* The head flattens instead of squeezing (their squeeze breaks for a batch of one).
Kept from their code: attention logits scaled by sqrt(heads * head_size), relative bias
initialised from N(0, 1), dropout 0.3 in attention output and feed-forward, Kaiming init.
"""

import math

import torch
from torch import nn


class SqueezeExcitation(nn.Module):
    """Same layers and names as torchvision.ops.SqueezeExcitation."""

    def __init__(self, channels: int, squeeze_channels: int):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, squeeze_channels, 1)
        self.fc2 = nn.Conv2d(squeeze_channels, channels, 1)
        self.activation, self.scale_activation = nn.GELU(), nn.Sigmoid()

    def forward(self, x):
        return x * self.scale_activation(self.fc2(self.activation(self.fc1(self.avgpool(x)))))


class Stem(nn.Sequential):
    def __init__(self, out_channels: int):
        super().__init__(
            nn.Conv2d(1, out_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3),
        )


class MBConv(nn.Module):
    """Pre-norm inverted bottleneck: 1x1 expand, depthwise 3x3, squeeze-excitation, 1x1 project."""

    def __init__(self, in_channels: int, out_channels: int, expansion: int = 4, downsample: bool = False):
        super().__init__()
        hidden = in_channels * expansion
        self.downsample = downsample
        self.mb_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, hidden, kernel_size=1, stride=2 if downsample else 1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            SqueezeExcitation(hidden, in_channels),
            nn.Conv2d(hidden, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
        )
        if downsample:
            self.channel_projection = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        shortcut = self.channel_projection(self.pool(x)) if self.downsample else x
        return shortcut + self.mb_conv(x)


def channel_norm(norm: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """LayerNorm over the channels of a (B, C, H, W) tensor."""
    return norm(x.transpose(1, -1)).transpose(-1, 1)


class RelativeAttention2d(nn.Module):
    """Pre-norm multi-head self-attention with a learned relative position bias, on an S x S map."""

    def __init__(self, in_channels: int, out_channels: int, image_size: int, head_size: int = 32,
                 dropout: float = 0.3, downsample: bool = False, authors_layout: bool = False):
        super().__init__()
        self.heads, self.head_size = out_channels // head_size, head_size
        self.head_dim = self.heads * head_size
        self.image_size, self.in_channels, self.out_channels = image_size, in_channels, out_channels
        self.downsample, self.authors_layout = downsample, authors_layout

        self.to_q = nn.Linear(in_channels, self.head_dim)
        self.to_k = nn.Linear(in_channels, self.head_dim)
        self.to_v = nn.Linear(in_channels, self.head_dim)
        self.to_output = nn.Sequential(nn.Linear(self.head_dim, out_channels), nn.Dropout(dropout))
        self.normalization = nn.LayerNorm(in_channels)
        self.relative_bias = nn.Parameter(torch.randn(self.heads, (2 * image_size - 1) ** 2))
        self.register_buffer("relative_indices", self.get_indices(image_size), persistent=True)
        if downsample:
            self.channel_projection = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    @staticmethod
    def get_indices(size: int) -> torch.Tensor:
        """Flat index into the (2S-1)^2 bias table for every (position, position) pair."""
        r = torch.arange(size)
        y1, x1, y2, x2 = torch.meshgrid(r, r, r, r, indexing="ij")
        return ((y1 - y2 + size - 1) * (2 * size - 1) + x1 - x2 + size - 1).flatten()

    def relative_biases(self) -> torch.Tensor:
        """(heads, N, N) with N = S*S; entry [h, i, j] is the bias between positions i and j."""
        n = self.image_size ** 2
        return self.relative_bias[:, self.relative_indices].unflatten(-1, (n, n))

    def attend(self, x: torch.Tensor) -> torch.Tensor:
        """Attention part only: (B, C_in, S, S) normalized input -> (B, C_out, S, S)."""
        b, s = x.shape[0], self.image_size
        if self.authors_layout:
            tokens = x.reshape(b, s * s, self.in_channels)
            q, k, v = (f(tokens).view(b, self.heads, self.head_size, -1) for f in (self.to_q, self.to_k, self.to_v))
            dots = k.transpose(-1, -2) @ q / math.sqrt(self.head_dim)          # [b, h, key, query]
            out = v @ torch.softmax(dots + self.relative_biases(), dim=-2)    # (b, h, head_size, N)
            return self.to_output(out.view(b, s, s, -1)).view(b, self.out_channels, s, s)
        tokens = x.flatten(2).transpose(1, 2)                                 # (b, N, C_in)
        q, k, v = (f(tokens).unflatten(-1, (self.heads, self.head_size)).transpose(1, 2)
                   for f in (self.to_q, self.to_k, self.to_v))                # (b, h, N, head_size)
        dots = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)            # [b, h, query, key]
        # transpose: the bias table is indexed [key, query], as in the authors' code
        attn = torch.softmax(dots + self.relative_biases().transpose(-1, -2), dim=-1)
        out = (attn @ v).transpose(1, 2).flatten(2)                           # (b, N, head_dim)
        return self.to_output(out).transpose(1, 2).reshape(b, self.out_channels, s, s)

    def forward(self, x):
        if self.downsample:
            return self.channel_projection(self.pool(x)) + self.attend(self.pool(channel_norm(self.normalization, x)))
        return x + self.attend(channel_norm(self.normalization, x))


class FeedForwardNetwork(nn.Module):
    def __init__(self, channels: int, expansion: int = 4, dropout: float = 0.3, authors_layout: bool = False):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * expansion), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(channels * expansion, channels), nn.Dropout(dropout),
        )
        self.normalization = nn.LayerNorm(channels)
        self.channels, self.authors_layout = channels, authors_layout

    def forward(self, x):
        y = channel_norm(self.normalization, x)
        if self.authors_layout:
            return x + self.ffn(y.reshape(x.shape[0], -1, self.channels)).reshape(x.shape)
        return x + self.ffn(y.transpose(1, -1)).transpose(-1, 1)


class TransformerBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, image_size: int, downsample: bool = False, **kw):
        super().__init__(RelativeAttention2d(in_channels, out_channels, image_size, downsample=downsample, **kw),
                         FeedForwardNetwork(out_channels, dropout=kw.get("dropout", 0.3),
                                            authors_layout=kw.get("authors_layout", False)))


class Head(nn.Module):
    def __init__(self, in_channels: int, n_classes: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_channels, n_classes)

    def forward(self, x):
        return self.fc(self.pool(x).flatten(1))


class CoAtNet(nn.Sequential):
    """`blocks` per stage s1-s4 and `channels` for s0-s4 (s0 is the stem)."""

    def __init__(self, n_classes: int, blocks: list[int] = (2, 4, 12, 2),
                 channels: list[int] = (64, 128, 256, 512, 1024), image_size: int = 64,
                 head_size: int = 32, dropout: float = 0.3, authors_layout: bool = False, kaiming_init: bool = True):
        if len(blocks) != 4 or len(channels) != 5:
            raise ValueError("CoAtNet needs 4 block counts (s1-s4) and 5 channel widths (s0-s4)")
        stages = [nn.Sequential(Stem(channels[0]))]  # nested as in the authors' code (same state_dict keys)
        for i in (1, 2):
            stages.append(nn.Sequential(MBConv(channels[i - 1], channels[i], downsample=True),
                                        *[MBConv(channels[i], channels[i]) for _ in range(blocks[i - 1] - 1)]))
        attn = dict(head_size=head_size, dropout=dropout, authors_layout=authors_layout)
        for i, size in ((3, image_size // 16), (4, image_size // 32)):
            stages.append(nn.Sequential(TransformerBlock(channels[i - 1], channels[i], size, downsample=True, **attn),
                                        *[TransformerBlock(channels[i], channels[i], size, **attn)
                                          for _ in range(blocks[i - 1] - 1)]))
        super().__init__(*stages, Head(channels[4], n_classes))
        if kaiming_init:  # the authors' init_linear (on in their config)
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.kaiming_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

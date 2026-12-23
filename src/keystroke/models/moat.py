"""MOAT as the authors of Paper B built it (their `src/models/moat.py`, MIT license, see THIRD_PARTY_NOTICES.md).

Same layers, same order and the same module names, so their `state_dict` loads into this model and gives the
same outputs (tests/test_models.py checks this against their file). The two timm blocks their code imports
(`DepthwiseSeparableConv`, `SqueezeExcite`, from timm 0.6.13) are written out here with timm's module names,
so the model does not depend on a timm version.

Kept from their code on purpose (the code wins over the paper):
* the stem has stride 2, so on a 64 x 64 spectrogram the attention stages see 4 x 4 (MOAT1) and 2 x 2 (MOAT2);
* with `use_window: true` and `window_size: 16` those maps are zero-padded to 16 x 16 before attention, with no
  mask, and cropped back afterwards (their `window_partition` / `window_reverse`);
* `num_heads` is the size of one head: the attention has in_channels // num_heads heads, and q is scaled by
  num_heads ** -0.5.
"""

import math

import torch
from torch import nn


@torch.no_grad()
def trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0) -> torch.Tensor:
    """timm 0.6.13 `trunc_normal_` (timm/models/layers/weight_init.py), which their MOAT calls: it draws
    differently from torch.nn.init.trunc_normal_, so for the same RNG state it gives timm's numbers."""
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0
    lo, hi = norm_cdf((a - mean) / std), norm_cdf((b - mean) / std)
    tensor.uniform_(2 * lo - 1, 2 * hi - 1)
    tensor.erfinv_()
    tensor.mul_(std * math.sqrt(2.0))
    tensor.add_(mean)
    return tensor.clamp_(min=a, max=b)


def window_partition(x: torch.Tensor, window_size: tuple[int, int]) -> torch.Tensor:
    """[B, C, H, W] -> [B * windows, wh, ww, C], zero-padding H and W up to multiples of the window."""
    _, c, h, w = x.shape
    pad_h = (window_size[0] - h % window_size[0]) % window_size[0]
    pad_w = (window_size[1] - w % window_size[1]) % window_size[1]
    if pad_h or pad_w:
        x = nn.functional.pad(x, (0, pad_w, 0, pad_h))
    b, _, h, w = x.shape
    x = x.view(b, c, h // window_size[0], window_size[0], w // window_size[1], window_size[1])
    return x.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, window_size[0], window_size[1], c)


def window_reverse(windows: torch.Tensor, original_size: tuple[int, int], window_size: tuple[int, int]) -> torch.Tensor:
    """Undo window_partition: [B * windows, wh * ww, C] -> [B, C, H, W] (padding removed)."""
    h, w = original_size
    padded_h = h + (window_size[0] - h % window_size[0]) % window_size[0]
    padded_w = w + (window_size[1] - w % window_size[1]) % window_size[1]
    b = int(windows.shape[0] / (padded_h * padded_w / window_size[0] / window_size[1]))
    out = windows.view(b, padded_h // window_size[0], padded_w // window_size[1], window_size[0], window_size[1], -1)
    out = out.permute(0, 5, 1, 3, 2, 4).contiguous().view(b, -1, padded_h, padded_w)
    return out[:, :, :h, :w]


class BatchNormAct2d(nn.BatchNorm2d):
    """timm's BatchNormAct2d: BatchNorm2d (same parameters and buffers) followed by an activation."""

    def __init__(self, num_features: int, apply_act: bool = True):
        super().__init__(num_features)
        self.drop = nn.Identity()
        self.act = nn.GELU() if apply_act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.drop(super().forward(x)))


class DepthwiseSeparableConv(nn.Module):
    """timm 0.6.13 DepthwiseSeparableConv as their MBConv calls it: 3x3 depthwise conv (padding 1, no bias),
    BN + GELU, 1x1 conv (no bias), BN. Its skip needs stride 1 and equal channels, which never happens here
    (the 1x1 conv always expands), so there is none."""

    def __init__(self, in_chs: int, out_chs: int, stride: int = 1):
        super().__init__()
        self.conv_dw = nn.Conv2d(in_chs, in_chs, 3, stride=stride, padding=1, groups=in_chs, bias=False)
        self.bn1 = BatchNormAct2d(in_chs)
        self.se = nn.Identity()
        self.conv_pw = nn.Conv2d(in_chs, out_chs, 1, bias=False)
        self.bn2 = BatchNormAct2d(out_chs, apply_act=False)
        self.drop_path = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn2(self.conv_pw(self.se(self.bn1(self.conv_dw(x)))))


class SqueezeExcite(nn.Module):
    """timm 0.6.13 efficientnet_blocks.SqueezeExcite (ReLU, sigmoid gate, round(in_chs * rd_ratio) channels)."""

    def __init__(self, in_chs: int, rd_ratio: float = 0.25):
        super().__init__()
        rd = round(in_chs * rd_ratio)
        self.conv_reduce = nn.Conv2d(in_chs, rd, 1, bias=True)
        self.act1 = nn.ReLU(inplace=True)
        self.conv_expand = nn.Conv2d(rd, in_chs, 1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.conv_expand(self.act1(self.conv_reduce(x.mean((2, 3), keepdim=True))))
        return x * self.gate(s)


class MBConvBlock(nn.Module):
    """Pre-norm MBConv: BN, depthwise-separable conv that expands (x4, x2 when downscaling), optional SE,
    1x1 projection; skip = identity, or max-pool + 1x1 conv when downscaling."""

    def __init__(self, in_channels: int, out_channels: int, downscale: bool = False, expand_ratio: float = 4.0,
                 use_se: bool = False):
        super().__init__()
        if not downscale:
            assert in_channels == out_channels, "without downscaling, input and output channels must be equal"
        mid = int(out_channels * expand_ratio // 2) if downscale else int(out_channels * expand_ratio)
        self.main_path = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            DepthwiseSeparableConv(in_channels, mid, stride=2 if downscale else 1),
            SqueezeExcite(mid, rd_ratio=0.25) if use_se else nn.Identity(),
            nn.Conv2d(mid, out_channels, kernel_size=1),
        )
        self.skip_path = (nn.Sequential(nn.MaxPool2d(2, 2), nn.Conv2d(in_channels, out_channels, kernel_size=1))
                          if downscale else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main_path(x) + self.skip_path(x)


def relative_position_index(win_h: int, win_w: int) -> torch.Tensor:
    coords = torch.stack(torch.meshgrid(torch.arange(win_h), torch.arange(win_w), indexing="ij")).flatten(1)
    rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
    rel[:, :, 0] += win_h - 1
    rel[:, :, 1] += win_w - 1
    rel[:, :, 0] *= 2 * win_w - 1
    return rel.sum(-1)


class RelativeSelfAttention(nn.Module):
    def __init__(self, in_channels: int, num_heads: int, window_size: tuple[int, int], attn_drop: float, drop: float):
        super().__init__()
        self.num_heads = in_channels // num_heads  # their naming: num_heads is the head size
        self.scale = num_heads ** -0.5
        self.attn_area = window_size[0] * window_size[1]
        self.qkv_mapping = nn.Linear(in_channels, 3 * in_channels, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)  # created but never applied, as in their forward
        self.proj = nn.Linear(in_channels, in_channels, bias=True)
        self.proj_drop = nn.Dropout(drop)
        self.softmax = nn.Softmax(dim=-1)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), self.num_heads))
        self.register_buffer("relative_position_index", relative_position_index(*window_size))
        trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv_mapping(x).reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        bias = bias.view(self.attn_area, self.attn_area, -1).permute(2, 0, 1).contiguous().unsqueeze(0)
        attn = self.softmax((q * self.scale) @ k.transpose(-2, -1) + bias)
        return self.proj_drop(self.proj((attn @ v).transpose(1, 2).reshape(b, n, -1)))


class MOATAttention(nn.Module):
    """Pre-norm (LayerNorm) relative self-attention with a residual, over windows or over the whole map.
    (Their class is spelled MOATAttnetion; only the attribute name `moat_attention` reaches the state_dict.)"""

    def __init__(self, in_channels: int, img_size: tuple[int, int], num_heads: int, window_size: tuple[int, int],
                 use_window: bool, attn_drop: float, drop: float):
        super().__init__()
        self.use_window = use_window
        self.window_size = window_size if use_window else img_size
        self.norm_1 = nn.LayerNorm(in_channels)
        self.attention = RelativeSelfAttention(in_channels, num_heads, self.window_size, attn_drop, drop)
        self.drop_path = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if self.use_window:
            t = window_partition(x, self.window_size).view(-1, self.window_size[0] * self.window_size[1], c)
            return window_reverse(t + self.attention(self.norm_1(t)), (h, w), self.window_size)
        t = x.flatten(2).transpose(1, 2).contiguous()
        out = t + self.attention(self.norm_1(t))
        return out.transpose(1, 2).contiguous().view(b, c, h, w)


class MOATBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, img_size: tuple[int, int], num_heads: int,
                 window_size: tuple[int, int], use_window: bool, downscale: bool, attn_drop: float, drop: float):
        super().__init__()
        self.mb_conv = MBConvBlock(in_channels, out_channels, downscale=downscale, use_se=False)
        self.moat_attention = MOATAttention(out_channels, img_size, num_heads, window_size, use_window,
                                            attn_drop, drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.moat_attention(self.mb_conv(x))


class MOAT(nn.Module):
    """Stem (two 3x3 convs, the first with stride 2), two MBConv stages with SE, two MOAT stages, average pool,
    linear head. Arguments as in their configs/config.yaml (`img_size`, `in_channels`, `embed_dim`, `depths`,
    `channels`, `attn_drop`, `drop`, `use_window`, `window_size`); `n_classes` is our name for num_classes."""

    def __init__(self, n_classes: int, depths: list[int] = (2, 3, 7, 2), channels: list[int] = (96, 192, 384, 768),
                 img_size: int = 64, in_channels: int = 1, embed_dim: int = 64, num_heads: int = 32,
                 use_window: bool = False, window_size: int = 8, attn_drop: float = 0.0, drop: float = 0.0,
                 kaiming_init: bool = True):
        super().__init__()
        if len(depths) != 4 or len(channels) != 4:
            raise ValueError("MOAT here has four stages (their configs never use a fifth)")
        self.stem = nn.Sequential(nn.Conv2d(in_channels, embed_dim, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(embed_dim, embed_dim, 3, stride=1, padding=1), nn.GELU())
        self.MBConv1 = nn.ModuleList([MBConvBlock(embed_dim if i == 0 else channels[0], channels[0],
                                                  downscale=i == 0, use_se=True) for i in range(depths[0])])
        self.MBConv2 = nn.ModuleList([MBConvBlock(channels[0] if i == 0 else channels[1], channels[1],
                                                  downscale=i == 0, use_se=True) for i in range(depths[1])])
        attn = dict(num_heads=num_heads, window_size=(window_size, window_size), use_window=use_window,
                    attn_drop=attn_drop, drop=drop)
        self.MOAT1 = nn.ModuleList([MOATBlock(channels[1] if i == 0 else channels[2], channels[2],
                                              (img_size // 16, img_size // 16), downscale=i == 0, **attn)
                                    for i in range(depths[2])])
        self.MOAT2 = nn.ModuleList([MOATBlock(channels[2] if i == 0 else channels[3], channels[3],
                                              (img_size // 32, img_size // 32), downscale=i == 0, **attn)
                                    for i in range(depths[3])])
        self.head = nn.Linear(channels[-1], n_classes)
        if kaiming_init:  # the authors' init_linear (init_linear: true in their runs), applied after building,
            for m in self.modules():  # in the same order as their model.apply(init_linear)
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.kaiming_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for block in (*self.MBConv1, *self.MBConv2, *self.MOAT1, *self.MOAT2):
            x = block(x)
        return self.head(x.mean(dim=(2, 3)))

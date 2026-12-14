"""1D U-Net and FNO for KS, following PDE-Refiner (Appendix D.1 and E.1).

Models predict the scaled residual (u_next - u) / OUTPUT_SCALE; `step` returns the next state.
`first_layer` and `last_layer` stay unquantized.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

OUTPUT_SCALE = 0.3
FULL_UNET_CHANNELS = (64, 128, 256, 1024)  # full size, about 56M parameters


def step(model, u, dt, dx):
    return u + OUTPUT_SCALE * model(u, dt, dx)


def sinusoidal(v, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(1e4) * torch.arange(half, dtype=v.dtype, device=v.device) / half)
    angle = v[:, None] * freqs
    return torch.cat([angle.sin(), angle.cos()], dim=1)


class Conditioning(nn.Module):
    """Embeds dt and dx, scaled to about 1000 so the sinusoids resolve their small range."""

    def __init__(self, emb_dim, cond_dim):
        super().__init__()
        self.emb_dim = emb_dim
        self.fc1 = nn.Linear(2 * emb_dim, cond_dim)
        self.fc2 = nn.Linear(cond_dim, cond_dim)

    def forward(self, dt, dx):
        e = torch.cat([sinusoidal(dt / 0.2 * 1000, self.emb_dim), sinusoidal(dx / 0.25 * 1000, self.emb_dim)], dim=1)
        return self.fc2(F.gelu(self.fc1(e)))


def scale_shift(h, film, cond):
    scale, shift = film(cond)[..., None].chunk(2, dim=1)
    return h * (1 + scale) + shift


def conv3(in_ch, out_ch, stride=1):
    return nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, padding_mode="circular")


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = conv3(in_ch, out_ch)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        self.conv2 = conv3(out_ch, out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(F.gelu(self.norm1(x)))
        h = scale_shift(self.norm2(h), self.film, cond)
        h = self.conv2(F.gelu(h))
        return h + self.skip(x)


class Up(nn.Module):
    """Stride-2 transposed convolution, made periodic by circular padding and cropping."""

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.ConvTranspose1d(ch, ch, 4, stride=2)

    def forward(self, x):
        return self.conv(F.pad(x, (1, 1), mode="circular"))[..., 3:-3]


class UNet1d(nn.Module):
    first_layer = "lift"
    last_layer = "head"

    def __init__(self, channels=(16, 32, 64, 256), n_blocks=2):
        super().__init__()
        cond_dim = 4 * channels[0]
        self.cond = Conditioning(channels[0], cond_dim)
        self.lift = conv3(1, channels[0])

        self.encoder = nn.ModuleList()
        now, skips = channels[0], [channels[0]]
        for level, out in enumerate(channels):
            for _ in range(n_blocks):
                self.encoder.append(ResBlock(now, out, cond_dim))
                now = out
                skips.append(now)
            if level < len(channels) - 1:
                self.encoder.append(conv3(now, now, stride=2))
                skips.append(now)

        self.middle = nn.ModuleList(ResBlock(now, now, cond_dim) for _ in range(2))

        self.decoder = nn.ModuleList()
        for level in reversed(range(len(channels))):
            for block in range(n_blocks + 1):
                # The last block of a level already moves to the next level's width.
                out = channels[level] if block < n_blocks else channels[max(level - 1, 0)]
                self.decoder.append(ResBlock(now + skips.pop(), out, cond_dim))
                now = out
            if level > 0:
                self.decoder.append(Up(now))

        self.final_norm = nn.GroupNorm(8, channels[0])
        self.head = conv3(channels[0], 1)

    def forward(self, u, dt, dx):
        cond = self.cond(dt, dx)
        x = self.lift(u[:, None])
        skips = [x]
        for layer in self.encoder:
            x = layer(x, cond) if isinstance(layer, ResBlock) else layer(x)
            skips.append(x)
        for layer in self.middle:
            x = layer(x, cond)
        for layer in self.decoder:
            x = layer(torch.cat([x, skips.pop()], dim=1), cond) if isinstance(layer, ResBlock) else layer(x)
        return self.head(F.gelu(self.final_norm(x)))[:, 0]


def round_fp16(x):
    """Rounds to FP16 in the forward pass only: FP16 gradients would flush the FNO's ~1e-7 gradients to zero."""
    return x + (x.half().type(torch.float32) - x).detach()


class SpectralConv1d(nn.Module):
    def __init__(self, ch, modes):
        super().__init__()
        self.modes = modes
        self.fp16 = False  # set by quantize_model
        # Stored as (in, out, mode, re/im) so the real and imaginary parts quantize separately.
        self.weight = nn.Parameter(torch.rand(ch, ch, modes, 2) / ch**2)

    def forward(self, x):
        if self.fp16:
            x = round_fp16(x)
        coeffs = torch.fft.rfft(x, dim=-1)[..., : self.modes]
        if self.fp16:
            coeffs = torch.complex(round_fp16(coeffs.real), round_fp16(coeffs.imag))
        out = torch.einsum("bix,iox->box", coeffs, torch.view_as_complex(self.weight))
        y = torch.fft.irfft(out, n=x.shape[-1], dim=-1)
        return round_fp16(y) if self.fp16 else y


class FNO1d(nn.Module):
    first_layer = "lift"
    last_layer = "head"

    def __init__(self, hidden=64, n_layers=8, modes=32):
        super().__init__()
        cond_dim = 4 * 16
        self.cond = Conditioning(16, cond_dim)
        self.lift = nn.Conv1d(1, hidden, 1)
        self.spectral = nn.ModuleList(SpectralConv1d(hidden, modes) for _ in range(n_layers))
        self.bypass = nn.ModuleList(nn.Conv1d(hidden, hidden, 1) for _ in range(n_layers))
        self.film = nn.ModuleList(nn.Linear(cond_dim, 2 * hidden) for _ in range(n_layers))
        self.head = nn.Conv1d(hidden, 1, 1)

    def forward(self, u, dt, dx):
        cond = self.cond(dt, dx)
        x = self.lift(u[:, None])
        for spectral, bypass, film in zip(self.spectral, self.bypass, self.film):
            x = F.gelu(scale_shift(spectral(x) + bypass(x), film, cond))
        return self.head(x)[:, 0]


def build_model(name, width):
    """`width` scales the channels of the full-size model."""
    if name == "unet":
        return UNet1d(tuple(max(8, int(c * width) // 8 * 8) for c in FULL_UNET_CHANNELS))
    if name == "fno":
        return FNO1d(hidden=int(256 * width))
    raise ValueError(name)

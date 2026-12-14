"""Fake quantization following van den Dool et al. (2023).

Only the weights and inputs of matrix-multiply layers are quantized; biases and the first and last layers stay
float. Weights use per-channel symmetric scales, activations one asymmetric range per tensor.
"""

import copy
import math

import torch
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.utils import parametrize

from .models import SpectralConv1d


def _straight_through(x, q):
    """Returns q exactly under no_grad, where x + (q - x) would add roundoff."""
    return x + (q - x).detach() if torch.is_grad_enabled() else q


class WeightQuant(nn.Module):
    def __init__(self, bits, channel_axis):
        super().__init__()
        self.bits = bits
        self.channel_axis = channel_axis

    def forward(self, w):
        dims = [d for d in range(w.ndim) if d != self.channel_axis]
        scale = w.detach().abs().amax(dims, keepdim=True) / (2 ** (self.bits - 1) - 1)
        scale = scale.clamp_min(1e-12)  # an all-zero channel stays zero
        return _straight_through(w, (w / scale).round() * scale)


class ActQuant(nn.Module):
    """Modes: `calibrate` records the range, `quant` rounds, `noise` adds Gaussian noise of variance s^2/12."""

    def __init__(self, bits):
        super().__init__()
        self.bits = bits
        self.mode = "calibrate"
        self.count_clips = True  # must be off under torch.func, which forbids buffer updates
        self.register_buffer("lo", torch.tensor(0.0))
        self.register_buffer("hi", torch.tensor(0.0))
        self.register_buffer("clipped", torch.tensor(0.0))
        self.register_buffer("seen", torch.tensor(0.0))

    def forward(self, x):
        if self.mode == "calibrate":
            self.lo = torch.minimum(self.lo, x.min().detach())
            self.hi = torch.maximum(self.hi, x.max().detach())
            return x
        s = (self.hi - self.lo) / (2**self.bits - 1)
        if s == 0:  # the tensor was identically zero during calibration
            return x
        if self.mode == "noise":
            return x + torch.randn_like(x) * s / math.sqrt(12)
        if self.count_clips:
            self.clipped += ((x < self.lo) | (x > self.hi)).sum().detach()
            self.seen += x.numel()
        clamped = x.clamp(self.lo, self.hi)  # values outside the range get no gradient, as in FakeQuantize
        q = ((clamped - self.lo) / s).round() * s + self.lo
        return _straight_through(clamped, q)


def _quant_input(module, args):
    return (module.act_quant(args[0]),) + args[1:]


def _out_channel_axis(module):
    if isinstance(module, SpectralConv1d):
        return 1
    return 1 if isinstance(module, _ConvNd) and module.transposed else 0


def quantizable_layers(model):
    exempt = {model.first_layer, model.last_layer}
    return [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, (_ConvNd, nn.Linear, SpectralConv1d)) and name not in exempt
    ]


def quantize_model(model, weight_bits=None, act_bits=None, only=None, fp16=True):
    """Returns a quantized copy. `only` limits quantization to the named layers."""
    model = copy.deepcopy(model)
    for name, m in quantizable_layers(model):
        if only is not None and name not in only:
            continue
        if weight_bits:
            parametrize.register_parametrization(m, "weight", WeightQuant(weight_bits, _out_channel_axis(m)))
        if isinstance(m, SpectralConv1d):
            m.fp16 = fp16  # spectral layers get FP16 instead of integer activations
        elif act_bits:
            m.act_quant = ActQuant(act_bits).to(m.weight.device)
            m.register_forward_pre_hook(_quant_input)
    return model


def act_quantizers(model):
    return [m for m in model.modules() if isinstance(m, ActQuant)]


def set_mode(model, mode):
    for m in act_quantizers(model):
        m.mode = mode


@torch.no_grad()
def calibrate(model, batches):
    """Records activation ranges, with any weight quantization already active."""
    for m in act_quantizers(model):
        m.lo.zero_(), m.hi.zero_(), m.clipped.zero_(), m.seen.zero_()
    set_mode(model, "calibrate")
    for args in batches:
        model(*args)
    set_mode(model, "quant")
    return model


def copy_ranges(model, source):
    """Gives `model` the activation ranges of `source`, a model quantized the same way."""
    for m, s in zip(act_quantizers(model), act_quantizers(source), strict=True):
        m.lo.copy_(s.lo), m.hi.copy_(s.hi)
        m.mode = "quant"
    return model


def clip_fraction(model):
    quantizers = act_quantizers(model)
    seen = sum(m.seen.item() for m in quantizers)
    return sum(m.clipped.item() for m in quantizers) / seen if seen else 0.0


def float_state(model):
    """The underlying float weights of a possibly quantized model."""
    state = {}
    for key, value in model.state_dict().items():
        if ".act_quant." not in key:
            state[key.replace(".parametrizations.weight.original", ".weight")] = value
    return state

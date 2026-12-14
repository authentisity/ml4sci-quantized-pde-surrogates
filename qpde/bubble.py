"""BubbleML pool boiling (course file, 128 x 128): data, U-Net, training and evaluation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .evaluate import (
    BIT_WIDTHS,
    ISOLATION,
    NOISE_FLOOR_DRAWS,
    NOISE_FLOOR_SIZE,
    STATE_BITS,
    parse_widths,
    quantize_state,
)
from .quant import calibrate, clip_fraction, copy_ranges, float_state, quantize_model, set_mode

COURSE_FILE = "data/bubbleml/bubbleml2_Twall106_128.npz"
N_TRAIN = 600  # train on the first 600 frames, as in the course
HORIZON = 100
START_EVERY = 10
# 0.7 is the headline threshold, chosen on training frames 500-599; 0.5 and 0.85 are secondary.
L2_THRESHOLDS = (0.5, 0.7, 0.85)
THETA_TOLERANCE = 0.05  # diagnostic only, not a stopping rule

HEATER_MIN_THETA = 0.2  # bottom-row mean: about 0.3 over the heater, about 0.1 elsewhere
NOISE_SIGMA = 0.05  # standardized units, as in the course
PUSHFORWARD_K = 3


class BubbleData:
    """Time split of the single run. Fields are (theta, u, v); rows run upward from the heated wall."""

    def __init__(self, path=COURSE_FILE, device="cpu"):
        d = np.load(path)
        frames = np.stack([d["temperature"], d["velx"], d["vely"]], axis=1).astype(np.float32)
        frames = torch.from_numpy(frames).to(device)
        self.train, self.test = frames[:N_TRAIN], frames[N_TRAIN:]
        self.wall_distance = float(d["y"][0])
        self.heater = self.train[:, 0, 0].mean(0) > HEATER_MIN_THETA

    def stats(self):
        du = self.train[1:] - self.train[:-1]
        return self.train.mean((0, 2, 3)), self.train.std((0, 2, 3)), du.mean((0, 2, 3)), du.std((0, 2, 3))

    def state_range(self):
        return self.train.amin((0, 2, 3)).view(1, 3, 1, 1), self.train.amax((0, 2, 3)).view(1, 3, 1, 1)

    def calibration_batches(self, batch_size=32):
        return [(self.train[i : i + batch_size],) for i in range(0, N_TRAIN, batch_size)]


def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.GELU(),
        nn.Conv2d(o, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.GELU(),
    )


class BubbleUNet(nn.Module):
    """The course U-Net, predicting standardized increments of all three fields."""

    first_layer = "enc.0.0"
    last_layer = "out"

    def __init__(self, mu, sd, mu_du, sd_du, ch=(16, 32, 64, 128)):
        super().__init__()
        for name, value in (("mu", mu), ("sd", sd), ("mu_du", mu_du), ("sd_du", sd_du)):
            self.register_buffer(name, value.view(1, 3, 1, 1))
        self.enc = nn.ModuleList([_block(3, ch[0]), _block(ch[0], ch[1]), _block(ch[1], ch[2])])
        self.mid = _block(ch[2], ch[3])
        self.up = nn.ModuleList([nn.Conv2d(ch[i + 1], ch[i], 3, padding=1) for i in (2, 1, 0)])
        self.dec = nn.ModuleList([_block(2 * ch[i], ch[i]) for i in (2, 1, 0)])
        self.out = nn.Conv2d(ch[0], 3, 1)

    def increment(self, x):
        x = (x - self.mu) / self.sd
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
            x = dec(torch.cat([x, skip], dim=1))
        return self.out(x)

    def forward(self, x):
        return x + self.mu_du + self.sd_du * self.increment(x)


@torch.no_grad()
def rollout(model, x0, steps, state_bits=None, state_range=None, clamp=False):
    """Autoregressive rollout. Returns (N, steps + 1, 3, H, W).

    `clamp` clips each field to `state_range` without rounding.
    """
    frames = [x0]
    for _ in range(steps):
        x = model(frames[-1])
        if state_bits:
            x = quantize_state(x, state_bits, *state_range)
        elif clamp:
            x = torch.maximum(torch.minimum(x, state_range[1]), state_range[0])
        frames.append(x)
    return torch.stack(frames, dim=1)


def theta_l2(pred, true):
    """Relative L2 error of theta per start and step, shape (N, T + 1)."""
    p, t = pred[:, :, 0].flatten(2), true[:, :, 0].flatten(2)
    return (p - t).norm(dim=-1) / t.norm(dim=-1)


def cells_out_of_bounds(pred):
    """Fraction of theta cells outside [0, 1] plus the tolerance, per start and step."""
    theta = pred[:, :, 0].flatten(2)
    return ((theta < -THETA_TOLERANCE) | (theta > 1 + THETA_TOLERANCE) | ~theta.isfinite()).float().mean(-1)


def stable_steps(l2, threshold):
    """Steps until the error first exceeds the threshold, interpolated, per start (the horizon if never)."""
    l2 = l2.nan_to_num(nan=float("inf"))
    failed = l2 > threshold
    k = failed.int().argmax(1)
    starts = torch.arange(len(l2), device=l2.device)
    before, after = l2[starts, k - 1], l2[starts, k]
    steps = k - 1 + (threshold - before) / (after - before)
    return torch.where(failed.any(1), steps, torch.full_like(steps, l2.shape[1] - 1))


def radial_spectrum(theta):
    """Mean energy of theta by integer |k| from 1, as in Lecture 7. Shape (..., n, n)."""
    n = theta.shape[-1]
    power = (torch.fft.fft2(theta - theta.mean((-2, -1), keepdim=True)) / n**2).abs() ** 2
    power = power.reshape(-1, n, n).mean(0)
    k = torch.fft.fftfreq(n, device=theta.device) * n
    radius = (k[:, None] ** 2 + k[None, :] ** 2).sqrt()
    return [power[(radius >= a - 0.5) & (radius < a + 0.5)].sum().item() for a in range(1, n // 2)]


def heater_flux(theta, heater, wall_distance):
    """Dimensionless wall gradient of theta over the heater (theta = 1 at the wall).

    Only a proxy for heat flux: the file has no phase field, so vapor conductivity is ignored.
    Compare across models only.
    """
    return (1 - theta[..., 0, :])[..., heater].mean(-1) / wall_distance


def finite_list(t):
    return t.nan_to_num(nan=1e6, posinf=1e6, neginf=-1e6).tolist()


class Evaluator:
    def __init__(self, data):
        self.data = data
        starts = range(0, len(data.test) - HORIZON, START_EVERY)
        self.true = torch.stack([data.test[s : s + HORIZON + 1] for s in starts])
        self.calib = data.calibration_batches()
        self.true_flux = self.flux(self.true)

    def flux(self, frames):
        return heater_flux(frames[:, :, 0], self.data.heater, self.data.wall_distance)

    def steps(self, pred, true=None):
        l2 = theta_l2(pred, self.true if true is None else true)
        return {str(t): stable_steps(l2, t).tolist() for t in L2_THRESHOLDS}

    def one_step_error(self, model):
        x = self.data.test
        with torch.no_grad():
            pred = torch.cat([model(x[i : i + 32]) for i in range(0, len(x) - 1, 32)])[: len(x) - 1]
        return theta_l2(pred[:, None], x[1:, None])[:, 0].mean().item()

    def full_report(self, model, **kwargs):
        pred = rollout(model, self.true[:, 0], HORIZON, **kwargs)
        flux = self.flux(pred)
        bias = (flux.mean(1) - self.true_flux.mean(1)).abs() / self.true_flux.mean(1)
        return {
            "stable_steps": self.steps(pred),
            "one_step_error": self.one_step_error(model),
            "relative_l2": finite_list(theta_l2(pred, self.true).mean(0)),
            "cells_out_of_bounds": cells_out_of_bounds(pred).mean(0).tolist(),
            "spectrum": radial_spectrum(pred[:, 1:, 0].nan_to_num()),
            "mean_theta": finite_list(pred[:, :, 0].mean((-2, -1)).mean(0)),
            "heater_flux": finite_list(flux.mean(0)),
            "heater_flux_bias": finite_list(bias.mean()),
        }

    def noise_floor(self, model):
        rms = self.true[:, 0].pow(2).mean((-2, -1), keepdim=True).sqrt()
        draws = []
        for _ in range(NOISE_FLOOR_DRAWS):
            x0 = self.true[:, 0] + NOISE_FLOOR_SIZE * rms * torch.randn_like(self.true[:, 0])
            draws.append(self.steps(rollout(model, x0, HORIZON)))
        return {str(t): [float(np.mean(d[str(t)])) for d in draws] for t in L2_THRESHOLDS}

    def float64_steps(self, model):
        true = self.true.double()
        pred = rollout(model.double(), true[:, 0], HORIZON)
        model.float()
        return self.steps(pred, true)

    def quantized_report(self, model, weight_bits, act_bits, ranges_from=None):
        """`ranges_from`: a model whose activation ranges to keep instead of calibrating (QAT)."""
        q = quantize_model(model, weight_bits, act_bits)
        q = calibrate(q, self.calib) if ranges_from is None else copy_ranges(q, ranges_from)
        report = self.full_report(q)
        report["clip_fraction"] = clip_fraction(q)
        return report

    def persistence_l2(self):
        return theta_l2(self.true[:, :1].expand_as(self.true), self.true).mean(0).tolist()


def training_batch(args, data, model):
    pushforward = args.method == "pushforward" and not args.init
    k = torch.randint(1, PUSHFORWARD_K + 1, (1,)).item() if pushforward else 1
    i = torch.randint(0, N_TRAIN - k, (args.batch_size,), device=args.device)
    x, y = data.train[i], data.train[i + k]
    with torch.no_grad():
        for _ in range(k - 1):
            x = model(x)
    if args.method == "noise" and not args.init:
        x = x + NOISE_SIGMA * model.sd * torch.randn_like(x)
    return x, y


def prepare_model(args, data):
    model = BubbleUNet(*data.stats()).to(args.device)
    if args.init is None:
        return model
    ckpt = torch.load(args.init, map_location=args.device)
    args.method = ckpt["config"]["method"]
    model.load_state_dict(ckpt["model"])
    weight_bits = args.wbits if args.finetune == "qat" else None
    act_bits = None if args.finetune == "float" else args.abits
    model = calibrate(quantize_model(model, weight_bits, act_bits), data.calibration_batches())
    if args.finetune == "matched-noise":
        set_mode(model, "noise")
    return model


def train(args):
    torch.manual_seed(args.seed)
    data = BubbleData(args.data, args.device)
    model = prepare_model(args, data)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4 if args.finetune else 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    start = time.time()
    for iteration in range(args.iters):
        x, y = training_batch(args, data, model)
        loss = F.mse_loss(model.increment(x), (y - x - model.mu_du) / model.sd_du)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if iteration % max(1, args.iters // 20) == 0 or iteration == args.iters - 1:
            print(
                f"iter {iteration:6d}  loss {loss.item():.3e}  {(iteration + 1) / (time.time() - start):.1f} it/s",
                flush=True,
            )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": float_state(model), "config": vars(args), "seconds": time.time() - start}, args.out)


def mean_steps(report):
    return "  ".join(f"{np.mean(v):5.1f}" for v in report["stable_steps"].values())


def qat_ranges(config, data):
    """Rebuilds the activation ranges a QAT checkpoint was trained with (see evaluate.qat_ranges)."""
    init = BubbleUNet(*data.stats()).to(data.train.device)
    init.load_state_dict(torch.load(config["init"], map_location=data.train.device)["model"])
    return calibrate(quantize_model(init, config["wbits"], config["abits"]), data.calibration_batches())


def evaluate(args):
    data = BubbleData(args.data, args.device)
    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = BubbleUNet(*data.stats()).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ev = Evaluator(data)
    if args.widths:
        cfg = ckpt["config"]
        ranges = qat_ranges(cfg, data) if cfg.get("finetune") == "qat" else None
        results = {
            "config": ckpt["config"],
            "float32": ev.full_report(model),
            "quantized": {
                f"W{w}A{a}": ev.quantized_report(
                    model, w, a, ranges if (w, a) == (cfg.get("wbits"), cfg.get("abits")) else None
                )
                for w, a in parse_widths(args.widths)
            },
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results))
        for name, r in results["quantized"].items():
            print(
                f"{name:8s} {mean_steps(r)}  one-step {r['one_step_error']:.3f}  flux bias {r['heater_flux_bias']:.3f}"
            )
        return
    results = {
        "config": ckpt["config"],
        "persistence_l2": ev.persistence_l2(),
        "true_heater_flux": finite_list(ev.true_flux.mean(0)),
        "float32": ev.full_report(model),
        "float64_steps": ev.float64_steps(model),
        "noise_floor": ev.noise_floor(model),
        "quantized": {f"W{w}A{a}": ev.quantized_report(model, w, a) for w, a in BIT_WIDTHS},
        "isolation": {k: ev.quantized_report(model, *bits) for k, bits in ISOLATION.items()},
        "state_stress": {
            f"state{b}": ev.full_report(model, state_bits=b, state_range=data.state_range()) for b in STATE_BITS
        },
        "state_clamp": ev.full_report(model, clamp=True, state_range=data.state_range()),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results))

    print("mean stable steps at L2 thresholds", L2_THRESHOLDS)
    print(f"float32  {mean_steps(results['float32'])}  one-step {results['float32']['one_step_error']:.3f}")
    for name, values in results["noise_floor"].items():
        print(f"noise floor at {name}: p5 {np.percentile(values, 5):.1f}, spread {min(values):.1f}-{max(values):.1f}")
    for group in ("quantized", "isolation", "state_stress"):
        for name, r in results[group].items():
            print(
                f"{name:8s} {mean_steps(r)}  one-step {r['one_step_error']:.3f}  flux bias {r['heater_flux_bias']:.3f}"
            )
    r = results["state_clamp"]
    print(f"clamp    {mean_steps(r)}  one-step {r['one_step_error']:.3f}  flux bias {r['heater_flux_bias']:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=COURSE_FILE)
    parser.add_argument("--device", default="cuda")
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    t.add_argument("--method", choices=["onestep", "noise", "pushforward"], default="onestep")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--iters", type=int, default=2000)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--init")
    t.add_argument("--finetune", choices=["qat", "matched-noise", "float"])  # float: the control, no quantizers
    t.add_argument("--wbits", type=int)
    t.add_argument("--abits", type=int)
    t.add_argument("--out", required=True)
    e = commands.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--widths", help="only these bit widths, and no noise floor or stress tests")
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False  # TF32 would add its own rounding
    {"train": train, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    main()

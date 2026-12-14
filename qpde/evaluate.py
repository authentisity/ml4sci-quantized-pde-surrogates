"""KS rollouts, stability metrics and the evaluation of one checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.func import jvp, vjp

from .data import SECONDS_PER_STEP, KSData
from .models import build_model, step
from .quant import calibrate, clip_fraction, copy_ranges, quantize_model

CORR_THRESHOLD = 0.8
BIT_WIDTHS = [(16, 16), (8, 16), (8, 8), (4, 8), (4, 4)]
ISOLATION = {"W4_only": (4, None), "A4_only": (None, 4)}
STATE_BITS = [16, 8]
NOISE_FLOOR_DRAWS = 32
NOISE_FLOOR_SIZE = 1e-6


def quantize_state(u, bits, lo, hi):
    s = (hi - lo) / (2**bits - 1)
    return ((u.clamp(lo, hi) - lo) / s).round() * s + lo


@torch.no_grad()
def rollout(model, u0, dt, dx, steps, state_bits=None, state_range=None):
    """Autoregressive rollout. Returns (N, steps + 1, X)."""
    frames = [u0]
    for _ in range(steps):
        u = step(model, frames[-1], dt, dx)
        if state_bits:
            u = quantize_state(u, state_bits, *state_range)
        frames.append(u)
    return torch.stack(frames, dim=1)


def correlation(pred, true):
    """Pearson correlation per trajectory and step, shape (N, T)."""
    p = pred - pred.mean(-1, keepdim=True)
    t = true - true.mean(-1, keepdim=True)
    return (p * t).sum(-1) / (p.norm(dim=-1) * t.norm(dim=-1)).clamp_min(1e-30)


def time_below(curve, threshold=CORR_THRESHOLD):
    """First crossing below the threshold in seconds, interpolated. Never crossing returns the horizon."""
    below = np.flatnonzero(curve < threshold)
    if len(below) == 0:
        return (len(curve) - 1) * SECONDS_PER_STEP
    k = below[0]
    if k == 0:
        return 0.0
    frac = (curve[k - 1] - threshold) / (curve[k - 1] - curve[k])
    return float((k - 1 + frac) * SECONDS_PER_STEP)


def stable_times(corr):
    """The published statistic (threshold of the mean curve) and the per-trajectory times."""
    corr = corr.cpu().numpy()
    return time_below(np.nan_to_num(corr.mean(0))), [time_below(np.nan_to_num(c)) for c in corr]


def relative_l2(pred, true):
    return ((pred - true).norm(dim=-1) / true.norm(dim=-1)).mean(0)


def spectrum(u):
    """Power by wavenumber, averaged over trajectories and space-time."""
    return (torch.fft.rfft(u, dim=-1).abs() ** 2).mean(dim=(0, 1)) / u.shape[-1] ** 2


def sigma_max(f, u, iters=30):
    """Largest singular value of the Jacobian of f at each sample of u, by power iteration."""
    v = torch.randn_like(u)
    _, pullback = vjp(f, u)
    for _ in range(iters):
        v = v / v.norm(dim=-1, keepdim=True)
        _, jv = jvp(f, (u,), (v,))
        v = pullback(jv)[0]
    return v.norm(dim=-1).sqrt()


def growth_rate(f, states, eps=None):
    """Mean log growth per step of a tangent vector carried along `states`, shape (T, N, X).

    `eps` switches to central differences, needed through activation rounding; keep it well above the quantizer step.
    """
    v = torch.randn_like(states[0])
    v = v / v.norm(dim=-1, keepdim=True)
    log_growth = []
    for u in states[:-1]:
        if eps is None:
            _, v = jvp(f, (u,), (v,))
        else:
            with torch.no_grad():
                v = (f(u + eps * v) - f(u - eps * v)) / (2 * eps)
        norm = v.norm(dim=-1, keepdim=True)
        log_growth.append(norm.log())
        v = v / norm
    return torch.cat(log_growth, dim=-1).mean(-1)


class Evaluator:
    def __init__(self, data_dir, device):
        self.test = KSData(data_dir, "test", device)
        self.calib = KSData(data_dir, "train", device).calibration_batches()
        self.true = self.test.rollout_frames()
        self.u0, self.dt, self.dx = self.true[:, 0], self.test.dt, self.test.dx
        self.steps = self.true.shape[1] - 1
        self.state_range = (self.calib_state_min(), self.calib_state_max())

    def calib_state_min(self):
        return min(b[0].min().item() for b in self.calib)

    def calib_state_max(self):
        return max(b[0].max().item() for b in self.calib)

    def one_step_mse(self, model):
        with torch.no_grad():
            errors = [
                (step(model, self.true[:, k], self.dt, self.dx) - self.true[:, k + 1]) ** 2 for k in range(self.steps)
            ]
        return torch.stack(errors).mean().item()

    def score(self, model, u0=None, **kwargs):
        pred = rollout(model, self.u0 if u0 is None else u0, self.dt, self.dx, self.steps, **kwargs)
        return pred, stable_times(correlation(pred, self.true))

    def full_report(self, model):
        pred, (mean_time, per_traj) = self.score(model)
        return {
            "stable_time": mean_time,
            "per_trajectory": per_traj,
            "one_step_mse": self.one_step_mse(model),
            "relative_l2": relative_l2(pred, self.true).tolist(),
            "correlation": correlation(pred, self.true).mean(0).nan_to_num().tolist(),
            "spectrum": spectrum(pred[:, 1:]).tolist(),
            "error_spectrum": spectrum((pred - self.true)[:, 1:]).tolist(),
            "mean_drift": pred.mean(-1).abs().mean(0).nan_to_num().tolist(),
        }

    def noise_floor(self, model):
        times = []
        for _ in range(NOISE_FLOOR_DRAWS):
            rms = self.u0.pow(2).mean(-1, keepdim=True).sqrt()
            u0 = self.u0 + NOISE_FLOOR_SIZE * rms * torch.randn_like(self.u0)
            times.append(self.score(model, u0=u0)[1][0])
        return times

    def float64_time(self, model, data_dir):
        test = KSData(data_dir, "test", self.u0.device, dtype=torch.float64)
        true = test.rollout_frames()
        pred = rollout(model.double(), true[:, 0], test.dt, test.dx, self.steps)
        model.float()
        return stable_times(correlation(pred, true))[0]

    def quantized_report(self, model, weight_bits, act_bits, ranges_from=None):
        """`ranges_from`: a model whose activation ranges to keep instead of calibrating (QAT)."""
        q = quantize_model(model, weight_bits, act_bits)
        q = calibrate(q, self.calib) if ranges_from is None else copy_ranges(q, ranges_from)
        report = self.full_report(q)
        report["clip_fraction"] = clip_fraction(q)
        return report

    def state_stress(self, model, bits):
        return self.score(model, state_bits=bits, state_range=self.state_range)[1][0]


def parse_widths(text):
    """ "W4A8,W4A4" -> [(4, 8), (4, 4)]."""
    return [tuple(int(b) for b in w[1:].split("A")) for w in text.split(",")]


def qat_ranges(config, device):
    """Rebuilds the activation ranges a QAT checkpoint was trained with; QAT models are not recalibrated."""
    torch.manual_seed(config["seed"])
    init = build_model(config["model"], config["width"]).to(device)  # same RNG order as train.py
    init.load_state_dict(torch.load(config["init"], map_location=device)["model"])
    batches = KSData(config["data_dir"], "train", device).calibration_batches()
    return calibrate(quantize_model(init, config["wbits"], config["abits"]), batches)


def quantized_reports(ev, model, config, widths, device):
    ranges = qat_ranges(config, device) if config.get("finetune") == "qat" else None
    trained = (config.get("wbits"), config.get("abits"))
    return {f"W{w}A{a}": ev.quantized_report(model, w, a, ranges if (w, a) == trained else None) for w, a in widths}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data-dir", default="data/ks")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--widths", help="only these bit widths, and no noise floor or stress tests")
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    ckpt = torch.load(args.ckpt, map_location=args.device)
    config = ckpt["config"]
    model = build_model(config["model"], config["width"]).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ev = Evaluator(args.data_dir, args.device)
    if args.widths:
        results = {
            "config": config,
            "float32": ev.full_report(model),
            "quantized": quantized_reports(ev, model, config, parse_widths(args.widths), args.device),
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results))
        for name, r in results["quantized"].items():
            print(f"{name:8s} stable {r['stable_time']:6.1f}s  one-step MSE {r['one_step_mse']:.2e}")
        return
    floor = ev.noise_floor(model)
    results = {
        "config": config,
        "float32": ev.full_report(model),
        "float64_time": ev.float64_time(model, args.data_dir),
        "noise_floor_times": floor,
        "noise_floor_p5": float(np.percentile(floor, 5)),
        "quantized": {f"W{w}A{a}": ev.quantized_report(model, w, a) for w, a in BIT_WIDTHS},
        "isolation": {k: ev.quantized_report(model, *bits) for k, bits in ISOLATION.items()},
        "state_stress_float_model": {f"state{b}": ev.state_stress(model, b) for b in STATE_BITS},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results))

    print(
        f"float32 stable time {results['float32']['stable_time']:.1f}s, "
        f"one-step MSE {results['float32']['one_step_mse']:.2e}"
    )
    print(
        f"float64 {results['float64_time']:.2f}s, noise floor p5 {results['noise_floor_p5']:.2f}s, "
        f"spread {min(floor):.2f}-{max(floor):.2f}s"
    )
    for group in ("quantized", "isolation"):
        for name, r in results[group].items():
            print(
                f"{name:8s} stable {r['stable_time']:6.1f}s  one-step MSE {r['one_step_mse']:.2e}  "
                f"clip {r['clip_fraction']:.1e}"
            )
    for name, t in results["state_stress_float_model"].items():
        print(f"{name:8s} stable {t:6.1f}s")


if __name__ == "__main__":
    main()

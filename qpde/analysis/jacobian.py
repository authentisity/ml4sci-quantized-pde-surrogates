"""RQ4: Jacobian norm, error growth rate and per-step error of the KS step map at each bit width.

Rounding has zero derivative, so JVPs pass straight through activation quantizers; the finite-difference
growth rate (FD_EPS) does see the rounding.
"""

import argparse
import json
from pathlib import Path

import torch

from ..data import SECONDS_PER_STEP
from ..evaluate import Evaluator, growth_rate, sigma_max
from ..models import build_model, step
from ..quant import act_quantizers, calibrate, quantize_model

SETTINGS = {
    "float32": (None, None),
    "W8A8": (8, 8),
    "W4A8": (4, 8),
    "W4A4": (4, 4),
    "W4_only": (4, None),
    "A4_only": (None, 4),
}
N_TRAJ = 32
N_STEPS = 50  # 40 s, about the float32 stable time
# Tangent vectors have unit norm over 256 points, so eps = 1 is a perturbation of RMS 0.06 per point.
# Smaller steps are swamped by activation rounding: at W8A8, eps = 0.01 gives a spurious growth of 2.1.
FD_EPS = (0.1, 1.0, 3.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data-dir", default="data/ks")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = build_model(ckpt["config"]["model"], ckpt["config"]["width"]).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval().requires_grad_(False)  # otherwise every power iteration keeps an autograd graph

    ev = Evaluator(args.data_dir, args.device)
    states = ev.true[:N_TRAJ, : N_STEPS + 1].transpose(0, 1)  # (T, N, X)
    dt, dx = ev.dt[:N_TRAJ], ev.dx[:N_TRAJ]

    results = {"config": ckpt["config"], "seconds_per_step": SECONDS_PER_STEP}
    for name, (w, a) in SETTINGS.items():
        m = model if w is None and a is None else calibrate(quantize_model(model, w, a), ev.calib)
        for q in act_quantizers(m):
            q.count_clips = False
        f = lambda u: step(m, u, dt, dx)  # noqa: E731
        sig = torch.stack([sigma_max(f, u) for u in states[::5]])  # every 4 s
        with torch.no_grad():
            delta = torch.stack([(f(u) - v).pow(2).mean(-1).sqrt() for u, v in zip(states[:-1], states[1:])])
        results[name] = {
            "sigma_max_mean": sig.mean().item(),
            "sigma_max_median": sig.median().item(),
            "growth_jvp": growth_rate(f, states).mean().item(),
            **{f"growth_fd_{eps:g}": growth_rate(f, states, eps).mean().item() for eps in FD_EPS},
            "step_error_rms": delta.mean().item(),
        }
        print(name, {k: round(v, 4) for k, v in results[name].items()}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results))


if __name__ == "__main__":
    main()

"""Choice of the BubbleML stability threshold on frames outside the test set.

Trains float32 models on frames 0-499 (the three training methods, three seeds each) with the same code as the
main models, and rolls them out from frames 500-540 so that no rollout reaches the test frames (600-800). For each
candidate threshold it reports when the models and persistence (copying the current frame forward) cross it, and
the level at which the error saturates.

    python -m qpde.analysis.threshold_check
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .. import bubble as B

N_TRAIN = 500
STARTS = range(500, 541, 10)
HORIZON = 59  # the last rollout ends at frame 599
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9)
METHODS = ("onestep", "noise", "pushforward")
SEEDS = (0, 1, 2)


def crossing(curve, threshold):
    """First crossing of a mean error curve, interpolated, in steps (the horizon if never)."""
    above = np.flatnonzero(curve > threshold)
    if len(above) == 0:
        return float(len(curve) - 1)
    k = above[0]
    return float(k - 1 + (threshold - curve[k - 1]) / (curve[k] - curve[k - 1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=B.COURSE_FILE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--runs", default="runs/threshold")
    p.add_argument("--out", default="results/threshold_check.json")
    args = p.parse_args()

    B.N_TRAIN = N_TRAIN  # BubbleData and training_batch read it when called
    data = B.BubbleData(args.data, args.device)
    assert len(data.train) == N_TRAIN
    frames = torch.cat([data.train, data.test])
    assert max(STARTS) + HORIZON < 600, "rollouts must not reach the test frames"
    true = torch.stack([frames[s : s + HORIZON + 1] for s in STARTS])

    persistence = B.theta_l2(true[:, :1].expand_as(true), true)
    results = {
        "train_frames": [0, N_TRAIN - 1],
        "rollout_starts": list(STARTS),
        "horizon": HORIZON,
        "persistence": {
            "mean_l2": persistence.mean(0).tolist(),
            "steps": {str(t): float(B.stable_steps(persistence, t).mean()) for t in THRESHOLDS},
            "mean_curve_crossing": {str(t): crossing(persistence.mean(0).cpu().numpy(), t) for t in THRESHOLDS},
        },
        "models": {},
    }
    torch.backends.cudnn.allow_tf32 = False
    for method in METHODS:
        for seed in SEEDS:
            name = f"bubble_{method}_s{seed}_train0-499"
            ckpt = Path(args.runs) / f"{name}.pt"
            if not ckpt.exists():
                B.train(SimpleNamespace(data=args.data, device=args.device, method=method, seed=seed, iters=args.iters,
                                        batch_size=16, init=None, finetune=None, wbits=None, abits=None, out=str(ckpt)))
            model = B.BubbleUNet(*data.stats()).to(args.device)
            model.load_state_dict(torch.load(ckpt, map_location=args.device)["model"])
            model.eval()
            l2 = B.theta_l2(B.rollout(model, true[:, 0], HORIZON), true)
            results["models"][name] = {
                "mean_l2": B.finite_list(l2.mean(0)),
                "steps": {str(t): float(B.stable_steps(l2, t).mean()) for t in THRESHOLDS},
            }
            print(name, "  ".join(f"{t}: {results['models'][name]['steps'][str(t)]:5.1f}" for t in THRESHOLDS), flush=True)

    curves = np.array([m["mean_l2"] for m in results["models"].values()])
    results["saturation"] = {"mean_l2_last_10_steps": float(curves[:, -10:].mean()), "max_mean_l2": float(curves.max())}
    print("persistence", "  ".join(f"{t}: {results['persistence']['steps'][str(t)]:5.1f}" for t in THRESHOLDS))
    print("saturation (mean L2 over the last 10 steps):", round(results["saturation"]["mean_l2_last_10_steps"], 3))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

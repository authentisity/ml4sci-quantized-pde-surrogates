"""E5: per-layer sensitivity at W4A4, then mixed precision with the k most sensitive layers at W8A8.

Layers are ranked on held-out data (KS validation split, BubbleML training frames 400-599), never the test set.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .. import bubble as B
from ..data import KSData
from ..evaluate import Evaluator, correlation, rollout, stable_times
from ..models import build_model
from ..quant import calibrate, quantizable_layers, quantize_model

LOW, HIGH = (4, 4), (8, 8)
TOP_K = (0, 1, 2, 4, 8, 16)
RANDOM_DRAWS = 3
BUBBLE_RANK_STARTS = range(400, B.N_TRAIN - B.HORIZON, 10)  # frames 400-599, all in training
BUBBLE_THRESHOLD = 0.7


def mixed(model, high_layers, calib):
    """W8A8 on `high_layers`, W4A4 on every other quantizable layer."""
    names = [n for n, _ in quantizable_layers(model)]
    low = [n for n in names if n not in high_layers]
    q = quantize_model(model, *LOW, only=low)
    if high_layers:
        q = quantize_model(q, *HIGH, only=list(high_layers))
    return calibrate(q, calib)


def weight_bits(model, high_layers):
    """Weight storage in bits: quantized layers at their bit width, everything else in float32."""
    quantized = dict(quantizable_layers(model))
    total = 0
    for name, m in model.named_modules():
        for pname, p in m.named_parameters(recurse=False):
            if pname == "weight" and name in quantized:
                total += p.numel() * (HIGH[0] if name in high_layers else LOW[0])
            else:
                total += p.numel() * 32
    return total


class KS:
    def __init__(self, ckpt, data_dir, device):
        c = torch.load(ckpt, map_location=device)
        self.model = build_model(c["config"]["model"], c["config"]["width"]).to(device)
        self.model.load_state_dict(c["model"])
        self.model.eval()
        self.ev = Evaluator(data_dir, device)
        self.calib = self.ev.calib
        valid = KSData(data_dir, "valid", device)
        self.valid = (valid.rollout_frames(), valid.dt, valid.dx)

    def rank_score(self, q):
        true, dt, dx = self.valid
        return stable_times(correlation(rollout(q, true[:, 0], dt, dx, true.shape[1] - 1), true))[0]

    def test_score(self, q):
        return self.ev.score(q)[1][0]


class Bubble:
    def __init__(self, ckpt, data_path, device):
        self.data = B.BubbleData(data_path, device)
        self.model = B.BubbleUNet(*self.data.stats()).to(device)
        self.model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
        self.model.eval()
        self.ev = B.Evaluator(self.data)
        self.calib = self.data.calibration_batches()
        self.rank_true = torch.stack([self.data.train[s : s + B.HORIZON + 1] for s in BUBBLE_RANK_STARTS])

    def _steps(self, q, true):
        l2 = B.theta_l2(B.rollout(q, true[:, 0], B.HORIZON), true)
        return B.stable_steps(l2, BUBBLE_THRESHOLD).mean().item()

    def rank_score(self, q):
        return self._steps(q, self.rank_true)

    def test_score(self, q):
        return self._steps(q, self.ev.true)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["ks", "bubble"], required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data-dir", default="data/ks")
    parser.add_argument("--bubble-data", default=B.COURSE_FILE)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    task = (
        KS(args.ckpt, args.data_dir, args.device)
        if args.kind == "ks"
        else Bubble(args.ckpt, args.bubble_data, args.device)
    )
    model = task.model
    names = [n for n, _ in quantizable_layers(model)]

    float_rank = task.rank_score(model)
    single = {}
    for name in names:
        q = calibrate(quantize_model(model, *LOW, only=[name]), task.calib)
        single[name] = float_rank - task.rank_score(q)
    ranked = sorted(names, key=lambda n: -single[n])
    print("most sensitive:", [(n, round(single[n], 2)) for n in ranked[:8]], flush=True)

    rng = random.Random(0)
    configs = []
    for k in TOP_K:
        choices = [("top", ranked[:k])] + [("random", rng.sample(names, k)) for _ in range(RANDOM_DRAWS if k else 0)]
        for kind, high in choices:
            configs.append(
                {
                    "k": k,
                    "choice": kind,
                    "layers": high,
                    "test_score": task.test_score(mixed(model, high, task.calib)),
                    "weight_bits": weight_bits(model, high),
                }
            )
        print(k, [round(c["test_score"], 2) for c in configs if c["k"] == k], flush=True)

    results = {
        "ckpt": args.ckpt,
        "unit": "seconds" if args.kind == "ks" else "steps",
        "rank_float": float_rank,
        "single_layer_cost": single,
        "ranked": ranked,
        "test_float": task.test_score(model),
        "test_all_high": task.test_score(calibrate(quantize_model(model, *HIGH), task.calib)),
        "weight_bits_float": sum(p.numel() for p in model.parameters()) * 32,
        "weight_bits_all_high": weight_bits(model, names),
        "mixed": configs,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results))
    top_mixed = np.mean([c["test_score"] for c in configs if c["k"] == TOP_K[-1] and c["choice"] == "top"])
    print(
        f"float {results['test_float']:.2f}, all W8A8 {results['test_all_high']:.2f}, "
        f"top-{TOP_K[-1]} mixed {top_mixed:.2f}"
    )


if __name__ == "__main__":
    main()

"""RQ2: error spectrum and drift of the conserved mean at 4, 8 and 16 s, before rollouts decorrelate."""

import argparse
import json
from pathlib import Path

import torch

from ..evaluate import Evaluator, rollout, spectrum
from ..models import build_model
from ..quant import calibrate, quantize_model
from .jacobian import SETTINGS

STEPS = (5, 10, 20)  # 4, 8 and 16 s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data-dir", default="data/ks")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = build_model(ckpt["config"]["model"], ckpt["config"]["width"]).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    ev = Evaluator(args.data_dir, args.device)

    true = ev.true[:, : max(STEPS) + 1]
    results = {"steps": STEPS, "true": {str(n): spectrum(true[:, n : n + 1]).tolist() for n in STEPS}}
    for name, (w, a) in SETTINGS.items():
        q = model if name == "float32" else calibrate(quantize_model(model, w, a), ev.calib)
        err = rollout(q, ev.u0, ev.dt, ev.dx, max(STEPS)) - true
        results[name] = {str(n): spectrum(err[:, n : n + 1]).tolist() for n in STEPS}
        results[name]["mean_error"] = err.mean(-1).abs().mean(0).tolist()  # drift of the conserved mean
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results))


if __name__ == "__main__":
    main()

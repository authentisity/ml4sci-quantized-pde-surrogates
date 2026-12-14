"""Trains a KS surrogate, or fine-tunes one with QAT, matched activation noise or plain float training."""

import argparse
import copy
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import KSData
from .evaluate import correlation, rollout, stable_times
from .models import OUTPUT_SCALE, build_model, step
from .quant import calibrate, float_state, quantize_model, set_mode

PUSHFORWARD_MAX_UNROLL = 3
PUSHFORWARD_RAMP_FRACTION = 10 / 400  # the paper ramps over 10 of its 400 epochs
EMA_DECAY = 0.995


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["unet", "fno"], default="unet")
    p.add_argument("--width", type=float, default=0.25)
    p.add_argument("--method", choices=["onestep", "noise", "pushforward"], default="onestep")
    p.add_argument("--noise-std", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=80000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--data-dir", default="data/ks")
    p.add_argument("--init", help="float checkpoint to fine-tune from")
    p.add_argument("--finetune", choices=["qat", "matched-noise", "float"])  # float: the control, no quantizers
    p.add_argument("--wbits", type=int)
    p.add_argument("--abits", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p.parse_args()


def prepare_model(args, train):
    if args.init is None:
        return build_model(args.model, args.width).to(args.device)
    ckpt = torch.load(args.init, map_location=args.device)
    args.model, args.width = ckpt["config"]["model"], ckpt["config"]["width"]
    args.method = ckpt["config"]["method"]
    model = build_model(args.model, args.width).to(args.device)
    model.load_state_dict(ckpt["model"])
    weight_bits = args.wbits if args.finetune == "qat" else None
    act_bits = None if args.finetune == "float" else args.abits
    model = calibrate(quantize_model(model, weight_bits, act_bits), train.calibration_batches())
    if args.finetune == "matched-noise":
        set_mode(model, "noise")
    return model


def training_batch(args, train, ema, iteration):
    if args.method != "pushforward" or args.init:
        x, y, dt, dx = train.sample(args.batch_size)
        if args.method == "noise" and not args.init:
            x = x + args.noise_std * torch.randn_like(x)
        return x, y, dt, dx
    p = min(1.0, iteration / (PUSHFORWARD_RAMP_FRACTION * args.iters))
    unroll = random.randint(0, PUSHFORWARD_MAX_UNROLL) if random.random() < p else 0
    x, y, dt, dx = train.sample(args.batch_size, unroll)
    with torch.no_grad():
        for _ in range(unroll):
            x = step(ema, x, dt, dx)
    return x, y, dt, dx


def main():
    args = parse_args()
    torch.backends.cudnn.allow_tf32 = False  # TF32 would add its own rounding
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    train = KSData(args.data_dir, "train", args.device)
    model = prepare_model(args, train)
    ema = copy.deepcopy(model).requires_grad_(False)
    weight_decay = 0.0 if args.finetune else args.weight_decay  # as in van den Dool et al.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=1e-6)

    start = time.time()
    for iteration in range(args.iters):
        x, y, dt, dx = training_batch(args, train, ema, iteration)
        loss = F.mse_loss(model(x, dt, dx), (y - x) / OUTPUT_SCALE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            for e, p in zip(ema.parameters(), model.parameters()):
                e.lerp_(p, 1 - EMA_DECAY)
        if iteration % max(1, args.iters // 20) == 0 or iteration == args.iters - 1:
            rate = (iteration + 1) / (time.time() - start)
            print(f"iter {iteration:7d}  loss {loss.item():.3e}  {rate:.1f} it/s", flush=True)
    seconds = time.time() - start

    # Validate the float weights, without quantizers.
    clean = build_model(args.model, args.width).to(args.device)
    clean.load_state_dict(float_state(ema))
    clean.eval()
    valid = KSData(args.data_dir, "valid", args.device)
    true = valid.rollout_frames()
    pred = rollout(clean, true[:, 0], valid.dt, valid.dx, true.shape[1] - 1)
    valid_time = stable_times(correlation(pred, true))[0]
    print(f"valid stable time {valid_time:.1f}s, trained in {seconds / 60:.1f} min")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": float_state(ema), "config": vars(args), "seconds": seconds, "valid_stable_time": valid_time}, args.out
    )


if __name__ == "__main__":
    main()

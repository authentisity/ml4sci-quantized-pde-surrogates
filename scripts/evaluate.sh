#!/usr/bin/env bash
# Base models get the full evaluation (noise floor, float64, PTQ sweep, isolation, state stress);
# fine-tuned models only the bit widths they target.
set -euo pipefail
source "$(dirname "$0")/common.sh"

finetuned() {  # finetuned BASE CMD...
  local base=$1
  shift
  for wa in W8A8 W4A8 W4A4; do
    evaluate ${base}_qat_$wa "$@" --ckpt runs/${base}_qat_$wa.pt --widths $wa
  done
  evaluate ${base}_mnoise_A8 "$@" --ckpt runs/${base}_mnoise_A8.pt --widths W8A8,W4A8
  evaluate ${base}_mnoise_A4 "$@" --ckpt runs/${base}_mnoise_A4.pt --widths W4A4
  evaluate ${base}_ftfloat "$@" --ckpt runs/${base}_ftfloat.pt --widths W8A8,W4A8,W4A4
}

for m in $METHODS; do
  for s in $SEEDS; do
    for name in unet_w25_${m}_s$s fno_w25_${m}_s$s; do
      evaluate $name python -m qpde.evaluate --ckpt runs/$name.pt
    done
    evaluate bubble_${m}_s$s python -m qpde.bubble eval --ckpt runs/bubble_${m}_s$s.pt
    finetuned unet_w25_${m}_s$s python -m qpde.evaluate
    finetuned bubble_${m}_s$s python -m qpde.bubble eval
  done
done
for s in $SEEDS; do
  finetuned fno_w25_onestep_s$s python -m qpde.evaluate
done
for name in unet_w50_onestep_s1 unet_w25_onestep_80k_s1; do
  evaluate $name python -m qpde.evaluate --ckpt runs/$name.pt
done

#!/usr/bin/env bash
# Fine-tunes each base model with 25% of its training budget: QAT at each target bit width, matched
# activation noise at 8 and 4 bits, and float fine-tuning as a control.
set -euo pipefail
source "$(dirname "$0")/common.sh"

finetune() {  # finetune BASE ITERS CMD...
  local base=$1 iters=$2
  shift 2
  local cmd=("$@" --init "runs/$base.pt" --iters "$iters")
  for wa in W8A8 W4A8 W4A4; do
    train ${base}_qat_$wa "${cmd[@]}" --finetune qat --wbits ${wa:1:1} --abits ${wa:3:1}
  done
  for a in 8 4; do
    train ${base}_mnoise_A$a "${cmd[@]}" --finetune matched-noise --abits $a
  done
  train ${base}_ftfloat "${cmd[@]}" --finetune float
}

for m in $METHODS; do
  for s in $SEEDS; do
    finetune unet_w25_${m}_s$s 10000 python -m qpde.train
    finetune bubble_${m}_s$s 500 python -m qpde.bubble train
  done
done
for s in $SEEDS; do
  finetune fno_w25_onestep_s$s 10000 python -m qpde.train
done

#!/usr/bin/env bash
# Float32 base models: KS U-Net and FNO, BubbleML U-Net; 3 training methods x 3 seeds each.
set -euo pipefail
source "$(dirname "$0")/common.sh"

for model in unet fno; do
  for m in $METHODS; do
    for s in $SEEDS; do
      train ${model}_w25_${m}_s$s python -m qpde.train --model $model --width 0.25 --method $m --seed $s --iters 40000
    done
  done
done
for m in $METHODS; do
  for s in $SEEDS; do
    train bubble_${m}_s$s python -m qpde.bubble train --method $m --seed $s --iters 2000
  done
done

# Model size and training length checks (seed 1 only).
train unet_w50_onestep_s1 python -m qpde.train --model unet --width 0.5 --method onestep --seed 1 --iters 40000
train unet_w25_onestep_80k_s1 python -m qpde.train --model unet --width 0.25 --method onestep --seed 1 --iters 80000

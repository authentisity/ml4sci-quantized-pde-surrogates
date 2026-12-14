#!/usr/bin/env bash
# Evaluation-only analyses, then the figures and results/summary.md.
set -euo pipefail
source "$(dirname "$0")/common.sh"

for s in $SEEDS; do
  for model in unet fno; do
    name=${model}_w25_onestep_s$s
    evaluate error_spectrum_$name python -m qpde.analysis.error_spectrum --ckpt runs/$name.pt
    evaluate sensitivity_$name python -m qpde.analysis.sensitivity --kind ks --ckpt runs/$name.pt
  done
  evaluate sensitivity_bubble_onestep_s$s python -m qpde.analysis.sensitivity --kind bubble --ckpt runs/bubble_onestep_s$s.pt
  for name in unet_w25_onestep_s$s unet_w25_noise_s$s unet_w25_pushforward_s$s fno_w25_onestep_s$s; do
    evaluate jacobian_$name python -m qpde.analysis.jacobian --ckpt runs/$name.pt
  done
done
evaluate threshold_check python -m qpde.analysis.threshold_check  # BubbleML threshold, on frames 0-599 only

python -m qpde.plots

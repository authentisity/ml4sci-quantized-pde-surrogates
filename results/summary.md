# Results, mean ± std over 3 seeds

## KS U-Net, onestep: stable time (s), ratio to float32, one-step MSE

| Setting | Stable time | Ratio | One-step MSE |
|---|---|---|---|
| float32 | 38.1 ± 10.8 | 1.00 ± 0.00 | 1.68e-06 |
| W16A16 | 38.2 ± 10.9 | 1.00 ± 0.00 | 1.71e-06 |
| W8A16 | 32.4 ± 10.9 | 0.85 ± 0.11 | 1.74e-05 |
| W8A8 | 27.1 ± 6.3 | 0.72 ± 0.10 | 8.22e-05 |
| W4A8 | 11.8 ± 2.3 | 0.32 ± 0.10 | 1.61e-03 |
| W4A4 | 7.8 ± 0.3 | 0.22 ± 0.07 | 1.80e-02 |
| W4_only | 11.8 ± 2.3 | 0.33 ± 0.11 | 1.56e-03 |
| A4_only | 7.6 ± 0.2 | 0.21 ± 0.07 | 1.68e-02 |
| state16 (float model, quantized state) | 38.1 ± 10.8 | 1.00 ± 0.00 | |
| state8 (float model, quantized state) | 26.8 ± 7.5 | 0.70 ± 0.03 | |

Noise floor: perturbed starts span 26.04-46.95 s over all seeds; widest single-seed span 0.013 s; float64 minus float32: +0.00, +0.00, -0.00 s.

Ratio to the original float32 model after fine-tuning (same budget for every column):

| Width | PTQ | Float fine-tune + PTQ | Matched noise + PTQ | QAT |
|---|---|---|---|---|
| W8A8 | 0.72 ± 0.10 | 0.77 ± 0.09 | 0.92 ± 0.18 | 1.04 ± 0.24 |
| W4A8 | 0.32 ± 0.10 | 0.32 ± 0.14 | 0.32 ± 0.09 | 0.85 ± 0.16 |
| W4A4 | 0.22 ± 0.07 | 0.21 ± 0.08 | 0.30 ± 0.11 | 0.67 ± 0.20 |

## KS U-Net, noise: stable time (s), ratio to float32, one-step MSE

| Setting | Stable time | Ratio | One-step MSE |
|---|---|---|---|
| float32 | 47.9 ± 2.8 | 1.00 ± 0.00 | 1.67e-06 |
| W16A16 | 47.8 ± 2.7 | 1.00 ± 0.00 | 1.69e-06 |
| W8A16 | 38.1 ± 2.6 | 0.80 ± 0.10 | 1.51e-05 |
| W8A8 | 31.2 ± 1.3 | 0.65 ± 0.01 | 8.13e-05 |
| W4A8 | 11.6 ± 2.8 | 0.24 ± 0.05 | 2.51e-03 |
| W4A4 | 8.1 ± 0.7 | 0.17 ± 0.01 | 1.87e-02 |
| W4_only | 11.6 ± 2.9 | 0.24 ± 0.05 | 2.48e-03 |
| A4_only | 8.4 ± 0.5 | 0.18 ± 0.01 | 1.66e-02 |
| state16 (float model, quantized state) | 47.8 ± 2.7 | 1.00 ± 0.00 | |
| state8 (float model, quantized state) | 33.6 ± 4.0 | 0.70 ± 0.04 | |

Noise floor: perturbed starts span 45.09-50.60 s over all seeds; widest single-seed span 0.032 s; float64 minus float32: -0.00, -0.00, -0.00 s.

Ratio to the original float32 model after fine-tuning (same budget for every column):

| Width | PTQ | Float fine-tune + PTQ | Matched noise + PTQ | QAT |
|---|---|---|---|---|
| W8A8 | 0.65 ± 0.01 | 0.65 ± 0.06 | 0.72 ± 0.04 | 0.83 ± 0.04 |
| W4A8 | 0.24 ± 0.05 | 0.27 ± 0.02 | 0.31 ± 0.06 | 0.74 ± 0.04 |
| W4A4 | 0.17 ± 0.01 | 0.16 ± 0.01 | 0.20 ± 0.01 | 0.52 ± 0.03 |

## KS U-Net, pushforward: stable time (s), ratio to float32, one-step MSE

| Setting | Stable time | Ratio | One-step MSE |
|---|---|---|---|
| float32 | 53.8 ± 1.9 | 1.00 ± 0.00 | 1.69e-06 |
| W16A16 | 53.9 ± 1.9 | 1.00 ± 0.00 | 1.71e-06 |
| W8A16 | 38.5 ± 1.3 | 0.72 ± 0.04 | 1.08e-05 |
| W8A8 | 32.7 ± 0.4 | 0.61 ± 0.03 | 7.86e-05 |
| W4A8 | 14.5 ± 2.2 | 0.27 ± 0.05 | 2.76e-03 |
| W4A4 | 8.5 ± 0.7 | 0.16 ± 0.01 | 2.07e-02 |
| W4_only | 14.4 ± 2.3 | 0.27 ± 0.05 | 2.73e-03 |
| A4_only | 8.6 ± 0.4 | 0.16 ± 0.01 | 1.74e-02 |
| state16 (float model, quantized state) | 53.8 ± 1.9 | 1.00 ± 0.00 | |
| state8 (float model, quantized state) | 41.1 ± 1.5 | 0.77 ± 0.03 | |

Noise floor: perturbed starts span 52.39-55.98 s over all seeds; widest single-seed span 0.006 s; float64 minus float32: +0.00, -0.00, -0.00 s.

Ratio to the original float32 model after fine-tuning (same budget for every column):

| Width | PTQ | Float fine-tune + PTQ | Matched noise + PTQ | QAT |
|---|---|---|---|---|
| W8A8 | 0.61 ± 0.03 | 0.58 ± 0.04 | 0.68 ± 0.06 | 0.76 ± 0.04 |
| W4A8 | 0.27 ± 0.05 | 0.24 ± 0.04 | 0.30 ± 0.08 | 0.66 ± 0.04 |
| W4A4 | 0.16 ± 0.01 | 0.16 ± 0.01 | 0.21 ± 0.03 | 0.46 ± 0.02 |

## KS FNO, onestep: stable time (s), ratio to float32, one-step MSE

| Setting | Stable time | Ratio | One-step MSE |
|---|---|---|---|
| float32 | 56.6 ± 2.1 | 1.00 ± 0.00 | 3.11e-07 |
| W16A16 | 56.6 ± 2.0 | 1.00 ± 0.00 | 3.13e-07 |
| W8A16 | 53.0 ± 0.3 | 0.94 ± 0.04 | 8.61e-07 |
| W8A8 | 48.0 ± 0.4 | 0.85 ± 0.04 | 3.70e-06 |
| W4A8 | 16.9 ± 3.2 | 0.30 ± 0.06 | 5.89e-04 |
| W4A4 | 10.7 ± 1.4 | 0.19 ± 0.03 | 2.96e-03 |
| W4_only | 17.0 ± 3.1 | 0.30 ± 0.06 | 5.81e-04 |
| A4_only | 13.0 ± 3.1 | 0.23 ± 0.05 | 2.06e-03 |
| state16 (float model, quantized state) | 56.8 ± 1.9 | 1.00 ± 0.00 | |
| state8 (float model, quantized state) | 43.2 ± 0.9 | 0.76 ± 0.01 | |

Noise floor: perturbed starts span 55.27-58.97 s over all seeds; widest single-seed span 0.012 s; float64 minus float32: +0.00, -0.00, +0.00 s.

Ratio to the original float32 model after fine-tuning (same budget for every column):

| Width | PTQ | Float fine-tune + PTQ | Matched noise + PTQ | QAT |
|---|---|---|---|---|
| W8A8 | 0.85 ± 0.04 | 0.89 ± 0.01 | 0.87 ± 0.02 | 0.93 ± 0.03 |
| W4A8 | 0.30 ± 0.06 | 0.32 ± 0.06 | 0.38 ± 0.03 | 0.83 ± 0.03 |
| W4A4 | 0.19 ± 0.03 | 0.19 ± 0.03 | 0.29 ± 0.04 | 0.61 ± 0.02 |

## KS FNO, noise: stable time (s), ratio to float32, one-step MSE

| Setting | Stable time | Ratio | One-step MSE |
|---|---|---|---|
| float32 | 56.4 ± 1.7 | 1.00 ± 0.00 | 3.18e-07 |
| W16A16 | 56.5 ± 1.8 | 1.00 ± 0.00 | 3.20e-07 |
| W8A16 | 51.2 ± 1.3 | 0.91 ± 0.05 | 8.15e-07 |
| W8A8 | 48.6 ± 0.9 | 0.86 ± 0.04 | 3.78e-06 |
| W4A8 | 15.6 ± 1.1 | 0.28 ± 0.01 | 6.28e-04 |
| W4A4 | 10.7 ± 1.4 | 0.19 ± 0.02 | 2.78e-03 |
| W4_only | 15.6 ± 1.2 | 0.28 ± 0.01 | 6.19e-04 |
| A4_only | 12.9 ± 3.1 | 0.23 ± 0.05 | 1.99e-03 |
| state16 (float model, quantized state) | 56.4 ± 1.7 | 1.00 ± 0.00 | |
| state8 (float model, quantized state) | 43.2 ± 0.9 | 0.77 ± 0.02 | |

Noise floor: perturbed starts span 55.09-58.41 s over all seeds; widest single-seed span 0.005 s; float64 minus float32: +0.00, -0.00, +0.00 s.

## KS FNO, pushforward: stable time (s), ratio to float32, one-step MSE

| Setting | Stable time | Ratio | One-step MSE |
|---|---|---|---|
| float32 | 58.0 ± 1.5 | 1.00 ± 0.00 | 3.61e-07 |
| W16A16 | 58.0 ± 1.6 | 1.00 ± 0.00 | 3.63e-07 |
| W8A16 | 51.0 ± 1.5 | 0.88 ± 0.02 | 1.67e-06 |
| W8A8 | 48.3 ± 1.6 | 0.83 ± 0.01 | 4.88e-06 |
| W4A8 | 13.2 ± 3.0 | 0.23 ± 0.05 | 2.39e-03 |
| W4A4 | 9.0 ± 2.1 | 0.16 ± 0.03 | 6.03e-03 |
| W4_only | 13.3 ± 3.1 | 0.23 ± 0.05 | 2.36e-03 |
| A4_only | 13.8 ± 2.8 | 0.24 ± 0.05 | 1.93e-03 |
| state16 (float model, quantized state) | 58.0 ± 1.6 | 1.00 ± 0.00 | |
| state8 (float model, quantized state) | 43.9 ± 0.4 | 0.76 ± 0.02 | |

Noise floor: perturbed starts span 56.32-59.26 s over all seeds; widest single-seed span 0.010 s; float64 minus float32: -0.00, -0.00, +0.00 s.

## BubbleML, onestep: stable steps at θ rel. L2 0.7 (0.5 / 0.85), heater flux bias

| Setting | Steps at 0.7 | Ratio | at 0.5 | at 0.85 | One-step L2 | Flux bias |
|---|---|---|---|---|---|---|
| float32 | 9.9 ± 0.1 | 1.00 ± 0.00 | 4.8 ± 0.2 | 16.2 ± 0.4 | 0.204 | 0.095 ± 0.016 |
| W16A16 | 9.9 ± 0.1 | 1.00 ± 0.00 | 4.8 ± 0.2 | 16.2 ± 0.4 | 0.204 | 0.101 ± 0.025 |
| W8A16 | 9.9 ± 0.2 | 1.00 ± 0.03 | 4.8 ± 0.2 | 15.6 ± 1.1 | 0.204 | 0.149 ± 0.117 |
| W8A8 | 9.8 ± 0.4 | 0.99 ± 0.05 | 4.7 ± 0.2 | 15.5 ± 1.1 | 0.207 | 0.139 ± 0.100 |
| W4A8 | 5.8 ± 1.5 | 0.58 ± 0.14 | 3.3 ± 0.6 | 8.6 ± 2.8 | 0.235 | 0.466 ± 0.288 |
| W4A4 | 3.1 ± 0.6 | 0.31 ± 0.06 | 1.4 ± 0.3 | 5.0 ± 1.0 | 0.453 | 0.347 ± 0.237 |
| W4_only | 5.8 ± 1.4 | 0.58 ± 0.14 | 3.3 ± 0.6 | 8.7 ± 2.9 | 0.232 | 0.479 ± 0.362 |
| A4_only | 3.0 ± 0.5 | 0.30 ± 0.05 | 1.2 ± 0.2 | 5.0 ± 0.9 | 0.480 | 0.469 ± 0.353 |
| state16 | 10.4 ± 0.3 | 1.05 ± 0.03 | 4.8 ± 0.2 | 17.3 ± 0.6 | 0.204 | 0.051 ± 0.013 |
| state8 | 10.1 ± 0.1 | 1.02 ± 0.01 | 4.8 ± 0.2 | 16.6 ± 0.4 | 0.204 | 0.058 ± 0.017 |
| state_clamp | 10.4 ± 0.3 | 1.05 ± 0.03 | 4.8 ± 0.2 | 17.3 ± 0.6 | 0.204 | 0.054 ± 0.017 |

Noise floor at 0.7: widest single-seed span 0.000 steps.

Ratio to the original float32 model after fine-tuning (same budget for every column):

| Width | PTQ | Float fine-tune + PTQ | Matched noise + PTQ | QAT |
|---|---|---|---|---|
| W8A8 | 0.99 ± 0.05 | 1.00 ± 0.03 | 1.02 ± 0.01 | 1.01 ± 0.02 |
| W4A8 | 0.58 ± 0.14 | 0.57 ± 0.11 | 0.63 ± 0.11 | 1.02 ± 0.04 |
| W4A4 | 0.31 ± 0.06 | 0.30 ± 0.07 | 0.58 ± 0.09 | 0.87 ± 0.07 |

## BubbleML, noise: stable steps at θ rel. L2 0.7 (0.5 / 0.85), heater flux bias

| Setting | Steps at 0.7 | Ratio | at 0.5 | at 0.85 | One-step L2 | Flux bias |
|---|---|---|---|---|---|---|
| float32 | 10.2 ± 0.1 | 1.00 ± 0.00 | 4.8 ± 0.2 | 17.3 ± 1.8 | 0.202 | 0.082 ± 0.019 |
| W16A16 | 10.2 ± 0.1 | 1.00 ± 0.00 | 4.8 ± 0.2 | 17.3 ± 1.8 | 0.202 | 0.080 ± 0.017 |
| W8A16 | 10.0 ± 0.2 | 0.97 ± 0.03 | 4.8 ± 0.2 | 16.7 ± 1.6 | 0.202 | 0.060 ± 0.011 |
| W8A8 | 9.6 ± 0.2 | 0.94 ± 0.02 | 4.7 ± 0.1 | 16.5 ± 1.5 | 0.206 | 0.072 ± 0.014 |
| W4A8 | 5.5 ± 2.0 | 0.54 ± 0.20 | 3.3 ± 0.9 | 7.7 ± 3.1 | 0.238 | 0.573 ± 0.451 |
| W4A4 | 3.4 ± 0.9 | 0.33 ± 0.09 | 1.5 ± 0.3 | 5.5 ± 1.5 | 0.444 | 0.301 ± 0.429 |
| W4_only | 5.5 ± 2.0 | 0.54 ± 0.20 | 3.3 ± 0.9 | 7.6 ± 2.9 | 0.235 | 0.534 ± 0.412 |
| A4_only | 3.7 ± 0.8 | 0.36 ± 0.08 | 1.6 ± 0.3 | 6.7 ± 2.7 | 0.441 | 0.194 ± 0.053 |
| state16 | 10.4 ± 0.1 | 1.02 ± 0.01 | 4.9 ± 0.2 | 18.6 ± 3.0 | 0.202 | 0.050 ± 0.013 |
| state8 | 10.4 ± 0.3 | 1.02 ± 0.02 | 4.9 ± 0.2 | 18.8 ± 2.0 | 0.202 | 0.061 ± 0.014 |
| state_clamp | 10.4 ± 0.1 | 1.02 ± 0.01 | 4.9 ± 0.2 | 18.6 ± 3.0 | 0.202 | 0.052 ± 0.012 |

Noise floor at 0.7: widest single-seed span 0.000 steps.

Ratio to the original float32 model after fine-tuning (same budget for every column):

| Width | PTQ | Float fine-tune + PTQ | Matched noise + PTQ | QAT |
|---|---|---|---|---|
| W8A8 | 0.94 ± 0.02 | 0.97 ± 0.02 | 0.97 ± 0.01 | 0.97 ± 0.00 |
| W4A8 | 0.54 ± 0.20 | 0.48 ± 0.12 | 0.56 ± 0.22 | 0.93 ± 0.07 |
| W4A4 | 0.33 ± 0.09 | 0.29 ± 0.05 | 0.60 ± 0.04 | 0.84 ± 0.05 |

## BubbleML, pushforward: stable steps at θ rel. L2 0.7 (0.5 / 0.85), heater flux bias

| Setting | Steps at 0.7 | Ratio | at 0.5 | at 0.85 | One-step L2 | Flux bias |
|---|---|---|---|---|---|---|
| float32 | 12.2 ± 0.9 | 1.00 ± 0.00 | 5.4 ± 0.2 | 21.9 ± 2.3 | 0.215 | 0.034 ± 0.015 |
| W16A16 | 12.2 ± 0.9 | 1.00 ± 0.00 | 5.4 ± 0.2 | 21.8 ± 2.3 | 0.215 | 0.031 ± 0.010 |
| W8A16 | 12.2 ± 0.8 | 1.01 ± 0.01 | 5.4 ± 0.1 | 21.4 ± 1.4 | 0.215 | 0.034 ± 0.009 |
| W8A8 | 11.9 ± 0.6 | 0.98 ± 0.03 | 5.3 ± 0.1 | 21.2 ± 1.1 | 0.217 | 0.033 ± 0.002 |
| W4A8 | 7.6 ± 0.2 | 0.63 ± 0.04 | 4.2 ± 0.4 | 11.7 ± 1.3 | 0.230 | 0.082 ± 0.055 |
| W4A4 | 3.4 ± 0.4 | 0.28 ± 0.05 | 1.7 ± 0.1 | 5.1 ± 0.9 | 0.413 | 0.785 ± 0.717 |
| W4_only | 7.6 ± 0.1 | 0.63 ± 0.04 | 4.2 ± 0.4 | 11.8 ± 1.3 | 0.228 | 0.071 ± 0.049 |
| A4_only | 4.0 ± 0.8 | 0.33 ± 0.08 | 1.7 ± 0.1 | 7.0 ± 2.7 | 0.421 | 0.505 ± 0.360 |
| state16 | 12.5 ± 0.9 | 1.03 ± 0.01 | 5.4 ± 0.1 | 23.6 ± 2.0 | 0.215 | 0.032 ± 0.008 |
| state8 | 12.3 ± 1.0 | 1.01 ± 0.01 | 5.4 ± 0.1 | 23.8 ± 3.2 | 0.215 | 0.037 ± 0.009 |
| state_clamp | 12.5 ± 0.9 | 1.03 ± 0.01 | 5.4 ± 0.1 | 23.6 ± 2.0 | 0.215 | 0.031 ± 0.007 |

Noise floor at 0.7: widest single-seed span 0.000 steps.

Ratio to the original float32 model after fine-tuning (same budget for every column):

| Width | PTQ | Float fine-tune + PTQ | Matched noise + PTQ | QAT |
|---|---|---|---|---|
| W8A8 | 0.98 ± 0.03 | 0.87 ± 0.03 | 0.86 ± 0.06 | 0.88 ± 0.03 |
| W4A8 | 0.63 ± 0.04 | 0.51 ± 0.03 | 0.55 ± 0.03 | 0.87 ± 0.03 |
| W4A4 | 0.28 ± 0.05 | 0.30 ± 0.10 | 0.52 ± 0.13 | 0.79 ± 0.03 |


## RQ4, KS U-Net onestep

| Setting | growth/step (JVP) | growth FD eps=1 | sigma_max | step error RMS | predicted (s) | measured (s) |
|---|---|---|---|---|---|---|
| float32 | 0.107 ± 0.031 | 0.107 ± 0.036 | 2.202 ± 0.253 | 0.0012 ± 0.0000 | 38.1 ± 10.8 | 38.1 ± 10.8 |
| W8A8 | 0.107 ± 0.033 | 0.112 ± 0.034 | 2.207 ± 0.251 | 0.0089 ± 0.0012 | 22.8 ± 6.4 | 27.1 ± 6.3 |
| W4A8 | 0.113 ± 0.044 | 0.120 ± 0.042 | 2.255 ± 0.279 | 0.0387 ± 0.0104 | 12.7 ± 4.1 | 11.8 ± 2.3 |
| W4A4 | 0.098 ± 0.043 | 0.470 ± 0.060 | 1.913 ± 0.191 | 0.1331 ± 0.0125 | 6.0 ± 1.9 | 7.8 ± 0.3 |
| W4_only | 0.112 ± 0.042 | 0.114 ± 0.043 | 2.262 ± 0.280 | 0.0380 ± 0.0109 | 12.8 ± 4.1 | 11.8 ± 2.3 |
| A4_only | 0.090 ± 0.035 | 0.467 ± 0.041 | 1.903 ± 0.197 | 0.1278 ± 0.0118 | 6.1 ± 2.0 | 7.6 ± 0.2 |

## RQ4, KS U-Net noise

| Setting | growth/step (JVP) | growth FD eps=1 | sigma_max | step error RMS | predicted (s) | measured (s) |
|---|---|---|---|---|---|---|
| float32 | 0.079 ± 0.008 | 0.077 ± 0.010 | 2.064 ± 0.138 | 0.0012 ± 0.0000 | 47.9 ± 2.8 | 47.9 ± 2.8 |
| W8A8 | 0.079 ± 0.011 | 0.084 ± 0.011 | 2.062 ± 0.128 | 0.0087 ± 0.0007 | 28.5 ± 1.8 | 31.2 ± 1.3 |
| W4A8 | 0.089 ± 0.021 | 0.095 ± 0.023 | 2.170 ± 0.262 | 0.0478 ± 0.0149 | 14.1 ± 3.2 | 11.6 ± 2.8 |
| W4A4 | 0.075 ± 0.026 | 0.464 ± 0.068 | 1.852 ± 0.140 | 0.1325 ± 0.0114 | 7.2 ± 0.7 | 8.1 ± 0.7 |
| W4_only | 0.089 ± 0.023 | 0.092 ± 0.022 | 2.176 ± 0.264 | 0.0473 ± 0.0153 | 14.2 ± 3.3 | 11.6 ± 2.9 |
| A4_only | 0.067 ± 0.009 | 0.456 ± 0.051 | 1.803 ± 0.107 | 0.1268 ± 0.0094 | 7.4 ± 0.5 | 8.4 ± 0.5 |

## RQ4, KS U-Net pushforward

| Setting | growth/step (JVP) | growth FD eps=1 | sigma_max | step error RMS | predicted (s) | measured (s) |
|---|---|---|---|---|---|---|
| float32 | 0.059 ± 0.003 | 0.059 ± 0.005 | 1.945 ± 0.073 | 0.0012 ± 0.0000 | 53.8 ± 1.9 | 53.8 ± 1.9 |
| W8A8 | 0.063 ± 0.005 | 0.067 ± 0.005 | 1.940 ± 0.075 | 0.0086 ± 0.0007 | 28.8 ± 1.5 | 32.7 ± 0.4 |
| W4A8 | 0.070 ± 0.024 | 0.080 ± 0.024 | 2.052 ± 0.251 | 0.0519 ± 0.0038 | 10.8 ± 1.0 | 14.5 ± 2.2 |
| W4A4 | 0.038 ± 0.034 | 0.459 ± 0.057 | 1.720 ± 0.139 | 0.1411 ± 0.0124 | 5.0 ± 0.1 | 8.5 ± 0.7 |
| W4_only | 0.071 ± 0.022 | 0.073 ± 0.024 | 2.058 ± 0.253 | 0.0515 ± 0.0038 | 10.9 ± 1.0 | 14.4 ± 2.3 |
| A4_only | 0.037 ± 0.021 | 0.448 ± 0.042 | 1.685 ± 0.049 | 0.1279 ± 0.0095 | 5.5 ± 0.2 | 8.6 ± 0.4 |

## RQ4, KS FNO onestep

| Setting | growth/step (JVP) | growth FD eps=1 | sigma_max | step error RMS | predicted (s) | measured (s) |
|---|---|---|---|---|---|---|
| float32 | 0.056 ± 0.000 | 0.053 ± 0.000 | 1.799 ± 0.004 | 0.0005 ± 0.0000 | 56.6 ± 2.1 | 56.6 ± 2.1 |
| W8A8 | 0.061 ± 0.000 | 0.056 ± 0.001 | 1.799 ± 0.004 | 0.0019 ± 0.0000 | 39.0 ± 1.7 | 48.0 ± 0.4 |
| W4A8 | 0.054 ± 0.003 | 0.061 ± 0.004 | 1.810 ± 0.039 | 0.0226 ± 0.0059 | 11.4 ± 1.3 | 16.9 ± 3.2 |
| W4A4 | 0.065 ± 0.005 | 0.108 ± 0.003 | 1.809 ± 0.049 | 0.0536 ± 0.0074 | 5.9 ± 0.9 | 10.7 ± 1.4 |
| W4_only | 0.058 ± 0.003 | 0.060 ± 0.004 | 1.812 ± 0.038 | 0.0225 ± 0.0059 | 11.5 ± 1.3 | 17.0 ± 3.1 |
| A4_only | 0.060 ± 0.002 | 0.105 ± 0.009 | 1.800 ± 0.020 | 0.0440 ± 0.0107 | 7.1 ± 1.6 | 13.0 ± 3.1 |

## E5, mixed precision (rest of the layers at W4A4), ratio to float32

### KS U-Net

| Layers at W8A8 | Most sensitive | Random | Weight memory (top) |
|---|---|---|---|
| 0 | 0.22 ± 0.07 | 0.22 ± 0.07 | 0.51 of W8 |
| 1 | 0.23 ± 0.08 | 0.22 ± 0.07 | 0.51 of W8 |
| 2 | 0.23 ± 0.08 | 0.22 ± 0.07 | 0.51 of W8 |
| 4 | 0.23 ± 0.08 | 0.22 ± 0.06 | 0.51 of W8 |
| 8 | 0.25 ± 0.08 | 0.22 ± 0.07 | 0.51 of W8 |
| 16 | 0.28 ± 0.09 | 0.22 ± 0.06 | 0.52 of W8 |

Top-5 layers by seed: [['encoder.2', 'decoder.14.skip', 'decoder.11.conv', 'decoder.13.skip', 'decoder.12.conv2'], ['decoder.12.skip', 'decoder.13.skip', 'decoder.12.conv1', 'decoder.14.conv2', 'decoder.9.conv1'], ['decoder.14.skip', 'decoder.12.skip', 'decoder.14.conv1', 'decoder.11.conv', 'decoder.13.conv2']]

### KS FNO

| Layers at W8A8 | Most sensitive | Random | Weight memory (top) |
|---|---|---|---|
| 0 | 0.19 ± 0.03 | 0.19 ± 0.03 | 0.50 of W8 |
| 1 | 0.20 ± 0.03 | 0.20 ± 0.03 | 0.50 of W8 |
| 2 | 0.22 ± 0.03 | 0.20 ± 0.03 | 0.50 of W8 |
| 4 | 0.26 ± 0.04 | 0.20 ± 0.02 | 0.54 of W8 |
| 8 | 0.38 ± 0.04 | 0.26 ± 0.00 | 0.57 of W8 |
| 16 | 0.53 ± 0.03 | 0.35 ± 0.02 | 0.81 of W8 |

Top-5 layers by seed: [['bypass.7', 'bypass.5', 'spectral.0', 'bypass.4', 'bypass.1'], ['bypass.7', 'bypass.6', 'bypass.4', 'bypass.5', 'bypass.3'], ['bypass.7', 'bypass.6', 'bypass.4', 'spectral.0', 'bypass.1']]

### BubbleML U-Net

| Layers at W8A8 | Most sensitive | Random | Weight memory (top) |
|---|---|---|---|
| 0 | 0.31 ± 0.06 | 0.31 ± 0.06 | 0.51 of W8 |
| 1 | 0.43 ± 0.04 | 0.32 ± 0.08 | 0.51 of W8 |
| 2 | 0.56 ± 0.05 | 0.36 ± 0.10 | 0.52 of W8 |
| 4 | 0.77 ± 0.07 | 0.33 ± 0.05 | 0.54 of W8 |
| 8 | 0.88 ± 0.05 | 0.41 ± 0.07 | 0.59 of W8 |
| 16 | 0.99 ± 0.05 | 0.99 ± 0.05 | 1.00 of W8 |

Top-5 layers by seed: [['dec.2.0', 'dec.2.3', 'enc.0.3', 'dec.1.0', 'up.2'], ['dec.2.0', 'dec.2.3', 'enc.0.3', 'dec.1.0', 'enc.1.0'], ['dec.2.0', 'dec.2.3', 'enc.0.3', 'dec.1.0', 'up.2']]


## KS, distribution over the 128 test trajectories (3 seeds)

Ratio of each trajectory's stable time to the same seed's float32 model.

| Model | Width | Median | IQR | Mean [95% CI] | Share of rollouts shorter than float32 |
|---|---|---|---|---|---|
| U-Net, one-step | W8A16 | 0.87 | 0.76-0.96 | 0.86 [0.84, 0.87] | 83.1% |
| U-Net, one-step | W8A8 | 0.77 | 0.63-0.89 | 0.76 [0.74, 0.78] | 91.4% |
| U-Net, one-step | W4A8 | 0.32 | 0.24-0.41 | 0.33 [0.32, 0.34] | 100.0% |
| U-Net, one-step | W4A4 | 0.21 | 0.16-0.28 | 0.23 [0.22, 0.23] | 100.0% |
| U-Net, noise | W8A16 | 0.84 | 0.72-0.96 | 0.84 [0.82, 0.85] | 84.6% |
| U-Net, noise | W8A8 | 0.69 | 0.56-0.83 | 0.69 [0.67, 0.71] | 96.6% |
| U-Net, noise | W4A8 | 0.23 | 0.19-0.29 | 0.25 [0.24, 0.26] | 100.0% |
| U-Net, noise | W4A4 | 0.17 | 0.14-0.21 | 0.18 [0.17, 0.19] | 100.0% |
| U-Net, pushforward | W8A16 | 0.72 | 0.60-0.86 | 0.73 [0.71, 0.75] | 92.7% |
| U-Net, pushforward | W8A8 | 0.62 | 0.49-0.73 | 0.62 [0.60, 0.65] | 97.4% |
| U-Net, pushforward | W4A8 | 0.26 | 0.20-0.33 | 0.27 [0.26, 0.28] | 100.0% |
| U-Net, pushforward | W4A4 | 0.15 | 0.12-0.18 | 0.16 [0.15, 0.16] | 100.0% |
| FNO, one-step | W8A16 | 0.95 | 0.84-1.01 | 0.94 [0.92, 0.96] | 70.8% |
| FNO, one-step | W8A8 | 0.87 | 0.73-0.97 | 0.86 [0.84, 0.88] | 81.8% |
| FNO, one-step | W4A8 | 0.28 | 0.23-0.34 | 0.29 [0.28, 0.30] | 100.0% |
| FNO, one-step | W4A4 | 0.18 | 0.14-0.22 | 0.19 [0.18, 0.20] | 100.0% |

U-Net training methods against one-step, paired by trajectory (seconds, mean over seeds):

| Width | Noise [95% CI] | Pushforward [95% CI] |
|---|---|---|
| float32 | +10.7 [+9.6, +11.8] | +19.4 [+17.6, +21.3] |
| W8A8 | +4.6 [+3.7, +5.5] | +6.3 [+5.4, +7.3] |
| W4A8 | -0.2 [-0.4, +0.0] | +3.0 [+2.5, +3.4] |
| W4A4 | +0.4 [+0.2, +0.7] | +0.7 [+0.4, +1.0] |

## KS U-Net, model size and training length (seed 1 only), ratio to float32

| Model | float32 (s) | W16A16 | W8A16 | W8A8 | W4A8 | W4A4 |
|---|---|---|---|---|---|---|
| 3.5M parameters, 40k iterations | 41.4 | 1.01 | 0.72 | 0.62 | 0.24 | 0.18 |
| 3.5M parameters, 80k iterations | 49.6 | 1.00 | 0.68 | 0.68 | 0.22 | 0.17 |
| 14M parameters, 40k iterations | 54.5 | 1.00 | 0.63 | 0.63 | 0.23 | 0.19 |

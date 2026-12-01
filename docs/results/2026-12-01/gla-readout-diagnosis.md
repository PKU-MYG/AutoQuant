# GLA-340M Readout Regression Diagnosis

Saved paired comparisons from the November GLA readout experiments. [Evaluation records](records/workspace/gla_w3/run/diagnosis/)

## Provenance

All refined arms read the same start checkpoint and (except readout_tau0_n64) the same calibration windows.

| arm dir | mode | weighting | order | tau | verify | calibration | calib sha256 | start sha256 | budgeted |
|---|---|---|---|---|---|---|---|---|---|
| gla_readout_mse | gla_readout_mse | none | qk | 0 | block | 16x1024 seed 0 | 66bb09c70fd8 | 2dd8709d53ab |  |
| independent_requant_qk | independent | none | qk | 0 | block | 16x1024 seed 0 | 66bb09c70fd8 | 2dd8709d53ab |  |
| projection_tau0 | requant_sweep | none | qk | 0 | block | 16x1024 seed 0 | 66bb09c70fd8 | 2dd8709d53ab |  |
| readout_at_indep | gla_readout_mse | none | qk | 0 | none | 16x1024 seed 0 | 66bb09c70fd8 | 2dd8709d53ab | yes |
| readout_at_proj | gla_readout_mse | none | qk | 0 | none | 16x1024 seed 0 | 66bb09c70fd8 | 2dd8709d53ab | yes |
| readout_tau0_n16 | gla_readout_mse | none | qk | 0 | none | 16x1024 seed 0 | 66bb09c70fd8 | 2dd8709d53ab |  |
| readout_tau0_n64 | gla_readout_mse | none | qk | 0 | none | 64x1024 seed 0 | 7f9cbf21e13d | 2dd8709d53ab |  |
| weighted_at_proj | gla_readout_mse | rmsnorm | qk | 0 | none | 16x1024 seed 0 | 66bb09c70fd8 | 2dd8709d53ab | yes |
| weighted_tau0 | gla_readout_mse | rmsnorm | qk | 0 | none | 16x1024 seed 0 | 66bb09c70fd8 | 2dd8709d53ab |  |

## Arms (WikiText-2 PPL on every 2048-token test window; held-out metrics on windows 0-7)

| arm | PPL | dNLL vs start [95% CI] | share of gla's dNLL | held-out readout rel. error pre-norm (pooled / mean over layers) | post-norm (pooled / mean over layers) | attn-output rel. | code changes | calib readout MSE change: layer 0 / mean of the rest |
|---|---|---|---|---|---|---|---|---|
| start | 17.2385 |  |  | 7.139e-04 / 3.190e-02 | 3.814e-02 / 2.848e-02 | 4.5576e-02 |  |  |
| indep | 17.2294 | -0.00052 [-0.00091, -0.00014] | -9% | 7.182e-04 / 3.087e-02 | 3.738e-02 / 2.799e-02 | 4.5172e-02 | 1399720 | -13.9% / -10.0% |
| gla | 17.3451 | +0.00617 [+0.00506, +0.00727] | 100% | 3.622e-04 / 3.446e-02 | 4.433e-02 / 4.293e-02 | 4.9483e-02 | 12090949 | -81.6% / -45.8% |
| projection_tau0 | 17.2423 | +0.00022 [-0.00018, +0.00063] | 4% | 6.983e-04 / 3.116e-02 | 3.760e-02 / 2.803e-02 | 4.5264e-02 | 916368 | -8.6% / -8.4% |
| readout_at_proj | 17.2355 | -0.00017 [-0.00094, +0.00062] | -3% | 3.763e-04 / 3.120e-02 | 3.942e-02 / 2.924e-02 | 4.6101e-02 | 921516 | -74.9% / -40.9% |
| weighted_at_proj | 17.2380 | -0.00003 [-0.00070, +0.00067] | -0% | 4.752e-04 / 3.064e-02 | 3.862e-02 / 2.856e-02 | 4.5609e-02 | 924751 | -50.7% / -33.0% |
| readout_at_indep | 17.2547 | +0.00094 [+0.00015, +0.00176] | 15% | 3.680e-04 / 3.165e-02 | 3.993e-02 / 2.962e-02 | 4.6630e-02 | 1408334 | -77.7% / -42.4% |
| readout_tau0_n16 | 17.3517 | +0.00655 [+0.00552, +0.00757] | 106% | 3.651e-04 / 3.456e-02 | 4.431e-02 / 4.318e-02 | 4.9456e-02 | 12096136 | -81.6% / -45.8% |
| weighted_tau0 | 17.2977 | +0.00343 [+0.00256, +0.00429] | 56% | 4.570e-04 / 3.315e-02 | 4.195e-02 / 3.514e-02 | 4.8052e-02 | 10055644 | -60.1% / -39.3% |
| readout_tau0_n64 | 17.2662 | +0.00161 [+0.00079, +0.00244] | 26% | 2.728e-04 / 3.020e-02 | 3.946e-02 / 3.725e-02 | 4.5760e-02 | 11854501 | -72.8% / -37.7% |

## Causal reverts: gla_readout_mse with layer groups / sides from another arm

Share = fraction of gla's dNLL vs the start that remains.

| arm | PPL | dNLL vs start [95% CI] | share of gla's dNLL | held-out readout rel. error pre-norm (pooled / mean over layers) | post-norm (pooled / mean over layers) | attn-output rel. | code changes | calib readout MSE change: layer 0 / mean of the rest |
|---|---|---|---|---|---|---|---|---|
| gla | 17.3451 | +0.00617 [+0.00506, +0.00727] | 100% | 3.622e-04 / 3.446e-02 | 4.433e-02 / 4.293e-02 | 4.9483e-02 | 12090949 | -81.6% / -45.8% |
| gla_rev_K | 17.3312 | +0.00536 [+0.00450, +0.00626] | 87% | 3.702e-04 / 3.337e-02 | 4.263e-02 / 3.160e-02 | 4.8521e-02 |  |  |
| gla_rev_L0-11 | 17.3230 | +0.00489 [+0.00387, +0.00593] | 79% | 7.139e-04 / 3.555e-02 | 4.373e-02 / 3.230e-02 | 4.9118e-02 |  |  |
| gla_rev_L0-5 | 17.3211 | +0.00478 [+0.00374, +0.00582] | 78% | 7.139e-04 / 3.457e-02 | 4.386e-02 / 3.240e-02 | 4.9279e-02 |  |  |
| gla_rev_L0 | 17.3200 | +0.00472 [+0.00367, +0.00577] | 77% | 7.134e-04 / 3.433e-02 | 4.392e-02 / 3.246e-02 | 4.9336e-02 |  |  |
| gla_rev_L12-17 | 17.2408 | +0.00013 [-0.00061, +0.00086] | 2% | 3.622e-04 / 3.251e-02 | 4.135e-02 / 4.081e-02 | 4.7352e-02 |  |  |
| gla_rev_L12-23 | 17.2641 | +0.00149 [+0.00107, +0.00191] | 24% | 3.622e-04 / 3.103e-02 | 3.889e-02 / 3.923e-02 | 4.6005e-02 |  |  |
| gla_rev_L18-23 | 17.3685 | +0.00751 [+0.00670, +0.00832] | 122% | 3.622e-04 / 3.334e-02 | 4.200e-02 / 4.144e-02 | 4.8212e-02 |  |  |
| gla_rev_L6-11 | 17.3481 | +0.00634 [+0.00525, +0.00743] | 103% | 3.622e-04 / 3.534e-02 | 4.425e-02 / 4.289e-02 | 4.9338e-02 |  |  |
| gla_rev_Q | 17.2525 | +0.00081 [+0.00027, +0.00136] | 13% | 6.939e-04 / 3.371e-02 | 4.059e-02 / 3.343e-02 | 4.7217e-02 |  |  |

## Paired comparisons (all test windows, mean NLL per token, window bootstrap 95% CI)

| b - a | question | dNLL [95% CI] | windows where b is worse |
|---|---|---|---|
| gla - indep | headline: gla_readout_mse - independent ReQuant (same start, calibration, eval, seed) | +0.00669 [+0.00552, +0.00786] | 83% |
| readout_at_proj - projection_tau0 | objective at matched code counts (readout - projection) | -0.00039 [-0.00122, +0.00043] | 48% |
| weighted_at_proj - readout_at_proj | RMSNorm loss weights at matched counts | +0.00014 [-0.00045, +0.00072] | 55% |
| weighted_at_proj - projection_tau0 | weighted readout - projection at matched counts | -0.00025 [-0.00100, +0.00051] | 51% |
| readout_at_indep - indep | readout objective at independent ReQuant's per-layer counts | +0.00147 [+0.00059, +0.00236] | 60% |
| readout_at_indep - readout_at_proj | readout objective: independent's counts vs projection's | +0.00111 [+0.00060, +0.00163] | 62% |
| readout_tau0_n16 - readout_at_proj | readout objective: strict descent (no budget) vs projection's counts | +0.00672 [+0.00602, +0.00741] | 93% |
| weighted_tau0 - readout_tau0_n16 | RMSNorm loss weights, strict descent | -0.00312 [-0.00383, -0.00241] | 26% |
| weighted_tau0 - weighted_at_proj | weighted objective: strict descent vs projection's counts | +0.00346 [+0.00283, +0.00410] | 84% |
| gla - readout_tau0_n16 | verify=block (gla arm) vs verify=none, same tau-0 sweep | -0.00038 [-0.00100, +0.00023] | 48% |
| readout_tau0_n64 - readout_tau0_n16 | 4x calibration tokens (tau 0, one sweep) | -0.00494 [-0.00577, -0.00412] | 19% |
| projection_tau0 - indep | projection objective, one sweep vs independent ReQuant (4 rounds) | +0.00074 [+0.00038, +0.00112] | 58% |

## Matched-budget hybrids: readout_at_proj / weighted_at_proj with layer groups / sides from projection_tau0

Share = remaining fraction of the matched gap readout_at_proj - projection_tau0 = -0.00039.

| arm | PPL | dNLL vs projection_tau0 [95% CI] | share of matched gap | held-out readout rel. error pre-norm (pooled / mean over layers) | post-norm (pooled / mean over layers) | attn-output rel. | code changes | calib readout MSE change: layer 0 / mean of the rest |
|---|---|---|---|---|---|---|---|---|
| readout_at_proj | 17.2355 | -0.00039 [-0.00122, +0.00043] | 100% | 3.763e-04 / 3.120e-02 | 3.942e-02 / 2.924e-02 | 4.6101e-02 | 921516 | -74.9% / -40.9% |
| weighted_at_proj | 17.2380 | -0.00025 [-0.00100, +0.00051] | 64% | 4.752e-04 / 3.064e-02 | 3.862e-02 / 2.856e-02 | 4.5609e-02 | 924751 | -50.7% / -33.0% |
| rap_Kproj | 17.2719 | +0.00172 [+0.00112, +0.00231] | -441% | 3.804e-04 / 3.157e-02 | 3.972e-02 / 2.949e-02 | 4.6602e-02 |  |  |
| rap_L0proj | 17.2351 | -0.00042 [-0.00122, +0.00039] | 107% | 6.980e-04 / 3.121e-02 | 3.941e-02 / 2.922e-02 | 4.6096e-02 |  |  |
| rap_L1-11proj | 17.2393 | -0.00017 [-0.00097, +0.00064] | 44% | 3.766e-04 / 3.230e-02 | 3.940e-02 / 2.927e-02 | 4.6021e-02 |  |  |
| rap_L12-23proj | 17.2416 | -0.00004 [-0.00022, +0.00013] | 10% | 3.763e-04 / 3.023e-02 | 3.774e-02 / 2.812e-02 | 4.5387e-02 |  |  |
| rap_Qproj | 17.2352 | -0.00041 [-0.00098, +0.00015] | 105% | 6.847e-04 / 3.203e-02 | 3.866e-02 / 2.883e-02 | 4.5681e-02 |  |  |
| wap_L0proj | 17.2379 | -0.00025 [-0.00101, +0.00051] | 64% | 6.986e-04 / 3.065e-02 | 3.862e-02 / 2.857e-02 | 4.5609e-02 |  |  |

## Stage errors on held-out windows: relative error start / indep / gla

raw = pre-norm readout; radial / angular = its split (start -> gla); norm = after the per-head RMSNorm; out = after gate and o_proj. Increase = gla's error energy minus start's at the norm stage (out stage: deciles of the token's smallest head norm).

| layer | inputs | raw | radial | angular | norm | out | norm-stage increase: lowest decile / top decile / pos 0 / pos 0-15 | pairs worse | out-stage increase: lowest decile / pos 0-15 | sign flips start -> gla |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | common | 7.13e-04 / 7.17e-04 / 3.60e-04 | 7.12e-04 -> 3.60e-04 | 3.89e-07 -> 3.68e-07 | 5.31e-03 / 8.50e-03 / 2.47e-01 | 5.73e-03 / 6.06e-03 / 4.99e-02 | 100% / 0% / 87% / 100% | 97% | 100% / 99% | 1 -> 15 |
| 1 | common | 9.23e-05 / 9.74e-05 / 4.23e-04 | 8.87e-05 -> 4.17e-04 | 3.55e-06 -> 6.00e-06 | 3.40e-05 / 3.62e-05 / 3.23e-04 | 9.33e-05 / 9.33e-05 / 1.22e-04 | 98% / 0% / 47% / 69% | 97% | 99% / 81% | 2 -> 14 |
| 1 | own | 1.23e-03 / 1.17e-03 / 1.04e-03 | 1.22e-03 -> 1.03e-03 | 8.87e-06 -> 7.66e-06 | 3.01e-04 / 2.48e-04 / 6.86e-04 | 2.98e-04 / 2.98e-04 / 3.77e-04 | 97% / -0% / 61% / 97% | 42% | 100% / 93% | 22 -> 30 |
| 3 | common | 3.15e-04 / 2.88e-04 / 8.71e-04 | 3.05e-04 -> 8.59e-04 | 9.28e-06 -> 1.24e-05 | 7.83e-05 / 7.41e-05 / 7.38e-04 | 8.83e-03 / 8.82e-03 / 1.02e-02 | 80% / 0% / 16% / 33% | 93% | 84% / 61% | 1 -> 18 |
| 3 | own | 1.97e-03 / 1.77e-03 / 1.57e-03 | 1.95e-03 -> 1.55e-03 | 1.69e-05 -> 1.62e-05 | 1.11e-03 / 8.42e-04 / 1.24e-03 | 2.32e-02 / 2.29e-02 / 2.47e-02 | 149% / -0% / 15% / 138% | 41% | 99% / 74% | 67 -> 40 |
| 6 | common | 5.95e-04 / 5.92e-04 / 2.28e-03 | 4.07e-04 -> 1.88e-03 | 1.88e-04 -> 4.04e-04 | 9.39e-04 / 9.61e-04 / 1.87e-03 | 1.15e-02 / 1.16e-02 / 1.26e-02 | 37% / 1% / 0% / 9% | 94% | 25% / 8% | 0 -> 0 |
| 6 | own | 5.73e-03 / 4.51e-03 / 1.35e-03 | 5.10e-03 -> 8.01e-04 | 6.29e-04 -> 5.49e-04 | 2.65e-03 / 2.53e-03 / 3.67e-03 | 2.28e-02 / 2.27e-02 / 2.40e-02 | 73% / -2% / 27% / 81% | 50% | 81% / 98% | 1 -> 8 |
| 12 | common | 1.47e-02 / 1.42e-02 / 1.93e-02 | 2.35e-03 -> 2.81e-03 | 1.23e-02 -> 1.65e-02 | 1.44e-02 / 1.39e-02 / 1.81e-02 | 3.37e-02 / 3.32e-02 / 3.67e-02 | 15% / 9% / 2% / 3% | 68% | 12% / 3% | 0 -> 1 |
| 12 | own | 3.68e-02 / 3.60e-02 / 3.68e-02 | 7.87e-03 -> 6.03e-03 | 2.89e-02 -> 3.08e-02 | 3.31e-02 / 3.20e-02 / 3.29e-02 | 5.87e-02 / 5.79e-02 / 5.87e-02 | 143% / -69% / -110% / -296% | 50% | 350% / -812% | 1 -> 3 |
| 18 | common | 2.96e-02 / 2.93e-02 / 5.21e-02 | 2.98e-03 -> 4.16e-03 | 2.66e-02 -> 4.80e-02 | 2.45e-02 / 2.45e-02 / 4.10e-02 | 5.41e-02 / 5.41e-02 / 6.65e-02 | 7% / 9% / -0% / 0% | 95% | 11% / 0% | 0 -> 0 |
| 18 | own | 7.57e-02 / 7.38e-02 / 8.85e-02 | 1.31e-02 -> 1.24e-02 | 6.27e-02 -> 7.60e-02 | 6.47e-02 / 6.34e-02 / 7.82e-02 | 1.00e-01 / 9.95e-02 / 1.11e-01 | 8% / 8% / 1% / 4% | 78% | 11% / 1% | 0 -> 2 |
| 23 | common | 1.98e-02 / 1.95e-02 / 1.85e-02 | 8.47e-03 -> 6.21e-03 | 1.13e-02 -> 1.23e-02 | 1.30e-02 / 1.32e-02 / 1.35e-02 | 7.34e-03 / 7.34e-03 / 6.87e-03 | 150% / 22% / 0% / 14% | 49% | 11% / -2% | 0 -> 0 |
| 23 | own | 5.94e-02 / 5.88e-02 / 5.75e-02 | 1.82e-02 -> 1.31e-02 | 4.12e-02 -> 4.44e-02 | 4.70e-02 / 4.68e-02 / 4.91e-02 | 1.97e-02 / 1.95e-02 / 2.01e-02 | 42% / 14% / 2% / 18% | 56% | 27% / 21% | 0 -> 2 |

## Per-layer generalization (own propagated stream; refined vs start codes at that layer)

Change of the error from refining the layer, on the calibration tokens vs held-out windows (error-weighted over the layer group).

| arm | layers | pre-norm calib | pre-norm held-out | after RMSNorm calib | after RMSNorm held-out | after o_proj calib | after o_proj held-out |
|---|---|---|---|---|---|---|---|
| gla | 0 | -81.6% | -49.4% | +719.4% | +4558.2% | +934.8% | +771.2% |
| gla | 1 | -54.4% | -16.0% | +37.9% | +76.2% | +6.6% | +17.0% |
| gla | 2-11 | -50.3% | -28.6% | -23.9% | -2.5% | -7.0% | -0.8% |
| gla | 12-17 | -33.7% | +3.9% | -22.2% | +8.9% | -11.7% | +4.1% |
| gla | 18-23 | -30.3% | +7.1% | -19.4% | +9.7% | -11.1% | +4.3% |
| indep | 0 | -13.9% | +0.6% | -88.8% | +60.0% | -89.4% | +5.8% |
| indep | 1 | -10.2% | -5.1% | -23.3% | -17.8% | -1.2% | -0.0% |
| indep | 2-11 | -11.6% | -9.3% | -5.2% | -3.5% | -1.2% | -0.8% |
| indep | 12-17 | -5.9% | -3.0% | -5.4% | -2.8% | -2.4% | -1.2% |
| indep | 18-23 | -4.2% | -1.4% | -3.4% | -0.6% | -2.0% | -0.5% |
| projection_tau0 | 0 | -8.6% | -2.2% | -1.4% | -4.2% | -0.2% | -0.4% |
| projection_tau0 | 1 | -7.4% | -5.2% | -11.3% | -3.9% | -0.8% | +0.5% |
| projection_tau0 | 2-11 | -9.8% | -8.2% | -3.2% | -2.5% | -0.7% | -0.7% |
| projection_tau0 | 12-17 | -4.3% | -1.9% | -3.9% | -1.8% | -1.7% | -0.7% |
| projection_tau0 | 18-23 | -3.2% | -0.5% | -2.5% | -0.3% | -1.4% | -0.4% |
| readout_at_proj | 0 | -74.9% | -47.4% | -87.9% | +3.4% | -89.3% | +0.5% |
| readout_at_proj | 1 | -51.1% | -14.1% | -39.4% | -9.9% | -1.5% | +0.7% |
| readout_at_proj | 2-11 | -45.8% | -33.3% | -15.1% | -6.5% | -3.2% | -1.3% |
| readout_at_proj | 12-17 | -28.9% | -2.9% | -16.4% | +0.2% | -8.5% | -0.0% |
| readout_at_proj | 18-23 | -25.0% | +0.3% | -13.6% | +2.4% | -8.4% | +1.1% |
| weighted_at_proj | 0 | -50.7% | -33.6% | -88.9% | -5.9% | -89.4% | -0.6% |
| weighted_at_proj | 1 | -6.5% | +3.2% | -77.2% | -44.8% | -3.5% | +0.1% |
| weighted_at_proj | 2-11 | -40.4% | -30.6% | -23.0% | -10.2% | -5.6% | -2.3% |
| weighted_at_proj | 12-17 | -25.2% | -4.5% | -20.8% | -1.6% | -10.2% | -1.0% |
| weighted_at_proj | 18-23 | -22.0% | -1.3% | -16.7% | +1.7% | -8.9% | +0.5% |

## Edits vs the start

| arm | changed Q | changed K | 2-step share Q / K | ||dW||/||W|| Q / K | ||W-Wfp|| / GPTQ's Q / K |
|---|---|---|---|---|---|
| gla_readout_mse | 7065693 | 5025256 | 0.48 / 0.42 | 0.656 / 0.496 | 3.051 / 2.407 |
| independent_requant_qk | 701512 | 698208 | 0.00 / 0.00 | 0.142 / 0.142 | 1.046 / 1.046 |
| projection_tau0 | 460274 | 456094 | 0.00 / 0.00 | 0.116 / 0.116 | 1.037 / 1.036 |
| readout_at_indep | 705936 | 702398 | 0.71 / 0.57 | 0.271 / 0.245 | 1.544 / 1.461 |
| readout_at_proj | 463723 | 457793 | 0.74 / 0.63 | 0.226 / 0.210 | 1.399 / 1.352 |
| readout_tau0_n16 | 7069609 | 5026527 | 0.48 / 0.42 | 0.656 / 0.496 | 3.052 / 2.409 |
| readout_tau0_n64 | 6741336 | 5113165 | 0.47 / 0.42 | 0.628 / 0.500 | 2.922 / 2.411 |
| weighted_at_proj | 465054 | 459697 | 0.79 / 0.60 | 0.226 / 0.204 | 1.399 / 1.333 |
| weighted_tau0 | 6061573 | 3994071 | 0.39 / 0.26 | 0.575 / 0.402 | 2.714 / 2.031 |

## Replay vs exhaustive direct-forward scoring

| layer | trace | side | visits | formula != optimum (choice / accept) | formula max excess | ReQuant != optimum (choice / accept) | ReQuant max / mean excess | mean optimum gain | max abs(model - direct) | codes match the arm |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | float32_device | q | 320 | 14 / 14 | 9.91e-05 | 236 / 83 | 1.14e+05 / 3.36e+03 | -2.86e+03 | 1.46 | True |
| 0 | float32_device | k | 320 | 30 / 30 | 0.013 | 258 / 84 | 1.62e+03 / 85.6 | -62.1 | 0.258 | True |
| 0 | float64_cpu_none | q | 320 | 0 / 0 | 0 | 224 / 84 | 1.14e+05 / 3.37e+03 | -2.86e+03 | 2.56e-09 |  |
| 0 | float64_cpu_none | k | 320 | 0 / 0 | 0 | 257 / 94 | 1.73e+03 / 95.8 | -67.4 | 7.85e-10 |  |
| 1 | float32_device | q | 320 | 19 / 19 | 1.05e-06 | 238 / 74 | 93.5 / 4.76 | -5.33 | 0.00498 | True |
| 1 | float32_device | k | 320 | 29 / 29 | 5.49e-06 | 246 / 77 | 20.7 / 1.08 | -0.927 | 0.00353 | True |
| 1 | float64_cpu_none | q | 320 | 0 / 0 | 0 | 241 / 77 | 93.5 / 4.91 | -5.31 | 2.51e-11 |  |
| 1 | float64_cpu_none | k | 320 | 0 / 0 | 0 | 243 / 90 | 19.7 / 1.09 | -0.934 | 1.83e-11 |  |
| 6 | float32_device | q | 320 | 6 / 6 | 3.47e-12 | 249 / 100 | 0.129 / 0.00112 | -0.000354 | 2.49e-07 | True |
| 6 | float32_device | k | 320 | 9 / 9 | 9.35e-12 | 235 / 129 | 0.000955 / 3.83e-05 | -2.72e-05 | 9.97e-09 | True |
| 6 | float64_cpu_none | q | 320 | 0 / 0 | 0 | 246 / 98 | 0.129 / 0.00112 | -0.000354 | 7.15e-16 |  |
| 6 | float64_cpu_none | k | 320 | 0 / 0 | 0 | 223 / 123 | 0.00101 / 3.66e-05 | -2.73e-05 | 1.16e-16 |  |
| 12 | float32_device | q | 320 | 6 / 6 | 1.67e-11 | 190 / 129 | 0.000391 / 2.83e-05 | -1.69e-05 | 1.24e-09 | True |
| 12 | float32_device | k | 320 | 4 / 4 | 1.36e-11 | 156 / 137 | 5.02e-05 / 2.06e-06 | -1.91e-06 | 8.32e-10 | True |
| 12 | float64_cpu_none | q | 320 | 0 / 0 | 0 | 196 / 138 | 0.000391 / 2.83e-05 | -1.69e-05 | 1.33e-16 |  |
| 12 | float64_cpu_none | k | 320 | 0 / 0 | 0 | 158 / 138 | 4.52e-05 / 2e-06 | -1.88e-06 | 8.7e-17 |  |
| 18 | float32_device | q | 320 | 0 / 0 | 0 | 196 / 148 | 0.00217 / 0.000181 | -0.000125 | 1.42e-09 | True |
| 18 | float32_device | k | 320 | 4 / 4 | 1.66e-10 | 156 / 132 | 0.00112 / 5.58e-05 | -5.83e-05 | 1.33e-08 | True |
| 18 | float64_cpu_none | q | 320 | 0 / 0 | 0 | 195 / 146 | 0.00217 / 0.000181 | -0.000125 | 2.01e-15 |  |
| 18 | float64_cpu_none | k | 320 | 0 / 0 | 0 | 152 / 129 | 0.00112 / 5.5e-05 | -5.84e-05 | 2.11e-15 |  |
| 23 | float32_device | q | 320 | 5 / 5 | 6.51e-10 | 225 / 123 | 0.0316 / 0.00154 | -0.000991 | 5.22e-08 | True |
| 23 | float32_device | k | 320 | 8 / 8 | 1.62e-09 | 189 / 152 | 0.00513 / 0.00016 | -0.000109 | 2.23e-08 | True |
| 23 | float64_cpu_none | q | 320 | 0 / 0 | 0 | 228 / 123 | 0.0316 / 0.00154 | -0.000991 | 4.05e-15 |  |
| 23 | float64_cpu_none | k | 320 | 0 / 0 | 0 | 193 / 162 | 0.00463 / 0.000163 | -0.000106 | 2.5e-15 |  |

### Random visits only (uniform over the run's visits)

| layer | trace | side | visits | formula != optimum | ReQuant != optimum | ReQuant moves | of which raise the readout loss | optimum moves | ReQuant excess / optimum gain (sums) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | float32_device | q | 200 | 0 | 124 | 154 | 104 | 157 | 20.02 |
| 0 | float32_device | k | 200 | 0 | 143 | 187 | 132 | 164 | 6.60 |
| 0 | float64_cpu_none | q | 200 | 0 | 112 | 150 | 90 | 157 | 20.76 |
| 0 | float64_cpu_none | k | 200 | 0 | 145 | 186 | 131 | 164 | 7.41 |
| 1 | float32_device | q | 200 | 0 | 130 | 181 | 109 | 185 | 3.02 |
| 1 | float32_device | k | 200 | 0 | 135 | 186 | 123 | 177 | 4.39 |
| 1 | float64_cpu_none | q | 200 | 0 | 130 | 178 | 111 | 180 | 8.64 |
| 1 | float64_cpu_none | k | 200 | 0 | 133 | 180 | 117 | 180 | 4.50 |
| 6 | float32_device | q | 200 | 0 | 147 | 160 | 111 | 158 | 2.56 |
| 6 | float32_device | k | 200 | 0 | 138 | 137 | 101 | 115 | 1.55 |
| 6 | float64_cpu_none | q | 200 | 0 | 147 | 164 | 116 | 154 | 2.56 |
| 6 | float64_cpu_none | k | 200 | 0 | 123 | 135 | 95 | 115 | 1.18 |
| 12 | float32_device | q | 200 | 0 | 106 | 90 | 66 | 76 | 3.02 |
| 12 | float32_device | k | 200 | 0 | 73 | 65 | 56 | 31 | 5.66 |
| 12 | float64_cpu_none | q | 200 | 0 | 106 | 98 | 70 | 75 | 3.08 |
| 12 | float64_cpu_none | k | 200 | 0 | 78 | 62 | 52 | 43 | 4.91 |
| 18 | float32_device | q | 200 | 0 | 106 | 91 | 66 | 76 | 3.61 |
| 18 | float32_device | k | 200 | 0 | 70 | 57 | 44 | 42 | 5.38 |
| 18 | float64_cpu_none | q | 200 | 0 | 106 | 91 | 66 | 76 | 3.61 |
| 18 | float64_cpu_none | k | 200 | 0 | 67 | 52 | 39 | 45 | 4.62 |
| 23 | float32_device | q | 200 | 0 | 133 | 142 | 106 | 99 | 2.14 |
| 23 | float32_device | k | 200 | 0 | 99 | 89 | 74 | 50 | 14.38 |
| 23 | float64_cpu_none | q | 200 | 0 | 138 | 143 | 108 | 98 | 2.17 |
| 23 | float64_cpu_none | k | 200 | 0 | 97 | 92 | 72 | 56 | 16.10 |

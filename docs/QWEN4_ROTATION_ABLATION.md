# Rotation strategies for Qwen4-35B-A3B: ablation

Theory: `QWEN4_ROTATION_THEORY.md`. Code and options: `QWEN4_ROTATION_IMPLEMENTATION.md`. Data: `results/2026-12-24-qwen4-rotation/`.

**Result.** R7 (transforms at all three kinds of site, fitted scales, means subtracted) has the lowest perplexity and divergence and the highest agreement in both settings, and is the default for this architecture. On 127 validation windows it lowers KL against no rotation from 0.213 to 0.102 (W4A16) and from 0.536 to 0.167 (W4A4), and perplexity from 8.52 to 7.95 and from 10.14 to 8.12 (original model: 7.84). The 145 windows of the WikiText-2 test set, which took no part in the choice, give the same picture ([Other sets](#other-sets)).

## Setup

- RTN, 4-bit symmetric weights, groups of 128, clip-scale search. W4A4 adds 4-bit asymmetric activations per token with clip ratio 0.9; keys and values stay at 16 bits.
- RTN reads no activations. The 512 × 2,048 calibration tokens (WikiText-2 train, seed 0; SHA-256 of the int64 tokens `dd0ca8950b00…`) enter only through R7, R7a and R7b, whose scales and means come from the first 32 sequences. Rotation seed 0.
- The strategy was chosen on WikiText-2 *validation*, 127 windows of 2,048 tokens. KL is over the whole vocabulary, KL(BF16 ‖ quantized); KL@20 uses the original model's 20 likeliest tokens, renormalized.
- Brackets are 95 % Student intervals of paired differences over windows; bootstrap intervals are in the CSV and agree. One calibration seed and one rotation seed: the intervals cover the choice of text, not of seeds. They are not corrected for the number of comparisons.
- The router, the shared expert's gate, the token indexer, the hyper-connections and the n-gram layer are neither rotated nor quantized in any row.

## Selection

**WikiText-2 validation, 127 windows, W4A16** (BF16: PPL 7.8418)

| | Strategy | PPL | KL | KL@20 | top-1 | ΔNLL to R7 | ΔKL to R7 |
|---|---|---:|---:|---:|---:|---|---|
| R0 | no rotation | 8.5208 | 0.2126 | 0.1862 | 81.12 | +0.0690 [+0.0655, +0.0724] | +0.1106 [+0.1072, +0.1140] |
| R1 | structured rotation of the stream (branch inputs and outputs) | 8.1691 | 0.1450 | 0.1290 | 84.51 | +0.0268 [+0.0235, +0.0301] | +0.0429 [+0.0406, +0.0453] |
| R2 | after the mixing (branch inputs) | 8.3165 | 0.1712 | 0.1511 | 83.07 | +0.0447 [+0.0414, +0.0480] | +0.0692 [+0.0665, +0.0719] |
| R3 | before the attention output projection | 8.3413 | 0.1854 | 0.1629 | 82.36 | +0.0477 [+0.0443, +0.0511] | +0.0834 [+0.0803, +0.0864] |
| R4 | before down_proj | 8.3357 | 0.1937 | 0.1702 | 82.16 | +0.0470 [+0.0434, +0.0506] | +0.0917 [+0.0888, +0.0946] |
| R5 | R2 + R4 | 8.1724 | 0.1569 | 0.1388 | 83.95 | +0.0272 [+0.0242, +0.0302] | +0.0549 [+0.0523, +0.0574] |
| R6 | R2 + R3 + R4, random signs | 8.0218 | 0.1333 | 0.1179 | 85.22 | +0.0086 [+0.0059, +0.0113] | +0.0312 [+0.0292, +0.0333] |
| R7a | R6 with fitted scales | 8.0347 | 0.1199 | 0.1066 | 86.13 | +0.0102 [+0.0076, +0.0129] | +0.0179 [+0.0159, +0.0199] |
| R7b | R6 with mean subtracted | 7.9769 | 0.1056 | 0.0931 | 87.16 | +0.0030 [+0.0006, +0.0054] | +0.0035 [+0.0021, +0.0050] |
| R7 | R6 with fitted scales and mean subtracted | 7.9529 | 0.1020 | 0.0902 | 87.40 | – | – |

**WikiText-2 validation, 127 windows, W4A4** (BF16: PPL 7.8418)

| | Strategy | PPL | KL | KL@20 | top-1 | ΔNLL to R7 | ΔKL to R7 |
|---|---|---:|---:|---:|---:|---|---|
| R0 | no rotation | 10.1419 | 0.5362 | 0.4335 | 70.47 | +0.2224 [+0.2157, +0.2292] | +0.3691 [+0.3609, +0.3774] |
| R1 | structured rotation of the stream (branch inputs and outputs) | 9.2857 | 0.4161 | 0.3486 | 73.87 | +0.1342 [+0.1289, +0.1396] | +0.2490 [+0.2434, +0.2546] |
| R2 | after the mixing (branch inputs) | 9.4383 | 0.4406 | 0.3641 | 73.12 | +0.1505 [+0.1452, +0.1559] | +0.2735 [+0.2672, +0.2799] |
| R3 | before the attention output projection | 9.3132 | 0.4095 | 0.3437 | 74.04 | +0.1372 [+0.1316, +0.1428] | +0.2424 [+0.2361, +0.2488] |
| R4 | before down_proj | 9.4168 | 0.4288 | 0.3552 | 73.33 | +0.1483 [+0.1426, +0.1539] | +0.2617 [+0.2558, +0.2676] |
| R5 | R2 + R4 | 8.8528 | 0.3426 | 0.2898 | 76.25 | +0.0865 [+0.0822, +0.0908] | +0.1755 [+0.1709, +0.1801] |
| R6 | R2 + R3 + R4, random signs | 8.3259 | 0.2274 | 0.1987 | 80.56 | +0.0251 [+0.0217, +0.0286] | +0.0603 [+0.0574, +0.0631] |
| R7a | R6 with fitted scales | 8.2766 | 0.2025 | 0.1782 | 82.06 | +0.0192 [+0.0158, +0.0226] | +0.0355 [+0.0328, +0.0381] |
| R7b | R6 with mean subtracted | 8.1431 | 0.1723 | 0.1512 | 83.50 | +0.0029 [-0.0003, +0.0062] | +0.0052 [+0.0038, +0.0066] |
| R7 | R6 with fitted scales and mean subtracted | 8.1192 | 0.1671 | 0.1465 | 83.86 | – | – |

What the rows say:

- **Sites.** Each site alone helps moderately, and they complement each other. With 4-bit activations any site left out dominates the error: R2, R3 and R4 alone reach KL 0.41–0.44, all three together 0.23.
- **R1 is not a substitute.** Rotating the persistent stream, which is only exact with transforms at inputs *and* outputs of every branch, gives the inputs what R2 gives them and additionally spreads the errors of the written outputs. It is better than R2 but leaves the attention output and `down_proj` unrotated, which costs most at 4-bit activations.
- **Means matter more than scales.** Subtracting the mean (R7b) takes KL from 0.133 to 0.106 (A16) and from 0.227 to 0.172 (A4). Scales alone (R7a) reach 0.120 and 0.203. At A16 they lower KL but not perplexity (8.035 against 8.022 for R6).
- **Scales on top of means** are a small gain: KL −0.0035 and −0.0052, both intervals exclude zero; at W4A4 the interval of the NLL difference includes it (+0.0029 [−0.0003, +0.0062]).

## The transforms change nothing by themselves

**WikiText-2 validation, first 16 windows, not quantized** (original model: PPL 6.9548)

| Control | PPL | KL | KL@20 | top-1 | ΔNLL to rounding | ΔKL to rounding |
|---|---:|---:|---:|---:|---|---|
| BF16, 4 instead of 2 windows per forward | 6.9621 | 0.0214 | 0.0192 | 94.15 | -0.0003 [-0.0033, +0.0027] | -0.0005 [-0.0014, +0.0005] |
| BF16, every weight rounded twice more | 6.9639 | 0.0219 | 0.0197 | 94.20 | – | – |
| R7's transforms, nothing quantized | 6.9656 | 0.0221 | 0.0199 | 94.03 | +0.0002 [-0.0027, +0.0032] | +0.0003 [-0.0004, +0.0010] |

The rotated model without quantization is as far from the original as the original is from itself after harmless changes of rounding. The smallest KL difference between R7 and another strategy (0.0035) is five times the half-width of the interval of that control (0.0007). The proof in float64 is in the implementation document.

## Hidden states

**Relative error of the stream after block n** (16 validation windows)

| Strategy | 1 | 10 | 20 | 30 | 40 | routing agreement, mean |
|---|---:|---:|---:|---:|---:|---:|
| R0 A16 | 0.0983 | 0.1444 | 0.2940 | 0.3679 | 0.3828 | 86.3 |
| R0 A4 | 0.2244 | 0.3078 | 0.4876 | 0.5763 | 0.5902 | 77.1 |
| R1 A16 | 0.0698 | 0.1063 | 0.2318 | 0.2985 | 0.3131 | 88.6 |
| R1 A4 | 0.1995 | 0.2734 | 0.4374 | 0.5188 | 0.5330 | 79.2 |
| R2 A16 | 0.0907 | 0.1232 | 0.2628 | 0.3315 | 0.3442 | 87.6 |
| R2 A4 | 0.2074 | 0.2798 | 0.4517 | 0.5369 | 0.5481 | 78.7 |
| R3 A16 | 0.0821 | 0.1333 | 0.2688 | 0.3343 | 0.3533 | 87.2 |
| R3 A4 | 0.1485 | 0.2306 | 0.4092 | 0.4763 | 0.5016 | 81.2 |
| R4 A16 | 0.0925 | 0.1392 | 0.2873 | 0.3594 | 0.3703 | 86.6 |
| R4 A4 | 0.2058 | 0.2812 | 0.4542 | 0.5444 | 0.5558 | 78.7 |
| R5 A16 | 0.0831 | 0.1173 | 0.2556 | 0.3230 | 0.3316 | 88.0 |
| R5 A4 | 0.1871 | 0.2504 | 0.4136 | 0.5018 | 0.5089 | 80.5 |
| R6 A16 | 0.0647 | 0.1042 | 0.2243 | 0.2866 | 0.3018 | 89.0 |
| R6 A4 | 0.0994 | 0.1518 | 0.3133 | 0.3793 | 0.3948 | 85.6 |
| R7a A16 | 0.0509 | 0.0925 | 0.2088 | 0.2707 | 0.2837 | 89.6 |
| R7a A4 | 0.0780 | 0.1356 | 0.2895 | 0.3555 | 0.3688 | 86.4 |
| R7b A16 | 0.0616 | 0.0985 | 0.1928 | 0.2486 | 0.2609 | 90.4 |
| R7b A4 | 0.0876 | 0.1382 | 0.2605 | 0.3232 | 0.3340 | 87.6 |
| R7 A16 | 0.0563 | 0.0936 | 0.1890 | 0.2428 | 0.2559 | 90.6 |
| R7 A4 | 0.0805 | 0.1323 | 0.2543 | 0.3142 | 0.3263 | 87.9 |
| F_split | 0.0066 | 0.0280 | 0.0835 | 0.1237 | 0.1298 | 95.6 |
| F_reround | 0.0084 | 0.0299 | 0.0852 | 0.1245 | 0.1311 | 95.5 |
| F_R7 | 0.0091 | 0.0300 | 0.0857 | 0.1250 | 0.1316 | 95.4 |

## Single layers

**Single layers, 40 blocks, held-out tokens** (geometric means; activation error 4 bit asymmetric, relative energy; output error of the layer, relative energy)

| Input | A4 error: none → signs → scales | peak / rms | Reader | output error W4: none → signs → scales | output error W4+A4 |
|---|---|---|---|---|---|
| attention input | 0.0371 → 0.0144 → 0.0144 | 6.2 → 3.6 → 3.6 | `in_proj_qkv` | 0.0074 → 0.0030 → 0.0029 | 0.0187 → 0.0073 → 0.0068 |
|  |  |  | `in_proj_z` | 0.0022 → 0.0010 → 0.0010 | 0.0060 → 0.0024 → 0.0023 |
|  |  |  | `in_proj_b` | 0.0036 → 0.0007 → 0.0007 | 0.0066 → 0.0017 → 0.0017 |
|  |  |  | `in_proj_a` | 0.0051 → 0.0013 → 0.0012 | 0.0104 → 0.0030 → 0.0029 |
|  |  |  | `q_proj` | 0.0026 → 0.0012 → 0.0010 | 0.0071 → 0.0028 → 0.0025 |
|  |  |  | `k_proj` | 0.0184 → 0.0054 → 0.0051 | 0.0388 → 0.0130 → 0.0122 |
|  |  |  | `v_proj` | 0.0149 → 0.0052 → 0.0047 | 0.0344 → 0.0124 → 0.0113 |
| attention output | 0.0710 → 0.0158 → 0.0159 | 10.6 → 3.8 → 3.8 | `out_proj` | 0.0201 → 0.0119 → 0.0087 | 0.1134 → 0.0301 → 0.0219 |
|  |  |  | `o_proj` | 0.0608 → 0.0354 → 0.0245 | 0.2521 → 0.0904 → 0.0633 |
| MLP input | 0.0271 → 0.0144 → 0.0144 | 5.2 → 3.6 → 3.6 | `gate_proj` | 0.0077 → 0.0035 → 0.0033 | 0.0172 → 0.0084 → 0.0080 |
|  |  |  | `up_proj` | 0.0117 → 0.0050 → 0.0049 | 0.0253 → 0.0120 → 0.0117 |
| u of the shared expert | 0.0476 → 0.0108 → 0.0113 | 8.1 → 3.1 → 3.2 | `down_proj` | 0.0172 → 0.0092 → 0.0058 | 0.0628 → 0.0188 → 0.0122 |
| z of the routed experts | 0.0267 → 0.0144 → 0.0144 | 5.2 → 3.6 → 3.6 | `gate_proj` | 0.0066 → 0.0054 → 0.0051 | 0.0209 → 0.0130 → 0.0122 |
|  |  |  | `up_proj` | 0.0097 → 0.0082 → 0.0077 | 0.0313 → 0.0197 → 0.0184 |
| u of the routed experts | 0.0546 → 0.0108 → 0.0109 | 8.1 → 3.2 → 3.2 | `down_proj` | 0.0116 → 0.0105 → 0.0098 | 0.0673 → 0.0214 → 0.0201 |

Random signs with the Hadamard matrix remove the outliers: the activation error falls by a factor of 2.6 at the attention input, 4.5 at the attention output and 5 before the routed `down_proj`. Fitted scales leave it there and lower the error of the *weights*, most at the attention output and the shared `down_proj`. That is what the theory predicts: the scales trade both errors through one common factor.

## Alternatives that were not adopted

- **Whitening a few directions** in addition to scale and mean. Output error at W4+A4 (fitted scales → + mean → + mean and 64 directions):

  | Block | attention input | attention output | MLP input | `u` of the shared expert |
  |---|---|---|---|---|
  | 0 | .00196 → .00165 → .00155 | .00706 → .00484 → .00406 | .0123 → .00847 → .00803 | .00184 → .00025 → .00019 |
  | 1 | .0033 → .00273 → .00256 | .0077 → .00572 → .00458 | .01305 → .00872 → .00736 | .01123 → .00847 → .00787 |
  | 3 | .00742 → .00599 → .00535 | .02328 → .01202 → .00776 | .01434 → .01031 → .00924 | .01358 → .00983 → .00924 |
  | 20 | – | .03787 → .02872 → .02492 | .0148 → .01276 → .01265 | .01379 → .01116 → .01101 |

  Beyond the mean it gains 1–24 %, in one case 35 % (attention output of block 3), for a matrix product per token that the fast transform avoids.
- **A mean per routed expert:** 0–20 %, mostly 3–8 %, for 256 more vectors per block; experts see too few tokens to estimate them well.
- **Scales from the weights alone** (no calibration data): no gain over random signs.
- **Rotating the outputs of the linears too:** no gain.

## Other sets

These sets took no part in the choice. WikiText-2 test, 145 windows (BF16: PPL 7.5419):

| | Strategy | PPL | KL | KL@20 | top-1 | ΔNLL to R7 | ΔKL to R7 |
|---|---|---:|---:|---:|---:|---|---|
| R0, W4A16 | no rotation | 8.1644 | 0.2092 | 0.1836 | 81.30 | +0.0636 [+0.0596, +0.0677] | +0.1103 [+0.1069, +0.1137] |
| R7, W4A16 | the default | 7.6610 | 0.0990 | 0.0876 | 87.69 | – | – |
| R0, W4A4 | no rotation | 9.7151 | 0.5251 | 0.4265 | 70.82 | +0.2179 [+0.2116, +0.2242] | +0.3625 [+0.3556, +0.3694] |
| R7, W4A4 | the default | 7.8131 | 0.1626 | 0.1422 | 84.14 | – | – |

UltraChat, 64 windows (BF16: PPL 3.4458):

| | Strategy | PPL | KL | KL@20 | top-1 | ΔNLL to R7 | ΔKL to R7 |
|---|---|---:|---:|---:|---:|---|---|
| R0, W4A16 | no rotation | 3.5714 | 0.0925 | 0.0848 | 87.91 | +0.0233 [+0.0196, +0.0270] | +0.0520 [+0.0494, +0.0547] |
| R7, W4A16 | the default | 3.4892 | 0.0405 | 0.0370 | 92.35 | – | – |
| R0, W4A4 | no rotation | 4.0388 | 0.2926 | 0.2498 | 78.69 | +0.1342 [+0.1289, +0.1395] | +0.2209 [+0.2131, +0.2287] |
| R7, W4A4 | the default | 3.5316 | 0.0717 | 0.0655 | 89.70 | – | – |

NuminaMath, 42 windows (BF16: PPL 2.3392):

| | Strategy | PPL | KL | KL@20 | top-1 | ΔNLL to R7 | ΔKL to R7 |
|---|---|---:|---:|---:|---:|---|---|
| R0, W4A16 | no rotation | 2.4336 | 0.0928 | 0.0875 | 89.89 | +0.0310 [+0.0269, +0.0351] | +0.0497 [+0.0470, +0.0524] |
| R7, W4A16 | the default | 2.3593 | 0.0431 | 0.0408 | 93.32 | – | – |
| R0, W4A4 | no rotation | 2.6711 | 0.2308 | 0.2082 | 83.78 | +0.1090 [+0.1024, +0.1156] | +0.1598 [+0.1532, +0.1663] |
| R7, W4A4 | the default | 2.3953 | 0.0710 | 0.0672 | 91.19 | – | – |

On these two sets R7 was scored by another evaluator (`scored_by` in `rotation_results.csv`): the same checkpoint, windows and reference, but other kernels and batch shapes, which round differently. On WikiText-2, where both evaluators scored R7, they differ by at most 0.0014 in KL and 0.0003 in NLL.

R1 to R6, R7a and R7b were scored on the validation set alone.

## Reproduction

`scripts/experiments/qwen4_rotation/README.md` has every command.

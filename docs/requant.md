# What ReQuant minimises

The README describes the method, its options and what is guaranteed. This page has the parts one needs to check the mathematics: what a solve
compensates, the two parts of a residual writer's mismatch, Qwen4's parallel residual streams, rotated coordinates, token weights, and how H-only
refinement relates to CDQuant.

## 1. One row

`D` holds the inputs the quantized stream gives a linear, `W` its original weight, `Q` the stored one, `T` the reference target, `k = 2/n` for `n`
calibration tokens, `e = W - Q`, `c` = `requant.compensation` (0.5):

```
L_i(Q) = k |(W D + c (T - W D) - Q D)_i|^2 = e_i H e_i^T + 2 c e_i . cross_i + c^2 energy_i

H = k D D^T,   cross = k (T - W D) D^T,   energy_i = k |(T - W D)_i|^2
```

Rows are independent. Scales and zero points stay fixed; a move changes one code by up to `num_candidates` steps, and is made only if it lowers `L_i` by more
than the margin.

## 2. The two parts of a mismatch

`T - W D` is what the original weight cannot reproduce from the quantized stream.

| Projection | `T` | own part | incoming part |
| --- | --- | --- | --- |
| inside a branch | `W X` | `W (X - U)` | – |
| attention output | `r - h_hat` | `W (X - U)` | `h - h_hat` |
| dense MLP output | `y - r_hat` | `W (X - U)` | `r - r_hat` |
| gated shared expert | `y - r_hat - Z_hat` | `g W V - g_hat W V_hat` | `(r - r_hat) + (Z - Z_hat)` |
| routed expert | `W U` | – | – |

(`h`, `r`, `y`: block input, state after the attention, block output; `Z`: sum of the routed experts; `g`: gate of the shared expert; hats: quantized stream.)
The *own* part comes from the projection's inputs, the *incoming* part is the error of what its output is added to. A solve fits

```
W D + alpha * own + beta * incoming,     alpha = requant.compensation,   beta = requant.residual_compensation (default: alpha)
```

| Objective | Options |
| --- | --- |
| complete (default) | – |
| other shares | `--requant-compensation ALPHA --requant-residual-compensation BETA` |
| own parts only | `--requant-residual-compensation 0` |
| incoming parts only; projections inside a branch become H-only | `--requant-compensation 0 --requant-residual-compensation BETA` |
| H-only | `--requant-mismatch none` |
| paired outputs everywhere (GPTQ / GPTAQ up to 23 December 2026) | `--requant-reference-scope paired` |

Compensation enters a solve once. With `alpha = beta` the statistics describe the full target and the solver applies `c`: `c` to `cross`, `c^2` to `energy`.
With different shares the statistics already carry them and the solver applies 1. RTN, GPTQ and GPTAQ use the same statistics; GPTAQ's own `alpha` belongs to
Phase 1 and is another number.

## 3. Hyper-connections (Qwen4)

The stream has copies `b`, and an output `o` enters copy `b` as `a_b o` with weights computed before the branch runs. With `u = a_hat / |a_hat|`

```
sum_b |a_hat_b Q V - (end_b - start_hat_b)|^2 = |Q (V |a_hat|) - sum_b u_b (end_b - start_hat_b)|^2 + const
```

so a writer is refined as in section 1 with every token scaled by `|a_hat|` and the difference of the states taken along `u`. The constant, the part of the
difference that no output of this projection reaches, is left out of `L_i`. The parts become

```
own      = (u . a) g W V - |a_hat| g_hat W V_hat
incoming = sum_b u_b (start_b - start_hat_b) + (u . a) Z - |a_hat| Z_hat
```

with `g = g_hat = 1` and without `Z` where the branch has no gate or no routed experts.

## 4. Rotated coordinates

A linear behind an online transform `S` stores `W S^-1` and reads `S (x - m)`. With QuaRot, the default, that is every `down_proj` (R4: `S = H`, `m = 0`)
and every attention output projection (`S = H ⊗ I` across the heads, `m = 0`). All statistics are collected behind the transform, for both streams:
`H' = S H S^T` of the shifted input, `cross' = cross S^T`, `dXXT' = S dXXT S^T`; `T`, `energy` and token weights do not depend on the coordinates of the input.
The objective is the same function of the output, on another grid. A rotation folded into the weights (QuaRot's R1) also rotates the output, and with it both
sides of `T - Q D`. Derivations: [QWEN4_ROTATION_THEORY.md](QWEN4_ROTATION_THEORY.md).

## 5. Token weights

`requant.token_weight: mismatch` (experimental) weighs token `t` of a residual writer with `b / (b + m_t^2)`: `m_t^2` is the mean square of its
mismatch `T - W D` (under hyper-connections of the difference in all copies), `b` the median mean square of the reference end state. A token whose state is far
off counts less. The weight enters `H`, `cross` and `energy` alike.

## 6. H-only refinement and CDQuant

`--requant --requant-mismatch none --requant-strategy parallel_greedy` descends `e H e^T` with the best single move per row and step. That is Algorithm 1 of
[CDQuant](https://arxiv.org/abs/2406.17542) (Nair and Suggala), the same moves in the same order, bit for bit, if a code may move to every level
(`num_candidates` ≥ `2^bits - 1`), every gain is accepted (`min_gain_eps: 0`) and there are at most `d_in` moves (`num_sweeps: 1`); `tests/test_cdquant_correspondence.py`
compares the two. No official implementation was found to compare with.

### Deviations of the usual settings

- a move changes a code by at most two steps (`num_candidates: 2`), not to any level;
- a gain has to exceed `0.2 L_i / d_in` (`min_gain_eps: 0.2`), and a row stops at its first rejected move;
- up to `4 d_in` moves (`num_sweeps: 4`);
- no multiple of the identity is added to `H`;
- scales and first codes come from RTN, GPTQ or GPTAQ with the clip-based scale search on `|w - q|^2.4`.

Results of these settings are therefore labelled *CDQuant-style*.

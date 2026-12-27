# What ReQuant minimises

This page defines the objective, its components and the paper's method, and has the parts one needs to check the mathematics. Solver settings, ablations and
experimental options are in [advanced.md](advanced.md); guarantees, collection order, cost and earlier releases in [phase2_reference.md](phase2_reference.md).

## The objective

For a dense projection with original weight `W`:

```
min_Q  sum_t || (W - Q) x_q,t  +  m_t [ alpha W (x_fp,t - x_q,t)  +  beta (r_fp,t - r_q,t) ] ||^2
```

`x_fp`, `x_q`: the input in the reference and in the quantized stream; `r_fp`, `r_q`: what the output is added to in either stream; `m_t` in {0, 1}: the
cumulative mask. Five components, each with its own setting and place in the code:

| Component | Setting (`quant.requant`) | Paper preset | Code |
| --- | --- | --- | --- |
| Local reconstruction `(W - Q) x_q` | always on; alone with `mismatch: none` | `paired` | `H` in `kernels/hessian.py` |
| Input mismatch `alpha W (x_fp - x_q)` | `compensation` | 0.5 | `dXXT` in `kernels/hessian.py` |
| Residual mismatch `beta (r_fp - r_q)`, at `o_proj` and `down_proj` only | `residual_compensation` (unset: `compensation`) | 0.25 | `calibration/residual_targets.py` |
| Cumulative token mask `m_t` (section 7) | `token_mask`, `token_mask_ratio` | `cumulative`, 0.001 | `kernels/token_mask.py` |
| Search over the integer codes | `strategy` | `parallel_greedy` | `kernels/requant.py` |

Two names that sound alike and are something else: `rotation.online_compensation` is QuaRot's R4, an online Hadamard transform that leaves the function of the
model as it is, and `quant.alpha` is the strength of GPTAQ's correction in Phase 1.

In the sections below `D` = `x_q` over all tokens, and `U` / `X` are the quantized and the reference input of a projection.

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

## 7. Cumulative token mask

A few calibration tokens carry most of the mismatch `D = X_fp - X_q`: massive activations that the quantized stream holds with another
size or at another position. One of them can outweigh thousands of ordinary tokens in `dXXT`. `requant.token_mask: cumulative`
(`--requant-token-mask cumulative`; off by default) leaves them out of the compensation, from the projection where they show up to the end of the model.

For every group of projections that share an input (`q/k/v`, `o`, `gate/up`, `down`), in calibration order:

1. rank the tokens of the **whole** calibration set by `|x_fp - x_q|^2` and select the largest `token_mask_ratio` (0.001) of them. Tokens that are
   masked already take part in the ranking; tokens without any mismatch are never selected. Of equal mismatches the token with the lowest
   `window * seqlen + position` comes first, so neither the calibration batch size nor the number of ranks changes the choice;
2. add them to the mask `M`. With `m_t = 0` for `t` in `M` and 1 otherwise, the target of the group is

   ```
   t_t = W x_q,t + m_t [ alpha W (x_fp,t - x_q,t) + beta s_t ]        s_t = r_fp,t - r_q,t, residual writers only
   ```

   with `alpha = compensation` and `beta = residual_compensation`. `cross` (or `dXXT`) and `energy` are computed from this one target;
3. keep `M` for all later stages and blocks. Projections solved before are not touched.

`H` and the token count keep every token. A masked token contributes `|(W - Q) x_q,t|^2`, the local objective of H-only refinement (section 6); with
all tokens masked the whole problem is that one.

**Why cumulative.** A token that a projection leaves uncompensated keeps its error in the residual stream. With a filter of its own per projection the next writer
receives it in `s_t` and compensates it there after all; on Qwen3-8B that made `beta > 0` harmful (KL 0.127 → 0.143), with the cumulative mask it helps (0.126 → 0.118).

### Settings

```bash
python scripts/run_quantization.py --config configs/w3a16/rtn-requant-token-mask.yaml \
  --pretrained-model /path/to/model --quantized-model-dir outputs/model-w3a16-token-mask
```

The preset resolves to everything that was measured. It names what defines the method (`compensation: 0.5`, `residual_compensation: 0.25`, the mask,
`parallel_greedy`, no transform across the heads) and leaves the rest to the defaults: symmetric weights, clip-scale search, QuaRot R1 + R2 + R4, 4 sweeps,
2 candidate steps, margin 0.2 of the exact row loss. The `config.yaml` in the output directory lists every resolved setting.
`residual_compensation` is not set by the mask: without it, `beta` equals `alpha`.

- RTN + ReQuant with `mismatch: paired`. GPTQ, GPTAQ and the experimental options that weigh tokens or change the target are refused by name, and so are models whose
  residual writers are gated or parallel (gated shared experts, parallel residuals, hyper-connections).
- With several ranks the selection is over the windows of all of them, and every rank has the same mask.
- With `--disk-layerwise` the mask is part of every activation checkpoint, with a checksum. A resumed run continues with the mask of its boundary; a boundary without one is not used.
  Setting and ratio belong to the run identity. Runs without a mask keep the identity they had.
- Memory: one byte per calibration token, and while a group is collected at most `token_mask_ratio` of the rows of its input.

### Measured

W3A16, groups of 128, 512 × 2048 WikiText-2 calibration tokens, one RTX 4090, without the Hadamard transform across the heads. WikiText-2 test, KL to the original model over the full vocabulary:

| Model | Seed | Refinement | PPL | KL |
| --- | --- | --- | --- | --- |
| Qwen3-8B | 0 | H-only (CDQuant-style) | **10.470** | 0.1361 |
| Qwen3-8B | 0 | cumulative token mask | 10.582 | **0.1180** |
| Qwen3-8B | 1 | H-only (CDQuant-style) | **10.440** | 0.1393 |
| Qwen3-8B | 1 | cumulative token mask | 10.557 | **0.1193** |
| Llama-3.1-8B-Instruct | 0 | H-only (CDQuant-style) | 8.381 | 0.1465 |
| Llama-3.1-8B-Instruct | 0 | paired, compensation 0.5, no stream error (`beta = 0`) | 8.051 | 0.1099 |
| Llama-3.1-8B-Instruct | 0 | cumulative token mask | **7.950** | **0.0986** |

On Qwen3-8B the KL is 13–14 % lower than with H-only refinement, and the PPL about 1 % *higher*: which of the two is preferable there depends on what is asked of the model.
The table comes from the experimental code the option was developed with. For seed 0 this implementation repeats both cumulative-mask rows exactly
(10.58151 / 0.118024 and 7.94958 / 0.098635 on the same GPU type), with the same statistics and number of accepted moves in every solve.
Repeated on 27 December 2026 with nothing but the preset and the rule for equal mismatches: the same selections and bit-identical weights, in memory and
after a reload in a new process.
The mask adds no measurable time to paired refinement (64 against 65 s per block on Llama-3.1-8B-Instruct); paired refinement itself takes about twice as long as H-only.

Calibration and test text come from the same corpus. Other bit widths, corpora, mixture-of-experts models and downstream tasks were not measured.

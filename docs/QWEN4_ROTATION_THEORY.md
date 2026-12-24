# Rotating Qwen4: what is impossible, what is exact, what is best

Source of truth: `transformers/models/qwen4_moe/modeling_qwen4_moe.py` (transformers 5.27.1) and the weights of `Qwen4-35B-A3B`.
Every statement marked **[N]** is also checked numerically by `scripts/experiments/qwen4_rotation/theory_check.py` (FP64).

**Result in short**

1. Conventional QuaRot (one offline rotation of the residual stream) cannot be exact on Qwen4. The read gates of the residual connection act on single coordinates; the only orthogonal matrices that pass through them are signed permutations.
2. The obstruction sits on the residual stream and behind elementwise gates. It does not concern a layer that *reads* a gated vector: an online transform between the last elementwise operation and the layer is exact, needs no state, and is shared by all layers that read the same vector.
3. Five online transforms per block cover all quantized layers. Fewer cannot.
4. A Hadamard transform is not the best exact transform there. Within the family `x -> S(x - m)`, with the inverse folded into the weights, the optimum has a closed form that depends neither on the bit width nor on whether weights or activations are quantized: `m` is the mean of the activation and `S = H diag(d)` with `d_j = (norm of weight column j / standard deviation of input j)^(1/2)`. This is strategy **R7**, the one the library now selects for Qwen4.

| Required explanation | Where |
|---|---|
| Why conventional QuaRot fails | Section 2 |
| Which symmetries remain | Section 2, last table |
| Which transformations are exactly equivalent | Section 3 (proofs), `numerical_equivalence.csv` (measurements) |
| Which operations need an online Hadamard transform | Section 3, last part |
| Which strategy gives the best quality | Section 4 (theory), `QWEN4_ROTATION_ABLATION.md` (measurements) |
| Whether the method generalizes | Section 6 |

---

## 1. The forward equations

`B = 4` copies of the stream, `d = 2048`, state `(x_1, ..., x_B)` in R^8192. All products written `⊙` are elementwise.

**Start.** `x_b = E[id]` for every `b`.

**Read** (`Qwen4MoeTextGatedResidual`), once before attention, once before the MLP, once before `lm_head`:

    n_b = x_b (|x_b|²/d + ε)^(-1/2)                 grouped RMSNorm
    h_b = (1 + w_b) ⊙ n_b                           learned scale
    r   = SiLU(W_dn h / B),   g = σ(W_up r)         gate, one value per copy and coordinate
    z   = (1/B) Σ_b g_b ⊙ h_b                       input of the branch
    a   = 2 σ(W_inj h / B)                          one value per copy

**Write:** `x'_b = x_b + a_b F(z)`. The same vector `F(z)` goes to every copy.

**Full attention** (every fourth block). `q_proj z` holds per head a query and a gate `c`; queries and keys are RMS-normalized, rotary embedding on a quarter of each head, a sparse index chosen from `index_qk_proj z`, then

    y = o_proj( concat_heads(A v) ⊙ σ(c) ).

**Gated delta net** (the other 30 blocks). `[q, k, v] = SiLU(conv(in_proj_qkv z))`, `β = σ(in_proj_b z)`, decay from `in_proj_a z`, recurrence `S <- e^decay S + β k (v - Sᵀk)ᵀ`, and

    y = out_proj( w ⊙ RMSNorm(Sᵀq) ⊙ act(in_proj_z z) ).

**Mixture of experts.** `p = softmax(W_router z)`, the eight largest,

    y = Σ_e p_e W_d^e ( SiLU(W_g^e z) ⊙ W_u^e z ) + σ(w_sᵀ z) · W_d^s ( SiLU(W_g^s z) ⊙ W_u^s z ).

**Per-layer n-gram embedding** (second block only): keys and queries with grouped RMSNorm, a sigmoid gate per coordinate and a depthwise convolution, added to the stream before the block.

---

## 2. Why conventional QuaRot fails

QuaRot replaces the stream `x` by `Rx` and folds `R` into every matrix that writes to it and `Rᵀ` into every matrix that reads it. That needs every operation between a write and a read to commute with `R`. RMSNorm without a scale does. A coordinate-wise gate does not.

### Lemma 1 (gates) [N]

*Let `V` be a set of vectors without zero entries such that for `i ≠ j` the ratio `g_i / g_j` is not the same for all `g` in `V`. If `S, R` are invertible and `S diag(g) R⁻¹` is diagonal for all `g` in `V`, then `S` and `R` are a permutation times a diagonal matrix, with the same permutation.*

Proof. The condition is linear in `g`, so it holds on the span of `V`. Fix `v0` in `V`. For every `v` in the span,

    S diag(v/v0) S⁻¹ = [S diag(v) R⁻¹] [S diag(v0) R⁻¹]⁻¹

is diagonal. By the assumption the set of `v` with `v_i/v0_i = v_j/v0_j` is a proper subspace for each pair `i ≠ j`; finitely many of them do not cover the span, so some `v` has pairwise different ratios. For this `v`, `S` conjugates a diagonal matrix with simple spectrum to a diagonal matrix, hence maps every coordinate axis to a coordinate axis. So `S` is monomial, and so is `R = [S diag(v0) R⁻¹]⁻¹ S diag(v0)`. ∎

*Orthogonal and monomial means signed permutation.* A signed permutation moves outliers; it does not spread them.

**The assumption holds for Qwen4.** `g_b = σ(W_up^b r)`. If `σ(u·r)/σ(u'·r)` were constant on an open set of `r`, then everywhere (analytic), with value 1 at `r = 0`, so `u = u'`. As a function of arbitrary states the gate does attain an open set of `r`: `h` fills a product of four ellipsoids, `W_dn` has full row rank, so its image has interior points, and SiLU is locally invertible. So the coordinates are separated exactly if the rows of `W_up` differ. Measured over all 40 blocks: the smallest distance between two rows is 0.020 (attention) and 0.024 (MLP), at median row norms of 1.20 and 1.70. No two rows agree.

**Counterexample.** `R = (1/√2)[[1, 1], [1, -1]]`, `g = (1, 0)`: `R(g ⊙ x) = (x_1, x_1)/√2`, but `g ⊙ Rx = ((x_1 + x_2)/√2, 0)`.

**Size of the error on the real model.** `‖z(Rh) - R z(h)‖ / ‖R z(h)‖` with a Hadamard matrix and the model's own gates is 0.42 to 0.86 for the attention branches and 0.32 to 0.87 for the MLP branches. This is measured on the states of real text, so the obstruction is not a matter of unusual inputs. Ignoring it would not be an approximation; it would be another model.

### Lemma 2 (grouped norm) [N]

*Let `N` be the grouped RMSNorm with `ε > 0`. If `N(Tx) = T' N(x)` for all `x` with linear, invertible `T`, then `T` permutes the copies and rotates each: `(Tx)_b = Q_b x_π(b)` with orthogonal `Q_b`, and `T' = T`.*

Proof. Write `T` in blocks `T_bc`. For a state with only copy `c` nonzero, `T_bc x_c (|T_bc x_c|²/d + ε)^(-1/2) = T'_bc x_c (|x_c|²/d + ε)^(-1/2)`. Small `x_c` give `T'_bc = T_bc`; then `|T_bc x_c| = |x_c|` wherever `T_bc x_c ≠ 0`. By continuity `T_bc` is zero or an isometry. Suppose `T_bc` and `T_bc'` are both isometries. Choose `x_c, x_c'` with `T_bc x_c = T_bc' x_c' = u`: the left side is `2u(4|u|²/d + ε)^(-1/2)`, the right side `2u(|u|²/d + ε)^(-1/2)`. Contradiction. So every row of blocks has one nonzero entry, and invertibility makes this a permutation. ∎

The learned scale `1 + w_b` behind the norm is a fixed diagonal matrix. It joins the gate: Lemma 1 applies to `g_b ⊙ (1 + w_b)`.

### Proposition 3 (write)

The branch provides one vector for all copies: `x'_b = x_b + a_b F(z)`. After a change of coordinates `Q_b` of each copy the branch would have to provide `Q_b F(z)` for each `b`; with one output matrix all `Q_b` must be equal. **Norm and write alone would therefore allow QuaRot's rotation `I_B ⊗ R` with any orthogonal `R`. Together with the read gate only signed permutations remain.** The n-gram layer and the final mixer contain the same kind of gate and give the same restriction.

### Answers to the six questions on symmetries

| Question | Answer |
|---|---|
| Which transformations commute with dynamic gates? | Permutation times diagonal, the same permutation on both sides (Lemma 1). Orthogonal: signed permutations. |
| Which preserve grouped RMSNorm? | A permutation of the copies and one orthogonal matrix per copy (Lemma 2). |
| Which can be folded into static weights? | On the stream: permutations of copies and signed permutations of coordinates. Inside a branch: any invertible diagonal between a linear producer and a linear reader, and the constant `W m` of a centred input. |
| Which need an online operation? | Every transform that mixes coordinates at the input of a layer whose input was formed by an elementwise operation. |
| Which preserve injection and mixing? | `I_B ⊗ R` preserves the injection; with mixing only signed permutations. |
| Which are impossible without changing the function? | An offline rotation of the stream; a folded rotation of values across the sigmoid gate of the attention output; a folded rotation of `u` inside an expert. |

---

## 3. The five candidate strategies

Notation: a layer computes `W x`. For any invertible `S` and any fixed `m`

    W x = (W S⁻¹) · S(x - m) + W m.                                       (*)

This holds for each token separately, whatever produced `x`.

**A. Rotating the persistent stream.** Exact only with an online inverse rotation before each coordinate-dependent operation: store `x̃_b = R x_b`, compute `h_b = (1 + w_b) ⊙ Rᵀ N(x̃_b)`. That is `B` inverse transforms per read, plus one to rotate `z`: five per branch. The same quantized layers see the same rotated inputs and outputs if one instead rotates `z` before the layers and undoes the rotation of the branch output before the injection, which costs two transforms per branch and leaves the stream in its own coordinates. This cheapest exact form is **R1** in the ablation.

**B. Rotating after the mixing.** (*) with `x = z`, for the quantized readers only: `q/k/v_proj`, or `in_proj_{qkv,z,a,b}`, or `gate_proj` and `up_proj` of the shared and all 256 routed experts. They read the same vector, so one transform serves all of them. The router, the shared expert's gate, the sparse-attention indexer, all hyper-connection layers and the n-gram layer keep reading the original `z`. **R2.**

**C. Inside attention.** The folded rotation of values (QuaRot's R2) needs the path from `v` to `o_proj` to act on tokens and heads only. Here the sigmoid gate `σ(c)` acts on coordinates, and `c` depends on the token: Lemma 1 excludes it. In the gated delta net the convolution, SiLU, the RMSNorm's scale and the gate `act(in_proj_z z)` are all coordinate-wise.
Between the last gate and `o_proj` / `out_proj` equation (*) applies. *Prefill and decoding:* keys, values, the convolution window, the recurrent matrix `S`, decay and update gates, rotary embedding and the token index are functions of quantities upstream of this point and stay bit for bit in their original coordinates; the transform maps one token's vector to one token's vector. So the outputs agree for every way of cutting a sequence into prefill and decoding steps, and the cache layout does not change. **R3.**

**D. Inside the experts.** `u = SiLU(W_g z) ⊙ W_u z` is a product of two coordinate-wise functions; `u -> Hu` cannot be folded into `W_g, W_u`. Before `W_d` equation (*) applies with `S = H` of size 512. All routed experts can use the same `H`, so the rows of all tokens and experts form one batch. **R4.**

**E. All of them:** B + C + D, **R6** (**R5** is B + D).

### How many online transforms are needed?

Quantized layers read five different vectors per block: the attention input, the attention output before its projection, the MLP input, `u` of the shared expert, `u` of the routed experts. Each is the result of an elementwise product with a token-dependent factor. By Lemma 1 no graph-preserving change of weights can replace such a vector by anything but a rescaled permutation of itself. So **each of the five needs at least one online operation, and one is enough**, because all readers of a vector share it. The cost is `2048·11 + 4096·12 + 2048·11 + 512·9 + 8·512·9 ≈ 136,000` additions per token and block (`n log₂ n` for size `n`), without a multiplication except one scale.

---

## 4. The best exact transform

Equation (*) leaves `S` and `m` free. Which choice gives the smallest error?

**Model.** Quantize `V = W S⁻¹` and `y = S(x - m)`. A uniform quantizer with a fixed number of levels has a step proportional to the spread of what it quantizes. After a transform that spreads outliers, the entries of a row and the coordinates of an activation have comparable spread, so the error per entry has variance `c_w ‖V‖²/(number of entries)` and `c_a E|y|²/d`, where `c_w, c_a` depend only on the bits. To first order the error of the output is `δV y + V δy` and

    E|δ|² = (c_w + c_a)/d · J(S, m),     J(S, m) = E|S(x - m)|² · ‖W S⁻¹‖_F².

**Weight error and activation error have the same factor `J`.** One transform is therefore best for W4A16, W4A4, W3A8 and every other combination, and it can be fitted once. With several readers `W_c` of one vector, `‖W S⁻¹‖_F²` becomes `Σ_c p_c ‖W_c S⁻¹‖_F²`, with `p_c` the fraction of tokens that reader `c` sees (routing frequency for experts).

**(i) Offset.** `E|S(x - m)|² = tr(S C Sᵀ) + |S(μ - m)|²`, with `μ` the mean and `C` the covariance. The best `m` is `μ`, for every `S`.

**(ii) Rotations.** For orthogonal `S`, `J = tr C · ‖W‖_F²`: in this model all rotations that spread are equally good. A fast Hadamard matrix is as good as any.

**(iii) Rotation times diagonal.** Let `S = H diag(d)`, `s_j` the standard deviation of input `j`, `w_j` the norm of column `j` of `W`. Then `J = (Σ d_j² s_j²)(Σ w_j²/d_j²) >= (Σ s_j w_j)²` by Cauchy–Schwarz, with equality for

    d_j = (w_j / s_j)^(1/2).

The gain over a pure rotation is `(Σ s_j w_j)² / (Σ s_j² Σ w_j²)`, the squared cosine of the angle between the vectors `s` and `w`.

**(iv) Any invertible `S`.** `J^(1/2) = ‖S C^(1/2)‖_F ‖W S⁻¹‖_F >= ‖W C^(1/2)‖_*` (nuclear norm), because `‖AB‖_* <= ‖A‖_F ‖B‖_F`. Equality holds for `SᵀS = C⁻¹ # WᵀW`, the matrix geometric mean, which solves `P C P = WᵀW`. This needs a dense or low-rank product online.

**Check with real quantizers** (min–max grids, synthetic layer, error relative to a pure rotation) [N]:

| | predicted | W4A4 | W4 only | A4 only | W3A8 |
|---|---:|---:|---:|---:|---:|
| rotation, centred | .512 | .481 | .493 | .467 | .513 |
| rotation × diagonal, centred (R7) | .166 | .162 | .157 | .168 | .154 |
| any matrix, centred | .149 | .146 | .140 | .153 | .146 |

**Decision for R7:** (i) + (iii) at every site. The mean costs one subtraction, the scale one multiplication, both in the same GPU kernel as the transform; `W m` is computed once and stored. (iv) with rank 64 lowers the error of the real layers by a few more percent (table in `QWEN4_ROTATION_ABLATION.md`) but costs two more matrix products per site, so it is not used. Two sites allow less work:

* *Input of `down_proj`:* the scale `diag(d)` is moved offline into the rows of `up_proj`, since `d ⊙ (SiLU(a) ⊙ b) = SiLU(a) ⊙ (d ⊙ b)`. Online only `H(u - m)` remains.
* *Routed experts:* a mean per expert would have to be gathered per token. It holds only 3–24 % of the energy of `u`, so the routed experts get scale and rotation but no mean.

### What is known and what is new here

Spreading outliers with Hadamard matrices is QuaRot [1]; learned rotations are SpinQuant [2]. Folding scales into `up_proj` and transforming online before `down_proj` is SmoothRot [3]. Channel scales from weights and activations go back to SmoothQuant [4]; channel offsets to Outlier Suppression+ [5], which uses the middle of the range rather than the mean and no rotation. Learned invertible transforms are AffineQuant [6] and FlatQuant [7]. What this document adds is the exact classification for hyper-connections with coordinate-wise read gates, the count of online transforms, and the closed form for `S = H diag(d)` with offset, together with the observation that the optimum does not depend on the bit widths.

---

## 5. Statistics in the new coordinates [N]

A layer with input `x̃ = S(x - m)` and weight `W̃ = W S⁻¹`. Student inputs are `x_q`, teacher inputs `x_f`, `Δ = x_f - x_q`, token weights `ω`.

| Quantity | original | new coordinates |
|---|---|---|
| Hessian | `H = 2 E[ω x_q x_qᵀ]` | `S H_m Sᵀ`, with `H_m` the same statistic of `x_q - m` |
| Paired input mismatch | `dXXT = 2 E[ω Δ x_qᵀ]` | `S (2 E[ω Δ (x_q - m)ᵀ]) Sᵀ` |
| Cross term with target `T` | `2 E[ω (T - W x_q) x_qᵀ]` | `2 E[ω (T - W x_q)(x_q - m)ᵀ] Sᵀ`; the residual itself is unchanged |
| Energy `K`, token weights `ω` | `E[ω (T - W x_q)²]` | unchanged |
| Row loss | `e H eᵀ + 2 e c + K` | same form with `ẽ = W̃ - Q̃` and the new statistics |

With `m = 0` this is `H' = S H Sᵀ`. The offset `W m` is stored and not quantized; it cancels in `T - W x_q`. Teacher and student use the same `S` and `m`; the difference `Δ` is free of `m`. The teacher's activations are never quantized.

**Writers under hyper-connections.** With gates `a_b` of the student, starting states `s_b`, targets `y_b` and `â = (a_1, ..., a_B)`

    Σ_b |a_b Q v - (y_b - s_b)|² = | Q (v|â|) - Σ_b (a_b/|â|)(y_b - s_b) |² + const.

So a writer is one least-squares problem with input `v|â|` and one target: the gate appears once in the input and once, normalized, in the target. The rotation changes only `v`. Both facts, and the energy, are checked against an independent FP64 implementation in `tests/test_residual_compensation.py` (RTN, GPTQ, GPTAQ × dense, MoE, Qwen4 × eight combinations of the shares α, β, weighting and activation bits).

---

## 6. Other architectures

The rule for any layer is: go upstream from its input to the first operation that is not equivariant.

| Producer of the input | Best exact option |
|---|---|
| Sums, attention over tokens, RMSNorm without scale, one scalar per stream | offline rotation |
| Elementwise gate, activation function, convolution per channel | one online transform |

| Architecture | Residual rotation offline? | Attention output | MLP hidden |
|---|---|---|---|
| Pre-norm transformers (Llama, Qwen3) | yes | folded | online |
| Gated attention, gated delta net (Qwen3-Next, Qwen3.5) | yes | online | online |
| Hyper-Connections, mHC, xHC, GHC [8–11]: one weight per stream | yes, `I_B ⊗ R` | folded or online | online |
| Channel-wise read gates (Qwen4), highway networks | **no** | online | online |

Whether the stream can be rotated is thus decided by one property: whether the mixing weights are scalars per stream or vectors over coordinates. In the second case strategy R7 applies unchanged, because it never touches the stream.

Where the stream can be rotated, online transforms may still be the better choice: a global rotation alone leaves every input behind a gate (attention output, `down_proj`) unmixed. A separate implementation of the same idea without means (`mode: online_hadamard`) gave on Qwen3.5-35B-A3B at W4A4 (RTN) a KL of 0.079, against 0.938 for the global rotation and 3.43 without one ([online_hadamard_rotation.md](online_hadamard_rotation.md), emulated on the CPU).

---

## References

[1] QuaRot, arXiv 2404.00456. [2] SpinQuant, 2405.16406. [3] SmoothRot, 2506.05413. [4] SmoothQuant, 2211.10438. [5] Outlier Suppression+, 2304.09145. [6] AffineQuant, 2403.12544. [7] FlatQuant, 2410.09426. [8] Hyper-Connections, 2409.19606. [9] mHC, 2512.24880. [10] xHC, 2607.14530. [11] GHC, 2611.31350 (its related-work section describes the design used here as "Gated Residual" with channel-wise read gates). Also used: Gated Delta Networks, 2412.06464; Gated Attention for LLMs, 2505.06708; SliceGPT (computational invariance), 2401.15024.

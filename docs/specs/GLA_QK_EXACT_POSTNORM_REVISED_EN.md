# Exact Q/K Integer-Code Selection for the GLA Post-RMSNorm Loss — Revised Derivation

Revision of `GLA_QK_EXACT_POSTNORM_EN.md` (file dated 14 Nov 2026). The work is limited to mathematical verification: no model was run and no repository code was changed. Each statement carries one label: **[P]** formal proof, **[D]** informal derivation or estimate, **[N]** numerical diagnostic on synthetic instances, **[R]** measurement reported in the original and not re-verified here.

## Corrections of 15 Nov 2026

This copy corrects two parts of the revised derivation. The implementation in `auto_quant/kernels/gla_exact.py` follows the corrected text.

1. **(R13) is an upper bound, not a floor of the realized error (Section 9.3).** The bound holds uniformly over the position of the unrounded value. At a fixed value it is not attained for small steps. For FP16 with $y=x=1$ and $0<a<2^{-11}$, $\operatorname{fl}(1+a)=1$, so the deployed increment is zero and its absolute error is exactly $a$, which tends to zero with $a$. A one-ULP jump occurs only when the segment from $y$ to $y+ax$ contains a rounding midpoint. Then the increment is a full spacing however small the step. The earlier sentences that inferred a step-independent floor of $\delta_{r,m}$ from (R13) now state what does follow: any bound that is valid without the deployed values has such a floor. Section 1, item 4 and row 15 of the audit table are corrected to match.
2. **The worked K example (Section 7) now uses realizable targets.** The old targets could not be post-norm outputs. With $D=\operatorname{diag}(1,2)$, $\epsilon=1$ and $d=2$, every output satisfies $\lVert D^{-1}n(o)\rVert^2=\lVert o\rVert^2/(1+\lVert o\rVert^2/2)<2$, but the old target $(2,-2)$ has $\lVert D^{-1}y^\star\rVert^2=5$. The targets are now produced by one explicit full-precision GLA teacher with the same gain, $\epsilon$, recurrence and head mapping. Both consecutive K decisions are recomputed, and the table shows where omitting the cross-column update changes the second decision. All numbers come from 50-digit arithmetic (`scripts/gla_exact_worked_example.py`).

## 1. Outcome

**Central question.** In real arithmetic the answer is yes. For every visit and every legal code, the cached score and the score from an exhaustive forward pass are the same real number (Theorem 1), so the two scorers select the same code, including ties and the threshold test. The price is one direction pass per K coordinate, or one per Q output channel, in place of one forward pass per candidate.

1. **No algebraic error was found in Eqs. (2)–(10) of the original.** Three statements about cost, cache lifetime and certification needed correction (Section 2).
2. **The derivation reduces to two lemmas.** One row and one direction need eight scalars (R1)–(R3). A run whose readouts are affine in the cumulative displacement needs (R4)–(R5). Q is the rank-one case (R7); K is the recurrent case (R8)–(R11).
3. **Cost.** Against exhaustive evaluation the cached scorer saves about a factor $M_\star$ (the number of non-zero candidates) on K and about two orders of magnitude on Q. The packed and the streamed K paths do the same leading work, $(4+3G)\,T\,d$ multiply–adds per column, and no exact reformulation found here lowers it. The revision saves storage, passes and constant factors (Section 8).
4. **Boundary.** If any intermediate before the norm is rounded, the affine identity fails. Any a-priori bound on that failure, one that is valid without the deployed values, cannot shrink with the step. The realized failure at a fixed state does shrink, except when the step crosses a rounding midpoint, which costs a full spacing (Section 9.3). Agreement with a deployed exhaustive scorer can then be certified only outside the band that such a bound leaves undecided. The candidates in that band need direct rescoring (Section 9).

## 2. Audit table

| # | Original | Finding | Revised |
|---|---|---|---|
| 1 | Eq. (2) and the reversal paragraph | Verified **[P][N]**. The exact ranking reverses the tangent ranking only for $\lVert x\rVert^2/d>7\epsilon/128$. | (J) |
| 2 | Eq. (3) | Verified **[P]**. Hypotheses A1–A3 made explicit; the K induction is written out. The recurrence must use the write-masked value, as the original's text (not its formula) says. | (R6), (R8) |
| 3 | Eqs. (4), (6) | Verified **[P]**. Replaced by one difference formula: no subtraction of two losses, no incumbent loss, no $\lVert y^\star\rVert^2$. | (R1)–(R3) |
| 4 | "Eight scalar contractions" | Sufficient, not minimal: six combinations determine the difference, five for a uniform gain. No contraction is saved in general. | Lemma 1(b) |
| 5 | Eq. (7) | Verified **[P]**. It is Eqs. (8)–(9) for rank-one directions, so one proof serves both sides. The triple $(A,B,P)$ is carried between channels: five new contractions per channel, not eight. | (R7) |
| 6 | Eqs. (8), (9) | Verified **[P]**, including every query head on the KV head. | (R4), (R5), (R9) |
| 7 | Eq. (10) | Verified **[P]**. The Grams belong to the token, not the row. Off-diagonal entries cost nothing beyond the diagonal. | (R10) |
| 8 | Tile-exit scan | Verified **[P]**. A separate scan is unnecessary: K also carries one pending scalar per token, applied inside the next scan. | (R11) |
| 9 | Streamed K path | Verified **[P]**. As written it recomputes eight contractions per row and replays the direction after an acceptance. Three per row plus two per token suffice, with no replay pass. | §8 |
| 10 | "Small-tile default", $b=1$ | **Misleading.** The next column of the same channel already depends on the refreshed readout, so nothing can be deferred, and the acceptance cost is $(2+2G)\,T\,d$, not $O(Rb)$. Counter-example in §7. | §8.2 |
| 11 | Cost table | Packed and streamed K have the same leading term; the table hid this. | §8.1 |
| 12 | Invalidation rules | Correct but coarse. Sharpened: the K directions and Grams never expire, and $(A,B,P)$ never needs rebuilding. | §6.3 |
| 13 | Eq. (5), ties, threshold | Verified **[P]** for real arithmetic; tie cases listed. | Theorem 1 |
| 14 | Interval for deployed arithmetic | Bound verified **[P]**. The decision rule was incomplete: an interval for "the winning difference" decides nothing while the winner is uncertain. Rescoring set stated. | (R12), Prop. 3 |
| 15 | "Rounding … can change candidate ordering" | Made quantitative. The a-priori bound (R13) on the increment error does not shrink with the step. The realized error at a fixed state does, until a step crosses a rounding midpoint (corrected 15 Nov 2026). Two explicit counter-examples. | (R13), §9.3 |
| 16 | — | Added: with rounding at the projection only, the Q scorer stays exact if the step is the rounded projection change. | (R14) |
| 17 | Notation | Overloaded symbols removed ($h$, $u$, $b$, $d$, $e$, $\eta$, $n$). | §3 |

## 3. Setting, assumptions and notation

One Gated Linear Attention layer is optimised at a time. The teacher and the student each run on their own frozen input stream over the calibration windows. Only the integer codes of the student's Q and K projections are edited. For one KV head with state $S_t\in\mathbb R^{d_k\times d}$,

$$
S_t=\operatorname{diag}(\alpha_t)S_{t-1}+k_tv_t^\top,\qquad
o_{t,h}=\rho_h\,S_{t,\mathrm{kv}(h)}^\top q_{t,h},\qquad q_{t,h}=W_Q^{(h)}x_t,\quad k_t=W_Kx_t .
$$

Here $v_t$ is the value vector after the deployed write mask, and $\mathrm{kv}(h)$ is the KV head read by query head $h$. Let $r$ index window, token and query head. The head RMSNorm has gain $D_r=\operatorname{diag}(w_r)$ and $\epsilon_r>0$; write $W_r=D_r^2$ and $c_r=D_ry_r^\star$ for the teacher target $y_r^\star$. With a fixed mask $\mu_r\ge 0$ and a fixed $C>0$,

$$
s_r(o)=\sqrt{\epsilon_r+\lVert o\rVert^2/d},\qquad n_r(o)=D_ro/s_r(o),\qquad
F=\frac1C\sum_r\mu_r\lVert n_r(o_r)-y_r^\star\rVert^2 .
\tag{R0}
$$

The conventions for $C$ are those of the original: $C=\sum_r\mu_r\lVert y_r^\star\rVert^2$ for pooled relative error, $C=\sum_r\mu_r d$ for per-element error, chosen once and kept fixed.

A visit moves one stored weight. For the integer code $N$ and a legal offset $m\in\mathcal M$ (with $0\in\mathcal M$), the displacement is $a_m=w_{\rm stored}(N+m)-w_{\rm stored}(N)$, computed from the decoded stored values. The selection rule is Eq. (5) of the original:

$$
m^\star\in\arg\min_{m\in\mathcal M}\Delta F(m),\qquad\text{commit only if }\Delta F(m^\star)<-\tau,\quad\tau\ge 0 .
\tag{S}
$$

**Assumptions.**

- **A1, affine sides.** Nothing nonlinear lies between the Q/K projections and the readout. Upstream GLA satisfies this by default; a feature map or `use_short_conv` breaks it.
- **A2, frozen streams.** Inputs, values, gates, write mask, initial states and targets do not depend on the Q/K codes. A weight-dependent initial state must contribute its own response.
- **A3, one run.** A run edits one output channel of one projection. Everything else is fixed during the run.
- **A4.** $\epsilon_r>0$.
- **A5, arithmetic.** Sections 4–8 use real arithmetic. Section 9 treats floating point.

**Notation changed from the original.**

| Revised | Original | Meaning |
|---|---|---|
| $g,\ g^W$ | $g,h$ (K); $\gamma,\gamma_W$ (Q) | $u^\top o$, $u^\top Wo$ for a direction $u$ |
| $p$ | $p$ (K); $\pi$ (Q) | $u^\top c$ |
| $\Gamma,\ \Gamma^W$ | $\Gamma,\Lambda$ (K); $\beta,\beta_W$ (Q) | $u^\top u$, $u^\top Wu$ |
| $\theta\in\mathbb R^b$ | $u$ (tile) | cumulative displacements of a run |
| $U_{t,j}$ | $b_{t,j}$ | state response of column $j$ |
| $\varphi_t^L,\ \psi_t^L$ | $d_t^L,\ e_t^L$ | auxiliaries of the Gram recurrence |
| $\omega,\ E_m$ | $\eta$ (interval) | error radii |

### Why the exact loss is needed

The original reports **[R]**, for GLA-340M from a GPTQ W3A16 checkpoint, held-out post-norm relative squared errors of 0.00510 (independent ReQuant) and 0.55773 (pre-norm refinement) at layer 0. With the teacher-linearised objective, the error on the calibration data itself rose from 0.0290 to 0.7909 at layer 0 and from 0.00263 to 0.63095 at layer 2. Sign reversals, near-zero outputs, stale caches and rounding remain hypotheses for these increases.

The geometric mechanism is verified **[P][N]**. The Jacobian of $n$ is

$$
J(x)=D\left[\frac{I}{s(x)}-\frac{xx^\top}{d\,s(x)^3}\right],
\tag{J}
$$

with radial slope $\epsilon/s^3$ and tangential slopes $1/s$ before the gain. A frozen tangent therefore prices the reversal $x\mapsto -x$ at $4(\epsilon/s(x)^2)^2$ while its exact relative error is $4$. Against teacher $x$ with the same gain and $\epsilon$, the tangent prefers the student $-x$ (cost $4(\epsilon/s^2)^2$) to the student $4x$ (cost $9(\epsilon/s^2)^2$), whose exact error is $(4s(x)/s(4x)-1)^2$. The exact loss ranks them the other way exactly when $\lVert x\rVert^2/d>7\epsilon/128$, and the exact error of $4x$ tends to zero as this ratio grows.

## 4. One row, one direction

**Lemma 1 [P].** Fix a row (index dropped) with readout $o$ and a direction $u$. Define the state scalars $A=\lVert o\rVert^2$, $B=o^\top Wo$, $P=c^\top o$, $\sigma=\epsilon+A/d$, and the direction scalars $g=u^\top o$, $g^W=u^\top Wo$, $p=u^\top c$, $\Gamma=\lVert u\rVert^2$, $\Gamma^W=u^\top Wu$. Then for every real $a$

$$
A(a)=A+2ag+a^2\Gamma,\qquad B(a)=B+2ag^W+a^2\Gamma^W,\qquad P(a)=P+ap,
\tag{R1}
$$

$$
\lVert n(o+au)-y^\star\rVert^2=\Phi\big(A(a),B(a),P(a)\big)+\lVert y^\star\rVert^2,\qquad
\Phi(A,B,P)=\frac{B}{\epsilon+A/d}-\frac{2P}{\sqrt{\epsilon+A/d}} .
\tag{R2}
$$

With $\Delta A=2ag+a^2\Gamma$, $\Delta B=2ag^W+a^2\Gamma^W$, $\Delta P=ap$ and $x=\Delta A/(d\sigma)$, the exact loss difference is

$$
\boxed{\;
\Delta\ell(a)=\frac{\Delta B-xB}{\sigma(1+x)}
-\frac{2}{\sqrt\sigma}\cdot\frac{\Delta P-xP/\big(1+\sqrt{1+x}\big)}{\sqrt{1+x}},
\qquad 1+x=\frac{\sigma(a)}{\sigma}\ge\frac{\epsilon}{\sigma}>0 .\;}
\tag{R3}
$$

*Proof.* Expanding the square gives $\lVert Do\rVert^2/s^2-2\,y^{\star\top}Do/s+\lVert y^\star\rVert^2$, which is (R2) because $s^2=\sigma$. Bilinearity gives (R1). Subtracting, $(B+\Delta B)/(\sigma(1+x))-B/\sigma=(\Delta B-xB)/(\sigma(1+x))$, and $(P+\Delta P)/\sqrt{\sigma(1+x)}-P/\sqrt\sigma=[\Delta P+P(1-\sqrt{1+x})]/\sqrt{\sigma(1+x)}$ with $1-\sqrt{1+x}=-x/(1+\sqrt{1+x})$. Finally $\sigma(1+x)=\epsilon+\lVert o+au\rVert^2/d\ge\epsilon$. $\blacksquare$

**(a) Relation to the original.** (R1)–(R2) are Eqs. (4) and (6). (R3) is the same number written as a difference. It needs one square root per candidate, never evaluates the incumbent loss, and equals the original residual form $2e^\top\delta y+\lVert\delta y\rVert^2$, because $n(o+au)=(1+x)^{-1/2}\,(n(o)+aDu/s)$. In FP32 on a synthetic instance ($d=256$, residual 7 % of the target) **[N]**, subtracting two values of $\Phi$ gave the summed score with relative error 0.4 for an increment of 0.02 % of the readout norm, whereas (R3) gave $2\times10^{-6}$.

**(b) Sufficient statistics and redundancy.** The eight scalars $(A,B,P;\,g,g^W,p;\,\Gamma,\Gamma^W)$ determine $\Delta\ell(a)$ for all $a$: three for the state, three linear in the direction, two quadratic. They are sufficient but not minimal. The difference is invariant under a common rescaling of $\sigma$, and under $(B,g^W,\Gamma^W)\mapsto(B+t\sigma,\;g^W+tg/d,\;\Gamma^W+t\Gamma/d)$, which shifts every candidate loss by $t$. Six combinations remain, and the theorem audit showed that six are necessary for statistics that must serve arbitrary displacements (Section 11). This saves no contraction, because $\sigma$, $g$ and $\Gamma$ are needed in any case; it can save two stored scalars per row in a Q cache. For a uniform gain $W=w^2I$ the weighted scalars are multiples of the unweighted ones and five scalars $(A,P,g,p,\Gamma)$ suffice.

**(c) Conditioning [D].** Two cancellations remain. The two terms of (R3) partly cancel when the residual $e=n(o)-y^\star$ is small, by a factor of order $\lVert n\rVert/\lVert e\rVert$ that does not grow as $a\to0$; FP64 scalars make this harmless, and in FP32 the products $e^\top Do$, $e^\top Du$ can be contracted from the residual vector instead of $P$, $p$. The other is inside $\Delta A$, when a candidate nearly cancels the readout. The relative error of $1+x$ is then amplified by at most $\chi=(\sqrt A+\lvert a\rvert\sqrt\Gamma)^2/(d\,\sigma(a))$. Recompute a row from its vectors when $\chi$ times the working unit round-off exceeds the tolerance. The Cauchy–Schwarz bound $A(a)\ge(\sqrt A-\lvert a\rvert\sqrt\Gamma)^2$ is a safe clamp.

## 5. A run of coordinates

**Lemma 2 [P].** Suppose that during a run every affected row satisfies $o_r(\theta)=o_r^0+V_r\theta$, with $V_r\in\mathbb R^{d\times b}$ fixed and $\theta\in\mathbb R^b$ the cumulative displacements. Keep per row the triple $(A,B,P)$, the vectors $g=V^\top o$, $g^W=V^\top Wo$, $p=V^\top c$ and the Grams $\Gamma=V^\top V$, $\Gamma^W=V^\top WV$. Then:

1. A candidate $a_m$ at column $j$ is Lemma 1 with the scalars $(g_j,g^W_j,p_j,\Gamma_{jj},\Gamma^W_{jj})$:
$$
\Delta F(j,m)=\frac1C\sum_{r\ \text{affected}}\mu_r\,\Delta\ell_r(a_m).
\tag{R4}
$$
2. Committing $a_\star$ at column $j$ updates, in this order,
$$
(A,B,P)\leftarrow\big(A(a_\star),B(a_\star),P(a_\star)\big),\qquad
g\leftarrow g+a_\star\Gamma e_j,\qquad g^W\leftarrow g^W+a_\star\Gamma^We_j,\qquad\theta_j\leftarrow\theta_j+a_\star ,
\tag{R5}
$$
and leaves $p$, $\Gamma$, $\Gamma^W$ unchanged. A rejected code changes nothing.

*Proof.* The direction of column $j$ is $Ve_j$. Substituting $o+a_\star Ve_j$ gives $V^\top(o+a_\star Ve_j)=g+a_\star\Gamma e_j$, and likewise with $W$. $\blacksquare$

(R4)–(R5) are Eqs. (8)–(9) of the original. An off-diagonal entry $\Gamma_{lj}$ is read only if column $j$ was accepted before column $l$ is visited.

**A cheap guard [P][N].** By Cauchy–Schwarz a valid cache satisfies $g_j^2\le A\,\Gamma_{jj}$ and $(g^W_j)^2\le B\,\Gamma^W_{jj}$. In the counter-example audit this test exposed a missing cross-column update in 293 of 300 models. It cannot detect a stale cache that is self-consistent.

## 6. The two sides

### 6.1 Q: every column of one output channel shares a direction

**Proposition Q [P].** Assume A1–A3 for a run in output channel $i$ of query head $h$, and let $\xi_t$ collect the inputs of the visited columns. Then

$$
o_r(\theta)=o_r^0+\eta_r z_r,\qquad z_r=\rho_h\,S_{t,\mathrm{kv}(h)}^\top e_i,\qquad \eta_r=\xi_t^\top\theta=\sum_j\theta_jx_{t,j} .
\tag{R6}
$$

*Proof.* By A1, $\delta q_{t,h}=(\xi_t^\top\theta)\,e_i$. By A2–A3 the state is unchanged, so $\delta o_{t,h}=\rho_hS^\top\delta q_{t,h}$. $\blacksquare$

Hence $V_r=z_r\xi_t^\top$ has rank one and Lemma 2 collapses to scalars. Let $(g_z,g_z^W,p_z,\Gamma_z,\Gamma_z^W)$ be the direction scalars of $z_r$ at the anchor and $(A^0,B^0,P^0)$ the anchor triple. Then

$$
\Delta F_Q(j,m)=\frac1C\sum_r\mu_r\big[f_r(\eta_r+a_mx_{t,j})-f_r(\eta_r)\big],\qquad \eta_r\leftarrow\eta_r+a_\star x_{t,j}\ \text{on commit},
\tag{R7}
$$

with $f_r(v)=\Phi_r(A^0+2vg_z+v^2\Gamma_z,\;B^0+2vg_z^W+v^2\Gamma_z^W,\;P^0+vp_z)$. This is Eq. (7) of the original. Each bracket is evaluated by (R3) along $z_r$ with step $a_mx_{t,j}$, from the state at $\eta_r$, where the current products are $g_z+\eta_r\Gamma_z$ and $g_z^W+\eta_r\Gamma_z^W$.

**Numerical form [N].** Evaluate from the current state, not from a distant anchor: after each commit update $(A,B,P,g_z,g_z^W)$ by (R5) with the step $a_\star x_{t,j}$. In an extreme FP32 test of the counter-example audit, the anchored polynomial lost all accuracy once the readout had shrunk to $2^{-12}$ of its anchor (median relative error 0.45, against $6\times10^{-5}$ after re-anchoring).

**Why one scalar per token suffices.** The column index enters only through the scalar $x_{t,j}$ multiplying $e_i$, so the direction depends on $(t,h,i)$ and not on $j$. The row loss is then a function of the single number $\eta_r$. An output channel belongs to one query head, so the rows of the run are indexed by the token alone.

**When it fails.** Two channels $i\ne i'$ of the same head move the readout along two different state rows. A joint run would need one shift per channel and the products $z_{r,i}^\top z_{r,i'}$, a $d_k\times d_k$ Gram per token. The proposition also fails if K changes during the run, or if A1 fails.

### 6.2 K: recurrent directions and shared heads

**Proposition K [P].** Assume A1–A3 for a run in key channel $i$ of one KV head, with $\xi_t=x_{t,J}$ for the tile $J$ of $b$ columns. Then $\delta S_t=e_i\zeta_t^\top$ with

$$
\zeta_t=\alpha_{t,i}\zeta_{t-1}+(\xi_t^\top\theta)\,v_t,\quad\zeta_0=0,\qquad\text{so}\qquad
\zeta_t=U_t\theta,\quad U_t=\alpha_{t,i}U_{t-1}+v_t\xi_t^\top,\quad U_0=0,
\tag{R8}
$$

and for every query head $h$ reading this KV head, $o_r(\theta)=o_r^0+\kappa_rU_t\theta$ with $\kappa_r=\rho_hq_{t,h,i}$.

*Proof.* By A1, $\delta k_t=(\xi_t^\top\theta)e_i$. If $\delta S_{t-1}=e_i\zeta_{t-1}^\top$, then $\delta S_t=\operatorname{diag}(\alpha_t)e_i\zeta_{t-1}^\top+(\xi_t^\top\theta)e_iv_t^\top=e_i\zeta_t^\top$, because $\operatorname{diag}(\alpha_t)e_i=\alpha_{t,i}e_i$. Linearity in $\theta$ gives $\zeta_t=U_t\theta$. The readout change is $\rho_h\,\delta S_t^\top q_{t,h}=\rho_hq_{t,h,i}\,\zeta_t$. $\blacksquare$

Column $j$ of $U_t$ is $U_{t,j}=\sum_{u\le t}\big(\prod_{l=u+1}^t\alpha_{l,i}\big)x_{u,j}v_u$. It mixes the earlier inputs of that column with the earlier values, so two columns are in general no longer parallel after the second write. This is the difference from Q.

**Shared factors.** Since $V_r=\kappa_rU_t$, Lemma 2 applies with

$$
g_r=\kappa_rU_t^\top o_r,\quad g^W_r=\kappa_rU_t^\top W_ho_r,\quad p_r=\kappa_rU_t^\top c_r,\qquad
\Gamma_r=\kappa_r^2K_t^I,\quad\Gamma^W_r=\kappa_r^2K_t^{W_h},\qquad K_t^L=U_t^\top LU_t .
\tag{R9}
$$

The score (R4) sums over the rows of every query head on the KV head. After a commit, (R5) is applied to each of those rows with its own $\kappa_r^2$ and the same Gram column. The Grams belong to the token: the $G$ heads share $K_t^I$, and share $K_t^W$ whenever they share the gain. In upstream GLA the head norm has a single gain vector, so one weighted Gram serves all heads.

**Gram recurrence [P].** For symmetric $L$, with $\varphi_t^L=U_{t-1}^\top Lv_t$ and $\psi_t^L=v_t^\top Lv_t$ computed before $U_{t-1}$ is overwritten,

$$
K_t^L=\alpha_{t,i}^2K_{t-1}^L+\alpha_{t,i}\big(\varphi_t^L\xi_t^\top+\xi_t\varphi_t^{L\top}\big)+\psi_t^L\,\xi_t\xi_t^\top .
\tag{R10}
$$

This is Eq. (10). The vector $\varphi_t^L$ costs $b$ inner products, the same as the $b$ diagonal energies computed directly, so the off-diagonal entries are free.

**Pending displacement [P].** Let $\delta k_t=\xi_t^\top\theta$. Then (R8) is the original tile-exit recurrence, and

$$
k_{t,i}=k_{t,i}^0+\delta k_t,\qquad S_t^\top e_i=(S_t^0)^\top e_i+\zeta_t,\qquad o_r=o_r^0+\kappa_r\zeta_t,\qquad
\delta k_t\leftarrow\delta k_t+a_\star x_{t,j}\ \text{on commit}.
\tag{R11}
$$

The committed state of a K run is therefore also carried by one scalar per token. It reaches the readout through the gate recurrence, whereas the Q shift acts pointwise. The key changes at every position; the write mask acts on the write, through $v_t$. Before the next K column only the readouts must be current; the key and the state row are first needed by a Q run on the same heads.

### 6.3 Cache lifetime

These rules replace the coarser statements of the original **[P]**.

- $U_t$, $K_t^I$ and $K_t^W$ depend only on inputs, values, gates and masks. No Q or K commit invalidates them.
- $(A,B,P)$ never needs rebuilding. Every commit updates it exactly by (R1), on exactly the rows it moves.
- A K commit in channel $i$ changes state row $i$ of that KV head only. It changes $z_r$ for Q channel $i$ of each query head on that KV head. It also changes the readout products $g$, $g^W$ of every other cache on those heads' rows. The direction-only scalars $(p_z,\Gamma_z,\Gamma_z^W)$ of Q channels $i'\ne i$ stay valid.
- A Q commit in channel $i$ of head $h$ changes $\kappa_r$ for K channel $i$ on the rows of head $h$, hence $p_r$ and the prefactors $\kappa_r^2$ there. It changes $g$, $g^W$ on the rows of head $h$ in every K channel of $\mathrm{kv}(h)$. Rows of other heads are untouched.
- A commit in another Q channel of the same head changes $(g_z,g_z^W)$ only, apart from the triple that the commit itself updates. A commit in another head changes nothing.

## 7. Worked example: two K edits in different columns

Corrected 15 Nov 2026. The targets of the earlier version were not post-norm outputs (see *Corrections*). Every target below is the output of one explicit full-precision GLA teacher, and every number is printed and asserted by `scripts/gla_exact_worked_example.py` (50-digit arithmetic; six or seven digits shown).

**Instance.** $d=2$, $D=\operatorname{diag}(1,2)$ so $W=\operatorname{diag}(1,4)$, $\epsilon=1$, $C=1$, $\mu_r=1$, $\rho=1$, $\tau=0$. One KV head with one key channel ($d_k=1$) and $S_0=0$, read by two query heads a and b, so $\mathrm{kv}(a)=\mathrm{kv}(b)$. Two tokens with $\alpha_2=\tfrac12$ ($\alpha_1$ is irrelevant because $S_0=0$), values $v_1=(1,0)$, $v_2=(0,1)$ and inputs $x_1=(2,2)$, $x_2=(1,-1)$ over the columns $j=1,2$. The query weights are $W_Q^{(a)}=(\tfrac34,-\tfrac14)$ and $W_Q^{(b)}=(\tfrac34,-\tfrac54)$ for teacher and student alike, so $q_{1,a}=q_{2,a}=1$, $q_{1,b}=-1$, $q_{2,b}=2$ and $\kappa_r=q_r$. The student key weights are $(-1,-1)$, with legal displacements $\{-\tfrac12,0,\tfrac12\}$ in both columns.

**Teacher.** The teacher runs the same recurrence, head mapping, gain and $\epsilon$ with key weights $W_K^\star=(1,\tfrac12)$. Then $k_1^\star=3$, $k_2^\star=\tfrac12$, $S_1^\star=(3,0)$ and $S_2^\star=\tfrac12S_1^\star+\tfrac12v_2=(\tfrac32,\tfrac12)$. The readouts $o^\star_r=q_rS_t^\star$ and targets $y_r^\star=n(o_r^\star)$ are

| Row | $o^\star$ | $s(o^\star)$ | $y^\star$ | $c=Dy^\star$ |
|---|---|---|---|---|
| (1,a) | $(3,0)$ | $\sqrt{11/2}$ | $(3\sqrt{22}/11,\,0)=(1.279204,\,0)$ | $(1.279204,\,0)$ |
| (1,b) | $(-3,0)$ | $\sqrt{11/2}$ | $(-1.279204,\,0)$ | $(-1.279204,\,0)$ |
| (2,a) | $(\tfrac32,\tfrac12)$ | $\tfrac32$ | $(1,\,\tfrac23)$ | $(1,\,\tfrac43)$ |
| (2,b) | $(3,1)$ | $\sqrt6$ | $(\sqrt6/2,\,\sqrt6/3)=(1.224745,\,0.816497)$ | $(1.224745,\,1.632993)$ |

**Directions and Grams, from (R8) and (R10).** These depend only on the student's inputs, values and gates. $U_{1,1}=U_{1,2}=(2,0)$, and $U_2=\tfrac12U_1+v_2\xi_2^\top$ gives $U_{2,1}=(1,1)$, $U_{2,2}=(1,-1)$.

$$
K_1^I=K_1^W=\begin{pmatrix}4&4\\4&4\end{pmatrix},\qquad
K_2^I=\begin{pmatrix}2&0\\0&2\end{pmatrix},\qquad
K_2^W=\begin{pmatrix}5&-3\\-3&5\end{pmatrix}.
$$

At token 2 the two directions are orthogonal, yet their gain-weighted product is $-3$.

**Anchor statistics.** The student keys are $-4$ and $0$, the state rows $(-4,0)$ and $(-2,0)$, and $F=25.948315$.

| Row | $\kappa$ | $o$ | $A$ | $B$ | $P$ | $g$ | $g^W$ | $p$ |
|---|---|---|---|---|---|---|---|---|
| (1,a) | 1 | $(-4,0)$ | 16 | 16 | $-12\sqrt{22}/11=-5.116817$ | $(-8,-8)$ | $(-8,-8)$ | $(2.558409,\,2.558409)$ |
| (1,b) | $-1$ | $(4,0)$ | 16 | 16 | $-5.116817$ | $(-8,-8)$ | $(-8,-8)$ | $(2.558409,\,2.558409)$ |
| (2,a) | 1 | $(-2,0)$ | 4 | 4 | $-2$ | $(-2,-2)$ | $(-2,-2)$ | $(\tfrac73,\,-\tfrac13)$ |
| (2,b) | 2 | $(-4,0)$ | 16 | 16 | $-2\sqrt6=-4.898979$ | $(-8,-8)$ | $(-8,-8)$ | $(7\sqrt6/3,\,-\sqrt6/3)=(5.715476,\,-0.816497)$ |

**Edit 1, column 1.** By (R4), $\Delta F(-\tfrac12)=+2.597902$ and $\Delta F(+\tfrac12)=-2.857406$; both agree with direct substitution to $10^{-45}$. The code $+\tfrac12$ is committed and $F=254/11=23.090909$. With weights $(-\tfrac12,-1)$ the keys are $-3$ and $\tfrac12$, the state rows $(-3,0)$ and $(-\tfrac32,\tfrac12)$, and the four readouts give the triples $(9,9,-9\sqrt{22}/11)$, $(9,9,-9\sqrt{22}/11)$, $(\tfrac52,\tfrac{13}4,-\tfrac56)$, $(10,13,-5\sqrt6/6)$, with $-9\sqrt{22}/11=-3.837613$ and $-5\sqrt6/6=-2.041241$. (R1) gives the same triples.

**Commit, by (R5) and (R9).** The column-2 products receive $a_\star\kappa_r^2K_{t,21}$. The vector $p$ does not change.

| Row | $g_2$ | $g^W_2$ |
|---|---|---|
| (1,a), (1,b) | $-8+\tfrac12\cdot4=-6$ | $-8+\tfrac12\cdot4=-6$ |
| (2,a) | $-2+\tfrac12\cdot0=-2$ | $-2+\tfrac12\cdot(-3)=-\tfrac72$ |
| (2,b) | $-8+\tfrac12\cdot4\cdot0=-8$ | $-8+\tfrac12\cdot4\cdot(-3)=-14$ |

These equal $\kappa_rU_{t,2}^\top o_r$ and $\kappa_rU_{t,2}^\top Wo_r$ recomputed from the new readouts.

**Edit 2, column 2.** The table gives the candidate triples $(A,B,P)$ at $a=+\tfrac12$ and the total scores. Here $-2.558409=-6\sqrt{22}/11$ and $-2.449490=-\sqrt6$.

| | (1,a) | (1,b) | (2,a) | (2,b) | $\Delta F(-\tfrac12)$ | $\Delta F(+\tfrac12)$ | Selected |
|---|---|---|---|---|---|---|---|
| Cached, (R4) after (R5) | $(4,4,-2.558409)$ | $(4,4,-2.558409)$ | $(1,1,-1)$ | $(4,4,-2.449490)$ | $+1.063142$ | $-1.170592$ | $+\tfrac12$ |
| Direct substitution, weights $(-\tfrac12,-\tfrac12)$ | $(4,4,-2.558409)$ | $(4,4,-2.558409)$ | $(1,1,-1)$ | $(4,4,-2.449490)$ | $+1.063142$ | $-1.170592$ | $+\tfrac12$ |
| Stale: $g_2$, $g^W_2$ not updated | $(2,2,-2.558409)$ | $(2,2,-2.558409)$ | $(1,\tfrac52,-1)$ | $(4,10,-2.449490)$ | $-0.216544$ | $+2.490622$ | $-\tfrac12$ |

The exact scorers commit $+\tfrac12$ and reach $F=21.920317$. The stale scorer commits $-\tfrac12$, whose true difference is $+1.063142$, so $F$ rises to $24.154051$.

**Where the omitted cross-column update changes the result.** The per-row differences show it:

| | (1,a) | (1,b) | (2,a) | (2,b) |
|---|---|---|---|---|
| Exact, $a=-\tfrac12$ | $+0.279898$ | $+0.279898$ | $+0.442855$ | $+0.060490$ |
| Stale, $a=-\tfrac12$ | $+0.127068$ | $+0.127068$ | $+0.014284$ | $-0.484965$ |
| Exact, $a=+\tfrac12$ | $-0.621562$ | $-0.621562$ | $-0.255896$ | $+0.328427$ |
| Stale, $a=+\tfrac12$ | $-0.290955$ | $-0.290955$ | $+0.744104$ | $+2.328427$ |

At token 1 both cross terms are stale, because $K^I_{1,21}=K^W_{1,21}=4$: the stale $A$ and $B$ are 2 instead of 4. At token 2 the stale $A$ happens to be right because $K^I_{2,21}=0$, while the stale $B$ is wrong because $K^W_{2,21}=-3$. With a non-uniform gain the two cross terms are independent. The token-2 rows decide the outcome. With stale products on the token-1 rows alone, the scores are $+0.757482$ and $-0.509378$, and $+\tfrac12$ is still committed. With stale products on the token-2 rows alone, they are $+0.089116$ and $+1.829408$, and the incumbent is kept. On the token-2 rows only $B$ is stale, so each row's error is exactly $2a\,(g^W_{2,\mathrm{stale}}-g^W_2)/\sigma(a)$. At $a=+\tfrac12$ this is $1.5/1.5=1$ for (2,a) and $6/3=2$ for (2,b). At $a=-\tfrac12$ it is $-1.5/3.5$ and $-6/11$, a combined $-0.974026$. The Cauchy–Schwarz guard of Section 5 flags the stale token-1 rows ($g_2^2=64>A\,\Gamma_{22}=36$), but not the token-2 rows ($4\le5$ and $4\le\tfrac{65}4$ for (2,a); $64\le80$ and $64\le260$ for (2,b)). So the guard misses exactly the rows that change the decision. With tiles of width one the same stale products arise if the next column is contracted against readouts that were not refreshed.

## 8. Cost and cheaper exact formulations

**Conventions.** One MA is one multiplication with at most one addition. $Wv_t$ and $Wo_r$ are kept resident, so refreshing a readout costs $2d$. $T$ counts the state-update positions of the KV head over all windows, $G$ the query heads per KV head, $R=GT$ the affected rows, $b$ the tile width, $M_\star\le M-1$ the distinct non-zero legal displacements, and $p_{\rm acc}$ the fraction of visits that commit. Rows with $\mu_r=0$ need no statistics, although the recurrence still passes through them. All counts are leading-order estimates **[D]**. An instrumented implementation in the counter-example audit reproduced the leading terms, for example $9.95\,Tdb$ for the packed build at $G=2$ against the predicted $10\,Tdb$ **[N]**.

### 8.1 The leading K term is the same on every exact path

Per token and column, a K run needs the direction recurrence ($2d$), the two vectors $\varphi^I,\varphi^W$ or equivalently the two energies ($2d$), and three mixed products per head ($3Gd$). The total is $(4+3G)\,d$ for the packed tile and for the streamed direction alike. A uniform gain lowers it to $(3+2G)\,d$.

No exact reformulation examined here lowers this term, and no lower bound is claimed. The attempts were:

- *Adjoint scan.* It gives $\sum_rw_r\,g_{r,j}$ for all columns at once, but (R3) is nonlinear in each row's products, so the exact score needs them row by row.
- *Lazy Gram.* The diagonal energies alone cost as much as $\varphi^L$, so nothing is saved, and an acceptance would need a replay of the whole tile.
- *Token-pair form* $U_{t,j}^\top y=\sum_{u\le t}(\prod\alpha)\,x_{u,j}\,v_u^\top y$. It costs about $\tfrac32TL$ per column for window length $L$, which is more than $(4+3G)Td$ once $L>\tfrac23(4+3G)d$.
- *Scalar recurrences for the mixed products through the state rows.* Exact, but cheaper only if $3(3+G)\,d_k<(3G-1)\,d$, that is $d_k<d/6$ for $G=1$.
- *One direction shared by several key channels.* This would make K behave like Q, but it requires identical gates across those channels, which GLA does not have.

### 8.2 Comparison

| Path | Build (MA) | Scoring per column | Per accepted code | Boundary | Storage beyond $o$, $Wo$, $c$ |
|---|---|---|---|---|---|
| K packed, original | $(4+3G)Tdb+3Tb^2$, plus $3Rd$ per tile if triples are rebuilt | $RM$ evaluations of $\Phi$ | $R(2b+5)$ | exit scan after any acceptance, $(2+2G)Td+Tb$ | $R\,(3+3b+b(b+1))$ |
| K packed, revised | $(4+3G)Tdb+3Tb^2$ | $RM_\star$ evaluations of (R3) | $R(2b'+5)$ for $b'$ columns still to visit, plus $T$ | the same $(2+2G)Td$ inside the next scan; no separate pass | $R\,(3+3b)+T\,b(b+1)+T$ |
| K streamed, original as written | $(2+8G)Td$ per column | $RM$ | replay pass, $(2+2G)Td$ | — | one $d$-vector per live sequence |
| K streamed, revised | $(4+3G)Td$ per column | $RM_\star$ | $5R$ at once; $(2+2G)Td$ inside the next scan, or $2GTd$ with the direction retained | — | $3R+T$, plus $3R+2T$ until the decision |
| Q, original | $11Td$ per channel | $TM$ | $T$ | exit refresh, $2Td$ | $9T$, optionally $+T$ |
| Q, revised | $8Td$ per channel | $TM_\star$ | $T$ | exit refresh, $2Td$ | $9T$, or $7T$ with six normalised scalars |
| Exhaustive, affected subgraph | — | K: about $(2+5G)Td$ per candidate. Q: about $5Td$ per candidate and column | — | — | — |

**Assumptions behind each saving.**

- *Triples carried, not rebuilt* (K and Q). Needs the exact update (R1) at every commit. In floating point, re-anchor from the vectors at run boundaries to stop drift.
- *Energies and Grams per token.* Always valid for $K_t^I$; valid for $K_t^W$ when the $G$ heads share the gain. It saves storage only if $G>1$. In one ordered sweep only the fraction $2/(b+1)+p_{\rm acc}(b-1)/(b+1)$ of a stored triangle is read, about one fifth at $b=16$ and 5–10 % acceptance, but the accepted columns are not known in advance.
- *No separate exit or replay pass.* The pending $\delta k_t$ of (R11) is applied by the $\zeta$ recurrence inside the next scan of the same KV head, before that scan contracts its directions. Flush it before any other reader of those readouts, for example a Q run on the same heads. The multiply–adds are unchanged; one pass over the row arrays is saved per tile or per accepted code. Retaining the accepted direction ($Td$ scalars) removes the $2Td$ recurrence as well.
- *Later columns only.* Assumes each column of a tile is visited once, in order.
- *Difference form.* An identity. It removes the incumbent evaluation and the optional cached row loss.
- *$8Td$ instead of $11Td$ per Q channel.* Needs the readouts materialised at the previous channel's exit.
- *Concurrency* **[P]**. Runs on disjoint row sets commute exactly: different KV-head groups, and Q runs of different query heads. They may execute concurrently with decisions identical to any sequential order.

**Packed against streamed.** Beyond the common term, per column and token, the streamed path adds $p_{\rm acc}(2+2G)d$ with a replay and $p_{\rm acc}\,2Gd$ with the direction retained. The packed tile adds about $3(b+1)+p_{\rm acc}G(2b'+5)+\pi_b\,[(2+2G)d+b]/b$, where $\pi_b=1-(1-p_{\rm acc})^b$ is the chance that a tile contains an acceptance. The tile therefore never does fewer operations while accepted codes are rarer than one per tile. For the illustrative sizes $G=1$, $d=256$, $M=8$, the totals relative to streaming with replay are:

| $p_{\rm acc}$ | Streamed, direction retained | Packed, $b=16$ | Packed, $b=64$ |
|---|---|---|---|
| 0 | 1.000 | 1.024 | 1.101 |
| 0.1 | 0.974 | 0.999 | 1.059 |
| 0.5 | 0.893 | 0.838 | 0.898 |

With $T=262{,}144$ and four-byte scalars, the tile cache takes 0.32 GiB at $b=16$ and 4.25 GiB at $b=64$; a retained direction takes 0.25 GiB. All exact K variants are thus within a few per cent of one another unless more than about one visit in ten commits. The choice should rest on storage and on memory traffic: a tile reads the row arrays once per $b$ columns.

**Tile of width one.** The cache is indeed eight scalars per row. It has no cross-column entries, and an accepted code costs $(2+2G)Td$ of refresh before the very next column. The path is the streamed path; nothing is deferred.

**Against exhaustive evaluation.** For K the cached scorer saves a factor of about $M_\star(2+5G)/(4+3G)$, which equals $M_\star$ for $G=1$: seven for a full W3 code set, four for a radius of two, and none for a single candidate. For Q it replaces about $5d$ multiply–adds per row, candidate and column by one evaluation of (R3), which is roughly two orders of magnitude for $d$ in the hundreds. Per output channel, K costs about $(4+3G)Td\,D_{\rm in}$ and Q about $8Td+TD_{\rm in}M_\star$ evaluations, so K dominates the layer, by about 26 to 1 at the illustrative sizes with 1024 input columns.

## 9. Correctness boundary

### 9.1 Real arithmetic

**Theorem 1 [P].** Assume A1–A4. Let the caches of each run be built from the committed state and updated by (R5), (R7) or (R9)–(R11) after every commit. Then at every visit and for every $m\in\mathcal M$, the cached score equals $F(\text{codes with }N+m)-F(\text{codes})$ computed by a full forward pass. Consequently:

1. the minimiser sets of the two scorers coincide;
2. with the same tie rule on integer codes they select the same $m^\star$;
3. they evaluate the same test (S), and both reject when $\Delta F(m^\star)=-\tau$;
4. every commit lowers $F$ by more than $\tau$, so no code configuration recurs and, for $\tau>0$, at most $F_{\rm initial}/\tau$ commits occur.

*Proof.* Propositions Q and K give the affine form required by Lemma 2 on the affected rows, and leave all other rows unchanged. Lemma 2 keeps the statistics exact through commits, and Lemma 1 turns them into the exact row losses. $\blacksquare$

**Ties.** (i) Offsets with the same stored displacement tie exactly in both scorers, so the tie rule must act on integer codes. (ii) An offset with $a_m=0$ ties with the incumbent and is never committed. (iii) If the direction vanishes on every row with $\mu_r>0$ (a dead input column, $\kappa_r=0$, a masked row), all codes tie at zero. (iv) By (iii), a channel whose Q row and K row both decode to zero, with a zero initial state, cannot be left by single-coordinate moves. (v) Other exact ties exist; for instance $\Delta F(a)=\Delta F(-a)$ when $g=g^W=p=0$ on all weighted rows. In real arithmetic both scorers see the same ties.

**Ties in floating point [N].** Only the structural ties (i)–(iii) are reproduced. On exact ties constructed by the counter-example audit, a float64 cached scorer and a float64 direct evaluation chose different codes in 28 to 84 of 200 cases, and a direct evaluation committed at $\tau=0$ on a score of $-8.9\times10^{-16}$ whose exact value is zero. With $\tau=0$ the strict test therefore needs a declared radius, as follows.

### 9.2 Floating point: what is certified and what is rescored

Let $\widehat\Delta(m)$ be the cached scores and $\Delta_{\rm ref}(m)$ the scores of the reference scorer in its own arithmetic. Suppose $\lvert\widehat\Delta(m)-\Delta_{\rm ref}(m)\rvert\le E_m$ with $E_0=0$, and write $\Delta_m^\pm=\widehat\Delta(m)\pm E_m$.

**Proposition 3 [P].** Let $H=\min_m\Delta_m^+$ and

$$
\mathcal U=\{\,m\ne0:\ \Delta_m^-\le H\ \text{and}\ \Delta_m^-<-\tau\,\}.
\tag{R12}
$$

1. If $\mathcal U=\emptyset$, the reference keeps the incumbent.
2. If $\mathcal U=\{\hat m\}$ and $\Delta_{\hat m}^+<-\tau$, the reference commits $\hat m$.
3. Otherwise score the members of $\mathcal U$ in the reference arithmetic, take their minimiser $m^\dagger$ under the tie rule, and commit it if and only if $\Delta_{\rm ref}(m^\dagger)<-\tau$. This reproduces the reference decision.

*Proof.* If the reference commits $m'$, then $\Delta_{\rm ref}(m')<-\tau$ and $\Delta_{\rm ref}(m')\le\Delta_{\rm ref}(m)\le\Delta_m^+$ for all $m$, so $\Delta_{m'}^-\le H$ and $\Delta_{m'}^-<-\tau$: every reference minimiser that can be committed lies in $\mathcal U$. This gives 1 and 3. In case 2, $H=\Delta_{\hat m}^+$, since a smaller upper bound would put a second code in $\mathcal U$; every other code has $\Delta_m^->H$ or $\Delta_m^-\ge-\tau$, hence a strictly larger reference score. $\blacksquare$

So the candidates that need direct rescoring are exactly those whose lower bound lies below both the best upper bound and $-\tau$. Rescoring them in increasing order of lower bound, and recomputing $\mathcal U$ after each, can stop early. Separately, any code with $\Delta_m^+<-\tau$ is a certified improvement of more than $\tau$, even when it is not certified as the minimiser. The original rule, "$u<-\tau$ certifies acceptance and $l\ge-\tau$ certifies rejection" for the winning difference, is incomplete. *Counter-example:* $\tau=1$, intervals $[-0.95,-0.85]$ for code 1 and $[-1.15,-0.55]$ for code 2. Code 1 has the lower cached score ($-0.90$ against $-0.85$) and $l\ge-\tau$, yet the reference may hold $\Delta_{\rm ref}(2)=-1.1$ and commit code 2. Here $\mathcal U=\{2\}$ and case 3 applies.

**Radius [P].** The interval of the original is correct and, written for differences, reads

$$
E_m=\frac1C\sum_r\mu_r\Big[\big(2\sqrt{\ell_{r,m}}\,\omega_{r,m}+\omega_{r,m}^2\big)+\big(2\sqrt{\ell_{r,0}}\,\omega_{r,0}+\omega_{r,0}^2\big)\Big],\qquad
\omega_{r,m}\le\frac{\lVert D_r\rVert_2\,\delta_{r,m}}{s_{\min}}+\nu_{r,m},
$$

where $\ell_{r,m}$ is the ideal row loss, $\delta_{r,m}$ bounds the readout error against $o_r+a_mu_r$, $\nu_{r,m}$ bounds the norm kernel's own error, and $s_{\min}=\sqrt{\epsilon+\max(0,\lVert o_r+a_mu_r\rVert-\delta_{r,m})^2/d}$. The Lipschitz step uses $\lVert J(x)\rVert_2\le\lVert D\rVert_2/s(x)$ from (J).

If the reference is the ideal affine loss itself, evaluated in FP64 from the stored 16-bit weights, $E_m$ is at rounding level and $\mathcal U$ contains only genuine near-ties.

### 9.3 Sixteen-bit intermediates

**Increment error [P].** Let an intermediate scalar $y$ be re-rounded for each candidate, $y_{\rm dep}(a)=\operatorname{fl}(y+ax)$, with round-to-nearest and unit round-off $\mathsf u$ ($2^{-11}$ for FP16, $2^{-8}$ for BF16). Then

$$
\big\lvert\,y_{\rm dep}(a)-y_{\rm dep}(0)-ax\,\big\rvert\le\mathsf u\,\big(\lvert y+ax\rvert+\lvert y\rvert\big).
\tag{R13}
$$

(R13) is an upper bound that holds uniformly over the position of $y$. It is not the realized error (corrected 15 Nov 2026). Let $h$ be the spacing of the representable numbers around $y$, and let $y$ and $y+ax$ lie in one binade with $\lvert ax\rvert<h$. Then $\operatorname{fl}(y+ax)-\operatorname{fl}(y)=kh$, where $k\in\{-1,0,1\}$ counts, with sign, the rounding midpoints that the segment from $y$ to $y+ax$ crosses (ties to even decide a midpoint at an endpoint). There are two cases:

- **No midpoint crossed.** The deployed increment is zero. The error is $\lvert ax\rvert$, which tends to zero with the step.
- **One midpoint crossed.** The increment is a full spacing. The error is $h-\lvert ax\rvert$, which tends to $h$.

At a fixed $y$, the realized error therefore equals $\lvert ax\rvert$ once $\lvert ax\rvert$ is below the distance from $y$ to the next midpoint in the direction of the step, and it vanishes as $a\to0$. The supremum over $y$ tends to $h$, because a value just short of a midpoint crosses it for every small step. Two FP16 examples:

- *No jump.* $y=x=1$ and $0<a<2^{-11}$ give $\operatorname{fl}(1+a)=1$. At $a=2^{-11}$ the tie also goes to the even neighbour 1. The increment is zero and its error is exactly $a$, which tends to zero.
- *Jump.* $y=1+2^{-11}-2^{-20}$ is exact in FP32 and rounds to $1$ in FP16. The step $a=2^{-19}$ crosses the midpoint $1+2^{-11}$, so $\operatorname{fl}(y+a)=1+2^{-10}$. The increment is $512a$ and its error is $2^{-10}-2^{-19}$, almost a full spacing however small $a$ is.

If the position of $y$ within its rounding cell is uniform, a jump has probability $\lvert ax\rvert/h$, and the expected absolute error is $2\lvert ax\rvert(1-\lvert ax\rvert/h)$, of the order of the step. For a step below half the spacing the relative error is still at least 100 % in both cases. The same analysis applies to each recurrence step and to the readout. Consequently, any bound $\delta_{r,m}$ that is valid without the deployed values must cover a value just short of a midpoint. Such a bound cannot vanish as $a\to0$, and $E_m$ built from it has a floor of order $\mathsf u\lVert o\rVert$, whereas the ideal score vanishes. At a given state the realized deployed difference may well be close to the ideal one, but certifying that requires the deployed values, which is direct rescoring.

**When the winner can change.** Only if two decisive scores are closer than their radii, $\lvert\widehat\Delta(m)-\widehat\Delta(m')\rvert\le E_m+E_{m'}$, or the best score is within $E_{\hat m}$ of $-\tau$. A gap above $2\max_mE_m$ guarantees the same selection.

**Counter-example 1, absorption [P][N].** One row, $d=1$, unit gain, $\epsilon=1$, $z=1$, $x=1$, incumbent $q=1$, FP16 rounding of the projected query, target $y^\star=n(1+2^{-12})$, candidate $a=2^{-12}$, $\tau=0$. The ideal score is $-7.4\times10^{-9}<0$, so the ideal scorer commits. In the deployed path $\operatorname{fl}(1+2^{-12})=1$, the forward pass is unchanged, the deployed difference is exactly zero, and the exhaustive rule keeps the incumbent. For BF16 the same happens for $\lvert a\rvert\le2^{-9}$.

**Counter-example 2, winner flip [N].** Same row, with FP16 spacing $h=2^{-10}$ on $[1,2)$, target $y^\star=n(1+1.42h)$ and candidates $a_1\approx1.2h$, $a_2\approx1.6h$. Ideal scores: $-2.341\times10^{-7}$ and $-2.360\times10^{-7}$, so $a_2$ wins. Deployed: the query rounds to $1+h$ and $1+2h$, the scores are $-2.189\times10^{-7}$ and $-2.000\times10^{-7}$, so $a_1$ wins. Both codes improve the deployed loss; they are simply ranked differently.

**Synthetic diagnostic [N].** One single-head layer with 2 windows of 1024 tokens, 1024 input columns, $d_k=d=32$, a W3 round-to-nearest start, offsets within $\pm2$, $\tau=0$, and 150 independent visits from the same state (63 Q, 87 K). "All sites" rounds the projections, every recurrence step, the readout and the norm output. The ideal scorer is anchored at the deployed committed readout.

| Format, rounding sites | Median error of the increment relative to $\lVert au\rVert$, Q / K | Same selection, Q / K | Visits where the radius, fed with the true row errors, is below half the gap |
|---|---|---|---|
| FP16, projections only | 0.8 % / 0.8 % | 98.4 % / 98.9 % | 0 % / 1 % |
| FP16, all sites | 4.5 % / 5.0 % | 98.4 % / 100 % | 0 % |
| BF16, projections only | 6.2 % / 6.3 % | 96.8 % / 96.6 % | 0 % |
| BF16, all sites | 33 % / 37 % | 77.8 % / 82.8 % | 0 % |

Every disagreement occurred where the ideal gap between the best two codes was smaller than the realised score perturbation. The triangle-inequality radius was too wide to decide even when supplied with the true per-row errors. These figures describe this synthetic instance only.

The counter-example audit used a separate pipeline (2 windows of 16 tokens, two query heads per KV head, $d=16$, 1024 input columns, all four sites rounded) and agrees in kind. The selected code differed in 5 of 300 visits for FP16 and in 46 of 300 for BF16. In BF16, 14 of the 247 moves accepted by the ideal scorer raised the deployed loss. With the smallest valid $\delta$ and $\nu$ the interval decided nothing in 50 % (FP16) and 96 % (BF16) of the visits. Its measured increment error stayed between 0.6 and 0.85 of $\mathsf u\,\lVert o\rVert$ for every step from twice the W3 step down to 1/64 of it. This is consistent with the floor of a valid a-priori bound: a visit rounds many values, and at every step size tested some of them lie within one step of a midpoint, so the error measured over the visit does not shrink. It does not show a floor of the realized error at a fixed value, which (R13) does not imply (corrected 15 Nov 2026).

**Projection rounding alone stays exact on the Q side [P][N].** If the projected query is the only rounded intermediate, the deployed readout is $o_r+v_{r,m}z_r$ with

$$
v_{r,m}=\operatorname{fl}(q_r+a_mx_{t,j})-\operatorname{fl}(q_r),
\tag{R14}
$$

where $q_r$ is the unrounded committed projection. Lemma 1 holds for any step along $z_r$, so (R7) with the step $v_{r,m}$ in place of $a_mx_{t,j}$ is the deployed score. The counter-example audit found this; a separate reproduction over 155 candidates gave an error of $2.8\times10^{-17}$, against $4\times10^{-6}$ (FP16) and $5\times10^{-5}$ (BF16) for the affine step. It requires the kernel's accumulation before the cast to be reproduced. On the K side the rounded key change is no longer proportional to $x_{t,j}$, so each candidate needs its own $\zeta$ recurrence, which costs as much as the exhaustive pass.

**Consequences [D].**

- With exact intermediates up to the norm (FP32 or FP64 projections, recurrence and readout), the cached scorer is the exhaustive scorer up to working-precision rounding, and Proposition 3 resolves the rare near-ties.
- With 16-bit intermediates, a worst-case certificate is usually vacuous. Equality with the deployed exhaustive rule can then be guaranteed only by rescoring $\mathcal U$ in the deployed path, which in the worst case is every legal code. A practical compromise is to rescore the candidates within a calibrated band of the best score; this is a heuristic, not a certificate.
- A commit certified only in the ideal model lowers the ideal loss. Whether it lowers the deployed loss must be checked by a deployed forward pass, as in the original.
- Rounding also makes distinct stored displacements collide in the deployed path, so deployed ties are far more frequent than ideal ones and the tie rule matters more.

## 10. Procedure

~~~text
freeze targets, streams, grid metadata and C; build (A,B,P) once for every weighted row
for each run (one side, one head, one output channel) in the configured order:
    Q run:   one scan of the state row: z_r; five scalars per row (g_z, g_z^W, p_z, Gamma_z, Gamma_z^W); eta = 0
    K tile:  one scan: apply any pending delta-k by (R11); build U_t, K_t^I, K_t^W by (R8), (R10);
             g, g^W, p per row by (R9)
    for each column j of the run:
        form the legal offsets and their actual stored displacements; merge equal displacements
        score every non-zero displacement by (R3): Q via (R7), K via (R4)
        reduce the masked sums globally in a fixed order and divide by C
        decide by (S); under floating point use Proposition 3 and rescore the set U
        on commit:  Q: eta += a x_{t,j}; (A,B,P), g_z, g_z^W by (R5)
                    K: (A,B,P) first, then g, g^W by (R5) with (R9); delta-k += a x_{t,j}
    Q exit:  q and o materialised by (R6)
    K exit:  nothing; the pending delta-k is flushed by the next scan or before any other reader
~~~

**Operational points carried over from the original.** Use the decoded stored displacement. Shard whole windows so that the recurrence stays local. Take the square root per row before any summation, and reduce a split head's feature sums before the square root. Keep $C$ and the tie rule identical on every rank. The target is the normalised head output before the output gate; a state penalty or a post-projection loss would change the ranking. Global optimality, held-out fidelity and perplexity are outside this derivation. The diagnostics proposed in the original remain appropriate, with one addition: compare same-state replays of all legal codes against (R3) in the ideal arithmetic and in the deployed arithmetic separately, so that cache errors and rounding effects are not confounded.

## 11. Verification record

| Role | Agent | Input | Output | Started (PST) | Finished |
|---|---|---|---|---|---|
| Coordinator | this session | the original and its companion note | derivation, checks, this document | 18:24 | — |
| T6, theorem audit | general-purpose, background | frozen claims C1–C15 and the original | independent derivations and verdicts | 18:37 | 19:15 |
| X6, counter-example hunt | general-purpose, background | the same | independent reference implementation and attacks | 18:37 | 19:18 |

The fifteen claims were frozen before any check was run. T6 and X6 ran in parallel and saw neither each other's work nor the coordinator's checks.

**Coordinator checks.**

- *Exact rational check* **[N]**. Tiny layers with two KV heads, two query heads per KV head, non-uniform and head-dependent gains, loss and write masks and a non-zero initial state; 90 seeds. Over 1,005 Q visits, 813 packed-K visits and 942 streamed-K visits with the fused scan, 12,497 candidate codes were compared with a from-scratch forward pass on 499,880 row triples. Every triple was the identical rational. (R10) equalled $U_t^\top LU_t$ at all 1,820 positions, and (R6), (R11) reproduced the recomputed projections, state rows and readouts at all 383 run boundaries. (R3) agreed with $\Phi'-\Phi$ to $1.5\times10^{-55}$ in 60-digit decimals.
- *Worked example, counter-examples 1–2, (R14), the FP32 comparison and the rounding diagnostic*: every coordinator number in Sections 4, 7 and 9 is script output.
- *Corrections of 15 Nov 2026* **[P][N]**. The teacher-generated worked example of Section 7 is reproduced, with its claims asserted, by `scripts/gla_exact_worked_example.py` (50-digit arithmetic; cached and direct scores agree to $10^{-45}$). The FP16 rounding examples of Section 9.3 were checked in NumPy: $\operatorname{fl}(1+a)=1$ for $0<a\le2^{-11}$, and $\operatorname{fl}(1+2^{-11}-2^{-20}+2^{-19})=1+2^{-10}$.
- *Upstream assumptions.* A1 and the single shared gain vector were read from the upstream GLA layer file; the shared gain is inferred from tensor shapes and should be confirmed on the deployed model.

**What the two audits established.**

- Neither found an algebraic error. T6 proved C1–C10, C13 and C14, two of them with an added hypothesis (the reversal threshold in C1, the write mask in C2), and classed C11, C12 and C15 as imprecise. X6 found no mismatch in 189,054 exact candidate evaluations, including 6,464 rule-driven commits, 2,499 side switches and degenerate cases.
- X6 showed that every stale shortcut breaks selection: wrong scores in 300 of 300 trials each and a different selected code in 54 to 136 of them, for a missing cross update, an unrefreshed readout at $b=1$, a Q cache kept after a K commit in the same or another channel of the KV head, a Q cache kept after a commit in another channel of the head, and a K tile kept after a Q commit. Caches under other KV heads were never affected. Its dependency table agrees with Section 6.3.
- Adopted from T6: the threshold $7\epsilon/128$; the necessity of six scalars, proved by analytic continuation with one numerically certified rank; the strict operation counts and the table of Section 8.2; four of the five failed attempts of Section 8.1; the sharpening of (R13); ordered rescoring.
- Adopted from X6: the Cauchy–Schwarz guard; (R14); ties in floating point; the fixed point of zero channels; the instrumented counts.
- Corrected during reconciliation: the coordinator's first count of the leading K term was $(3+3G)Td$, treating the scaled recurrence as one pass; T6's count $(4+3G)Td$ is the one used.

**Not established.**

- No lower bound on the leading K term.
- No rigorous constants for the rounding error of the scalar evaluation or of the incremental updates; no a-priori $\delta$ for projection or recurrence rounding.
- All rounding diagnostics use synthetic layers and a modelled pipeline (FP64 between chosen rounding sites), not the fla kernels, their reduction order or a fused norm-and-gate.
- The measurements marked **[R]** were not re-run, and the acceptance rate $p_{\rm acc}$ was not measured.
- No Lean formalisation was attempted. Lemmas 1–2, Propositions Q, K and 3 and Theorem 1 are finite algebra and are suitable for one.

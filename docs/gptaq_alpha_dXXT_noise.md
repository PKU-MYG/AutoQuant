# GPTAQ, \(dXXT\), and \(\alpha\): Exact Derivation and Engineering Rationale

This document explains what GPTAQ adds to GPTQ, the constrained least-squares derivation, the construction of \(dXXT\)/\(P\), and the meaning of the engineering parameter \(\alpha\).

**Key conclusions:**

- The original GPTAQ theory uses **the full asymmetric term, with \(\alpha=1\)**.
- Using \(\alpha<1\) in an implementation **deliberately changes the objective / applies shrinkage**. It is an engineering choice, rather than the unique KKT solution.
- For this repository and common reproduction settings, **\(\alpha=0.25\) performs best empirically**. This is the current practical default, rather than a value required by a theorem in the paper.

Corresponding code:

| Location | Meaning |
| --- | --- |
| `hessian.cholesky_inverse_hessian` | Returns **the upper-triangular Cholesky factor \(U\) of \(H^{-1}\)**; the common variable name `Hinv` can be misleading |
| `hessian.gptaq_build_correction_P` | \(P=\alpha\cdot\operatorname{triu}(D U^\top,1)\,U\) |
| `kernels/gptaq.py` | Column updates use \(E\) and \(P\) |

---

## 1. The Problem GPTAQ Addresses

Let one row of the current layer's weights be

\[
w\in\mathbb{R}^{1\times d},
\]

the input from the already quantized preceding layers be

\[
X\in\mathbb{R}^{d\times N},
\]

and the corresponding input from the full-precision model be

\[
\widetilde{X}\in\mathbb{R}^{d\times N}.
\]

Define the input discrepancy as

\[
\Delta X=\widetilde{X}-X.
\]

### GPTQ

Compare the current layer before and after quantization using the same input \(X\):

\[
\min_{\delta w}
\left\|(w+\delta w)X-wX\right\|_2^2
=
\min_{\delta w}\|\delta w\,X\|_2^2.
\]

This handles only the weight quantization error in **the current layer**, without attempting to compensate for activation discrepancies already introduced by preceding layers.

### GPTAQ

Instead, match the output target from the full-precision path:

\[
\min_{\delta w}
\left\|(w+\delta w)X-w\widetilde{X}\right\|_2^2.
\]

Since \(w\widetilde{X}=wX+w\Delta X\), the objective is equivalent to

\[
\boxed{
\min_{\delta w}
\|\delta w\,X-r\|_2^2,
\qquad
r=w\Delta X.
}
\]

Here, \(r\) is the **upstream activation error** that GPTAQ aims to absorb through changes to the current layer's weights.\
This is the fundamental addition GPTAQ makes to GPTQ.

If \(r=0\) (i.e., \(\widetilde{X}=X\)), the second term disappears and GPTAQ reduces to GPTQ.

---

## 2. Exact Constrained Least-Squares Derivation

Suppose the \(q\)-th weight is being quantized, subject to

\[
w_q+\delta w_q=\widehat{w}_q.
\]

Let

\[
c=\widehat{w}_q-w_q,
\qquad
H=XX^\top,
\qquad
b=rX^\top.
\]

The problem is

\[
\min_{\delta w}
\left(
\delta w\,H\,\delta w^\top
-2b\,\delta w^\top
+rr^\top
\right)
\quad\text{s.t.}\quad
\delta w_q=c.
\]

The Lagrangian is

\[
\mathcal{L}(\delta w,\lambda)
=
\delta w\,H\,\delta w^\top
-2b\,\delta w^\top
+\lambda(\delta w\,e_q-c).
\]

The first-order condition is

\[
2\delta w\,H-2b+\lambda e_q^\top=0.
\]

Let \(G=H^{-1}\). Then

\[
\delta w=bG-\frac{\lambda}{2}e_q^\top G.
\]

The constraint \(\delta w\,e_q=c\) gives

\[
\frac{\lambda}{2}
=
\frac{bG_{:,q}-c}{G_{qq}}.
\]

Therefore,

\[
\boxed{
\delta w
=
\frac{c}{G_{qq}}G_{q,:}
+
b
\left(
G-\frac{G_{:,q}G_{q,:}}{G_{qq}}
\right).
}
\]

Define the inverse Hessian after Gaussian elimination as

\[
G_{-q}
=
G-\frac{G_{:,q}G_{q,:}}{G_{qq}},
\]

which gives

\[
\boxed{
\delta w
=
\underbrace{
\frac{\widehat{w}_q-w_q}{G_{qq}}G_{q,:}
}_{\text{GPTQ: weight quantization error compensation}}
+
\underbrace{
rX^\top G_{-q}
}_{\text{GPTAQ: upstream activation error compensation}}.
}
\]

**The coefficient of the asymmetric term in the original theory is \(1\).**\
Setting \(\alpha\neq 1\) departs from the objective associated with this exact KKT solution.

---

## 3. Why \(dXXT\) Appears

The full residual is

\[
R=W\Delta X.
\]

Recomputing \(R X^\top G_{-q}\) at every step is expensive. GPTAQ uses neuron decomposition:

\[
R=W\Delta X=\sum_{q=1}^{d}W_{:,q}\Delta X_{q,:}.
\]

When processing column \(q\), only the corresponding residual component \(R_q=W_{:,q}\Delta X_{q,:}\) is used, giving the asymmetric correction

\[
W_{:,q}
\underbrace{
\Delta X_{q,:}X^\top G_{-q}
}_{P_{q,:}}.
\]

Define the cross-product matrix

\[
\boxed{
D=\Delta X\,X^\top
=
(\widetilde{X}-X)X^\top.
}
\]

This is commonly called **`dXXT`** in code. Its \(q\)-th row is exactly \(D_{q,:}=\Delta X_{q,:}X^\top\), allowing \(P\) to be precomputed so that each step only requires \(W_{:,q}P_{q,:}\).

The accumulation in this repository (`GPTAQ.add_batch` / `GPTQReQuant.add_batch`) follows this definition:

\[
dXXT \;\leftarrow\; (X_f-X_q)X_q^\top.
\]

---

## 4. The Correct Formula for \(P\): `Hinv` in Code Represents \(U\), Not the Full \(H^{-1}\)

After damping, let

\[
H_\lambda=XX^\top+\lambda I.
\]

The `cholesky_inverse_hessian` documentation specifies that it returns **the upper-triangular Cholesky factor \(U\) of \(H_\lambda^{-1}\)**, satisfying

\[
H_\lambda^{-1}=U^\top U.
\]

(The implementation often names this variable `Hinv`; mathematically, it should be understood as \(U\).)

Then

\[
\boxed{
P_0
=
\operatorname{triu}(D U^\top,\,1)\,U.
}
\]

`triu(...,1)` applies a strictly upper-triangular mask: when column \(q\) is quantized, only subsequent, unquantized columns receive compensation.

The implementation update, matching `gptaq.py`, is

\[
E_{:,q}
=
\frac{W_{:,q}-Q_{:,q}}{U_{qq}},
\]

\[
W_{:,q:}
\leftarrow
W_{:,q:}
-
E_{:,q}U_{q,q:}
+
W_{:,q}P_{0,q,q:}.
\]

After introducing the engineering parameter \(\alpha\), which this repository incorporates once when constructing \(P\):

\[
\boxed{
P_\alpha=\alpha P_0,
\qquad
W_{:,q:}
\leftarrow
W_{:,q:}
-
E_{:,q}U_{q,q:}
+
W_{:,q}P_{\alpha,q,q:}.
}
\]

**Do not define** \(P(\alpha)=\alpha P_0\) **and multiply by** \(\alpha\) **again in the update**; that would introduce \(\alpha^2\). Use either of these equivalent conventions:

| Convention | Update |
| --- | --- |
| \(P_\alpha=\alpha P_0\) | Use \(W_{:,q}P_{\alpha,q,:}\), as in this repository |
| \(P_0=\operatorname{triu}(DU^\top,1)U\) | Use \(\alpha\,W_{:,q}P_{0,q,:}\) |

Code:

```python
# hessian.py — Hinv is actually U
return alpha * ((dXXT @ Hinv.T).triu_(diagonal=1)) @ Hinv

# gptaq.py — P already includes alpha; do not multiply by alpha again
W1[:, i:] -= err1 @ Hinv1[i, i:] - w @ P1[i, i:]
```

---

## 5. The Direct Mathematical Meaning of \(\alpha\): Changing the Objective, Beyond Tuning SNR

In the original objective before decomposition, scaling the residual to \(r_\alpha=\alpha\,w(\widetilde{X}-X)\) gives

\[
\min_{\delta w}
\left\|
\delta w\,X-\alpha\,w(\widetilde{X}-X)
\right\|^2.
\]

Observe that

\[
wX+\alpha\,w(\widetilde{X}-X)
=
w\big[(1-\alpha)X+\alpha\widetilde{X}\big].
\]

Thus, \(\alpha\) is equivalent to constructing an interpolated target input

\[
\boxed{
X_\alpha=(1-\alpha)X+\alpha\widetilde{X}.
}
\]

| \(\alpha\) | \(X_\alpha\) | Meaning |
| --- | --- | --- |
| \(0\) | \(X\) | Calibrate entirely against the quantized path → GPTQ |
| \(1\) | \(\widetilde{X}\) | The complete full-precision target of original GPTAQ |
| \(\in(0,1)\) | Interpolation | The current layer absorbs only part of the upstream activation error |

This interpretation is more fundamental than describing how much noise to trust:

> \(\alpha\) **primarily controls the target itself**: how much error from preceding layers the current layer should absorb.

With an exact model, exact \(D\)/\(H\), and no additional approximations, original GPTAQ corresponds to \(\alpha=1\).\
Choosing \(\alpha=0.25\) deliberately selects \(X_{0.25}=0.75X+0.25\widetilde{X}\).

---

## 6. Why Implementations Often Use \(\alpha<1\), and Why \(0.25\) Works Best in This Setting

These are **engineering motivations**, rather than theorems derived from KKT in the original paper. The original paper neither introduces a tunable \(\alpha\) nor proves that \(0.25\) is optimal.

### 6.1 Overfitting a Finite Calibration Set Relative to the Deployment Distribution (Shrinkage)

The implementation uses the empirical matrix

\[
\widehat{D}
=
\frac{1}{N}\sum_{t=1}^{N}
\Delta x_t\,x_t^\top,
\]

whereas the ideal quantity under the deployment distribution is \(D^\star=\mathbb{E}[\Delta x\,x^\top]\). Write

\[
\widehat{D}=D^\star+\varepsilon_D.
\]

If the ideal correction is \(C^\star\) and its estimate is \(\widehat{C}=C^\star+\eta\), the risk after scaling can be simplified to

\[
\mathbb{E}\|\alpha\widehat{C}-C^\star\|^2
=
(1-\alpha)^2 S+\alpha^2 V,
\qquad
S=\|C^\star\|^2,\;
V=\mathbb{E}\|\eta\|^2.
\]

The optimal shrinkage factor is

\[
\boxed{
\alpha^\star=\frac{S}{S+V}.
}
\]

- An accurate estimate (\(V\to 0\)) \(\Rightarrow\alpha^\star\to 1\).
- A noisy estimate (large \(V\)) \(\Rightarrow\alpha^\star<1\).

This **explains why \(\alpha<1\) can help**, but **does not imply that it must equal \(0.25\)**.\
Under this simplified formula, \(\alpha=0.25\) would mean \(V=3S\); this is not a universal law.

For this project's current usage, **\(\alpha=0.25\) is empirically the best setting** and a common default when validation performance exceeds that of larger or smaller values. Confirm it on an **independent validation set**, and do not select \(\alpha\) using the same calibration set that constructs \(D,H\).

### 6.2 Amplification of the Correction Along Ill-Conditioned Directions

Let \(\widehat{P}=\operatorname{triu}(\widehat{D}U^\top,1)U\). With \(H\) fixed,

\[
\delta P=\operatorname{triu}(\varepsilon_D U^\top,1)U,
\qquad
\|\delta P\|_F
\lesssim
\|\varepsilon_D\|_F\|U\|_2^2
=
\|\varepsilon_D\|_F\|H_\lambda^{-1}\|_2.
\]

Directions with small eigenvalues amplify \(\varepsilon_D\). Damping with \(H_\lambda=H+\lambda I\) limits this amplification.

The full error \(\widehat{P}-P^\star\) arises from both \(\widehat{D}-D^\star\) **and** \(\widehat{H}-H^\star\), as well as their correlation; considering error in \(D\) alone is insufficient.

In practice, \(H\) is often relatively stable because it is a second moment with a strong signal, augmented by damping. By contrast, \(D\) is a residual cross-moment with a lower relative SNR. This supports **preferentially shrinking the \(dXXT\) path**, while remaining consistent with accurate estimation of \(H\).

### 6.3 Neuron Decomposition and Implementation Approximations

The original residual is \(R=W\Delta X\); the efficient implementation decomposes it by column into \(W_{:,q}\Delta X_{q,:}\). Additional factors include:

- Sequential quantization, with weights already modified by preceding steps;
- Blockwise lazy updates;
- Damping;

The efficient algorithm differs from full joint least squares. Even when \(D\) is computed exactly on a fixed calibration set, full-strength local corrections can overcorrect at the network level. This reflects **algorithmic approximation and cross-layer coupling**, rather than a principle that the two terms inherently have incompatible scales.

### 6.4 The Extreme Case of MoE in This Repository

For routed experts, **\(dXXT\) is often disabled entirely** because the FP and quantized paths contain different token subsets.\
This is an extreme application of the reasoning behind \(\alpha<1\): downweight or remove an unreliable cross term while retaining the main curvature \(H\).

Phase-2 ReQuant scales the \(dXXT\) cross term by a fixed \(0.5\) (`auto_quant.config.REQUANT_COMPENSATION`, the same shrinkage idea as \(\alpha<1\), applied once for every model and not configurable); its earlier configurable coefficient \(\beta\) (`quant.requant.beta`) was removed, and a configuration that still sets it is refused. Phase-2 is independent of phase-1 \(\alpha\), which never enters it. In the README's notation (\(X\) reference inputs, \(U\) quantized-stream inputs), with `quant.requant.mismatch: paired` (default) Phase-2 scores the moves of a projection inside a branch against the paired reference output \(WX\) after RTN, GPTQ and GPTAQ alike, and with `mismatch: none` against \(WU\) (H-only). RTN + ReQuant refines a projection that writes the residual stream against the reference residual sum minus what the quantized stream already carries; GPTQ / GPTAQ + ReQuant keep \(WX\) for it. For a paired linear the objective is \(\tfrac{2}{n}\|W[U+0.5(X-U)]-QU\|^2\) on the calibration tokens, halfway between the shared-input loss and the full reference-output loss \(\tfrac{2}{n}\|WX-QU\|^2\). Phase-2's relative acceptance margin (`min_gain_eps`) is measured against the complete row loss \(S+K\) by default (`requant.threshold: exact`), where \(S=eHe^\top+2\cdot0.5\,e\,c^\top\) is the code-dependent part, \(c\) the row of the cross statistic (\(w\,dXXT\) for a paired linear) and \(K\) the move-independent part (\(0.25\cdot\tfrac{2}{n}\|w(X-U)\|^2\) for a paired linear); `requant.threshold: surrogate` measures it against \(S\) alone. \(K\) cannot be recovered from \(H\) and \(dXXT\) and is accumulated per output row. Both rules descend the same objective (see the README).

---

## 7. Precise Use of the Term "Noise"

### 7.1 For a Fixed Calibration Set, \(dXXT\) Is Not "Computational Noise"

For fixed \(X,\widetilde{X}\),

\[
D=(\widetilde{X}-X)X^\top
\]

is a deterministic and exact empirical matrix. Calling it "noisy" only makes sense relative to a population quantity \(D^\star\) or the deployment distribution.

Distinguish the following:

| Type | Meaning |
| --- | --- |
| Numerical error | Floating-point arithmetic, distributed reductions, Cholesky, etc. |
| Statistical estimation error | Calibration set \(\to\) deployment distribution |
| Algorithmic approximation error | Residual decomposition, lazy updates, damping |
| Distribution shift | Calibration text differs from actual requests |

The last three categories should not all be described indiscriminately as "\(dXXT\) computational noise."

### 7.2 CLT Reasoning Applies, but Token Correlations Require Care

For independent samples,

\[
\sqrt{N}\,\operatorname{vec}(\widehat{D}-D^\star)
\overset{d}{\longrightarrow}
\mathcal{N}(0,\Sigma).
\]

Tokens within one sequence are not independent; with correlated samples, the variance includes long-range autocorrelation. The simple statement \(N_{\mathrm{eff}}<N\) requires positive overall autocorrelation.\
Claiming that \(N_{\mathrm{eff}}\ll N\) necessarily holds is too strong; it requires measured autocorrelation or block-bootstrap evidence.

### 7.3 \(N\ll d^2\) Alone Does Not Establish Underdetermination

One outer product \(\Delta x_t x_t^\top\) provides information about all \(d^2\) entries simultaneously, so \(N\gg d^2\) is not a necessary requirement. More relevant factors are \(N\) relative to \(d\) / effective rank, spectral error, tail behavior, condition number, and the effective number of independent samples.

For example, with \(128\times 2048=262144\) tokens and \(d=4096\), the nominal sample size is \(N=64d\), rather than \(N<d\).

---

## 8. Conclusions to Retain

1. **Original GPTAQ theory requires the full asymmetric term, with \(\alpha=1\).**\
   With consistent target scaling, accurate \(D\)/\(H\), and no additional approximations, the KKT solution uniquely corresponds to \(\alpha=1\).

2. **Using \(\alpha<1\) deliberately changes the objective through interpolation of \(X_\alpha\), or applies shrinkage; it is not the exact optimum of the original problem.**

3. **Based on this project's current experience, \(\alpha=0.25\) is the best practical setting.**\
   This comes from the official implementation default and reproduction experience, **not** a proof of unique optimality. When changing the model, bit width, or calibration set, use an independent validation set to check
   \(\{0,\,0.1,\,0.25,\,0.5,\,0.75,\,1\}\).

4. **Code notation:** `Hinv` \(=U\), the upper-triangular Cholesky factor of \(H^{-1}\).\
   \(P_\alpha=\alpha\operatorname{triu}(DU^\top,1)U\); the update uses \(W_{:,q}P_{\alpha,q,:}\). Do not multiply by \(\alpha\) twice.

---

## 9. Formula Overview (Applying \(\alpha\) Once)

\[
\begin{aligned}
\Delta X &= \widetilde{X}-X,\\
D &= \Delta X\,X^\top
\quad\text{(dXXT)},\\
H_\lambda &= XX^\top+\lambda I,\\
H_\lambda^{-1} &= U^\top U
\quad\text{(code variable Hinv }\equiv U\text{)},\\
P_0 &= \operatorname{triu}(D U^\top,1)\,U,\\
P_\alpha &= \alpha P_0,\\
E_{:,q} &= (W_{:,q}-Q_{:,q})/U_{qq},\\
W_{:,q:} &\leftarrow W_{:,q:}-E_{:,q}U_{q,q:}+W_{:,q}P_{\alpha,q,q:}.
\end{aligned}
\]

From the target interpolation perspective:

\[
X_\alpha=(1-\alpha)X+\alpha\widetilde{X},
\qquad
\alpha=0.25\ \text{(empirically best default in this setting)}.
\]

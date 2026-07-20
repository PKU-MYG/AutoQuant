# GPTAQ、\(dXXT\) 与 \(\alpha\)：精确推导与工程动机

本文整理 GPTAQ 相对 GPTQ 多出的内容、约束最小二乘推导、\(dXXT\)/\(P\) 的构造，以及工程参数 \(\alpha\) 的含义。

**结论先讲清楚：**

- 原始 GPTAQ 理论对应 **完整非对称项，即 \(\alpha=1\)**。
- 实现里的 \(\alpha<1\) 是 **主动改目标 / 收缩**，属于工程选择，不是 KKT 唯一解。
- 对本仓库与常见复现设定，**经验上 \(\alpha=0.25\) 表现最好**；它不是论文定理推出的必然值，而是当前已知的实用默认。

对应代码：

| 位置 | 含义 |
| --- | --- |
| `hessian.cholesky_inverse_hessian` | 返回 **\(H^{-1}\) 的上三角 Cholesky 因子 \(U\)**（变量名常叫 `Hinv`，易误导） |
| `hessian.gptaq_build_correction_P` | \(P=\alpha\cdot\operatorname{triu}(D U^\top,1)\,U\) |
| `kernels/gptaq.py` | 列更新使用 \(E\) 与 \(P\) |

---

## 1. GPTAQ 到底想解决什么

设当前层权重的一行为

\[
w\in\mathbb{R}^{1\times d},
\]

来自已经量化的前层的输入为

\[
X\in\mathbb{R}^{d\times N},
\]

全精度模型对应的输入为

\[
\widetilde{X}\in\mathbb{R}^{d\times N}.
\]

定义输入偏差

\[
\Delta X=\widetilde{X}-X.
\]

### GPTQ

使用相同输入 \(X\) 比较量化前后的当前层：

\[
\min_{\delta w}
\left\|(w+\delta w)X-wX\right\|_2^2
=
\min_{\delta w}\|\delta w\,X\|_2^2.
\]

它只处理 **当前层** 的权重量化误差，不试图补偿前面各层已经造成的激活偏差。

### GPTAQ

改成匹配全精度路径的输出目标：

\[
\min_{\delta w}
\left\|(w+\delta w)X-w\widetilde{X}\right\|_2^2.
\]

由于 \(w\widetilde{X}=wX+w\Delta X\)，目标等价于

\[
\boxed{
\min_{\delta w}
\|\delta w\,X-r\|_2^2,
\qquad
r=w\Delta X.
}
\]

这里的 \(r\) 就是 GPTAQ 希望当前层权重变化去吸收的 **上游激活误差**。  
这才是 GPTAQ 比 GPTQ 多出来的根本内容。

若 \(r=0\)（即 \(\widetilde{X}=X\)），第二项消失，GPTAQ 退化为 GPTQ。

---

## 2. 精确的约束最小二乘推导

假设现在量化第 \(q\) 个权重，并强制

\[
w_q+\delta w_q=\widehat{w}_q.
\]

令

\[
c=\widehat{w}_q-w_q,
\qquad
H=XX^\top,
\qquad
b=rX^\top.
\]

问题是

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

拉格朗日函数：

\[
\mathcal{L}(\delta w,\lambda)
=
\delta w\,H\,\delta w^\top
-2b\,\delta w^\top
+\lambda(\delta w\,e_q-c).
\]

一阶条件：

\[
2\delta w\,H-2b+\lambda e_q^\top=0.
\]

令 \(G=H^{-1}\)，则

\[
\delta w=bG-\frac{\lambda}{2}e_q^\top G.
\]

由约束 \(\delta w\,e_q=c\) 得

\[
\frac{\lambda}{2}
=
\frac{bG_{:,q}-c}{G_{qq}}.
\]

因此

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

定义高斯消元后的逆 Hessian

\[
G_{-q}
=
G-\frac{G_{:,q}G_{q,:}}{G_{qq}},
\]

便得到

\[
\boxed{
\delta w
=
\underbrace{
\frac{\widehat{w}_q-w_q}{G_{qq}}G_{q,:}
}_{\text{GPTQ：权重量化误差补偿}}
+
\underbrace{
rX^\top G_{-q}
}_{\text{GPTAQ：上游激活误差补偿}}.
}
\]

**原始理论中非对称项的系数就是 \(1\)。**  
设置 \(\alpha\neq 1\) 意味着偏离该精确 KKT 解所对应的目标。

---

## 3. 为什么会出现 \(dXXT\)

完整残差是

\[
R=W\Delta X.
\]

每一步若重新计算 \(R X^\top G_{-q}\) 成本很高。GPTAQ 使用 neuron decomposition：

\[
R=W\Delta X=\sum_{q=1}^{d}W_{:,q}\Delta X_{q,:}.
\]

处理第 \(q\) 列时，仅使用相应残差分量 \(R_q=W_{:,q}\Delta X_{q,:}\)，非对称补偿变为

\[
W_{:,q}
\underbrace{
\Delta X_{q,:}X^\top G_{-q}
}_{P_{q,:}}.
\]

定义交叉矩阵

\[
\boxed{
D=\Delta X\,X^\top
=
(\widetilde{X}-X)X^\top.
}
\]

代码中常叫 **`dXXT`**。其第 \(q\) 行正是 \(D_{q,:}=\Delta X_{q,:}X^\top\)，从而可预先计算矩阵 \(P\)，每步只需 \(W_{:,q}P_{q,:}\)。

本仓库累计方式（`GPTAQ.add_batch` / `GPTQReQuant.add_batch`）与此一致：

\[
dXXT \;\leftarrow\; (X_f-X_q)X_q^\top.
\]

---

## 4. \(P\) 的正确公式：代码里的 `Hinv` 是 \(U\)，不是完整 \(H^{-1}\)

设 damping 后

\[
H_\lambda=XX^\top+\lambda I.
\]

`cholesky_inverse_hessian` 的文档写明：返回的是 **\(H_\lambda^{-1}\) 的上三角 Cholesky 因子 \(U\)**，满足

\[
H_\lambda^{-1}=U^\top U.
\]

（实现变量名常写作 `Hinv`，数学上应理解为 \(U\)。）

于是

\[
\boxed{
P_0
=
\operatorname{triu}(D U^\top,\,1)\,U.
}
\]

`triu(...,1)` 为严格上三角掩码：第 \(q\) 列量化时只补偿尚未量化的后续列。

工程更新（与 `gptaq.py` 一致）：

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

加入工程参数 \(\alpha\) 后（本仓库在构造 \(P\) 时一次性乘入）：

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

**切勿写成** \(P(\alpha)=\alpha P_0\) **同时又在更新里再乘一次** \(\alpha\)，那会变成 \(\alpha^2\)。正确二选一：

| 写法 | 更新 |
| --- | --- |
| \(P_\alpha=\alpha P_0\) | 使用 \(W_{:,q}P_{\alpha,q,:}\)（本仓库） |
| \(P_0=\operatorname{triu}(DU^\top,1)U\) | 使用 \(\alpha\,W_{:,q}P_{0,q,:}\) |

代码：

```python
# hessian.py — Hinv 实为 U
return alpha * ((dXXT @ Hinv.T).triu_(diagonal=1)) @ Hinv

# gptaq.py — P 已含 alpha，更新不再乘 alpha
W1[:, i:] -= err1 @ Hinv1[i, i:] - w @ P1[i, i:]
```

---

## 5. \(\alpha\) 最直接的数学含义：改的是目标，不只是“信噪比旋钮”

在未分解的原始目标里，若把残差缩放为 \(r_\alpha=\alpha\,w(\widetilde{X}-X)\)，则

\[
\min_{\delta w}
\left\|
\delta w\,X-\alpha\,w(\widetilde{X}-X)
\right\|^2.
\]

注意

\[
wX+\alpha\,w(\widetilde{X}-X)
=
w\big[(1-\alpha)X+\alpha\widetilde{X}\big].
\]

因此 \(\alpha\) 等价于构造插值目标输入

\[
\boxed{
X_\alpha=(1-\alpha)X+\alpha\widetilde{X}.
}
\]

| \(\alpha\) | \(X_\alpha\) | 含义 |
| --- | --- | --- |
| \(0\) | \(X\) | 完全按量化路径校准 → GPTQ |
| \(1\) | \(\widetilde{X}\) | 原始 GPTAQ 完整全精度目标 |
| \(\in(0,1)\) | 插值 | 当前层只吸收一部分上游激活误差 |

这比单纯说“愿意相信多少噪声”更基础：

> \(\alpha\) **首先控制目标本身**——当前层究竟要承担多少前层误差。

在精确模型、精确 \(D\)/\(H\)、无额外近似时，原始 GPTAQ 对应 \(\alpha=1\)。  
取 \(\alpha=0.25\) 等于主动选择 \(X_{0.25}=0.75X+0.25\widetilde{X}\)。

---

## 6. 为何工程上常用 \(\alpha<1\)，且本设定下 \(0.25\) 最好

这些是 **工程动机**，不是原论文从 KKT 推出的定理。原始论文不引入可调 \(\alpha\)，也不证明 \(0.25\) 最优。

### 6.1 有限校准集相对部署分布的过拟合（shrinkage）

实现使用经验矩阵

\[
\widehat{D}
=
\frac{1}{N}\sum_{t=1}^{N}
\Delta x_t\,x_t^\top,
\]

而部署分布上的理想量是 \(D^\star=\mathbb{E}[\Delta x\,x^\top]\)。可写

\[
\widehat{D}=D^\star+\varepsilon_D.
\]

若理想补偿为 \(C^\star\)、估计补偿为 \(\widehat{C}=C^\star+\eta\)，缩放后风险可简化为

\[
\mathbb{E}\|\alpha\widehat{C}-C^\star\|^2
=
(1-\alpha)^2 S+\alpha^2 V,
\qquad
S=\|C^\star\|^2,\;
V=\mathbb{E}\|\eta\|^2.
\]

最优收缩率为

\[
\boxed{
\alpha^\star=\frac{S}{S+V}.
}
\]

- 估计很准（\(V\to 0\)）\(\Rightarrow\alpha^\star\to 1\)；
- 估计很吵（\(V\) 大）\(\Rightarrow\alpha^\star<1\)。

这 **解释了为何可以 \(\alpha<1\)**，但 **推不出必须等于 \(0.25\)**。  
硬套上式时 \(\alpha=0.25\) 相当于 \(V=3S\)，并非普遍定律。

对本项目当前用法：**经验上 \(\alpha=0.25\) 是最好的设定**（验证表现优于更大/更小取值时的常用默认）。仍建议在 **独立验证集** 上确认，且不要用构造 \(D,H\) 的同一校准集选 \(\alpha\)。

### 6.2 补偿经病态方向被放大

令 \(\widehat{P}=\operatorname{triu}(\widehat{D}U^\top,1)U\)。\(H\) 固定时，

\[
\delta P=\operatorname{triu}(\varepsilon_D U^\top,1)U,
\qquad
\|\delta P\|_F
\lesssim
\|\varepsilon_D\|_F\|U\|_2^2
=
\|\varepsilon_D\|_F\|H_\lambda^{-1}\|_2.
\]

小特征值方向会放大 \(\varepsilon_D\)。Damping \(H_\lambda=H+\lambda I\) 正是限制这一放大。

完整误差 \(\widehat{P}-P^\star\) 同时来自 \(\widehat{D}-D^\star\) **与** \(\widehat{H}-H^\star\) 及二者相关性；不能只谈 \(D\) 的误差。

实践中 \(H\) 往往相对更稳（大信号二阶矩 + damp），而 \(D\) 是残差交叉矩、相对 SNR 更差——这支持 **优先收缩 \(dXXT\) 路径**，而不是否认 \(H\) 可以估得很准。

### 6.3 Neuron decomposition 与实现近似

原始残差 \(R=W\Delta X\)，高效实现按列拆成 \(W_{:,q}\Delta X_{q,:}\)。再叠加：

- 顺序量化、权重已被前序步骤更新；
- 分块 lazy update；
- damping；

高效算法与完整联合最小二乘存在差别。即便固定校准集上 \(D\) 计算精确，满强度局部补偿仍可能在全网层面过修正。这是 **算法近似与跨层耦合**，不是“两项尺度天生不一致”的公理。

### 6.4 本仓库 MoE 的极端情形

Routed experts 上常直接 **禁用 \(dXXT\)**（FP 与 quant 路径 token 子集不一致）。  
这与 \(\alpha<1\) 同一哲学的极端：交叉项不可信时降权或删除；主曲率 \(H\) 仍保留。

Phase-2 ReQuant 另有系数 \(\beta\)（默认约 \(0.3\)）缩放 \(dXXT\) 交叉项，与 Phase-1 的 \(\alpha\) 不是同一个旋钮。

---

## 7. 关于“噪声”表述的严谨边界

### 7.1 对固定校准集，\(dXXT\) 不是“计算噪声”

给定固定的 \(X,\widetilde{X}\)，

\[
D=(\widetilde{X}-X)X^\top
\]

是确定且精确的经验矩阵。称它有“噪声”，只能是相对于某个总体 \(D^\star\)（或部署分布）而言。

应区分：

| 类型 | 含义 |
| --- | --- |
| 数值误差 | 浮点、分布式归约、Cholesky 等 |
| 统计估计误差 | 校准集 \(\to\) 部署分布 |
| 算法近似误差 | 残差分解、lazy update、damping |
| 分布偏移 | 校准文本与真实请求不同 |

不宜把后三类全部笼统叫作“\(dXXT\) 计算噪声”。

### 7.2 有限样本 CLT 成立，但 token 相关需谨慎

独立样本下

\[
\sqrt{N}\,\operatorname{vec}(\widehat{D}-D^\star)
\overset{d}{\longrightarrow}
\mathcal{N}(0,\Sigma).
\]

同一序列中 token 不独立；相关样本下方差含长程自相关。只有自相关总体为正时，才能简单说 \(N_{\mathrm{eff}}<N\)。  
“必然 \(N_{\mathrm{eff}}\ll N\)”过于绝对，需要实测自相关或 block bootstrap 支撑。

### 7.3 “\(N\ll d^2\) 所以欠定”不是正确判据

一个外积 \(\Delta x_t x_t^\top\) 同时给出 \(d^2\) 个元素的信息，不能要求必须 \(N\gg d^2\)。更相关的是：\(N\) 与 \(d\)/有效秩、谱误差、尾部、条件数、有效独立样本量。

例如 \(128\times 2048=262144\) 个 token、\(d=4096\) 时名义上 \(N=64d\)，并不是 \(N<d\)。

---

## 8. 需要坚持的正确结论

1. **原始 GPTAQ 理论要求完整非对称项，即 \(\alpha=1\)。**  
   在目标尺度一致、\(D\)/\(H\) 准确、无额外近似时，KKT 解唯一对应 \(\alpha=1\)。

2. **实现取 \(\alpha<1\) 是主动改目标（插值 \(X_\alpha\)）或收缩，不是原问题的精确最优解。**

3. **对本项目当前经验：\(\alpha=0.25\) 是最好的实用设定。**  
   它来自官方实现默认与复现经验，**不是**已有理论证明的唯一最优；换模型/比特/校准集时仍应用独立验证集在
   \(\{0,\,0.1,\,0.25,\,0.5,\,0.75,\,1\}\) 上核对。

4. **代码记号：** `Hinv` \(=U\)（\(H^{-1}\) 的上三角 Cholesky 因子）；  
   \(P_\alpha=\alpha\operatorname{triu}(DU^\top,1)U\)；更新使用 \(W_{:,q}P_{\alpha,q,:}\)，勿对 \(\alpha\) 乘两次。

---

## 9. 公式总览（无 \(\alpha\) 重复）

\[
\begin{aligned}
\Delta X &= \widetilde{X}-X,\\
D &= \Delta X\,X^\top
\quad\text{(dXXT)},\\
H_\lambda &= XX^\top+\lambda I,\\
H_\lambda^{-1} &= U^\top U
\quad\text{(代码变量 Hinv }\equiv U\text{)},\\
P_0 &= \operatorname{triu}(D U^\top,1)\,U,\\
P_\alpha &= \alpha P_0,\\
E_{:,q} &= (W_{:,q}-Q_{:,q})/U_{qq},\\
W_{:,q:} &\leftarrow W_{:,q:}-E_{:,q}U_{q,q:}+W_{:,q}P_{\alpha,q,q:}.
\end{aligned}
\]

目标插值观点：

\[
X_\alpha=(1-\alpha)X+\alpha\widetilde{X},
\qquad
\alpha=0.25\ \text{（本设定下经验最优默认）}.
\]

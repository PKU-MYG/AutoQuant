# ReQuant Rebuttal TODO (Submission 32133)

Status: **ratings 3 / 2 / 3** (eENq / tQDP / qjDs) · AC W6Cr meta-review active  
Goal: convert borderline-reject into accept by fixing **positioning + missing comparisons + ablations + runtime framing**.

Interactive board: open the canvas beside chat  
[`requant-rebuttal-todo.canvas.tsx`](/root/.cursor/projects/root/canvases/requant-rebuttal-todo.canvas.tsx)

---

## 0. AC must-fix (meta-review)

- [ ] **Clarify position of this work** vs adaptive / reconstruction PTQ
- [ ] **Discussion on finite termination proof** (what it does / does not claim)
- [ ] **Additional runtime and quality analysis**
- [ ] **More experiments** vs similar studies (AdaRound / FlexRound / BRECQ …)
- [ ] **Ablations for key components** (search / optimization design choices)

---

## 1. Positioning & novelty (all reviewers; highest priority)

Shared attack: “overlaps AdaRound / FlexRound / BRECQ / GPTQ reconstruction; post-hoc framing is incremental.”

- [ ] Write a **distinction table** (rows = methods, columns = when optimized, what is free/frozen, soft vs hard grid, plug-in after any PTQ, changes scale/zero?, deployment format)
- [ ] 1–2 rebuttal paragraphs: novelty = **post-hoc fixed-grid discrete refinement** that is **initializer-agnostic** and **format-preserving**, not “first to use reconstruction”
- [ ] Explicitly answer tQDP Q5: main contribution = plug-in post-process + exact coordinate scoring + LLM-scale empirical validation
- [ ] Expand related-work citations around post-quantization / adaptive rounding lines (do not only cite RTN/AWQ/GPTQ/GPTAQ)

**Talking point to keep:** AdaRound-style methods typically optimize rounding *during* quantization (often soft/continuous proxies); ReQuant revisits **integer codes on a frozen grid** after any PTQ, accepting only loss-decreasing moves.

---

## 2. Theory / finite termination (AC + tQDP)

- [ ] Soften claims: proof ⇒ **monotonic decrease of layer objective for accepted updates** + **finite termination** on finite grid
- [ ] Explicitly **disclaim** global optimality and guaranteed end-task gains
- [ ] Short bridge: when layer reconstruction ↓ tends to help PPL/acc (and when it may not)
- [ ] Optional: one negative / plateau example if available (honesty helps)

---

## 3. Runtime–quality tradeoff (AC + eENq + tQDP)

Table 7 pain: RTN+QuaRot 15.6 → 117 min; GPTAQ+QuaRot 35 → 129 min. Do **not** call this “modest”.

- [ ] Reframe as **optional offline budget** with diminishing returns
- [ ] New **Pareto table/plot**: wall-clock vs PPL/acc for
  - sweeps \(T \in \{1,2,4,8\}\)
  - candidates \(K \in \{1,2,4\}\)
  - calibration \(N \in \{128,256,512\}\) (subset of settings)
- [ ] Guidance sentence: “most gains in first 1–2 sweeps; extra sweeps optional”
- [ ] If using new MoE speedups (shape-batch), only mention if reproducible in paper artifact / promised code release

---

## 4. Direct comparisons with similar methods (AC + tQDP + qjDs)

- [ ] Primary target: **FlexRound / AdaRound / BRECQ** under comparable bit-width & calibration
- [ ] Preferred: same model family as paper (Llama-3-8B or Qwen3-14B), W4A16 or W4A4
- [ ] Fallback if LLM-scale FlexRound too heavy:
  - [ ] Run on a smaller public setting / block subset
  - [ ] Or compare against strongest available open re-implementation
  - [ ] State limits honestly in rebuttal
- [ ] Matched-budget note: same calib tokens / similar offline minutes if possible

---

## 5. Ablations (AC + eENq + tQDP)

Main text only has sweep count (Fig. 2). Add:

- [ ] **#candidates** (default ±2): K=1/2/4
- [ ] **Coordinate order** (natural / reverse / random / Hessian-diag order)
- [ ] **Accepted-update decay** across sweeps (% coords updated, updates/sweep)
- [ ] **Calibration size** sensitivity
- [ ] Optional: fixed vs adaptive row schedule
- [ ] Optional: multi-seed stability (tQDP robustness question)

---

## 6. Rebuttal writing checklist

- [ ] Shared reply covering AC’s 5 bullets (1 page core)
- [ ] Short reply to **eENq**: related work + runtime nuance + candidate/order ablations
- [ ] Short reply to **tQDP**: FlexRound distinction + comparison + cost-benefit + theory scope
- [ ] Short reply to **qjDs**: why discrete CD vs soft rounding; not “just multi-pass GPTQ”
- [ ] Figures/tables for appendix only if experiments finish before deadline
- [ ] No overclaim; prioritize experiments you can finish

---

## 7. Suggested order of work (ROI)

1. Positioning table + related-work rewrite (no GPU)
2. Candidate / update-decay / order ablations on 1–2 existing settings
3. Runtime Pareto (sweeps × candidates × N)
4. FlexRound/AdaRound/BRECQ comparison (hardest; start early)
5. Draft full rebuttal text
6. Polish claims vs new numbers

---

## 8. Local compute notes (optional, this machine)

Already available evidence you can cite carefully if in-paper / appendix:

- Shape-batched MoE ReQuant cut expert solve from ~700s → ~30–70s/layer (implementation speedup, not algorithmic claim unless disclosed)
- sweeps=8 often early-stops when a sweep has 0 updates → wall-clock ≪ 4× sweeps=2

Do **not** substitute systems speedups for missing FlexRound comparisons.

# TODO: Expert 并行求解（方案 A）

目标：在现有 **样本 DP**（`torchrun` 分 sample、all-reduce \(H\)）之上，把 **RTN / ReQuant 的求解**按 expert（及可分片 Linear）分到各 rank，砍掉「每卡重复解同一套权重」的冗余；**不**拆权重放置（不做 AutoRound 式 expert 分卡驻留）。

状态：**Phases 0–2 已实现**（RTN+ReQuant）；GPTQ/GPTAQ / 打包 broadcast 仍为后续。  
相关代码：`auto_quant/calibration/driver.py`（`run_rtn`）、`auto_quant/kernels/requant.py`（`requant_layer`）、`auto_quant/utils/distributed.py`。

---

## 1. 问题与收益预期

### 现状（`torchrun` + RTN+ReQuant）

| 阶段 | 是否已并行 | 说明 |
|------|------------|------|
| Block forward / 攒 \(H\) | ✅ 样本 DP | `local_js` 分片 + `merge_hessian_` |
| RTN `find_params` + fake-quant | ❌ 每卡全做 | 256 expert × 3 Linear × 40 层重复 × world |
| ReQuant `requant_from_config` | ❌ 每卡全做 | 同上，通常更重 |
| 更新 `inps` / 落盘 | 各卡各自 | 权重必须一致 |

### 方案 A 改什么

```text
保持：每人整层权重 + sample DP 攒 H + merge H
改成：求解阶段 rank r 只解 expert 集合 S_r，再同步权重
```

对 Qwen3.5-35B-A3B：一层 ~1.5 GiB，单 Linear 的 \(H\) 很小 → **显存基本不增加**；墙钟主要砍在 RTN+ReQuant 求解段（整 job 不是严格 ÷8，因 forward/merge/I/O 仍在）。

---

## 2. 总体流程（每层）

```text
1. hydrate block（disk-layerwise，与现网一致）
2. [全 rank] FP forward（local samples）→ FPInputsCache / fp_weights
3. [全 rank] 样本 DP forward → 攒各组 H（现有 single-pass hooks）
4. [全 rank] merge_hessian_ 得到全局 H
5. ─── Expert 并行求解边界 ───
6. 划分 work units：每个 quantizable Linear（或 sequential group）一个任务
7. rank r 只对 assigned 子集：
     - RTN: find_params + fake_quantize + 写 mod.weight
     - ReQuant: requant_from_config + 写 mod.weight
8. 同步：把本 rank 更新过的 weight（+ 对应 quantizer 状态）广播/allgather 到所有 rank
9. ─── 边界结束 ───
10. [全 rank] 用一致权重再 forward，更新 inps[local_js]
11. finalize_block / save_activations（与现网一致；见 §5 落盘约定）
```

**不变量**：步骤 10 之前，所有 rank 上该层每个 Linear 的 `weight`（及 phase-1 scale/zero）必须 bit-identical（允许浮点归约顺序误差则需固定策略，见 §6）。

---

## 3. Work 划分策略

### 3.1 任务粒度（推荐）

以 **单个 Linear 全名** 为任务（例如 `mlp.experts.17.down_proj`），而不是整个 expert MLP 绑死：

- gate / up / down 可分给不同 rank（\(H\) 已按 group 备好；同 group 共享 \(H\) 时，持有该 \(H\) 的 rank 都可解组内任意成员，或规定「组的 owner = 组内 first 名的 hash」）。
- 现有 `sequential` group 若共享 \(H\)：merge 后每个 group 一份 \(H\)；组内多个 name 可仍由 **同一 rank** 串行解（实现简单），或拆开（需每 rank 都有该 \(H\) 副本——merge 后本来就有）。

**推荐 v1**：merge 后 **每个 rank 保留全部 group 的 \(H\)**（现状如此），按 Linear 名 round-robin / hash 分配求解；同 group 内多个 Linear 允许落在不同 rank。

### 3.2 分配函数

```text
owner(name) = hash(name) % world_size
# 或：按 experts.{id} 解析 id，owner = id % world_size
# attn / shared / router：可用 rank0 独占，或一并 hash
```

MoE 建议 **按 expert id**：

```text
mlp.experts.{e}.*  →  owner = e % world_size
其余（attn、shared_expert、gate/router）→ owner = 0   # 或单独 round-robin
```

负载：256 expert 在 8 卡上约 32 expert/卡；attn/shared 很少，rank0 略重可接受。v2 再做按 `in_features` 或历史耗时的负载均衡。

### 3.3 单卡 / world=1

`owner ≡ 0`，行为与现网完全一致（无同步）。

---

## 4. 实现切入点（建议补丁位置）

### 4.1 `requant_layer`（优先）

文件：`auto_quant/kernels/requant.py`

当前：

```python
for state in group_states:
    merge_hessian_(...)
    for name in names:
        requant_from_config(...)  # 每卡全跑
        mod.weight.data = Q_new
```

改为：

```python
for state in group_states:
    merge_hessian_(...)
    for name in names:
        if owner(name) != rank:
            continue
        ... requant_from_config ...
        mod.weight.data = Q_new
sync_expert_weights_(full, assigned_names, group)  # 新增
```

### 4.2 RTN phase-1（同层、同划分）

文件：`auto_quant/calibration/driver.py` → `run_rtn`

当前对 `full.items()` 全员 `find_params` + `fake_quantize`。应与 ReQuant **使用同一 `owner(name)`**：

- 非 owner：跳过本地 RTN（权重稍后 sync）
- 注意：`fp_weights` 必须在 RTN **之前** 已 clone（现网已是）；ReQuant 用 FP 锚点，不受「谁做 RTN」影响
- 非 owner 的 `quantizers[key]`：sync 时一并收到 scale/zero，或 owner 算完后 broadcast quantizer buffers

顺序建议固定为：

```text
fp_weights clone
→ 并行 RTN（按 owner）→ sync weights + quantizers
→ 并行 ReQuant（按 owner，H 已 merge）→ sync weights
→ 更新 inps
```

若 ReQuant 只改 int grid、scale 固定：第二次 sync 只需 weight；quantizer 在 RTN sync 后已一致。

### 4.3 GPTQ / GPTAQ 路径（后续）

`run_gptq_family` 里 `fasterquant` 同样每卡全跑。方案 A 同样适用，但：

- GPTAQ 组内共享 \(H\)/\(dXXT\)，且列更新写同一 `mod.weight`；**同一 sequential group 必须同一 owner**，不能把 q/k/v 拆开并行（若它们共享输入且共用 wrapper 状态）。
- v1 可只做 **RTN+ReQuant**；GPTQ-family 列为 v2。

### 4.4 新增分布式原语

文件：`auto_quant/utils/distributed.py`（建议）

```text
[ ] owner_for_linear(name, world, policy="expert_id") -> int
[ ] sync_module_weights_(modules_by_name, name_to_owner, group)
      # 对每个 name: owner broadcast weight tensor（NCCL）
[ ] sync_quantizer_state_(quantizers, name_to_owner, group)
      # scale / zero / bits 等小缓冲
```

实现要点：

- `broadcast` 从 `owner` 发出；非 owner `mod.weight.copy_(buf)`
- dtype 与现网一致（bf16 权重可先 fp32 算再写回）
- expert 数为几百时，逐个 broadcast 可能启动开销大 → v1 可接受；v1.1 打成 `torch.cat` 扁平缓冲一次 broadcast（按 owner 打包）

---

## 5. Disk-layerwise / 落盘

- 现网：各 rank 都 `finalize_block` 写 `layers/layer_XXXX.pt`（或仅 main？需核对 `is_main`）
- 方案 A 在 sync **之后** 落盘 → 任一 rank 写出的层文件应一致
- 约定：**仅 rank0 写** `layers/` 与 `quantizers` 增量，避免多 rank 抢写；或各 rank 写后做校验 hash（更贵）
- `activations/` 仍按 rank 分 shard（不变）

TODO：读 `DiskLayerwiseContext.finalize_block` 是否已有 `is_main` 守卫；若无，一并修。

---

## 6. 正确性与测试

### 6.1 正确性条件

- merge 后的 \(H\)/\(dXXT\) 与单卡一致（已有）
- owner 上的 RTN/ReQuant 数值路径与「该卡独自解该层」相同
- sync 后所有 rank `weight` 一致 → 下一步 `inps` 更新一致（各卡 sample 分片不同，但所用权重相同）

### 6.2 测试计划

| 优先级 | 测试 | 期望 |
|--------|------|------|
| P0 | world=1，开关 on/off | bit-identical 或严格对齐现网 |
| P0 | 单层 toy MoE，world=2，对比 world=1 权重 | max abs diff &lt; 容差（理想 0） |
| P1 | Qwen3.5 抽 1 层，8 卡 vs 1 卡 | 该层 state_dict 对齐 |
| P1 | 端到端短校准 PPL smoke | 不崩溃、PPL 同量级 |
| P2 | resume + disk-layerwise | 中断后续跑权重仍一致 |

### 6.3 配置开关

```yaml
# ExperimentConfig / CLI
expert_parallel_solve: false   # 默认关，保持现网
# 或
solve_parallel: auto | off | expert
```

`auto`：`world>1` 且检测到 MoE experts 时开启。

---

## 7. 显存与性能注意

| 项目 | 结论 |
|------|------|
| 每卡仍 hydrate 整层 | 显存 ≈ 现网，不额外涨 |
| 每卡仍持有全部 \(H\)（merge 后） | 小；若以后只广播 assigned 的 \(H\) 可再省，非必须 |
| Sync 通信量 | 每层约 1.5 GiB 量级权重 allgather/broadcast（仅变更的 expert 子集可只传 subset，更好） |
| 优化 | **只 broadcast 本层被改写的参数**（owner 集合），attn 若 rank0-only 则只从 0 发出一次 |
| 风险 | 逐 tensor broadcast 延迟；应用打包；NCCL + disk I/O 交错时注意勿在 sync 中点落盘 |

---

## 8. 分阶段 TODO 清单

### Phase 0 — 度量（先做，指导是否值得）

- [x] 在 `run_rtn` 一层内打日志：`t_fp_fwd` / `t_rtn` / `t_rtn_sync` / `t_requant` / `t_inps_upd` / `t_save`
- [ ] 用现网 8 卡跑 1～2 层，确认 `t_rtn + t_requant` 占比（若 &lt;20%，方案 A 收益有限，需重估）

### Phase 1 — 基础设施

- [x] `owner_for_linear` + 单测（expert id / 非 expert → 0）
- [x] `broadcast_tensor_` / `sync_module_weights_`（world=1 no-op 单测；多卡用 torchrun 手测）
- [x] 配置项 `expert_parallel_solve` + CLI + 写入 `config.yaml`

### Phase 2 — RTN+ReQuant 接入

- [x] `run_rtn`：按 owner 做 RTN；sync weight + quantizer
- [x] `requant_layer`：按 owner 做 ReQuant；sync weight
- [x] disk-layerwise：仅 main 写层文件（已有 `dp.is_main()`）
- [x] world=1 单测；world=2 对齐留给手测

### Phase 3 — 硬化

- [ ] 打包 broadcast，降低几百次 NCCL 启动开销
- [ ] 只同步 dirty 参数名列表
- [ ] Qwen3.5-35B 短跑对比墙钟与 PPL
- [ ] 文档：与 `acts_device` / sample DP 的关系说明
- [x] 单卡 intra-rank 多 expert 并行求解（顶层 `solve_intra_parallel` / `--solve-intra-parallel`：ReQuant 为同 shape batch 维拼接，`0/auto`=本卡该 shape 全量；已移除 ThreadPool；GPTQ/GPTAQ 仍为 threads+streams 且 auto 封顶 8；与跨卡 `expert_parallel_solve` 可叠加）

### Phase 4 — 可选扩展

- [ ] GPTQ/GPTAQ：按 **sequential group** 为 owner 粒度接入
- [ ] 负载均衡（按耗时或 `numel`）
- [ ] 非 MoE 大模型：按 Linear `numel` 分片求解（同一套 sync）

---

## 9. 明确不做（本方案范围外）

- ❌ AutoRound 式：把 expert 权重常驻拆到不同 GPU（省大模型显存）
- ❌ 按 expert 拆 block forward / 拆路由（样本 DP 已覆盖 forward 并行）
- ❌ 为加速而把 `FPInputsCache` 强行全上 GPU（独立议题，见 `acts_device`）
- ❌ 改变 ReQuant / GPTAQ 数值公式

---

## 10. 建议落地顺序（一句话）

**先 Phase 0 打点确认求解段占比 → Phase 1 同步原语 → Phase 2 只接 RTN+ReQuant → 用 1 层对齐测过再开全模。**

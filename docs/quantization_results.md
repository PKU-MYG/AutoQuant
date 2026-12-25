# 量化结果汇总

更新时间：2026-11-03 10:26:45 UTC。范围：本项目 `outputs/` 中全部已保存的量化运行及评测记录。数值来自现有 JSON；缺失指标以 `—` 表示，失败或部分完成的评测单独列出。

**实验约定：所有量化运行必须开启 ClipSearch（`clip_scale_search=true`；命令行显式使用 `--clip-scale-search`）。** **自 2026-12-25 起，新的实验默认同时使用完整的 QuaRot（R1、R2、跨注意力头的 Hadamard 变换、R4；量化 K cache 时另加 R3）与 ClipSearch，消融实验须显式关闭；下表中的历史结果早于该约定，保持原样。** 下表分别标注基础算法、旋转、ReQuant 与 ClipSearch。ReQuant 是附加的 refinement，基础算法仍按 RTN / GPTQ / GPTAQ 记录；BF16 原始模型不适用这些量化选项。当前保存了 RTN、GPTQ 结果，未发现 GPTAQ 运行结果。

GitHub 归档：[结果与运行记录](results/2026-11-03/README.md)保存下表引用的 JSON、配置、命令及 gzip 压缩日志；[清单](results/2026-11-03/manifest.json)包含原始文件与归档文件的 SHA-256。表中数值保留本次统计快照，模型权重和缓存不在该归档中。

## 结果概览

本次 BF16 重测：**已完成**；开始于 `2026-10-31T01:50:39.334660+00:00`，结束于 `2026-10-31T02:16:59.969102+00:00`。[日志（gzip）](results/2026-11-03/qwen38-27b-bf16/eval_ppl_acc_20261031T015039Z/eval.log.gz) · [启动命令](results/2026-11-03/qwen38-27b-bf16/eval_ppl_acc_20261031T015039Z/command.sh)。

RTN + 旋转 + ReQuant + ClipSearch 准确率：**已完成 10/10 项任务**。使用 HF/PyTorch 后端恢复 64 个 down_proj 的在线 Hadamard 补偿，4 GPU dispatch，`auto:8`（最大 batch 64）；任务仍为完整 10 项、zero-shot、seed 0、最大长度 2048。[日志（gzip）](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_hf_20261031T033021Z/eval.log.gz) · [启动命令](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_hf_20261031T033021Z/command.sh)。

Qwen3.8 RTN + ReQuant（4 sweeps / 2 candidates）+ QuaRot + ClipSearch：量化已完成，PPL **已完成**。使用与此前相同的 HF/PyTorch、WikiText-2 raw test、2048 序列长度及全部窗口。[命令](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/eval_ppl_20261103T102150Z/command.sh) · [状态](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/eval_ppl_20261103T102150Z/run_status.json)

Qwen3.8 GPTQ + ReQuant（4 sweeps / 2 candidates）+ QuaRot + ClipSearch：量化已完成，PPL **已完成**。评测使用与此前相同的 HF/PyTorch、WikiText-2 raw test、2048 序列长度及全部窗口。[命令](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z/command.sh) · [状态](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z/run_status.json)

Qwen3.8 GPTQ + QuaRot + ClipSearch（ReQuant 关闭）PPL：**已完成**。HF/PyTorch、WikiText-2 raw test、序列长度 2048、不限制窗口数；与 RTN + QuaRot + ReQuant + ClipSearch 使用相同参数。[命令](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/command.sh) · [状态](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/run_status.json)

Qwen3.8 RTN + ReQuant + QuaRot（vLLM） 准确率：**已完成**。使用原生 vLLM + AutoQuant 在线 Hadamard 适配，TP=4，eager；模型权重保持不变。[命令](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085756Z/command.sh) · [日志（gzip）](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085756Z/eval.log.gz)

Qwen3.5 GPTQ + QuaRot（vLLM） 准确率：**已完成**。使用原生 vLLM + AutoQuant 在线 Hadamard 适配，TP=4，eager；模型权重保持不变。[命令](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T100307Z/command.sh) · [日志（gzip）](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T100307Z/eval.log.gz)

Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） 准确率：**已完成**。使用原生 vLLM + AutoQuant 在线 Hadamard 适配，TP=4，eager；模型权重保持不变。[命令](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/command.sh) · [日志（gzip）](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/eval.log.gz)

Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） 准确率：**已完成**。使用原生 vLLM + AutoQuant 在线 Hadamard 适配，TP=4，eager；模型权重保持不变。[命令](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261102T094216Z/command.sh) · [日志（gzip）](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261102T094216Z/eval.log.gz)

| 模型 / 实验 | 基础算法 | 旋转 | ReQuant | ClipSearch | 精度 | 校准窗口 × 长度 | 量化耗时 / 分钟 | WikiText-2 PPL ↓ | 10 项 acc_avg ↑ | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Qwen3.5-35B-A3B / GPTQ + QuaRot](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024) | GPTQ | 是（QuaRot） | 否 | 是 | W4A16 | 256 × 1024 | 22.38 | [6.7511](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_compare_20261027T012740Z/quant_results.json) | [72.04%](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T100307Z/qa_results.json)（vLLM） | 量化完成；QA 10/10 |
| [Qwen3.8-27B / RTN + ReQuant](results/2026-11-03/qwen38-27b-w4a16-rtn-requant) | RTN | 否 | 是 | 是 | W4A16 | 128 × 2048 | 92.10 | [7.6105](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_ppl_compare_20261027T012832Z/quant_results.json) | [68.91%](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_acc_vllm_20261027T051347Z/qa_results.json)（vLLM） | 量化完成；QA 10/10 |
| [Qwen3.8-27B / RTN + ReQuant + QuaRot](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024) | RTN | 是（QuaRot） | 是 | 是 | W4A16 | 256 × 1024 | 95.42 | [7.3423](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T015721Z/quant_results.json) | [69.76%](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085756Z/qa_results.json)（vLLM） | 量化完成；QA 10/10 |
| [Qwen3.8-27B / GPTQ + QuaRot](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024) | GPTQ | 是（QuaRot） | 否 | 是 | W4A16 | 256 × 1024 | 23.44 | [7.3071](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/quant_results.json) | [69.64%](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/qa_results.json)（vLLM） | 量化完成；QA 10/10 |
| [Qwen3.8-27B / GPTQ + ReQuant（4 sweeps）+ QuaRot](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024) | GPTQ | 是（QuaRot） | 是 | 是 | W4A16 | 256 × 1024 | 186.82 | [7.2603](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z/quant_results.json) | [70.26%](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261102T094216Z/qa_results.json)（vLLM） | 量化完成；QA 10/10 |
| [Qwen3.8-27B / RTN + ReQuant（4 sweeps）+ QuaRot](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024) | RTN | 是（QuaRot） | 是 | 是 | W4A16 | 256 × 1024 | 173.22 | [7.3591](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/eval_ppl_20261103T102150Z/quant_results.json) | — | 量化、PPL 完成；QA 未完成 |
| [Qwen3.8-27B / BF16（10-27）](results/2026-11-03/qwen38-27b-bf16/eval_acc_vllm_20261027T091044Z) | 未量化 | 不适用 | 不适用 | 不适用 | BF16 | — | — | — | 70.65% | 历史 QA 10/10 |
| [Qwen3.8-27B / BF16（10-31）](results/2026-11-03/qwen38-27b-bf16/eval_ppl_acc_20261031T015039Z) | 未量化 | 不适用 | 不适用 | 不适用 | BF16 | — | — | 7.0499 | 70.68% | QA 10/10 |

量化耗时使用 `run_summary.json.elapsed_min`，仅统计量化阶段，不含模型加载、最终导出与后续评测。`acc_avg` 是 10 个任务主指标百分数的等权平均，C-Eval 作为一个任务；跨模型或跨后端的分数不用于单独归因量化损失。

## 量化配置与产物

已完成的量化均为对称、per-output-channel 的 W4A16（`group_size=-1`），使用 NeuralMagic/Open-Platypus 校准数据、clip scale search、seed 0、batch size 1、4 个 torchrun rank，以及逐层磁盘加载。已逐一核对所有已完成运行的 `run_summary.json` 的 `clip_scale_search=true`，并与对应 `config.yaml` 的 `quant.clip_scale_search` 一致。评测阶段加载这些已有权重；ClipSearch 属于量化阶段的参数。下面的“量化模块数”是 `quantized_layers` 字段，不是 Transformer block 数。

| 模型 / 实验 | ReQuant | 旋转 | act_order 配置值 | 保存 / 预期 blocks | 量化模块数 | HF 分片 | HF 权重文件总大小 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | 关闭 | QuaRot + online compensation | false | 40/40 | 31,030 | 22/22 | 71.90 GB / 66.97 GiB |
| Qwen3.8-27B / RTN + ReQuant | 2 sweeps / 2 candidates | 关闭 | true | 64/64 | 496 | 15/15 | 55.56 GB / 51.75 GiB |
| Qwen3.8-27B / RTN + ReQuant + QuaRot | 2 sweeps / 2 candidates | QuaRot + online compensation | true | 64/64 | 496 | 15/15 | 55.56 GB / 51.75 GiB |
| Qwen3.8-27B / GPTQ + QuaRot | 关闭 | QuaRot + online compensation | false | 64/64 | 496 | 15/15 | 55.56 GB / 51.75 GiB |
| Qwen3.8-27B / GPTQ + ReQuant（4 sweeps）+ QuaRot | 4 sweeps / 2 candidates | QuaRot + online compensation | false | 64/64 | 496 | 15/15 | 55.56 GB / 51.75 GiB |
| Qwen3.8-27B / RTN + ReQuant（4 sweeps）+ QuaRot | 4 sweeps / 2 candidates | QuaRot + online compensation | true | 64/64 | 496 | 15/15 | 55.56 GB / 51.75 GiB |

RTN 的 `act_order` 只是配置中保存的值；它不代表 RTN 执行了 GPTQ 的列排序。两份 Qwen3.8 RTN 实验的校准 token 总量均为 262,144，但窗口长度不同。

已完成 checkpoint 都有 `final=true` 的提交记录，索引列出的 safetensors 分片均存在。当前均未发现各自输出目录下的 `int4/` 打包产物：这里的 W4 权重以 BF16 fake-quant 形式存储，文件大小不能当作紧凑 INT4 的体积。已有 Qwen3.8 vLLM 评测明确记录 `low_bit_kernels=false`。

| 实验 | 配置 | 量化摘要 | 提交清单 | 量化日志 |
| --- | --- | --- | --- | --- |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | [config.yaml](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/config.yaml) | [run_summary.json](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/run_summary.json) | [checkpoint_manifest.json](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/checkpoint_manifest.json) | [run.log.gz](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/run.log.gz) |
| Qwen3.8-27B / RTN + ReQuant | [config.yaml](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/config.yaml) | [run_summary.json](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/run_summary.json) | [checkpoint_manifest.json](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/checkpoint_manifest.json) | [quantize.log.gz](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/quantize.log.gz) |
| Qwen3.8-27B / RTN + ReQuant + QuaRot | [config.yaml](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/config.yaml) | [run_summary.json](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/run_summary.json) | [checkpoint_manifest.json](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/checkpoint_manifest.json) | [run.log.gz](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/run.log.gz) |
| Qwen3.8-27B / GPTQ + QuaRot | [config.yaml](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/config.yaml) | [run_summary.json](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/run_summary.json) | [checkpoint_manifest.json](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/checkpoint_manifest.json) | [run.log.gz](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/run.log.gz) |
| Qwen3.8-27B / GPTQ + ReQuant（4 sweeps）+ QuaRot | [config.yaml](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/config.yaml) | [run_summary.json](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/run_summary.json) | [checkpoint_manifest.json](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/checkpoint_manifest.json) | [run.log.gz](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/run.log.gz) |
| Qwen3.8-27B / RTN + ReQuant（4 sweeps）+ QuaRot | [config.yaml](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/config.yaml) | [run_summary.json](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/run_summary.json) | [checkpoint_manifest.json](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/checkpoint_manifest.json) | [run.log.gz](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/run.log.gz) |

## PPL

语料为 WikiText-2 raw test，序列长度 2048，`max_batches` 未设上限（null 或 0）。已有日志均显示使用 145 个完整窗口；本次原始模型 tokenization 为 297,193 tokens，145 × 2048 = 296,960 tokens，末尾不足一个窗口的 233 tokens 不参与计算。每个窗口按 next-token 预测计算 PPL。

PPL 后端为 **Hugging Face Transformers / PyTorch（BF16，逐层前向）**；这部分没有使用 vLLM。旋转量化模型会按 checkpoint 配置恢复在线 Hadamard 补偿。准确率评测中，Qwen3.8 无旋转量化版及 BF16 使用 **vLLM**；旋转量化版保留历史 **HF/PyTorch** 成绩，并补充带在线 Hadamard 的 **vLLM** 评测，详见下方 QA 表。

| 模型 / 实验 | 评测目录 | PPL | PPL 阶段 / 秒 | 来源 |
| --- | --- | --- | --- | --- |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_ppl | 6.751124 | 561.40 | [结果](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl/quant_results.json) / [设置](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl/summary.json) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_ppl_compare_20261027T012740Z | 6.751124 | 557.56 | [结果](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_compare_20261027T012740Z/quant_results.json) / [设置](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_compare_20261027T012740Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant | eval_ppl_compare_20261027T012832Z | 7.610531 | 175.82 | [结果](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_ppl_compare_20261027T012832Z/quant_results.json) / [设置](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_ppl_compare_20261027T012832Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant + QuaRot | eval_ppl_20261031T015721Z | 7.342332 | 228.03 | [结果](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T015721Z/quant_results.json) / [设置](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T015721Z/summary.json) |
| Qwen3.8-27B / GPTQ + QuaRot | eval_ppl_20261031T125657Z | 7.307121 | 227.49 | [结果](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/quant_results.json) / [设置](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/summary.json) |
| Qwen3.8-27B / GPTQ + ReQuant（4 sweeps）+ QuaRot | eval_ppl_20261102T093723Z | 7.260282 | 227.32 | [结果](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z/quant_results.json) / [设置](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant（4 sweeps）+ QuaRot | eval_ppl_20261103T102150Z | 7.359121 | 226.86 | [结果](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/eval_ppl_20261103T102150Z/quant_results.json) / [设置](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/eval_ppl_20261103T102150Z/summary.json) |
| Qwen3.8-27B / BF16 | eval_ppl_acc_20261031T015039Z | 7.049932 | 175.38 | [结果](results/2026-11-03/qwen38-27b-bf16/eval_ppl_acc_20261031T015039Z/fp_results.json) / [设置](results/2026-11-03/qwen38-27b-bf16/eval_ppl_acc_20261031T015039Z/summary.json) |

重复测得的 Qwen3.5 PPL 保留为两条记录。未发现任何已完成的 KL 指标。

## 准确率：完整 10 项任务

全部完整 QA 记录采用 zero-shot、seed 0、全量任务样本、最大上下文长度 2048，未应用聊天模板。完整评测覆盖 28,918 道题、85,505 个 likelihood 请求。表内数值单位为 %；主指标优先采用 `acc_norm`，任务没有该指标时采用 `acc`。

| 任务 | 主指标 | 样本数 | Qwen3.5 GPTQ + QuaRot（HF） | Qwen3.8 RTN + ReQuant | Qwen3.8 BF16（10-27） | Qwen3.8 RTN + ReQuant + QuaRot（HF） | Qwen3.8 BF16（10-31） | Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | Qwen3.5 GPTQ + QuaRot（vLLM） | Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| piqa | acc_norm | 1838 | 82.97 | 81.77 | 81.94 | 81.50 | 81.77 | 81.18 | 83.79 | 81.88 | 81.28 |
| hellaswag | acc_norm | 10042 | 82.15 | 82.20 | 82.94 | 82.30 | 82.90 | 82.33 | 82.08 | 82.14 | 82.21 |
| arc_easy | acc_norm | 2376 | 79.97 | 77.44 | 73.19 | 75.13 | 73.06 | 75.59 | 79.63 | 74.71 | 75.42 |
| arc_challenge | acc_norm | 1172 | 61.86 | 58.79 | 58.62 | 59.98 | 58.70 | 60.32 | 61.26 | 58.87 | 59.04 |
| winogrande | acc | 1267 | 73.88 | 76.87 | 75.77 | 76.01 | 76.01 | 76.09 | 74.27 | 75.93 | 76.16 |
| openbookqa | acc_norm | 500 | 44.60 | 45.80 | 46.80 | 45.20 | 46.80 | 45.00 | 44.00 | 44.60 | 44.60 |
| social_iqa | acc | 1954 | 52.41 | 52.15 | 52.97 | 52.15 | 53.12 | 52.30 | 51.79 | 51.43 | 52.66 |
| boolq | acc | 3270 | 87.22 | 71.96 | 86.73 | 81.77 | 86.57 | 81.56 | 87.19 | 78.04 | 85.72 |
| lambada_openai | acc | 5153 | 72.79 | 72.21 | 73.01 | 72.29 | 72.91 | 73.12 | 74.25 | 73.04 | 73.37 |
| ceval-valid | acc_norm | 1346 | 81.80 | 69.91 | 74.52 | 69.76 | 74.96 | 70.13 | 82.17 | 75.78 | 72.14 |
| acc_avg | 10 项等权平均 | 28,918 | 71.97 | 68.91 | 70.65 | 69.61 | 70.68 | 69.76 | 72.04 | 69.64 | 70.26 |

### Qwen3.8 量化与 BF16 的差值（基线：Qwen3.8 BF16（10-31））

两者均使用 vLLM 0.19.1、lm-eval 0.4.12、TP=4、单 replica、BF16 计算。差值为“量化百分数 − BF16 百分数”，单位为百分点，按表内已保存的百分数计算。

| 任务 | RTN + ReQuant W4 | BF16 | 差值 / pp |
| --- | --- | --- | --- |
| piqa | 81.77 | 81.77 | +0.00 |
| hellaswag | 82.20 | 82.90 | -0.70 |
| arc_easy | 77.44 | 73.06 | +4.38 |
| arc_challenge | 58.79 | 58.70 | +0.09 |
| winogrande | 76.87 | 76.01 | +0.86 |
| openbookqa | 45.80 | 46.80 | -1.00 |
| social_iqa | 52.15 | 53.12 | -0.97 |
| boolq | 71.96 | 86.57 | -14.61 |
| lambada_openai | 72.21 | 72.91 | -0.70 |
| ceval-valid | 69.91 | 74.96 | -5.05 |
| acc_avg | 68.91 | 70.68 | -1.77 |

RTN + 旋转 + ReQuant + ClipSearch 的 10 项 **acc_avg 为 69.61%**；相对无旋转版 68.91% 的差值为 **+0.70 pp**，相对 BF16 70.68% 的差值为 **-1.07 pp**。旋转版使用 HF 后端，另外两者使用 vLLM；两份量化的校准窗口长度也不同，差值不能单独归因于旋转。

同一 checkpoint 的 HF / vLLM 对照（保留在线旋转）：

| 模型 | HF acc_avg / % | vLLM acc_avg / % | vLLM − HF / pp | 来源 |
| --- | --- | --- | --- | --- |
| Qwen3.8 RTN + ReQuant + QuaRot | 69.61 | 69.76 | +0.15 | [vLLM 结果](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085756Z/qa_results.json) |
| Qwen3.5 GPTQ + QuaRot | 71.97 | 72.04 | +0.07 | [vLLM 结果](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T100307Z/qa_results.json) |

Qwen3.5 vLLM 文件一致性核验：首轮虽完成 10/10 项、均分 72.28%，但 `files_unchanged_during_qa=false`；首轮未保存逐文件清单，无法定位指纹差异的具体文件或确认原因。该轮仅保留原始记录，不作为主表结论。后续同参数完整重跑为 **72.04%**，运行前后逐文件清单相同，且评测器的文件一致性标记为 true。两轮分数差异的原因未单独验证。

[首轮完整结果](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085756Z/qa_results.json) · [采用的重跑结果](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T100307Z/qa_results.json) · [运行前清单](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T100307Z/checkpoint_before.json) · [运行后清单](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T100307Z/checkpoint_after.json)

| 任务 | 首轮（文件校验未通过）/ % | 核验重跑（采用）/ % |
| --- | --- | --- |
| piqa | 83.79 | 83.79 |
| hellaswag | 82.06 | 82.08 |
| arc_easy | 80.09 | 79.63 |
| arc_challenge | 62.20 | 61.26 |
| winogrande | 74.66 | 74.27 |
| openbookqa | 44.40 | 44.00 |
| social_iqa | 52.46 | 51.79 |
| boolq | 87.19 | 87.19 |
| lambada_openai | 74.27 | 74.25 |
| ceval-valid | 81.72 | 82.17 |
| acc_avg | 72.28 | 72.04 |

Qwen3.8 RTN + QuaRot + ReQuant + ClipSearch 的 vLLM acc_avg 为 **69.76%**，相对同为 vLLM 的 BF16 为 **-0.92 pp**，相对无旋转 RTN + ReQuant + ClipSearch 为 **+0.85 pp**；两份量化仍使用不同的校准窗口长度。

### Qwen3.8 同条件对比：RTN / GPTQ 与 ReQuant 轮数

各轮 ACC 均已完成 10/10 项、28,918 道题，使用 vLLM、TP=4、zero-shot、seed 0、最大长度 2048；PPL 使用 HF/PyTorch、WikiText-2 raw test、145 × 2048 完整窗口。下表量化模型的校准数据均为 256 × 1024。

| 基础算法 | 旋转 | ReQuant | ClipSearch | 精度 | PPL ↓ | vLLM ACC / % ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| 未量化 | 不适用 | 不适用 | 不适用 | BF16 | 7.049932 | 70.68 |
| RTN | QuaRot | 开启，2 sweeps | 开启 | W4A16 | 7.342332 | 69.76 |
| GPTQ | QuaRot | 关闭 | 开启 | W4A16 | 7.307121 | 69.64 |
| GPTQ | QuaRot | 开启，4 sweeps | 开启 | W4A16 | 7.260282 | 70.26 |

（2026-12-23 及以前的 GPTQ / GPTAQ + ReQuant 结果均不含残差流补偿，对应现在的 `--requant-reference-scope paired`。）GPTQ + ReQuant（4 sweeps）相对 GPTQ（ReQuant 关闭）：ACC **+0.62 pp**，PPL **-0.046839**；相对 RTN + ReQuant（2 sweeps）：ACC **+0.50 pp**，PPL **-0.082051**。相对 BF16 的 ACC 差值为 **-0.42 pp**。RTN 对比同时改变基础算法和 ReQuant 轮数。

GPTQ + ReQuant（4 sweeps）的 ACC 与 PPL 均已核对评测协议、完整覆盖范围及评测前后完整文件 SHA-256。[ACC 验证](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261102T094216Z/comparison_validation.json) · [PPL 验证](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z/comparison_validation.json) · [完整 ACC](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261102T094216Z/qa_results.json) · [PPL 结果](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z/quant_results.json)

### Qwen3.8 GPTQ + QuaRot + ClipSearch（ReQuant 关闭）

本次 vLLM 10 项全量 acc_avg 为 **69.64%**。BF16 和两份旋转量化模型均使用 vLLM、TP=4、zero-shot、seed 0、最大长度 2048；每组 28,918 道题。两份旋转量化校准窗口均为 256 × 1024，但基础算法及 ReQuant 设置不同。

| 任务 | BF16 / % | RTN + QuaRot + ReQuant + ClipSearch / % | GPTQ + QuaRot + ClipSearch / % | GPTQ − BF16 / pp | GPTQ − RTN / pp |
| --- | --- | --- | --- | --- | --- |
| piqa | 81.77 | 81.18 | 81.88 | +0.11 | +0.70 |
| hellaswag | 82.90 | 82.33 | 82.14 | -0.76 | -0.19 |
| arc_easy | 73.06 | 75.59 | 74.71 | +1.65 | -0.88 |
| arc_challenge | 58.70 | 60.32 | 58.87 | +0.17 | -1.45 |
| winogrande | 76.01 | 76.09 | 75.93 | -0.08 | -0.16 |
| openbookqa | 46.80 | 45.00 | 44.60 | -2.20 | -0.40 |
| social_iqa | 53.12 | 52.30 | 51.43 | -1.69 | -0.87 |
| boolq | 86.57 | 81.56 | 78.04 | -8.53 | -3.52 |
| lambada_openai | 72.91 | 73.12 | 73.04 | +0.13 | -0.08 |
| ceval-valid | 74.96 | 70.13 | 75.78 | +0.82 | +5.65 |
| acc_avg | 70.68 | 69.76 | 69.64 | -1.04 | -0.12 |

[完整 Acc 结果](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/qa_results.json) · [命令](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/command.sh) · [运行前文件清单](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/checkpoint_before.json) · [运行后文件清单](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/checkpoint_after.json)

Acc 与 PPL 分别运行；GPTQ PPL 结果见下方同口径对照。

文件核验说明：原始元数据标记 `files_unchanged_during_qa=false` 保留不改；文件名和大小一致，7 个分片的旧 `mtime_ns` 出现小于 10 ms 的变化。全部 **1,199 个导出张量**已与提交的量化层文件、旋转 non-block 文件及原始复制张量逐位比较，全部一致，因此采纳本次分数。未采集评测前的完整内容哈希；这项检查验证当前导出权重与量化产物一致，不能表述为评测前后字节哈希一致。

[逐张量核验](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/checkpoint_content_audit.json) · [元数据差异和采纳依据](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/checkpoint_integrity_review.json)

PPL：BF16 **7.049932**，RTN + ReQuant W4 **7.610531**，量化后增加 **0.560599**（**7.95%**）。

RTN + QuaRot + ReQuant + ClipSearch 的 PPL 为 **7.342332**，相对 BF16 的差值为 **+0.292401**（**+4.15%**）；相对无旋转量化版的差值为 **-0.268198**。两份量化的校准窗口长度不同，因此此比较同时包含旋转与校准设置的差异。

### Qwen3.8 GPTQ 与 RTN + ReQuant 的 PPL 对比

同一 Qwen3.8-27B，WikiText-2 raw test，2048 tokens/window，全部 145 个完整窗口，HF/PyTorch BF16 逐层前向；两份量化均为 W4A16、QuaRot、ClipSearch，校准窗口均为 256 × 1024。PPL 越低越好。

| 算法 | 旋转 | ReQuant | ClipSearch | PPL ↓ | 来源 |
| --- | --- | --- | --- | --- | --- |
| BF16 | 不适用 | 不适用 | 不适用 | 7.049932 | [结果](results/2026-11-03/qwen38-27b-bf16/eval_ppl_acc_20261031T015039Z/fp_results.json) |
| RTN | QuaRot | 开启 | 开启 | 7.342332 | [结果](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T015721Z/quant_results.json) |
| GPTQ | QuaRot | 关闭 | 开启 | 7.307121 | [结果](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/quant_results.json) |

GPTQ 相对 RTN + ReQuant 的 PPL 差值为 **-0.035212**（**-0.48%**）。该对比同时改变基础算法和 ReQuant 设置，不能单独归因于 ReQuant。

本次 PPL 运行前后，对全部权重分片及配置/tokenizer 文件的完整内容计算 SHA-256，结果一致；校验不依赖文件修改时间。[运行前内容哈希](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/checkpoint_content_before.json) · [运行后内容哈希](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/checkpoint_content_after.json)

### QA 运行方式与耗时

Qwen3.5 与 Qwen3.8 旋转模型的历史 HF 评测均恢复了在线 Hadamard。本次 vLLM 适配通过 vLLM worker 扩展与命名 collective_rpc 恢复相同补偿，保持量化权重不变，使用 eager 和原生 Triton MoE；四卡输入先做全维 Hadamard 再取本 rank 分片，共享专家在同一 CUDA stream 上执行。dense 四卡补偿与手工全维旋转后的原生分片计算逐元素一致，MoE 测试最大误差 0.001953，兼容性回归 46 项通过。Qwen3.8 无旋转模型及 BF16 基线通过 vLLM 运行。吞吐对应各自的评测工作负载，比较时需要同时考虑模型与后端设置。

本次 Qwen3.8 HF 评测在 [分卡配置](../eval/distribute.py) 中补充 `Qwen3_5DecoderLayer`，使完整 decoder 层保留在同一张 GPU；分卡预检查及本次完整评测均通过。

| 模型 | 后端 | GPU 方式 | QA 总耗时 / 秒 | 题 / 秒 | 请求 / 秒 | 计分 token / 秒 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5 GPTQ + QuaRot（HF） | hf | dispatch / 4 GPU | 6049.09 | 4.81 | 14.58 | 238.40 | [完整 QA](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_hf_auto64_20261027T060542Z/qa_results.json) |
| Qwen3.8 RTN + ReQuant | vllm | TP=4 / 1 replica | 1374.90 | 24.56 | 79.99 | 1308.14 | [完整 QA](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_acc_vllm_20261027T051347Z/qa_results.json) |
| Qwen3.8 BF16（10-27） | vllm | TP=4 / 1 replica | 1384.34 | 24.39 | 79.85 | 1305.92 | [完整 QA](results/2026-11-03/qwen38-27b-bf16/eval_acc_vllm_20261027T091044Z/qa_results.json) |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | hf | dispatch / 4 GPU | 4054.22 | 7.21 | 21.88 | 357.80 | [完整 QA](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_hf_20261031T033021Z/qa_results.json) |
| Qwen3.8 BF16（10-31） | vllm | TP=4 / 1 replica | 1376.39 | 24.55 | 79.93 | 1307.16 | [完整 QA](results/2026-11-03/qwen38-27b-bf16/eval_ppl_acc_20261031T015039Z/qa_results.json) |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | vllm | TP=4 / 1 replica | 2618.74 | 11.98 | 37.45 | 612.47 | [完整 QA](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085756Z/qa_results.json) |
| Qwen3.5 GPTQ + QuaRot（vLLM） | vllm | TP=4 / 1 replica | 899.99 | 38.62 | 134.16 | 2194.02 | [完整 QA](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T100307Z/qa_results.json) |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | vllm | TP=4 / 1 replica | 2577.30 | 12.08 | 37.58 | 614.65 | [完整 QA](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/qa_results.json) |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | vllm | TP=4 / 1 replica | 2622.31 | 11.68 | 37.54 | 614.00 | [完整 QA](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261102T094216Z/qa_results.json) |

题/秒的分母是任务 wall time；请求/秒、计分 token/秒的分母是 inference time；QA 总耗时包含初始化。它们是 likelihood 评测吞吐，生成 token 数未记录。vLLM 设置为 `max_num_seqs=32`、`max_num_batched_tokens=2048`、`gpu_memory_utilization=0.7`、`enforce_eager=true`；Qwen3.5 HF 批量为 `auto:2`，本次 Qwen3.8 旋转版为 `auto:8`，两者最大 batch 均为 64。

## 全部评测运行记录

完整 QA 主表仅采纳 `coverage.complete=true` 且完成 10/10 任务的记录。以下保留初始化失败、运行中断、部分结果和重复 PPL。目录名称中的 `T…Z` 时间为 UTC；旧日志文本显示的本地时间可能不同。

| 模型 / 实验 | 目录 | 状态 / 保留的部分结果 | 来源 |
| --- | --- | --- | --- |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval | 缺少 lm_eval；已有 PPL 前向日志，但没有持久化数值摘要 | [记录（gzip）](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval/eval.log.gz) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_acc_hf_20261027T045307Z | 日志停在模型移到 GPU；未找到完成摘要，终止原因未记录 | [记录（gzip）](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_hf_20261027T045307Z/eval.log.gz) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_acc_hf_20261027T050548Z | 前置断言失败：vLLM 未完成 10 项任务，HF 队列停止 | [记录（gzip）](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_hf_20261027T050548Z/eval.log.gz) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_acc_hf_20261027T051730Z | TypedDict extra_items 导入兼容错误 | [记录（gzip）](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_hf_20261027T051730Z/eval.log.gz) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_acc_hf_20261027T054121Z | 只保存 ARC-Challenge 主指标 61.86%；ARC-Easy 进行中停止，无总分 | [记录（gzip）](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_hf_20261027T054121Z/eval.log.gz) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_acc_hf_auto64_20261027T060542Z | QA 完成 10/10 | [记录](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_hf_auto64_20261027T060542Z/summary.json) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_acc_vllm_20261031T085045Z | 未启动；已改为后续修复后的评测队列 | [记录](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085045Z/run_status.json) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_acc_vllm_20261031T085756Z | QA 完成 10/10；文件一致性标记未通过，保留分数 72.28%，另行补跑核验，不作为主表结果 | [记录](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085756Z/summary.json) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_acc_vllm_20261031T100307Z | QA 完成 10/10；额外保存前后逐文件清单 | [记录](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T100307Z/summary.json) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_ppl | PPL 完成 | [记录](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl/summary.json) |
| Qwen3.5-35B-A3B / GPTQ + QuaRot | eval_ppl_compare_20261027T012740Z | PPL 完成 | [记录](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_compare_20261027T012740Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant | eval_acc_vllm_20261027T044906Z | 0/10；ZeroDivisionError，分数为空 | [记录](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_acc_vllm_20261027T044906Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant | eval_acc_vllm_20261027T045503Z | vLLM Engine core 初始化失败 | [记录](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_acc_vllm_20261027T045503Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant | eval_acc_vllm_20261027T045912Z | 2/10；ARC-Challenge 58.96%、ARC-Easy 77.40%；部分均值 68.18%，其余 EngineDeadError | [记录](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_acc_vllm_20261027T045912Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant | eval_acc_vllm_20261027T050803Z | 0/10；EngineDeadError，分数为空 | [记录](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_acc_vllm_20261027T050803Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant | eval_acc_vllm_20261027T051347Z | QA 完成 10/10 | [记录](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_acc_vllm_20261027T051347Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant | eval_ppl_compare_20261027T012832Z | PPL 完成 | [记录](results/2026-11-03/qwen38-27b-w4a16-rtn-requant/eval_ppl_compare_20261027T012832Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant + QuaRot | eval_acc_hf_20261031T033021Z | QA 完成 10/10 | [记录](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_hf_20261031T033021Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant + QuaRot | eval_acc_vllm_20261031T085045Z | 模型加载后初始化失败：apply_model 函数无法跨进程序列化；未产生分数，后续已改为 worker 扩展接口 | [记录](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085045Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant + QuaRot | eval_acc_vllm_20261031T085756Z | QA 完成 10/10 | [记录](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T085756Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant + QuaRot | eval_ppl_20261031T015721Z | PPL 完成 | [记录](results/2026-11-03/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T015721Z/summary.json) |
| Qwen3.8-27B / GPTQ + QuaRot | eval_acc_vllm_20261031T105838Z | QA 完成 10/10；元数据时间戳有差异，逐张量内容核验通过后采纳 | [记录](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261031T105838Z/summary.json) |
| Qwen3.8-27B / GPTQ + QuaRot | eval_ppl_20261031T125657Z | PPL 完成 | [记录](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/summary.json) |
| Qwen3.8-27B / GPTQ + ReQuant（4 sweeps）+ QuaRot | eval_acc_vllm_20261102T094216Z | QA 完成 10/10；运行前后完整文件 SHA-256 一致 | [记录](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261102T094216Z/summary.json) |
| Qwen3.8-27B / GPTQ + ReQuant（4 sweeps）+ QuaRot | eval_ppl_20261102T093723Z | PPL 完成 | [记录](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z/summary.json) |
| Qwen3.8-27B / RTN + ReQuant（4 sweeps）+ QuaRot | eval_acc_vllm_20261103T102641Z | 状态文件标记 running；尚无完整 QA 结果 | [记录](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261103T102641Z/run_status.json) |
| Qwen3.8-27B / RTN + ReQuant（4 sweeps）+ QuaRot | eval_ppl_20261103T102150Z | PPL 完成 | [记录](results/2026-11-03/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/eval_ppl_20261103T102150Z/summary.json) |
| Qwen3.8-27B / BF16 | eval_acc_vllm_20261027T091044Z | QA 完成 10/10 | [记录](results/2026-11-03/qwen38-27b-bf16/eval_acc_vllm_20261027T091044Z/summary.json) |
| Qwen3.8-27B / BF16 | eval_ppl_acc_20261031T015039Z | QA 完成 10/10；PPL 完成 | [记录](results/2026-11-03/qwen38-27b-bf16/eval_ppl_acc_20261031T015039Z/summary.json) |

Qwen3.5 完整 QA 目录另存有 [ARC-Challenge batch=8 参考](results/2026-11-03/qwen35-35b-gptq-rotate-clip-w4a16-n256-s1024/eval_acc_hf_auto64_20261027T060542Z/arc_challenge_batch8_reference.json)：`acc_norm=61.86%`、`acc=58.87%`。完整 auto-batch 运行的 `acc_norm` 同为 61.86%，`acc=58.45%`；这是独立批量参考，不计为另一轮 10 项 QA。

## 附录：C-Eval 52 个学科

以下保留各完整 QA 记录中 `tasks.ceval-valid.subtasks` 的主指标百分数；C-Eval 总分使用原报告的组汇总值，不对下面 52 行重新等权平均。

| 学科 | Qwen3.5 GPTQ + QuaRot（HF） | Qwen3.8 RTN + ReQuant | Qwen3.8 BF16（10-27） | Qwen3.8 RTN + ReQuant + QuaRot（HF） | Qwen3.8 BF16（10-31） | Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | Qwen3.5 GPTQ + QuaRot（vLLM） | Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| accountant | 81.63 | 53.06 | 65.31 | 57.14 | 65.31 | 61.22 | 85.71 | 59.18 | 65.31 |
| advanced_mathematics | 63.16 | 52.63 | 47.37 | 47.37 | 47.37 | 47.37 | 68.42 | 42.11 | 42.11 |
| art_studies | 90.91 | 63.64 | 78.79 | 72.73 | 75.76 | 66.67 | 90.91 | 75.76 | 72.73 |
| basic_medicine | 84.21 | 78.95 | 78.95 | 73.68 | 78.95 | 73.68 | 84.21 | 78.95 | 73.68 |
| business_administration | 78.79 | 69.70 | 69.70 | 60.61 | 72.73 | 57.58 | 75.76 | 63.64 | 54.55 |
| chinese_language_and_literature | 82.61 | 69.57 | 65.22 | 69.57 | 65.22 | 69.57 | 78.26 | 73.91 | 69.57 |
| civil_servant | 80.85 | 57.45 | 70.21 | 59.57 | 70.21 | 59.57 | 82.98 | 70.21 | 68.09 |
| clinical_medicine | 63.64 | 59.09 | 77.27 | 81.82 | 77.27 | 81.82 | 72.73 | 72.73 | 54.55 |
| college_chemistry | 79.17 | 70.83 | 70.83 | 66.67 | 75.00 | 62.50 | 79.17 | 75.00 | 66.67 |
| college_economics | 74.55 | 58.18 | 58.18 | 61.82 | 61.82 | 60.00 | 74.55 | 69.09 | 56.36 |
| college_physics | 84.21 | 84.21 | 89.47 | 78.95 | 89.47 | 78.95 | 78.95 | 89.47 | 84.21 |
| college_programming | 89.19 | 72.97 | 75.68 | 75.68 | 75.68 | 72.97 | 91.89 | 72.97 | 72.97 |
| computer_architecture | 85.71 | 80.95 | 90.48 | 90.48 | 95.24 | 95.24 | 80.95 | 95.24 | 90.48 |
| computer_network | 73.68 | 78.95 | 73.68 | 68.42 | 78.95 | 68.42 | 73.68 | 73.68 | 73.68 |
| discrete_mathematics | 62.50 | 68.75 | 75.00 | 56.25 | 68.75 | 62.50 | 56.25 | 56.25 | 62.50 |
| education_science | 93.10 | 62.07 | 72.41 | 62.07 | 68.97 | 65.52 | 93.10 | 82.76 | 72.41 |
| electrical_engineer | 56.76 | 43.24 | 51.35 | 43.24 | 54.05 | 48.65 | 56.76 | 51.35 | 48.65 |
| environmental_impact_assessment_engineer | 74.19 | 74.19 | 77.42 | 77.42 | 77.42 | 80.65 | 74.19 | 80.65 | 80.65 |
| fire_engineer | 54.84 | 61.29 | 58.06 | 54.84 | 58.06 | 58.06 | 61.29 | 64.52 | 58.06 |
| high_school_biology | 94.74 | 100.00 | 89.47 | 78.95 | 94.74 | 94.74 | 94.74 | 89.47 | 100.00 |
| high_school_chemistry | 89.47 | 73.68 | 78.95 | 73.68 | 78.95 | 73.68 | 94.74 | 78.95 | 78.95 |
| high_school_chinese | 84.21 | 57.89 | 63.16 | 68.42 | 63.16 | 68.42 | 78.95 | 63.16 | 63.16 |
| high_school_geography | 94.74 | 73.68 | 84.21 | 73.68 | 84.21 | 73.68 | 94.74 | 78.95 | 78.95 |
| high_school_history | 90.00 | 65.00 | 75.00 | 60.00 | 75.00 | 70.00 | 95.00 | 95.00 | 85.00 |
| high_school_mathematics | 50.00 | 44.44 | 50.00 | 44.44 | 44.44 | 44.44 | 50.00 | 44.44 | 38.89 |
| high_school_physics | 94.74 | 84.21 | 78.95 | 84.21 | 78.95 | 84.21 | 94.74 | 84.21 | 84.21 |
| high_school_politics | 78.95 | 84.21 | 78.95 | 84.21 | 89.47 | 78.95 | 78.95 | 94.74 | 78.95 |
| ideological_and_moral_cultivation | 89.47 | 94.74 | 100.00 | 94.74 | 100.00 | 94.74 | 89.47 | 100.00 | 89.47 |
| law | 87.50 | 54.17 | 54.17 | 54.17 | 62.50 | 54.17 | 91.67 | 62.50 | 58.33 |
| legal_professional | 69.57 | 34.78 | 47.83 | 43.48 | 47.83 | 43.48 | 65.22 | 52.17 | 52.17 |
| logic | 86.36 | 77.27 | 50.00 | 63.64 | 50.00 | 63.64 | 90.91 | 54.55 | 54.55 |
| mao_zedong_thought | 87.50 | 91.67 | 91.67 | 87.50 | 91.67 | 91.67 | 87.50 | 87.50 | 87.50 |
| marxism | 94.74 | 57.89 | 73.68 | 57.89 | 73.68 | 63.16 | 94.74 | 78.95 | 63.16 |
| metrology_engineer | 79.17 | 66.67 | 66.67 | 58.33 | 66.67 | 62.50 | 75.00 | 66.67 | 70.83 |
| middle_school_biology | 90.48 | 85.71 | 90.48 | 90.48 | 90.48 | 90.48 | 90.48 | 90.48 | 90.48 |
| middle_school_chemistry | 100.00 | 95.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| middle_school_geography | 83.33 | 75.00 | 83.33 | 83.33 | 83.33 | 83.33 | 83.33 | 75.00 | 75.00 |
| middle_school_history | 95.45 | 81.82 | 95.45 | 90.91 | 95.45 | 90.91 | 95.45 | 86.36 | 77.27 |
| middle_school_mathematics | 89.47 | 94.74 | 94.74 | 94.74 | 94.74 | 94.74 | 94.74 | 94.74 | 94.74 |
| middle_school_physics | 94.74 | 94.74 | 100.00 | 94.74 | 100.00 | 94.74 | 94.74 | 100.00 | 94.74 |
| middle_school_politics | 95.24 | 85.71 | 85.71 | 100.00 | 95.24 | 100.00 | 100.00 | 100.00 | 100.00 |
| modern_chinese_history | 86.96 | 52.17 | 65.22 | 60.87 | 65.22 | 56.52 | 86.96 | 73.91 | 60.87 |
| operating_system | 84.21 | 89.47 | 84.21 | 73.68 | 84.21 | 84.21 | 84.21 | 84.21 | 78.95 |
| physician | 81.63 | 83.67 | 83.67 | 75.51 | 81.63 | 73.47 | 81.63 | 85.71 | 81.63 |
| plant_protection | 81.82 | 68.18 | 95.45 | 77.27 | 95.45 | 72.73 | 86.36 | 90.91 | 95.45 |
| probability_and_statistics | 61.11 | 83.33 | 77.78 | 72.22 | 77.78 | 66.67 | 61.11 | 83.33 | 77.78 |
| professional_tour_guide | 86.21 | 93.10 | 89.66 | 93.10 | 89.66 | 89.66 | 86.21 | 89.66 | 89.66 |
| sports_science | 89.47 | 57.89 | 73.68 | 73.68 | 78.95 | 78.95 | 84.21 | 89.47 | 84.21 |
| tax_accountant | 73.47 | 55.10 | 63.27 | 59.18 | 61.22 | 59.18 | 73.47 | 63.27 | 61.22 |
| teacher_qualification | 95.45 | 75.00 | 88.64 | 68.18 | 88.64 | 68.18 | 95.45 | 84.09 | 77.27 |
| urban_and_rural_planner | 78.26 | 67.39 | 69.57 | 65.22 | 65.22 | 63.04 | 76.09 | 65.22 | 60.87 |
| veterinary_medicine | 91.30 | 69.57 | 78.26 | 56.52 | 73.91 | 47.83 | 86.96 | 82.61 | 82.61 |

## 附录：主指标以外的任务指标

标准误以百分点表示。LAMBADA 的 perplexity 是任务自身记录的指标，与 WikiText-2 PPL 使用不同语料。所有原始精度、标准误和任务版本仍可从上方各运行的 `qa_results.json` 查看。

| 模型 | 任务 | acc / % | acc_norm / % | 主指标标准误 / pp | 其他 |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5 GPTQ + QuaRot（HF） | piqa | 82.21 | 82.97 | 0.8770 | — |
| Qwen3.5 GPTQ + QuaRot（HF） | hellaswag | 61.98 | 82.15 | 0.3821 | — |
| Qwen3.5 GPTQ + QuaRot（HF） | arc_easy | 84.05 | 79.97 | 0.8213 | — |
| Qwen3.5 GPTQ + QuaRot（HF） | arc_challenge | 58.45 | 61.86 | 1.4194 | — |
| Qwen3.5 GPTQ + QuaRot（HF） | winogrande | 73.88 | — | 1.2347 | — |
| Qwen3.5 GPTQ + QuaRot（HF） | openbookqa | 33.60 | 44.60 | 2.2252 | — |
| Qwen3.5 GPTQ + QuaRot（HF） | social_iqa | 52.41 | — | 1.1301 | — |
| Qwen3.5 GPTQ + QuaRot（HF） | boolq | 87.22 | — | 0.5840 | — |
| Qwen3.5 GPTQ + QuaRot（HF） | lambada_openai | 72.79 | — | 0.6200 | perplexity,none=3.294156, perplexity_stderr,none=0.064779 |
| Qwen3.5 GPTQ + QuaRot（HF） | ceval-valid | 81.80 | 81.80 | 1.0272 | — |
| Qwen3.8 RTN + ReQuant | piqa | 81.07 | 81.77 | 0.9007 | — |
| Qwen3.8 RTN + ReQuant | hellaswag | 63.17 | 82.20 | 0.3817 | — |
| Qwen3.8 RTN + ReQuant | arc_easy | 82.66 | 77.44 | 0.8577 | — |
| Qwen3.8 RTN + ReQuant | arc_challenge | 56.06 | 58.79 | 1.4384 | — |
| Qwen3.8 RTN + ReQuant | winogrande | 76.87 | — | 1.1850 | — |
| Qwen3.8 RTN + ReQuant | openbookqa | 33.60 | 45.80 | 2.2304 | — |
| Qwen3.8 RTN + ReQuant | social_iqa | 52.15 | — | 1.1304 | — |
| Qwen3.8 RTN + ReQuant | boolq | 71.96 | — | 0.7857 | — |
| Qwen3.8 RTN + ReQuant | lambada_openai | 72.21 | — | 0.6241 | perplexity,none=3.556846, perplexity_stderr,none=0.079498 |
| Qwen3.8 RTN + ReQuant | ceval-valid | 69.91 | 69.91 | 1.2082 | — |
| Qwen3.8 BF16（10-27） | piqa | 80.85 | 81.94 | 0.8976 | — |
| Qwen3.8 BF16（10-27） | hellaswag | 63.76 | 82.94 | 0.3754 | — |
| Qwen3.8 BF16（10-27） | arc_easy | 82.53 | 73.19 | 0.9090 | — |
| Qwen3.8 BF16（10-27） | arc_challenge | 57.34 | 58.62 | 1.4393 | — |
| Qwen3.8 BF16（10-27） | winogrande | 75.77 | — | 1.2042 | — |
| Qwen3.8 BF16（10-27） | openbookqa | 34.00 | 46.80 | 2.2337 | — |
| Qwen3.8 BF16（10-27） | social_iqa | 52.97 | — | 1.1294 | — |
| Qwen3.8 BF16（10-27） | boolq | 86.73 | — | 0.5934 | — |
| Qwen3.8 BF16（10-27） | lambada_openai | 73.01 | — | 0.6185 | perplexity,none=3.517847, perplexity_stderr,none=0.076215 |
| Qwen3.8 BF16（10-27） | ceval-valid | 74.52 | 74.52 | 1.1507 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | piqa | 80.69 | 81.50 | 0.9059 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | hellaswag | 63.14 | 82.30 | 0.3809 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | arc_easy | 83.29 | 75.13 | 0.8870 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | arc_challenge | 58.28 | 59.98 | 1.4317 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | winogrande | 76.01 | — | 1.2002 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | openbookqa | 33.80 | 45.20 | 2.2280 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | social_iqa | 52.15 | — | 1.1304 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | boolq | 81.77 | — | 0.6752 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | lambada_openai | 72.29 | — | 0.6236 | perplexity,none=3.454149, perplexity_stderr,none=0.075373 |
| Qwen3.8 RTN + ReQuant + QuaRot（HF） | ceval-valid | 69.76 | 69.76 | 1.2148 | — |
| Qwen3.8 BF16（10-31） | piqa | 80.96 | 81.77 | 0.9007 | — |
| Qwen3.8 BF16（10-31） | hellaswag | 63.72 | 82.90 | 0.3757 | — |
| Qwen3.8 BF16（10-31） | arc_easy | 82.53 | 73.06 | 0.9103 | — |
| Qwen3.8 BF16（10-31） | arc_challenge | 56.74 | 58.70 | 1.4388 | — |
| Qwen3.8 BF16（10-31） | winogrande | 76.01 | — | 1.2002 | — |
| Qwen3.8 BF16（10-31） | openbookqa | 34.00 | 46.80 | 2.2337 | — |
| Qwen3.8 BF16（10-31） | social_iqa | 53.12 | — | 1.1292 | — |
| Qwen3.8 BF16（10-31） | boolq | 86.57 | — | 0.5963 | — |
| Qwen3.8 BF16（10-31） | lambada_openai | 72.91 | — | 0.6192 | perplexity,none=3.516709, perplexity_stderr,none=0.076215 |
| Qwen3.8 BF16（10-31） | ceval-valid | 74.96 | 74.96 | 1.1408 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | piqa | 80.63 | 81.18 | 0.9121 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | hellaswag | 63.08 | 82.33 | 0.3806 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | arc_easy | 82.79 | 75.59 | 0.8814 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | arc_challenge | 57.94 | 60.32 | 1.4297 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | winogrande | 76.09 | — | 1.1989 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | openbookqa | 34.00 | 45.00 | 2.2271 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | social_iqa | 52.30 | — | 1.1302 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | boolq | 81.56 | — | 0.6783 | — |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | lambada_openai | 73.12 | — | 0.6176 | perplexity,none=3.452222, perplexity_stderr,none=0.075260 |
| Qwen3.8 RTN + ReQuant + QuaRot（vLLM） | ceval-valid | 70.13 | 70.13 | 1.2086 | — |
| Qwen3.5 GPTQ + QuaRot（vLLM） | piqa | 81.99 | 83.79 | 0.8599 | — |
| Qwen3.5 GPTQ + QuaRot（vLLM） | hellaswag | 61.97 | 82.08 | 0.3828 | — |
| Qwen3.5 GPTQ + QuaRot（vLLM） | arc_easy | 84.01 | 79.63 | 0.8264 | — |
| Qwen3.5 GPTQ + QuaRot（vLLM） | arc_challenge | 58.62 | 61.26 | 1.4236 | — |
| Qwen3.5 GPTQ + QuaRot（vLLM） | winogrande | 74.27 | — | 1.2286 | — |
| Qwen3.5 GPTQ + QuaRot（vLLM） | openbookqa | 32.80 | 44.00 | 2.2221 | — |
| Qwen3.5 GPTQ + QuaRot（vLLM） | social_iqa | 51.79 | — | 1.1307 | — |
| Qwen3.5 GPTQ + QuaRot（vLLM） | boolq | 87.19 | — | 0.5846 | — |
| Qwen3.5 GPTQ + QuaRot（vLLM） | lambada_openai | 74.25 | — | 0.6092 | perplexity,none=3.287615, perplexity_stderr,none=0.064313 |
| Qwen3.5 GPTQ + QuaRot（vLLM） | ceval-valid | 82.17 | 82.17 | 1.0169 | — |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | piqa | 80.69 | 81.88 | 0.8986 | — |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | hellaswag | 63.25 | 82.14 | 0.3823 | — |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | arc_easy | 82.15 | 74.71 | 0.8920 | — |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | arc_challenge | 56.66 | 58.87 | 1.4379 | — |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | winogrande | 75.93 | — | 1.2016 | — |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | openbookqa | 32.80 | 44.60 | 2.2252 | — |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | social_iqa | 51.43 | — | 1.1309 | — |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | boolq | 78.04 | — | 0.7240 | — |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | lambada_openai | 73.04 | — | 0.6182 | perplexity,none=3.499416, perplexity_stderr,none=0.076540 |
| Qwen3.8 GPTQ + 旋转 + ClipSearch（无 ReQuant，vLLM） | ceval-valid | 75.78 | 75.78 | 1.1261 | — |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | piqa | 81.01 | 81.28 | 0.9100 | — |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | hellaswag | 63.36 | 82.21 | 0.3816 | — |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | arc_easy | 82.32 | 75.42 | 0.8835 | — |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | arc_challenge | 57.00 | 59.04 | 1.4370 | — |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | winogrande | 76.16 | — | 1.1975 | — |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | openbookqa | 33.80 | 44.60 | 2.2252 | — |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | social_iqa | 52.66 | — | 1.1298 | — |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | boolq | 85.72 | — | 0.6119 | — |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | lambada_openai | 73.37 | — | 0.6158 | perplexity,none=3.463630, perplexity_stderr,none=0.075658 |
| Qwen3.8 GPTQ + ReQuant（4 sweeps）+ QuaRot + ClipSearch（vLLM） | ceval-valid | 72.14 | 72.14 | 1.1807 | — |

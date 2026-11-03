# 量化结果原始记录（2026-11-03）

本目录配套[量化结果汇总](../../quantization_results.md)，归档该报告引用的运行记录及同目录下的评测设置、命令和完整性核验文件。统计时间为 2026-11-03 10:26:45 UTC，文件归档时间为 2026-11-03T10:43:48.693715+00:00。

共 148 个源文件，归档后约 2.60 MiB；包含 JSON、YAML、启动命令和日志。目录结构保留本地 `outputs/` 下的相对路径。模型权重、层 checkpoint、激活、数据集和缓存保留在本地，不在此归档中；`checkpoint_manifest.json` 和哈希清单仅为产物核验记录。

- [manifest.json](manifest.json) 记录每个源文件的路径、字节数、SHA-256，以及对应归档文件的路径、字节数、SHA-256。
- JSON、YAML 和命令脚本逐字节复制。日志以 `.log.gz` 无损压缩，下载后可用 `gzip -dc 文件.log.gz` 查看。
- 命令和 JSON 保留运行时的本地路径；复现时需替换模型、数据集、解释器和输出目录。归档不包含评测器源码快照。
- 失败、部分完成和文件一致性标记未通过的记录也被保留；采纳依据与完整任务分数以汇总文档为准。
- RTN + ReQuant（4 sweeps）+ QuaRot 的 PPL 已完成；其 QA 状态文件标记为 `running`，本快照尚无完整 QA 结果。
- 所有 6 次已完成量化的 `run_summary.json` 和 `config.yaml` 均启用 ClipSearch。BF16 记录不适用量化选项。

[validation.json](validation.json) 保存发布前对报告表格、原始指标、任务覆盖及归档完整性的检查结果。

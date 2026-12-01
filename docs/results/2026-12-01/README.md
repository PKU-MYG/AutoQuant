# December 1 AutoQuant Experiment Archive

This snapshot indexes 54 run groups and 715 source records in 671 archived files. The sources are the AutoQuant working checkout, its MoE worktree, and the shared AutoQuant result directory. [Evaluation summary](../../evaluation_results_2026-12-01.md)

JSON records retain the recorded metrics and metadata. YAML files retain run configurations. CUDA timing and telemetry are included where saved. Log excerpts retain test counts, errors, metric lines, and timing evidence. The manifest records each source name, source path, SHA-256 digest, and archived location. Machine-local path prefixes use placeholders. Larger records are gzip-compressed.

The metric index lists scalar values directly recorded in result files. The corresponding JSON files carry nested metrics and per-layer values. A group with configuration, timing, or error evidence can represent an incomplete or smoke run.

- [Source manifest](manifest.json)
- [Run metrics TSV](run-metrics.tsv)
- [Historical benchmarks](historical-benchmarks.md)
- [GLA readout regression diagnosis](gla-readout-diagnosis.md)
- [November 3 archive](../2026-11-03/README.md)
- [GPTQ calibration benchmarks](../../gptq_calibration_perf.md)

## Run inventory

| Source | Run group | JSON records | Configurations | Telemetry | Logs with excerpts |
| --- | --- | --- | --- | --- | --- |
| moe-worktree | [Meta-Llama-3-8B](records/moe-worktree/Meta-Llama-3-8B/) | 4 | 4 | 0 | 4 |
| moe-worktree | [Qwen3-0.6B](records/moe-worktree/Qwen3-0.6B/) | 2 | 1 | 0 | 0 |
| moe-worktree | [Qwen3-8B](records/moe-worktree/Qwen3-8B/) | 10 | 5 | 0 | 3 |
| moe-worktree | [Qwen3.5-35B-A3B](records/moe-worktree/Qwen3.5-35B-A3B/) | 2 | 0 | 0 | 0 |
| moe-worktree | [_resume_test](records/moe-worktree/_resume_test/) | 1 | 1 | 0 | 0 |
| moe-worktree | [_resume_test_gpu](records/moe-worktree/_resume_test_gpu/) | 1 | 1 | 0 | 0 |
| moe-worktree | [bench_w4a16](records/moe-worktree/bench_w4a16/) | 3 | 0 | 0 | 2 |
| moe-worktree | [pad_qat_verify](records/moe-worktree/pad_qat_verify/) | 2 | 0 | 0 | 0 |
| moe-worktree | [qwen3-0.6b-gptq-rot-requant-dp4-verify](records/moe-worktree/qwen3-0.6b-gptq-rot-requant-dp4-verify/) | 0 | 0 | 0 | 1 |
| moe-worktree | [qwen3-0.6b-int4-sym-asym-compare.json](records/moe-worktree/qwen3-0.6b-int4-sym-asym-compare.json) | 1 | 0 | 0 | 0 |
| moe-worktree | [qwen35-35b-gptq-rq-norotate](records/moe-worktree/qwen35-35b-gptq-rq-norotate/) | 1 | 1 | 0 | 0 |
| moe-worktree | [qwen35-35b-gptq-rq-norotate-gptq](records/moe-worktree/qwen35-35b-gptq-rq-norotate-gptq/) | 2 | 1 | 0 | 0 |
| moe-worktree | [qwen35-35b-rtn-rot-rq](records/moe-worktree/qwen35-35b-rtn-rot-rq/) | 1 | 1 | 0 | 0 |
| moe-worktree | [qwen35-35b-rtn-rot-rq-new](records/moe-worktree/qwen35-35b-rtn-rot-rq-new/) | 0 | 1 | 0 | 1 |
| moe-worktree | [qwen35-35b-rtn-rot-rq-sweep2](records/moe-worktree/qwen35-35b-rtn-rot-rq-sweep2/) | 1 | 1 | 0 | 1 |
| moe-worktree | [qwen35-35b-rtn-rot-rq-sweep2-clipfix](records/moe-worktree/qwen35-35b-rtn-rot-rq-sweep2-clipfix/) | 1 | 1 | 0 | 1 |
| moe-worktree | [qwen35-35b-rtn-rot-rq-sweep2-clipfix-w4a16](records/moe-worktree/qwen35-35b-rtn-rot-rq-sweep2-clipfix-w4a16/) | 2 | 1 | 0 | 0 |
| moe-worktree | [qwen35-35b-rtn-rot-rq-sweep2-ep-serial](records/moe-worktree/qwen35-35b-rtn-rot-rq-sweep2-ep-serial/) | 1 | 1 | 0 | 1 |
| moe-worktree | [qwen35-35b-rtn-rot-rq-sweep2-noep](records/moe-worktree/qwen35-35b-rtn-rot-rq-sweep2-noep/) | 0 | 1 | 0 | 1 |
| moe-worktree | [qwen35-35b-rtn-rot-rq-sweep8](records/moe-worktree/qwen35-35b-rtn-rot-rq-sweep8/) | 1 | 1 | 0 | 1 |
| moe-worktree | [qwen35-35b-rtn-rot-rq-wclip](records/moe-worktree/qwen35-35b-rtn-rot-rq-wclip/) | 1 | 1 | 0 | 0 |
| moe-worktree | [qwen35-35b-rtn-rq-norotate](records/moe-worktree/qwen35-35b-rtn-rq-norotate/) | 6 | 1 | 0 | 1 |
| moe-worktree | [qwen35-35b-rtn-rq-norotate-rerun](records/moe-worktree/qwen35-35b-rtn-rq-norotate-rerun/) | 1 | 1 | 0 | 0 |
| moe-worktree | [smoke](records/moe-worktree/smoke/) | 24 | 0 | 0 | 12 |
| moe-worktree | [speed_eval_dev](records/moe-worktree/speed_eval_dev/) | 41 | 0 | 0 | 6 |
| shared-results | [qwen35-35b-w4a4-rtn-rot-rq](records/shared-results/qwen35-35b-w4a4-rtn-rot-rq/) | 3 | 1 | 0 | 0 |
| workspace | [Qwen3-8B](records/workspace/Qwen3-8B/) | 1 | 2 | 0 | 1 |
| workspace | [gla_dp_w3](records/workspace/gla_dp_w3/) | 13 | 2 | 0 | 3 |
| workspace | [gla_greedy_w3](records/workspace/gla_greedy_w3/) | 12 | 2 | 0 | 1 |
| workspace | [gla_perf_check](records/workspace/gla_perf_check/) | 13 | 3 | 0 | 1 |
| workspace | [gla_perf_n128_s2048_dp4](records/workspace/gla_perf_n128_s2048_dp4/) | 13 | 2 | 0 | 0 |
| workspace | [gla_postnorm_w3](records/workspace/gla_postnorm_w3/) | 6 | 1 | 0 | 1 |
| workspace | [gla_shared_curvature_w3g128_n512_7a1d8ba](records/workspace/gla_shared_curvature_w3g128_n512_7a1d8ba/) | 15 | 2 | 2 | 0 |
| workspace | [gla_state_w3](records/workspace/gla_state_w3/) | 14 | 2 | 0 | 1 |
| workspace | [gla_verify_ab_7a1d8ba](records/workspace/gla_verify_ab_7a1d8ba/) | 11 | 2 | 2 | 0 |
| workspace | [gla_w3](records/workspace/gla_w3/) | 93 | 10 | 0 | 2 |
| workspace | [gla_w3g128_n512_noverify_7a1d8ba](records/workspace/gla_w3g128_n512_noverify_7a1d8ba/) | 36 | 5 | 11 | 1 |
| workspace | [llama3-8b-w4a16-rotate-cyclic-dp4](records/workspace/llama3-8b-w4a16-rotate-cyclic-dp4/) | 3 | 1 | 0 | 1 |
| workspace | [llama3-8b-w4a16-rotate-gptq-dp4](records/workspace/llama3-8b-w4a16-rotate-gptq-dp4/) | 3 | 1 | 0 | 1 |
| workspace | [llama3-8b-w4a16-rotate-greedy-eps01-dp4](records/workspace/llama3-8b-w4a16-rotate-greedy-eps01-dp4/) | 3 | 1 | 0 | 1 |
| workspace | [llama3-8b-w4a16-rotate-greedy-eps01-qkkl-eps01-p4-e16-r4](records/workspace/llama3-8b-w4a16-rotate-greedy-eps01-qkkl-eps01-p4-e16-r4/) | 1 | 1 | 0 | 1 |
| workspace | [llama3-8b-w4a16-rotate-greedy-eps01-qkkl-p4-e16-r4](records/workspace/llama3-8b-w4a16-rotate-greedy-eps01-qkkl-p4-e16-r4/) | 1 | 1 | 0 | 2 |
| workspace | [llama3-8b-w4a16-rotate-parallel_greedy](records/workspace/llama3-8b-w4a16-rotate-parallel_greedy/) | 1 | 1 | 0 | 1 |
| workspace | [llama3-8b-w4a16-rotate-parallel_greedy-dp4](records/workspace/llama3-8b-w4a16-rotate-parallel_greedy-dp4/) | 3 | 1 | 0 | 1 |
| workspace | [llama3-8b-w4a4-rotate-cyclic-eps01-n512](records/workspace/llama3-8b-w4a4-rotate-cyclic-eps01-n512/) | 3 | 1 | 0 | 1 |
| workspace | [llama3-8b-w4a4-rotate-greedy-eps01-n512](records/workspace/llama3-8b-w4a4-rotate-greedy-eps01-n512/) | 3 | 1 | 0 | 1 |
| workspace | [qk_cache_cuda_24da33a](records/workspace/qk_cache_cuda_24da33a/) | 128 | 19 | 39 | 19 |
| workspace | [qwen35-35b-gptq-rotate-clip-1gpu](records/workspace/qwen35-35b-gptq-rotate-clip-1gpu/) | 0 | 1 | 0 | 0 |
| workspace | [qwen35-35b-gptq-rotate-clip-20261026](records/workspace/qwen35-35b-gptq-rotate-clip-20261026/) | 0 | 1 | 0 | 0 |
| workspace | [qwen35-35b-gptq-rotate-clip-4gpu-batch16](records/workspace/qwen35-35b-gptq-rotate-clip-4gpu-batch16/) | 0 | 1 | 0 | 0 |
| workspace | [qwen35-35b-gptq-rotate-clip-4gpu-batch4](records/workspace/qwen35-35b-gptq-rotate-clip-4gpu-batch4/) | 0 | 1 | 0 | 0 |
| workspace | [qwen35-35b-gptq-rotate-clip-8gpu-b16-calib4](records/workspace/qwen35-35b-gptq-rotate-clip-8gpu-b16-calib4/) | 0 | 1 | 0 | 0 |
| workspace | [qwen35-35b-rtn-rot-rq-clipfix-20261026](records/workspace/qwen35-35b-rtn-rot-rq-clipfix-20261026/) | 0 | 1 | 0 | 1 |
| workspace | [qwen38-27b-gptq-rotate-clip-4gpu](records/workspace/qwen38-27b-gptq-rotate-clip-4gpu/) | 3 | 1 | 0 | 0 |

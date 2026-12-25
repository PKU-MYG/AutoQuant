# Rotation study of Qwen4-35B-A3B

The scripts behind [QWEN4_ROTATION_THEORY.md](../../../docs/QWEN4_ROTATION_THEORY.md),
[QWEN4_ROTATION_IMPLEMENTATION.md](../../../docs/QWEN4_ROTATION_IMPLEMENTATION.md) and
[QWEN4_ROTATION_ABLATION.md](../../../docs/QWEN4_ROTATION_ABLATION.md). Quantizing a model needs none of them:
`scripts/run_quantization.py` selects, fits and applies the rotation by itself.

They need transformers with `qwen4_moe` (5.27.1 was used), a GPU with 4 GB of free memory (6 GB for the diagnostics), and
optionally `flash-linear-attention` (`USE_FLA=0` does without it in the diagnostics).

```bash
export PYTHONPATH=$PWD                              # the root of this repository
export QWEN4_MODEL=/path/to/Qwen4-35B-A3B           # the original checkpoint
export QWEN4_DATASETS=/path/to/dataset              # as for run_quantization.py --dataset-root
export QWEN4_WORK=/path/to/output                   # about 250 GB for the whole ablation, most of it packed weights
cd scripts/experiments/qwen4_rotation

python make_tokens.py                               # calibration sequences and evaluation windows, with their SHA-256
python theory_check.py                              # CPU, seconds: the statements of the theory in FP64
python fit_rotation.py 32 4                         # scales and means on 32 calibration windows: both, eq, center

# Exactness: original and rotated model in FP64, FP32 and BF16 (CPU, about 200 GB of memory)
python equivalence.py 4 512 && python equivalence_csv.py

# Ablation R0 to R7 with RTN, W4A16 and W4A4, and the models that are not quantized
export MEMORY_MIB=4000 SPLIT_SEQUENCES=4 SPLIT=2
for plan in ablation.json controls.json; do
    python chunk_eval.py prepare $plan
    python launch.py chunk_eval.py worker $plan     # any number of workers, one per GPU; can be stopped and started again
done
unset MEMORY_MIB

# What each transform does to single layers, and the alternatives that were not adopted
python diag_rot.py 6 4                              # all 40 blocks
python diag_lowrank.py 12 4 1,3,11,20,31

python rotation_report.py                           # rotation_results.csv, layerwise_rotation_diagnostics.csv, rotation_tables.md
                                                    # (QWEN4_OTHER_SCORES names scores of another evaluator for sets that have none)

# Cost
python launch.py perf_rotation.py 8                 # prefill and decoding, original against rotated blocks in turns
python bench_kernel.py                              # the GPU kernel against the tensor operations it replaces
```

The same strategies as options of a quantization run (RTN here; `--algorithm gptq` or `gptaq` and `--requant` work alike):

| | Options in addition to `--algorithm rtn --bits 4 --group-size 128 --n-samples 512 --seq-len 2048 --dataset wikitext2` |
|---|---|
| R0 | `--no-rotate` |
| R1 | `--rotation-sites branch_input,branch_output --no-rotation-equalize --no-rotation-center` |
| R2 | `--rotation-sites branch_input --no-rotation-equalize --no-rotation-center` |
| R3 | `--rotation-sites attention_output --no-rotation-equalize --no-rotation-center` |
| R4 | `--rotation-sites down_input --no-rotation-equalize --no-rotation-center` |
| R5 | `--rotation-sites branch_input,down_input --no-rotation-equalize --no-rotation-center` |
| R6 | `--no-rotation-equalize --no-rotation-center` |
| R7a | `--no-rotation-center` |
| R7b | `--no-rotation-equalize` |
| R7 | none: this is the default |

W4A4 adds `--a-bits 4 --a-asym --a-clip-ratio 0.9`.

# The original GPTQ implementation as a selectable mode

`quant.gptq_implementation: upstream` (`--gptq-implementation upstream`) runs
the weight quantizer, the Hessian and the solver of the original GPTQ
implementation, [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) at commit
`2d65066eeb06a5c9ff5184d8cebdf33662c67faf` (`gptq.py`, `quant.py`, `llama.py`).
The default, `native`, is AutoQuant's own quantizer and solver and is unchanged:
with the mode off, the quantized weights are bit-identical to those of the
previous revision.

The mode exists to answer one question exactly: given the same weights and the
same calibration inputs, does AutoQuant produce what the reference produces? It
is a baseline for comparisons, not a faster or better solver.

## What the mode reproduces

| | Reference (`upstream`) | AutoQuant (`native`) |
| --- | --- | --- |
| Codes | unsigned `0 .. 2^b - 1` with a zero point | signed `-2^(b-1) .. 2^(b-1) - 1` |
| Symmetric range | `xmax = max(|xmin|, xmax)`, `xmin = -xmax` for rows with negative values; `scale = (xmax - xmin) / (2^b - 1)`, `zero = 2^(b-1)` | `scale = absmax / (2^(b-1) - 1)` |
| W3, mixed signs | `scale = 2 absmax / 7`, codes `0..7`, zero 4: representable `[-8/7, 6/7] absmax` | `scale = absmax / 3`, codes `-4..3`: representable `[-4/3, 1] absmax` |
| Asymmetric range | the default; `zero = round(-xmin / scale)` | `--w-asym` |
| Range always holds zero; an all-zero group | yes; fitted as `[-1, 1]` | scale floor `1e-5` |
| Range search | none (`mse=False` in `llama.py`) | `clip_scale_search` (default on) |
| Hessian | `2 / N Σ x xᵀ`, `N` counted in sequences, float32 | normalized per token |
| Dead input columns | diagonal set to 1, weight column zeroed after the range fit | the same fix |
| A linear without calibration input | an error here (the reference would zero the whole weight) | rounds to nearest |
| Damping | `percdamp * mean(diag H)`, once; a failed factorization is an error | retried with more damping |
| Factor | Cholesky, inverse, upper Cholesky of the inverse | the same factorization |
| Groups | dynamic: refitted when a column index reaches a multiple of the group size, in solve order; static: fitted on the original columns before any permutation | activation order with groups forces static groups |
| Schedule | all linears of a block from one pass, or `true_sequential` (Q/K/V, then O, then gate/up, then down, re-running the block after each stage) | always sequential |

A step that is 7/6 of the reference's on the same symmetric W3 range is the
largest of these differences when no range search runs: on real projection
slices the native solver's output error at the same Hessian and flags is 1.35
times the reference's in the median (the squared step ratio is 1.36). The
native range search (`clip_scale_search`, on by default) shrinks each group's
range, so a default native run is not compared at that step. The two grids are
different quantizers and neither mode silently uses the other's.

## Selecting it

```bash
python scripts/run_quantization.py --pretrained-model /path/to/model \
  --algorithm gptq --gptq-implementation upstream --bits 3 \
  --sym --group-size 128 --act-order --static-groups --true-sequential
```

Options that are not on the command line take the reference's defaults, not
AutoQuant's: asymmetric ranges, `--group-size -1`, `--no-act-order`,
`--no-static-groups`, `--no-true-sequential`, `--no-clip-scale-search`,
`--damp-percent 0.01`, `--block-size 128`. `--sym` / `--no-sym` is the explicit
form of `--w-asym`. A YAML or Python configuration that names
`gptq_implementation: upstream` gets the same defaults for the fields it leaves
out, and an explicit `false` is kept. `configs/gptq_upstream/` holds two
resolved profiles: the reference's defaults, and a symmetric G128 profile with
activation order, static groups and true-sequential solving.

`algorithm: rtn` with the mode on rounds every weight to the reference's grid
without error feedback.

The resolved settings are logged, written to the run summary (`resolved`) and,
for upstream runs, to the checkpoint's `quant_config.json`
(`gptq_implementation`, `gptq_reference`, `codes`, `act_order`,
`static_groups`, `true_sequential`, `block_size`, `damp_percent`). Layer files
of a disk-layerwise run keep each linear's quantizer: scales, zero points and
the column-to-group index.

## What it refuses

The mode reproduces the reference's initializer and nothing else, so it stops
with a configuration error for:

* `algorithm` other than `rtn` or `gptq`, `use_requant: true`, `--awq`;
* `clip_scale_search: true` (the reference's LLaMA path fits plain min/max);
* activation quantization (`a_bits < 16`);
* `static_groups: true` without a positive `group_size`;
* more than one rank, or expert-parallel solving: the reference accumulates one
  Hessian in one process.

`true_sequential: false` needs the mode; the native schedule is always
sequential. A failed factorization and a linear that received no calibration
input are errors: the mode never raises the damping or switches algorithm.

While an upstream run executes, TF32 matrix products are disabled, as the
reference does at import.

## Run identity

`gptq_implementation` and `true_sequential` are part of an upstream run's
identity, so a checkpointed run cannot be resumed under the other schedule or
the other implementation. A native run's identity does not contain them:
checkpoints written before the mode existed resume as before.

## Verification

Tolerances are stated before anything is compared: where the reference and
the port see the same float32 inputs on the same device, "equal" means bit for
bit.

* `tests/test_gptq_upstream_parity.py`: quantizer (mixed-sign, one-sided and
  all-zero groups, per-row and grouped fits, clamping, rounding), sample
  counting and Hessian accumulation, dead columns, damping, the factor, error
  feedback, dynamic and static groups, permutation and its inverse, partial
  final blocks, on seeded tensors. With a reference checkout
  (`AUTOQUANT_GPTQ_UPSTREAM_DIR`) the comparisons run against its code; without
  one, against stored reference results (`tests/fixtures/`), so the permanent
  tests need no checkout.
* `tests/test_gptq_upstream_driver.py`: the eight combinations of activation
  order, static groups and true-sequential through the calibration driver on a
  tiny model; CLI, YAML and Python agreement; refusals; run identity; export,
  reload and the int4 pack; disk-layerwise resume.
* `scripts/gptq_upstream_parity.py --model <dir>` captures real inputs of the
  linears of chosen decoder blocks and compares the update rule on a shared
  grid, the two quantizers, and the complete path. On Qwen3-8B (blocks 0, 17
  and 35, W3 symmetric, six flag sets, 64 rows per linear) all 210 shared-grid
  and complete-path comparisons are bit-identical. The native solver with its
  own grid and no range search differs from the reference in 20-46% of the
  codes (median 34%), and its output error is 1.35 times the reference's in
  the median (below the reference's in 2 of 126 comparisons).

  ```bash
  git clone https://github.com/IST-DASLab/gptq && git -C gptq checkout 2d65066eeb06a5c9ff5184d8cebdf33662c67faf
  AUTOQUANT_GPTQ_UPSTREAM_DIR=$PWD/gptq python scripts/gptq_upstream_parity.py \
    --model /path/to/Qwen3-8B --blocks 0,17,35 --rows 64 --bits 3 --sym --output parity.csv
  ```

  `--blocksize 96` gives a partial final block and groups that cross block
  boundaries; `--dead-column` zeroes one input feature of every linear.
* `scripts/study_rtn_weight_switches.py` reports the relative weight error of
  pure RTN under each range-fitting switch (fit dtype, clip search, signed or
  reference grid) for an unrotated and a rotated model. It is a weight-level
  diagnostic, not a model metric.

A slice comparison shows that the solver and quantizer agree; it is not a
full-model reproduction, which needs a quantization run and an evaluation.

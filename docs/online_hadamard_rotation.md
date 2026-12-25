# Online Hadamard rotation (`mode: online_hadamard`)

An opt-in alternative to the rotation that is on by default (`mode: quarot`), which it does not change. Like every
rotation it is tried on the model before a run ([README](../README.md#rotation)); models with hyper-connections (Qwen4)
are refused.

## What it does

QuaRot fuses every RMSNorm into its readers and rotates the residual stream (R1). The residual stream itself is never
quantized; what matters is the input of each quantized linear. `online_hadamard` therefore leaves the residual stream,
the norms, embedding, head, router basis, vision tower and MTP head alone, and transforms the quantized inputs at run
time:

```text
x  ->  x @ diag(s) @ H          (runtime wrapper)
W  ->  W @ diag(1/s) @ H        (stored weight)
```

Sites: both norm outputs of a block (one transform for all their readers, routers and gates included), the attention
output projection (`o_proj` / `linear_attn.out_proj`) and every `down_proj`. The full-precision function does not change.

## Why not R2 and R4 on Qwen3.5

- **R2 cannot be exact behind an output gate.** Full attention computes `o_proj(sigmoid(g_t) * a_t)` with one gate value
  per channel. An offline R2 would have to commute with `diag(sigmoid(g_t))` for every token; only permutations and
  channel scalings do. GatedDeltaNet has the same obstacle (depthwise convolution, SiLU, norm gains, `SiLU(z)` gate).
  Behind the gate, on the input of the output projection, a runtime Hadamard is exact.
- **R4 alone (`--online-compensation`) is not enough at A4.** The input of the attention output projection stays unmixed.
- **Fusing the norm removes a protection.** The model damps a massive residual channel with small norm gains. Fusing the
  gains into the weights and rotating spreads that channel over all inputs.

## Input scales

Behind a full Hadamard, weight and activation noise are both proportional to
`(sum_j |W_j|^2 / s_j^2) * (sum_j E[x_j^2] s_j^2)`, which is smallest at `s_j = (|W_j|^2 / E[x_j^2])^(1/4)`.
`scripts/balance_input_scales.py` measures them in one full-precision pass; without `--input-scale-path` they are 1.

```bash
python scripts/balance_input_scales.py --pretrained-model /path/to/Qwen3.5-35B-A3B --device-map auto \
  --tokens-cache tokens_512x2048.pt --n-samples 512 --seq-len 2048 --output scales.safetensors

python scripts/run_quantization.py --pretrained-model /path/to/Qwen3.5-35B-A3B ... \
  --rotate --rotation-mode online_hadamard --input-scale-path scales.safetensors
```

The scales are copied into the checkpoint (`online_hadamard_scales.safetensors`) and recorded in `quant_config.json`;
their contents are part of the resume fingerprint. For A4, a clip ratio of 0.8 (`--a-clip-ratio 0.8`) was the best of
0.7 / 0.8 / 0.9.

## Fused input scales (`--fuse-input-scales`)

Each scaled input is the output of a parameter that acts channel by channel, and that parameter can hold the scale:

| Input | Computed as | The scale goes into |
| --- | --- | --- |
| both norm outputs | `g * rms(h)` | norm gains (`g`, or `g - 1` where the model stores that) |
| every `down_proj` (dense, shared and routed experts) | `act(G h) * (U h)` | rows of `up_proj` |
| `self_attn.o_proj` | `[sigmoid(gate) *] attention(V h)` | rows of `v_proj` |
| `linear_attn.out_proj` | `g * rms(a) * silu(z)` | `linear_attn.norm.weight` |

The checkpoint then has no scale file, and plain Hadamard transforms are all that is left at run time. A row of `up_proj` or
`v_proj` takes the scale in its quantization step: integer codes, zero points, shapes and names stay as they are.

One condition: query heads that read the same value head, and all heads of a GatedDeltaNet, share the parameter, so their
scales must be equal. `--tied` computes the best scales under this condition (the energies of the tied channels are averaged)
and matches the norm scales to gains that bfloat16 can store:

```bash
python scripts/balance_input_scales.py ... --tied --output tied.safetensors

python scripts/run_quantization.py ... --rotate --rotation-mode online_hadamard \
  --input-scale-path tied.safetensors --fuse-input-scales
```

`tied.safetensors` is an input of the quantization only. Calibration and solvers see the scales next to the weights, as
without the option; they are moved when a finished block is stored. Scales that are not tied are refused before the first
block. Supported models: Qwen3 and Qwen3.5-MoE. `config.json` lists the transforms under
`quant_method: auto_quant_online_hadamard`, so that vLLM without the plugin refuses the checkpoint
([vLLM](../eval/README.md#online-hadamard-in-vllm)). Plain `transformers` only prints a warning and computes
something else: load it with `eval.load_eval_model`.

## Relation to `rotation.scheme: local`

The default `mode: quarot` has a scheme of the same kind, made for Qwen4
([implementation](QWEN4_ROTATION_IMPLEMENTATION.md)) and available for other models as `--rotation-scheme local`. It
transforms the same three kinds of input with the same closed form for the scales, but measures them itself at the start
of the run, and it subtracts the mean activation first and adds its effect back as a constant. On Qwen4-35B-A3B the mean
mattered more than the scales: KL of W4A4 RTN 0.227 with neither, 0.203 with scales, 0.172 with means, 0.167 with both
([ablation](QWEN4_ROTATION_ABLATION.md)). It has not been evaluated on Qwen3.5.

## Results (Qwen3.5-35B-A3B, December 2026)

KL and PPL against the FP32 model. **These numbers come from a layer-wise CPU emulation of the pipeline, not from this
CLI on a GPU**; for QuaRot W4A16 RTN it agreed with a GPU evaluation to 0.0004 +- 0.0007 in NLL. WikiText2 only; no
lm-eval accuracy was measured.

RTN, W4 group 128, 32 validation windows (FP32 PPL 6.558):

| Scheme | W4A16 KL | W4A16 PPL | W4A4 KL | W4A4 PPL |
| --- | --- | --- | --- | --- |
| no rotation | 0.0824 | 6.944 | 3.429 | 192.4 |
| `quarot` | 0.0695 | 6.783 | 0.938 | 16.73 |
| `quarot` + online `down_proj` (R4) | 0.0685 | 6.791 | 0.809 | 14.97 |
| `online_hadamard`, no input scales | 0.0597 | 6.725 | 0.127 | 7.23 |
| `online_hadamard`, balanced scales | 0.0360 | 6.748 | 0.0788 | 6.98 |

A4 uses clip ratio 0.9 in this table. With the best tested clip of each, `quarot` reaches 0.757 (0.7) and
`online_hadamard` with balanced scales 0.072 (0.8). At A16 the PPL difference between the two is within noise.

RTN + ReQuant (shared-input objective, 512 x 2048 calibration tokens, 177 windows, FP32 PPL 6.584):

| Setting | Scheme | KL | PPL |
| --- | --- | --- | --- |
| W4A16 | no rotation | 0.0343 | 6.746 |
| W4A16 | `quarot` | 0.0297 | 6.706 |
| W4A16 | `online_hadamard`, balanced scales | 0.0242 | 6.657 |
| W4A4 | `quarot`, clip 0.7 | 0.688 | 12.90 |
| W4A4 | `online_hadamard`, balanced scales, clip 0.8 | 0.0633 | 6.901 |

ReQuant recovers part of what `quarot` loses, so the W4A16 gain shrinks from 48% (RTN) to 19% in KL
(paired difference -0.0055 +- 0.0003, better in 173 of 177 windows). At W4A4 it does not close the gap: the paired
difference is -0.624 +- 0.007, better in all 177 windows. The clip ratios were chosen with RTN on the 32 validation
windows, which are part of the 177; the 145 test windows alone give the same differences.

## Cost and limits

- Estimated extra work: about 135k additions per token and layer, roughly 0.2% of the layer's multiply-adds. Not timed.
- **Inference needs the wrappers.** `eval.model_loader.load_eval_model` restores them. A plain
  `from_pretrained` computes a wrong function, and the vLLM backends of this repository refuse such checkpoints.
- Dimensions must be supported by the Hadamard construction, and stacked experts must be unfusable into `nn.Linear`.

## Related fixes for `mode: quarot`

- **MoE MTP head.** It is now loaded and adapted to R1. Before, draft top-1 accuracy of a rotated Qwen3.5-35B-A3B dropped
  from 76% to 0.3%.
- **Image inputs.** The vision merger writes into the residual stream and is now rotated with it.
- Both only affect MTP decoding and image inputs. Rotated Qwen3.5 checkpoints with a vision tower, and rotated Qwen3.5
  MoE checkpoints with an MTP head, that were exported earlier must be exported again to use these; text-only results are
  unaffected.

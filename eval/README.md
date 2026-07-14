# AutoQuant-MoE evaluation

In-tree PPL / top-20 KL / lm-eval QA. Uses ``dataset_root`` (default ``~/dataset``).

## Quick start

```bash
cd /home/mayongge/AutoQuant-MoE
conda activate gptq
pip install -e '.[eval]'   # once, for lm-eval

# Quant PPL only (wikitext-2)
python -m eval \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --dataset-root /home/mayongge/dataset \
  --eval-mode ppl \
  --eval-datasets wikitext2 \
  --max-batches 16 \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval

# FP vs quant: PPL + KL + QA (multi-GPU auto-dispatch)
python -m eval \
  --fp-model /home/mayongge/models/Qwen3.5-35B-A3B \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --dataset-root /home/mayongge/dataset \
  --eval-mode both \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

## Layout

```
eval/
  __init__.py
  __main__.py      # python -m eval
  data.py          # test-split encodings
  distribute.py    # Accelerate multi-GPU placement
  ppl.py           # corpus PPL
  kl.py            # top-20 KL(fp || quant) + quant PPL
  qa.py            # lm-eval accuracy tasks
  runner.py        # end-to-end benchmark
```

## Metrics

| Metric | Meaning |
|--------|---------|
| `PPL-<dataset>` | Teacher-forced perplexity on non-overlapping `eval_seq_len` windows |
| `KL-<dataset>` | Mean top-20 KL between FP and quant logits (same windows) |
| QA tasks | `piqa`, `hellaswag`, `arc_*`, `winogrande`, ... → accuracy % + `acc_avg` |

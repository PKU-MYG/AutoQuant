# Optional in-repo dataset mirrors

Prefer the shared location ``~/dataset`` (on this machine:
``/home/mayongge/dataset``). AutoQuant-MoE resolves that path automatically.

If you still want mirrors inside this repo:

```
datasets/
  LLM_compression_calibration/
  wikitext/
  ultrachat_2k/
  NuminaMath-1.5/
```

Otherwise leave this folder empty (or only this README); loaders fall back to
``~/dataset`` then the Hugging Face hub.

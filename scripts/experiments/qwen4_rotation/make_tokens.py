"""The tokens of the study: calibration sequences as scripts/run_quantization.py draws them, evaluation windows as eval/data.py encodes them."""

import hashlib
import json

import torch
from settings import CALIBRATION, DATASETS, MODEL, WINDOWS
from transformers import AutoTokenizer

from auto_quant.calibration.data import get_calibration_batches
from auto_quant.calibration.text_data import get_dataset_texts

LENGTH = 2048


def digest(ids):
    return hashlib.sha256(ids.long().contiguous().numpy().tobytes()).hexdigest()


tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
WINDOWS.parent.mkdir(parents=True, exist_ok=True)
sets, info = {}, {}
for name, dataset, split, limit in (
    ("wt2_val", "wikitext2", "validation", None),
    ("wt2_test", "wikitext2", "test", None),
    ("ultrachat", "ultrachat_2k", "test", 64),
    ("numinamath", "numinamath", "test", 64),
):
    ids = tokenizer(
        "\n\n".join(get_dataset_texts(tokenizer, dataset, split, datasets_root=DATASETS)), return_tensors="pt"
    ).input_ids[0]
    sets[name] = windows = ids[: len(ids) // LENGTH * LENGTH].view(-1, LENGTH)[:limit].long()
    info[name] = {"tokens": len(ids), "windows": len(windows), "sha256": digest(windows)}
    print(name, info[name], flush=True)
calibration = [
    ids.view(-1).long()
    for ids in get_calibration_batches(
        tokenizer, nsamples=512, seqlen=LENGTH, seed=0, dataset="wikitext2", dataset_root=DATASETS
    )
]
info["calibration"] = {"windows": len(calibration), "sha256": digest(torch.stack(calibration))}
print("calibration", info["calibration"])
torch.save(calibration, CALIBRATION)
torch.save(sets, WINDOWS)
WINDOWS.with_suffix(".json").write_text(json.dumps(info, indent=1))

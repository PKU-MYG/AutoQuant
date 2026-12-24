"""The local rotations every run of the study shares, made by AutoQuant's own code: fit_rotation.py [WINDOWS] [BATCH]

Three of them from one pass of the original model, below WORK/rotation: both (the default: equalized and centred), eq (equalized only) and
center (centred only). Each file is what a run with these options would write by itself.
"""

import hashlib
import sys
import time

import torch
from settings import CALIBRATION, MODEL, WORK

from auto_quant.algorithms.transforms.rotation import LocalRotation
from auto_quant.calibration import driver
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext, build_meta_model, hydrate_non_block_modules_
from auto_quant.modeling.fused_moe.replace_modules import apply_replacements

torch.set_grad_enabled(False)
windows, batch = (int(given) if given else default for given, default in zip([*sys.argv[1:], None, None], (32, 4)))
out = WORK / "rotation"
calibration = torch.load(CALIBRATION)
tokens = torch.cat([c.view(1, -1) for c in calibration])[:windows]
model = apply_replacements(build_meta_model(MODEL))
out.mkdir(parents=True, exist_ok=True)
analyzer = ModelAnalyzer(model)
context = DiskLayerwiseContext(MODEL, model, save_dir=out)
hydrate_non_block_modules_(model, context.loader, dtype=torch.bfloat16)
choices = {
    "both": dict(equalize=True, center=True),
    "eq": dict(equalize=True, center=False),
    "center": dict(equalize=False, center=True),
}
locals_ = {
    name: LocalRotation.random(analyzer, "branch_input,attention_output,down_input".split(","), 0) for name in choices
}


class Nested:
    """All three fits around one pass: each installs its hooks, then the next one runs."""

    analyzer = analyzer

    def fit(self, block, index, run):
        for name, rotation in locals_.items():
            run = (lambda rotation, inner, choice: lambda: rotation.fit(block, index, inner, **choice))(
                rotation, run, choices[name]
            )
        run()


started = time.time()
driver._fit_local_rotation(Nested(), model, list(tokens.split(batch)), 2048, torch.device("cuda:0"), context)
for name, rotation in locals_.items():
    rotation.origin = {
        "seed": 0,
        "equalized": choices[name]["equalize"],
        "centered": choices[name]["center"],
        "windows": len(tokens),
        "tokens": hashlib.sha256(tokens.long().numpy().tobytes()).hexdigest(),
    }
    path = rotation.save(out / name)
    print(
        name,
        "digest",
        rotation.digest(),
        path.stat().st_size,
        "bytes",
        {
            k: sum(len(g) for g in v.values())
            for k, v in (("scales", rotation.scales), ("means", rotation.means), ("offsets", rotation.offsets))
        },
    )
print(f"{time.time() - started:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

"""Quantized versions of a model next to the original, some windows at a time through all blocks, on any number of GPUs.

  chunk_eval.py prepare PLAN    (CPU) first inputs and forward arguments of all windows
  chunk_eval.py worker  PLAN    computes on the GPU it sees; start any number, stop any at any time
  chunk_eval.py table   PLAN    prints the scores

The states of a few windows (33.5 MB each) stay on the GPU from the first block to the last; what travels are the weights, as 4-bit codes
(0.4 GB per block): a tenth of the traffic of moving all states through host memory for every block.

PLAN (json, paths relative to WORK of settings.py): {"model": DIR?, "out": DIR, "tokens": FILE, "sets": [names], "limit": {set: windows}, "chunk": 16, "errors": {set: windows}, "by_version": bool?,
              "groups": [{"name": NAME, "weights": W, "streams": {STREAM: a_bits}, "sets": [names]?, "split": windows per forward?}]}
  W = {"rtn": ROTATION}    AutoQuant's RTN (4 bits, groups of 128, clip-scale search), done here
      {"layers": DIR}      the blocks of an AutoQuant run (its layers/ directory); "packs": NAME uses the packs of that group. Versions whose blocks
                           do not all exist yet are left out until they do
      {"float": ROTATION}  not quantized; with "reround": true every weight goes through two more roundings to BF16 (a control)
  ROTATION = null | {"state": FILE} | {"sites": "branch_input,...", "seed": 0}
The original model is the stream "BF16". The first time a version is needed its blocks are stored as packs: codes and scales of the quantized
linears, everything else as it is; a pack that would not give back every weight bit for bit is refused.

Environment: STATE_WINDOWS (windows x streams on the GPU, default 32), SPLIT (windows per forward, default 4), KEEP_PACKS (1: the packs of the
version at work stay in the host's memory).
"""

import contextlib
import copy
import fcntl
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from settings import MODEL, WORK

SEQ, BF16 = 2048, torch.bfloat16
KEEP = os.environ.get("KEEP_PACKS", "1") == "1"


def say(*a):
    return print(time.strftime("[%H:%M:%S]", time.gmtime()), *a, flush=True)


torch.set_grad_enabled(False)


def write_json(path, value):
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value))
    os.replace(tmp, path)


def write_pt(path, value):
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(value, tmp)
    os.replace(tmp, path)


def alive(pid):
    return os.path.exists(f"/proc/{pid}")


def model_skeleton(path):
    """The model with everything but its blocks, its analyzer and the reader of its checkpoint."""
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext, build_meta_model, hydrate_non_block_modules_
    from auto_quant.modeling.fused_moe.replace_modules import apply_replacements

    started = time.time()
    model = apply_replacements(build_meta_model(path))
    context = DiskLayerwiseContext(path, model, save_dir=None)
    hydrate_non_block_modules_(model, context.loader, dtype=BF16)
    say(f"model without its blocks after {time.time() - started:.0f} s")
    return model, ModelAnalyzer(model), context


class Plan:
    def __init__(self, path):
        self.__dict__.update(json.loads(Path(path).read_text()))
        self.path = Path(path)
        self.out = WORK / self.out
        self.model = getattr(self, "model", MODEL)
        for d in ("claims", "chunks", "blocks", "hidden", "scores", "reference", "packs"):
            (self.out / d).mkdir(parents=True, exist_ok=True)
        sets = torch.load(WORK / self.tokens)
        limit = getattr(self, "limit", {})
        first, rest, self.sets_of = [], [], {}
        kept = {name: sets[name][: limit.get(name)] if limit.get(name) else sets[name] for name in self.sets}
        for name, w in kept.items():  # the windows of "errors" come first
            e = min(len(w), self.errors.get(name, 0))
            first += [(name, j) for j in range(e)]
            rest += [(name, j) for j in range(e, len(w))]
        order = first + rest
        self.n, self.n_errors = len(order), len(first)
        self.windows = torch.stack([kept[name][j] for name, j in order]).long()
        self.set_rows = {
            name: [r for r, (s, _) in sorted(enumerate(order), key=lambda x: x[1][1]) if s == name]
            for name in self.sets
        }
        self.chunks = [range(a, min(self.n, a + self.chunk)) for a in range(0, self.n, self.chunk)]
        self.set_chunks = {
            name: [c for c, rows in enumerate(self.chunks) if set(rows) & set(self.set_rows[name])]
            for name in self.sets
        }
        self.group = {
            "BF16": {"name": "BF16", "weights": None, "streams": {"BF16": 16}},
            **{g["name"]: g for g in self.groups},
        }
        self.streams = ["BF16", *(s for g in self.groups for s in g["streams"])]
        assert len(set(self.streams)) == len(self.streams)

    def model_skeleton(self):
        return model_skeleton(self.model)


def prepare(plan):
    from auto_quant.calibration.driver import _build_block_context, _capture_block_inputs

    torch.set_num_threads(16)
    model, analyzer, _ = plan.model_skeleton()
    cpu = torch.device("cpu")
    batches = list(plan.windows.split(4))
    bank, args, kwargs = _capture_block_inputs(model, analyzer, batches, SEQ, cpu)
    context = _build_block_context(model, analyzer, batches, cpu, args, kwargs)
    copies = analyzer.stream_size // 2048
    bank = bank.view(plan.n, SEQ, copies, -1)
    assert all(
        torch.equal(bank[:, :, 0], bank[:, :, c]) for c in range(copies)
    )  # every copy of the stream starts as the embedding
    write_pt(plan.out / "first.pt", bank[:, :, 0].clone())
    write_pt(plan.out / "context.pt", {"context": context, "copies": copies})
    say(f"{plan.n} windows prepared, {plan.n_errors} of them measured in every block")


# -- packs --------------------------------------------------------------------------------------------------------------------------------------

GROUP = 128
PACKS_TOGETHER = 8  # blocks per task that makes packs
PARTS = ("gate_proj", "up_proj", "down_proj")


def encode(weight, scale):
    """[..., n] weights that lie on [..., n / 128] scales -> two 4-bit codes per byte; refused unless decode() gives the same bits."""
    codes = (weight.float().unflatten(-1, (-1, GROUP)) / scale.float()[..., None]).round().clamp(-8, 7).to(
        torch.int8
    ).flatten(-2) + 8
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    if not torch.equal(decode(packed, scale), weight):
        raise RuntimeError("the weights do not lie on this grid")
    return packed


def decode(packed, scale):
    codes = torch.stack([packed & 15, packed >> 4], -1).flatten(-2).float().sub_(8)
    return codes.unflatten(-1, (-1, GROUP)).mul_(scale.float()[..., None]).flatten(-2).to(BF16)


class Worker:
    def __init__(self, plan):
        self.plan, self.dev = plan, torch.device("cuda:0")
        torch.set_num_threads(4)
        self.budget, self.split = int(os.environ.get("STATE_WINDOWS", "32")), int(os.environ.get("SPLIT", "4"))
        saved = torch.load(plan.out / "context.pt", weights_only=False)
        self.context, self.copies = saved["context"], saved["copies"]
        self.first = torch.load(plan.out / "first.pt", mmap=True)
        self.model, self.analyzer, self.disk = plan.model_skeleton()
        self.layers = self.analyzer.get_layers()
        self.blocks = min(len(self.layers), getattr(plan, "last", 1000))
        self.rotations = {}
        self.thread = ThreadPoolExecutor(1)
        self.staging = None
        self.kept, self.kept_of = {}, None

    # -- which task next ---------------------------------------------------------------------------------------------------------------------------

    def _done(self, group, c):
        return (self.plan.out / "chunks" / f"{group}_{c:02d}.json").exists()

    def _score(self, stream, name):
        return self.plan.out / "scores" / f"{stream}.{name}.pt"

    def _scored(self, group, name):
        return all(self._score(s, name).exists() for s in self.plan.group[group]["streams"])

    def _claim(self, name):
        return self.plan.out / "claims" / f"{name}.json"

    def _held(self, name):
        try:
            return alive(json.loads(self._claim(name).read_text())["pid"])
        except (OSError, ValueError):
            return False

    def _take(self, name):
        write_json(
            self._claim(name), {"pid": os.getpid(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "at": time.time()}
        )

    @contextlib.contextmanager
    def _lock(self):
        with open(self.plan.out / "lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def next_task(self):
        """("chunks", group, [numbers]), ("packs", group, [blocks]), ("score", group, set), None if there is nothing to do right now, False if there is nothing left."""
        plan = self.plan
        every = range(len(plan.chunks))
        measured = [c for c in every if plan.chunks[c][0] < plan.n_errors]
        with self._lock():
            names = list(plan.group)
            sets = {g: plan.group[g].get("sets", plan.sets) for g in names}
            left = {
                g: [c for c in every if not self._done(g, c) and any(c in plan.set_chunks[name] for name in sets[g])]
                for g in names
            }
            if not any(left.values()) and all(self._scored(g, name) for g in names for name in sets[g]):
                return False
            names = [g for g in names if self._ready(g)]

            def take(group, wanted):
                """Adjacent chunks nobody computes, as many as fit."""
                room, got = max(1, self.budget // (plan.chunk * len(plan.group[group]["streams"]))), []
                for c in wanted:
                    if self._held(f"{group}_{c:02d}"):
                        if got:
                            break
                        continue
                    if got and c != got[-1] + 1:
                        break
                    got.append(c)
                    if len(got) == room:
                        break
                for c in got:
                    self._take(f"{group}_{c:02d}")
                return ("chunks", group, got) if got else None

            if task := take("BF16", [c for c in left["BF16"] if c in measured]):
                return task
            reference = not any(c in measured for c in left["BF16"])
            missing = {
                g: [i for i in range(self.blocks) if not self._pack(g, i).exists()]
                if left[g] and self._packed(g)
                else []
                for g in names[1:]
            }
            for g in names[1:]:  # version by version: the packs, then the measured windows
                for a in range(0, self.blocks, PACKS_TOGETHER):
                    blocks = [i for i in missing[g] if a <= i < a + PACKS_TOGETHER]
                    if blocks and "packs" not in plan.group[g] and not self._held(f"{g}_packs{a:02d}"):
                        self._take(f"{g}_packs{a:02d}")
                        return "packs", g, blocks
                if (
                    reference
                    and not missing[g]
                    and left[g][:1] == [0]
                    and (task := take(g, [c for c in left[g] if c in measured] or left[g]))
                ):
                    return task

            def here(g, name):
                return [c for c in left[g] if c in plan.set_chunks[name]]

            for name in plan.sets:
                for g in names:
                    if (
                        name in sets[g]
                        and not here(g, name)
                        and not here("BF16", name)
                        and not self._scored(g, name)
                        and not self._held(f"{g}_score_{name}")
                    ):
                        self._take(f"{g}_score_{name}")
                        return "score", g, name
            # Then the first set for all versions (unless the plan says "by_version"), then version by version, so that each is read once from the disk.
            steps = [] if getattr(plan, "by_version", False) else [(g, plan.sets[:1]) for g in names]
            for g, wanted in [("BF16", plan.sets), *steps, *((g, plan.sets) for g in names)]:
                if g == "BF16" or (reference and not missing[g]):
                    for name in wanted:
                        if name in sets[g] and (task := take(g, here(g, name))):
                            return task
        return None

    def run(self):
        failures, idle = 0, time.time()
        while (task := self.next_task()) is not False:
            if task is None:
                if time.time() - idle > 300:
                    say("nothing to do at present")
                    return
                time.sleep(1)
                continue
            idle = time.time()
            kind, group, *numbers = task
            names = (
                [f"{group}_score_{numbers[0]}"]
                if kind == "score"
                else [f"{group}_packs{numbers[0][0] // PACKS_TOGETHER * PACKS_TOGETHER:02d}"]
                if kind == "packs"
                else [f"{group}_{c:02d}" for c in numbers[0]]
            )
            try:
                (
                    self.score(group, numbers[0])
                    if kind == "score"
                    else self.make_packs(group, numbers[0])
                    if kind == "packs"
                    else self.advance(group, numbers[0])
                )
                failures = 0
            except torch.cuda.OutOfMemoryError as error:
                failures += 1
                say(f"{names}: out of memory ({str(error)[:160]}), attempt {failures}")
                error.__traceback__ = None
                del error
                torch.cuda.empty_cache()
                if failures >= 4:
                    sys.exit(3)
                time.sleep(10)
            finally:
                for name in names:
                    self._claim(name).unlink(missing_ok=True)
        say(
            f"nothing left to do, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved"
        )

    # -- weights ---------------------------------------------------------------------------------------------------------------------------------------

    def rotation(self, group):
        from auto_quant.algorithms.transforms.rotation import LocalRotation

        weights = self.plan.group[group]["weights"] or {}
        spec = weights.get("rtn") or weights.get("float")
        if "layers" in weights and (WORK / weights["layers"] / "online_rotation.safetensors").exists():
            spec = {"state": weights["layers"]}
        if not spec:
            return None
        key = json.dumps(spec, sort_keys=True)
        if key not in self.rotations:
            self.rotations[key] = (
                LocalRotation.load(self.analyzer, WORK / spec["state"])
                if "state" in spec
                else LocalRotation.random(self.analyzer, spec["sites"].split(","), spec["seed"])
            )
        return self.rotations[key]

    def _pack(self, group, i):
        return self.plan.out / "packs" / self.plan.group[group].get("packs", group) / f"{i:02d}.pt"

    def _packed(self, group):
        weights = self.plan.group[group]["weights"]
        return weights is not None and "float" not in weights

    def _ready(self, group):
        """Whether all blocks of this version exist: always, unless they come from a run that is still going on."""
        weights = self.plan.group[group]["weights"] or {}
        return "layers" not in weights or all(
            self._pack(group, i).exists() or (WORK / weights["layers"] / f"layer_{i:04d}.pt").exists()
            for i in range(self.blocks)
        )

    def index(self, path):
        """Where the tensors of a pack lie in its file: [[kind, name, part, offset, dtype, shape]]."""
        note = path.with_suffix(".index.json")
        if note.exists():
            return json.loads(note.read_text())
        from torch._subclasses import FakeTensorMode

        with FakeTensorMode():
            saved = torch.load(path)
        found = [
            [
                kind,
                name,
                part,
                t.untyped_storage()._checkpoint_offset + t.storage_offset() * t.element_size(),
                str(t.dtype).removeprefix("torch."),
                list(t.shape),
            ]
            for kind in ("raw", "linears", "experts")
            for name, value in saved[kind].items()
            for part, t in enumerate(value if isinstance(value, tuple) else (value,))
            if t.is_contiguous() or sys.exit(f"{path}: {name}")
        ]
        write_json(note, found)
        return found

    def read(self, group, i):
        """The file of a pack in pinned memory (in the background, while the block before it computes). The files of the version at work stay in
        memory (17 GB): the disk is the slowest part, and its page cache does not keep them while other jobs stream whole checkpoints."""
        path = self._pack(group, i)
        entries, size = self.index(path), path.stat().st_size
        if self.staging is None or len(self.staging) < size:
            self.staging = None
            self.staging = torch.empty(size + (16 << 20), dtype=torch.uint8).pin_memory()
        if self.kept_of != path.parent:
            self.kept, self.kept_of = {}, path.parent
        if (kept := self.kept.get(i)) is not None and len(kept) == size:
            self.staging[:size].copy_(kept)
            return entries, size
        kept = torch.empty(size, dtype=torch.uint8) if KEEP else self.staging
        view = memoryview(kept.numpy())[:size]
        fd = os.open(path, os.O_RDONLY)

        def piece(start):  # several requests at a time: a single reader gets only a few MB/s of the busy disk
            end = min(size, start + (1 << 24))
            while start < end:
                start += os.preadv(fd, [view[start:end]], start) or sys.exit(f"{path}: short read")

        try:
            with ThreadPoolExecutor(6) as readers:
                list(readers.map(piece, range(0, size, 1 << 24)))
        finally:
            os.close(fd)
        if KEEP:
            self.kept[i] = kept
            self.staging[:size].copy_(kept)
        return entries, size

    def unpack(self, entries, size):
        """The pack that lies in pinned memory, on the GPU."""
        block, pack = self.staging[:size].to(self.dev), {"raw": {}, "linears": {}, "experts": {}}
        for kind, name, part, at, dtype, shape in entries:
            dtype = getattr(torch, dtype)
            tensor = block[at : at + torch.Size(shape).numel() * dtype.itemsize].view(dtype).view(shape)
            if kind == "raw":
                pack[kind][name] = tensor.clone()
            else:
                pack[kind][name] = (*pack[kind].get(name, ()), tensor)
        return pack

    def build(self, i, group, pack=None):
        """The block of this version on the GPU with its online transforms."""
        from auto_quant.modeling.disk_layerwise import _set_buffer, _set_param, hydrate_module_

        layer = self.skeleton(i)
        if not self._packed(group):
            hydrate_module_(layer, self.disk.loader, f"{self.disk.block_prefix}.{i}.", self.dev, BF16)
            if (self.plan.group[group]["weights"] or {}).get("reround"):
                for module in self.analyzer.find_block_linears(layer).values():
                    module.weight.data.mul_(0.5**0.5).mul_(2**0.5)
            if (rotation := self.rotation(group)) is not None:
                rotation.rotate_weights(layer, i)
                rotation.wrap(layer, i)
            return layer
        buffers = dict(layer.named_buffers())
        for name, tensor in pack["raw"].items():
            (_set_buffer if name in buffers else _set_param)(layer, name, tensor)
        for name, (packed, scale) in pack["linears"].items():
            _set_param(layer, name, decode(packed, scale))
        for part, (packed, scale) in pack["experts"].items():
            stack = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=BF16, device=self.dev)
            for a in range(0, len(stack), 16):
                stack[a : a + 16] = decode(packed[a : a + 16], scale[a : a + 16])
            for e, weight in enumerate(stack):
                _set_param(layer, f"mlp.experts.{e}.{part}.weight", weight)
        del pack
        assert not any(t.is_meta for t in (*layer.parameters(), *layer.buffers()))
        if (rotation := self.rotation(group)) is not None:
            rotation.wrap(layer, i)
        return layer

    def skeleton(self, i):
        """A copy of block i without weights; it shares the n-gram table (41 GB, mapped from the checkpoint)."""
        return copy.deepcopy(
            self.layers[i],
            {id(t): t for m in self.layers[i].modules() for t in getattr(m, "shards", ()) if torch.is_tensor(t)},
        )

    def make_packs(self, group, blocks):
        started = time.time()
        torch.cuda.reset_peak_memory_stats()
        for i in blocks:
            self.make_pack(i, group, self.skeleton(i))
        torch.cuda.empty_cache()
        say(
            f"{group:10s} packs of blocks {blocks[0]}-{blocks[-1]} in {time.time() - started:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        )

    def make_pack(self, i, group, layer):
        from auto_quant.calibration import driver
        from auto_quant.config import QuantConfig
        from auto_quant.modeling.disk_layerwise import hydrate_module_

        weights, note, scales, started = self.plan.group[group]["weights"], {}, {}, time.time()
        if "layers" in weights:
            saved = torch.load(
                WORK / weights["layers"] / f"layer_{i:04d}.pt", map_location="cpu", mmap=True, weights_only=False
            )
            missing, unexpected = layer.load_state_dict(saved["state_dict"], strict=False, assign=True)
            assert not missing and not unexpected, (missing[:3], unexpected[:3])
            layer.to(self.dev)
            prefix = f"model.layers.{i}."
            scales = {
                k.removeprefix(prefix).removesuffix(".module"): q.scale.to(self.dev)
                for k, q in saved["quantizers"].items()
            }
        else:
            hydrate_module_(layer, self.disk.loader, f"{self.disk.block_prefix}.{i}.", self.dev, BF16)
            if (rotation := self.rotation(group)) is not None:
                rotation.rotate_weights(layer, i)
            config = QuantConfig(bits=4, sym=True, group_size=GROUP, clip_scale_search=True, clip_scale_search_chunk=4)
            kinds, error, digest = {}, {}, {}
            for name, module in self.analyzer.find_block_linears(layer).items():
                if not driver._skip(name, config):
                    kinds.setdefault(
                        name if ".experts." not in name else "experts." + name.rsplit(".", 1)[-1], []
                    ).append((name, module))
            for kind, linears in kinds.items():
                total = torch.zeros(2, dtype=torch.float64, device=self.dev)
                for at in range(0, len(linears), 4):
                    few = [
                        (n, m, driver._make_quantizer(config, weight_groupsize=GROUP)) for n, m in linears[at : at + 4]
                    ]
                    before = torch.stack([m.weight.data for _, m, _ in few])
                    driver._round_all_to_grid(few, BF16)
                    after = torch.stack([m.weight.data for _, m, _ in few]).float()
                    before = before.float()
                    total += torch.stack([(after - before).pow(2).sum(), before.pow(2).sum()]).double()
                    del before, after
                    for name, module, quantizer in few:
                        scales[name] = quantizer.scale
                        if ".experts." not in name or name.split(".experts.")[1].split(".")[0] in ("0", "255"):
                            digest[name] = hashlib.sha256(
                                module.weight.data.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                            ).hexdigest()[:16]
                error[kind] = total
            note = {"digest": digest, "weight_error": {k: v.tolist() for k, v in error.items()}}
        state = layer.state_dict()
        pack = {"raw": {}, "linears": {}, "experts": {}}
        count = sum(1 for n in scales if n.endswith("down_proj") and ".experts." in n)
        for part in PARTS:
            names = [f"mlp.experts.{e}.{part}" for e in range(count)]
            packed = []
            for a in range(0, count, 8):
                packed.append(
                    encode(
                        torch.stack([state[f"{n}.weight"] for n in names[a : a + 8]]),
                        torch.stack([scales[n] for n in names[a : a + 8]]),
                    ).cpu()
                )
            pack["experts"][part] = (torch.cat(packed), torch.stack([scales[n] for n in names]).cpu())
        for name, tensor in state.items():
            linear = name.removesuffix(".weight")
            if ".experts." in name and linear in scales:
                continue
            if linear in scales:
                pack["linears"][name] = (encode(tensor, scales[linear]).cpu(), scales[linear].cpu())
            else:
                pack["raw"][name] = tensor.detach().cpu().clone()
        path = self._pack(group, i)
        path.parent.mkdir(exist_ok=True)
        write_pt(path, pack)
        note["seconds"] = time.time() - started
        write_json(path.with_suffix(".json"), note)

    # -- some windows through all blocks -----------------------------------------------------------------------------------------------------------------

    def advance(self, group, numbers):
        from auto_quant.algorithms.quantization.act import configure_block_actquant, wrap_block_actquant

        plan, t0 = self.plan, time.time()
        streams = plan.group[group]["streams"]
        original = group == "BF16"
        packed = self._packed(group)
        split = plan.group[group].get("split", self.split)
        torch.cuda.reset_peak_memory_stats()
        rows = [r for c in numbers for r in plan.chunks[c]]
        measured = [j for j, r in enumerate(rows) if r < plan.n_errors]
        m = len(measured)
        assert measured == list(range(m))
        start = self.first[rows[0] : rows[-1] + 1].to(self.dev)
        start = start[:, :, None].expand(-1, -1, self.copies, -1).flatten(2)
        states = {s: start.clone() for s in streams}
        del start
        found = {s: {} for s in streams}
        spent = {"weights": 0.0, "forward": 0.0}
        ahead = self.thread.submit(self.read, group, 0) if packed else None
        for i in range(self.blocks):

            def lap(name):
                nonlocal t
                torch.cuda.synchronize()
                now = time.time()
                spent[name] = spent.get(name, 0.0) + now - t
                t = now

            t = began = time.time()
            file = ahead.result() if packed else None
            lap("read")
            pack = self.unpack(*file) if packed else None
            lap("copy")
            if packed and i + 1 < self.blocks:
                ahead = self.thread.submit(self.read, group, i + 1)
            layer = self.build(i, group, pack)
            pack = None
            lap("build")
            spent["weights"] += time.time() - began
            t = time.time()
            routes = []
            hook = layer.mlp.gate.register_forward_hook(lambda _m, _a, out: routes.append(out[2]))
            for stream, a_bits in streams.items():
                if a_bits < 16:
                    wrap_block_actquant(layer)
                    configure_block_actquant(layer, a_bits=a_bits, a_asym=True, a_clip_ratio=0.9)
                state = states[stream]
                routes.clear()
                size = 2 if getattr(layer, "ple", None) is not None else split
                for a in range(0, len(rows), size):
                    state[a : a + size] = self.forward(layer, i, state[a : a + size], rows[a : a + size])
                if m:
                    chosen = torch.cat([r.view(-1, SEQ, r.shape[-1]) for r in routes])[:m]
                    if original:
                        for c in numbers:
                            here = [j for j in measured if rows[j] in plan.chunks[c]]
                            if here:
                                write_pt(
                                    plan.out / "reference" / f"{i:02d}_{c:02d}.pt",
                                    {
                                        "rows": [rows[j] for j in here],
                                        "state": state[here].cpu(),
                                        "routes": chosen[here].to(torch.int16).cpu(),
                                    },
                                )
                    else:
                        found[stream][i] = self.against_original(
                            i, [c for c in numbers if plan.chunks[c][0] < plan.n_errors], state, chosen
                        )
            hook.remove()
            del layer, hook
            torch.cuda.synchronize()
            spent["forward"] += time.time() - t
            if os.environ.get("VERBOSE"):
                say(
                    f"  block {i}: weights so far {spent['weights']:.1f} s, forward so far {spent['forward']:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
                )
        final = self.analyzer.get_final_module().to(self.dev)
        for stream, state in states.items():
            hidden = torch.cat([final(state[a : a + 4]).to(BF16).cpu() for a in range(0, len(rows), 4)])
            for c in numbers:
                at = rows.index(plan.chunks[c][0])
                write_pt(plan.out / "hidden" / f"{stream}_{c:02d}.pt", hidden[at : at + len(plan.chunks[c])].clone())
            if found[stream]:
                write_pt(plan.out / "blocks" / f"{stream}_{numbers[0]:02d}.pt", found[stream])
        del states, state
        torch.cuda.empty_cache()
        seconds = time.time() - t0
        for c in numbers:
            write_json(
                plan.out / "chunks" / f"{group}_{c:02d}.json",
                {
                    "seconds": seconds,
                    **spent,
                    "windows": len(rows),
                    "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "peak": torch.cuda.max_memory_allocated(),
                },
            )
        errors = " ".join(
            f"{s}:{(sum(f[self.blocks - 1]['error'].double().sum() for f in [v]) / v[self.blocks - 1]['norm'].double().sum()).sqrt():.4f}"
            for s, v in found.items()
            if v
        )
        say(
            f"{group:10s} chunks {numbers} ({len(rows)} windows x {len(streams)}) in {seconds:.0f} s: weights {spent['weights']:.0f} (read {spent['read']:.0f}, copy {spent['copy']:.0f}, build {spent['build']:.0f}), forward {spent['forward']:.0f}, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB {errors}"
        )

    def forward(self, layer, i, x, rows):
        from auto_quant.modeling.block_replay import run_block

        args, kwargs = self.context.resized(i, len(rows), rows)
        return run_block(layer, x, args, kwargs, self.dev)

    def against_original(self, i, chunks, state, chosen):
        parts, at = [], 0
        for c in chunks:
            reference = torch.load(self.plan.out / "reference" / f"{i:02d}_{c:02d}.pt", mmap=True)
            for j, row in enumerate(reference["rows"]):  # one window at a time
                g, w = state[at].float(), reference["state"][j].to(self.dev).float()
                entry = {"error": (g - w).pow(2).sum(-1), "norm": w.pow(2).sum(-1)}
                g, w = (v.unflatten(-1, (self.copies, -1)) for v in (g, w))
                cos = (g * w).sum(-1) / (g.norm(dim=-1) * w.norm(dim=-1)).clamp_min(1e-20)
                entry["direction"] = (2 - 2 * cos).mean(-1).half()
                theirs = reference["routes"][j].to(self.dev)
                entry["shared"] = (chosen[at][..., None] == theirs[..., None, :]).any(-1).sum(-1).to(torch.uint8)
                entry["row"] = torch.tensor(row)
                parts.append(entry)
                at += 1
        return {k: torch.stack([p[k].cpu() for p in parts]) for k in parts[0]}

    # -- scores --------------------------------------------------------------------------------------------------------------------------------------------

    def score(self, group, name):
        plan = self.plan
        head = self.analyzer.get_lm_head().to(self.dev)

        def window(stream, w):
            c = w // plan.chunk
            return torch.load(plan.out / "hidden" / f"{stream}_{c:02d}.pt", mmap=True)[w - plan.chunks[c][0]].to(
                self.dev
            )

        for stream in plan.group[group]["streams"]:
            if self._score(stream, name).exists():
                continue
            started = time.time()
            lines = [
                score_window(
                    head,
                    window(stream, w),
                    None if group == "BF16" else window("BF16", w),
                    plan.windows[w].to(self.dev),
                )
                for w in plan.set_rows[name]
            ]
            write_pt(
                self._score(stream, name), {"windows": torch.tensor(lines, dtype=torch.float64), "columns": COLUMNS}
            )
            say(f"{stream} on {name}: scored in {time.time() - started:.0f} s")
            print_scores(plan, [stream])
        head.to("cpu")
        torch.cuda.empty_cache()


COLUMNS = ["nll_sum", "kl_sum", "kl20_sum", "same_top1", "right_top1"]


def score_window(head, hidden, reference, ids, size=256):
    total = torch.zeros(5, dtype=torch.float64, device=hidden.device)
    n = len(ids) - 1
    for a in range(0, len(ids), size):
        b = min(len(ids), a + size)
        p = min(b, n) - a
        logits = head(hidden[a:b]).float()
        logp = logits.log_softmax(-1)
        target = ids[a + 1 : a + p + 1]
        total[0] -= logp[:p].gather(-1, target[:, None]).sum().double()
        best = logits[:p].argmax(-1)
        total[4] += (best == target).sum()
        if reference is not None:
            theirs = head(reference[a:b]).float()
            want = theirs.log_softmax(-1)
            total[1] += (want[:p].exp() * (want[:p] - logp[:p])).sum().double()
            total[3] += (theirs[:p].argmax(-1) == best).sum()
            top, at = theirs.topk(20, dim=-1)
            q, r = logits.gather(-1, at).log_softmax(-1), top.log_softmax(-1)
            total[2] += (r.exp() * (r - q)).sum().double()
            del theirs, want
        del logits, logp
    return total.tolist()


def print_scores(plan, streams=None):
    for stream in streams or plan.streams:
        text = []
        for name in plan.sets:
            path = plan.out / "scores" / f"{stream}.{name}.pt"
            if not path.exists():
                continue
            windows = torch.load(path)["windows"]
            s = windows.sum(0)
            n = len(windows) * (SEQ - 1)
            text.append(
                f"{name}: PPL {float((s[0] / n).exp()):.4f} KL {float(s[1] / n):.4f} KL20 {float(s[2]) / (len(windows) * SEQ):.4f} top1 {100 * float(s[3]) / n:.2f}"
            )
        if text:
            print(f"{stream:16s} " + " | ".join(text), flush=True)


if __name__ == "__main__":
    role, plan = sys.argv[1], Plan(sys.argv[2])
    if role == "prepare":
        prepare(plan)
    elif role == "worker":
        Worker(plan).run()
    else:
        print_scores(plan)

"""Runs a script within a share of a GPU's memory: launch.py SCRIPT [ARGS...]

MEMORY_MIB       the share, the driver's context (480 MiB) included. The script is told that no more memory than this is free.
SPLIT_SEQUENCES  transformers' reference of the gated delta rule gets this many sequences at a time, the token indexer of the full attention
                 one: the same bits with less memory. The study used 4.
"""

import os
import runpy
import sys

import torch

if os.environ.get("MEMORY_MIB"):
    share = (int(os.environ["MEMORY_MIB"]) - 480) * 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, share / torch.cuda.get_device_properties(0).total_memory), 0)
    device_free = torch.cuda.mem_get_info

    def mem_get_info(device=None):
        free, total = device_free(device)
        return max(0, min(free, share - torch.cuda.memory_reserved(0))), total

    torch.cuda.mem_get_info = mem_get_info

few = int(os.environ.get("SPLIT_SEQUENCES", "0"))
if few:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

    whole = modeling.torch_chunk_gated_delta_rule
    select = modeling.Qwen4MoeTextQSAIndexer.forward

    def split(query, key, value, g, beta, **kwargs):
        if len(query) <= few or kwargs.get("output_final_state") or kwargs.get("initial_state") is not None:
            return whole(query, key, value, g=g, beta=beta, **kwargs)
        parts = zip(*(each.split(few) for each in (query, key, value, g, beta)))
        return torch.cat([whole(q, k, v, g=decay, beta=b, **kwargs)[0] for q, k, v, decay, b in parts]), None

    def select_each(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if len(hidden_states) == 1 or cache is not None:
            return select(
                self,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        def row(value, i):
            return value if value is None or len(value) == 1 else value[i : i + 1]

        chosen = [
            select(
                self,
                hidden_states=hidden_states[i : i + 1],
                position_embeddings=tuple(row(v, i) for v in position_embeddings),
                attention_mask=row(attention_mask, i),
                cache=None,
                **kwargs,
            )
            for i in range(len(hidden_states))
        ]
        return torch.cat(chosen)

    modeling.torch_chunk_gated_delta_rule = split
    modeling.Qwen4MoeTextQSAIndexer.forward = select_each

script = os.path.abspath(sys.argv[1])
sys.argv = [script, *sys.argv[2:]]
sys.path[0] = os.path.dirname(script)
runpy.run_path(script, run_name="__main__")
print(
    f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved"
)

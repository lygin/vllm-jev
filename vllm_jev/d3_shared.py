"""One whole-prompt prefill per group of WeMM-Decision text questions."""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from .d3 import MAX_BRANCHES
from .d3_prefix import _SPANS_KEY, _FlashBatch

_GDN_KEY = "vllm_jev.d3_gdn"


def layout(params, lengths):
    """One tuple per V1 row, in the runner's current (possibly reordered) batch."""
    extras = [p.extra_kwargs or {} for p in params]
    if not any("jev_d3_branches" in e for e in extras):
        return None
    rows = []
    for extra, n in zip(extras, lengths, strict=True):
        state = extra.get("compressed_token_type_ids", n)
        branches = extra.get("jev_d3_branches")
        if branches is None:
            branches = [] if n == state else [n - state]
        elif not 2 <= len(branches) <= MAX_BRANCHES:
            raise ValueError("invalid WeMM-Decision question count")
        row = (state, *branches)
        if any(type(i) is not int or i <= 0 for i in row) or sum(row) != n:
            raise ValueError("invalid WeMM-Decision state/question lengths")
        rows.append(row)
    return rows


@dataclass
class GDNBatch:
    history: torch.Tensor
    order: torch.Tensor
    cu_state: torch.Tensor
    cu_suffix: torch.Tensor
    owners: torch.Tensor
    split: int
    readout: torch.Tensor

    def recurrent(self, rule, inputs, output):
        # The kernel returns one FP32 recurrent state per request. Each
        # question starts with its own copy of the matching state.
        trace = getattr(self, "trace", None)
        if trace is not None:
            trace.mark("prep")
        states, final = rule(
            *(x[: self.split] for x in inputs),
            cu_seqlens=self.cu_state,
            output_final_state=True,
        )
        if trace is not None:
            trace.mark("state")
        initial = final.index_select(0, self.owners)
        if trace is not None:
            trace.mark("fork")
        questions = rule(
            *(x[self.split :] for x in inputs),
            initial_state=initial,
            cu_seqlens=self.cu_suffix,
            output_final_state=False,
        )
        if trace is not None:
            trace.mark("questions")
        # Avoid materializing another full [tokens, heads, dim] tensor on Lite.
        if output.shape[1:] == (32, 128):
            output.index_copy_(0, self.order[: self.split], states)
            output.index_copy_(0, self.order[self.split :], questions)
        else:
            output.index_copy_(0, self.order, torch.cat((states, questions)))
        output[len(self.order) :].zero_()
        if trace is not None:
            trace.mark("scatter")


def plan(rows, device, flash):
    """Build FlashAttention visibility, RoPE indices and the two GDN batches once per step."""
    cu_q, cu_k, kv, positions = [0], [0], [], []
    cu_s, cu_b, owners = [0], [0], []
    state_history, suffix_history, readout = [], [], []
    max_q = max_k = 0
    for owner, (state, *branches) in enumerate(rows):
        start = cu_q[-1]
        prefix = np.arange(start, start + state, dtype=np.int32)
        tail = np.full(3, -1, dtype=np.int32)
        tail[-min(state, 3) :] = prefix[-3:]
        # Keep ordinary single-question GDN rows intact in a mixed batch.
        shared = len(branches) > 1
        cu_s.append(cu_s[-1] + state + (0 if shared else sum(branches)))
        for i, size in enumerate((state, *branches)):
            left = cu_q[-1]
            right = left + size
            cu_q.append(right)
            if i or not branches:
                readout.append(right - 1)
            # State attends to itself. A suffix sees state and that suffix only.
            if i:
                kv.append(prefix)
                if shared:
                    owners.append(owner)
                    cu_b.append(cu_b[-1] + size)
            indices = np.arange(left, right, dtype=np.int32)
            kv.append(indices)
            keys = size + (state if i else 0)
            cu_k.append(cu_k[-1] + keys)
            max_q = max(max_q, size)
            max_k = max(max_k, keys)
            positions.append(indices - (left - start - state) if i else indices)
            # Width-four causal convolution restarts from the same three
            # state rows at each branch, even for a very short state.
            lead = tail if i else np.full(3, -1, dtype=np.int32)
            stream = np.concatenate((lead, indices))
            history = suffix_history if i and shared else state_history
            history.append(np.lib.stride_tricks.sliding_window_view(stream, 4))

    def upload(dtype, *parts):
        # PyTorch cannot pin a tensor constructed from a NumPy array. Write
        # directly into PyTorch-owned storage before the asynchronous copy.
        lengths = [len(part) for part in parts]
        host = torch.empty(
            sum(lengths),
            dtype=dtype,
            pin_memory=device.type == "cuda",
            device="cpu",
        )
        np.concatenate(parts, out=host.numpy())
        return host.to(device, non_blocking=True).split(lengths)

    history = np.concatenate(state_history + suffix_history)
    q, k, indices, hist = upload(
        torch.int32, cu_q, cu_k, np.concatenate(kv), history.ravel()
    )
    pos, s, b, owner_indices, order, ends = upload(
        torch.long,
        np.concatenate(positions),
        cu_s,
        cu_b,
        owners,
        history[:, 3],
        readout,
    )
    batch = GDNBatch(hist.view(-1, 4), order, s, b, owner_indices, cu_s[-1], ends)
    if device.type == "mlu":
        from .d3_mlu_shared import MLUBatch, flash_attention

        flash = flash_attention
        batch = MLUBatch(batch, cu_s, cu_b)
    return _FlashBatch(flash, q, k, indices, max_q, max_k, cu_q[-1]), batch, pos


@contextmanager
def shared_batch(context, rows, positions, flash):
    attention, gdn, pos = plan(rows, positions.device, flash)
    extra = context.additional_kwargs
    old = extra.copy()
    # Retain the input address used by piecewise CUDA graph replay.
    target = positions[..., : len(pos)]
    saved = target.clone()
    target.copy_(saved.index_select(-1, pos))
    extra[_SPANS_KEY] = attention
    extra[_GDN_KEY] = gdn
    try:
        yield gdn
    finally:
        target.copy_(saved)
        for key in (_SPANS_KEY, _GDN_KEY):
            if key in old:
                extra[key] = old[key]
            else:
                extra.pop(key, None)


def pool(original, hidden_states, pooling_metadata):
    """Retain ordinary pooling for other requests in the same batch."""
    result = original(hidden_states=hidden_states, pooling_metadata=pooling_metadata)
    rows = layout(
        pooling_metadata.pooling_params, pooling_metadata.prompt_lens.tolist()
    )
    if rows is None:
        return result
    result = list(result)
    offset = 0
    ends, groups = [], []
    for i, (state, *branches) in enumerate(rows):
        offset += state
        for size in branches:
            offset += size
            if len(branches) > 1:
                ends.append(offset - 1)
        if len(branches) > 1:
            groups.append((i, len(branches)))
    selected = hidden_states.index_select(
        0, torch.tensor(ends, device=hidden_states.device)
    )
    for (i, _), vectors in zip(groups, selected.split([n for _, n in groups])):
        result[i] = vectors.to(result[i].dtype)
    return result

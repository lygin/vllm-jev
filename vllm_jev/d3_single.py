"""WeMM-Decision whole-prompt prefill for batches of independent text questions."""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from .d3_prefix import _SPANS_KEY, _FlashBatch
from .d3_shared import _GDN_KEY


@dataclass
class SingleBatch:
    offsets: torch.Tensor
    cu_seqlens: torch.Tensor

    @property
    def readout(self):
        return self.cu_seqlens[1:] - 1

    def supports(self, layer, mixed, b, a, output, *, sm120=False):
        n = len(self.offsets)
        # Keep the Hopper Pro fallback. SM120 uses our FlashInfer prefill
        # even when the stock vLLM layer has selected Triton.
        heads = layer.num_v_heads if sm120 else 32
        if sm120 and (layer.num_k_heads != 16 or heads not in (32, 48)):
            return False
        width_qkv = (2 * 16 + heads) * 128
        return (
            all(
                t.ndim == 2
                and t.shape[0] >= n
                and t.shape[1] == width
                and t.stride(1) == 1
                for t, width in ((mixed, width_qkv), (a, heads), (b, heads))
            )
            and layer.conv1d.weight.shape == (width_qkv, 1, 4)
            and all(
                t.numel() == heads and t.is_contiguous()
                for t in (layer.A_log, layer.dt_bias)
            )
            and output.shape[0] >= n
            and output.shape[1:] == (heads, 128)
            and output.is_contiguous()
            and output.dtype == mixed.dtype == torch.bfloat16
        )

    def forward(self, layer, mixed, b, a, output, rule):
        from .d3_conv import single_gdn_prep

        tokens = len(self.offsets)
        inputs = single_gdn_prep(
            mixed, layer.conv1d.weight, a, b, layer.A_log, layer.dt_bias, self.offsets
        )
        trace = getattr(self, "trace", None)
        if trace is not None:
            trace.mark("prep")
        # Whole pooling rows never decode or resume. No recurrent cache
        # gather, per-request zeroing, final-state scatter or output copy.
        rule(
            *inputs,
            cu_seqlens=self.cu_seqlens,
            initial_state=None,
            output_final_state=False,
            output=output[:tokens],
        )
        output[tokens:].zero_()
        if trace is not None:
            trace.mark("rule")


def single_plan(rows, device, flash):
    """Use CPU lengths before V1 expands splits to GPU token types."""
    cu_q, cu_k, kv, offsets, starts = [0], [0], [], [], [0]
    max_q = max_k = 0
    for state, total in rows:
        if not 0 < state < total:
            raise ValueError("invalid WeMM-Decision text boundary")
        start = starts[-1]
        starts.append(start + total)
        cu_q.extend((start + state, start + total))
        cu_k.extend((cu_k[-1] + state, cu_k[-1] + state + total))
        indices = np.arange(total, dtype=np.int32)
        offsets.append(indices)
        source = indices + start
        kv.extend((source[:state], source))
        max_q = max(max_q, state, total - state)
        max_k = max(max_k, total)

    # Upload just once. The int64 FlashInfer offsets come first so the
    # remaining int32 FlashAttention indices never need alignment padding.
    size = 2 * len(starts) + len(cu_q) + len(cu_k) + cu_k[-1] + starts[-1]
    host = torch.empty(
        size, device="cpu", dtype=torch.int32, pin_memory=device.type == "cuda"
    )
    head = 2 * len(starts)
    host[:head].view(torch.long).numpy()[:] = starts
    np.concatenate([cu_q, cu_k, *kv, *offsets], out=host[head:].numpy())
    packed = host.to(device, non_blocking=True)
    q, k, indices, offset = packed[head:].split(
        [len(cu_q), len(cu_k), cu_k[-1], starts[-1]]
    )
    return (
        _FlashBatch(flash, q, k, indices, max_q, max_k, starts[-1]),
        SingleBatch(offset, packed[:head].view(torch.long)),
    )


@contextmanager
def single_batch(context, rows, device, flash):
    attention, gdn = single_plan(rows, device, flash)
    extra = context.additional_kwargs
    previous = {key: extra[key] for key in (_SPANS_KEY, _GDN_KEY) if key in extra}
    extra[_SPANS_KEY] = attention
    extra[_GDN_KEY] = gdn
    try:
        yield gdn
    finally:
        extra.pop(_SPANS_KEY, None)
        extra.pop(_GDN_KEY, None)
        extra.update(previous)

"""WeMM-Decision prefix-bidirectional attention for packed vLLM prefill."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.nn.functional import scaled_dot_product_attention

_Spans = tuple[tuple[int, int, int], ...]
_SPANS_KEY = "vllm_jev.d3_prefix_spans"


def batch_spans(query_start_loc: torch.Tensor, token_type_ids: torch.Tensor) -> _Spans:
    """Decode V1's packed 0 (state), 1 (question) segments once per forward."""
    # Keep just one device-to-host synchronization per batch on CUDA.
    if token_type_ids.is_cuda:
        packed = torch.cat((query_start_loc, token_type_ids)).cpu()
        query_start_loc, token_type_ids = packed.split(
            (query_start_loc.numel(), token_type_ids.numel())
        )
    starts = query_start_loc.tolist()
    types = token_type_ids.tolist()
    if not starts or starts[0] != 0 or starts[-1] != len(types):
        raise ValueError("d3 prefix boundaries do not cover the packed batch")
    spans = []
    for start, end in zip(starts, starts[1:]):
        # vLLM pads query_start_loc with the final offset for empty slots.
        if start == end == len(types):
            continue
        row = types[start:end]
        # Plain pooling requests in a mixed batch have all-zero token types.
        split = row.index(1) if 1 in row else len(row)
        if split == 0 or row != [0] * split + [1] * (len(row) - split):
            raise ValueError("invalid d3 prefix token types")
        spans.append((start, start + split, end))
    return tuple(spans)


@dataclass
class _FlashBatch:
    flash: Callable
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    kv_rows: torch.Tensor
    max_q: int
    max_k: int
    tokens: int

    def forward(self, query, key, value, output):
        self.flash(
            q=query[: self.tokens],
            k=key.index_select(0, self.kv_rows),
            v=value.index_select(0, self.kv_rows),
            cu_seqlens_q=self.cu_q,
            cu_seqlens_k=self.cu_k,
            max_seqlen_q=self.max_q,
            max_seqlen_k=self.max_k,
            causal=False,
            out=output[: self.tokens],
        )
        output[self.tokens :].zero_()
        return output


def _flash_batch(spans: _Spans, device: torch.device, flash: Callable) -> _FlashBatch:
    """One varlen call per layer. Keep Q in place and duplicate only state K/V.

    [S1,Q1,S2,Q2] queries attend to [S1 | S1,Q1 | S2 | S2,Q2] keys/values.
    Separate offsets isolate both the requests and their two visibility regions.
    """
    cu_q, cu_k, rows = [0], [0], []
    max_q = max_k = 0
    for start, split, end in spans:
        for left, right in ((start, split), (split, end)):
            if left == right:  # Plain pooling row.
                continue
            cu_q.append(right)
            rows.extend(range(start, right))
            cu_k.append(len(rows))
            max_q = max(max_q, right - left)
            max_k = max(max_k, right - start)
    # Upload all offsets and indices together and reuse them across layers.
    packed = torch.tensor(
        cu_q + cu_k + rows,
        dtype=torch.int32,
        device="cpu",
        pin_memory=device.type == "cuda",
    ).to(device, non_blocking=True)
    q, k, indices = packed.split((len(cu_q), len(cu_k), len(rows)))
    return _FlashBatch(flash, q, k, indices, max_q, max_k, cu_q[-1])


@contextmanager
def prefix_batch(context, query_start_loc, token_type_ids, flash=None):
    """Set the split once outside the compiled Qwen3.5 language model."""
    extra = context.additional_kwargs
    previous = extra.get(_SPANS_KEY)
    spans = batch_spans(query_start_loc, token_type_ids)
    extra[_SPANS_KEY] = (
        _flash_batch(spans, token_type_ids.device, flash)
        if flash is not None and spans
        else spans
    )
    try:
        yield
    finally:
        if previous is None:
            extra.pop(_SPANS_KEY)
        else:
            extra[_SPANS_KEY] = previous


def prefix_attention(
    original, layer, query, key, value, kv_cache, attn_metadata, output, **kwargs
):
    """Backend of vLLM's unified_attention_with_output, with [T, H, D] tensors.

    Dynamo traces the native opaque op. Only its runtime implementation reads
    the current batch, including on the first real request after profiling.
    """
    from vllm.forward_context import get_forward_context

    spans = get_forward_context().additional_kwargs.get(_SPANS_KEY)
    if spans is None:
        return original(
            layer, query, key, value, kv_cache, attn_metadata, output=output, **kwargs
        )
    if (
        kwargs.get("output_scale") is not None
        or kwargs.get("output_block_scale") is not None
    ):
        raise NotImplementedError(
            "d3 prefix_bidir does not support quantized attention output"
        )

    if isinstance(spans, _FlashBatch):
        return spans.forward(query, key, value, output)

    q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (query, key, value))
    for start, split, end in spans:
        # State sees state. Question sees the entire row, including future
        # question tokens. Two rectangular calls avoid a dense 16K x 16K mask.
        for left, right in ((start, split), (split, end)):
            if left == right:
                continue
            result = scaled_dot_product_attention(
                q[:, :, left:right],
                k[:, :, start:right],
                v[:, :, start:right],
                enable_gqa=q.size(1) != k.size(1),
            )
            output[left:right].copy_(result[0].transpose(0, 1))
    # Piecewise CUDA Graphs can pad the token dimension to a capture size.
    output[spans[-1][2] if spans else 0 :].zero_()
    return output

"""WeMM-Decision prefix-bidirectional attention for packed vLLM prefill."""

from contextlib import contextmanager

import torch
from torch.nn.functional import scaled_dot_product_attention

_Spans = tuple[tuple[int, int, int], ...]
_SPANS_KEY = "vllm_jev.d3_prefix_spans"


def batch_spans(query_start_loc: torch.Tensor, token_type_ids: torch.Tensor) -> _Spans:
    """Decode V1's packed 0 (state), 1 (question) segments once per forward."""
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


@contextmanager
def prefix_batch(context, query_start_loc, token_type_ids):
    """Set the split once outside the compiled Qwen3.5 language model."""
    extra = context.additional_kwargs
    previous = extra.get(_SPANS_KEY)
    extra[_SPANS_KEY] = batch_spans(query_start_loc, token_type_ids)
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

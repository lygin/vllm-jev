"""WeMM-Decision prefix-bidirectional attention for packed vLLM prefill."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn.functional import scaled_dot_product_attention

_Spans = tuple[tuple[int, int, int], ...]
_spans: ContextVar[_Spans | None] = ContextVar("d3_prefix_spans", default=None)


def batch_spans(query_start_loc: torch.Tensor, token_type_ids: torch.Tensor) -> _Spans:
    """Decode V1's packed 0 (state), 1 (question) segments once per forward."""
    starts = query_start_loc.tolist()
    types = token_type_ids.tolist()
    if not starts or starts[0] != 0 or starts[-1] != len(types):
        raise ValueError("d3 prefix boundaries do not cover the packed batch")
    spans = []
    for start, end in zip(starts, starts[1:]):
        row = types[start:end]
        # Plain pooling requests in a mixed batch have all-zero token types.
        split = row.index(1) if 1 in row else len(row)
        if split == 0 or row != [0] * split + [1] * (len(row) - split):
            raise ValueError("invalid d3 prefix token types")
        spans.append((start, start + split, end))
    return tuple(spans)


@contextmanager
def prefix_batch(query_start_loc, token_type_ids):
    token = _spans.set(batch_spans(query_start_loc, token_type_ids))
    try:
        yield
    finally:
        _spans.reset(token)


def prefix_attention(original, head_size, query, key, value):
    """Qwen3NextAttention calls this after QK norm and RoPE, before gating."""
    spans = _spans.get()
    if spans is None:
        # vLLM profiles the model with dummy inputs without pooling parameters.
        return original(query, key, value)

    def heads(x):
        return x.reshape(x.shape[0], -1, head_size).transpose(0, 1).unsqueeze(0)

    q, k, v = map(heads, (query, key, value))
    output = torch.zeros_like(query)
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
            output[left:right] = result.transpose(1, 2).reshape(right - left, -1)
    return output

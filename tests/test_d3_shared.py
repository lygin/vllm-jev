"""Reference checks for state-once prefill without a running vLLM server."""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm_jev.d3_shared import layout, plan, pool, shared_batch

ROWS = [(2, 1, 3), (3,), (4, 2), (1, 2, 1)]
# Packed row indices for each independently evaluated prompt.
PROMPTS = [
    [0, 1, 2],
    [0, 1, 3, 4, 5],
    [6, 7, 8],
    [9, 10, 11, 12, 13, 14],
    [15, 16, 17],
    [15, 18],
]
SPLITS = [2, 2, 3, 4, 1, 1]


def test_mixed_pooling():
    params = [
        SimpleNamespace(
            extra_kwargs={"compressed_token_type_ids": 2, "jev_d3_branches": [1, 3]}
        ),
        SimpleNamespace(extra_kwargs=None),
        SimpleNamespace(extra_kwargs={"compressed_token_type_ids": 4}),
        SimpleNamespace(
            extra_kwargs={"compressed_token_type_ids": 1, "jev_d3_branches": [2, 1]}
        ),
    ]
    lengths = [6, 3, 6, 4]
    assert layout(params, lengths) == ROWS
    assert layout(params[1:3], lengths[1:3]) is None
    with pytest.raises(ValueError):
        layout(params, [6, 3, 6, 3])
    metadata = SimpleNamespace(pooling_params=params, prompt_lens=torch.tensor(lengths))
    x = torch.arange(19 * 3).view(19, 3)

    def original(hidden_states, pooling_metadata):
        return hidden_states[[5, 8, 14, 18]]

    result = pool(original, x, metadata)
    for output, ids in zip(result, ([2, 5], 8, 14, [17, 18])):
        torch.testing.assert_close(output, x[ids])


def test_visibility_positions_history_and_recurrence():
    attention, gdn, pos = plan(ROWS, torch.device("cpu"), None)
    assert pos.tolist() == [
        0,
        1,
        2,
        2,
        3,
        4,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        16,
    ]
    qs = attention.cu_q.tolist()
    ks = attention.cu_k.tolist()
    actual = {}
    for i, (left, right) in enumerate(zip(qs, qs[1:])):
        for index in range(left, right):
            actual[index] = attention.kv_rows[ks[i] : ks[i + 1]].tolist()
    positions = torch.arange(22).repeat(3, 1)
    saved = positions.clone()
    ctx = SimpleNamespace(additional_kwargs={"other": 42})
    with pytest.raises(RuntimeError), shared_batch(ctx, ROWS, positions, None):
        assert torch.equal(positions[:, :19], saved[:, pos])
        raise RuntimeError
    assert torch.equal(positions, saved)
    assert ctx.additional_kwargs == {"other": 42}

    def cumulative(x, *, cu_seqlens, output_final_state, initial_state=None):
        parts = []
        for i, (a, b) in enumerate(zip(cu_seqlens, cu_seqlens[1:])):
            y = x[a:b].cumsum(0)
            parts.append(y if initial_state is None else y + initial_state[i])
        out = torch.cat(parts)
        if output_final_state:
            return out, torch.stack([part[-1] for part in parts])
        return out

    x = torch.arange(1, 20)
    out = torch.full((22,), -1)
    gdn.recurrent(cumulative, (x[gdn.order],), out)
    assert out[19:].tolist() == [0, 0, 0]
    history = gdn.history[gdn.order.argsort()]
    for ids, split in zip(PROMPTS, SPLITS):
        assert torch.equal(out[ids], x[ids].cumsum(0))
        for i, index in enumerate(ids):
            assert actual[index] == (ids[:split] if i < split else ids)
            assert history[index].tolist() == ([-1] * 3 + ids[: i + 1])[-4:]


@pytest.mark.skipif(
    not torch.cuda.is_available() and not os.getenv("TRITON_INTERPRET"),
    reason="requires CUDA or Triton interpreter",
)
def test_branch_conv():
    from vllm_jev.d3_conv import causal_conv

    device = torch.device("cpu" if os.getenv("TRITON_INTERPRET") else "cuda")
    _, batch, _ = plan(ROWS, device, None)
    x = torch.randn(19, 320, device=device)[:, :259]
    w = torch.randn(259, 1, 4, device=device)
    out = causal_conv(x, w, batch.history)[batch.order.argsort()]
    for ids in PROMPTS:
        expected = torch.nn.functional.conv1d(
            x[ids].T.unsqueeze(0), w, padding=3, groups=259
        )
        torch.testing.assert_close(
            out[ids],
            torch.nn.functional.silu(expected[0, :, : len(ids)].T),
            atol=2e-6,
            rtol=2e-5,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlashInfer")
@torch.inference_mode()
@pytest.mark.parametrize("heads", [32, 48])
def test_gdn_state_fork(heads):
    capability = torch.cuda.get_device_capability()
    if capability == (12, 0):
        from vllm_jev.d3_sm120 import sm120_rule

        rule = sm120_rule()
    elif capability[0] == 9:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule as rule
    else:
        pytest.skip("requires Hopper or SM120")

    device = torch.device("cuda")
    _, batch, _ = plan([(71, 82, 46), (1000, 100, 100)], device, None)
    generator = torch.Generator(device=device).manual_seed(9908)
    total = 1399

    def rand(*dims):
        return torch.randn(*dims, device=device, generator=generator)

    q, k = [
        torch.nn.functional.normalize(rand(total, 16, 128), dim=-1).bfloat16()
        for _ in range(2)
    ]
    v = rand(total, heads, 128).bfloat16()
    args = (
        q,
        k,
        v,
        torch.sigmoid(rand(total, heads) + 3),
        torch.sigmoid(rand(total, heads)),
    )
    out = torch.empty_like(v)
    batch.recurrent(rule, tuple(x.index_select(0, batch.order) for x in args), out)
    for start, state, left, end in (
        (0, 71, 71, 153),
        (0, 71, 153, 199),
        (199, 1000, 1199, 1299),
        (199, 1000, 1299, 1399),
    ):
        ids = torch.cat(
            [
                torch.arange(start, start + state, device=device),
                torch.arange(left, end, device=device),
            ]
        )
        result = rule(
            *(x.index_select(0, ids) for x in args),
            cu_seqlens=torch.tensor([0, len(ids)], device=device),
        )
        torch.testing.assert_close(
            out[ids].float(), result.float(), atol=0.002, rtol=0.02
        )


def test_cuda_plan_upload(monkeypatch):
    """Exercise both CUDA uploads, even on CPU-only test hosts."""
    rows = [(71, 82, 46), (1000, 100, 100)]
    reference = plan(rows, torch.device("cpu"), None)
    uploads = []
    empty = torch.empty
    to = torch.Tensor.to
    cuda = torch.device("cuda")
    available = torch.cuda.is_available()

    def allocate(*args, **kwargs):
        if kwargs.get("pin_memory"):
            assert kwargs["device"] == "cpu"
            kwargs["pin_memory"] = available
            tensor = empty(*args, **kwargs)
            uploads.append(tensor)
            return tensor
        return empty(*args, **kwargs)

    def transfer(tensor, *args, **kwargs):
        if args and args[0] == cuda:
            assert tensor is uploads[-1] and kwargs["non_blocking"]
            if not available:
                return tensor
            assert tensor.is_pinned()
        return to(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", allocate)
        patch.setattr(torch.Tensor, "to", transfer)
        actual = plan(rows, cuda, None)
    assert [t.dtype for t in uploads] == [torch.int32, torch.int64]
    for got, expected in zip(actual[:2], reference[:2]):
        for name, value in vars(expected).items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(getattr(got, name).cpu(), value)
    torch.testing.assert_close(actual[2].cpu(), reference[2])

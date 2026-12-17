"""Decision single text prefill, including ragged and padded batches."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_jev.d3_prefix import _SPANS_KEY, _flash_batch
from vllm_jev.d3_shared import _GDN_KEY
from vllm_jev.d3_single import single_batch, single_plan

ROWS = [(1, 2), (6, 11), (4, 7)]


def test_single_plan():
    device = torch.device("cpu")
    previous = object()
    ctx = SimpleNamespace(additional_kwargs={_SPANS_KEY: previous, "other": 1})
    with pytest.raises(RuntimeError), single_batch(ctx, ROWS, device, None):
        actual = ctx.additional_kwargs[_SPANS_KEY]
        ref = _flash_batch(((0, 1, 2), (2, 8, 13), (13, 17, 20)), device, None)
        for field in ("cu_q", "cu_k", "kv_rows"):
            torch.testing.assert_close(getattr(actual, field), getattr(ref, field))
        assert (actual.max_q, actual.max_k, actual.tokens) == (6, 11, 20)
        batch = ctx.additional_kwargs[_GDN_KEY]
        assert batch.cu_seqlens.tolist() == [0, 2, 13, 20]
        assert batch.cu_seqlens.dtype == torch.long
        assert batch.offsets.tolist() == [*range(2), *range(11), *range(7)]
        raise RuntimeError
    assert ctx.additional_kwargs == {_SPANS_KEY: previous, "other": 1}
    with pytest.raises(ValueError):
        single_plan([(11, 11)], device, None)


@pytest.mark.skipif(
    not torch.cuda.is_available() and not os.getenv("TRITON_INTERPRET"),
    reason="requires CUDA or Triton interpreter",
)
@torch.inference_mode()
@pytest.mark.parametrize("heads", [32, 48])
def test_fused_prep_and_stateless_output(heads, monkeypatch):
    sm120 = heads == 48
    device = torch.device("cpu" if os.getenv("TRITON_INTERPRET") else "cuda")
    _, batch = single_plan(ROWS, device, None)
    generator = torch.Generator(device=device).manual_seed(9908)

    def rand(*dims):
        return torch.randn(*dims, device=device, generator=generator)

    width = (32 + heads) * 128
    x = rand(24, width + heads * 128).bfloat16()[:, :width]
    w = rand(width, 1, 4).bfloat16()
    b, a = rand(24, 2 * heads).bfloat16().chunk(2, dim=1)
    log_decay = rand(heads)
    bias = rand(heads).bfloat16()
    layer = SimpleNamespace(
        num_k_heads=16,
        num_v_heads=heads,
        A_log=log_decay,
        dt_bias=bias,
        conv1d=SimpleNamespace(weight=w),
    )
    out = rand(24, heads, 128).bfloat16()
    assert batch.supports(layer, x, b, a, out, sm120=sm120)
    assert not batch.supports(layer, x, b, a, out[:15], sm120=sm120)
    assert not batch.supports(layer, x[:, ::2], b, a, out, sm120=sm120)

    def round_bf16(t):
        # Triton interpreter casts BF16 by dropping the low 16 bits.
        if device.type == "cpu":
            t = (t.contiguous().view(torch.int32) & -65536).view(torch.float32)
        return t.bfloat16()

    conv = []
    for row in x[:20].float().split([2, 11, 7]):
        y = F.conv1d(row.T[None], w.float(), padding=3, groups=width)
        conv.append(round_bf16(F.silu(y[0, :, : len(row)].T)))
    q, k, v = torch.cat(conv).view(20, 32 + heads, 128).split([16, 16, heads], dim=1)

    def norm(t):
        return round_bf16(
            t.float() * torch.rsqrt(t.float().square().sum(-1, keepdim=True) + 1.0e-6)
        )

    expected = (
        norm(q),
        norm(k),
        v,
        torch.exp(-log_decay.exp() * F.softplus(a[:20].float() + bias.float())),
        b[:20].float().sigmoid(),
    )

    def rule(*inputs, cu_seqlens, initial_state, output_final_state, output):
        assert initial_state is None and not output_final_state
        assert cu_seqlens.tolist() == [0, 2, 13, 20]
        for actual, ref in zip(inputs, expected, strict=True):
            torch.testing.assert_close(
                actual,
                ref,
                atol=2e-5,
                rtol=0.01 if ref.dtype == torch.bfloat16 else 2e-5,
            )
        output.fill_(42)

    if sm120:
        from vllm_jev import d3_worker

        ctx = SimpleNamespace(additional_kwargs={})
        monkeypatch.setattr(d3_worker, "get_forward_context", lambda: ctx)

        def native(**kwargs):
            return "native"

        def run():
            return d3_worker._core(layer, native, x, b, a, out, sm120_rule=rule)

        assert run() == "native"  # vLLM dummy run
        ctx.additional_kwargs[d3_worker._GDN_KEY] = batch
        assert run() is None
    else:
        batch.forward(layer, x, b, a, out, rule)
    assert (out[:20] == 42).all() and (out[20:] == 0).all()


def test_hopper_pro_shape_falls_back_to_stock_gdn():
    from vllm_jev.d3_single import SingleBatch

    batch = SingleBatch(torch.tensor([0, 1, 2]), torch.tensor([0, 3]))

    def shapes(width, heads):
        layer = SimpleNamespace(
            conv1d=SimpleNamespace(weight=torch.zeros(width, 1, 4)),
            A_log=torch.zeros(heads),
            dt_bias=torch.zeros(heads),
        )
        x = torch.zeros(3, width, dtype=torch.bfloat16)
        gates = torch.zeros(3, heads, dtype=torch.bfloat16)
        out = torch.zeros(3, heads, 128, dtype=torch.bfloat16)
        return layer, x, gates, out

    # Lite: 16 key heads and 32 value heads, so the fused kernel applies.
    layer, x, gates, out = shapes(8192, 32)
    assert batch.supports(layer, x, gates, gates, out)
    # Pro: 16 key heads and 48 value heads. Do not run the 4B-only kernel;
    # _core falls back to vLLM's original GDN implementation instead.
    layer, x, gates, out = shapes(10240, 48)
    assert not batch.supports(layer, x, gates, gates, out)


def test_worker_routing():
    pytest.importorskip("vllm.v1.worker.gpu_worker")
    from vllm_jev.d3 import _pooling_params
    from vllm_jev.d3_worker import _model_kwargs

    params = [_pooling_params(2, single=True), _pooling_params(3, single=True)]
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2, get_pooling_params=lambda: params),
        optimistic_seq_lens_cpu=torch.tensor([6, 8, 0]),
    )

    def default():
        return {"original": True}

    assert _model_kwargs(runner, default) == {"d3_single_rows": [(2, 6), (3, 8)]}
    params[1] = _pooling_params(3)
    assert _model_kwargs(runner, default) == default()
    params[1] = _pooling_params(3, [2, 3])
    assert _model_kwargs(runner, default) == {"d3_layout": [(2, 4), (3, 2, 3)]}
    params.clear()
    assert _model_kwargs(runner, default) == default()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlashInfer")
@torch.inference_mode()
@pytest.mark.parametrize("heads", [32, 48])
def test_single_matches_separate_gdn(heads):
    capability = torch.cuda.get_device_capability()
    if capability == (12, 0):
        from vllm_jev.d3_sm120 import sm120_rule

        rule = sm120_rule()
    elif capability[0] == 9 and heads == 32:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule as rule
    else:
        pytest.skip("requires SM120 or Hopper Lite")
    from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep

    device = torch.device("cuda")
    rows = [(71, 153), (1000, 1100)]
    _, batch = single_plan(rows, device, None)
    size = sum(total for _, total in rows)
    gen = torch.Generator(device=device).manual_seed(9908)

    def rand(*dims):
        return torch.randn(*dims, generator=gen, device=device)

    width = (32 + heads) * 128
    x = rand(size, width + heads * 128).bfloat16()[:, :width]
    w = rand(width, 1, 4).bfloat16()
    b, a = rand(size, 2 * heads).bfloat16().chunk(2, dim=1)
    layer = SimpleNamespace(
        A_log=rand(heads),
        dt_bias=rand(heads).bfloat16(),
        conv1d=SimpleNamespace(weight=w),
    )
    output = x.new_zeros((size + 3, heads, 128))
    batch.forward(layer, x, b, a, output, rule)

    start = 0
    for _, length in rows:
        end = start + length
        y = F.conv1d(x[start:end].T[None].float(), w.float(), padding=3, groups=width)
        conv = F.silu(y[0, :, :length].T.contiguous()).bfloat16()
        args = fused_post_conv_prep(
            conv,
            a[start:end],
            b[start:end],
            layer.A_log,
            layer.dt_bias,
            16,
            128,
            128,
            apply_l2norm=True,
            output_g_exp=True,
        )
        ref = rule(*args, cu_seqlens=torch.tensor([0, length], device=device))
        torch.testing.assert_close(
            output[start:end].float(), ref.float(), atol=0.002, rtol=0.02
        )
        start = end
    assert not output[size:].any()

"""MLU fork semantics on CPU and optional checks on the Cambricon image."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

from vllm_jev import d3
from vllm_jev.d3_mlu_shared import MLUBatch, _chunks, flash_attention
from vllm_jev.d3_shared import _GDN_KEY, plan


def test_runner_dispatch(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm_mlu.v1.worker.gpu_worker", NS(MLUWorker=object)
    )
    spec = importlib.util.spec_from_file_location(
        "vllm_jev._test_mlu_worker", Path(d3.__file__).with_name("d3_mlu_worker.py")
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    params = [NS(extra_kwargs=None), NS(extra_kwargs={"compressed_token_type_ids": 3})]
    runner = NS(
        input_batch=NS(get_pooling_params=lambda: params, num_reqs=2),
        optimistic_seq_lens_cpu=torch.tensor([8, 6, 0]),
    )

    def original(**kwargs):
        return kwargs

    assert worker._model_kwargs(runner, original) == {"num_reqs": None}
    params[1].extra_kwargs["jev_d3_branches"] = [1, 2]
    assert worker._model_kwargs(runner, original, 0) == {"num_reqs": 0}
    assert worker._model_kwargs(runner, original) == {"d3_layout": [(8,), (3, 1, 2)]}
    context = NS(additional_kwargs={})
    monkeypatch.setattr(worker, "get_forward_context", lambda: context)
    assert worker._core(0, original, 1, 2, 3, 4)["core_attn_out"] == 4
    context.additional_kwargs[_GDN_KEY] = NS(forward=lambda *args: args)
    assert worker._core(0, original, 1, 2, 3, 4) == (0, 1, 2, 3, 4)


def _conv(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    cache_indices,
    has_initial_state,
    activation,
):
    assert activation == "silu" and bias is None
    cu, slots, flags = query_start_loc, cache_indices, has_initial_state
    assert slots.dtype == cu.dtype == flags.dtype == torch.int32
    assert slots.tolist() == list(range(1, len(cu)))
    assert weight.shape == (len(x), 4)
    assert conv_states.shape == (len(cu), len(x), 3)
    states = conv_states.transpose(1, 2)
    parts = []
    for i, (lo, hi) in enumerate(zip(cu, cu[1:])):
        slot = slots[i]
        initial = states[slot] if flags[i] else torch.zeros_like(states[slot])
        seq = torch.cat([initial, x.T[lo:hi]])
        parts.append((seq.unfold(0, 4, 1) * weight).sum(-1))
        states[slot] = seq[-3:]
    return F.silu(torch.cat(parts)).T


_BAD_PARAM = (
    "CNNL error: CNNL_STATUS_BAD_PARAM (API: cnnlCausalConvolutionForward(...))"
)


@pytest.mark.parametrize("fail_at", [1, 2])
def test_bad_param_recomputes_both_segments(monkeypatch, fail_at):
    # Include a very short State and cross a tensor fallback block boundary.
    rows = [(1, 3, 2), (1015, 4, 2), (4,)]
    _, gdn, pos = plan(rows, torch.device("cpu"), None)
    batch = MLUBatch(gdn, gdn.cu_state.tolist(), gdn.cu_suffix.tolist())
    calls = []

    def reject(**kw):
        calls.append(kw["has_initial_state"].tolist())
        if len(calls) == fail_at:
            kw["conv_states"].fill_(float("nan"))
            raise RuntimeError(_BAD_PARAM)
        return _conv(**kw)

    backend = NS(causal_conv1d_fn=reject)
    monkeypatch.setitem(sys.modules, "vllm_mlu", NS(_mlu_ops=backend))
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.randn(len(pos) + 2, 24, dtype=dtype)[:, ::2]
        w = torch.randn(12, 1, 4, dtype=dtype)
        actual = batch._convolve(x, w)
        assert calls == [[0, 0, 0], [1, 1, 1, 1]][:fail_at]
        # Reference uses the full, unshared prompt for every branch.
        offset = 0
        expected = torch.empty_like(x[: len(pos)])
        for state, *branches in rows:
            prefix = list(range(offset, offset + state))
            offset += state
            for size in branches or [0]:
                ids = prefix + list(range(offset, offset + size))
                offset += size
                data = x[ids].T.float()
                y = F.conv1d(F.pad(data, (3, 0)), w.float(), groups=12)
                expected[ids] = F.silu(y.T).to(dtype)
        torch.testing.assert_close(actual, expected[gdn.order])


@pytest.mark.parametrize(
    "message", ["out of memory", "CNNL_STATUS_BAD_PARAM (API: cnnlOther)"]
)
def test_convolution_propagates_unrelated_errors(monkeypatch, message):
    _, gdn, _ = plan([(2, 1, 2)], torch.device("cpu"), None)
    batch = MLUBatch(gdn, [0, 2], [0, 1, 3])

    def fail(*args):
        raise RuntimeError(message)

    monkeypatch.setattr(batch, "_native_conv", fail)
    with pytest.raises(RuntimeError) as exc:
        batch._convolve(None, None)
    assert str(exc.value) == message
    assert batch._fallback_history is None


def _prep(conv_output, a, b, **kw):
    assert kw["apply_l2norm"] and not kw["output_g_exp"]
    q, k, v = conv_output.view(len(a), 1, -1).chunk(3, -1)
    return (
        F.normalize(q, dim=-1),
        F.normalize(k, dim=-1),
        v,
        -F.softplus(a),
        b.sigmoid(),
    )


def _rule(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    state_v_first,
    cu_seqlens,
    total_chunk_num,
):
    assert state_v_first and cu_seqlens.dtype == torch.int32
    assert total_chunk_num == _chunks(cu_seqlens.tolist())
    out = torch.empty_like(v)
    final = []
    for i, (lo, hi) in enumerate(zip(cu_seqlens, cu_seqlens[1:])):
        s = torch.zeros(1, 4, 4) if initial_state is None else initial_state[i]
        for t in range(lo, hi):
            s = s * g[0, t].exp()[:, None, None]
            delta = (v[0, t] - (s * k[0, t, None, :]).sum(-1)) * beta[0, t, :, None]
            s = s + delta[..., None] * k[0, t, :, None, :]
            out[0, t] = scale * (s * q[0, t, :, None, :]).sum(-1)
        final.append(s)
    return out, torch.stack(final) if output_final_state else None


def _flash(q, k, v, out, cu_seq_lens_q, cu_seq_lens_kv, **kw):
    assert not kw["is_causal"]
    for i, (a, b) in enumerate(zip(cu_seq_lens_q, cu_seq_lens_q[1:])):
        c, d = cu_seq_lens_kv[i : i + 2]
        out[a:b] = _attention(q[a:b], k[c:d], v[c:d])


def _attention(q, k, v):
    return F.scaled_dot_product_attention(
        *(x.transpose(0, 1).float() for x in (q, k, v)), enable_gqa=True
    ).transpose(0, 1)


@pytest.mark.parametrize("heads", [0, 32, 48], ids=["cpu", "mlu32", "mlu48"])
def test_fork_matches_separate_prompts(monkeypatch, heads):
    if heads:
        pytest.importorskip("torch_mlu")
        if not torch.mlu.is_available():
            pytest.skip("requires a Cambricon MLU")
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        import torch_mlu_ops as ops
        from vllm.third_party.flash_linear_attention.ops import (
            fused_post_conv_prep as prep,
        )

        device = torch.device("mlu")
        h, d, n = 16, 128, heads
        dtype = torch.bfloat16
        tol = dict(atol=0.025, rtol=0.04)
    else:
        ops = NS(chunk_gated_delta_rule_fwd=_rule)
        prep = _prep
        monkeypatch.setitem(sys.modules, "torch_mlu_ops", ops)
        monkeypatch.setitem(
            sys.modules,
            "vllm.third_party.flash_linear_attention.ops",
            NS(fused_post_conv_prep=prep),
        )
        monkeypatch.setitem(
            sys.modules,
            "vllm_mlu",
            NS(_mlu_ops=NS(flash_attention=_flash, causal_conv1d_fn=_conv)),
        )
        device = torch.device("cpu")
        h, d, n = 1, 4, 1
        dtype = torch.float32
        tol = {}
    rows = [(2, 1, 3), (3,), (4, 2), (1, 2, 1), (65, 64, 3)]
    att, batch, pos = plan(rows, device, flash_attention)
    if not heads:
        batch = MLUBatch(batch, batch.cu_state.tolist(), batch.cu_suffix.tolist())
    assert batch.chunks == (6, 6)
    T = len(pos) + 2
    gen = torch.Generator().manual_seed(123)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    channels = (2 * h + n) * d
    w = rand(channels, 1, 4) * 0.3
    params = dict(
        A_log=torch.zeros(n, device=device),
        dt_bias=rand(n),
        num_k_heads=h,
        head_k_dim=d,
        head_v_dim=d,
    )
    layer = NS(conv1d=NS(weight=w), **params)
    x, a, b = rand(T, channels), rand(T, n), rand(T, n)
    output = rand(T, n, d)
    batch.forward(layer, x, b, a, output)
    assert batch._fallback_history is None
    q = rand(T, 16, 256) if heads else rand(T, 2, 4)
    k, v = (rand(T, q.size(1) // 2, q.size(2)) for _ in range(2))
    full = att.forward(q, k, v, torch.empty_like(q)).cpu().float()
    output = output.cpu().float()
    assert not output[-2:].any() and not full[-2:].any()
    offset = 0
    for state, *branches in rows:
        prefix = list(range(offset, offset + state))
        offset += state
        for size in branches or [0]:
            ids = prefix + list(range(offset, offset + size))
            offset += size
            # Independent full prompt, no shared convolution cache or recurrent state.
            idx = torch.tensor(ids, device=device)
            data = x.index_select(0, idx).cpu().float().T
            conv = F.conv1d(F.pad(data, (3, 0)), w.cpu().float(), groups=channels)
            args = prep(
                conv_output=F.silu(conv.T).contiguous().to(x),
                a=a.index_select(0, idx),
                b=b.index_select(0, idx),
                apply_l2norm=True,
                output_g_exp=False,
                **params,
            )
            ref, _ = ops.chunk_gated_delta_rule_fwd(
                **dict(
                    zip(("q", "k", "v", "g", "beta"), (u.unsqueeze(0) for u in args))
                ),
                scale=d**-0.5,
                initial_state=None,
                output_final_state=False,
                state_v_first=True,
                cu_seqlens=torch.tensor(
                    [0, len(ids)], device=device, dtype=torch.int32
                ),
                total_chunk_num=(len(ids) + 63) // 64,
            )
            torch.testing.assert_close(output[ids], ref[0].cpu().float(), **tol)
            for query, keys in [(prefix, prefix), (ids[state:], ids)]:
                if query:
                    expected = _attention(q.cpu()[query], k.cpu()[keys], v.cpu()[keys])
                    torch.testing.assert_close(full[query], expected, **tol)

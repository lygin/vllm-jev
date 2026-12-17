"""WeMM-Decision-Lite attention, including vLLM's compiled prefill path."""

import sys
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from vllm_jev.d3_prefix import batch_spans, prefix_batch


@pytest.mark.parametrize("types", [[0, 1], [1, 1, 1], [0, 1, 0]])
def test_invalid_segments_fail(types):
    with pytest.raises(ValueError, match="d3 prefix"):
        batch_spans(torch.tensor([0, 3]), torch.tensor(types))


def test_prefix_batch_cleans_up_after_error():
    context = SimpleNamespace(additional_kwargs={"other": 123})
    with pytest.raises(RuntimeError, match="failed"):
        with prefix_batch(context, torch.tensor([0, 2]), torch.tensor([0, 1])):
            raise RuntimeError("failed")
    assert context.additional_kwargs == {"other": 123}


def test_d3_backbone_follows_active_platform(monkeypatch):
    from vllm_jev import model

    # Installing the MLU package alone must not affect CUDA or Kunlun.
    vendor = object()
    monkeypatch.setitem(
        sys.modules,
        "vllm_mlu.model_executor.models.qwen3_5",
        SimpleNamespace(MLUQwen3_5ForConditionalGeneration=vendor),
    )
    platform = SimpleNamespace(device_type="cuda")
    monkeypatch.setattr(model, "current_platform", platform)
    assert model._d3_backbone() is model._d3_qwen35.Qwen3_5ForConditionalGeneration
    platform.device_type = "mlu"
    assert model._d3_backbone() is vendor


def _attention():
    """Run the real vLLM op and FakeTensor kernel without loading CUDA weights."""
    from vllm.model_executor.layers.attention.attention import Attention

    def profile(*args, output, **kwargs):
        return output.fill_(-1)

    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "layers.3.self_attn.attn"
    layer.query_quant = None
    layer.num_heads = 4
    layer.num_kv_heads = 2
    layer.head_size = layer.head_size_v = 8
    layer.kv_cache = torch.empty(0)
    layer.use_direct_call = False  # CUDA dispatch, also exercised on CPU.
    layer.attn_backend = SimpleNamespace(forward_includes_kv_cache_update=False)
    layer.kv_sharing_target_layer_name = None
    layer.impl = SimpleNamespace(forward=profile)
    return layer


def _compile_attention(attention, inputs):
    def step(q, k, v):
        return attention(q, k, v)

    # Mirror vLLM's AOT full-graph capture. The eager *backend* still runs
    # Dynamo and fails on unsupported operations in fullgraph mode.
    config = torch._dynamo.config
    with (
        config.patch(enable_aot_compile=True)
        if hasattr(config, "enable_aot_compile")
        else nullcontext()
    ):
        compiled = torch.compile(step, backend="eager", fullgraph=True, dynamic=False)
    if hasattr(compiled, "aot_compile"):
        return compiled.aot_compile((inputs, {}))
    return compiled


def _reference_flash(
    *,
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    causal,
    out,
    fa_version,
):
    """Exercise packing and out= on CPU without loading a CUDA extension."""
    assert not causal and fa_version in (2, 3)
    assert cu_seqlens_q.dtype == cu_seqlens_k.dtype == torch.int32
    qs, ks = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    assert qs[0] == ks[0] == 0 and len(qs) == len(ks)
    assert qs[-1] == len(q) == len(out)
    assert ks[-1] == len(k) == len(v)
    assert max_seqlen_q == max(b - a for a, b in zip(qs, qs[1:]))
    assert max_seqlen_k == max(b - a for a, b in zip(ks, ks[1:]))
    for i in range(len(qs) - 1):
        a, b = qs[i : i + 2]
        c, d = ks[i : i + 2]
        assert a < b and c < d
        result = torch.nn.functional.scaled_dot_product_attention(
            *(x.transpose(0, 1) for x in (q[a:b], k[c:d], v[c:d])),
            enable_gqa=True,
        )
        out[a:b].copy_(result.transpose(0, 1))
    return out


@pytest.mark.parametrize("flash", [None, 2, 3])
@pytest.mark.parametrize("enforce_eager", [False, True])
@torch.inference_mode()
def test_profile_then_packed_requests(monkeypatch, enforce_eager, flash):
    pytest.importorskip("triton")
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_jev import model

    base = model.VllmD3Qwen35ForEmbedding
    cls = model.VllmD3PrefixQwen35ForEmbedding

    calls = []

    def fake_flash(**kwargs):
        assert kwargs["fa_version"] == flash
        calls.append(kwargs["cu_seqlens_q"].tolist())
        return _reference_flash(**kwargs)

    monkeypatch.setitem(
        sys.modules,
        "vllm.vllm_flash_attn",
        SimpleNamespace(flash_attn_varlen_func=fake_flash),
    )
    monkeypatch.setattr(
        model, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setenv("VLLM_JEV_D3_FLASH_ATTN", "1" if flash else "0")

    def init(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.self_attn = torch.nn.Module()
        self.self_attn.attn = _attention()
        self.self_attn.attn.impl.vllm_flash_attn_version = flash or 3

    def forward(self, inputs_embeds, **kwargs):
        assert "token_type_ids" not in kwargs
        return run(*inputs_embeds)

    monkeypatch.setattr(base, "__init__", init)
    monkeypatch.setattr(base, "forward", forward)
    config = SimpleNamespace(
        enforce_eager=enforce_eager, hf_text_config=SimpleNamespace(is_causal=True)
    )
    vllm_config = SimpleNamespace(model_config=config)
    with pytest.raises(ValueError, match="encoder-only"):
        cls(vllm_config=vllm_config)
    from vllm_jev.d3 import D3_WORKER

    if flash == 2:
        vllm_config.parallel_config = SimpleNamespace(worker_cls=D3_WORKER)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (12, 0))
    config.hf_text_config.is_causal = False
    instance = cls(vllm_config=vllm_config)
    assert instance._d3_flash_version == flash
    layer = instance.self_attn.attn
    ctx = ForwardContext(
        no_compile_layers={layer.layer_name: layer}, attn_metadata=None, slot_mapping={}
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator().manual_seed(17)
    inputs = tuple(
        torch.randn(12, heads * 8, generator=gen).to(device) for heads in (4, 2, 2)
    )
    with override_forward_context(ctx):
        run = layer if enforce_eager else _compile_attention(layer, inputs)
        assert (instance(None, None, inputs_embeds=inputs) == -1).all()
        # One captured shape, two different boundaries and one plain pooling
        # row. The last two tokens and last request slot are graph padding.
        ctx.attn_metadata = {
            layer.layer_name: SimpleNamespace(
                query_start_loc=torch.tensor([0, 5, 8, 10, 10], device=device)
            )
        }
        for split in (2, 4):
            types = [0] * split + [1] * (5 - split) + [0, 1, 1, 0, 0]
            actual = instance(
                None,
                None,
                inputs_embeds=inputs,
                token_type_ids=torch.tensor(types, device=device),
            )
            mask = torch.zeros(10, 10, device=device, dtype=torch.bool)
            for start, mid, end in [(0, split, 5), (5, 6, 8), (8, 10, 10)]:
                mask[start:mid, start:mid] = True
                mask[mid:end, start:end] = True
            expected = torch.nn.functional.scaled_dot_product_attention(
                *(x[:10].reshape(10, -1, 8).transpose(0, 1) for x in inputs),
                attn_mask=mask,
                enable_gqa=True,
            )
            torch.testing.assert_close(
                actual[:10], expected.transpose(0, 1).reshape(10, -1)
            )
            assert not actual[10:].any()
        assert (instance(None, None, inputs_embeds=inputs) == -1).all()
        assert calls == ([[0, 2, 5, 6, 8, 10], [0, 4, 5, 6, 8, 10]] if flash else [])
        if flash:
            # Same compiled callable, lengths now come directly from V1.
            rows = [(4, 5), (1, 3), (1, 2)]
            actual = instance(
                None,
                torch.arange(12, device=device),
                inputs_embeds=inputs,
                d3_single_rows=rows,
            )
            ref = instance(
                None,
                None,
                inputs_embeds=inputs,
                token_type_ids=torch.tensor(
                    [0, 0, 0, 0, 1, 0, 1, 1, 0, 1], device=device
                ),
            )
            torch.testing.assert_close(actual, ref)
            assert calls[-2:] == [[0, 4, 5, 6, 8, 9, 10]] * 2


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA FlashAttention"
)
@torch.inference_mode()
def test_flash_prefix_matches_sdpa():
    from vllm.vllm_flash_attn import flash_attn_varlen_func, is_fa_version_supported

    from vllm_jev.d3_prefix import _flash_batch

    version = 2 if torch.cuda.get_device_capability() == (12, 0) else 3
    if not is_fa_version_supported(version):
        pytest.skip(f"requires FlashAttention {version}")
    flash = partial(flash_attn_varlen_func, fa_version=version)
    spans = ((0, 63, 152), (152, 215, 270), (270, 271, 271))
    device = torch.device("cuda")
    plan = _flash_batch(spans, device, flash)
    gen = torch.Generator(device=device).manual_seed(21)
    # Lite's GQA geometry, including strided V from the fused projection.
    for _ in range(2):
        data = torch.randn(
            288, 24, 256, device=device, dtype=torch.bfloat16, generator=gen
        )
        q, k, v = data.split((16, 4, 4), dim=1)
        expected = torch.zeros_like(q)
        for start, mid, end in spans:
            for left, right in ((start, mid), (mid, end)):
                if left == right:
                    continue
                out = torch.nn.functional.scaled_dot_product_attention(
                    *(
                        x.transpose(0, 1).unsqueeze(0)
                        for x in (q[left:right], k[start:right], v[start:right])
                    ),
                    enable_gqa=True,
                )
                expected[left:right] = out[0].transpose(0, 1)
        actual = plan.forward(q, k, v, torch.full_like(q, float("nan")))
        torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.02)
        assert not actual[271:].any()

"""Load-time MLU W8A8 conversion. CPU tests stand in for vendor kernels."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_jev import d3_w8a8


def decoder():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    def linear(name):
        module = nn.Linear(8, 4, dtype=torch.bfloat16)
        module.prefix = name
        module.quant_method = UnquantizedLinearMethod()
        return module

    layers = nn.ModuleList()
    for i in range(2):
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.gate_up_proj = linear("gate_up_proj")
        layer.mlp.down_proj = linear("down_proj")
        if i:
            layer.self_attn = nn.Module()
            layer.self_attn.qkv_proj = linear("qkv_proj")
            layer.self_attn.o_proj = linear("o_proj")
        else:
            layer.linear_attn = nn.Module()
            for name in ("in_proj_ba", "in_proj_qkvz", "out_proj", "conv1d"):
                setattr(layer.linear_attn, name, linear(name))
        layers.append(layer)
    return SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=2,
        config=SimpleNamespace(layer_types=["linear_attention", "full_attention"]),
    )


def test_validation():
    model = SimpleNamespace(
        quantization=None,
        hf_text_config=SimpleNamespace(model_type="qwen3_5_text"),
        dtype=torch.bfloat16,
    )
    config = SimpleNamespace(model_config=model, quant_config=None, lora_config=None)
    d3_w8a8.validate(config)
    model.quantization = "naive"
    with pytest.raises(ValueError, match="unquantized"):
        d3_w8a8.validate(config)
    model.quantization = None
    model.hf_text_config.model_type = "qwen3_5_moe_text"
    with pytest.raises(ValueError, match="dense"):
        d3_w8a8.validate(config)


def test_convert_only_text_projections(monkeypatch):
    from vllm.platforms import current_platform

    model = decoder()
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    calls = []

    def quantize(w, *, quant_type, quant_mode):
        assert quant_type is torch.int8 and quant_mode == "dynamic_per_token"
        assert not torch.is_grad_enabled() and w.is_contiguous()
        calls.append(w.shape)
        scale = w.float().abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
        return (w.float() / scale).round().to(quant_type), scale

    def config(args):
        assert args["input_quant_method"] == "per_token"
        assert args["force_use_weightonly_except_expert"] is True
        return SimpleNamespace(
            get_quant_method=lambda layer, prefix: SimpleNamespace(has_act_scale=False)
        )

    monkeypatch.setitem(
        sys.modules,
        "vllm_mlu",
        SimpleNamespace(_mlu_ops=SimpleNamespace(scaled_quantize=quantize)),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_mlu.model_executor.layers.quantization.naive",
        SimpleNamespace(NaiveQuantConfig=SimpleNamespace(from_config=config)),
    )
    # Check the entire selection before changing the first layer.
    last = model.layers[-1].self_attn.qkv_proj
    last.keep_full_weights = True
    with pytest.raises(ValueError, match="self_attn.qkv_proj"):
        d3_w8a8.convert(model)
    assert not calls
    last.keep_full_weights = False
    before = {name: t.clone() for name, t in model.layers.named_parameters()}
    d3_w8a8.convert(model)
    assert len(calls) == 8
    for name, layer in model.layers.named_modules():
        if not isinstance(layer, nn.Linear):
            continue
        torch.testing.assert_close(layer.bias, before[name + ".bias"])
        w = before[name + ".weight"]
        if name.endswith(("conv1d", "self_attn.o_proj")):
            torch.testing.assert_close(w, layer.weight)
            continue
        assert not hasattr(layer, "weight")
        assert layer.quant_method.compute_dtype == w.dtype
        assert layer.per_channel_scale.shape == (4,)
        assert layer.qweight.dtype == torch.int8
        assert (
            not layer.qweight.requires_grad
            and not layer.per_channel_scale.requires_grad
        )
        restored = layer.qweight.float() * layer.per_channel_scale[:, None]
        torch.testing.assert_close(restored, w.float(), atol=0.002, rtol=0)
    with pytest.raises(ValueError, match="gate_up_proj"):
        d3_w8a8.convert(model)

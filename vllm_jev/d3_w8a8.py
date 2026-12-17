"""In-memory conversion of dense Decision text projections to Cambricon Naive."""

import logging
from collections import Counter

import torch

_MLP = ("mlp.gate_up_proj", "mlp.down_proj")
_PROJECTIONS = {
    "full_attention": ("self_attn.qkv_proj",),
    "linear_attention": (
        "linear_attn.in_proj_qkvz",
        "linear_attn.in_proj_ba",
        "linear_attn.out_proj",
    ),
}


def validate(config):
    model = config.model_config
    if model.hf_text_config.model_type != "qwen3_5_text":
        raise ValueError("--mlu-int8 requires a dense Qwen3.5 text decoder")
    if model.quantization or config.quant_config is not None:
        raise ValueError("--mlu-int8 requires unquantized weights")
    if model.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("--mlu-int8 requires BF16 or FP16")
    if config.lora_config is not None:
        raise ValueError("--mlu-int8 does not support LoRA")


def _targets(decoder):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.platforms import current_platform

    for i in range(decoder.start_layer, decoder.end_layer):
        block = decoder.layers[i]
        kind = decoder.config.layer_types[i]
        if kind not in _PROJECTIONS:
            raise ValueError(f"Unsupported D3 layer type {kind!r}")
        for name in _MLP + _PROJECTIONS[kind]:
            layer = block.get_submodule(name)
            weight = getattr(layer, "weight", None)
            if (
                not isinstance(
                    getattr(layer, "quant_method", None), UnquantizedLinearMethod
                )
                or weight is None
                or weight.ndim != 2
                or weight.dtype not in (torch.float16, torch.bfloat16)
                or weight.device.type != current_platform.device_type
                or getattr(layer, "keep_full_weights", False)
            ):
                raise ValueError(
                    f"--mlu-int8 requires a floating, MLU-resident linear at layers.{i}.{name}"
                )
            yield name, layer


@torch.no_grad()
def convert(decoder):
    from vllm_mlu import _mlu_ops
    from vllm_mlu.model_executor.layers.quantization.naive import NaiveQuantConfig

    # The vendor config requires this switch for Naive. It omits the
    # calibration tensor (act_scale). apply() still quantizes each input row.
    config = NaiveQuantConfig.from_config(
        {
            "input_quant_method": "per_token",
            "force_use_weightonly_except_expert": True,
            "weight_precision": "int8",
            "activation_precision": "int8",
        }
    )
    targets = list(_targets(decoder))
    if not targets:
        raise ValueError("--mlu-int8 found no Decision projections")
    counts = Counter()
    for name, layer in targets:
        method = config.get_quant_method(layer, layer.prefix)
        if method is None or method.has_act_scale:
            raise RuntimeError(f"Unsupported MLU Naive method for {layer.prefix}")
        # One [out, in] row per output channel. Release each floating
        # parameter before quantizing the next projection.
        codes, scale = _mlu_ops.scaled_quantize(
            layer.weight.detach().contiguous(),
            quant_type=torch.int8,
            quant_mode="dynamic_per_token",
        )
        if (
            codes.shape != layer.weight.shape
            or codes.dtype != torch.int8
            or scale.numel() != codes.shape[0]
            or scale.dtype != torch.float32
        ):
            raise RuntimeError(f"Invalid MLU W8A8 layout for {layer.prefix}")
        method.compute_dtype = layer.weight.dtype
        layer.qweight = torch.nn.Parameter(codes, requires_grad=False)
        layer.per_channel_scale = torch.nn.Parameter(
            scale.reshape(-1), requires_grad=False
        )
        # Both attributes are needed by the fused MLP to select its INT8
        # path, which passes a prequantized SiLU result to down_proj.
        layer.quant_config = config
        layer.quant_method = method
        del layer.weight
        counts[name] += 1
    logging.getLogger("vllm.vllm_jev.d3").info(
        "D3 MLU W8A8 ready, converted %d projections %s", counts.total(), dict(counts)
    )

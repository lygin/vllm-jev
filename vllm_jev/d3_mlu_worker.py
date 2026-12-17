"""Opt-in whole-prompt multi-question prefill for Cambricon vLLM 0.29."""

import json
import logging
from functools import partial
from pathlib import Path

import torch
from vllm_mlu.v1.worker.gpu_worker import MLUWorker

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context

from .d3 import MANIFEST_FILE, _shared_prefill
from .d3_shared import _GDN_KEY, layout, pool


def _model_kwargs(runner, original, num_reqs=None):
    # This vendor version also calls the hook with num_reqs=0 in dummy runs.
    if num_reqs == 0:
        return original(num_reqs=0)
    batch = runner.input_batch
    params = batch.get_pooling_params()
    if not any("jev_d3_branches" in (p.extra_kwargs or {}) for p in params):
        return original(num_reqs=num_reqs)
    lengths = runner.optimistic_seq_lens_cpu[: batch.num_reqs].tolist()
    return {"d3_layout": layout(params, lengths)}


def _core(layer, original, mixed_qkv, b, a, core_attn_out):
    # Both normal and fused-norm prefill enter this method inside the op.
    batch = get_forward_context().additional_kwargs.get(_GDN_KEY)
    if batch is None:
        return original(mixed_qkv=mixed_qkv, b=b, a=a, core_attn_out=core_attn_out)
    return batch.forward(layer, mixed_qkv, b, a, core_attn_out)


def _install(runner, text):
    model = runner.get_model()
    layers = [m for name, m in model.named_modules() if name.endswith(".linear_attn")]
    if (
        not layers
        or len(layers) != text.layer_types.count("linear_attention")
        or not hasattr(model, "_d3_layer_name")
    ):
        raise ValueError("D3MLUWorker requires a D3 prefix_bidir model with GDN layers")
    for layer in layers:
        if (
            layer.tp_size != 1
            or layer.activation != "silu"
            or layer.conv_kernel_size != 4
            or layer.conv1d.bias is not None
            or layer.head_k_dim != 128
            or layer.head_v_dim != 128
            or layer.num_k_heads != 16
            or layer.num_v_heads not in (32, 48)
            or layer.conv1d.weight.shape != ((32 + layer.num_v_heads) * 128, 1, 4)
        ):
            raise ValueError("Unsupported D3 MLU GDN layout")
    runner._init_model_kwargs = partial(
        _model_kwargs, runner, runner._init_model_kwargs
    )
    model.pooler.forward = partial(pool, model.pooler.forward)
    for layer in layers:
        layer._forward_core = partial(_core, layer, layer._forward_core)
    logging.getLogger("vllm.vllm_jev.d3").info(
        "D3 MLU shared State ready, GDN layers=%d, K/V heads=%d/%d",
        len(layers),
        layers[0].num_k_heads,
        layers[0].num_v_heads,
    )


class D3MLUWorker(MLUWorker):
    def load_model(self, *, load_dummy_weights=False):
        config = self.vllm_config
        mc = config.model_config
        path = Path(mc.model) / MANIFEST_FILE
        if (
            not path.is_file()
            or not _shared_prefill(json.loads(path.read_text()))
            or config.parallel_config.world_size != 1
            or config.use_v2_model_runner
            or config.cache_config.enable_prefix_caching
            or config.scheduler_config.enable_chunked_prefill
            or mc.dtype not in (torch.bfloat16, torch.float16)
            or config.compilation_config.cudagraph_mode.mixed_mode()
            == CUDAGraphMode.FULL
        ):
            raise ValueError(
                "D3MLUWorker requires single-MLU prefix_bidir V1 whole-prompt prefill without full prefill graphs"
            )
        super().load_model(load_dummy_weights=load_dummy_weights)
        _install(self.model_runner, mc.hf_text_config)

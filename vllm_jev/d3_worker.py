"""Opt-in V1 worker for shared-state d3 prefix_bidir prefill on Hopper and SM120."""

import json
import logging
import os
from functools import partial
from pathlib import Path

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.v1.worker.gpu_worker import Worker

from .d3 import MANIFEST_FILE, _shared_prefill
from .d3_conv import causal_conv
from .d3_profile import GDNProfiler
from .d3_readout import install_readout
from .d3_shared import _GDN_KEY, layout, pool
from .d3_single import SingleBatch


def _model_kwargs(runner, original):
    batch = runner.input_batch
    params = batch.get_pooling_params()
    if params and all((p.extra_kwargs or {}).get("jev_d3_single") for p in params):
        lengths = runner.optimistic_seq_lens_cpu[: batch.num_reqs].tolist()
        rows = [
            (p.extra_kwargs["compressed_token_type_ids"], length)
            for p, length in zip(params, lengths, strict=True)
        ]
        return {"d3_single_rows": rows}
    if not any("jev_d3_branches" in (p.extra_kwargs or {}) for p in params):
        return original()
    lengths = runner.optimistic_seq_lens_cpu[: batch.num_reqs].tolist()
    kwargs = {"d3_layout": layout(params, lengths)}
    if any(getattr(p, "task", None) != "embed" for p in params):
        kwargs["d3_keep_all_tokens"] = True
    return kwargs


def _core(layer, original, mixed_qkv, b, a, core_attn_out, *, sm120_rule=None):
    # Runs inside vLLM's existing opaque GDN op, outside Dynamo capture.
    batch = get_forward_context().additional_kwargs.get(_GDN_KEY)
    if batch is None:
        return original(mixed_qkv=mixed_qkv, b=b, a=a, core_attn_out=core_attn_out)

    if sm120_rule is None:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule as rule
    else:
        rule = sm120_rule

    trace = getattr(batch, "trace", None)
    if trace is not None:
        trace.mark("begin")
    if isinstance(batch, SingleBatch):
        if not batch.supports(
            layer, mixed_qkv, b, a, core_attn_out, sm120=sm120_rule is not None
        ):
            result = original(
                mixed_qkv=mixed_qkv, b=b, a=a, core_attn_out=core_attn_out
            )
            if trace is not None:
                trace.mark("fallback")
            return result
        return batch.forward(layer, mixed_qkv, b, a, core_attn_out, rule)

    from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep

    conv = causal_conv(mixed_qkv, layer.conv1d.weight, batch.history)
    inputs = fused_post_conv_prep(
        conv,
        a.index_select(0, batch.order),
        b.index_select(0, batch.order),
        layer.A_log,
        layer.dt_bias,
        layer.num_k_heads,
        layer.head_k_dim,
        layer.head_v_dim,
        apply_l2norm=True,
        output_g_exp=True,
    )
    batch.recurrent(rule, inputs, core_attn_out)


def _model_layers(model, text_config, *, sm120=False):
    """Check the loaded model against the GDN layout its config declares."""
    layers = [m for name, m in model.named_modules() if name.endswith(".linear_attn")]
    types = getattr(text_config, "layer_types", None)
    declared = types.count("linear_attention") if types is not None else len(layers)
    problems = []
    fa = 2 if sm120 else 3
    if (
        getattr(model, "_d3_flash", None) is None
        or getattr(model, "_d3_flash_version", None) != fa
    ):
        problems.append(f"full-attention layers are not using FA{fa}")
    if not layers or len(layers) != declared:
        problems.append(f"found {len(layers)} GDN layers, config declares {declared}")
    # On SM120 vLLM 0.29 selects Triton. Only packed D3 batches use
    # FlashInfer directly. Dummy runs and ordinary requests keep vLLM's core.
    allowed = ("triton", "flashinfer") if sm120 else ("flashinfer",)
    for index, layer in enumerate(layers):
        if layer.gdn_prefill_backend not in allowed:
            problems.append(
                f"GDN layer {index} has gdn_prefill_backend={layer.gdn_prefill_backend!r}, expected one of {allowed}"
            )
            break
        if sm120 and (layer.num_k_heads != 16 or layer.num_v_heads not in (32, 48)):
            problems.append(
                f"unsupported SM120 GDN head layout {layer.num_k_heads}/{layer.num_v_heads}"
            )
            break
    for name, expected in (
        ("conv_kernel_size", 4),
        ("activation", "silu"),
        ("head_k_dim", 128),
        ("head_v_dim", 128),
        ("tp_size", 1),
    ):
        for index, layer in enumerate(layers):
            actual = getattr(layer, name, None)
            if actual != expected:
                problems.append(
                    f"GDN layer {index} has {name}={actual!r}, expected {expected!r}"
                )
                break
    if any(layer.conv1d.bias is not None for layer in layers):
        problems.append("GDN convolution must not have a bias")
    if problems:
        raise ValueError(
            f"D3Worker requires d3 prefix_bidir with FA{fa} and FlashInfer GDN: "
            + "; ".join(problems)
        )
    return layers


class D3Worker(Worker):
    """Install hooks on this worker's model only, before profiling and capture."""

    def load_model(self, *, load_dummy_weights=False):
        config = self.vllm_config
        if config.compilation_config.cudagraph_mode.mixed_mode() == CUDAGraphMode.FULL:
            raise ValueError("D3Worker requires piecewise CUDA graphs or eager prefill")
        capability = torch.cuda.get_device_capability()
        sm120 = capability == (12, 0)
        path = Path(config.model_config.model) / MANIFEST_FILE
        # Lite, Pro and Flash exports have different files and sizes; any
        # d3 prefix_bidir checkpoint with a compatible GDN layout may use it.
        if (
            not path.is_file()
            or not _shared_prefill(json.loads(path.read_text()))
            or config.parallel_config.world_size != 1
            or config.use_v2_model_runner
            or config.cache_config.enable_prefix_caching
            or config.scheduler_config.enable_chunked_prefill
            or (capability[0] != 9 and not sm120)
        ):
            raise ValueError(
                "D3Worker requires a single Hopper or SM120 GPU and a whole-prompt "
                "d3 prefix_bidir checkpoint on V1"
            )
        super().load_model(load_dummy_weights=load_dummy_weights)
        runner = self.model_runner
        model = runner.get_model()
        text = config.model_config.hf_text_config
        layers = _model_layers(model, text, sm120=sm120)
        rule = None
        if sm120:
            from .d3_sm120 import check_kernels

            rule = check_kernels(model._d3_flash, text, layers[0])
            logging.getLogger("vllm.vllm_jev.d3").info(
                "D3Worker SM120 FA2 + FlashInfer GDN ready, K/V heads=%d/%d, native backend=%s",
                layers[0].num_k_heads,
                layers[0].num_v_heads,
                layers[0].gdn_prefill_backend,
            )
        if text.num_hidden_layers == 32 and text.hidden_size == 2560:
            enabled = os.getenv("VLLM_JEV_D3_READOUT", "1") != "0" and install_readout(
                model, config
            )
            every = int(os.getenv("VLLM_JEV_D3_PROFILE_EVERY", "0"))
            if every > 0:
                model._d3_profiler = GDNProfiler(every)
            logging.getLogger("vllm.vllm_jev.d3").info(
                "Decision-Lite readout pruning=%s GDN profile interval=%d",
                enabled,
                every,
            )
        runner._init_model_kwargs = partial(
            _model_kwargs, runner, runner._init_model_kwargs
        )
        model.pooler.forward = partial(pool, model.pooler.forward)
        for layer in layers:
            layer._forward_core = partial(
                _core, layer, layer._forward_core, sm120_rule=rule
            )

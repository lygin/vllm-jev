"""Native vLLM pooling models, imported only when vLLM loads a backbone."""

import contextlib
import functools
import logging
import os

import torch
import triton
import triton.language as tl
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.adapters import as_embedding_model, as_seq_cls_model
from vllm.model_executor.models.interfaces import IsHybrid, SupportsMRoPE
from vllm.model_executor.models.modernbert import ModernBertModel
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)
from vllm.model_executor.models.qwen3_vl_moe import (
    Qwen3VLMoeForConditionalGeneration,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionType

from .d3_prefix import prefix_attention, prefix_batch

# Kunlun replaces the GDN metadata builder globally; only its own Qwen3.5 layers
# consume that metadata, so d3 must build on them there. Key on the active
# platform, not on vllm_xpu being importable: Kunlun also reports is_cuda().
_D3_KUNLUN = type(current_platform).__module__.startswith("vllm_xpu.")
if _D3_KUNLUN:
    import vllm_xpu.model_executor.models.qwen3_5 as _d3_qwen35
else:
    import vllm.model_executor.models.qwen3_5 as _d3_qwen35


@contextlib.contextmanager
def _bidirectional_full_attention():
    """Build Kunlun's Qwen3.5 full-attention layers as ENCODER_ONLY.

    Kunlun's Qwen3NextAttention ignores ``config.is_causal`` and constructs
    ``Attention`` through its module global, so inject the type at build time;
    Attention registers itself on construction and cannot be changed later.
    """
    original = _d3_qwen35.Attention

    @functools.wraps(original)
    def build(*args, **kwargs):
        kwargs.setdefault("attn_type", AttentionType.ENCODER_ONLY)
        return original(*args, **kwargs)

    _d3_qwen35.Attention = build
    try:
        yield
    finally:
        _d3_qwen35.Attention = original


class JevQwen35CausalLM(Qwen3_5ForCausalLM, IsHybrid, SupportsMRoPE):
    # The native text class needs the hybrid hooks from its multimodal wrapper.
    is_hybrid = True
    supports_mrope = True

    def get_mrope_input_positions(self, input_tokens, mm_features):
        if mm_features:
            raise ValueError("vLLM Jev is text-only")
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1).contiguous(), 0

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return Qwen3_5ForConditionalGeneration.get_mamba_state_dtype_from_config(
            vllm_config
        )

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return Qwen3_5ForConditionalGeneration.get_mamba_state_shape_from_config(
            vllm_config
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        return Qwen3_5ForConditionalGeneration.get_mamba_state_copy_func()


class VllmJevQwen35ForSequenceClassification(as_seq_cls_model(JevQwen35CausalLM)):
    """Uses vLLM's Qwen3.5 backbone, ReplicatedLinear score, and pooler.

    Model loading maps ``score.weight`` and ``score.bias`` from the exported
    safetensors checkpoint. The pooling task returns the final-position scalar
    when ``PoolingParams(use_activation=False)`` is supplied.
    """


class VllmJevQwen3ForSequenceClassification(as_seq_cls_model(Qwen3ForCausalLM)):
    """Native Qwen3 pooling backbone with a merged scalar decision head."""


class VllmValenQwen35ForTokenEmbedding(
    as_embedding_model(Qwen3_5ForConditionalGeneration)
):
    """Native Qwen3.5 token states for Valen's shared decision head."""


class VllmVjevQwen35ForTokenEmbedding(
    as_embedding_model(Qwen3_5ForConditionalGeneration)
):
    """Native Qwen3.5 image/text token states for vjev's listwise head."""


class VllmRsiJevQwen35ForTokenEmbedding(
    as_embedding_model(Qwen3_5ForConditionalGeneration)
):
    """Native Qwen3.5 final states for RSI-Jev's option cross-attention head."""


class VllmClefQwen35ForTokenEmbedding(
    as_embedding_model(Qwen3_5ForConditionalGeneration)
):
    """Native Qwen3.5 image/video/text states for Clef's joint schema head."""


class VllmJevAnyPointerQwen35ForTokenEmbedding(
    as_embedding_model(Qwen3_5ForConditionalGeneration)
):
    """Native dense Qwen3.5 image/text states for JevAny's Pointer head."""


class VllmJevAnyPointerQwen35MoeForTokenEmbedding(
    as_embedding_model(Qwen3_5MoeForConditionalGeneration)
):
    """Native MoE Qwen3.5 image/text states for JevAny's Pointer head."""


class VllmJevAnyPointerQwen3VLMoeForTokenEmbedding(
    as_embedding_model(Qwen3VLMoeForConditionalGeneration)
):
    """Native MoE Qwen3-VL image/text states for JevAny's Pointer head."""


def _d3_backbone():
    # MLU's RoPE cache is expanded to a full head. Pair its vision tower
    # (skip_repeat + spatial lookup) with its matching rotary kernel, including
    # during dummy image profiling before the first text request.
    if current_platform.device_type == "mlu":
        from vllm_mlu.model_executor.models.qwen3_5 import (
            MLUQwen3_5ForConditionalGeneration,
        )

        return MLUQwen3_5ForConditionalGeneration
    return _d3_qwen35.Qwen3_5ForConditionalGeneration


class VllmD3Qwen35ForEmbedding(as_embedding_model(_d3_backbone())):
    """Native Qwen3.5 last-token states for the d3 and pplx-decider code readouts.

    These releases save a bare ``Qwen3_5Model``, so their weights lack the
    ``model.`` prefix and the output embedding. A noncausal release exports
    ``is_causal: false``, which builds the full-attention layers as
    bidirectional encoder-only attention; the Gated DeltaNet layers stay causal.
    """

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "language_model.": "language_model.model.",
            "lm_head.": None,
            "mtp.": None,
        }
    )

    def __init__(self, *, vllm_config, prefix: str = ""):
        # vLLM passes vllm_config only to classes whose signature also names prefix.
        model_config = vllm_config.model_config
        if not getattr(model_config.hf_text_config, "is_causal", True):
            if (
                getattr(model_config.hf_config, "is_causal", True)
                or vllm_config.scheduler_config.enable_chunked_prefill
                or vllm_config.cache_config.enable_prefix_caching
            ):
                # A bidirectional layer must see the whole prompt in one step.
                raise ValueError(
                    "d3 bidirectional attention requires whole-prompt prefill: "
                    "disable chunked prefill and prefix caching"
                )
            if vllm_config.use_v2_model_runner:
                # Model Runner V2 serves encoder-only layers without the Gated
                # DeltaNet state handling of hybrid models.
                raise ValueError(
                    "d3 bidirectional attention requires the V1 model runner: "
                    "set VLLM_USE_V2_MODEL_RUNNER=0"
                )
        noncausal = not getattr(model_config.hf_text_config, "is_causal", True)
        with (
            _bidirectional_full_attention()
            if _D3_KUNLUN and noncausal
            else contextlib.nullcontext()
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        if noncausal:
            # Fail loudly rather than silently serving causal states.
            causal = [
                name
                for name, module in self.named_modules()
                if name.endswith("self_attn.attn")
                and getattr(module, "attn_type", None) != AttentionType.ENCODER_ONLY
            ]
            if causal:
                raise RuntimeError(
                    f"d3 full-attention layers are not bidirectional: {causal[:3]}"
                )


class VllmD3PrefixQwen35ForEmbedding(VllmD3Qwen35ForEmbedding):
    """D3 prefix_bidir with causal Gated DeltaNet and a bidirectional suffix."""

    def __init__(self, *, vllm_config, prefix: str = ""):
        config = vllm_config.model_config
        if getattr(config.hf_text_config, "is_causal", True):
            raise ValueError("d3 prefix_bidir requires encoder-only attention")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Keep Attention.forward intact. On CUDA it emits vLLM's built-in
        # compilation split op, so dynamic splits stay outside compiled graphs.
        layers = [
            module
            for name, module in self.named_modules()
            if name.endswith("self_attn.attn")
        ]
        if not layers:
            raise RuntimeError("no Qwen3.5 full attention layers for d3 prefix_bidir")
        self._d3_layer_name = layers[0].layer_name
        self._d3_flash = None
        self._d3_flash_version = None
        if (
            not _D3_KUNLUN
            and current_platform.is_cuda()
            and os.getenv("VLLM_JEV_D3_FLASH_ATTN", "1") != "0"
        ):
            from .d3 import D3_WORKER

            # Match the installed encoder backend. Only opt the SM120 D3
            # worker into FA2. Other FA2 callers retain rectangular SDPA.
            parallel = getattr(vllm_config, "parallel_config", None)
            sm120 = getattr(
                parallel, "worker_cls", None
            ) == D3_WORKER and torch.cuda.get_device_capability() == (12, 0)
            version = 2 if sm120 else 3
            if all(
                getattr(layer.impl, "vllm_flash_attn_version", None) == version
                for layer in layers
            ):
                from vllm.vllm_flash_attn import flash_attn_varlen_func

                self._d3_flash_version = version
                self._d3_flash = functools.partial(
                    flash_attn_varlen_func, fa_version=version
                )
        logging.getLogger(__name__).info(
            "D3 prefix_bidir using %s for %d full-attention layers",
            f"batched FlashAttention {self._d3_flash_version}"
            if self._d3_flash
            else "SDPA",
            len(layers),
        )
        for layer in layers:
            layer.impl.forward = functools.partial(prefix_attention, layer.impl.forward)

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        *,
        token_type_ids=None,
        **kwargs,
    ):
        scope = contextlib.nullcontext()
        keep_all = kwargs.pop("d3_keep_all_tokens", False)
        rows = kwargs.pop("d3_layout", None)
        single = kwargs.pop("d3_single_rows", None)
        if single is not None:
            from .d3_single import single_batch

            scope = single_batch(
                get_forward_context(), single, positions.device, self._d3_flash
            )
        elif rows is not None:
            from .d3_shared import shared_batch

            scope = shared_batch(get_forward_context(), rows, positions, self._d3_flash)
        elif token_type_ids is not None:
            context = get_forward_context()
            metadata = context.attn_metadata[self._d3_layer_name]
            scope = prefix_batch(
                context, metadata.query_start_loc, token_type_ids, self._d3_flash
            )
        with scope as batch:
            finish = getattr(self, "_d3_finish", None)
            profiler = getattr(self, "_d3_profiler", None)
            if batch is not None and profiler is not None:
                batch.trace = profiler.start(batch)
            result = super().forward(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
            if finish is not None:
                indices = batch.readout if batch is not None and not keep_all else None
                result = finish(result, indices)
            if batch is not None and getattr(batch, "trace", None) is not None:
                batch.trace.mark("end")
            return result


class VllmImajevQwen35ForEmbedding(
    as_embedding_model(_d3_qwen35.Qwen3_5ForConditionalGeneration)
):
    """Native causal Qwen3.5 last-token states for imajev's code readout.

    The export merges the release's LoRA into a standard Qwen3.5 checkpoint,
    so weight names and causal attention are the base's. Builds on the
    platform's own Qwen3.5 layers, as d3 does.
    """


class VllmJevQwen3ForTokenEmbedding(as_embedding_model(Qwen3ForCausalLM)):
    """Native Qwen3 token embeddings for marker-position decision heads."""


class VllmLayaModernBertForTokenEmbedding(as_embedding_model(ModernBertModel)):
    """Native bidirectional ModernBERT states for Laya's trained decision head."""


@triton.jit
def _token_score_kernel(
    hidden,
    weight,
    bias,
    scores,
    size: tl.constexpr,
    row_stride: tl.constexpr,
    col_stride: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    value = tl.load(
        hidden + row * row_stride + col * col_stride, col < size, other=0
    ).to(tl.float32)
    scale = tl.load(weight + col, col < size, other=0)
    mean = tl.sum(value, 0) / size
    centered = tl.where(col < size, value - mean, 0.0)
    variance = tl.sum(centered * centered, 0) / size
    score = tl.sum(centered * tl.rsqrt(variance + 1e-5) * scale, 0)
    tl.store(scores + row, score + tl.load(bias))


class VllmJevQwen3ForTokenScoreEmbedding(as_embedding_model(Qwen3ForCausalLM)):
    """Project Tiny-Jev token scores before returning pooling outputs."""

    def _init_pooler(self, vllm_config, prefix: str = ""):
        from torch import nn
        from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_embed

        hidden_size = vllm_config.model_config.get_hidden_size()
        self.score = nn.Linear(hidden_size, 1, bias=True, dtype=torch.float32)
        pooler_config = vllm_config.model_config.pooler_config
        assert pooler_config is not None
        return pooler_for_token_embed(pooler_config, projector=self._project_scores)

    def _project_scores(self, hidden_states: torch.Tensor) -> torch.Tensor:
        rows, size = hidden_states.shape
        if rows < 256:
            return hidden_states
        result = torch.empty(
            (rows, 1), device=hidden_states.device, dtype=torch.float32
        )
        _token_score_kernel[(rows,)](
            hidden_states,
            self.score.weight,
            self.score.bias,
            result,
            size,
            hidden_states.stride(0),
            hidden_states.stride(1),
            triton.next_power_of_2(size),
            num_warps=4,
        )
        return result

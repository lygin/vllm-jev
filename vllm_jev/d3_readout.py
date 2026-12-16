"""Defer the token-local tail of Decision-Lite until the readout rows are known."""

from functools import partial
from types import MethodType

import torch


def _attention(self, hidden_states, residual, positions, **kwargs):
    # Same operations as Qwen3NextDecoderLayer / Qwen3NextAttention up to
    # o_proj. Never truncate the keys, values, or the residual before attention.
    x, residual = self.input_layernorm(hidden_states, residual)
    attn = self.self_attn
    qkv, _ = attn.qkv_proj(x)
    q, k, v, gate = attn._project_qkv_gate(qkv, positions)
    output = attn.attn(q, k, v)
    if gate is not None:
        output = output * torch.sigmoid(gate)
    return output, residual


def _defer_norm(hidden, residual):
    # Qwen3NextModel unpacks (hidden, _) before returning. The compiled
    # trunk always returns the same two tensors, including during profiling.
    return (hidden, residual), None


def _finish(layer, norm, trunk, indices):
    hidden, residual = trunk
    tokens = hidden.shape[0]
    if indices is not None:
        hidden = hidden.index_select(0, indices)
        residual = residual.index_select(0, indices)
    hidden, _ = layer.self_attn.o_proj(hidden)
    hidden, residual = layer.post_attention_layernorm(hidden, residual)
    hidden, _ = norm(layer.mlp(hidden), residual)
    if indices is None:
        return hidden
    # Preserve V1's padded token dimension and the existing LAST/branch
    # pooling offsets. No token-level pooling task may use these sparse rows.
    output = hidden.new_zeros((tokens, hidden.shape[-1]))
    return output.index_copy_(0, indices, hidden)


def install_readout(model, config):
    """Called after loading weights and before V1 profiles the first batch."""
    mc = config.model_config
    text = mc.hf_text_config
    pooler = mc.pooler_config
    if (
        text.model_type != "qwen3_5_text"
        or text.hidden_size != 2560
        or text.num_hidden_layers != 32
        or text.layer_types[-1] != "full_attention"
        or pooler is None
        or pooler.task != "embed"
        or pooler.seq_pooling_type != "LAST"
        or config.lora_config is not None
        or not isinstance(config.additional_config, dict)
    ):
        return False
    decoder = model.language_model.model
    last = decoder.layers[-1]
    if (
        last.layer_scale
        or decoder.use_sequence_parallel
        or decoder.aux_hidden_state_layers
        or not hasattr(last.self_attn, "_project_qkv_gate")
    ):
        return False

    # The vLLM AOT cache key must distinguish the two return signatures,
    # even if the old artifact contains no reference to this plugin file.
    config.additional_config["vllm_jev_d3_readout"] = 1
    model._d3_finish = partial(_finish, last, decoder.norm.forward)
    last.forward = MethodType(_attention, last)
    decoder.norm.forward = _defer_norm
    return True

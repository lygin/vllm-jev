"""Cambricon 0.29 D3 prefill. All scratch state belongs to one forward."""

from functools import partial

import torch


def flash_attention(
    *, q, k, v, out, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal
):
    from vllm_mlu import _mlu_ops

    # The shared planner already restricted each query to its own visible KV.
    return _mlu_ops.flash_attention(
        q=q.contiguous(),
        k=k,
        v=v,
        out=out,
        cu_seq_lens_q=cu_seqlens_q,
        cu_seq_lens_kv=cu_seqlens_k,
        max_seq_len_q=max_seqlen_q,
        max_seq_len_kv=max_seqlen_k,
        alibi_slope=None,
        attn_bias=None,
        softmax_scale=q.shape[-1] ** -0.5,
        is_causal=causal,
        compute_dtype=torch.float32,
    )


def _chunks(cu):
    # torch_mlu_ops 1.14.1 uses BT=64 and starts a new chunk per sequence.
    return sum((end - start + 63) // 64 for start, end in zip(cu, cu[1:]))


class MLUBatch:
    """MLU-specific metadata reused across GDN layers, outside graph capture."""

    def __init__(self, batch, cu_state, cu_suffix):
        self.batch = batch
        self.readout = batch.readout
        self.chunks = (_chunks(cu_state), _chunks(cu_suffix))
        batch.cu_state = batch.cu_state.int()
        batch.cu_suffix = batch.cu_suffix.int()
        # vllm_mlu reserves slot zero for the null block. Keep it reserved
        # when forking the prefix cache into independent question slots too.
        self.slots = torch.arange(
            1,
            max(len(cu_state), len(cu_suffix)),
            dtype=torch.int32,
            device=batch.order.device,
        )
        self.forks = torch.cat((batch.owners.new_zeros(1), batch.owners + 1))
        self.fresh = torch.zeros_like(batch.cu_state[1:])
        self.initialized = torch.ones_like(batch.cu_suffix[1:])
        self._fallback_history = None

    def _native_conv(self, x, weight):
        from vllm_mlu import _mlu_ops

        batch = self.batch
        # Match vllm_mlu's Qwen GDN prefill. The wrapper takes [C,T],
        # [C,4], [slots,C,3] and converts weights to [C,4,1] for CNNL.
        inputs = x.index_select(0, batch.order)
        states = x.new_zeros((len(batch.cu_state), 3, x.shape[1]))

        def run(data, offsets, slots, flags):
            return _mlu_ops.causal_conv1d_fn(
                x=data.T,
                weight=weight[:, 0, :],
                bias=None,
                conv_states=slots.transpose(1, 2),
                query_start_loc=offsets,
                cache_indices=self.slots[: len(flags)],
                has_initial_state=flags,
                activation="silu",
            ).T

        prefix = run(inputs[: batch.split], batch.cu_state, states, self.fresh)
        tails = run(
            inputs[batch.split :],
            batch.cu_suffix,
            states.index_select(0, self.forks),
            self.initialized,
        )
        return torch.cat((prefix, tails))

    def _convolve(self, x, weight):
        if self._fallback_history is None:
            try:
                return self._native_conv(x, weight)
            except RuntimeError as exc:
                if "CNNL_STATUS_BAD_PARAM" not in str(
                    exc
                ) or "cnnlCausalConvolutionForward" not in str(exc):
                    raise
                from vllm.logger import init_logger

                init_logger(__name__).warning_once(
                    "D3 MLU shared State using tensor convolution for this batch "
                    "after cnnlCausalConvolutionForward returned CNNL_STATUS_BAD_PARAM"
                )
            # Discard both scratch caches even if only the suffix failed.
            # The planner records four original token IDs per output, in
            # GDN order. A missing tap (-1) contributes zero.
            history = self.batch.history.T.contiguous()
            self._fallback_history = (history.clamp_min(0).long(), history < 0)

        indices, missing = self._fallback_history
        out = x.new_empty((indices.shape[1], x.shape[1]))
        w = weight[:, 0, :].float().T.contiguous()
        # Bound FP32 temporary storage even for a long packed prefill.
        for start in range(0, len(out), 1024):
            block = slice(start, start + 1024)
            acc = torch.zeros_like(out[block], dtype=torch.float32)
            for tap in range(4):
                sample = x.index_select(0, indices[tap, block])
                sample.masked_fill_(missing[tap, block, None], 0)
                acc.add_(sample.float() * w[tap])
            out[block].copy_(torch.nn.functional.silu(acc))
        return out

    def _rule(
        self,
        ops,
        q,
        k,
        v,
        g,
        beta,
        *,
        cu_seqlens,
        output_final_state,
        initial_state=None,
    ):
        # Match vllm_mlu's [1, tokens, heads, dim] GDN and [N,H,V,K] FP32 states.
        output, final = ops.chunk_gated_delta_rule_fwd(
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            scale=k.shape[-1] ** -0.5,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            total_chunk_num=self.chunks[0 if output_final_state else 1],
        )
        if output_final_state:
            return output.squeeze(0), final
        return output.squeeze(0)

    def forward(self, layer, mixed_qkv, b, a, core_attn_out):
        import torch_mlu_ops as ops
        from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep

        conv = self._convolve(mixed_qkv, layer.conv1d.weight)
        order = self.batch.order
        inputs = fused_post_conv_prep(
            conv_output=conv,
            a=a.index_select(0, order),
            b=b.index_select(0, order),
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            num_k_heads=layer.num_k_heads,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
            apply_l2norm=True,
            output_g_exp=False,
        )
        self.batch.recurrent(partial(self._rule, ops), inputs, core_attn_out)

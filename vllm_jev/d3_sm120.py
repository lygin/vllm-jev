"""SM120 startup checks for Decision text prefill, outside compiled graphs."""

from functools import partial

import torch


def sm120_rule():
    # Use the packed state interface on SM120, including when the batch is small.
    # Keep the same dispatch in the worker and the standalone benchmark.
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    return partial(chunk_gated_delta_rule, use_cp=False)


@torch.inference_mode()
def check_kernels(flash, text, layer):
    """Exercise the actual device kernels before accepting traffic."""
    device = layer.conv1d.weight.device
    dtype = layer.conv1d.weight.dtype
    try:
        from .d3_single import single_plan

        # Two visibility regions with unequal query and key lengths. Zero
        # logits make the outputs the exact means of each visible value set.
        attn, _ = single_plan([(2, 4)], device, flash)
        q = torch.zeros(
            4, text.num_attention_heads, text.head_dim, dtype=dtype, device=device
        )
        k = q.new_zeros((4, text.num_key_value_heads, text.head_dim))
        v = torch.zeros_like(k)
        v[2:] = 1
        out = attn.forward(q, k, v, torch.empty_like(q))
        expected = torch.zeros_like(q)
        expected[2:] = 0.5
        torch.testing.assert_close(out, expected)
    except Exception as exc:
        raise RuntimeError(f"D3 SM120 FA2 varlen startup check failed: {exc}") from exc

    try:
        rule = sm120_rule()
        # Write one unit into the recurrent state, then read it through two
        # independent branches with no new updates. Validate the FP32 state
        # handoff and the preallocated output used by single-question batches.
        q = torch.zeros(2, layer.num_k_heads, 128, dtype=dtype, device=device)
        q[..., 0] = 1
        v = q.new_ones((2, layer.num_v_heads, 128))
        g = torch.ones(v.shape[:2], dtype=torch.float32, device=device)
        cu = torch.arange(3, dtype=torch.long, device=device)
        _, state = rule(
            q[:1],
            q[:1],
            v[:1],
            g[:1],
            g[:1],
            cu_seqlens=cu[:2],
            output_final_state=True,
        )
        if state.dtype != torch.float32:
            raise RuntimeError(f"expected FP32 GDN state, got {state.dtype}")
        out = torch.empty_like(v)
        rule(
            q,
            q,
            v,
            g,
            torch.zeros_like(g),
            cu_seqlens=cu,
            initial_state=state.repeat(2, 1, 1, 1),
            output=out,
        )
        torch.testing.assert_close(
            out, torch.full_like(out, 128**-0.5), atol=0.002, rtol=0.02
        )
    except Exception as exc:
        raise RuntimeError(
            "D3 SM120 FlashInfer GDN startup check failed. Check flashinfer-python "
            f"SM120 CuTe DSL support and CUDA dependencies: {exc}"
        ) from exc
    return rule

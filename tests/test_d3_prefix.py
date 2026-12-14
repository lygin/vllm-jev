"""CPU coverage for WeMM-Decision-Lite's full-attention layers."""

from types import SimpleNamespace

import pytest
import torch

from vllm_jev.d3_prefix import batch_spans, prefix_attention, prefix_batch


def test_packed_prefix_matches_dense_mask_and_isolates_requests():
    gen = torch.Generator().manual_seed(17)
    q, k, v = [torch.randn(12, heads * 8, generator=gen) for heads in (4, 2, 2)]
    starts = torch.tensor([0, 5, 9, 12])
    types = torch.tensor([0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0])
    mask = torch.zeros(12, 12, dtype=torch.bool)
    for start, split, end in [(0, 2, 5), (5, 8, 9), (9, 12, 12)]:
        mask[start:split, start:split] = True
        mask[split:end, start:end] = True

    def heads(x):
        return x.reshape(12, -1, 8).transpose(0, 1)

    expected = torch.nn.functional.scaled_dot_product_attention(
        heads(q), heads(k), heads(v), attn_mask=mask, enable_gqa=True
    )
    with prefix_batch(starts, types):
        actual = prefix_attention(None, 8, q, k, v)
    torch.testing.assert_close(heads(actual), expected)
    # A later dummy/profile run has no segment metadata.
    assert prefix_attention(lambda *_: q, 8, q, k, v) is q


@pytest.mark.parametrize("types", [[0, 1], [1, 1, 1], [0, 1, 0]])
def test_invalid_segments_fail(types):
    with pytest.raises(ValueError, match="d3 prefix"):
        batch_spans(torch.tensor([0, 3]), torch.tensor(types))


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_model_uses_full_attention_metadata(monkeypatch, enforce_eager):
    pytest.importorskip("triton")
    from vllm_jev import model

    base = model.VllmD3Qwen35ForEmbedding
    cls = model.VllmD3PrefixQwen35ForEmbedding

    def init(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.self_attn = torch.nn.Module()
        self.self_attn.attn = torch.nn.Identity()
        self.self_attn.attn.layer_name = "layers.3.self_attn.attn"
        self.self_attn.attn.head_size = 2

    def forward(self, input_ids, **kwargs):
        assert "token_type_ids" not in kwargs
        return self.self_attn.attn(input_ids, input_ids, input_ids)

    monkeypatch.setattr(base, "__init__", init)
    monkeypatch.setattr(base, "forward", forward)
    config = SimpleNamespace(
        enforce_eager=enforce_eager, hf_text_config=SimpleNamespace(is_causal=True)
    )
    vllm_config = SimpleNamespace(model_config=config)
    with pytest.raises(ValueError, match="encoder-only"):
        cls(vllm_config=vllm_config)
    config.hf_text_config.is_causal = False
    instance = cls(vllm_config=vllm_config)
    ctx = SimpleNamespace(
        attn_metadata={
            "layers.3.self_attn.attn": SimpleNamespace(
                query_start_loc=torch.tensor([0, 3])
            )
        }
    )
    monkeypatch.setattr(model, "get_forward_context", lambda: ctx)
    x = torch.tensor([[0.0, 0.0], [0.0, 0.0], [3.0, 6.0]])
    y = instance(x, None, token_type_ids=torch.tensor([0, 1, 1]))
    torch.testing.assert_close(y[:2], torch.tensor([[0.0, 0.0], [1.0, 2.0]]))

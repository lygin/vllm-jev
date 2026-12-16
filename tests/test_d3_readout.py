"""Exercise the native decoder contract, including residuals and graph padding."""

from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from vllm_jev.d3_profile import GDNProfiler
from vllm_jev.d3_readout import install_readout
from vllm_jev.d3_shared import plan
from vllm_jev.d3_single import single_plan


class Linear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class Norm(nn.Module):
    def forward(self, x, residual):
        z = x + residual
        return torch.nn.functional.rms_norm(z, (8,)), z


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        qwen = pytest.importorskip("vllm.model_executor.models.qwen3_5")
        # Run vLLM's real forward methods with small CPU projections.
        attn = qwen.Qwen3NextAttention.__new__(qwen.Qwen3NextAttention)
        nn.Module.__init__(attn)
        attn.qkv_proj = Linear(8, 48)
        attn._project_qkv_gate = lambda x, positions: x.chunk(4, dim=-1)
        attn.attn = lambda q, k, v: (q @ k.T).softmax(-1) @ v
        attn.o_proj = Linear(12, 8)
        last = qwen.Qwen3_5DecoderLayer.__new__(qwen.Qwen3_5DecoderLayer)
        nn.Module.__init__(last)
        last.layer_type = "full_attention"
        last.layer_scale = last.use_attn_reduce_scatter_for_moe = False
        last.input_layernorm = Norm()
        last.post_attention_layernorm = Norm()
        last.mlp = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8))
        last.self_attn = attn
        self.layers = nn.ModuleList([last])
        self.norm = Norm()
        self.use_sequence_parallel = False
        self.aux_hidden_state_layers = ()

    def forward(self, x, residual, positions):
        hidden, residual = self.layers[-1](x, residual, positions)
        hidden, _ = self.norm(hidden, residual)
        return hidden


def config():
    return NS(
        model_config=NS(
            hf_text_config=NS(
                model_type="qwen3_5_text",
                hidden_size=2560,
                num_hidden_layers=32,
                layer_types=["full_attention"],
            ),
            pooler_config=NS(task="embed", seq_pooling_type="LAST"),
        ),
        additional_config={},
        lora_config=None,
    )


@torch.inference_mode()
def test_readout_compiled_trunk():
    torch.manual_seed(9908)
    decoder = TinyDecoder()
    model = NS(language_model=NS(model=decoder))
    cpu = torch.device("cpu")
    _, single = single_plan([(1, 2), (6, 11), (4, 7)], cpu, None)
    _, mixed, _ = plan([(2, 1, 3), (3,), (4, 2), (1, 2, 1)], cpu, None)
    assert single.readout.tolist() == [1, 12, 19]
    assert mixed.readout.tolist() == [2, 5, 8, 14, 17, 18]
    inputs = [
        (torch.randn(n, 8), torch.randn(n, 8), torch.arange(n)) for n in (32, 24, 24)
    ]
    expected = [decoder(*args) for args in inputs]
    cfg = config()
    assert install_readout(model, cfg)
    assert cfg.additional_config["vllm_jev_d3_readout"] == 1
    trunk = torch.compile(decoder, dynamic=True, fullgraph=True, backend="eager")
    sizes = []
    decoder.layers[-1].mlp.register_forward_pre_hook(
        lambda module, args: sizes.append(len(args[0]))
    )
    for args, ref, idx in zip(
        inputs, expected, (None, single.readout, mixed.readout), strict=True
    ):
        actual = model._d3_finish(trunk(*args), idx)
        assert actual.shape == ref.shape
        if idx is None:
            torch.testing.assert_close(actual, ref)
        else:
            torch.testing.assert_close(actual[idx], ref[idx])
            actual[idx] = 0
            assert not actual.any()
    assert sizes == [32, 3, 6]


def test_other_tasks_and_pro_skip_readout():
    cfg = config()
    cfg.model_config.hf_text_config.num_hidden_layers = 48
    assert not install_readout(None, cfg)
    cfg = config()
    cfg.model_config.pooler_config.seq_pooling_type = "MEAN"
    assert not install_readout(None, cfg)
    assert not cfg.additional_config


def test_profile_sampling(monkeypatch):
    from vllm_jev.d3_profile import logger

    class Event:
        ready = False

        def __init__(self, **kwargs):
            assert kwargs["enable_timing"]

        def record(self):
            pass

        def query(self):
            return self.ready

        def elapsed_time(self, end):
            assert self.ready
            return 1.0

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _, batch, _ = plan([(2, 1, 3), (3,)], torch.device("cpu"), None)
    profile = GDNProfiler(3)
    trace = profile.start(batch)
    for tag in ("begin", "prep", "state", "fork", "questions", "scatter", "end"):
        trace.mark(tag)
    assert profile.start(batch) is None
    Event.ready = True
    records = []
    monkeypatch.setattr(logger, "info", lambda fmt, *args: records.append(fmt % args))
    assert profile.start(batch) is None
    assert "mode=shared requests=2 readouts=3 tokens=9 fast_layers=1" in records[0]
    assert "gdn_ms=5.000" in records[0]
    assert profile.start(batch) is not None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert profile.start(batch) is None


@pytest.mark.parametrize("questions", [1, 3])
def test_benchmark_uses_same_gates_and_owners(questions):
    from vllm_jev.d3_bench import _case, _inputs

    args = _inputs(2 * (4 + 2 * questions), "cpu")

    def reference(
        q,
        k,
        v,
        g,
        beta,
        *,
        initial_state,
        output_final_state,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
    ):
        assert not use_qk_l2norm_in_kernel
        values = v.float() * (g * beta).unsqueeze(-1)
        if initial_state is not None:
            assert cu_seqlens.tolist() == list(range(0, 4 * questions + 1, 2))
            assert initial_state.tolist() == [1] * questions + [2] * questions
        if output_final_state:
            assert cu_seqlens.tolist() == [0, 4, 8]
            return values, torch.tensor([1, 2])
        return values

    def qla(q, k, v, *, g, beta, auto_cp, **kwargs):
        assert not auto_cp and q.shape[0] == 1
        result = reference(q[0], k[0], v[0], g[0].exp(), beta[0], **kwargs)
        out, state = result if isinstance(result, tuple) else (result, None)
        return out.unsqueeze(0), state

    case = (args, 2, questions, 4, 2)
    torch.testing.assert_close(_case(qla, *case, qla=True)(), _case(reference, *case)())


def test_lite_scatter_restores_mixed_order_and_padding():
    _, batch, _ = plan([(2, 1, 3), (3,), (4, 2), (1, 2, 1)], torch.device("cpu"), None)
    x = torch.arange(19).view(-1, 1, 1).expand(-1, 32, 128).contiguous()
    out = x.new_full((24, 32, 128), -1)

    def rule(values, *, cu_seqlens, output_final_state, initial_state=None):
        if output_final_state:
            return values, torch.arange(len(cu_seqlens) - 1)
        assert initial_state.tolist() == [0, 0, 3, 3]
        return values

    batch.recurrent(rule, (x[batch.order],), out)
    torch.testing.assert_close(out[:19], x)
    assert not out[19:].any()

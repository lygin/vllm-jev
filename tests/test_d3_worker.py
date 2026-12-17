"""Startup gating for the opt-in shared-state prefill worker."""

import json
from types import SimpleNamespace

import pytest

from vllm_jev import d3, d3_worker


def make_worker(tmp_path, monkeypatch, manifest=None, **overrides):
    if manifest is not None:
        (tmp_path / d3.MANIFEST_FILE).write_text(json.dumps(manifest))
    config = SimpleNamespace(
        model_config=SimpleNamespace(model=str(tmp_path)),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(
                mixed_mode=lambda: d3_worker.CUDAGraphMode.PIECEWISE
            )
        ),
        parallel_config=SimpleNamespace(world_size=1),
        use_v2_model_runner=False,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    worker = object.__new__(d3_worker.D3Worker)
    worker.vllm_config = config
    monkeypatch.setattr(
        d3_worker.torch.cuda, "get_device_capability", lambda *args: (9, 0)
    )

    def loaded(self, *, load_dummy_weights=False):
        raise RuntimeError("startup checks passed")

    monkeypatch.setattr(d3_worker.Worker, "load_model", loaded)
    return worker


def release(**changes):
    return {
        "attention_mode": "prefix_bidir",
        "prompt_protocol": d3.PROTOCOL,
        "files": {},
        **changes,
    }


def test_other_prefix_bidir_releases_pass_the_startup_gate(tmp_path, monkeypatch):
    # Pro and Flash exports have different readout, tokenizer and template
    # files; only their attention mode, protocol and structure matter here.
    manifest = release(
        files={
            d3.READOUT_FILE: "0" * 64,
            "tokenizer.json": "1" * 64,
            "chat_template.jinja": "2" * 64,
        }
    )
    worker = make_worker(tmp_path, monkeypatch, manifest)
    with pytest.raises(RuntimeError, match="startup checks passed"):
        worker.load_model()


def test_missing_or_non_prefix_manifest_is_rejected(tmp_path, monkeypatch):
    worker = make_worker(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="d3 prefix_bidir"):
        worker.load_model()
    for manifest in (
        release(attention_mode="noncausal_full_attention"),
        release(prompt_protocol="pplx_joint_readout_v4"),
    ):
        worker = make_worker(tmp_path, monkeypatch, manifest)
        with pytest.raises(ValueError, match="d3 prefix_bidir"):
            worker.load_model()


def test_whole_prompt_single_hopper_requirements_remain(tmp_path, monkeypatch):
    manifest = release()
    for overrides in (
        {"parallel_config": SimpleNamespace(world_size=2)},
        {"use_v2_model_runner": True},
        {"cache_config": SimpleNamespace(enable_prefix_caching=True)},
        {"scheduler_config": SimpleNamespace(enable_chunked_prefill=True)},
    ):
        worker = make_worker(tmp_path, monkeypatch, manifest, **overrides)
        with pytest.raises(ValueError, match="d3 prefix_bidir"):
            worker.load_model()
    worker = make_worker(tmp_path, monkeypatch, manifest)
    monkeypatch.setattr(
        d3_worker.torch.cuda, "get_device_capability", lambda *args: (8, 0)
    )
    with pytest.raises(ValueError, match="d3 prefix_bidir"):
        worker.load_model()


def fake_model(gdn_layers, *, flash=True, **overrides):
    values = dict(
        gdn_prefill_backend="flashinfer",
        conv_kernel_size=4,
        conv1d=SimpleNamespace(bias=None),
        activation="silu",
        head_k_dim=128,
        head_v_dim=128,
        tp_size=1,
    )
    values.update(overrides)
    layer = SimpleNamespace(**values)
    return SimpleNamespace(
        _d3_flash=object() if flash else None,
        _d3_flash_version=3,
        named_modules=lambda: [
            (f"layers.{index}.linear_attn", layer) for index in range(gdn_layers)
        ],
    )


def config_with_gdn_layers(count):
    return SimpleNamespace(layer_types=["linear_attention"] * count)


@pytest.mark.parametrize("count", [24, 48])
def test_model_layers_accept_lite_and_pro_layouts(count):
    # Lite has 24 GDN layers; Pro (Qwen3.8-27B) has 48 and 48 value heads.
    layers = d3_worker._model_layers(fake_model(count), config_with_gdn_layers(count))
    assert len(layers) == count


def test_model_layers_report_the_actual_mismatch():
    with pytest.raises(ValueError, match="found 48 GDN layers, config declares 24"):
        d3_worker._model_layers(fake_model(48), config_with_gdn_layers(24))
    with pytest.raises(ValueError, match="not using FA3"):
        d3_worker._model_layers(fake_model(48, flash=False), config_with_gdn_layers(48))
    with pytest.raises(ValueError, match="gdn_prefill_backend='fla'"):
        d3_worker._model_layers(
            fake_model(48, gdn_prefill_backend="fla"), config_with_gdn_layers(48)
        )
    with pytest.raises(ValueError, match="must not have a bias"):
        d3_worker._model_layers(
            fake_model(24, conv1d=SimpleNamespace(bias=object())),
            config_with_gdn_layers(24),
        )


def test_sm120_requires_fa2_and_valid_gdn(tmp_path, monkeypatch):
    worker = make_worker(tmp_path, monkeypatch, release())
    monkeypatch.setattr(d3_worker.torch.cuda, "get_device_capability", lambda: (12, 0))
    with pytest.raises(RuntimeError, match="startup checks passed"):
        worker.load_model()
    monkeypatch.setattr(d3_worker.torch.cuda, "get_device_capability", lambda: (12, 1))
    with pytest.raises(ValueError, match="SM120"):
        worker.load_model()

    model = fake_model(48, num_k_heads=16, num_v_heads=48, gdn_prefill_backend="triton")
    cfg = config_with_gdn_layers(48)
    with pytest.raises(ValueError, match="not using FA2"):
        d3_worker._model_layers(model, cfg, sm120=True)
    model._d3_flash_version = 2
    layers = d3_worker._model_layers(model, cfg, sm120=True)
    assert len(layers) == 48
    with pytest.raises(ValueError, match="not using FA3"):
        d3_worker._model_layers(model, cfg)
    layers[0].num_k_heads = 8
    with pytest.raises(ValueError, match="unsupported SM120 GDN head"):
        d3_worker._model_layers(model, cfg, sm120=True)


def test_sm120_startup_checks(monkeypatch):
    import torch

    from vllm_jev import d3_sm120

    layer = SimpleNamespace(
        num_k_heads=16,
        num_v_heads=48,
        conv1d=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
    )
    text = SimpleNamespace(num_attention_heads=24, num_key_value_heads=4, head_dim=256)

    def flash(*, q, k, v, out, cu_seqlens_q, cu_seqlens_k, causal, **kwargs):
        assert not causal and cu_seqlens_q.tolist() == [0, 2, 4]
        assert cu_seqlens_k.tolist() == [0, 2, 6]
        assert q.shape == (4, 24, 256) and k.shape == (6, 4, 256)
        out[:2] = v[:2].mean(0).repeat_interleave(6, dim=0)
        out[2:] = v[2:].mean(0).repeat_interleave(6, dim=0)

    def rule(
        q,
        k,
        v,
        g,
        beta,
        *,
        cu_seqlens,
        output_final_state=False,
        initial_state=None,
        output=None,
    ):
        assert q.shape[1:] == (16, 128) and v.shape[1:] == (48, 128)
        if output_final_state:
            assert cu_seqlens.tolist() == [0, 1]
            return v, v.float().unsqueeze(-1) * k.float().repeat_interleave(
                3, dim=1
            ).unsqueeze(-2)
        assert cu_seqlens.tolist() == [0, 1, 2]
        assert initial_state.shape == (2, 48, 128, 128)
        output.copy_(initial_state[..., 0] * 128**-0.5)

    monkeypatch.setattr(d3_sm120, "sm120_rule", lambda: rule)
    assert d3_sm120.check_kernels(flash, text, layer) is rule
    monkeypatch.setattr(d3_sm120, "sm120_rule", lambda: None)
    with pytest.raises(RuntimeError, match="SM120 FlashInfer GDN"):
        d3_sm120.check_kernels(flash, text, layer)
    with pytest.raises(RuntimeError, match="SM120 FA2"):
        d3_sm120.check_kernels(None, text, layer)

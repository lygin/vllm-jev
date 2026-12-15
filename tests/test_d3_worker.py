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

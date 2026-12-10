"""Export an imajev release (Qwen3.5 LoRA + decision readout) for native vLLM pooling.

The release is a PEFT LoRA on the language layers of a pinned Qwen3.5 base,
a separate 255- or 256-row FP32 readout bound to the tokenizer's answer
codes, and temperature calibration files. The export folds the LoRA into the
base one shard at a time (the low-rank product in FP32, rounded once to the
base dtype, as the release server's ``--merge-lora``), keeps the vision tower
and every other weight unchanged, and stores the readout, calibration and
tokenizer/processor files beside them. The release's MLX copy is not used.
"""

import argparse
import json
import math
import os
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import IMAJEV_QWEN35_ARCHITECTURE
from .checkpoint import sha256, verify_files
from .imajev import (
    FORMAT,
    MANIFEST_FILE,
    MAX_IMAGES,
    PROTOCOL,
    READOUT_FILE,
    READOUT_ROWS,
    SERVE_MAX_LENGTH,
    Calibration,
    answer_codes,
)

MODELS = {"mohit67890/imajev-4b": "27d4e54fc11efeea2ea4d10e910643440d2333b5"}
# sha256 of the released files (the release's SHA256SUMS), so a local copy is
# checked like a download.
RELEASE_HASHES = {
    "mohit67890/imajev-4b": {
        "adapter_config.json": "a5bad80823e9768c82a8e7459bec6c6b77f835306ddcc9b3ecfe514238b5806e",
        "adapter_model.safetensors": "88c2c44361e0c469352495abcfee789ff73a4deae0811168d9402cfc2b6e749c",
        "decision_readout.json": "4bc0237812d7d8c2611e60f1e7d0de8f108a9c18fbb8402aefecc3c71c54d68c",
        "decision_readout.safetensors": "52ceafd7d824bf3ea5ce55276b48cc08ba9dd6b2c98a55d9bd6a72ed1643a427",
        "calibration.json": "1ef51558c476d27b04b729a5144d81fcaa19d860abc2f51e72c2e9d89268de4b",
        "calibration-rot4.json": "1ef51558c476d27b04b729a5144d81fcaa19d860abc2f51e72c2e9d89268de4b",
        "calibration-modality.json": "dd01751dc961f712220ade9c561f9de9f6b586476e79fc0525ab3358818c3cb5",
        "calibration-rot4-modality.json": "dd01751dc961f712220ade9c561f9de9f6b586476e79fc0525ab3358818c3cb5",
    },
}
CALIBRATION_FILES = (
    "calibration.json",
    "calibration-rot4.json",
    "calibration-modality.json",
    "calibration-rot4-modality.json",
)
SOURCE_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "decision_readout.json",
    READOUT_FILE,
    *CALIBRATION_FILES,
]
RELEASE_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "decision_readout.json",
    READOUT_FILE,
}
BASE_FILES = [
    "config.json",
    "model.safetensors.index.json",
    "model*.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
    "merges.txt",
]
COPIED_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
    "merges.txt",
)
# PEFT records the base as the trainer's local Hugging Face snapshot.
SNAPSHOT = re.compile(
    r"models--(?P<owner>[^/]+)--(?P<name>[^/]+)/snapshots/(?P<revision>[0-9a-f]{40})/?$"
)
LORA_PREFIX = "base_model.model."
LORA_A, LORA_B = ".lora_A.weight", ".lora_B.weight"


def foundation(source: Path) -> tuple[str, str]:
    """The release's pinned base model (repository, revision) from its adapter config."""
    adapter = json.loads((source / "adapter_config.json").read_text())
    match = SNAPSHOT.search(str(adapter.get("base_model_name_or_path", "")))
    if match is None:
        raise ValueError("the imajev adapter does not name a pinned Hugging Face base")
    return f"{match['owner']}/{match['name']}", match["revision"]


def _adapter(source: Path) -> float:
    """Check the LoRA configuration; return its scale (alpha / rank)."""
    adapter = json.loads((source / "adapter_config.json").read_text())
    if (
        adapter.get("peft_type") != "LORA"
        or adapter.get("bias", "none") != "none"
        or adapter.get("use_dora", False)
        or adapter.get("use_rslora", False)
        or adapter.get("fan_in_fan_out", False)
        or adapter.get("lora_bias", False)
        or adapter.get("rank_pattern")
        or adapter.get("alpha_pattern")
        or adapter.get("modules_to_save")
        or adapter.get("layer_replication")
        or adapter.get("trainable_token_indices")
        or adapter.get("target_parameters")
    ):
        raise ValueError("unsupported imajev adapter type")
    rank, alpha = adapter.get("r"), adapter.get("lora_alpha")
    if (
        type(rank) is not int
        or rank <= 0
        or isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
    ):
        raise ValueError("invalid imajev LoRA scale")
    return float(alpha) / rank


def _pairs(source: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """LoRA (A, B) pairs keyed by the base weight they update."""
    tensors = load_file(str(source / "adapter_model.safetensors"))
    pairs, used = {}, set()
    for name in sorted(tensors):
        if not name.endswith(LORA_A):
            continue
        prefix = name[: -len(LORA_A)]
        if not prefix.startswith(LORA_PREFIX) or ".language_model." not in prefix:
            raise ValueError(f"imajev LoRA must target the language model: {name}")
        if prefix + LORA_B not in tensors:
            raise ValueError(f"LoRA B tensor missing for {prefix}")
        pairs[prefix[len(LORA_PREFIX) :] + ".weight"] = (
            tensors[name],
            tensors[prefix + LORA_B],
        )
        used.update((name, prefix + LORA_B))
    if not pairs or used != set(tensors):
        raise ValueError(
            f"unsupported imajev adapter tensors: {sorted(set(tensors) - used)[:3]}"
        )
    return pairs


def _index(path: Path, *, allow_single_file: bool = False) -> dict:
    index_file = path / "model.safetensors.index.json"
    if allow_single_file and not index_file.is_file():
        with safe_open(
            path / "model.safetensors", framework="pt", device="cpu"
        ) as file:
            index = {"weight_map": dict.fromkeys(file.keys(), "model.safetensors")}
    else:
        index = json.loads(index_file.read_text())
    weights = index.get("weight_map")
    if (
        not isinstance(weights, dict)
        or not weights
        or any(
            not isinstance(name, str)
            or not isinstance(shard, str)
            or Path(shard).name != shard
            for name, shard in weights.items()
        )
    ):
        raise ValueError("imajev base shard index must use local filenames")
    return index


def _link(source: Path, target: Path) -> None:
    try:
        os.link(source.resolve(), target)
    except OSError:
        shutil.copy2(source, target)


def _readout(source: Path, hidden_size: int) -> torch.Tensor:
    with safe_open(source / READOUT_FILE, framework="pt", device="cpu") as file:
        if set(file.keys()) != {"weight"}:
            raise ValueError("imajev readout must hold one weight tensor")
        weight = file.get_tensor("weight")
    if (
        weight.ndim != 2
        or weight.shape[0] not in READOUT_ROWS
        or weight.shape[1] != hidden_size
        or weight.dtype != torch.float32
        or not torch.isfinite(weight).all()
    ):
        raise ValueError(
            f"imajev readout must be finite float32 [255 or 256, {hidden_size}]"
        )
    return weight


def _merge_weights(base: Path, source: Path, output: Path, weights: dict) -> dict:
    scale = _adapter(source)
    repository, revision = foundation(source)
    pairs = _pairs(source)
    absent = sorted(set(pairs) - set(weights))
    if absent:
        raise ValueError(f"LoRA targets are missing from the base: {absent[:3]}")
    by_shard = {}
    for name in pairs:
        by_shard.setdefault(weights[name], []).append(name)

    output.mkdir(parents=True, exist_ok=True)
    for shard in sorted(set(weights.values())):
        targets = by_shard.get(shard)
        if not targets:
            _link(base / shard, output / shard)
            continue
        with safe_open(base / shard, framework="pt", device="cpu") as file:
            tensors = {name: file.get_tensor(name) for name in file.keys()}
        for name in targets:
            left, right = pairs[name]
            original = tensors[name]
            delta = right.float() @ left.float()
            if delta.shape != original.shape:
                raise ValueError(f"LoRA shape mismatch for {name}")
            tensors[name] = (original.float() + delta * scale).to(original.dtype)
        save_file(
            {name: value.contiguous() for name, value in tensors.items()},
            str(output / shard),
            metadata={"format": "pt"},
        )
    return {
        "foundation_repository": repository,
        "foundation_revision": revision,
        "lora_rank": json.loads((source / "adapter_config.json").read_text())["r"],
        "lora_scale": scale,
        "lora_merge": "fp32_delta_then_source_dtype",
    }


def export_imajev(
    base: Path,
    source: Path,
    output: Path,
    model_id: str = "imajev",
    *,
    merged: bool = False,
) -> dict:
    """Export the decision checkpoint, optionally using already merged model weights."""
    base, source, output = base.resolve(), source.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    if not merged:
        for name, digest in RELEASE_HASHES.get(model_id, {}).items():
            if not (source / name).is_file() or sha256(source / name) != digest:
                raise ValueError(f"imajev release checksum mismatch: {name}")
    required = {"decision_readout.json", READOUT_FILE} if merged else RELEASE_FILES
    missing = sorted(name for name in required if not (source / name).is_file())
    if missing:
        raise ValueError(f"imajev release is missing {', '.join(missing)}")
    binding = json.loads((source / "decision_readout.json").read_text())
    if binding.get("prompt_layout", "standard") != "standard":
        raise ValueError("imajev serving supports the standard prompt layout")
    if binding.get("version") != 1 or set(binding) - {
        "version",
        "codes",
        "prompt_layout",
    }:
        raise ValueError("unsupported imajev decision_readout.json")
    calibrations = [name for name in CALIBRATION_FILES if (source / name).is_file()]
    for name in calibrations:
        try:
            Calibration.load(source / name)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"invalid imajev {name}: {error}") from error
    config = json.loads((base / "config.json").read_text())
    text = config.get("text_config", {})
    if (
        config.get("model_type") != "qwen3_5"
        or text.get("model_type") != "qwen3_5_text"
        or config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]
    ):
        raise ValueError("imajev serving supports dense Qwen3.5 vision-language bases")
    hidden_size = text.get("hidden_size")
    if type(hidden_size) is not int or hidden_size <= 0:
        raise ValueError("invalid imajev hidden size")
    readout = _readout(source, hidden_size)

    index = _index(base, allow_single_file=merged)
    weights = index["weight_map"]
    if merged:
        output.mkdir(parents=True, exist_ok=True)
        for shard in sorted(set(weights.values())):
            _link(base / shard, output / shard)
        lora_metadata = {"lora_merge": "premerged"}
    else:
        lora_metadata = _merge_weights(base, source, output, weights)
    (output / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n"
    )
    config["architectures"] = [IMAJEV_QWEN35_ARCHITECTURE]
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in COPIED_FILES:
        if (base / name).is_file():
            shutil.copy2(base / name, output / name)
    _link(source / READOUT_FILE, output / READOUT_FILE)
    shutil.copy2(source / "decision_readout.json", output / "decision_readout.json")
    for name in calibrations:
        shutil.copy2(source / name, output / name)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True)
    codes = answer_codes(tokenizer, readout.shape[0])
    bound = binding.get("codes")
    if bound != [{"code": code, "token_id": token} for code, token in codes]:
        raise ValueError("the imajev readout's code binding differs from the tokenizer")
    image_token_id = config.get("image_token_id")
    if tokenizer.convert_tokens_to_ids("<|image_pad|>") != image_token_id:
        raise ValueError("imajev tokenizer and config disagree on the image token")

    manifest = {
        "format": FORMAT,
        "architecture": IMAJEV_QWEN35_ARCHITECTURE,
        "prompt_protocol": PROTOCOL,
        "source_repository": model_id,
        "source_checkpoint": str(source),
        "hidden_size": hidden_size,
        "readout_rows": readout.shape[0],
        "codes": [code for code, _ in codes],
        "code_token_ids": [token for _, token in codes],
        "prompt_layout": "standard",
        "image_token_id": image_token_id,
        "max_images": MAX_IMAGES,
        # The release server refuses longer requests by default; --max-model-len raises it.
        "max_length": None,
        "default_max_length": SERVE_MAX_LENGTH,
        "calibrations": calibrations,
        **lora_metadata,
        "files": {
            item.name: sha256(item) for item in output.iterdir() if item.is_file()
        },
    }
    (output / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    verify_imajev(output, full=False)
    return manifest


def verify_imajev(path: Path, *, full: bool = True) -> dict:
    path = path.resolve()
    manifest = json.loads((path / MANIFEST_FILE).read_text())
    if (
        manifest.get("format") != FORMAT
        or manifest.get("architecture") != IMAJEV_QWEN35_ARCHITECTURE
        or manifest.get("prompt_protocol") != PROTOCOL
        or manifest.get("prompt_layout") != "standard"
        or manifest.get("max_images") != MAX_IMAGES
    ):
        raise ValueError("unrecognized imajev checkpoint")
    hidden = manifest.get("hidden_size")
    rows = manifest.get("readout_rows")
    codes, token_ids = manifest.get("codes"), manifest.get("code_token_ids")
    if (
        type(hidden) is not int
        or hidden <= 0
        or rows not in READOUT_ROWS
        or not isinstance(codes, list)
        or not isinstance(token_ids, list)
        or len(codes) != rows
        or len(token_ids) != rows
        or len(set(codes)) != rows
        or len(set(token_ids)) != rows
        or any(not isinstance(code, str) or not code for code in codes)
        or any(type(token) is not int or token < 0 for token in token_ids)
    ):
        raise ValueError("invalid imajev readout codes")
    for name in ("max_length", "default_max_length"):
        value = manifest.get(name)
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"invalid imajev {name}")
    calibrations = manifest.get("calibrations")
    if not isinstance(calibrations, list) or set(calibrations) - set(CALIBRATION_FILES):
        raise ValueError("invalid imajev calibration list")
    config = json.loads((path / "config.json").read_text())
    if config.get("architectures") != [IMAJEV_QWEN35_ARCHITECTURE]:
        raise ValueError("imajev architecture mismatch")
    checked = verify_files(
        path,
        manifest,
        _index(path),
        (
            "config.json",
            "model.safetensors.index.json",
            READOUT_FILE,
            "decision_readout.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            *calibrations,
        ),
        full=full,
    )
    weight = load_file(str(path / READOUT_FILE))
    if (
        set(weight) != {"weight"}
        or tuple(weight["weight"].shape) != (rows, hidden)
        or weight["weight"].dtype != torch.float32
        or not torch.isfinite(weight["weight"]).all()
    ):
        raise ValueError("invalid imajev readout")
    for name in calibrations:
        Calibration.load(path / name)
    return {
        "format": manifest["format"],
        "architecture": manifest["architecture"],
        "checked_files": checked,
        "full": full,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default="imajev")
    args = parser.parse_args()
    manifest = export_imajev(args.base, args.checkpoint, args.output, args.model_id)
    verify_imajev(args.output, full=True)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

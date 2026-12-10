"""CPU tests for the imajev adapter. No GPU, no weights download.

Tests marked ``reference`` compare with the release's own ``vision_decision``
package (prompt, rotations, calibration and answers); they skip unless
``IMAJEV_SOURCE`` names the ``src`` directory of a checkout of
https://github.com/mohit67890/imajev. Only its pure-Python modules are
imported.
"""

import asyncio
import base64
import io
import json
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from vllm_jev import IMAJEV_QWEN35_ARCHITECTURE, imajev
from vllm_jev import imajev_export as ix
from vllm_jev.decision_template import DecisionTemplate

HIDDEN = 8
ROWS = 256
CODES = imajev.CODE_SOURCE[:ROWS]
SPECIALS = {
    "<|endoftext|>": 900,
    "<|im_start|>": 901,
    "<|im_end|>": 902,
    "<|vision_start|>": 903,
    "<|vision_end|>": 904,
    "<|image_pad|>": 905,
    "<|video_pad|>": 906,
    "<think>": 907,
    "</think>": 908,
}
IMAGE_PAD = SPECIALS["<|image_pad|>"]
CODE_IDS = [1000 + i for i in range(ROWS)]
BASE_REVISION = "8" * 40
CALIBRATION = {
    "schema_version": "1.2",
    "calibration_version": "test-cal",
    "temperatures": {
        f"{kind}:{bucket}": 1.5
        for kind in ("boolean", "choice", "ordinal")
        for bucket in ("2", "3-5", "6-10", "11-25", "26-254")
    },
    "photo_only_temperatures": {"boolean:2": 0.5},
}
CALIBRATION["counts"] = {name: 10 for name in CALIBRATION["temperatures"]}
CALIBRATION["photo_only_counts"] = {"boolean:2": 10}


def data_url(width=64, height=48, color=(200, 30, 30), kind="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format=kind)
    subtype = {"PNG": "png", "JPEG": "jpeg", "WEBP": "webp", "GIF": "gif"}[kind]
    return (
        f"data:image/{subtype};base64," + base64.b64encode(buffer.getvalue()).decode()
    )


class FakeTokenizer:
    """Greedy tokens: ChatML specials and answer codes are single tokens, else characters."""

    all_special_tokens = list(SPECIALS)

    def __init__(self):
        self.vocab = {**SPECIALS, **dict(zip(CODES, CODE_IDS))}
        self.names = {token: name for name, token in self.vocab.items()}

    def encode(self, text, add_special_tokens=False):
        ids = []
        while text:
            token = max(
                (item for item in self.vocab if text.startswith(item)),
                key=len,
                default=None,
            )
            if token is None:
                ids.append(ord(text[0]))
                text = text[1:]
            else:
                ids.append(self.vocab[token])
                text = text[len(token) :]
        return ids

    def decode(self, ids):
        return "".join(self.names.get(token, chr(token)) for token in ids)

    def __call__(self, text, add_special_tokens=False):
        if isinstance(text, list):
            return {"input_ids": [self.encode(item) for item in text]}
        return {"input_ids": self.encode(text)}

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token)

    def apply_chat_template(
        self, conversation, tokenize, add_generation_prompt, enable_thinking
    ):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        parts = []
        for message in conversation:
            content = "".join(
                "<|vision_start|><|image_pad|><|vision_end|>"
                if item["type"] == "image"
                else item["text"]
                for item in message["content"]
            )
            parts.append(
                f"<|im_start|>{message['role']}\n{content.strip()}<|im_end|>\n"
            )
        return "".join(parts) + "<|im_start|>assistant\n" + imajev.TEMPLATE_END


class FakeImageProcessor:
    merge_size = 2

    def get_number_of_image_patches(self, height, width, kwargs):
        assert kwargs == {}
        return 4 * max(1, height // 32) * max(1, width // 32)


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.image_processor = FakeImageProcessor()

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **kwargs)


class FakeEngine:
    """vLLM stand-in: expands image placeholders and returns one last state."""

    def __init__(self, processor):
        self.processor = processor
        self.requests = []
        self.states = []

    async def encode(self, prompt, pooling_params, request_id):
        self.requests.append((prompt, pooling_params))
        images = prompt.get("multi_modal_data", {}).get("image", [])
        images = images if isinstance(images, list) else [images]
        counts = iter(
            imajev.image_tokens(self.processor.image_processor, i) for i in images
        )
        ids = []
        for token in prompt["prompt_token_ids"]:
            ids += [token] * (next(counts) if token == IMAGE_PAD else 1)
        generator = torch.Generator().manual_seed(len(self.states))
        state = torch.randn(HIDDEN, generator=generator)
        self.states.append(state)
        yield SimpleNamespace(
            finished=True,
            prompt_token_ids=ids,
            outputs=SimpleNamespace(data=state),
            num_cached_tokens=0,
        )

    async def abort(self, request_id):
        pass


def readout_weight(seed=0):
    return torch.randn(ROWS, HIDDEN, generator=torch.Generator().manual_seed(seed))


def make_service(tmp_path, monkeypatch, rotations=None, calibration=None, **manifest):
    if rotations is None:
        monkeypatch.delenv(imajev.ROTATIONS_ENVIRONMENT, raising=False)
    else:
        monkeypatch.setenv(imajev.ROTATIONS_ENVIRONMENT, str(rotations))
    if calibration is None:
        monkeypatch.delenv(imajev.CALIBRATION_ENVIRONMENT, raising=False)
    else:
        monkeypatch.setenv(imajev.CALIBRATION_ENVIRONMENT, calibration)
    (tmp_path / imajev.MANIFEST_FILE).write_text(
        json.dumps(
            {
                "prompt_protocol": imajev.PROTOCOL,
                "codes": CODES,
                "code_token_ids": CODE_IDS,
                "hidden_size": HIDDEN,
                "max_images": 2,
                "image_token_id": IMAGE_PAD,
                "max_length": None,
                "calibrations": ["calibration.json", "calibration-rot4.json"],
                **manifest,
            }
        )
    )
    for name in ("calibration.json", "calibration-rot4.json"):
        version = name.removesuffix(".json")
        (tmp_path / name).write_text(
            json.dumps({**CALIBRATION, "calibration_version": version})
        )
    save_file({"weight": readout_weight()}, str(tmp_path / imajev.READOUT_FILE))
    processor = FakeProcessor()
    monkeypatch.setattr(
        "transformers.AutoProcessor.from_pretrained", lambda *a, **k: processor
    )
    service = imajev.ImajevService(None, tmp_path, "mohit67890/imajev-4b", 4096)
    service.engine_client = FakeEngine(processor)
    return service, service.engine_client


def request(questions, state=None, images=None, **extra):
    return SimpleNamespace(
        model=None,
        state={} if state is None else state,
        questions=questions,
        images=images,
        videos=None,
        media=None,
        thinking=None,
        **extra,
    )


def run(service, payload):
    return asyncio.run(service.systemone(payload))


def close(actual, expected):
    """Equal structure, with floats equal to rounding."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and list(actual) == list(expected)
        for name in expected:
            close(actual[name], expected[name])
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected)
        for left, right in zip(actual, expected):
            close(left, right)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)
    else:
        assert actual == expected


def test_prompt_follows_the_standard_layout():
    fields, _ = imajev.compile_questions(
        {
            "color": {
                "type": "choice",
                "instructions": "Which field does the photo contradict?",
                "criteria": {"listing.color": None, "none": "the photo agrees"},
            }
        },
        255,
    )
    state = imajev.render_state({"title": "Shoes", "color": "red"})
    assert imajev.prompt_text(state, fields[0], CODES[:3]) == (
        imajev.PREAMBLE + "\n"
        'State: {"color": "red", "title": "Shoes"}\n'
        "Question: Which field does the photo contradict?\n"
        "A: listing.color\n"
        "B: none — the photo agrees\n"
        f"C: {imajev.UNKNOWN_TEXT}"
    )
    # A rotation moves the option texts under fixed codes.
    rotated = imajev.prompt_text(state, fields[0], CODES[:3], offset=1)
    assert rotated.endswith(
        f"A: none — the photo agrees\nB: {imajev.UNKNOWN_TEXT}\nC: listing.color"
    )
    assert imajev.render_state('a "b"') == '"a \\"b\\""'


def test_question_types_compile_like_the_release():
    fields, plan = imajev.compile_questions(
        {
            "urgent": {
                "type": "noul",
                "instructions": {"question": "Is it urgent?", "today": "Monday"},
                "criteria": {"true": "needs action today"},
            },
            "mood": {
                "type": "score",
                "instructions": "Mood?",
                "criteria": ["calm", "angry"],
            },
            "tags": {
                "type": "multi",
                "instructions": "Which apply?",
                "criteria": {"refund": "money back", "bug": None},
                "threshold": 0.4,
            },
        },
        254,
    )
    noul, score, refund, bug = fields
    assert noul.question == "question: Is it urgent?\ntoday: Monday"
    assert noul.values == (True, False)
    assert noul.texts == ("yes — needs action today", "no")
    assert imajev.answer_keys(noul) == ["true", "false", imajev.UNKNOWN]
    assert score.texts == ("0 — calm", "1 — angry")
    assert refund.id == "tags__0" and bug.id == "tags__1"
    assert (
        refund.question
        == "Which apply?\nLabel: refund (money back)\nDoes this label apply?"
    )
    assert bug.question == "Which apply?\nLabel: bug\nDoes this label apply?"
    assert plan == {
        "tags": {
            "labels": [("refund", "tags__0"), ("bug", "tags__1")],
            "threshold": 0.4,
        }
    }


@pytest.mark.parametrize(
    "questions, message",
    [
        ({}, "non-empty"),
        (
            {f"q{i}": {"type": "noul", "instructions": "x"} for i in range(9)},
            "at most 8",
        ),
        ({"q": {"type": "noul"}}, "needs 'instructions'"),
        ({"q": {"type": "noul", "instructions": ""}}, "non-empty"),
        ({"q": {"type": "locate", "instructions": "x"}}, "unsupported type"),
        (
            {"q": {"type": "choice", "instructions": "x", "criteria": {"a": None}}},
            "2 to 254",
        ),
        (
            {
                "q": {
                    "type": "choice",
                    "instructions": "x",
                    "criteria": {str(i): None for i in range(255)},
                }
            },
            "2 to 254",
        ),
        (
            {
                "q": {
                    "type": "choice",
                    "instructions": "x",
                    "criteria": {"__unknown__": None, "b": None},
                }
            },
            "reserved",
        ),
        ({"q": {"type": "score", "instructions": "x", "criteria": ["one"]}}, "2 to 10"),
        (
            {"q": {"type": "score", "instructions": "x", "criteria": ["a", None]}},
            "level",
        ),
        ({"q": {"type": "noul", "instructions": "x" * 2001}}, "question"),
        ({"1q": {"type": "noul", "instructions": "x"}}, "start with a letter"),
        (
            {
                "q": {
                    "type": "multi",
                    "instructions": "x",
                    "criteria": {"a": None},
                    "threshold": 2,
                }
            },
            "threshold",
        ),
        (
            {
                "q": {"type": "multi", "instructions": "x", "criteria": {"a": None}},
                "q__0": {"type": "noul", "instructions": "x"},
            },
            "collides",
        ),
    ],
)
def test_invalid_questions_are_rejected(questions, message):
    with pytest.raises(ValueError, match=message):
        imajev.compile_questions(questions, 254)


def test_extended_readout_takes_255_options():
    criteria = {str(i): None for i in range(255)}
    fields, _ = imajev.compile_questions(
        {"q": {"type": "choice", "instructions": "x", "criteria": criteria}}, 255
    )
    assert len(imajev.answer_keys(fields[0])) == 256


def test_single_pass_breaks_ties_by_token_id_and_rotations_average():
    logits, selected = imajev.decide([(0, [1.0, 2.0, 2.0])], [7, 9, 5])
    assert logits == [1.0, 2.0, 2.0] and selected == 2
    passes = [(0, [3.0, 1.0, 0.0]), (1, [0.5, 0.0, 2.0])]
    averaged, selected = imajev.decide(passes, [7, 9, 5])

    def log_softmax(values):
        top = max(values)
        norm = top + math.log(sum(math.exp(v - top) for v in values))
        return [v - norm for v in values]

    first, second = log_softmax(passes[0][1]), log_softmax(passes[1][1])
    # Offset 1 shows answer i at position i - 1.
    expected = [(first[i] + second[(i - 1) % 3]) / 2 for i in range(3)]
    assert averaged == pytest.approx(expected)
    assert selected == 0
    assert imajev.cyclic_offsets(3, 4) == [0, 1, 2]
    assert imajev.cyclic_offsets(11, 4) == [0, 2, 5, 8]


def test_calibration_buckets_photo_only_and_offsets():
    calibration = imajev.Calibration(CALIBRATION)
    raw = [2.0, 0.0, 1.0]
    probabilities, selected, version = calibration.apply(
        "boolean", raw, 0, image=False, photo_only=False
    )
    assert probabilities == pytest.approx(imajev.softmax(raw, 1.5))
    assert (selected, version) == (0, "test-cal")
    photo, _, _ = calibration.apply("boolean", raw, 0, image=True, photo_only=True)
    assert photo == pytest.approx(imajev.softmax(raw, 0.5))
    # An unknown offset applies to text-only requests and may move the answer.
    shifted = imajev.Calibration({**CALIBRATION, "unknown_offsets": {"boolean:2": 3.0}})
    _, selected, _ = shifted.apply("boolean", raw, 0, image=False, photo_only=False)
    assert selected == 2
    _, selected, _ = shifted.apply("boolean", raw, 0, image=True, photo_only=False)
    assert selected == 0
    # A bucket the file lacks stays uncalibrated.
    partial = imajev.Calibration(
        {
            "schema_version": "1.0",
            "calibration_version": "partial",
            "temperatures": {"choice:2": 2.0},
            "counts": {"choice:2": 3},
        }
    )
    probabilities, _, version = partial.apply(
        "ordinal", raw, 0, image=False, photo_only=False
    )
    assert probabilities == pytest.approx(imajev.softmax(raw)) and version is None
    assert imajev.bucket("choice", 255) == "choice:26-254"
    for broken in (
        {**CALIBRATION, "schema_version": "2.0"},
        {**CALIBRATION, "temperatures": {**CALIBRATION["temperatures"], "choice:2": 0}},
        {**CALIBRATION, "counts": {}},
        {**CALIBRATION, "photo_only_counts": None},
    ):
        with pytest.raises(ValueError):
            imajev.Calibration(broken)


def test_answers_follow_the_release_shapes():
    fields, plan = imajev.compile_questions(
        {
            "team": {
                "type": "choice",
                "instructions": "Team?",
                "criteria": {"billing": None, "support": None},
            },
            "tags": {
                "type": "multi",
                "instructions": "Tags?",
                "criteria": {"a": None, "b": None},
            },
            "urgent": {"type": "noul", "instructions": "Urgent?"},
            "mood": {
                "type": "score",
                "instructions": "Mood?",
                "criteria": ["calm", "angry"],
            },
        },
        254,
    )
    decisions = [
        imajev.Decision([0.6, 0.2, 0.2], False, "v"),
        imajev.Decision([0.7, 0.2, 0.1], False, None),
        imajev.Decision([0.1, 0.1, 0.8], True, None),
        imajev.Decision([0.5, 0.3, 0.2], False, None),
        imajev.Decision([0.25, 0.5, 0.25], False, None),
    ]
    result = imajev.answers(fields, decisions, plan)
    assert list(result) == ["team", "tags", "urgent", "mood"]
    team = result["team"]
    assert team["choice"] == "billing" and team["calibration_version"] == "v"
    assert team["probabilities"] == pytest.approx({"billing": 0.75, "support": 0.25})
    assert team["confidence"] == pytest.approx(0.5 * 0.8)
    assert team["unknown_probability"] == pytest.approx(0.2)
    tags = result["tags"]
    assert tags["probabilities"] == pytest.approx({"a": 0.75, "b": 0.5})
    assert tags["labels"] == ["a"] and tags["abstained"] is False
    assert tags["unknown_probabilities"] == pytest.approx({"a": 0.1, "b": 0.8})
    assert result["urgent"]["noul"] == pytest.approx(0.6)
    mood = result["mood"]
    assert mood["score"] == pytest.approx(2 / 3)
    assert mood["legend"] == {"0": "calm", "1": "angry"}


def test_service_scores_every_option_order(tmp_path, monkeypatch):
    service, engine = make_service(tmp_path, monkeypatch)
    payload = request(
        {
            "team": {
                "type": "choice",
                "instructions": "Team?",
                "criteria": {"billing": None, "support": None, "sales": None},
            },
            "urgent": {"type": "noul", "instructions": "Urgent?"},
        },
        state={"ticket": "My card was charged twice."},
    )
    body = run(service, payload)
    # 4 answers with unknown take 4 orders; a noul's 3 answers take 3.
    assert len(engine.requests) == 7 and body["metadata"]["sequences"] == 7
    salts = {prompt["cache_salt"] for prompt, _ in engine.requests}
    assert len(salts) == 1
    assert all(params.task == "embed" for _, params in engine.requests)
    first = FakeTokenizer().encode(
        FakeTokenizer().apply_chat_template(
            imajev.messages(
                imajev.prompt_text(
                    imajev.render_state(payload.state),
                    imajev.compile_questions(payload.questions, 255)[0][0],
                    CODES[:4],
                ),
                0,
            ),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    assert engine.requests[0][0]["prompt_token_ids"] == first
    # The answers equal the readout of the returned states, averaged over orders.
    weight = readout_weight()
    passes = [
        (offset, (engine.states[i] @ weight[:4].T).tolist())
        for i, offset in enumerate([0, 1, 2, 3])
    ]
    raw, _ = imajev.decide(passes, CODE_IDS[:4])
    expected = imajev.softmax(raw, 1.5)
    known = sum(expected[:3])
    assert body["answers"]["team"]["probabilities"] == pytest.approx(
        dict(zip(["billing", "support", "sales"], [p / known for p in expected[:3]]))
    )
    assert body["answers"]["team"]["calibration_version"] == "calibration-rot4"
    assert body["answers"]["urgent"]["type"] == "noul"


def test_single_pass_and_calibration_choices(tmp_path, monkeypatch):
    service, engine = make_service(tmp_path, monkeypatch, rotations=1)
    body = run(
        service, request({"q": {"type": "noul", "instructions": "Yes?"}}, state="text")
    )
    assert len(engine.requests) == 1
    assert body["answers"]["q"]["calibration_version"] == "calibration"
    service, _ = make_service(tmp_path, monkeypatch, calibration="none")
    body = run(service, request({"q": {"type": "noul", "instructions": "Yes?"}}))
    assert "calibration_version" not in body["answers"]["q"]
    custom = tmp_path / "fitted.json"
    custom.write_text(json.dumps({**CALIBRATION, "calibration_version": "fitted"}))
    service, _ = make_service(tmp_path, monkeypatch, calibration=str(custom))
    body = run(service, request({"q": {"type": "noul", "instructions": "Yes?"}}))
    assert body["answers"]["q"]["calibration_version"] == "fitted"
    with pytest.raises(ValueError, match="modality"):
        make_service(tmp_path, monkeypatch, calibration="modality")
    with pytest.raises(ValueError, match="positive integer"):
        make_service(tmp_path, monkeypatch, rotations=0)


def test_images_come_first_and_expand_in_vllm(tmp_path, monkeypatch):
    service, engine = make_service(tmp_path, monkeypatch, rotations=1)
    embedded = data_url(64, 64, (0, 0, 200), "JPEG")
    payload = request(
        {"q": {"type": "noul", "instructions": "Same item?"}},
        state={"photo": embedded, "note": "returned"},
        images=[data_url(96, 64)],
    )
    body = run(service, payload)
    prompt = engine.requests[0][0]
    ids = prompt["prompt_token_ids"]
    assert ids.count(IMAGE_PAD) == 2
    text = FakeTokenizer().decode(ids)
    assert text.index("<|image_pad|>") < text.index(imajev.PREAMBLE)
    images = prompt["multi_modal_data"]["image"]
    assert [image.size for image in images] == [(96, 64), (64, 64)]
    assert "mm_processor_kwargs" not in prompt
    assert '"photo": "[image 1]"' in text
    # 96 x 64 and 64 x 64 pixels give 6 and 4 image tokens.
    assert body["usage"]["input_tokens"] == len(ids) - 2 + 6 + 4
    # A photo with an empty state takes the photo-only temperature.
    service, engine = make_service(tmp_path, monkeypatch, rotations=1)
    body = run(
        service,
        request({"q": {"type": "noul", "instructions": "x"}}, images=[data_url()]),
    )
    raw = (engine.states[0] @ readout_weight()[:3].T).tolist()
    probabilities = imajev.softmax(raw, 0.5)
    assert body["answers"]["q"]["noul"] == pytest.approx(
        probabilities[0] + 0.5 * probabilities[2]
    )


@pytest.mark.parametrize(
    "change, message",
    [
        ({"images": [data_url()] * 3}, "at most 2 images"),
        ({"images": ["data:image/png,abc"]}, "base64"),
        ({"images": [data_url(kind="GIF")]}, "JPEG, PNG, and WebP"),
        ({"images": "data:image/png;base64,AA=="}, "list"),
        ({"videos": ["x"]}, "not videos"),
        ({"thinking": {"mode": "auto"}}, "think"),
        ({"model": "other"}, "not loaded"),
        ({"state": {"x": float("nan")}}, "finite"),
        ({"state": {"x": "y" * imajev.MAX_STATE_BYTES}}, "exceeds"),
        (
            {"state": {"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": {"i": 1}}}}}}}}}},
            "nesting",
        ),
        (
            {"questions": {"q": {"type": "noul", "instructions": "<|image_pad|>"}}},
            "reserved",
        ),
    ],
)
def test_invalid_requests_run_nothing(tmp_path, monkeypatch, change, message):
    service, engine = make_service(tmp_path, monkeypatch)
    payload = request({"q": {"type": "noul", "instructions": "x"}})
    for name, value in change.items():
        setattr(payload, name, value)
    with pytest.raises(ValueError, match=message):
        run(service, payload)
    assert engine.requests == []


def test_thinking_off_is_the_single_pass(tmp_path, monkeypatch):
    service, engine = make_service(tmp_path, monkeypatch, rotations=1)
    payload = request({"q": {"type": "noul", "instructions": "x"}})
    payload.thinking = {"mode": "off"}
    run(service, payload)
    assert len(engine.requests) == 1


def test_overlong_requests_are_not_truncated(tmp_path, monkeypatch):
    service, engine = make_service(tmp_path, monkeypatch, max_length=300)
    with pytest.raises(ValueError, match="nothing was truncated"):
        run(
            service,
            request({"q": {"type": "noul", "instructions": "x"}}, state="y" * 400),
        )
    assert engine.requests == []


def test_context_order_moves_blocks_after_the_preamble(tmp_path, monkeypatch):
    monkeypatch.setattr(
        imajev,
        "current_template",
        lambda: DecisionTemplate(
            {"context_order": ["instructions", "criteria", "state"]}
        ),
    )
    service, engine = make_service(tmp_path, monkeypatch, rotations=1)
    run(service, request({"q": {"type": "noul", "instructions": "Why?"}}, state="s"))
    text = FakeTokenizer().decode(engine.requests[0][0]["prompt_token_ids"])
    assert text.index(imajev.PREAMBLE) < text.index("Question: Why?")
    assert (
        text.index("Question: Why?") < text.index("A: yes") < text.index('State: "s"')
    )


def make_base(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    first = {
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(
            4, HIDDEN, generator=torch.Generator().manual_seed(1)
        ).bfloat16(),
        "model.language_model.embed_tokens.weight": torch.ones(4, HIDDEN).bfloat16(),
    }
    second = {"model.visual.patch_embed.proj.weight": torch.ones(2, 2).bfloat16()}
    save_file(first, str(path / "model-00001-of-00002.safetensors"))
    save_file(second, str(path / "model-00002-of-00002.safetensors"))
    (path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    **{name: "model-00001-of-00002.safetensors" for name in first},
                    **{name: "model-00002-of-00002.safetensors" for name in second},
                }
            }
        )
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "image_token_id": IMAGE_PAD,
                "text_config": {"model_type": "qwen3_5_text", "hidden_size": HIDDEN},
            }
        )
    )
    for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        (path / name).write_text("{}")
    return path


def make_release(path: Path, rows=ROWS, **binding):
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "/workspace/hf/hub/models--Qwen--Qwen3.5-4B"
                f"/snapshots/{BASE_REVISION}",
                "peft_type": "LORA",
                "r": 2,
                "lora_alpha": 4.0,
                "bias": "none",
                "target_modules": ".*language_model.*\\.(up_proj)",
            }
        )
    )
    generator = torch.Generator().manual_seed(2)
    prefix = "base_model.model.model.language_model.layers.0.mlp.up_proj"
    save_file(
        {
            f"{prefix}.lora_A.weight": torch.randn(2, HIDDEN, generator=generator),
            f"{prefix}.lora_B.weight": torch.randn(4, 2, generator=generator),
        },
        str(path / "adapter_model.safetensors"),
    )
    save_file({"weight": readout_weight()[:rows]}, str(path / imajev.READOUT_FILE))
    (path / "decision_readout.json").write_text(
        json.dumps(
            {
                "version": 1,
                "codes": [
                    {"code": code, "token_id": token}
                    for code, token in zip(CODES[:rows], CODE_IDS)
                ],
                **binding,
            }
        )
    )
    (path / "calibration.json").write_text(json.dumps(CALIBRATION))
    # The MLX copy beside the PEFT files is not exported.
    (path / "mlx").mkdir(exist_ok=True)
    (path / "mlx" / "adapters.safetensors").write_text("")
    return path


@pytest.fixture
def fake_tokenizer(monkeypatch):
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeTokenizer()
    )


def test_export_merges_the_lora_and_keeps_the_readout(tmp_path, fake_tokenizer):
    base = make_base(tmp_path / "base")
    source = make_release(tmp_path / "release")
    output = tmp_path / "out"
    manifest = ix.export_imajev(base, source, output, "local-imajev")
    assert manifest["architecture"] == IMAJEV_QWEN35_ARCHITECTURE
    assert manifest["prompt_protocol"] == imajev.PROTOCOL
    assert manifest["codes"] == CODES and manifest["code_token_ids"] == CODE_IDS
    assert manifest["foundation_repository"] == "Qwen/Qwen3.5-4B"
    assert manifest["foundation_revision"] == BASE_REVISION
    assert manifest["calibrations"] == ["calibration.json"]
    assert manifest["max_length"] is None
    assert manifest["default_max_length"] == imajev.SERVE_MAX_LENGTH
    config = json.loads((output / "config.json").read_text())
    assert config["architectures"] == [IMAJEV_QWEN35_ARCHITECTURE]
    assert "is_causal" not in config
    name = "model.language_model.layers.0.mlp.up_proj.weight"
    original = load_file(str(base / "model-00001-of-00002.safetensors"))[name]
    adapter = load_file(str(source / "adapter_model.safetensors"))
    prefix = "base_model.model.model.language_model.layers.0.mlp.up_proj"
    delta = adapter[f"{prefix}.lora_B.weight"] @ adapter[f"{prefix}.lora_A.weight"]
    merged = load_file(str(output / "model-00001-of-00002.safetensors"))[name]
    assert merged.dtype == torch.bfloat16
    assert torch.equal(merged, (original.float() + delta * 2.0).bfloat16())
    readout = imajev.READOUT_FILE
    assert (output / readout).stat().st_ino == (source / readout).stat().st_ino
    assert (output / "model-00002-of-00002.safetensors").stat().st_ino == (
        base / "model-00002-of-00002.safetensors"
    ).stat().st_ino
    assert not (output / "mlx").exists()
    from vllm_jev.checkpoint import verify

    assert verify(output, full=True)["format"] == imajev.FORMAT


def test_export_keeps_a_255_code_readout(tmp_path, fake_tokenizer):
    manifest = ix.export_imajev(
        make_base(tmp_path / "base"),
        make_release(tmp_path / "release", rows=255),
        tmp_path / "out",
    )
    assert manifest["readout_rows"] == 255 and len(manifest["codes"]) == 255


def _edit(path, **fields):
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


@pytest.mark.parametrize(
    "change, message",
    [
        (
            lambda p: _edit(p / "decision_readout.json", prompt_layout="compact"),
            "standard",
        ),
        (
            lambda p: _edit(
                p / "decision_readout.json",
                codes=[{"code": "B", "token_id": 1001}] * ROWS,
            ),
            "code binding",
        ),
        (lambda p: _edit(p / "adapter_config.json", use_dora=True), "adapter type"),
        (
            lambda p: _edit(
                p / "adapter_config.json", base_model_name_or_path="Qwen/Qwen3.5-4B"
            ),
            "pinned",
        ),
        (lambda p: _edit(p / "calibration.json", schema_version="9"), "calibration"),
        (
            lambda p: save_file(
                {"weight": torch.ones(3, HIDDEN)}, str(p / imajev.READOUT_FILE)
            ),
            "readout",
        ),
        (lambda p: (p / "decision_readout.json").unlink(), "missing"),
        (
            lambda p: save_file(
                {
                    "base_model.model.model.language_model.layers.0.mlp.up_proj"
                    ".lora_magnitude_vector": torch.ones(4)
                },
                str(p / "adapter_model.safetensors"),
            ),
            "adapter tensors",
        ),
        (
            lambda p: save_file(
                {
                    "base_model.model.model.visual.blocks.0.lora_A.weight": torch.ones(
                        2, 2
                    ),
                    "base_model.model.model.visual.blocks.0.lora_B.weight": torch.ones(
                        2, 2
                    ),
                },
                str(p / "adapter_model.safetensors"),
            ),
            "language model",
        ),
    ],
)
def test_export_rejects_other_layouts(tmp_path, fake_tokenizer, change, message):
    base = make_base(tmp_path / "base")
    source = make_release(tmp_path / "release")
    change(source)
    with pytest.raises(ValueError, match=message):
        ix.export_imajev(base, source, tmp_path / "out")


def test_export_rejects_another_base(tmp_path, fake_tokenizer):
    base = make_base(tmp_path / "base")
    _edit(base / "config.json", model_type="qwen3_5_moe")
    with pytest.raises(ValueError, match="dense Qwen3.5"):
        ix.export_imajev(base, make_release(tmp_path / "release"), tmp_path / "out")


def test_pinned_release_is_checked_like_a_download(tmp_path, fake_tokenizer):
    assert set(ix.MODELS) == set(ix.RELEASE_HASHES)
    for model_id in ix.MODELS:
        with pytest.raises(ValueError, match="checksum mismatch"):
            ix.export_imajev(
                make_base(tmp_path / "base"),
                make_release(tmp_path / "release"),
                tmp_path / "out",
                model_id,
            )


def downloads(monkeypatch, base, source):
    from vllm_jev import native_models

    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(base if kwargs["repo_id"] == "Qwen/Qwen3.5-4B" else source)

    monkeypatch.setattr(native_models, "snapshot_download", download)
    return calls


def test_local_release_is_prepared_once(tmp_path, monkeypatch, fake_tokenizer):
    from vllm_jev import native_models

    base = make_base(tmp_path / "base")
    source = make_release(tmp_path / "release")
    calls = downloads(monkeypatch, base, source)
    output = native_models.prepare_local(source, tmp_path / "workspace")
    manifest = json.loads((output / imajev.MANIFEST_FILE).read_text())
    assert manifest["source_repository"] == str(source.resolve())
    assert [(c["repo_id"], c["revision"]) for c in calls] == [
        ("Qwen/Qwen3.5-4B", BASE_REVISION)
    ]
    assert calls[0]["allow_patterns"] == ix.BASE_FILES
    assert native_models.prepare_local(source, tmp_path / "workspace") == output
    with pytest.raises(ValueError, match="uses imajev_readout_v1"):
        native_models.prepare_local(
            source, tmp_path / "workspace", "d3_code_readout_v1"
        )


def test_hub_release_downloads_the_adapter_and_its_base(
    tmp_path, monkeypatch, fake_tokenizer
):
    from vllm_jev import native_models

    base = make_base(tmp_path / "base")
    source = make_release(tmp_path / "release")
    calls = downloads(monkeypatch, base, source)
    siblings = [
        SimpleNamespace(rfilename=name)
        for name in (*native_models.IMAJEV_FILES, "mlx/adapters.safetensors")
    ]
    monkeypatch.setattr(
        native_models,
        "HfApi",
        lambda: SimpleNamespace(
            model_info=lambda *a, **k: SimpleNamespace(sha="f" * 40, siblings=siblings)
        ),
    )
    output = native_models.prepare("someone/imajev-like", tmp_path / "workspace")
    manifest = json.loads((output / imajev.MANIFEST_FILE).read_text())
    assert manifest["source_repository"] == "someone/imajev-like"
    assert manifest["source_revision"] == "f" * 40
    assert calls[0]["allow_patterns"] == ix.SOURCE_FILES
    assert calls[0]["revision"] == "f" * 40
    assert (calls[1]["repo_id"], calls[1]["revision"]) == (
        "Qwen/Qwen3.5-4B",
        BASE_REVISION,
    )
    # A cached checkpoint is reused without downloads and keeps its protocol.
    calls.clear()
    assert (
        native_models.prepare("someone/imajev-like", tmp_path / "workspace") == output
    )
    assert calls == []
    for protocol in ("d3_code_readout_v1", "pplx_joint_readout_v4"):
        with pytest.raises(ValueError, match="uses imajev_readout_v1"):
            native_models.prepare(
                "someone/imajev-like", tmp_path / "workspace", protocol
            )


def serve(monkeypatch, *arguments, prepare=None):
    from vllm_jev import cli

    calls = {}
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    monkeypatch.setattr(
        cli.subprocess, "run", prepare or (lambda *args, **kwargs: None)
    )
    monkeypatch.setattr(
        cli.os,
        "execvpe",
        lambda executable, argv, env: calls.update(argv=argv, env=env),
    )
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli.sys, "argv", ["vllm-jev", "serve", *arguments])
    cli.main()
    return calls


@pytest.mark.parametrize("single_file", [True, False])
def test_cli_serves_premerged_imajev_offline(
    tmp_path, monkeypatch, fake_tokenizer, single_file
):
    from vllm_jev import native_models

    source = make_base(tmp_path / "merged")
    make_release(source)
    if single_file:
        (source / "adapter_config.json").unlink()
        (source / "adapter_model.safetensors").unlink()
        tensors = {}
        for shard in source.glob("model-*.safetensors"):
            tensors.update(load_file(shard))
            shard.unlink()
        (source / "model.safetensors.index.json").unlink()
        weight_file = source / "model.safetensors"
        save_file(tensors, weight_file)
    else:
        weight_file = source / "model-00001-of-00002.safetensors"

    workspace = tmp_path / "workspace"
    expected = native_models.local_checkpoint(source, workspace)

    def run_prepare(*args, **kwargs):
        command = args[0]
        assert command[1:4] == ["-m", "vllm_jev.native_models", str(source)]
        native_models.prepare_local(source, workspace, command[-1])

    def unexpected_download(**kwargs):
        pytest.fail(f"premerged weights must be loaded locally: {kwargs}")

    monkeypatch.setattr(native_models, "snapshot_download", unexpected_download)
    protocol_args = [] if single_file else ["--protocol", imajev.PROTOCOL]
    argv = serve(
        monkeypatch,
        str(source),
        "--workspace",
        str(workspace),
        *protocol_args,
        prepare=run_prepare,
    )["argv"]

    assert str(expected) in argv and "--pooler-config" in argv
    manifest = json.loads((expected / imajev.MANIFEST_FILE).read_text())
    assert manifest["lora_merge"] == "premerged"
    assert manifest["calibrations"] == ["calibration.json"]
    assert (expected / weight_file.name).read_bytes() == weight_file.read_bytes()
    assert not (source / imajev.MANIFEST_FILE).exists()
    assert native_models.prepare_local(source, workspace) == expected

    tensors = {
        name: torch.zeros_like(weight)
        for name, weight in load_file(weight_file).items()
    }
    replacement = tmp_path / weight_file.name
    save_file(tensors, replacement)
    assert replacement.stat().st_size == weight_file.stat().st_size
    replacement.replace(weight_file)
    refreshed = native_models.prepare_local(source, workspace)
    assert refreshed != expected
    assert (refreshed / weight_file.name).read_bytes() == weight_file.read_bytes()


def test_cli_serves_imajev_with_causal_last_state_pooling(
    tmp_path, monkeypatch, fake_tokenizer
):
    base = make_base(tmp_path / "base")
    output = tmp_path / "checkpoint"
    ix.export_imajev(base, make_release(tmp_path / "release"), output, "local-imajev")
    calls = serve(monkeypatch, str(output))
    argv = calls["argv"]
    assert "VLLM_USE_V2_MODEL_RUNNER" not in calls["env"]
    assert argv[argv.index("--max-model-len") + 1] == str(imajev.SERVE_MAX_LENGTH + 1)
    assert "--enable-prefix-caching" in argv
    assert argv[argv.index("--mamba-cache-mode") + 1] == "align"
    assert json.loads(argv[argv.index("--pooler-config") + 1]) == {
        "task": "embed",
        "seq_pooling_type": "LAST",
    }
    assert json.loads(argv[argv.index("--limit-mm-per-prompt") + 1]) == {
        "image": 2,
        "video": 0,
    }
    assert argv[argv.index("--served-model-name") + 1] == "local-imajev"


def test_endpoint_serves_imajev_checkpoints_with_their_service(tmp_path, monkeypatch):
    pytest.importorskip("vllm")
    from vllm_jev.endpoint import JevEndpointPlugin

    (tmp_path / imajev.MANIFEST_FILE).write_text(json.dumps({}))
    built = []

    class Recording:
        label = "imajev"

        def __init__(self, engine, path, model_id, max_length, **kwargs):
            built.append((model_id, max_length))

    monkeypatch.setattr(imajev, "ImajevService", Recording)
    engine = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4097))
    state = SimpleNamespace()
    args = SimpleNamespace(model=str(tmp_path), served_model_name=None)
    asyncio.run(JevEndpointPlugin().init_state(engine, state, args))
    assert isinstance(state.vllm_imajev_service, Recording)
    assert built == [("imajev", 4096)]


@pytest.fixture
def reference(monkeypatch):
    """The release's ``vision_decision`` package (pure-Python modules only)."""
    source = os.environ.get("IMAJEV_SOURCE")
    if not source or not (Path(source) / "vision_decision" / "scoring.py").is_file():
        pytest.skip("IMAJEV_SOURCE is not set")
    monkeypatch.syspath_prepend(source)
    for name in [name for name in sys.modules if name.startswith("vision_decision")]:
        monkeypatch.delitem(sys.modules, name)
    from vision_decision import calibration, jev_api, scoring

    return SimpleNamespace(calibration=calibration, jev_api=jev_api, scoring=scoring)


PAYLOADS = [
    {
        "state": {"listing": {"title": "Men's suede boat shoes", "color": "red"}},
        "questions": {
            "field": {
                "type": "choice",
                "instructions": "Which field of `listing` does this photo contradict?",
                "criteria": {
                    "listing.color": None,
                    "none of these": "the photo agrees",
                },
            },
            "matches": {
                "type": "noul",
                "instructions": "The photo matches `listing.color`.",
            },
        },
    },
    {
        "state": "Ticket: «charged twice» — ünïcode\n\ttabs",
        "questions": {
            "dept": {
                "type": "choice",
                "instructions": {"question": "Route it", "today": "Mon"},
                "criteria": {
                    f"team{i}": {"what": f"t{i}", "not_for": ["x"]} for i in range(12)
                },
            },
            "level": {
                "type": "score",
                "instructions": "Frustration",
                "criteria": ["calm", "annoyed", "angry"],
            },
            "tags": {
                "type": "multi",
                "instructions": "Tags",
                "criteria": {"bug": None, "refund": "money"},
            },
            "yn": {
                "type": "noul",
                "instructions": "Urgent?",
                "criteria": {"true": "today", "false": "later"},
            },
        },
    },
    {
        "state": [1, 2.5, None, True],
        "questions": {"q": {"type": "noul", "instructions": ["a", "b"]}},
    },
]


@pytest.mark.reference
@pytest.mark.parametrize("payload", PAYLOADS)
@pytest.mark.parametrize("rotations", [1, 4])
def test_prompts_and_answers_equal_the_release(reference, payload, rotations):
    scoring, jev_api, calibration = (
        reference.scoring,
        reference.jev_api,
        reference.calibration,
    )
    upstream, plan = jev_api.to_request_with_plan(payload, max_options=255)
    fields, mine_plan = imajev.compile_questions(payload["questions"], 255)
    state = imajev.normalize_state(payload["state"])
    assert upstream.state == state
    assert {k: [tuple(x) for x in v["labels"]] for k, v in plan.items()} == {
        k: v["labels"] for k, v in mine_plan.items()
    }
    cal = calibration.TemperatureCalibrator.from_dict(CALIBRATION)
    ours = imajev.Calibration(CALIBRATION)
    rng = random.Random(len(json.dumps(payload)) + rotations)
    results, decisions = [], []
    for original, field in zip(upstream.fields, fields):
        header, choices, texts = scoring.compile_question(original, upstream.state)
        codes = CODES[: len(choices)]
        assert [scoring.key(value) for value, _ in choices] == imajev.answer_keys(field)
        passes = []
        for offset in scoring.cyclic_offsets(len(choices), rotations):
            expected = header + "\n".join(
                f"{code}: {text}"
                for code, text in zip(codes, scoring.rotate(texts, offset))
            )
            assert (
                imajev.prompt_text(imajev.render_state(state), field, codes, offset)
                == expected
            )
            passes.append((offset, [rng.uniform(-4, 4) for _ in choices]))
        ids = CODE_IDS[: len(choices)]
        result = (
            scoring.result_from_logits(choices, passes[0][1], token_ids=ids)
            if len(passes) == 1
            else scoring.combine_rotations(choices, passes)
        )
        results.append(
            cal.calibrate_result(result, original.type, len(choices) - 1, image=False)
        )
        raw, selected = imajev.decide(passes, ids)
        probabilities, selected, version = ours.apply(
            field.kind, raw, selected, image=False, photo_only=False
        )
        decisions.append(
            imajev.Decision(probabilities, selected == len(raw) - 1, version)
        )
    expected = jev_api.to_response(upstream, results, model="m", plan=plan)["answers"]
    actual = imajev.answers(fields, decisions, mine_plan)
    close(actual, expected)

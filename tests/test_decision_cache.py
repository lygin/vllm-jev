"""Decider prefix-cache reads with an engine that returns only uncached states."""

import asyncio
import json
import string
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from vllm_jev.decision import DecisionService

HIDDEN = 8
LABELS = list("ABCDEFGHIJ")
STATE = "The order shipped yesterday but has not arrived; the customer is upset."
QUESTIONS = {
    "intent": {
        "type": "choice",
        "instructions": "Which team handles this?",
        "criteria": {"ship": "Shipping", "after": "Returns", "other": "Other"},
    },
    "upset": {"type": "noul", "instructions": "Is the customer upset?"},
    "severity": {
        "type": "score",
        "instructions": "How severe is it?",
        "criteria": ["low", "medium", "high"],
    },
}


def char_tokenizer(path):
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {token: i for i, token in enumerate(["[UNK]", *string.printable])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    fast.save_pretrained(path)
    return fast


class Engine:
    """vLLM stand-in: LAST pooling returns one row; a cache read drops the prefix."""

    def __init__(self, cached):
        self.cached = cached
        self.requests = []
        self.salted = []

    async def encode(self, prompt, pooling_params, request_id):
        self.requests.append(pooling_params)
        self.salted.append("cache_salt" in prompt)
        ids = prompt["prompt_token_ids"]
        rows = [
            torch.randn(HIDDEN, generator=torch.Generator().manual_seed(t * 7919 + i))
            for i, t in enumerate(ids)
        ]
        cached = 0 if pooling_params.skip_reading_prefix_cache else self.cached
        if pooling_params.task == "embed":
            data = rows[-1]
        else:
            data = torch.stack(rows)[cached:]
        yield SimpleNamespace(
            finished=True,
            prompt_token_ids=ids,
            num_cached_tokens=cached,
            outputs=SimpleNamespace(data=data),
        )

    async def abort(self, request_id):
        pass


BLOCK = 8


class SharingEngine(Engine):
    """vLLM stand-in with a content-keyed, block-aligned prefix cache.

    Blocks are keyed on the prompt tokens alone, the way vLLM hashes them once
    no ``cache_salt`` is set. A row looks up only the blocks committed before
    it started, so rows submitted together cannot see each other's prefixes,
    while rows of a later request see everything an earlier one committed.
    """

    def __init__(self):
        super().__init__(cached=0)
        self.hits = []
        self.committed = set()

    def _hit(self, salt, ids, committed):
        limit = min(len(ids) - 1, len(ids) // BLOCK * BLOCK)
        hit = 0
        for end in range(BLOCK, limit + 1, BLOCK):
            if (salt, tuple(ids[:end])) in committed:
                hit = end
        return hit

    async def encode(self, prompt, pooling_params, request_id):
        self.requests.append(pooling_params)
        self.salted.append("cache_salt" in prompt)
        ids = prompt["prompt_token_ids"]
        salt = prompt.get("cache_salt", "")
        hit = (
            0
            if pooling_params.skip_reading_prefix_cache
            else self._hit(salt, ids, frozenset(self.committed))
        )
        self.hits.append(hit)
        rows = [
            torch.randn(HIDDEN, generator=torch.Generator().manual_seed(t * 7919 + i))
            for i, t in enumerate(ids)
        ]
        try:
            # Let every concurrently submitted row reach its lookup before any
            # of them commits, which is how one engine batch behaves.
            for _ in range(3):
                await asyncio.sleep(0)
            if pooling_params.task == "embed":
                data = rows[-1]
            else:
                data = torch.stack(rows)[hit:]
            yield SimpleNamespace(
                finished=True,
                prompt_token_ids=ids,
                num_cached_tokens=hit,
                outputs=SimpleNamespace(data=data),
            )
        finally:
            # vLLM commits a request's blocks as it finishes, so rows submitted
            # at the same moment cannot see each other's prefixes.
            for end in range(BLOCK, len(ids) // BLOCK * BLOCK + 1, BLOCK):
                self.committed.add((salt, tuple(ids[:end])))


def service(tmp_path, engine, protocol="decider_slot_v1"):
    tokenizer = char_tokenizer(tmp_path)
    (tmp_path / "decision_manifest.json").write_text(
        json.dumps(
            {
                "prompt_protocol": protocol,
                "hidden_size": HIDDEN,
                "max_length": 4096,
                "max_options": 255,
                "temperature": 1.0,
                "temperatures": {"noul": 0.5},
                "isolated_levels": False,
                "labels": LABELS,
                "label_token_ids": tokenizer.convert_tokens_to_ids(LABELS),
            }
        )
    )
    weight = torch.randn(255, HIDDEN, generator=torch.Generator().manual_seed(1))
    save_file({"weight": weight}, tmp_path / "decision_head.safetensors")
    return DecisionService(engine, tmp_path, "Mapika/decider-4b", 4096)


def ask(decision):
    payload = SimpleNamespace(model=None, state=STATE, questions=QUESTIONS)
    return asyncio.run(decision.systemone(payload))


def ask_one(decision, name):
    payload = SimpleNamespace(
        model=None, state=STATE, questions={name: QUESTIONS[name]}
    )
    return asyncio.run(decision.systemone(payload))


def test_a_later_request_reuses_the_state_prefix(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_JEV_DECIDER_PREFIX_CACHE", raising=False)
    # The rows of one request go out together, so a fresh state pays its
    # prefill per row. The workload repeats a state across requests, so once
    # one request has warmed it every row of the next one hits it.
    engine = SharingEngine()
    decision = service(tmp_path, engine)
    cold = ask(decision)
    cold_hits = list(engine.hits)
    warm = ask(decision)
    warm_hits = engine.hits[len(cold_hits) :]

    assert engine.salted == [False] * 6
    # Rows submitted together all look up before any commits, so a fresh state
    # costs a prefill per row; that also pins the submission to one batch
    # instead of one round trip per question.
    assert cold_hits == [0, 0, 0]
    assert all(hit > 0 for hit in warm_hits)
    assert warm["answers"] == cold["answers"]
    assert warm["metadata"]["cached_tokens"] > cold["metadata"]["cached_tokens"]


def test_requests_do_not_namespace_the_prefix_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_JEV_DECIDER_PREFIX_CACHE", raising=False)
    # vLLM folds cache_salt into the first block's hash and every later hash
    # chains from it, so any salt, random or state-derived, kept each request
    # in its own namespace and no two requests could share a prefix. Without a
    # salt the cache is keyed on token content alone, so a later request hits
    # the state prefix an earlier one computed.
    engine = Engine(cached=32)
    decision = service(tmp_path, engine)
    first = ask(decision)
    second = ask(decision)
    assert engine.salted == [False] * 6
    assert first["answers"] == second["answers"]


def test_decider_reads_cached_state_prefix(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_JEV_DECIDER_PREFIX_CACHE", raising=False)
    engine = Engine(cached=32)
    cached = ask(service(tmp_path, engine))
    assert [p.task for p in engine.requests] == ["embed"] * 3
    assert [p.skip_reading_prefix_cache for p in engine.requests] == [False] * 3
    assert cached["metadata"]["cached_tokens"] == 3 * 32

    uncached = ask(service(tmp_path, Engine(cached=0)))
    assert uncached["metadata"]["cached_tokens"] == 0
    assert cached["answers"] == uncached["answers"]


def test_token_protocols_keep_every_token_state(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_JEV_DECIDER_PREFIX_CACHE", raising=False)
    engine = Engine(cached=16)
    result = ask(service(tmp_path, engine, protocol="thisthat_slot_v1"))
    assert [p.task for p in engine.requests] == ["token_embed"]
    assert [p.skip_reading_prefix_cache for p in engine.requests] == [True]
    assert result["metadata"]["cached_tokens"] == 0


def test_decider_prefix_cache_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_JEV_DECIDER_PREFIX_CACHE", "0")
    engine = Engine(cached=32)
    result = ask(service(tmp_path, engine))
    assert [p.skip_reading_prefix_cache for p in engine.requests] == [True] * 3
    assert result["metadata"]["cached_tokens"] == 0


def test_last_pooling_is_immune_to_a_long_cached_prefix(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_JEV_DECIDER_PREFIX_CACHE", raising=False)
    # LAST pooling returns the final row regardless of how much was cached.
    result = ask(service(tmp_path, Engine(cached=10_000)))
    assert result["metadata"]["cached_tokens"] == 3 * 10_000


def test_token_cache_hit_must_leave_the_readout_token(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_JEV_DECIDER_PREFIX_CACHE", raising=False)
    # Token protocols never read the cache in serving; the offset guard is
    # what keeps a future reader honest.
    decision = service(tmp_path, Engine(cached=10_000), protocol="thisthat_slot_v1")
    decision.read_prefix_cache = True
    with pytest.raises(RuntimeError, match="incomplete decision states"):
        ask(decision)


def ask_with(decision, questions=QUESTIONS, **fields):
    payload = SimpleNamespace(model=None, state=STATE, questions=questions, **fields)
    return asyncio.run(decision.systemone(payload))


PACKED = (
    f"Context:\n{STATE}"
    "\n\nQuestion 1: Which team handles this?\nOptions:"
    "\n(A) ship: Shipping\n(B) after: Returns\n(C) other: Other\nAnswer 1: ("
    "\n\nQuestion 2: Is the customer upset?\nOptions:\n(A) no\n(B) yes\nAnswer 2: ("
    "\n\nQuestion 3: How severe is it?\nOptions:"
    "\n(A) 0: low\n(B) 1: medium\n(C) 2: high\nAnswer 3: ("
)


def text_of(decision, ids):
    return "".join(decision.compiler.tokenizer.convert_ids_to_tokens(ids))


def test_independent_true_is_the_default(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_JEV_DECIDER_PREFIX_CACHE", raising=False)
    default_engine, explicit_engine = Engine(cached=32), Engine(cached=32)
    default = ask_with(service(tmp_path, default_engine))
    explicit = ask_with(service(tmp_path, explicit_engine), independent=True)
    assert default["answers"] == explicit["answers"]
    assert default["usage"] == explicit["usage"]
    assert default["internal_usage"] == explicit["internal_usage"]
    assert default["metadata"]["cached_tokens"] == explicit["metadata"]["cached_tokens"]
    for engine in (default_engine, explicit_engine):
        assert [p.task for p in engine.requests] == ["embed"] * 3
        assert [p.skip_reading_prefix_cache for p in engine.requests] == [False] * 3


def test_packed_decider_reads_every_slot_of_one_row(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_JEV_DECIDER_PREFIX_CACHE", raising=False)
    engine = Engine(cached=32)
    decision = service(tmp_path, engine)
    seen = []
    original = engine.encode

    def record(prompt, pooling_params, request_id):
        seen.append(prompt["prompt_token_ids"])
        return original(prompt, pooling_params, request_id)

    engine.encode = record
    result = ask_with(decision, independent=False)

    # One row, read at every question's slot; cache reads are skipped so no
    # cached block can swallow an early slot.
    assert len(seen) == 1
    assert text_of(decision, seen[0]) == PACKED
    assert [p.task for p in engine.requests] == ["token_embed"]
    assert [p.skip_reading_prefix_cache for p in engine.requests] == [True]
    assert result["usage"]["input_tokens"] == len(seen[0])
    assert result["internal_usage"]["compute_tokens"] == len(seen[0])
    assert result["metadata"]["cached_tokens"] == 0

    # Each answer is the head over its own slot's state.
    ids = seen[0]
    slots = [i for i in range(len(ids)) if PACKED[: i + 1].endswith(": (")]
    assert len(slots) == 3
    weight = decision.head["weight"]
    for slot, (name, kind, count) in zip(
        slots, [("intent", "choice", 3), ("upset", "noul", 2), ("severity", "score", 3)]
    ):
        state = torch.randn(
            HIDDEN, generator=torch.Generator().manual_seed(ids[slot] * 7919 + slot)
        )
        temperature = 0.5 if kind == "noul" else 1.0
        p = torch.softmax(F.linear(state, weight[:count]) / temperature, -1).tolist()
        answer = result["answers"][name]
        if kind == "noul":
            assert answer["noul"] == pytest.approx(p[1])
        else:
            assert list(answer["probabilities"].values()) == pytest.approx(p)


def test_packed_single_question_keeps_the_independent_read(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_JEV_DECIDER_PREFIX_CACHE", raising=False)
    one = {"upset": QUESTIONS["upset"]}
    independent_engine, packed_engine = Engine(cached=32), Engine(cached=32)
    independent = ask_with(service(tmp_path, independent_engine), one)
    packed = ask_with(service(tmp_path, packed_engine), one, independent=False)
    assert packed["answers"] == independent["answers"]
    assert [p.task for p in packed_engine.requests] == ["embed"]
    assert [p.skip_reading_prefix_cache for p in packed_engine.requests] == [False]


def test_packed_refuses_isolated_score_levels(tmp_path):
    decision = service(tmp_path, Engine(cached=0))
    decision.compiler.manifest["isolated_levels"] = True
    with pytest.raises(ValueError, match="isolated Score levels"):
        ask_with(decision, independent=False)
    questions = {
        **QUESTIONS,
        "severity": {**QUESTIONS["severity"], "isolated": False},
    }
    assert ask_with(decision, questions, independent=False)["answers"].keys() == (
        QUESTIONS.keys()
    )


def test_packing_needs_a_decider_protocol(tmp_path):
    decision = service(tmp_path, Engine(cached=0), protocol="jevk5_letters_v1")
    with pytest.raises(ValueError, match="requires a Decider checkpoint"):
        ask_with(decision, independent=False)


def test_this_that_is_packed_either_way(tmp_path):
    default_engine, packed_engine = Engine(cached=0), Engine(cached=0)
    default = ask_with(service(tmp_path, default_engine, protocol="thisthat_slot_v1"))
    packed = ask_with(
        service(tmp_path, packed_engine, protocol="thisthat_slot_v1"),
        independent=False,
    )
    assert default["answers"] == packed["answers"]
    assert [p.task for p in packed_engine.requests] == ["token_embed"]

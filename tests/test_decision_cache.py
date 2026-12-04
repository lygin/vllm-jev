"""Decider prefix-cache reads with an engine that returns only uncached states."""

import asyncio
import json
import string
from types import SimpleNamespace

import pytest
import torch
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

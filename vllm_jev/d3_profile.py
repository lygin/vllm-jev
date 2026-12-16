"""Sample the GDN split ops on the current CUDA stream without blocking it."""

import logging
from collections import Counter

import torch

logger = logging.getLogger("vllm.vllm_jev.d3")


class Trace:
    def __init__(self, batch):
        self.tokens = (
            len(batch.order) if hasattr(batch, "order") else len(batch.offsets)
        )
        self.mode = "shared" if hasattr(batch, "order") else "single"
        self.requests = (
            len(batch.cu_state if self.mode == "shared" else batch.cu_seqlens) - 1
        )
        self.rows = len(batch.readout) if self.mode == "shared" else self.requests
        self.events = []
        self.mark("start")

    def mark(self, name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((name, event))

    def report(self):
        if self.events[-1][0] != "end" or not self.events[-1][1].query():
            return False
        times = Counter()
        counts = Counter()
        prev = self.events[0][1]
        for name, event in self.events[1:]:
            if name not in ("begin", "end"):
                times[name] += prev.elapsed_time(event)
                counts[name] += 1
            prev = event
        logger.info(
            "d3_gdn mode=%s requests=%d readouts=%d tokens=%d fast_layers=%d "
            "fallback_layers=%d forward_ms=%.3f gdn_ms=%.3f stages_ms=%s",
            self.mode,
            self.requests,
            self.rows,
            self.tokens,
            counts["prep"],
            counts["fallback"],
            self.events[0][1].elapsed_time(prev),
            sum(times.values()),
            {name: round(ms, 3) for name, ms in times.items()},
        )
        return True


class GDNProfiler:
    def __init__(self, every):
        self.every = every
        self.steps = 0
        self.pending = None

    def start(self, batch):
        if torch.cuda.is_current_stream_capturing():
            return None
        self.steps += 1
        if self.pending is not None:
            # Keep at most one pending sample. Discard an interrupted forward.
            if self.pending.events[-1][0] == "end" and not self.pending.report():
                return None
            self.pending = None
        if (self.steps - 1) % self.every == 0:
            self.pending = Trace(batch)
        return self.pending

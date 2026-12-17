"""Compare Decision GDN recurrence kernels on synthetic Hopper or SM120 inputs."""

import argparse
import json
import statistics

import torch


def _inputs(tokens, device, value_heads=32):
    def rand(heads, *dims):
        return torch.randn(tokens, heads, *dims, device=device)

    q, k = [
        torch.nn.functional.normalize(rand(16, 128), dim=-1).bfloat16()
        for _ in range(2)
    ]
    v = rand(value_heads, 128).bfloat16()
    # FlashInfer takes the decay factor, FlashQLA its natural logarithm.
    decay = torch.sigmoid(rand(value_heads) + 3)
    return q, k, v, decay, torch.sigmoid(rand(value_heads))


def _case(rule, args, batch, questions, state, suffix, *, qla=False):
    device = args[0].device
    split = batch * state if questions > 1 else len(args[0])
    cu = torch.arange(batch + 1, device=device) * (split // batch)
    owners = torch.arange(batch, device=device).repeat_interleave(questions)
    ends = torch.arange(len(owners) + 1, device=device) * suffix

    def segment(left, right, offsets, final):
        q, k, v, g, beta = (x[left:right] for x in args)
        if qla:
            q, k, v, g, beta = (x.unsqueeze(0) for x in (q, k, v, g.log(), beta))

        def run(initial):
            kwargs = dict(
                initial_state=initial,
                output_final_state=final,
                cu_seqlens=offsets,
                use_qk_l2norm_in_kernel=False,
            )
            if qla:
                out, last = rule(q, k, v, g=g, beta=beta, auto_cp=False, **kwargs)
                return out.squeeze(0), last
            result = rule(q, k, v, g, beta, **kwargs)
            return result if final else (result, None)

        return run

    prefix = segment(0, split, cu, questions > 1)
    if questions == 1:
        return lambda: (prefix(None)[0],)
    branches = segment(split, len(args[0]), ends, False)

    def fork():
        states, final = prefix(None)
        outputs, _ = branches(final.index_select(0, owners))
        return states, outputs

    return fork


def _time(run, repeats):
    for _ in range(5):
        run()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    events[0].record()
    for event in events[1:]:
        run()
        event.record()
    events[-1].synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 2, 4, 8, 12])
    parser.add_argument("--questions", nargs="+", type=int, default=[1, 4])
    parser.add_argument(
        "--value-heads",
        type=int,
        choices=(32, 48),
        default=32,
        help="32 for Lite, 48 for Pro",
    )
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument(
        "--flashqla", action="store_true", help="also verify and time flash_qla"
    )
    opts = parser.parse_args()
    if min(*opts.batch, *opts.questions, opts.repeats) <= 0:
        parser.error("batch, questions and repeats must be positive")
    capability = (
        torch.cuda.get_device_capability() if torch.cuda.is_available() else None
    )
    if capability == (12, 0):
        from .d3_sm120 import sm120_rule

        flashinfer = sm120_rule()
    elif capability is not None and capability[0] == 9:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule as flashinfer
    else:
        parser.error("requires a CUDA Hopper or SM120 device")

    if opts.flashqla:
        from flash_qla import chunk_gated_delta_rule as flashqla

    torch.manual_seed(9908)
    for questions in opts.questions:
        for batch in opts.batch:
            tokens = batch * (1000 + questions * 100)
            args = _inputs(tokens, "cuda", opts.value_heads)
            case = (args, batch, questions, 1000, 100)
            baseline = _case(flashinfer, *case)
            result = dict(
                batch=batch,
                value_heads=opts.value_heads,
                questions=questions,
                tokens=tokens,
                flashinfer_ms=_time(baseline, opts.repeats),
            )
            if opts.flashqla:
                candidate = _case(flashqla, *case, qla=True)
                for actual, expected in zip(candidate(), baseline(), strict=True):
                    torch.testing.assert_close(
                        actual.float(), expected.float(), atol=0.002, rtol=0.02
                    )
                result["flashqla_ms"] = _time(candidate, opts.repeats)
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

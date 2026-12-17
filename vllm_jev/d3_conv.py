"""WeMM-Decision depthwise causal convolution with independent question histories."""

import torch
import triton
import triton.language as tl


@triton.jit
def _conv(X, W, History, Out, stride, D: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(4):
        source = tl.load(History + token * 4 + i)
        x = tl.load(
            X + tl.maximum(source, 0) * stride + channel, mask=channel < D, other=0.0
        )
        w = tl.load(W + channel * 4 + i, mask=channel < D, other=0.0)
        acc += tl.where(source >= 0, x.to(tl.float32), 0.0) * w.to(tl.float32)
    tl.store(Out + token * D + channel, acc * tl.sigmoid(acc), mask=channel < D)


def causal_conv(x, weight, history):
    channels = x.size(1)
    if x.stride(1) != 1 or weight.shape != (channels, 1, 4):
        raise ValueError("unexpected WeMM-Decision convolution layout")
    out = x.new_empty((len(history), channels))
    _conv[(len(history), triton.cdiv(channels, 256))](
        x, weight.contiguous(), history, out, x.stride(0), channels, 256
    )
    return out


@triton.jit
def _single_prep(
    X,
    W,
    A,
    B,
    LogDecay,
    Bias,
    Offsets,
    Q,
    K,
    V,
    G,
    Beta,
    N,
    sx,
    sa,
    sb,
    H: tl.constexpr,
    HV: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
):
    # One tile per head. Four causal taps, reset independently at each
    # request, including boundaries that fall in the middle of a tile.
    t = tl.program_id(0) * T + tl.arange(0, T)
    head = tl.program_id(1)
    d = tl.arange(0, D)
    valid = t < N
    age = tl.load(Offsets + t, mask=valid, other=0)
    channel = head * D + d
    acc = tl.zeros((T, D), dtype=tl.float32)
    for tap in tl.static_range(4):
        source = t + tap - 3
        active = valid & (age >= 3 - tap)
        sample = tl.load(
            X + source[:, None] * sx + channel[None, :], mask=active[:, None], other=0.0
        ).to(tl.float32)
        weight = tl.load(W + channel * 4 + tap).to(tl.float32)
        acc += sample * weight[None, :]
    # Keep vLLM's BF16 rounding point between SiLU and L2 normalization.
    y = (acc * tl.sigmoid(acc)).to(X.dtype.element_ty)
    if head < 2 * H:
        x = y.to(tl.float32)
        inv = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) + 1.0e-6)
        norm = x * inv[:, None]
        dest = (t[:, None] * H + head % H) * D + d[None, :]
        if head < H:
            tl.store(Q + dest, norm, mask=valid[:, None])
        else:
            tl.store(K + dest, norm, mask=valid[:, None])
    else:
        h = head - 2 * H
        gate_index = t * HV + h
        tl.store(V + gate_index[:, None] * D + d[None, :], y, mask=valid[:, None])
        a = tl.load(A + t * sa + h, mask=valid, other=0.0).to(tl.float32)
        b = tl.load(B + t * sb + h, mask=valid, other=0.0).to(tl.float32)
        z = a + tl.load(Bias + h).to(tl.float32)
        sp = tl.maximum(z, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z)))
        decay = tl.exp(tl.load(LogDecay + h).to(tl.float32))
        tl.store(G + gate_index, tl.exp(-decay * sp), mask=valid)
        tl.store(Beta + gate_index, tl.sigmoid(b), mask=valid)


def single_gdn_prep(x, weight, a, b, log_decay, bias, offsets):
    """Fuse width-four conv, SiLU, Q/K normalization and FlashInfer gates."""
    n = len(offsets)
    h, hv, d = 16, a.shape[1], 128
    q = x.new_empty((n, h, d))
    k = torch.empty_like(q)
    v = x.new_empty((n, hv, d))
    g = x.new_empty((n, hv), dtype=torch.float32)
    beta = torch.empty_like(g)
    _single_prep[(triton.cdiv(n, 16), 2 * h + hv)](
        x,
        weight.contiguous(),
        a,
        b,
        log_decay,
        bias,
        offsets,
        q,
        k,
        v,
        g,
        beta,
        n,
        x.stride(0),
        a.stride(0),
        b.stride(0),
        h,
        hv,
        d,
        16,
    )
    return q, k, v, g, beta

"""SM8x (Ampere/Ada) GPU numerical parity and CUDA-graph replay tests for b12x varlen attention.

Exercises ``ContiguousAttentionForwardKernel.kernel_sm8x`` on real SM80/SM86/SM89 GPUs
across dense/causal/GQA varlen, unequal Q/K with empty and length-1 segments, sliding
window with NaN/Inf-poisoned unattended KV rows, ``attention_sink_bias``, non-contiguous
interleaved QKV views, ``math_mode="eager_bf16"``, ``block_sparse``, batched attention,
and 20x CUDA graph replay. Skips cleanly on CPU-only or non-SM8x hosts.
"""

from __future__ import annotations

import gc
import math

import pytest
import torch


def _require_sm8x() -> torch.device:
    """Skip unless running on an Ampere or Ada (SM80/SM86/SM89) GPU with CuTe DSL."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM8x b12x varlen GPU tests")
    major, minor = torch.cuda.get_device_capability(torch.device("cuda"))
    if major != 8 or minor not in (0, 6, 9):
        pytest.skip(f"SM8x (SM80/SM86/SM89) GPU required, found sm_{major}{minor}")
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    return torch.device("cuda", torch.cuda.current_device())


def _reference_segment(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    window_size: tuple[int, int] | None = None,
    softmax_scale: float | None = None,
    attention_sink_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference for one contiguous attention segment ``(Sq, Hq, Dq)``."""
    sq, hq, dq = q.shape
    sk, hk, _ = k.shape
    scale = (1.0 / math.sqrt(dq)) if softmax_scale is None else float(softmax_scale)
    q_per_kv = hq // hk
    k_rep = k.repeat_interleave(q_per_kv, dim=1) if q_per_kv > 1 else k
    v_rep = v.repeat_interleave(q_per_kv, dim=1) if q_per_kv > 1 else v

    scores = torch.einsum("qhd,khd->hqk", q.double(), k_rep.double()) * scale
    q_pos = torch.arange(sq, device=q.device)[:, None] + (sk - sq)
    k_pos = torch.arange(sk, device=q.device)[None, :]
    if causal:
        scores = scores.masked_fill((k_pos > q_pos)[None], -torch.inf)
    if window_size is not None:
        win_left, win_right = window_size
        if win_left >= 0:
            scores = scores.masked_fill((k_pos < q_pos - win_left)[None], -torch.inf)
        if win_right >= 0:
            scores = scores.masked_fill((k_pos > q_pos + win_right)[None], -torch.inf)

    if attention_sink_bias is not None:
        sink = attention_sink_bias.double().view(hq, 1, 1).expand(hq, sq, 1)
        augmented = torch.cat([scores, sink], dim=-1)
        lse = augmented.logsumexp(dim=-1)
        probs = augmented.softmax(dim=-1)[..., :-1]
    else:
        lse = scores.logsumexp(dim=-1)
        probs = torch.nan_to_num(scores.softmax(dim=-1))

    out = torch.einsum("hqk,khd->qhd", probs, v_rep.double())
    return out.float(), lse


def _run_varlen_prepared(
    declaration,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    attention_sink_bias: torch.Tensor | None = None,
    block_indices: torch.Tensor | None = None,
    block_offsets: torch.Tensor | None = None,
    name: str = "sm8x-varlen",
) -> tuple[torch.Tensor, torch.Tensor]:
    from b12x.attention import varlen
    from b12x.preparation import PreparationSession, PreparedCall, require_prepared

    device = q.device

    def prepare(state):
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(
            scratch=scratch,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            attention_sink_bias=attention_sink_bias,
            block_indices=block_indices,
            block_offsets=block_offsets,
        )
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((declaration.request(name=name, prepare_call=prepare),))
        state = require_prepared(declaration, "attention.varlen", device)
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = varlen.bind(
            declaration,
            scratch=scratch,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            attention_sink_bias=attention_sink_bias,
            block_indices=block_indices,
            block_offsets=block_offsets,
        )
        out, lse = varlen.run(binding)
        torch.cuda.synchronize(device)
        return out.clone(), lse.clone()


@pytest.mark.parametrize(
    ("dtype", "dq", "dv", "q_heads", "kv_heads", "causal"),
    [
        pytest.param(torch.bfloat16, 64, 64, 8, 4, False, id="bf16-d64-gqa-nc"),
        pytest.param(torch.bfloat16, 64, 64, 8, 2, True, id="bf16-d64-gqa-ca"),
        pytest.param(torch.bfloat16, 72, 72, 8, 8, False, id="bf16-d72-nc"),
        pytest.param(torch.bfloat16, 128, 128, 8, 4, True, id="bf16-d128-gqa-ca"),
        pytest.param(torch.float16, 128, 128, 8, 4, False, id="fp16-d128-gqa-nc"),
        pytest.param(torch.bfloat16, 192, 128, 8, 8, True, id="bf16-d192x128-ca"),
        pytest.param(torch.bfloat16, 256, 256, 4, 2, False, id="bf16-d256-gqa-nc"),
        pytest.param(torch.float16, 256, 256, 4, 2, True, id="fp16-d256-gqa-ca"),
    ],
)
@torch.inference_mode()
def test_sm8x_varlen_dense_parity(dtype, dq, dv, q_heads, kv_heads, causal):
    """Verify BF16/FP16 parity across head dims, GQA, and empty/len-1 unequal segments."""
    from b12x.attention import varlen

    device = _require_sm8x()
    assert varlen.is_supported(device)
    torch.manual_seed(660 + dq + dv + int(causal))

    q_lens = [0, 1, 37, 91]
    k_lens = [13, 7, 129, 257]
    q = torch.randn((sum(q_lens), q_heads, dq), device=device, dtype=dtype) * 0.25
    k = torch.randn((sum(k_lens), kv_heads, dq), device=device, dtype=dtype) * 0.25
    v = torch.randn((sum(k_lens), kv_heads, dv), device=device, dtype=dtype) * 0.25
    cu_q = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], device=device, dtype=torch.int32
    )
    cu_k = torch.tensor(
        [0, *torch.tensor(k_lens).cumsum(0).tolist()], device=device, dtype=torch.int32
    )

    decl = varlen.plan(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(k_lens),
        causal=causal,
    )
    out, lse = _run_varlen_prepared(
        decl,
        q=q,
        k=k,
        v=v,
        cu_q=cu_q,
        cu_k=cu_k,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(k_lens),
        name="sm8x-dense",
    )

    atol = 0.02 if dtype == torch.bfloat16 else 0.005
    rtol = 0.01 if dtype == torch.bfloat16 else 0.005
    q_off = k_off = 0
    for qlen, klen in zip(q_lens, k_lens):
        if qlen:
            ref_out, ref_lse = _reference_segment(
                q[q_off : q_off + qlen],
                k[k_off : k_off + klen],
                v[k_off : k_off + klen],
                causal=causal,
            )
            torch.testing.assert_close(
                out[q_off : q_off + qlen].float(), ref_out, atol=atol, rtol=rtol
            )
            torch.testing.assert_close(
                lse[:, q_off : q_off + qlen].double(), ref_lse, atol=0.005, rtol=0.002
            )
        q_off += qlen
        k_off += klen


@pytest.mark.parametrize(
    ("causal", "q_len", "k_len", "window_size"),
    [
        (True, 4, 200, (100, 0)),
        (True, 1, 120, (50, 0)),
        (False, 4, 200, (50, 30)),
    ],
)
@torch.inference_mode()
def test_sm8x_varlen_sliding_window_poisoned_kv(causal, q_len, k_len, window_size):
    """Out-of-window NaN/Inf KV rows must not leak into SM8x outputs."""
    from b12x.attention import varlen
    from b12x.preparation import PreparationSession, PreparedCall, require_prepared

    device = _require_sm8x()
    torch.manual_seed(1660 + q_len + k_len + window_size[0])
    heads, dim = 4, 128
    win_left, win_right = window_size

    q = (torch.randn((q_len, heads, dim), device=device) * 0.2).bfloat16()
    k = (torch.randn((k_len, heads, dim), device=device) * 0.2).bfloat16()
    v = (torch.randn((k_len, heads, dim), device=device) * 0.2).bfloat16()
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, k_len], dtype=torch.int32, device=device)

    offset = k_len - q_len
    earliest = max(0, offset - win_left)
    latest_excl = min(k_len, q_len + offset if causal else q_len + offset + win_right)
    unattended = list(range(0, earliest)) + list(range(latest_excl, k_len))
    assert unattended
    for t in unattended:
        k[t].zero_()
        v[t].zero_()

    decl = varlen.plan(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=q_len,
        max_seqlen_k=k_len,
        causal=causal,
        window_size=window_size,
    )

    def prepare(state):
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = state.bind(
            scratch=scratch, q=q, k=k, v=v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k
        )
        return PreparedCall(run=lambda: state.run(b), owners=(scratch, b))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((decl.request(name="sm8x-sw-poison", prepare_call=prepare),))
        state = require_prepared(decl, "attention.varlen", device)
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = varlen.bind(
            decl,
            scratch=scratch,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=q_len,
            max_seqlen_k=k_len,
        )
        clean, _ = varlen.run(binding)
        torch.cuda.synchronize(device)
        clean = clean.clone()
        ref_out, _ = _reference_segment(q, k, v, causal=causal, window_size=window_size)
        torch.testing.assert_close(clean.float(), ref_out, atol=0.02, rtol=0.01)

        for poison in (float("nan"), float("inf"), -float("inf")):
            for t in unattended:
                if math.isnan(poison):
                    k[t].view(torch.uint16).fill_(0x7FC0)
                    v[t].view(torch.uint16).fill_(0x7FC0)
                else:
                    k[t].fill_(poison)
                    v[t].fill_(poison)
            poisoned_out, _ = varlen.run(binding)
            torch.cuda.synchronize(device)
            assert torch.isfinite(poisoned_out).all()
            assert torch.equal(poisoned_out, clean)


@pytest.mark.parametrize("sink_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@torch.inference_mode()
def test_sm8x_varlen_attention_sink_bias(sink_dtype, causal):
    from b12x.attention import varlen

    device = _require_sm8x()
    torch.manual_seed(2660 + int(causal))
    q_heads, kv_heads, dim = 16, 4, 128
    seqlen = 131
    q = torch.randn((seqlen, q_heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    k = torch.randn((seqlen, kv_heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    v = torch.randn((seqlen, kv_heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    cu = torch.tensor([0, seqlen], dtype=torch.int32, device=device)
    sink = torch.linspace(-1.5, 2.5, q_heads, device=device, dtype=sink_dtype)

    decl = varlen.plan(
        q,
        k,
        v,
        cu,
        cu,
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        causal=causal,
        attention_sink_bias=sink,
    )
    out, lse = _run_varlen_prepared(
        decl,
        q=q,
        k=k,
        v=v,
        cu_q=cu,
        cu_k=cu,
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        attention_sink_bias=sink,
        name="sm8x-sink",
    )
    ref_out, ref_lse = _reference_segment(
        q, k, v, causal=causal, attention_sink_bias=sink
    )
    torch.testing.assert_close(out.float(), ref_out, atol=0.02, rtol=0.01)
    torch.testing.assert_close(lse.double(), ref_lse, atol=0.005, rtol=0.002)


@torch.inference_mode()
def test_sm8x_varlen_noncontiguous_interleaved_qkv():
    """Packed QKV slices with row stride > H*D must produce exact reference results."""
    from b12x.attention import varlen

    device = _require_sm8x()
    torch.manual_seed(3660)
    lens = [45, 83]
    total = sum(lens)
    heads, dim = 8, 128
    qkv = (
        torch.randn((total, 3, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    )
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    assert not q.is_contiguous()
    cu = torch.tensor(
        [0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device=device
    )

    decl = varlen.plan(
        q, k, v, cu, cu, max_seqlen_q=max(lens), max_seqlen_k=max(lens), causal=False
    )
    out, _ = _run_varlen_prepared(
        decl,
        q=q,
        k=k,
        v=v,
        cu_q=cu,
        cu_k=cu,
        max_seqlen_q=max(lens),
        max_seqlen_k=max(lens),
        name="sm8x-interleaved",
    )
    off = 0
    for seg in lens:
        ref_out, _ = _reference_segment(
            q[off : off + seg], k[off : off + seg], v[off : off + seg], causal=False
        )
        torch.testing.assert_close(
            out[off : off + seg].float(), ref_out, atol=0.02, rtol=0.01
        )
        off += seg


@pytest.mark.parametrize("dim", [72, 128])
@torch.inference_mode()
def test_sm8x_varlen_eager_bf16(dim):
    """Two-pass ``eager_bf16`` mode must match BF16-rounded attention on SM8x."""
    from b12x.attention import varlen

    device = _require_sm8x()
    torch.manual_seed(4660 + dim)
    lens = [33, 95]
    heads = 8
    q = torch.randn((sum(lens), heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    k = torch.randn((sum(lens), heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    v = torch.randn((sum(lens), heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    cu = torch.tensor(
        [0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device=device
    )

    decl = varlen.plan(
        q,
        k,
        v,
        cu,
        cu,
        max_seqlen_q=max(lens),
        max_seqlen_k=max(lens),
        math_mode="eager_bf16",
    )
    out, lse = _run_varlen_prepared(
        decl,
        q=q,
        k=k,
        v=v,
        cu_q=cu,
        cu_k=cu,
        max_seqlen_q=max(lens),
        max_seqlen_k=max(lens),
        name="sm8x-eager-bf16",
    )
    scale = dim**-0.5
    off = 0
    for seg in lens:
        qs = q[off : off + seg].transpose(0, 1)
        ks = k[off : off + seg].transpose(0, 1)
        vs = v[off : off + seg].transpose(0, 1)
        scores = (qs @ ks.transpose(-2, -1)) * scale
        probs = scores.softmax(-1, dtype=torch.float32).bfloat16()
        ref_out = (probs @ vs).transpose(0, 1).float()
        ref_lse = scores.float().logsumexp(-1)
        torch.testing.assert_close(
            out[off : off + seg].float(), ref_out, atol=0.02, rtol=0.01
        )
        torch.testing.assert_close(
            lse[:, off : off + seg].float(), ref_lse, atol=0.01, rtol=0.005
        )
        off += seg


@torch.inference_mode()
def test_sm8x_varlen_block_sparse():
    """CSR block-sparse walk on SM8x matches masked FP32 oracle and empty-list zeros."""
    from b12x.attention import varlen

    device = _require_sm8x()
    torch.manual_seed(5660)
    seqlen, heads, dim = 256, 4, 128
    tile_m, tile_n = 64, 32
    q = torch.randn((seqlen, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    k = torch.randn((seqlen, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    v = torch.randn((seqlen, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    cu = torch.tensor([0, seqlen], dtype=torch.int32, device=device)

    num_q_tiles = (seqlen + tile_m - 1) // tile_m
    num_k_blocks = (seqlen + tile_n - 1) // tile_n

    # Local band CSR list.
    indices, offsets = [], [0]
    mask = torch.zeros((seqlen, seqlen), dtype=torch.bool, device=device)
    for m in range(num_q_tiles):
        center = (m * tile_m) // tile_n
        blocks = range(max(0, center - 1), min(num_k_blocks, center + 2))
        indices.extend(blocks)
        offsets.append(len(indices))
        for b in blocks:
            mask[
                m * tile_m : min((m + 1) * tile_m, seqlen),
                b * tile_n : min((b + 1) * tile_n, seqlen),
            ] = True
    bi = torch.tensor(indices, dtype=torch.int32, device=device)
    bo = torch.tensor(offsets, dtype=torch.int32, device=device)

    decl = varlen.plan(
        q,
        k,
        v,
        cu,
        cu,
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        causal=False,
        block_sparse=True,
        override={"tile_m": tile_m, "tile_n": tile_n},
        num_q_tiles=num_q_tiles,
        total_blocks_cap=max(1, len(indices)),
    )
    out, _ = _run_varlen_prepared(
        decl,
        q=q,
        k=k,
        v=v,
        cu_q=cu,
        cu_k=cu,
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        block_indices=bi,
        block_offsets=bo,
        name="sm8x-block-sparse",
    )
    scores = torch.einsum("qhd,khd->hqk", q.double(), k.double()) / math.sqrt(dim)
    scores = scores.masked_fill(~mask[None], -torch.inf)
    ref = torch.einsum("hqk,khd->qhd", torch.nan_to_num(scores.softmax(-1)), v.double())
    torch.testing.assert_close(out.float(), ref.float(), atol=0.02, rtol=0.01)

    # Empty list must zero output (proves sparse walk is active, not dense fallback).
    # Reuse decl's total_blocks_cap capacity while setting all CSR offsets to zero.
    empty_bi = torch.zeros_like(bi)
    empty_bo = torch.zeros((num_q_tiles + 1,), dtype=torch.int32, device=device)
    empty_out, _ = _run_varlen_prepared(
        decl,
        q=q,
        k=k,
        v=v,
        cu_q=cu,
        cu_k=cu,
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        block_indices=empty_bi,
        block_offsets=empty_bo,
        name="sm8x-block-sparse-empty",
    )
    assert torch.count_nonzero(empty_out).item() == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@torch.inference_mode()
def test_sm8x_batched_parity(dtype, causal):
    from b12x.attention import varlen
    from b12x.preparation import PreparationSession, PreparedCall, require_prepared

    device = _require_sm8x()
    torch.manual_seed(6660 + int(causal))
    batch, sq, sk, hq, hk, dim = 2, 97, 131, 8, 4, 128
    q = torch.randn((batch, sq, hq, dim), device=device, dtype=dtype) * 0.25
    k = torch.randn((batch, sk, hk, dim), device=device, dtype=dtype) * 0.25
    v = torch.randn((batch, sk, hk, dim), device=device, dtype=dtype) * 0.25

    decl = varlen.plan_batched(q, k, v, causal=causal)

    def prepare(state):
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = state.bind(scratch=scratch, q=q, k=k, v=v)
        return PreparedCall(run=lambda: state.run(b), owners=(scratch, b))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((decl.request(name="sm8x-batched", prepare_call=prepare),))
        state = require_prepared(decl, "attention.varlen", device)
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = varlen.bind_batched(decl, scratch=scratch, q=q, k=k, v=v)
        out, lse = varlen.run_batched(binding)
        torch.cuda.synchronize(device)

    atol = 0.02 if dtype == torch.bfloat16 else 0.005
    for b_idx in range(batch):
        ref_out, ref_lse = _reference_segment(
            q[b_idx], k[b_idx], v[b_idx], causal=causal
        )
        torch.testing.assert_close(out[b_idx].float(), ref_out, atol=atol, rtol=0.01)
        torch.testing.assert_close(lse[b_idx].double(), ref_lse, atol=0.005, rtol=0.002)


@torch.inference_mode()
def test_sm8x_varlen_cuda_graph_replay():
    """20x CUDA graph replay on SM8x must exhibit zero drift and match reference."""
    from b12x.attention import varlen
    from b12x.preparation import PreparationSession, PreparedCall, require_prepared

    device = _require_sm8x()
    torch.manual_seed(7660)
    q_lens = [37, 91]
    k_lens = [129, 257]
    hq, hk, dim = 8, 4, 128
    q = torch.randn((sum(q_lens), hq, dim), device=device, dtype=torch.bfloat16) * 0.25
    k = torch.randn((sum(k_lens), hk, dim), device=device, dtype=torch.bfloat16) * 0.25
    v = torch.randn((sum(k_lens), hk, dim), device=device, dtype=torch.bfloat16) * 0.25
    cu_q = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], device=device, dtype=torch.int32
    )
    cu_k = torch.tensor(
        [0, *torch.tensor(k_lens).cumsum(0).tolist()], device=device, dtype=torch.int32
    )

    decl = varlen.plan(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(k_lens),
        causal=True,
    )

    def prepare(state):
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = state.bind(
            scratch=scratch, q=q, k=k, v=v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k
        )
        return PreparedCall(run=lambda: state.run(b), owners=(scratch, b))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((decl.request(name="sm8x-graph", prepare_call=prepare),))
        state = require_prepared(decl, "attention.varlen", device)
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = varlen.bind(
            decl,
            scratch=scratch,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max(q_lens),
            max_seqlen_k=max(k_lens),
        )
        for _ in range(3):
            varlen.run(binding)
        torch.cuda.synchronize(device)
        gc.collect()

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            out, lse = varlen.run(binding)
        try:
            baseline_out = None
            baseline_lse = None
            for _ in range(20):
                out.fill_(float("nan"))
                lse.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                if baseline_out is None:
                    baseline_out = out.clone()
                    baseline_lse = lse.clone()
                else:
                    assert torch.equal(out, baseline_out)
                    assert torch.equal(lse, baseline_lse)

            q_off = k_off = 0
            for qlen, klen in zip(q_lens, k_lens):
                ref_out, ref_lse = _reference_segment(
                    q[q_off : q_off + qlen],
                    k[k_off : k_off + klen],
                    v[k_off : k_off + klen],
                    causal=True,
                )
                torch.testing.assert_close(
                    baseline_out[q_off : q_off + qlen].float(),
                    ref_out,
                    atol=0.02,
                    rtol=0.01,
                )
                torch.testing.assert_close(
                    baseline_lse[:, q_off : q_off + qlen].double(),
                    ref_lse,
                    atol=0.005,
                    rtol=0.002,
                )
                q_off += qlen
                k_off += klen
        finally:
            graph.reset()

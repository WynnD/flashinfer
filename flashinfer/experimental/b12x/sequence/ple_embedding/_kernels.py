"""Triton local-shard gather and dequantization for PLE embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from b12x.preparation.types import plan_from_handle, require_prepared

if TYPE_CHECKING:
    from ._contracts import Binding


_BLOCK_D = 128


def _scratch_view(
    scratch: torch.Tensor,
    *,
    offset_bytes: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= int(dim)
    nbytes = numel * int(dtype.itemsize)
    return scratch.narrow(0, int(offset_bytes), nbytes).view(dtype).view(shape)


def _pipeline_scratch_views(
    scratch: torch.Tensor,
    *,
    max_tokens: int,
    head_count: int,
    ids_offset_bytes: int,
    request_ids_offset_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = _scratch_view(
        scratch,
        offset_bytes=ids_offset_bytes,
        shape=(max_tokens, head_count),
        dtype=torch.int64,
    )
    request_ids = _scratch_view(
        scratch,
        offset_bytes=request_ids_offset_bytes,
        shape=(max_tokens,),
        dtype=torch.int32,
    )
    return ids, request_ids


@triton.jit
def _bf16_lookup_kernel(
    weight_ptr,
    ids_ptr,
    num_tokens_ptr,
    out_ptr,
    MAX_TOKENS: tl.constexpr,
    HEAD_COUNT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EMBEDDING_DIM: tl.constexpr,
    TABLE_VOCAB_SIZE: tl.constexpr,
    SHARD_START: tl.constexpr,
    SHARD_END: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPACT_ROWS: tl.constexpr = False,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    columns = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    column_mask = columns < HEAD_DIM
    num_tokens = tl.load(num_tokens_ptr).to(tl.int32)
    token_live = (token < num_tokens) & (num_tokens >= 0) & (num_tokens <= MAX_TOKENS)
    id_offset = token.to(tl.int64) * HEAD_COUNT + head.to(tl.int64)
    embedding_id = tl.load(ids_ptr + id_offset, mask=token_live, other=-1).to(tl.int64)
    local = (
        token_live
        & (embedding_id >= SHARD_START)
        & (embedding_id < SHARD_END)
        & (embedding_id < TABLE_VOCAB_SIZE)
    )
    local_row = tl.where(
        local,
        embedding_id - tl.full((), SHARD_START, tl.int64),
        0,
    ).to(tl.int64)
    if COMPACT_ROWS:
        local_row = id_offset
    row_base = local_row * tl.full((), HEAD_DIM, tl.int64)
    value = tl.load(
        weight_ptr + row_base + columns.to(tl.int64),
        mask=local & column_mask,
        other=0.0,
    ).to(tl.bfloat16)
    out_offset = (
        token.to(tl.int64) * EMBEDDING_DIM
        + head.to(tl.int64) * HEAD_DIM
        + columns.to(tl.int64)
    )
    tl.store(out_ptr + out_offset, tl.where(local, value, 0.0), mask=column_mask)


@triton.jit
def _e4m3fn_u8_to_f32(raw_u8):
    """Exact IEEE FP8 E4M3FN byte -> FP32 decode without hardware FP8 PTX (SM80/SM86)."""
    u = raw_u8.to(tl.uint32)
    sign = (u & 0x80) << 24
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    is_zero = (exp == 0) & (mant == 0)
    is_sub = (exp == 0) & (mant != 0)
    is_nan = (exp == 15) & (mant == 7)
    norm_bits = sign | ((exp + 120) << 23) | (mant << 20)
    norm_f = norm_bits.to(tl.float32, bitcast=True)
    # Subnormal value is (-1)^sign * (mant / 8) * 2^-6 = mant * 2^-9.
    sub_mag = mant.to(tl.float32) * (1.0 / 512.0)
    sub_f = tl.where(sign != 0, -sub_mag, sub_mag)
    zero_f = sign.to(tl.float32, bitcast=True)
    nan_f = (sign | 0x7FC00000).to(tl.float32, bitcast=True)
    return tl.where(
        is_nan,
        nan_f,
        tl.where(is_zero, zero_f, tl.where(is_sub, sub_f, norm_f)),
    )


@triton.jit
def _fp8_lookup_kernel(
    weight_ptr,
    weight_scale_ptr,
    ids_ptr,
    num_tokens_ptr,
    out_ptr,
    MAX_TOKENS: tl.constexpr,
    HEAD_COUNT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EMBEDDING_DIM: tl.constexpr,
    TABLE_VOCAB_SIZE: tl.constexpr,
    SHARD_START: tl.constexpr,
    SHARD_END: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPACT_ROWS: tl.constexpr = False,
    SOFTWARE_FP8: tl.constexpr = False,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    column_block = tl.program_id(2)
    columns = column_block * BLOCK_D + tl.arange(0, BLOCK_D)
    column_mask = columns < HEAD_DIM
    num_tokens = tl.load(num_tokens_ptr).to(tl.int32)
    valid_count = (num_tokens >= 0) & (num_tokens <= MAX_TOKENS)
    token_live = (token < num_tokens) & valid_count
    id_offset = token.to(tl.int64) * HEAD_COUNT + head.to(tl.int64)
    embedding_id = tl.load(ids_ptr + id_offset, mask=token_live, other=-1).to(tl.int64)
    local = (
        token_live
        & (embedding_id >= SHARD_START)
        & (embedding_id < SHARD_END)
        & (embedding_id < TABLE_VOCAB_SIZE)
    )
    local_row = tl.where(
        local,
        embedding_id - tl.full((), SHARD_START, tl.int64),
        0,
    ).to(tl.int64)
    if COMPACT_ROWS:
        local_row = id_offset
    row_base = local_row * tl.full((), HEAD_DIM, tl.int64)
    if SOFTWARE_FP8:
        raw_q = tl.load(
            weight_ptr + row_base + columns.to(tl.int64),
            mask=local & column_mask,
            other=0,
        )
        quantized = _e4m3fn_u8_to_f32(raw_q)
    else:
        quantized = tl.load(
            weight_ptr + row_base + columns.to(tl.int64),
            mask=local & column_mask,
            other=0.0,
        ).to(tl.float32)
    scale = tl.load(weight_scale_ptr).to(tl.float32)
    dequantized = (quantized * scale).to(tl.bfloat16)
    out_offset = (
        token.to(tl.int64) * EMBEDDING_DIM
        + head.to(tl.int64) * HEAD_DIM
        + columns.to(tl.int64)
    )
    tl.store(
        out_ptr + out_offset,
        tl.where(local, dequantized, 0.0),
        mask=column_mask,
    )


@triton.jit
def _nvfp4_lookup_kernel(
    weight_ptr,
    weight_scale_ptr,
    weight_scale_2_ptr,
    ids_ptr,
    num_tokens_ptr,
    out_ptr,
    MAX_TOKENS: tl.constexpr,
    HEAD_COUNT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EMBEDDING_DIM: tl.constexpr,
    TABLE_VOCAB_SIZE: tl.constexpr,
    SHARD_START: tl.constexpr,
    SHARD_END: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPACT_ROWS: tl.constexpr = False,
    SOFTWARE_FP8: tl.constexpr = False,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    columns = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    column_mask = columns < HEAD_DIM
    num_tokens = tl.load(num_tokens_ptr).to(tl.int32)
    token_live = (token < num_tokens) & (num_tokens >= 0) & (num_tokens <= MAX_TOKENS)
    id_offset = token.to(tl.int64) * HEAD_COUNT + head.to(tl.int64)
    embedding_id = tl.load(ids_ptr + id_offset, mask=token_live, other=-1).to(tl.int64)
    local = (
        token_live
        & (embedding_id >= SHARD_START)
        & (embedding_id < SHARD_END)
        & (embedding_id < TABLE_VOCAB_SIZE)
    )
    local_row = tl.where(
        local,
        embedding_id - tl.full((), SHARD_START, tl.int64),
        0,
    ).to(tl.int64)
    if COMPACT_ROWS:
        local_row = id_offset

    packed_row_base = local_row * tl.full((), HEAD_DIM // 2, tl.int64)
    packed = tl.load(
        weight_ptr + packed_row_base + (columns // 2).to(tl.int64),
        mask=local & column_mask,
        other=0,
    ).to(tl.uint8)
    nibble = tl.where(
        (columns & 1) == 0,
        packed & 0x0F,
        (packed >> 4) & 0x0F,
    ).to(tl.int32)
    magnitude_code = nibble & 0x07
    magnitude = tl.where(
        magnitude_code == 0,
        0.0,
        tl.where(
            magnitude_code == 1,
            0.5,
            tl.where(
                magnitude_code == 2,
                1.0,
                tl.where(
                    magnitude_code == 3,
                    1.5,
                    tl.where(
                        magnitude_code == 4,
                        2.0,
                        tl.where(
                            magnitude_code == 5,
                            3.0,
                            tl.where(magnitude_code == 6, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    ).to(tl.float32)
    quantized = tl.where((nibble & 0x08) != 0, -magnitude, magnitude)

    scale_cols = HEAD_DIM // 16
    scale_row_base = local_row * tl.full((), scale_cols, tl.int64)
    if SOFTWARE_FP8:
        raw_scale = tl.load(
            weight_scale_ptr + scale_row_base + (columns // 16).to(tl.int64),
            mask=local & column_mask,
            other=0,
        )
        block_scale = _e4m3fn_u8_to_f32(raw_scale)
    else:
        block_scale = tl.load(
            weight_scale_ptr + scale_row_base + (columns // 16).to(tl.int64),
            mask=local & column_mask,
            other=0.0,
        ).to(tl.float32)
    global_scale = tl.load(weight_scale_2_ptr).to(tl.float32)
    dequantized = (quantized * block_scale * global_scale).to(tl.bfloat16)
    out_offset = (
        token.to(tl.int64) * EMBEDDING_DIM
        + head.to(tl.int64) * HEAD_DIM
        + columns.to(tl.int64)
    )
    tl.store(
        out_ptr + out_offset,
        tl.where(local, dequantized, 0.0),
        mask=column_mask,
    )


@triton.jit
def _exl3_ngram_4bit_lookup_kernel(
    weight_ptr,
    head_bias_ptr,
    ids_ptr,
    num_tokens_ptr,
    out_ptr,
    MAX_TOKENS: tl.constexpr,
    HEAD_COUNT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EMBEDDING_DIM: tl.constexpr,
    TABLE_VOCAB_SIZE: tl.constexpr,
    SHARD_START: tl.constexpr,
    SHARD_END: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPACT_ROWS: tl.constexpr = False,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    columns = tl.arange(0, BLOCK_D)
    column_mask = columns < HEAD_DIM
    num_tokens = tl.load(num_tokens_ptr).to(tl.int32)
    token_live = (token < num_tokens) & (num_tokens >= 0) & (num_tokens <= MAX_TOKENS)
    id_offset = token.to(tl.int64) * HEAD_COUNT + head.to(tl.int64)
    embedding_id = tl.load(ids_ptr + id_offset, mask=token_live, other=-1).to(tl.int64)
    local = (
        token_live
        & (embedding_id >= SHARD_START)
        & (embedding_id < SHARD_END)
        & (embedding_id < TABLE_VOCAB_SIZE)
    )
    local_row = tl.where(
        local,
        embedding_id - tl.full((), SHARD_START, tl.int64),
        0,
    ).to(tl.int64)
    if COMPACT_ROWS:
        local_row = id_offset
    words_per_row = 1 + HEAD_DIM // 4
    row_base = local_row * tl.full((), words_per_row, tl.int64)
    raw_scale = tl.load(weight_ptr + row_base, mask=local, other=0)
    scale = raw_scale.to(tl.float16, bitcast=True).to(tl.float32)

    state = tl.zeros((BLOCK_D,), dtype=tl.int64)
    for j in tl.static_range(4):
        q = columns - j
        q = tl.where(q < 0, q + HEAD_DIM, q)
        word = tl.load(
            weight_ptr + row_base + (1 + q // 4).to(tl.int64),
            mask=local & column_mask,
            other=0,
        ).to(tl.int32)
        nibble = ((word & 0xFFFF) >> ((q & 3) * 4)) & 0xF
        state = state | (nibble.to(tl.int64) << (4 * j))
    prod = (state * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (
        (prod & 0xFF)
        + ((prod >> 8) & 0xFF)
        + ((prod >> 16) & 0xFF)
        + ((prod >> 24) & 0xFF)
    )
    val_f32 = (1024 + bsum).to(tl.float32) * 0.00676727294921875 + (-10.3828125)
    val = val_f32.to(tl.float16).to(tl.float32)
    bias = tl.load(
        head_bias_ptr + head.to(tl.int64) * HEAD_DIM + columns.to(tl.int64),
        mask=column_mask,
        other=0.0,
    ).to(tl.float32)
    dequantized = (val * scale + bias).to(tl.bfloat16)
    out_offset = (
        token.to(tl.int64) * EMBEDDING_DIM
        + head.to(tl.int64) * HEAD_DIM
        + columns.to(tl.int64)
    )
    tl.store(
        out_ptr + out_offset,
        tl.where(local, dequantized, 0.0),
        mask=column_mask,
    )


@torch.library.custom_op(
    "b12x::ple_embedding_pipeline",
    mutates_args=("scratch", "out"),
)
def _pipeline_op(
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    weight_scale_2: torch.Tensor | None,
    token_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    committed_history: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    multipliers: torch.Tensor,
    prime_sizes: torch.Tensor,
    table_offsets: torch.Tensor,
    scratch: torch.Tensor,
    out: torch.Tensor,
    token_count: int,
    plan_handle: int,
) -> None:
    state = require_prepared(
        plan_from_handle(plan_handle), "sequence.ple_embedding", out.device
    )
    state.run_tensors(
        weight,
        weight_scale,
        weight_scale_2,
        token_ids,
        query_start_loc,
        committed_history,
        num_seqs,
        num_tokens,
        multipliers,
        prime_sizes,
        table_offsets,
        scratch,
        out,
        token_count=token_count,
    )


@_pipeline_op.register_fake
def _pipeline_fake(
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    weight_scale_2: torch.Tensor | None,
    token_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    committed_history: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    multipliers: torch.Tensor,
    prime_sizes: torch.Tensor,
    table_offsets: torch.Tensor,
    scratch: torch.Tensor,
    out: torch.Tensor,
    token_count: int,
    plan_handle: int,
) -> None:
    del weight, weight_scale, weight_scale_2, token_ids, query_start_loc
    del committed_history, num_seqs, num_tokens, multipliers, prime_sizes
    del table_offsets, scratch, out, token_count, plan_handle


def run_pipeline(binding: Binding, *, token_count: int) -> None:
    geometry = binding._hash_binding.geometry
    torch.ops.b12x.ple_embedding_pipeline(
        binding.weight,
        binding.weight_scale,
        binding.weight_scale_2,
        binding.token_ids,
        binding.query_start_loc,
        binding.committed_history,
        binding.num_seqs,
        binding.num_tokens,
        geometry.multipliers,
        geometry.prime_sizes,
        geometry.table_offsets,
        binding.scratch,
        binding.out,
        token_count,
        binding.plan.handle,
    )


__all__ = ["run_pipeline"]

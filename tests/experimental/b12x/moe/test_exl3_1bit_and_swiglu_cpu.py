"""CPU-only tests for 1-bit MUL1 trellis metadata and SwiGLU small-M MoE geometry."""

from __future__ import annotations

import random

import pytest

from b12x.moe._shared.kernels import exl3_small_m_moe as moe_mod
from b12x.moe._shared.trellis_codebooks import (
    TRELLIS256_BITS,
    decode_trellis_rate_nibble,
    encode_trellis_rate_nibble,
    normalize_trellis_bits,
    trellis_half_bits,
    trellis_tile_bytes,
    trellis_tile_i16,
    trellis_tile_u32,
    trellis_unit_bytes,
    validate_codebook_bits,
)


def _ring_geom(
    lane: int, weight_offset: int, weight_count: int, bits: int
) -> tuple[int, int, int, int]:
    """Python mirror of ``trellis256_lane_geom_bits`` for integer bitrates."""
    ring = 8 * bits
    b1 = (8 * lane + weight_offset + 257) * bits
    b0 = b1 - 16
    b2 = b1 + (weight_count - 1) * bits
    i0 = b0 >> 5
    i2 = (b2 - 1) >> 5
    ia = i0 - ring * (1 if i0 >= ring else 0)
    ib = i2 - ring * (1 if i2 >= ring else 0)
    s2 = (i2 + 1) * 32 - b2
    return ia, ib, s2, i2 - i0


def test_one_bit_trellis_rate_metadata():
    assert normalize_trellis_bits(1) == 1
    assert trellis_half_bits(1) == 2
    assert trellis_tile_i16(1) == 16
    assert trellis_tile_u32(1) == 8
    assert trellis_tile_bytes(1) == 32
    assert trellis_unit_bytes(1) == 4
    assert encode_trellis_rate_nibble(1) == 1
    assert decode_trellis_rate_nibble(1) == 1
    assert 1 in TRELLIS256_BITS


def test_one_bit_codebook_restricted_to_mul1():
    validate_codebook_bits("mul1", 1)
    for codebook in ("mcg", "lut_e4m3", "lut_fp16", "procedural_npk"):
        with pytest.raises(ValueError, match="1-bit trellis rate is defined only"):
            validate_codebook_bits(codebook, 1)


@pytest.mark.parametrize(
    ("gate_bits", "up_bits"),
    [(1, 1), (1.5, 1.5), (1, 1.5), (1.5, 1), *[(b, b) for b in (2, 3, 4, 5, 6)]],
)
def test_swiglu_w13_bridge_kernel_shared_memory_budget(gate_bits, up_bits):
    kernel = moe_mod.EXL3MoESmallMSwiGLUW13BridgeKernel(
        size_k=2560,
        size_n=640,
        top_k=10,
        gate_bits=gate_bits,
        up_bits=up_bits,
        warps_k=4,
    )
    assert kernel.size_k == 2560 and kernel.size_n == 640
    assert kernel.top_k == 10
    assert kernel.shared_memory_bytes <= moe_mod._SM8X_MAX_SHARED_BYTES
    assert (
        kernel.shared_memory_bytes
        == (
            max(
                kernel.w_pool_u32,
                kernel.red_pool_u32,
            )
            + kernel.size_k // 2
        )
        * 4
    )


@pytest.mark.parametrize(
    ("gate_bits", "up_bits"),
    [(1, 1), (1.5, 1.5), (1, 1.5), (1.5, 1)],
)
def test_swiglu_w13_bridge_compile_result_trellis_bytes(gate_bits, up_bits):
    result = moe_mod.MoESmallMSwiGLUW13CompileResult(
        compiled="bridge",
        size_k=2560,
        size_n=640,
        top_k=10,
        gate_bits=gate_bits,
        up_bits=up_bits,
        in_dtype_name="bfloat16",
        warps_k=4,
    )
    gate_tile = 4 * trellis_half_bits(gate_bits)
    up_tile = 4 * trellis_half_bits(up_bits)
    assert result.gate_expert_trellis_bytes == (
        (2560 // 16) * (640 // 16) * gate_tile * 4
    )
    assert result.up_expert_trellis_bytes == ((2560 // 16) * (640 // 16) * up_tile * 4)


def test_w2_reduce_kernel_accepts_one_bit_trellis():
    w2 = moe_mod.EXL3MoESmallMW2ReduceKernel(
        size_k=640,
        size_n=2560,
        top_k=10,
        bits=1,
        out_is_bf16=True,
        warps_k=4,
        split_k=1,
    )
    assert w2.bits == 1
    assert w2.tile_u32 == 8
    assert w2.shared_memory_bytes <= moe_mod._SM8X_MAX_SHARED_BYTES


def test_lane_geom_bits_1_reference_all_lanes():
    """Bit-exact Python reference of ``trellis256_lane_geom_bits`` for bits=1."""
    bits = 1
    ring_words = 8 * bits
    rng = random.Random(0x1B17)
    words = [rng.getrandbits(32) for _ in range(ring_words)]
    for lane in range(32):
        ia, ib, s2, span = _ring_geom(lane, 0, 8, bits)
        # The 8 weights of a 1 bpw lane occupy 8 consecutive ring bits plus
        # the 15-bit window overlap, so at most two 32-bit words cover them.
        assert 0 <= ia < ring_words
        assert 0 <= ib < ring_words
        assert span <= 1
        assert 0 <= s2 < 32
        merged = (words[ia] << 32) | words[ib]
        win_a = (merged >> s2) & 0xFFFFFFFF
        win_b = (merged >> (s2 + 4 * bits)) & 0xFFFFFFFF
        for slot in range(8):
            source = win_b if slot < 4 else win_a
            shift = (3 - (slot & 3)) * bits
            got = (source >> shift) & 0xFFFF
            idx = lane * 8 + slot
            end_bit = (idx + 257) * bits
            start_bit = end_bit - 16
            first_word = (start_bit // 32) % ring_words
            last_word = ((end_bit - 1) // 32) % ring_words
            extra_shift = ((end_bit - 1) // 32) * 32 + 32 - end_bit
            reference_merge = (words[first_word] << 32) | words[last_word]
            expected = (reference_merge >> extra_shift) & 0xFFFF
            assert got == expected, (lane, slot, got, expected)

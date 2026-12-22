"""Software FP32 -> FP8 E4M3FN Triton conversion for SM80/SM86 targets."""

from __future__ import annotations

import triton
import triton.language as tl

from b12x._lib.compile_plan import register_native_triton_jit


@triton.jit
def f32_to_e4m3fn_u8(val):
    """Convert FP32 values to FP8 E4M3FN uint8 encodings with round-to-nearest-even.

    Clamps finite magnitudes to 448.0, handles normal and subnormal E4M3FN
    ranges, and preserves NaN payloads as 0x7F (with sign bit).
    """
    x = val.to(tl.float32)
    bits = x.to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    clamped = tl.minimum(tl.abs(x), 448.0)
    cbits = clamped.to(tl.uint32, bitcast=True)
    exp = ((cbits >> 23) & 0xFF).to(tl.int32)
    mant = cbits & 0x7FFFFF
    # Normal E4M3FN: unbiased exp >= -6 -> fp32 exp >= 121.
    e_norm = exp - 120
    # Round-to-nearest-even from 23-bit mantissa to 3-bit mantissa (shift 20).
    mant_hi = mant >> 20
    mant_rem = mant & 0xFFFFF
    round_up = (mant_rem > 0x80000) | ((mant_rem == 0x80000) & ((mant_hi & 1) != 0))
    m_norm = mant_hi + tl.where(round_up, 1, 0)
    carry = m_norm >= 8
    e_norm = e_norm + tl.where(carry, 1, 0)
    m_norm = tl.where(carry, 0, m_norm)
    norm_u8 = tl.minimum(((e_norm.to(tl.uint32) << 3) | m_norm), 0x7E)
    # Subnormal E4M3FN: value = k * 2^-9, k in 0..7 -> scale by 2^9 = 512.0 and RNE.
    sub_scaled = clamped * 512.0
    sub_floor = tl.floor(sub_scaled)
    sub_frac = sub_scaled - sub_floor
    sub_i = sub_floor.to(tl.uint32)
    sub_up = (sub_frac > 0.5) | ((sub_frac == 0.5) & ((sub_i & 1) != 0))
    sub_u8 = sub_i + tl.where(sub_up, 1, 0)
    mag_u8 = tl.where(exp >= 121, norm_u8, sub_u8)
    out = tl.where(is_nan, 0x7F, mag_u8) | sign
    return out.to(tl.uint8)


register_native_triton_jit(f32_to_e4m3fn_u8)

__all__ = ["f32_to_e4m3fn_u8"]

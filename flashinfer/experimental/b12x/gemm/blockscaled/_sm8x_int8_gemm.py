"""Ampere/Ada (SM8x) INT8 Tensor-Core dense GEMMs and BF16 -> INT8 quantizers.

Every kernel in this module uses only baseline SM80 PTX: ``cp.async`` (4/8/16
bytes, no bulk copies, no mbarriers), ``ldmatrix.m8n8``, ``ld.shared``,
``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`` and
``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``.  The same PTX is valid
on every later client architecture, which is how the kernels can be validated
on newer parts, but the tile shapes target SM80/SM86/SM89 (``<= 48 KiB`` static
shared memory and ``<= 128`` registers per thread so two 256-thread CTAs share
one SM on SM86/SM89).

Kernels
-------
``Sm8xW8A8PerChannelGemm``
    INT8 activations ``[M, K]`` with per-row FP32 scales against INT8 weights
    ``[N, K]`` with per-channel FP32 scales.  The whole K loop accumulates in
    INT32 and the epilogue applies ``s_a[m] * s_w[n]`` once.
``Sm8xQ8W8A8Gemm``
    ``BlockQuantLinearWeight('q8_0')`` storage read in place (values
    ``[N/B, K/32, B, 32]``, FP16 block scales ``[K/32, N]``).  Activations are
    quantized per ``(m, K32)`` block.
``Sm8xW4A8Gemm``
    ``MXFP4LinearWeight`` / ``NVFP4LinearWeight`` storage read in place.  Each
    E2M1 nibble expands in registers to the exact signed integer ``2 * e2m1``
    (no weight requantization error).  NVFP4's two 16-element groups per K32
    block run as two half-masked K32 MMAs, so the per-16 E4M3 scales are
    applied exactly as well.
``Sm8xMxfp8W8A16Gemm``
    ``MXFP8LinearWeight`` storage read in place.  E4M3 bytes expand exactly to
    BF16 with integer bit operations (no FP8 conversion PTX) and are multiplied
    by their UE8M0 scale with one exact BF16 FMA before a BF16 MMA, so the
    activation is never quantized.

Per-K32 block scaling (Q8_0 and W4A8)
-------------------------------------
Each K32 block's INT32 MMA starts from the integer bit pattern of
``1.5 * 2**23``, so the result reinterprets directly as the FP32 value
``1.5 * 2**23 + block_sum`` (exact because ``|block_sum| <= 32 * 127 * 127``).
``fma(x, s_w, -1.5 * 2**23 * s_w)`` then yields ``round(block_sum * s_w)`` with
a single rounding (the bias product is exact for FP16, UE8M0 and E4M3 scales),
and a second FMA folds in ``s_a`` into the FP32 running accumulator.  This
avoids slow integer-to-float conversions on SM86/SM89.

Weights-side K-permutation (W4A8)
---------------------------------
``ldmatrix`` hands each MMA thread ``t`` the eight nibbles ``k = 8t .. 8t+7``
of a K32 block, which become MMA K slots ``4t .. 4t+3`` and ``16+4t .. 19+4t``.
The internal activation quantizer writes the matching slot order, so the
activation operand still loads with plain ``ldmatrix.x4``.

All launches are allocation free given caller-owned outputs/workspaces and are
CUDA-graph safe after the first (compiling) call for a given weight shape.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    cp_async_u64_shared_global,
    ld_global_nc_v4_u32,
    ld_shared_u16_zx,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32, int8_mma_m16n8k32_s32
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
)
from b12x._lib.utils.pointers import make_ptr

__all__ = [
    "Sm8xMxfp8W8A16Gemm",
    "Sm8xQ8W8A8Gemm",
    "Sm8xW4A8Gemm",
    "Sm8xW8A8PerChannelGemm",
    "is_sm8x_int8_gemm_supported",
    "quantize_bf16_to_int8_k32",
    "quantize_bf16_to_int8_per_row",
    "sm8x_mxfp4_w4a8_gemm",
    "sm8x_mxfp8_w8a16_gemm",
    "sm8x_nvfp4_w4a8_gemm",
    "sm8x_q8_0_w8a8_gemm",
    "sm8x_gemm_workspace_bytes",
    "compile_sm8x_gemm",
    "sm8x_q8_0_w8a8_workspace_bytes",
    "sm8x_w4a8_workspace_bytes",
    "sm8x_w8a8_per_channel_gemm",
]

_THREADS = 256
_WARPS = _THREADS // 32
_TILE_N = 128
_TILE_K = 64
_GROUP_M = 8
_SMEM_LIMIT = 48 * 1024

_MODE_CHANNEL = 0
_MODE_Q8_0 = 1
_MODE_MXFP4 = 2
_MODE_NVFP4 = 3
_MODE_NAMES = {
    _MODE_CHANNEL: "w8a8_channel",
    _MODE_Q8_0: "q8_0",
    _MODE_MXFP4: "mxfp4",
    _MODE_NVFP4: "nvfp4",
}

_QUANT_PER_ROW = 0
_QUANT_K32 = 1

# INT32 bit pattern of FP32 1.5 * 2**23: (MAGIC_I32 + s) reinterprets as
# 1.5 * 2**23 + s exactly for |s| < 2**22.
_MAGIC_I32 = 0x4B400000
_MAGIC_F32 = 12582912.0


def is_sm8x_int8_gemm_supported(device: torch.device | int | None = None) -> bool:
    """Return whether ``device`` is an Ampere/Ada (SM8x) part these kernels target."""
    if not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major == 8


# =============================================================================
# Device helpers (baseline SM80 PTX only)
# =============================================================================


@dsl_user_op
def _ld_shared_u32(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    """Ordered 32-bit shared load (never hoisted across stage barriers)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_f32(smem_addr: Int32, *, loc=None, ip=None) -> Float32:
    """Ordered 32-bit FP32 shared load."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_u8(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    """Ordered shared byte load, zero-extended to 32 bits."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u8 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Read-only global byte load, zero-extended to 32 bits."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u8 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Read-only global FP32 load."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Round two FP32 values to a packed BF16x2 register (``lo`` in bits 15:0)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(hi).ir_value(loc=loc, ip=ip),
                Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _s32_to_f32(value: Int32, *, loc=None, ip=None) -> Float32:
    """Round-to-nearest INT32 -> FP32 conversion."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(value).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f32.s32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _magic_block_fma(
    biased: Int32,
    s_w: Float32,
    neg_bias_w: Float32,
    s_a: Float32,
    acc: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """``acc + round(block_sum * s_w) * s_a`` from a magic-biased INT32 MMA result.

    ``biased`` holds ``MAGIC_I32 + block_sum``; its FP32 view is
    ``1.5 * 2**23 + block_sum``.  ``neg_bias_w`` must be ``-1.5 * 2**23 * s_w``.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int32(biased).ir_value(loc=loc, ip=ip),
                Float32(s_w).ir_value(loc=loc, ip=ip),
                Float32(neg_bias_w).ir_value(loc=loc, ip=ip),
                Float32(s_a).ir_value(loc=loc, ip=ip),
                Float32(acc).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f32 x, y;
                mov.b32 x, $1;
                fma.rn.f32 y, x, $2, $3;
                fma.rn.f32 $0, y, $4, $5;
            }""",
            "=f,r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e2m1x8_to_s8x8(packed: Uint32, *, loc=None, ip=None):
    """Expand eight E2M1 nibbles into exact signed INT8 ``2 * e2m1`` lanes.

    Nibble ``i`` (bits ``4i+3:4i``) becomes byte ``i % 4`` of output ``i // 4``.
    Two byte-permute LUTs hold the positive magnitudes ``{0,1,2,3,4,6,8,12}``
    and their negations; a third ``prmt`` expands each sign bit to a byte mask.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b32 sel, selh, sg, sgh, p, n, m, lp0, lp1, ln0, ln1, lm, z;
            mov.b32 lp0, 0x03020100;
            mov.b32 lp1, 0x0C080604;
            mov.b32 ln0, 0xFDFEFF00;
            mov.b32 ln1, 0xF4F8FAFC;
            mov.b32 lm, 0x0000FF00;
            mov.b32 z, 0;
            and.b32 sel, $2, 0x77777777;
            shr.u32 selh, sel, 16;
            shr.u32 sg, $2, 3;
            and.b32 sg, sg, 0x11111111;
            shr.u32 sgh, sg, 16;
            prmt.b32 p, lp0, lp1, sel;
            prmt.b32 n, ln0, ln1, sel;
            prmt.b32 m, lm, z, sg;
            lop3.b32 $0, p, n, m, 0xD8;
            prmt.b32 p, lp0, lp1, selh;
            prmt.b32 n, ln0, ln1, selh;
            prmt.b32 m, lm, z, sgh;
            lop3.b32 $1, p, n, m, 0xD8;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ue8m0_half_to_f32(byte: Uint32, *, loc=None, ip=None) -> Float32:
    """Exact ``0.5 * 2**(e - 127)`` for a UE8M0 byte (byte 0 -> ``2**-128``)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(byte).ir_value(loc=loc, ip=ip)],
            """{
                .reg .pred pz;
                .reg .b32 e, bits;
                .reg .f32 f;
                and.b32 e, $1, 0xFF;
                shl.b32 bits, e, 23;
                setp.eq.u32 pz, e, 0;
                @pz mov.b32 bits, 0x00400000;
                mov.b32 f, bits;
                mul.rn.f32 $0, f, 0f3F000000;
            }""",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3_half_to_f32(byte: Uint32, *, loc=None, ip=None) -> Float32:
    """Exact ``0.5 * e4m3`` from integer bit operations (subnormals included)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(byte).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 b, mag, sgn, bits;
                .reg .f32 f;
                and.b32 b, $1, 0xFF;
                and.b32 mag, b, 0x7F;
                shl.b32 mag, mag, 20;
                and.b32 sgn, b, 0x80;
                shl.b32 sgn, sgn, 24;
                or.b32 bits, mag, sgn;
                mov.b32 f, bits;
                mul.rn.f32 $0, f, 0f7B000000;
            }""",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    """Exact FP16x2 -> two FP32 values (low half first)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 lo, hi;
            mov.b32 {lo, hi}, $2;
            cvt.f32.f16 $0, lo;
            cvt.f32.f16 $1, hi;
        }""",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ue8m0_to_bf16x2(byte: Uint32, *, loc=None, ip=None) -> Uint32:
    """Exact UE8M0 -> broadcast BF16x2 (byte 0 -> subnormal ``2**-127``)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(byte).ir_value(loc=loc, ip=ip)],
            """{
                .reg .pred pz, pn;
                .reg .b32 e, h, s;
                and.b32 e, $1, 0xFF;
                shl.b32 h, e, 7;
                setp.eq.u32 pz, e, 0;
                setp.eq.u32 pn, e, 255;
                @pz mov.b32 h, 0x00000040;
                @pn mov.b32 h, 0x00007FFF;
                shl.b32 s, h, 16;
                or.b32 $0, s, h;
            }""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x4_to_scaled_bf16x2x2(
    packed: Uint32, scale_bf16x2: Uint32, *, loc=None, ip=None
):
    """Exact SM80 E4M3x4 -> BF16x2x2 dequant, then one exact BF16 scale multiply.

    Each byte's sign/exponent/mantissa bits move into BF16 position with
    ``prmt``/shift/``lop3``; multiplying by ``2**120`` with ``fma.rn.bf16x2``
    corrects the exponent bias exactly (subnormals included).  The second FMA
    applies the UE8M0 block scale, equal to ``value.to(bf16) * scale.to(bf16)``.
    Returns ``(bf16x2(b0, b1), bf16x2(b2, b3))``.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(packed).ir_value(loc=loc, ip=ip),
            Uint32(scale_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b32 z, x0, x1, s0, s1, v0, v1, bias, nz;
            mov.b32 z, 0;
            mov.b32 bias, 0x7B807B80;
            mov.b32 nz, 0x80008000;
            prmt.b32 x0, $2, z, 0x1404;
            prmt.b32 x1, $2, z, 0x3424;
            shr.u32 s0, x0, 4;
            shr.u32 s1, x1, 4;
            and.b32 s0, s0, 0x07F007F0;
            and.b32 s1, s1, 0x07F007F0;
            lop3.b32 v0, x0, nz, s0, 0xEA;
            lop3.b32 v1, x1, nz, s1, 0xEA;
            fma.rn.bf16x2 v0, v0, bias, nz;
            fma.rn.bf16x2 v1, v1, bias, nz;
            fma.rn.bf16x2 $0, v0, $3, nz;
            fma.rn.bf16x2 $1, v1, $3, nz;
        }""",
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bf16x8_absmax(
    w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None
) -> Float32:
    """Absolute maximum of eight packed BF16 values, in FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(w0).ir_value(loc=loc, ip=ip),
                Uint32(w1).ir_value(loc=loc, ip=ip),
                Uint32(w2).ir_value(loc=loc, ip=ip),
                Uint32(w3).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 l0, h0, l1, h1, l2, h2, l3, h3;
                .reg .f32 a, b, c, d, e, f, g, h;
                shl.b32 l0, $1, 16;
                and.b32 h0, $1, 0xFFFF0000;
                shl.b32 l1, $2, 16;
                and.b32 h1, $2, 0xFFFF0000;
                shl.b32 l2, $3, 16;
                and.b32 h2, $3, 0xFFFF0000;
                shl.b32 l3, $4, 16;
                and.b32 h3, $4, 0xFFFF0000;
                mov.b32 a, l0;
                mov.b32 b, h0;
                mov.b32 c, l1;
                mov.b32 d, h1;
                mov.b32 e, l2;
                mov.b32 f, h2;
                mov.b32 g, l3;
                mov.b32 h, h3;
                abs.f32 a, a;
                abs.f32 b, b;
                abs.f32 c, c;
                abs.f32 d, d;
                abs.f32 e, e;
                abs.f32 f, f;
                abs.f32 g, g;
                abs.f32 h, h;
                max.f32 a, a, b;
                max.f32 c, c, d;
                max.f32 e, e, f;
                max.f32 g, g, h;
                max.f32 a, a, c;
                max.f32 e, e, g;
                max.f32 $0, a, e;
            }""",
            "=f,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _int8_scale_from_amax(amax: Float32, *, loc=None, ip=None) -> Float32:
    """``max(amax / 127, 1e-12)`` matching PyTorch's FP32 ``tensor / 127.0``.

    PyTorch lowers division by a Python scalar to a multiply by the FP32
    reciprocal, so this uses ``amax * fp32(1/127)`` for bit-exact parity.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 s;
                mul.rn.f32 s, $1, 0f3C010204;
                max.f32 $0, s, 0f2B8CBCCC;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _quant_bf16x4_to_s8x4(
    w0: Uint32, w1: Uint32, scale: Float32, *, loc=None, ip=None
) -> Uint32:
    """``clamp(rint(x / scale), -127, 127)`` for four packed BF16 values."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(w0).ir_value(loc=loc, ip=ip),
                Uint32(w1).ir_value(loc=loc, ip=ip),
                Float32(scale).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 u0, u1, u2, u3, p01, p23;
                .reg .f32 x0, x1, x2, x3;
                .reg .s32 i0, i1, i2, i3;
                shl.b32 u0, $1, 16;
                and.b32 u1, $1, 0xFFFF0000;
                shl.b32 u2, $2, 16;
                and.b32 u3, $2, 0xFFFF0000;
                mov.b32 x0, u0;
                mov.b32 x1, u1;
                mov.b32 x2, u2;
                mov.b32 x3, u3;
                div.rn.f32 x0, x0, $3;
                div.rn.f32 x1, x1, $3;
                div.rn.f32 x2, x2, $3;
                div.rn.f32 x3, x3, $3;
                cvt.rni.s32.f32 i0, x0;
                cvt.rni.s32.f32 i1, x1;
                cvt.rni.s32.f32 i2, x2;
                cvt.rni.s32.f32 i3, x3;
                max.s32 i0, i0, -127;
                max.s32 i1, i1, -127;
                max.s32 i2, i2, -127;
                max.s32 i3, i3, -127;
                min.s32 i0, i0, 127;
                min.s32 i1, i1, 127;
                min.s32 i2, i2, 127;
                min.s32 i3, i3, 127;
                prmt.b32 p01, i0, i1, 0x0040;
                prmt.b32 p23, i2, i3, 0x0040;
                prmt.b32 $0, p01, p23, 0x5410;
            }""",
            "=r,r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u32_pred(
    addr: Int64, value: Uint32, pred: Int32, *, loc=None, ip=None
) -> None:
    """Store one 32-bit word when ``pred`` is nonzero."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.u32 [$0], $1; }",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# BF16 -> INT8 activation quantizers
# =============================================================================


class _Sm8xInt8ActQuantKernel:
    """Single-launch BF16 -> INT8 quantizer (per-row or per-(m, K32) scales).

    ``slot_order`` (K32 mode only) writes each 32-element block in the W4A8
    MMA K-slot order: storage byte ``4i + j`` holds element ``8i + j`` and byte
    ``16 + 4i + j`` holds element ``8i + 4 + j`` (``i, j < 4``).
    """

    def __init__(self, mode: int, k: int, slot_order: bool = False):
        self.mode = int(mode)
        self.k = int(k)
        self.slot_order = bool(slot_order)
        if self.k <= 0 or self.k % 32:
            raise ValueError(f"INT8 activation quantizer requires K % 32 == 0, got {k}")
        if self.slot_order and self.mode != _QUANT_K32:
            raise ValueError("slot_order is only defined for K32 block scales")
        self.chunks = self.k // 8
        self.kb = self.k // 32
        self.row_iters = (self.chunks + 31) // 32

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        q: cute.Pointer,
        scale: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.mode == _QUANT_K32):
            total = m * Int32(self.chunks)
            grid_x = (total + Int32(_THREADS - 1)) // Int32(_THREADS)
            self.kernel_k32(x, q, scale, m).launch(
                grid=(grid_x, 1, 1), block=(_THREADS, 1, 1), stream=stream
            )
        else:
            grid_x = (m + Int32(_WARPS - 1)) // Int32(_WARPS)
            self.kernel_row(x, q, scale, m).launch(
                grid=(grid_x, 1, 1), block=(_THREADS, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel_k32(
        self, x: cute.Pointer, q: cute.Pointer, scale: cute.Pointer, m: Int32
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        total = m * Int32(self.chunks)
        idx = Int32(bid) * Int32(_THREADS) + Int32(tid)
        valid = idx < total
        idx_c = cutlass.min(idx, total - Int32(1))
        row = idx_c // Int32(self.chunks)
        c = idx_c - row * Int32(self.chunks)
        x_base = Int64(x.toint())
        q_base = Int64(q.toint())
        s_base = Int64(scale.toint())
        elem = Int64(row) * Int64(self.k) + Int64(c) * Int64(8)
        w0, w1, w2, w3 = ld_global_nc_v4_u32(x_base + elem * Int64(2))
        amax = _bf16x8_absmax(w0, w1, w2, w3)
        amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
        s = _int8_scale_from_amax(amax)
        q0 = _quant_bf16x4_to_s8x4(w0, w1, s)
        q1 = _quant_bf16x4_to_s8x4(w2, w3, s)
        if valid:
            if cutlass.const_expr(self.slot_order):
                blk = Int64(row) * Int64(self.k) + Int64(c >> 2) * Int64(32)
                dst = q_base + blk + Int64((c & Int32(3)) * Int32(4))
                st_global_u32(dst, q0)
                st_global_u32(dst + Int64(16), q1)
            else:
                st_global_v2_u32(q_base + elem, q0, q1)
            if (c & Int32(3)) == Int32(0):
                s_off = Int64(row) * Int64(self.kb) + Int64(c >> 2)
                st_global_f32(s_base + s_off * Int64(4), s)

    @cute.kernel
    def kernel_row(
        self, x: cute.Pointer, q: cute.Pointer, scale: cute.Pointer, m: Int32
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = Int32(tid) // Int32(32)
        lane = Int32(tid) & Int32(31)
        row = Int32(bid) * Int32(_WARPS) + warp
        valid_row = row < m
        row_c = cutlass.min(row, m - Int32(1))
        x_row = Int64(x.toint()) + Int64(row_c) * Int64(self.k * 2)
        q_row = Int64(q.toint()) + Int64(row_c) * Int64(self.k)
        amax_r = cute.make_rmem_tensor((1,), Float32)
        amax_r[0] = Float32(0.0)
        for it in cutlass.range(self.row_iters):
            c = cutlass.min(Int32(it) * Int32(32) + lane, Int32(self.chunks - 1))
            w0, w1, w2, w3 = ld_global_nc_v4_u32(x_row + Int64(c) * Int64(16))
            amax_r[0] = _fmax(amax_r[0], _bf16x8_absmax(w0, w1, w2, w3))
        amax = amax_r[0]
        for sh in cutlass.range_constexpr(5):
            amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=16 >> sh))
        s = _int8_scale_from_amax(amax)
        for it in cutlass.range(self.row_iters):
            c = Int32(it) * Int32(32) + lane
            if valid_row and c < Int32(self.chunks):
                w0, w1, w2, w3 = ld_global_nc_v4_u32(x_row + Int64(c) * Int64(16))
                q0 = _quant_bf16x4_to_s8x4(w0, w1, s)
                q1 = _quant_bf16x4_to_s8x4(w2, w3, s)
                st_global_v2_u32(q_row + Int64(c) * Int64(8), q0, q1)
        if valid_row and lane == Int32(0):
            st_global_f32(Int64(scale.toint()) + Int64(row_c) * Int64(4), s)


@program_cache
def _compile_act_quant(ordinal: int, mode: int, k: int, slot_order: bool):
    kernel = _Sm8xInt8ActQuantKernel(mode, k, slot_order)
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.sm8x_int8_act_quant",
                1,
                (int(mode), int(k), bool(slot_order)),
            ),
        )

    def run(x, q, scale, stream):
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(Uint8, q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(
                    Float32, scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32(x.shape[0]),
                cuda_stream_from_int_or_current(stream),
            ),
        )

    return attach_programs(run, raw)


# =============================================================================
# INT8 Tensor-Core GEMM (W8A8 per-channel, Q8_0, MXFP4, NVFP4)
# =============================================================================


class _Sm8xInt8MmaGemm:
    """2-/3-stage ``cp.async`` INT8 ``mma.sync`` GEMM, ``TILE_N=128``, ``TILE_K=64``.

    Eight warps tile the CTA as 2 (M) x 4 (N); each warp owns
    ``tile_m / 2`` rows x 32 columns (``tile_m / 32`` m16 tiles x 4 n8 tiles).
    Shared-memory 16-byte chunks are XOR-swizzled so every ``ldmatrix`` phase
    touches eight distinct bank groups.  CTAs are rasterized in
    ``GROUP_M``-row super-tiles for L2 reuse.
    """

    mode: int = _MODE_CHANNEL

    def __init__(
        self,
        n: int,
        k: int,
        *,
        tile_m: int = 128,
        stages: int = 3,
        q8_tile_b: int = 0,
        gs_reciprocal: bool = False,
    ):
        self.n = int(n)
        self.k = int(k)
        self.tile_m = int(tile_m)
        self.stages = int(stages)
        self.q8_tile_b = int(q8_tile_b)
        self.gs_reciprocal = bool(gs_reciprocal)
        if self.n <= 0 or self.n % 8:
            raise ValueError(f"SM8x INT8 GEMM requires N % 8 == 0, got {self.n}")
        if self.k <= 0 or self.k % _TILE_K:
            raise ValueError(f"SM8x INT8 GEMM requires K % {_TILE_K} == 0, got {k}")
        if self.tile_m not in (64, 128):
            raise ValueError(f"tile_m must be 64 or 128, got {tile_m}")
        if self.stages < 2:
            raise ValueError("stages must be >= 2")
        if self.mode == _MODE_Q8_0 and self.q8_tile_b not in (8, 128):
            raise ValueError("Q8_0 tile width must be 8 or 128")

        self.per_kb = self.mode != _MODE_CHANNEL
        self.fp4 = self.mode in (_MODE_MXFP4, _MODE_NVFP4)
        self.warp_m = self.tile_m // 2
        self.mt = self.warp_m // 16
        self.nt = 4
        self.k_tiles = self.k // _TILE_K
        self.kb_total = self.k // 32
        self.n_tiles = (self.n + _TILE_N - 1) // _TILE_N
        group = 16 if self.mode == _MODE_NVFP4 else 32
        self.sf_kt = ((self.k // group) + 3) // 4

        self.b_row_bytes = _TILE_K // 2 if self.fp4 else _TILE_K
        self.a_bytes = self.tile_m * _TILE_K
        self.b_bytes = _TILE_N * self.b_row_bytes
        self.sa_bytes = self.tile_m * 8 if self.per_kb else 0
        self.sw_bytes = 512 if self.per_kb else 0
        self.a_off = 0
        self.b_off = self.a_bytes
        self.sa_off = self.b_off + self.b_bytes
        self.sw_off = self.sa_off + self.sa_bytes
        self.stage_bytes = self.sw_off + self.sw_bytes
        self.smem_bytes = self.stages * self.stage_bytes
        if self.smem_bytes > _SMEM_LIMIT:
            raise ValueError(
                f"{self.stages}-stage tile_m={self.tile_m} needs {self.smem_bytes} B "
                f"shared memory (> {_SMEM_LIMIT} B static limit)"
            )
        self.a_chunks_per_thread = (self.tile_m * 4) // _THREADS
        self.b_chunks_per_thread = (_TILE_N * self.b_row_bytes // 16) // _THREADS

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            type(self).__name__,
            self.mode,
            self.n,
            self.k,
            self.tile_m,
            self.stages,
            self.q8_tile_b,
            self.gs_reciprocal,
        )

    @cute.jit
    def __call__(
        self,
        a: cute.Pointer,
        sa: cute.Pointer,
        b: cute.Pointer,
        sw: cute.Pointer,
        out: cute.Pointer,
        gs: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        m_tiles = (m + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        self.kernel(a, sa, b, sw, out, gs, m).launch(
            grid=(m_tiles * Int32(self.n_tiles), 1, 1),
            block=(_THREADS, 1, 1),
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a: cute.Pointer,
        sa: cute.Pointer,
        b: cute.Pointer,
        sw: cute.Pointer,
        out: cute.Pointer,
        gs: cute.Pointer,
        m: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        pid = Int32(bidx)

        m_tiles = (m + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        span = Int32(_GROUP_M * self.n_tiles)
        gid = pid // span
        first_m = gid * Int32(_GROUP_M)
        gsz = cutlass.min(m_tiles - first_m, Int32(_GROUP_M))
        local = pid - gid * span
        m0 = (first_m + local - (local // gsz) * gsz) * Int32(self.tile_m)
        n0 = (local // gsz) * Int32(_TILE_N)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, self.smem_bytes // 4], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        if cutlass.const_expr(self.per_kb):
            acc = cute.make_rmem_tensor((4, self.nt, self.mt), Float32)
            acc.fill(0.0)
        else:
            acc = cute.make_rmem_tensor((4, self.nt, self.mt), Int32)
            acc.fill(0)

        a_base = Int64(a.toint())
        b_base = Int64(b.toint())
        sa_base = Int64(sa.toint())
        sw_base = Int64(sw.toint())

        lane_off = self._lane_offsets(tid)
        for s in cutlass.range_constexpr(self.stages - 1):
            if cutlass.const_expr(s < self.k_tiles):
                self._load_stage(
                    smem_base,
                    tid,
                    m0,
                    n0,
                    m,
                    Int32(s),
                    Int32(s),
                    a_base,
                    b_base,
                    sa_base,
                    sw_base,
                )
            cute.arch.cp_async_commit_group()

        for kt in cutlass.range(self.k_tiles):
            cute.arch.cp_async_wait_group(self.stages - 2)
            cute.arch.sync_threads()
            nkt = Int32(kt) + Int32(self.stages - 1)
            if nkt < Int32(self.k_tiles):
                self._load_stage(
                    smem_base,
                    tid,
                    m0,
                    n0,
                    m,
                    nkt,
                    nkt - (nkt // Int32(self.stages)) * Int32(self.stages),
                    a_base,
                    b_base,
                    sa_base,
                    sw_base,
                )
            cute.arch.cp_async_commit_group()
            self._compute_stage(smem_base, lane_off, Int32(kt), acc)

        cute.arch.cp_async_wait_group(0)
        self._epilogue(tid, m0, n0, m, acc, sa_base, sw_base, Int64(out.toint()), gs)

    @cute.jit
    def _load_stage(
        self,
        smem_base: Int32,
        tid: Int32,
        m0: Int32,
        n0: Int32,
        m: Int32,
        kt: Int32,
        slot: Int32,
        a_base: Int64,
        b_base: Int64,
        sa_base: Int64,
        sw_base: Int64,
    ):
        """Issue one stage of 16-byte ``cp.async`` copies (rows clamped in-bounds)."""
        st = smem_base + slot * Int32(self.stage_bytes)
        k0 = kt * Int32(_TILE_K)

        for i in cutlass.range_constexpr(self.a_chunks_per_thread):
            c = tid + Int32(i * _THREADS)
            r = c >> 2
            j = c & Int32(3)
            row = cutlass.min(m0 + r, m - Int32(1))
            src = a_base + Int64(row) * Int64(self.k) + Int64(k0 + j * Int32(16))
            dst = (
                st
                + Int32(self.a_off)
                + r * Int32(64)
                + ((j ^ ((r >> 1) & Int32(3))) << 4)
            )
            cp_async4_shared_global(dst, src)

        for i in cutlass.range_constexpr(self.b_chunks_per_thread):
            c = tid + Int32(i * _THREADS)
            if cutlass.const_expr(self.fp4):
                r = c >> 1
                j = c & Int32(1)
                dst = (
                    st + Int32(self.b_off) + r * Int32(32) + ((j ^ ((r >> 2) & 1)) << 4)
                )
                nrow = cutlass.min(n0 + r, Int32(self.n - 1))
                src = (
                    b_base
                    + Int64(nrow) * Int64(self.k // 2)
                    + Int64(kt * Int32(32) + j * Int32(16))
                )
            else:
                r = c >> 2
                j = c & Int32(3)
                dst = (
                    st
                    + Int32(self.b_off)
                    + r * Int32(64)
                    + ((j ^ ((r >> 1) & Int32(3))) << 4)
                )
                nrow = cutlass.min(n0 + r, Int32(self.n - 1))
                if cutlass.const_expr(self.mode == _MODE_Q8_0):
                    kb = kt * Int32(2) + (j >> 1)
                    tb = Int32(self.q8_tile_b)
                    tile_idx = (nrow // tb) * Int32(self.kb_total) + kb
                    src = (
                        b_base
                        + (
                            Int64(tile_idx) * Int64(self.q8_tile_b)
                            + Int64(nrow & (tb - Int32(1)))
                        )
                        * Int64(32)
                        + Int64((j & Int32(1)) * Int32(16))
                    )
                else:
                    src = (
                        b_base + Int64(nrow) * Int64(self.k) + Int64(k0 + j * Int32(16))
                    )
            cp_async4_shared_global(dst, src)

        if cutlass.const_expr(self.per_kb):
            if tid < Int32(self.tile_m):
                row = cutlass.min(m0 + tid, m - Int32(1))
                src = sa_base + (
                    Int64(row) * Int64(self.kb_total) + Int64(kt * Int32(2))
                ) * Int64(4)
                cp_async_u64_shared_global(
                    st + Int32(self.sa_off) + tid * Int32(8), src
                )
            if cutlass.const_expr(self.mode == _MODE_Q8_0):
                if tid < Int32(32):
                    kbi = tid >> 4
                    cidx = tid & Int32(15)
                    ncol = cutlass.min(n0 + cidx * Int32(8), Int32(self.n - 8))
                    src = sw_base + (
                        Int64(kt * Int32(2) + kbi) * Int64(self.n) + Int64(ncol)
                    ) * Int64(2)
                    dst = st + Int32(self.sw_off) + kbi * Int32(256) + cidx * Int32(16)
                    cp_async4_shared_global(dst, src)
            else:
                if tid < Int32(_TILE_N):
                    nrow = n0 + tid
                    if cutlass.const_expr(self.mode == _MODE_MXFP4):
                        word = kt >> 1
                    else:
                        word = kt
                    off = (
                        ((nrow >> 7) * Int32(self.sf_kt) + word) * Int32(512)
                        + (nrow & Int32(31)) * Int32(16)
                        + ((nrow & Int32(127)) >> 5) * Int32(4)
                    )
                    cp_async_u32_shared_global(
                        st + Int32(self.sw_off) + tid * Int32(4),
                        sw_base + Int64(off),
                    )

    @cute.jit
    def _lane_offsets(self, tid: Int32):
        """Per-thread stage-relative smem byte offsets, hoisted out of the K loop.

        The XOR swizzle term only depends on the lane (m16/n16 sub-tile bases
        are multiples of 8 rows), so sub-tiles add compile-time immediates and
        the second K32 half of a stage flips chunk bit 1 (``^ 32``).
        """
        lane = tid & Int32(31)
        warp = tid >> 5
        wm = warp >> 2
        wn = warp & Int32(3)
        row_l = (lane & Int32(7)) + (((lane >> 3) & Int32(1)) << 3)
        a0 = (
            Int32(self.a_off)
            + (wm * Int32(self.warp_m) + row_l) * Int32(64)
            + (((lane >> 4) ^ ((row_l >> 1) & Int32(3))) << 4)
        )
        b_row_l = (lane & Int32(7)) + ((lane >> 4) << 3)
        bsel = (lane >> 3) & Int32(1)
        if cutlass.const_expr(self.fp4):
            b0 = (
                Int32(self.b_off)
                + (wn * Int32(32) + b_row_l) * Int32(32)
                + ((bsel ^ ((b_row_l >> 2) & Int32(1))) << 4)
            )
        else:
            b0 = (
                Int32(self.b_off)
                + (wn * Int32(32) + b_row_l) * Int32(64)
                + ((bsel ^ ((b_row_l >> 1) & Int32(3))) << 4)
            )
        return (a0, a0 ^ Int32(32), b0, b0 ^ Int32(32))

    @cute.jit
    def _compute_stage(self, smem_base: Int32, lane_off, kt: Int32, acc: cute.Tensor):
        slot = kt - (kt // Int32(self.stages)) * Int32(self.stages)
        st = smem_base + slot * Int32(self.stage_bytes)
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> 5
        wm = warp >> 2
        wn = warp & Int32(3)
        g = lane >> 2
        t = lane & Int32(3)
        a_lane0, a_lane1, b_lane0, b_lane1 = lane_off

        if cutlass.const_expr(self.fp4):
            # One ldmatrix.x4 per n8-tile pair covers both K32 blocks of the stage.
            bw = cute.make_rmem_tensor((self.nt, 2), Uint32)
            for p in cutlass.range_constexpr(self.nt // 2):
                w0, w1, w2, w3 = ldmatrix_m8n8x4_b16(st + b_lane0 + Int32(p * 512))
                bw[2 * p, 0] = w0
                bw[2 * p, 1] = w1
                bw[2 * p + 1, 0] = w2
                bw[2 * p + 1, 1] = w3

        if cutlass.const_expr(self.mode == _MODE_NVFP4):
            m_hi = Uint32(0) - Uint32(t >> 1)
            m_lo = m_hi ^ Uint32(0xFFFFFFFF)

        for kk in cutlass.range_constexpr(2):
            a_lane = a_lane0 if kk == 0 else a_lane1
            bf = cute.make_rmem_tensor((self.nt, 2), Uint32)
            if cutlass.const_expr(self.fp4):
                for nt in cutlass.range_constexpr(self.nt):
                    lo, hi = _e2m1x8_to_s8x8(bw[nt, kk])
                    bf[nt, 0] = lo
                    bf[nt, 1] = hi
            else:
                b_lane = b_lane0 if kk == 0 else b_lane1
                for p in cutlass.range_constexpr(self.nt // 2):
                    y0, y1, y2, y3 = ldmatrix_m8n8x4_b16(st + b_lane + Int32(p * 1024))
                    bf[2 * p, 0] = y0
                    bf[2 * p, 1] = y1
                    bf[2 * p + 1, 0] = y2
                    bf[2 * p + 1, 1] = y3

            af = cute.make_rmem_tensor((self.mt, 4), Uint32)
            for mt in cutlass.range_constexpr(self.mt):
                x0, x1, x2, x3 = ldmatrix_m8n8x4_b16(st + a_lane + Int32(mt * 1024))
                af[mt, 0] = x0
                af[mt, 1] = x1
                af[mt, 2] = x2
                af[mt, 3] = x3
                if cutlass.const_expr(not self.per_kb):
                    for nt in cutlass.range_constexpr(self.nt):
                        d0, d1, d2, d3 = int8_mma_m16n8k32_s32(
                            acc[0, nt, mt],
                            acc[1, nt, mt],
                            acc[2, nt, mt],
                            acc[3, nt, mt],
                            x0,
                            x1,
                            x2,
                            x3,
                            bf[nt, 0],
                            bf[nt, 1],
                        )
                        acc[0, nt, mt] = d0
                        acc[1, nt, mt] = d1
                        acc[2, nt, mt] = d2
                        acc[3, nt, mt] = d3

            if cutlass.const_expr(self.per_kb):
                a_rows = wm * Int32(self.warp_m)
                sa_r = cute.make_rmem_tensor((self.mt, 2), Float32)
                for mt in cutlass.range_constexpr(self.mt):
                    for h in cutlass.range_constexpr(2):
                        row = a_rows + Int32(mt * 16 + h * 8) + g
                        sa_r[mt, h] = _ld_shared_f32(
                            st + Int32(self.sa_off) + row * Int32(8) + Int32(kk * 4)
                        )
                # Weight scales (incl. the 0.5 for 2*e2m1) for columns 2t, 2t+1,
                # loaded per n8 tile to bound register pressure; NVFP4 holds
                # both 16-element group scales per column.
                nh = 2 if self.mode == _MODE_NVFP4 else 1
                for nt in cutlass.range_constexpr(self.nt):
                    col = wn * Int32(32) + Int32(nt * 8) + t * Int32(2)
                    swl = []
                    if cutlass.const_expr(self.mode == _MODE_Q8_0):
                        u = _ld_shared_u32(
                            st + Int32(self.sw_off) + Int32(kk * 256) + col * Int32(2)
                        )
                        f0, f1 = _f16x2_to_f32x2(u)
                        swl.append((f0, f1))
                    elif cutlass.const_expr(self.mode == _MODE_MXFP4):
                        boff = ((kt & Int32(1)) << 1) + Int32(kk)
                        cbase = st + Int32(self.sw_off) + col * Int32(4) + boff
                        e0 = _ld_shared_u8(cbase)
                        e1 = _ld_shared_u8(cbase + Int32(4))
                        swl.append((_ue8m0_half_to_f32(e0), _ue8m0_half_to_f32(e1)))
                    else:
                        cbase = st + Int32(self.sw_off) + col * Int32(4) + Int32(kk * 2)
                        u0 = ld_shared_u16_zx(cbase)
                        u1 = ld_shared_u16_zx(cbase + Int32(4))
                        swl.append((_e4m3_half_to_f32(u0), _e4m3_half_to_f32(u1)))
                        swl.append(
                            (
                                _e4m3_half_to_f32(u0 >> Uint32(8)),
                                _e4m3_half_to_f32(u1 >> Uint32(8)),
                            )
                        )
                    for hh in cutlass.range_constexpr(nh):
                        s0, s1 = swl[hh]
                        nb0 = s0 * Float32(-_MAGIC_F32)
                        nb1 = s1 * Float32(-_MAGIC_F32)
                        b0 = bf[nt, 0]
                        b1 = bf[nt, 1]
                        if cutlass.const_expr(self.mode == _MODE_NVFP4):
                            msk = m_lo if hh == 0 else m_hi
                            b0 = b0 & msk
                            b1 = b1 & msk
                        for mt in cutlass.range_constexpr(self.mt):
                            d0, d1, d2, d3 = int8_mma_m16n8k32_s32(
                                Int32(_MAGIC_I32),
                                Int32(_MAGIC_I32),
                                Int32(_MAGIC_I32),
                                Int32(_MAGIC_I32),
                                af[mt, 0],
                                af[mt, 1],
                                af[mt, 2],
                                af[mt, 3],
                                b0,
                                b1,
                            )
                            acc[0, nt, mt] = _magic_block_fma(
                                d0, s0, nb0, sa_r[mt, 0], acc[0, nt, mt]
                            )
                            acc[1, nt, mt] = _magic_block_fma(
                                d1, s1, nb1, sa_r[mt, 0], acc[1, nt, mt]
                            )
                            acc[2, nt, mt] = _magic_block_fma(
                                d2, s0, nb0, sa_r[mt, 1], acc[2, nt, mt]
                            )
                            acc[3, nt, mt] = _magic_block_fma(
                                d3, s1, nb1, sa_r[mt, 1], acc[3, nt, mt]
                            )

    @cute.jit
    def _epilogue(
        self,
        tid: Int32,
        m0: Int32,
        n0: Int32,
        m: Int32,
        acc: cute.Tensor,
        sa_base: Int64,
        sw_base: Int64,
        out_base: Int64,
        gs: cute.Pointer,
    ):
        lane = tid & Int32(31)
        warp = tid >> 5
        wm = warp >> 2
        wn = warp & Int32(3)
        g = lane >> 2
        t = lane & Int32(3)

        if cutlass.const_expr(self.mode == _MODE_NVFP4):
            gsv = _ld_global_nc_f32(Int64(gs.toint()))
            if cutlass.const_expr(self.gs_reciprocal):
                gsv = Float32(1.0) / gsv

        colv = cute.make_rmem_tensor((self.nt,), Int32)
        if cutlass.const_expr(not self.per_kb):
            swv = cute.make_rmem_tensor((self.nt, 2), Float32)
        for nt in cutlass.range_constexpr(self.nt):
            col = n0 + wn * Int32(32) + Int32(nt * 8) + t * Int32(2)
            colv[nt] = col
            if cutlass.const_expr(not self.per_kb):
                cc = cutlass.min(col, Int32(self.n - 2))
                swv[nt, 0] = _ld_global_nc_f32(sw_base + Int64(cc) * Int64(4))
                swv[nt, 1] = _ld_global_nc_f32(sw_base + Int64(cc + 1) * Int64(4))

        for mt in cutlass.range_constexpr(self.mt):
            for h in cutlass.range_constexpr(2):
                row = m0 + wm * Int32(self.warp_m) + Int32(mt * 16 + h * 8) + g
                row_ok = row < m
                if cutlass.const_expr(not self.per_kb):
                    rc = cutlass.min(row, m - Int32(1))
                    sav = _ld_global_nc_f32(sa_base + Int64(rc) * Int64(4))
                row_off = out_base + Int64(row) * Int64(self.n * 2)
                for nt in cutlass.range_constexpr(self.nt):
                    col = colv[nt]
                    if cutlass.const_expr(self.per_kb):
                        v0 = acc[2 * h, nt, mt]
                        v1 = acc[2 * h + 1, nt, mt]
                        if cutlass.const_expr(self.mode == _MODE_NVFP4):
                            v0 = v0 * gsv
                            v1 = v1 * gsv
                    else:
                        v0 = _s32_to_f32(acc[2 * h, nt, mt]) * (sav * swv[nt, 0])
                        v1 = _s32_to_f32(acc[2 * h + 1, nt, mt]) * (sav * swv[nt, 1])
                    ok = Int32(0)
                    if row_ok and col < Int32(self.n):
                        ok = Int32(1)
                    _st_global_u32_pred(
                        row_off + Int64(col) * Int64(2), _pack_bf16x2(v0, v1), ok
                    )


class Sm8xW8A8PerChannelGemm(_Sm8xInt8MmaGemm):
    """INT8 x INT8 GEMM with per-row activation and per-channel weight scales."""

    mode = _MODE_CHANNEL


class Sm8xQ8W8A8Gemm(_Sm8xInt8MmaGemm):
    """Dynamic per-K32 INT8 activations x in-place Q8_0 weights."""

    mode = _MODE_Q8_0


class Sm8xW4A8Gemm(_Sm8xInt8MmaGemm):
    """Dynamic per-K32 INT8 activations x in-place MXFP4/NVFP4 weights."""

    def __init__(self, fmt: str, n: int, k: int, **kwargs):
        if fmt not in ("mxfp4", "nvfp4"):
            raise ValueError(f"W4A8 format must be 'mxfp4' or 'nvfp4', got {fmt!r}")
        self.mode = _MODE_MXFP4 if fmt == "mxfp4" else _MODE_NVFP4
        super().__init__(n, k, **kwargs)


_INT8_GEMM_CLASSES = {
    _MODE_CHANNEL: Sm8xW8A8PerChannelGemm,
    _MODE_Q8_0: Sm8xQ8W8A8Gemm,
}


@program_cache
def _compile_int8_gemm(
    ordinal: int,
    mode: int,
    n: int,
    k: int,
    tile_m: int,
    stages: int,
    q8_tile_b: int,
    gs_reciprocal: bool,
):
    kwargs = dict(
        tile_m=tile_m, stages=stages, q8_tile_b=q8_tile_b, gs_reciprocal=gs_reciprocal
    )
    if mode in (_MODE_MXFP4, _MODE_NVFP4):
        fmt = "mxfp4" if mode == _MODE_MXFP4 else "nvfp4"
        kernel = Sm8xW4A8Gemm(fmt, n, k, **kwargs)
    else:
        kernel = _INT8_GEMM_CLASSES[mode](n, k, **kwargs)
    fake = (
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.sm8x_int8_gemm", 1, kernel.__cache_key__[1:]
            ),
        )

    def run(a, sa, b, sw, out, gs, stream):
        run_compiled(
            raw,
            (
                make_ptr(Uint8, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(
                    Float32, sa.data_ptr(), cute.AddressSpace.gmem, assumed_align=8
                ),
                make_ptr(Uint8, b.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(
                    Uint8, sw.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32, gs.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32(a.shape[0]),
                cuda_stream_from_int_or_current(stream),
            ),
        )

    return attach_programs(run, raw)


# =============================================================================
# MXFP8 W8A16 GEMM (exact E4M3 -> BF16 dequant + BF16 MMA)
# =============================================================================


class Sm8xMxfp8W8A16Gemm:
    """BF16 activations x in-place MXFP8 weights on SM8x BF16 Tensor Cores.

    2-stage ``cp.async``: per stage a 128 x 64 BF16 activation tile (16 KiB,
    128-byte rows, 3-bit XOR chunk swizzle) and a 128 x 64 E4M3 weight tile
    (8 KiB).  Each thread's MMA B fragment lies in a single column and a single
    K32 block, so the UE8M0 scale is folded exactly into the BF16 dequant and
    the FP32 accumulator needs no per-block rescaling.  Weight ``ldmatrix``
    gives thread ``t`` the bytes ``k = 4t .. 4t+3`` of a k16 slice, so the
    activation fragment loads the matching 8 contiguous bytes with
    ``ld.shared.v2``.
    """

    def __init__(self, n: int, k: int, *, tile_m: int = 128, stages: int = 2):
        self.n = int(n)
        self.k = int(k)
        self.tile_m = int(tile_m)
        self.stages = int(stages)
        if self.n <= 0 or self.n % 8:
            raise ValueError(f"SM8x MXFP8 GEMM requires N % 8 == 0, got {self.n}")
        if self.k <= 0 or self.k % _TILE_K:
            raise ValueError(f"SM8x MXFP8 GEMM requires K % {_TILE_K} == 0, got {k}")
        if self.tile_m not in (64, 128):
            raise ValueError(f"tile_m must be 64 or 128, got {tile_m}")
        self.warp_m = self.tile_m // 2
        self.mt = self.warp_m // 16
        self.nt = 4
        self.k_tiles = self.k // _TILE_K
        self.n_tiles = (self.n + _TILE_N - 1) // _TILE_N
        self.sf_kt = ((self.k // 32) + 3) // 4
        self.a_bytes = self.tile_m * _TILE_K * 2
        self.b_bytes = _TILE_N * _TILE_K
        self.a_off = 0
        self.b_off = self.a_bytes
        self.stage_bytes = self.a_bytes + self.b_bytes
        self.smem_bytes = self.stages * self.stage_bytes
        if self.smem_bytes > _SMEM_LIMIT:
            raise ValueError(
                f"{self.stages}-stage tile_m={self.tile_m} needs {self.smem_bytes} B "
                f"shared memory (> {_SMEM_LIMIT} B static limit)"
            )
        self.a_chunks_per_thread = (self.tile_m * 8) // _THREADS
        self.b_chunks_per_thread = (_TILE_N * 4) // _THREADS

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return ("Sm8xMxfp8W8A16Gemm", self.n, self.k, self.tile_m, self.stages)

    @cute.jit
    def __call__(
        self,
        a: cute.Pointer,
        b: cute.Pointer,
        sw: cute.Pointer,
        out: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        m_tiles = (m + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        self.kernel(a, b, sw, out, m).launch(
            grid=(m_tiles * Int32(self.n_tiles), 1, 1),
            block=(_THREADS, 1, 1),
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a: cute.Pointer,
        b: cute.Pointer,
        sw: cute.Pointer,
        out: cute.Pointer,
        m: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        pid = Int32(bidx)
        m_tiles = (m + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        span = Int32(_GROUP_M * self.n_tiles)
        gid = pid // span
        first_m = gid * Int32(_GROUP_M)
        gsz = cutlass.min(m_tiles - first_m, Int32(_GROUP_M))
        local = pid - gid * span
        m0 = (first_m + local - (local // gsz) * gsz) * Int32(self.tile_m)
        n0 = (local // gsz) * Int32(_TILE_N)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, self.smem_bytes // 4], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        acc = cute.make_rmem_tensor((4, self.nt, self.mt), Float32)
        acc.fill(0.0)
        a_base = Int64(a.toint())
        b_base = Int64(b.toint())
        sw_base = Int64(sw.toint())
        lane_off = self._lane_offsets(tid)
        sf_lane = self._scale_lane_base(tid, n0, sw_base)

        for s in cutlass.range_constexpr(self.stages - 1):
            if cutlass.const_expr(s < self.k_tiles):
                self._load_stage(
                    smem_base, tid, m0, n0, m, Int32(s), Int32(s), a_base, b_base
                )
            cute.arch.cp_async_commit_group()

        for kt in cutlass.range(self.k_tiles):
            cute.arch.cp_async_wait_group(self.stages - 2)
            cute.arch.sync_threads()
            nkt = Int32(kt) + Int32(self.stages - 1)
            if nkt < Int32(self.k_tiles):
                self._load_stage(
                    smem_base,
                    tid,
                    m0,
                    n0,
                    m,
                    nkt,
                    nkt - (nkt // Int32(self.stages)) * Int32(self.stages),
                    a_base,
                    b_base,
                )
            cute.arch.cp_async_commit_group()
            self._compute_stage(smem_base, lane_off, sf_lane, Int32(kt), acc)

        cute.arch.cp_async_wait_group(0)
        lane = tid & Int32(31)
        warp = tid >> 5
        wm = warp >> 2
        wn = warp & Int32(3)
        g = lane >> 2
        t = lane & Int32(3)
        out_base = Int64(out.toint())
        for mt in cutlass.range_constexpr(self.mt):
            for h in cutlass.range_constexpr(2):
                row = m0 + wm * Int32(self.warp_m) + Int32(mt * 16 + h * 8) + g
                row_ok = row < m
                row_off = out_base + Int64(row) * Int64(self.n * 2)
                for nt in cutlass.range_constexpr(self.nt):
                    col = n0 + wn * Int32(32) + Int32(nt * 8) + t * Int32(2)
                    ok = Int32(0)
                    if row_ok and col < Int32(self.n):
                        ok = Int32(1)
                    _st_global_u32_pred(
                        row_off + Int64(col) * Int64(2),
                        _pack_bf16x2(acc[2 * h, nt, mt], acc[2 * h + 1, nt, mt]),
                        ok,
                    )

    @cute.jit
    def _load_stage(
        self,
        smem_base: Int32,
        tid: Int32,
        m0: Int32,
        n0: Int32,
        m: Int32,
        kt: Int32,
        slot: Int32,
        a_base: Int64,
        b_base: Int64,
    ):
        st = smem_base + slot * Int32(self.stage_bytes)
        k0 = kt * Int32(_TILE_K)
        for i in cutlass.range_constexpr(self.a_chunks_per_thread):
            c = tid + Int32(i * _THREADS)
            r = c >> 3
            j = c & Int32(7)
            row = cutlass.min(m0 + r, m - Int32(1))
            src = a_base + (
                Int64(row) * Int64(self.k) + Int64(k0 + j * Int32(8))
            ) * Int64(2)
            dst = st + Int32(self.a_off) + r * Int32(128) + ((j ^ (r & Int32(7))) << 4)
            cp_async4_shared_global(dst, src)
        for i in cutlass.range_constexpr(self.b_chunks_per_thread):
            c = tid + Int32(i * _THREADS)
            r = c >> 2
            j = c & Int32(3)
            nrow = cutlass.min(n0 + r, Int32(self.n - 1))
            src = b_base + Int64(nrow) * Int64(self.k) + Int64(k0 + j * Int32(16))
            dst = (
                st
                + Int32(self.b_off)
                + r * Int32(64)
                + ((j ^ ((r >> 1) & Int32(3))) << 4)
            )
            cp_async4_shared_global(dst, src)

    @cute.jit
    def _lane_offsets(self, tid: Int32):
        """Per-thread stage-relative smem byte offsets, hoisted out of the K loop.

        A: rows ``g`` / ``g + 8`` of each m16 tile, bytes ``8t .. 8t+7`` of a
        k16 slice; k16 slice ``s`` flips chunk bits via ``^ (32 * s)``.
        B: ``ldmatrix.x4`` rows of an n8-tile pair; K32 block ``kb`` is
        ``^ (32 * kb)``.
        """
        lane = tid & Int32(31)
        warp = tid >> 5
        wm = warp >> 2
        wn = warp & Int32(3)
        g = lane >> 2
        t = lane & Int32(3)
        a0 = (
            Int32(self.a_off)
            + (wm * Int32(self.warp_m) + g) * Int32(128)
            + (((t >> 1) ^ g) << 4)
            + ((t & Int32(1)) << 3)
        )
        b_row_l = (lane & Int32(7)) + ((lane >> 4) << 3)
        bsel = (lane >> 3) & Int32(1)
        b0 = (
            Int32(self.b_off)
            + (wn * Int32(32) + b_row_l) * Int32(64)
            + ((bsel ^ ((b_row_l >> 1) & Int32(3))) << 4)
        )
        return (a0, b0)

    @cute.jit
    def _scale_lane_base(self, tid: Int32, n0: Int32, sw_base: Int64) -> Int64:
        """F8_128x4 byte address of this thread's B column ``n0 + 32wn + g`` at kb 0."""
        lane = tid & Int32(31)
        wn = (tid >> 5) & Int32(3)
        g = lane >> 2
        return sw_base + Int64(
            (n0 >> 7) * Int32(self.sf_kt * 512) + g * Int32(16) + wn * Int32(4)
        )

    @cute.jit
    def _compute_stage(
        self, smem_base: Int32, lane_off, sf_lane: Int64, kt: Int32, acc: cute.Tensor
    ):
        slot = kt - (kt // Int32(self.stages)) * Int32(self.stages)
        st = smem_base + slot * Int32(self.stage_bytes)
        a_lane, b_lane = lane_off
        sfo = Int64((kt >> 1) * Int32(512) + ((kt & Int32(1)) << 1))

        for kb in cutlass.range_constexpr(2):
            # UE8M0 scale of this thread's B column (n8 tile nt, row g) and K32
            # block 2kt+kb, read in place from F8_128x4 storage.
            sc = []
            for nt in cutlass.range_constexpr(self.nt):
                e = _ld_global_nc_u8(sf_lane + sfo + Int64(nt * 128 + kb))
                sc.append(_ue8m0_to_bf16x2(e))
            # Weight bytes for both k16 halves of this K32 block, per n8 tile.
            bw = cute.make_rmem_tensor((self.nt, 2), Uint32)
            b_addr = st + (b_lane ^ Int32(kb * 32))
            for p in cutlass.range_constexpr(self.nt // 2):
                w0, w1, w2, w3 = ldmatrix_m8n8x4_b16(b_addr + Int32(p * 1024))
                bw[2 * p, 0] = w0
                bw[2 * p, 1] = w1
                bw[2 * p + 1, 0] = w2
                bw[2 * p + 1, 1] = w3
            for ks in cutlass.range_constexpr(2):
                bf = cute.make_rmem_tensor((self.nt, 2), Uint32)
                for nt in cutlass.range_constexpr(self.nt):
                    lo, hi = _e4m3x4_to_scaled_bf16x2x2(bw[nt, ks], sc[nt])
                    bf[nt, 0] = lo
                    bf[nt, 1] = hi
                a_addr = st + (a_lane ^ Int32((kb * 2 + ks) * 32))
                for mt in cutlass.range_constexpr(self.mt):
                    a0, a2 = ld_shared_v2_u32(a_addr + Int32(mt * 2048))
                    a1, a3 = ld_shared_v2_u32(a_addr + Int32(mt * 2048 + 1024))
                    for nt in cutlass.range_constexpr(self.nt):
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            acc[0, nt, mt],
                            acc[1, nt, mt],
                            acc[2, nt, mt],
                            acc[3, nt, mt],
                            a0,
                            a1,
                            a2,
                            a3,
                            bf[nt, 0],
                            bf[nt, 1],
                        )
                        acc[0, nt, mt] = d0
                        acc[1, nt, mt] = d1
                        acc[2, nt, mt] = d2
                        acc[3, nt, mt] = d3


@program_cache
def _compile_mxfp8_gemm(ordinal: int, n: int, k: int, tile_m: int, stages: int):
    kernel = Sm8xMxfp8W8A16Gemm(n, k, tile_m=tile_m, stages=stages)
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.sm8x_mxfp8_w8a16_gemm", 1, kernel.__cache_key__[1:]
            ),
        )

    def run(a, b, sw, out, stream):
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(Uint8, b.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(
                    Uint8, sw.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32(a.shape[0]),
                cuda_stream_from_int_or_current(stream),
            ),
        )

    return attach_programs(run, raw)


# =============================================================================
# Host helpers
# =============================================================================


def _device_index(t: torch.Tensor) -> int:
    return int(t.device.index if t.device.index is not None else 0)


def _check(name: str, t: torch.Tensor, dtypes, device=None, align: int = 16) -> None:
    if not isinstance(t, torch.Tensor) or t.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor")
    if device is not None and t.device != device:
        raise ValueError(f"{name} must be on {device}, got {t.device}")
    if dtypes is not None and t.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {t.dtype}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.numel() and t.data_ptr() % align:
        raise ValueError(f"{name} must be {align}-byte aligned")


def _as_u8(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def _num_sms(ordinal: int) -> int:
    return int(torch.cuda.get_device_properties(ordinal).multi_processor_count)


def _pick_tile_m(m: int, n_tiles: int, ordinal: int, fits_128: bool) -> int:
    """Choose 64/128 CTA rows by modeled wave count (two CTAs per SM)."""
    if not fits_128 or m <= 64:
        return 64
    slots = 2 * _num_sms(ordinal)
    best, best_cost = 128, None
    for tm, eff in ((128, 1.0), (64, 1.2)):
        ctas = ((m + tm - 1) // tm) * n_tiles
        waves = (ctas + slots - 1) // slots
        cost = waves * tm * eff
        if best_cost is None or cost < best_cost:
            best, best_cost = tm, cost
    return best


def _out_or_alloc(out, m: int, n: int, device) -> torch.Tensor:
    if out is None:
        return torch.empty((m, n), dtype=torch.bfloat16, device=device)
    _check("out", out, (torch.bfloat16,), device, align=4)
    if tuple(out.shape) != (m, n):
        raise ValueError(f"out must have shape {(m, n)}, got {tuple(out.shape)}")
    return out


def _check_x_bf16(x: torch.Tensor, k: int) -> int:
    _check("x_bf16", x, (torch.bfloat16,))
    if x.ndim != 2 or int(x.shape[1]) != k:
        raise ValueError(f"x_bf16 must have shape [M, {k}], got {tuple(x.shape)}")
    return int(x.shape[0])


def _quantize(x, q_out, scale_out, mode: int, slot_order: bool, stream) -> None:
    _check("x", x, (torch.bfloat16,))
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M, K], got {tuple(x.shape)}")
    m, k = map(int, x.shape)
    if k % 32:
        raise ValueError(f"K must be divisible by 32, got {k}")
    _check("q_out", q_out, (torch.int8, torch.uint8), x.device)
    if tuple(q_out.shape) != (m, k):
        raise ValueError(f"q_out must have shape {(m, k)}, got {tuple(q_out.shape)}")
    want = (m,) if mode == _QUANT_PER_ROW else (m, k // 32)
    _check("scale_out", scale_out, (torch.float32,), x.device, align=8)
    if tuple(scale_out.shape) != want:
        raise ValueError(
            f"scale_out must have shape {want}, got {tuple(scale_out.shape)}"
        )
    if m == 0:
        return
    _compile_act_quant(_device_index(x), mode, k, slot_order)(
        x, q_out, scale_out, cuda_stream_to_int(stream)
    )


def quantize_bf16_to_int8_per_row(
    x: torch.Tensor, q_out: torch.Tensor, scale_out: torch.Tensor, stream=None
) -> None:
    """Per-row symmetric INT8 quantization of contiguous BF16 ``x [M, K]``.

    ``scale_out[m] = max(amax(|x[m]|) / 127, 1e-12)`` and
    ``q_out[m, k] = clamp(rint(x[m, k] / scale_out[m]), -127, 127)``.
    One launch, no allocations.
    """
    _quantize(x, q_out, scale_out, _QUANT_PER_ROW, False, stream)


def quantize_bf16_to_int8_k32(
    x: torch.Tensor, q_out: torch.Tensor, scale_out: torch.Tensor, stream=None
) -> None:
    """Per-(m, K32 block) symmetric INT8 quantization of contiguous BF16 ``x``.

    ``scale_out[m, kb] = max(amax(|x[m, 32kb:32kb+32]|) / 127, 1e-12)`` and
    ``q_out`` holds ``clamp(rint(x / scale), -127, 127)`` in natural order.
    One launch, no allocations.
    """
    _quantize(x, q_out, scale_out, _QUANT_K32, False, stream)


def _act_workspace_bytes(m: int, k: int) -> int:
    return align_up(int(m) * int(k), SCRATCH_ALIGN_BYTES) + int(m) * (int(k) // 32) * 4


def sm8x_q8_0_w8a8_workspace_bytes(m: int, k: int) -> int:
    """Caller-owned scratch bytes for :func:`sm8x_q8_0_w8a8_gemm` (INT8 x + scales)."""
    return _act_workspace_bytes(m, k)


def sm8x_w4a8_workspace_bytes(m: int, k: int) -> int:
    """Caller-owned scratch bytes for the SM8x MXFP4/NVFP4 W4A8 GEMMs."""
    return _act_workspace_bytes(m, k)


def _act_workspace(workspace, m: int, k: int, device):
    need = _act_workspace_bytes(m, k)
    if workspace is None:
        workspace = torch.empty((max(need, 1),), dtype=torch.uint8, device=device)
    else:
        _check("workspace", workspace, None, device)
        workspace = workspace.view(-1).view(torch.uint8)
        if workspace.numel() < need:
            raise ValueError(
                f"workspace needs {need} bytes, got {workspace.numel()} "
                "(see sm8x_*_workspace_bytes)"
            )
    q_bytes = align_up(m * k, SCRATCH_ALIGN_BYTES)
    q = workspace[: m * k].view(m, k)
    scales = workspace[q_bytes : q_bytes + m * (k // 32) * 4].view(torch.float32)
    return q, scales.view(m, k // 32)


def sm8x_w8a8_per_channel_gemm(
    q_a: torch.Tensor,
    s_a: torch.Tensor,
    w_q: torch.Tensor,
    s_w: torch.Tensor,
    out: torch.Tensor | None = None,
    stream=None,
) -> torch.Tensor:
    """``out[m, n] = bf16(s_a[m] * s_w[n] * sum_k q_a[m, k] * w_q[n, k])``.

    ``q_a [M, K]`` INT8, ``s_a [M]`` FP32, ``w_q [N, K]`` INT8 row-major with
    ``K % 64 == 0`` and ``N % 8 == 0``, ``s_w [N]`` FP32.
    """
    _check("q_a", q_a, (torch.int8, torch.uint8))
    device = q_a.device
    _check("w_q", w_q, (torch.int8, torch.uint8), device)
    if q_a.ndim != 2 or w_q.ndim != 2 or q_a.shape[1] != w_q.shape[1]:
        raise ValueError(
            f"q_a [M, K] and w_q [N, K] mismatch: {tuple(q_a.shape)}, "
            f"{tuple(w_q.shape)}"
        )
    m, k = map(int, q_a.shape)
    n = int(w_q.shape[0])
    _check("s_a", s_a, (torch.float32,), device, align=4)
    _check("s_w", s_w, (torch.float32,), device, align=4)
    if s_a.numel() != m or s_w.numel() != n:
        raise ValueError("s_a must have M elements and s_w must have N elements")
    out = _out_or_alloc(out, m, n, device)
    if m == 0:
        return out
    ordinal = _device_index(q_a)
    n_tiles = (n + _TILE_N - 1) // _TILE_N
    tile_m = _pick_tile_m(m, n_tiles, ordinal, True)
    stages = 3 if tile_m == 128 else 4
    _compile_int8_gemm(ordinal, _MODE_CHANNEL, n, k, tile_m, stages, 0, False)(
        _as_u8(q_a), s_a, _as_u8(w_q), s_w, out, s_w, cuda_stream_to_int(stream)
    )
    return out


def sm8x_q8_0_w8a8_gemm(
    x_bf16: torch.Tensor,
    values: torch.Tensor,
    metadata: torch.Tensor,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    stream=None,
) -> torch.Tensor:
    """BF16 ``x [M, K]`` x in-place ``BlockQuantLinearWeight('q8_0')`` storage.

    ``values`` is ``[N/B, K/32, B, 32]`` INT8/UINT8 (``B = 128`` when
    ``N % 128 == 0`` else 8) and ``metadata`` is ``[K/32, N, 2]`` UINT8 FP16
    block scales.  ``x`` is quantized per (m, K32) into ``workspace``
    (:func:`sm8x_q8_0_w8a8_workspace_bytes`; allocated when ``None``).
    """
    _check("values", values, (torch.int8, torch.uint8))
    device = values.device
    if values.ndim == 2:
        n, k = int(values.shape[0]), int(values.shape[1])
        if k <= 0 or k % 32 != 0:
            raise ValueError(
                f"Q8_0 values require K % 32 == 0, got {tuple(values.shape)}"
            )
        tile_b = 128 if n % 128 == 0 else 8
        if n <= 0 or n % tile_b != 0:
            raise ValueError(
                f"Q8_0 values require N % {tile_b} == 0, got {tuple(values.shape)}"
            )
    elif values.ndim == 4 and values.shape[3] == 32:
        tile_b = int(values.shape[2])
        n = int(values.shape[0]) * tile_b
        k = int(values.shape[1]) * 32
        if tile_b != (128 if n % 128 == 0 else 8):
            raise ValueError(f"Q8_0 tile width {tile_b} does not match N={n}")
    else:
        raise ValueError(
            f"values must be [N, K] or [N/B, K/32, B, 32], got {tuple(values.shape)}"
        )
    _check("metadata", metadata, (torch.uint8, torch.float16), device)
    meta = _as_u8(metadata).reshape(-1)
    if meta.numel() != (k // 32) * n * 2:
        raise ValueError(f"metadata must hold [K/32, N, 2] = {(k // 32, n, 2)} bytes")
    m = _check_x_bf16(x_bf16, k)
    out = _out_or_alloc(out, m, n, device)
    if m == 0:
        return out
    q, sa = _act_workspace(workspace, m, k, device)
    s = cuda_stream_to_int(stream)
    ordinal = _device_index(x_bf16)
    _compile_act_quant(ordinal, _QUANT_K32, k, False)(x_bf16, q, sa, s)
    _compile_int8_gemm(ordinal, _MODE_Q8_0, n, k, 64, 3, tile_b, False)(
        q, sa, _as_u8(values), meta, out, sa, s
    )
    return out


def _w4a8(fmt, x_bf16, values, scale_mma, global_scale, kind, out, workspace, stream):
    from ._a16 import scale_storage

    _check("values", values, (torch.uint8,))
    device = values.device
    if values.ndim != 2:
        raise ValueError(f"values must be packed [N, K/2], got {tuple(values.shape)}")
    n = int(values.shape[0])
    k = int(values.shape[1]) * 2
    group = 32 if fmt == "mxfp4" else 16
    sf = scale_storage(scale_mma, n, k, group)
    _check("scale_mma storage", sf, (torch.uint8,), device)
    m = _check_x_bf16(x_bf16, k)
    out = _out_or_alloc(out, m, n, device)
    if m == 0:
        return out
    if global_scale is None:
        gs = sf
    else:
        _check("global_scale", global_scale, (torch.float32,), device, align=4)
        if global_scale.numel() != 1:
            raise ValueError("global_scale must be a scalar tensor")
        gs = global_scale
    q, sa = _act_workspace(workspace, m, k, device)
    s = cuda_stream_to_int(stream)
    ordinal = _device_index(x_bf16)
    mode = _MODE_MXFP4 if fmt == "mxfp4" else _MODE_NVFP4
    _compile_act_quant(ordinal, _QUANT_K32, k, True)(x_bf16, q, sa, s)
    _compile_int8_gemm(ordinal, mode, n, k, 64, 4, 0, kind == "reciprocal")(
        q, sa, values, sf, out, gs, s
    )
    return out


def sm8x_mxfp4_w4a8_gemm(
    x_bf16: torch.Tensor,
    values: torch.Tensor,
    scale_mma: torch.Tensor,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    stream=None,
) -> torch.Tensor:
    """BF16 ``x`` x in-place ``MXFP4LinearWeight`` (``[N, K/2]`` E2M1 + UE8M0/32).

    Weights expand exactly to INT8 ``2 * e2m1``; activations are quantized per
    (m, K32) into ``workspace`` (:func:`sm8x_w4a8_workspace_bytes`).
    """
    return _w4a8("mxfp4", x_bf16, values, scale_mma, None, None, out, workspace, stream)


def sm8x_nvfp4_w4a8_gemm(
    x_bf16: torch.Tensor,
    values: torch.Tensor,
    scale_mma: torch.Tensor,
    global_scale: torch.Tensor,
    global_scale_kind: str = "multiplier",
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    stream=None,
) -> torch.Tensor:
    """BF16 ``x`` x in-place ``NVFP4LinearWeight`` (E2M1 + E4M3/16 + FP32 global).

    ``global_scale_kind='multiplier'`` reconstructs ``e2m1 * e4m3 * g``;
    ``'reciprocal'`` divides by ``g``.  Both 16-element groups of every K32
    block are applied with their exact E4M3 scale (two half-masked MMAs).
    """
    if global_scale_kind not in ("multiplier", "reciprocal"):
        raise ValueError("global_scale_kind must be 'multiplier' or 'reciprocal'")
    if global_scale is None:
        raise ValueError("NVFP4 requires a scalar FP32 global_scale tensor")
    return _w4a8(
        "nvfp4",
        x_bf16,
        values,
        scale_mma,
        global_scale,
        global_scale_kind,
        out,
        workspace,
        stream,
    )


def sm8x_mxfp8_w8a16_gemm(
    x_bf16: torch.Tensor,
    values: torch.Tensor,
    scale_mma: torch.Tensor,
    out: torch.Tensor | None = None,
    stream=None,
) -> torch.Tensor:
    """BF16 ``x [M, K]`` x in-place ``MXFP8LinearWeight`` (``[N, K]`` E4M3 + UE8M0/32).

    Exact E4M3 -> BF16 dequant with the UE8M0 scale folded in (one RN BF16
    multiply, equal to ``value.to(bf16) * scale.to(bf16)``) and FP32 BF16-MMA
    accumulation; the activation is consumed as BF16 without quantization.
    """
    from ._a16 import scale_storage

    _check("values", values, (torch.uint8, torch.float8_e4m3fn))
    device = values.device
    if values.ndim != 2:
        raise ValueError(f"values must be [N, K], got {tuple(values.shape)}")
    n, k = map(int, values.shape)
    sf = scale_storage(scale_mma, n, k, 32)
    _check("scale_mma storage", sf, (torch.uint8,), device)
    m = _check_x_bf16(x_bf16, k)
    out = _out_or_alloc(out, m, n, device)
    if m == 0:
        return out
    ordinal = _device_index(x_bf16)
    n_tiles = (n + _TILE_N - 1) // _TILE_N
    tile_m = _pick_tile_m(m, n_tiles, ordinal, True)
    stages = 2 if tile_m == 128 else 3
    _compile_mxfp8_gemm(ordinal, n, k, tile_m, stages)(
        x_bf16, _as_u8(values), sf, out, cuda_stream_to_int(stream)
    )
    return out


def sm8x_gemm_workspace_bytes(recipe: str, m: int, k: int) -> int:
    """Return caller-owned scratch bytes required for ``a16_backend='sm8x_gemm'``."""
    if recipe == "q8_0":
        return sm8x_q8_0_w8a8_workspace_bytes(m, k)
    if recipe in ("mxfp4", "nvfp4"):
        return sm8x_w4a8_workspace_bytes(m, k)
    if recipe == "mxfp8":
        return 0
    raise ValueError(f"unsupported SM8x GEMM recipe {recipe!r}")


def compile_sm8x_gemm(
    ordinal: int,
    recipe: str,
    out_features: int,
    in_features: int,
    *,
    alpha_reciprocal: bool = False,
):
    """Compile and return a prepared SM8x GEMM runner for ``blockscaled``."""
    n = int(out_features)
    k = int(in_features)
    if recipe == "q8_0":
        tile_b = 128 if n % 128 == 0 else 8
        quant = _compile_act_quant(ordinal, _QUANT_K32, k, False)
        gemm = _compile_int8_gemm(ordinal, _MODE_Q8_0, n, k, 64, 3, tile_b, False)

        def run(source, values, scale_bytes, global_scale, output, workspace, stream):
            del global_scale
            m = int(source.shape[0])
            if m == 0:
                return
            q, sa = _act_workspace(workspace, m, k, source.device)
            s = cuda_stream_to_int(stream)
            quant(source, q, sa, s)
            gemm(q, sa, _as_u8(values), _as_u8(scale_bytes).reshape(-1), output, sa, s)

        return attach_programs(run, quant, gemm)

    if recipe in ("mxfp4", "nvfp4"):
        mode = _MODE_MXFP4 if recipe == "mxfp4" else _MODE_NVFP4
        quant = _compile_act_quant(ordinal, _QUANT_K32, k, True)
        gemm = _compile_int8_gemm(ordinal, mode, n, k, 64, 4, 0, bool(alpha_reciprocal))

        def run(source, values, scale_bytes, global_scale, output, workspace, stream):
            m = int(source.shape[0])
            if m == 0:
                return
            q, sa = _act_workspace(workspace, m, k, source.device)
            s = cuda_stream_to_int(stream)
            gs = scale_bytes if global_scale is None else global_scale
            quant(source, q, sa, s)
            gemm(q, sa, _as_u8(values), _as_u8(scale_bytes), output, gs, s)

        return attach_programs(run, quant, gemm)

    if recipe == "mxfp8":
        gemm = _compile_mxfp8_gemm(ordinal, n, k, 64, 3)

        def run(source, values, scale_bytes, global_scale, output, workspace, stream):
            del global_scale, workspace
            m = int(source.shape[0])
            if m == 0:
                return
            gemm(
                source,
                _as_u8(values),
                _as_u8(scale_bytes),
                output,
                cuda_stream_to_int(stream),
            )

        return attach_programs(run, gemm)

    raise ValueError(f"unsupported SM8x GEMM recipe {recipe!r}")

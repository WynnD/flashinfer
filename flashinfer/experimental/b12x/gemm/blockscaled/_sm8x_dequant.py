"""SM8x (SM80/SM86/SM89) replacements for SM120-only dequant and load PTX.

The A16 small-M TC-GEMV kernels dequantize FP4/FP8/INT8 weights with native
SM120a conversion instructions (``cvt.rn.bf16x2.{e2m1x2,e4m3x2,ue8m0x2}``),
scale them with packed BF16 arithmetic (``mul.bf16x2`` / ``sub.rn.bf16x2``), and
stream weights with 256-bit ``ld.global...v8.b32`` loads.  None of those exist
for SM8x PTX targets.  This module provides bit-exact replacements built only
from SM80-valid instructions (integer ops, ``prmt``, FP32 ``mul``/``cvt`` and the
packing ``cvt.rn.bf16x2.f32``):

* UE8M0 -> BF16: ``2**(e - 127)`` is the BF16 bit pattern ``e << 7`` for
  ``e in [1, 254]``; ``e == 0`` is the BF16 subnormal ``0x0040`` and
  ``e == 255`` is NaN (``0x7FFF``, the native conversion's pattern).
* E4M3 -> FP32: place the 7 magnitude bits at FP32 bits ``[26:20]`` and multiply
  by ``2**120``.  Normals and subnormals are both exact; the single NaN code is
  patched in explicitly.  FP32 -> BF16 is then exact.
* E2M1 -> BF16: eight-entry byte lookup tables via ``prmt`` plus a sign merge.
* Scaling multiplies in FP32 (exact for these operand widths) and rounds once
  with ``cvt.rn.bf16x2.f32``, matching a native BF16 ``mul``.
* INT8 -> BF16: ``cvt.rn.f32.s32`` of the sign-extended byte is exact.
* 256-bit weight loads become two adjacent 128-bit ``ld.global...v4.u32``
  loads with ``L1::no_allocate`` (no ``L2::evict_first`` without a cache hint).

Everything here is selected through ``cutlass.const_expr`` flags, so SM120/SM121
kernels never trace any of it.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import _device_arch_key


def is_sm8x_target(ordinal: int | None = None) -> bool:
    """Return True when the compile target for ``ordinal`` is SM80/SM86/SM89."""
    arch = _device_arch_key(ordinal)
    return arch is not None and arch[1] in ((8, 0), (8, 6), (8, 9))


class _PtxBlock:
    """Builds one brace-delimited PTX block with uniquely named scratch registers.

    LLVM's inline-asm printer rejects nested ``{}`` groups, so every helper below
    emits into a single flat block instead of nesting one block per element.
    """

    def __init__(self) -> None:
        self._decls: list[str] = []
        self._lines: list[str] = []

    def reg(self, ptx_type: str) -> str:
        name = f"t{len(self._decls)}"
        self._decls.append(f".reg .{ptx_type} {name};")
        return name

    def emit(self, line: str) -> None:
        self._lines.append(line + ";")

    def text(self) -> str:
        return "{\n" + "\n".join(self._decls + self._lines) + "\n}"


_F32_2_POW_120 = "0f7B800000"  # 2**120 (exponent field 247)
_F32_2_POW_119 = "0f7B000000"  # 2**119 = 0.5 * 2**120 (for 2*e2m1 half-scale)
_F32_NAN = "0x7FC00000"


def _emit_ue8m0_dup(b: _PtxBlock, dst: str, src: str) -> None:
    """dst = BF16(2**(e-127)) replicated in both halves; e = low byte of ``src``."""
    e, t, x = b.reg("b32"), b.reg("b32"), b.reg("b32")
    p, p0 = b.reg("pred"), b.reg("pred")
    b.emit(f"and.b32 {e}, {src}, 255")
    # e in {0, 255}  <=>  ((e + 1) & 254) == 0.
    b.emit(f"add.u32 {t}, {e}, 1")
    b.emit(f"and.b32 {t}, {t}, 254")
    b.emit(f"setp.eq.u32 {p}, {t}, 0")
    b.emit(f"setp.eq.u32 {p0}, {e}, 0")
    b.emit(f"shl.b32 {x}, {e}, 7")
    # e == 0 -> 0x0040 (2**-127); e == 255 -> 0x7F80 | 0x7F = 0x7FFF (the NaN
    # pattern the native conversion produces).
    b.emit(f"selp.b32 {t}, 0x40, 0x7F, {p0}")
    b.emit(f"@{p} or.b32 {x}, {x}, {t}")
    b.emit(f"shl.b32 {t}, {x}, 16")
    b.emit(f"or.b32 {dst}, {x}, {t}")


def _emit_e4m3_to_f32(
    b: _PtxBlock,
    dst_f32: str,
    src: str,
    shift: int,
    *,
    scale_f32: str = _F32_2_POW_120,
) -> None:
    """dst_f32 = exact FP32 value (optionally scaled) of the E4M3 byte at ``shift``."""
    byte, m, x = b.reg("b32"), b.reg("b32"), b.reg("b32")
    f = b.reg("f32")
    p = b.reg("pred")
    if shift:
        b.emit(f"shr.u32 {byte}, {src}, {shift}")
    else:
        b.emit(f"mov.b32 {byte}, {src}")
    b.emit(f"and.b32 {m}, {byte}, 0x7f")
    b.emit(f"shl.b32 {x}, {m}, 20")
    b.emit(f"mov.b32 {f}, {x}")
    b.emit(f"mul.rn.f32 {f}, {f}, {scale_f32}")
    b.emit(f"setp.eq.u32 {p}, {m}, 0x7f")
    b.emit(f"@{p} mov.b32 {f}, {_F32_NAN}")
    b.emit(f"and.b32 {x}, {byte}, 0x80")
    b.emit(f"shl.b32 {x}, {x}, 24")
    b.emit(f"mov.b32 {m}, {f}")
    b.emit(f"or.b32 {m}, {m}, {x}")
    b.emit(f"mov.b32 {dst_f32}, {m}")


def _emit_bf16x2_scale_halves(b: _PtxBlock, src: str) -> tuple[str, str]:
    """Return FP32 registers holding the low/high BF16 halves of ``src``."""
    u = b.reg("b32")
    lo, hi = b.reg("f32"), b.reg("f32")
    b.emit(f"shl.b32 {u}, {src}, 16")
    b.emit(f"mov.b32 {lo}, {u}")
    b.emit(f"and.b32 {u}, {src}, 0xFFFF0000")
    b.emit(f"mov.b32 {hi}, {u}")
    return lo, hi


def _outputs(n: int) -> str:
    # Mark every output early-clobber so multi-output blocks that write $0..
    # while inputs remain live can never alias an output register with an input.
    return ",".join(["=&r"] * n)


def _ue8m0_half_to_f32_asm() -> str:
    """Exact ``0.5 * 2**(e - 127)`` for UE8M0 byte ``$1`` (0 -> 2**-128, 255 -> NaN)."""
    b = _PtxBlock()
    pz, pn = b.reg("pred"), b.reg("pred")
    e, bits = b.reg("b32"), b.reg("b32")
    f = b.reg("f32")
    b.emit(f"and.b32 {e}, $1, 0xFF")
    b.emit(f"shl.b32 {bits}, {e}, 23")
    b.emit(f"setp.eq.u32 {pz}, {e}, 0")
    b.emit(f"setp.eq.u32 {pn}, {e}, 255")
    b.emit(f"@{pz} mov.b32 {bits}, 0x00400000")
    b.emit(f"@{pn} mov.b32 {bits}, {_F32_NAN}")
    b.emit(f"mov.b32 {f}, {bits}")
    b.emit(f"mul.rn.f32 $0, {f}, 0f3F000000")
    return b.text()


def _e4m3_half_to_f32_asm() -> str:
    """Exact ``0.5 * e4m3`` for E4M3 byte ``$1`` (subnormals and NaN included)."""
    b = _PtxBlock()
    _emit_e4m3_to_f32(b, "$0", "$1", 0, scale_f32=_F32_2_POW_119)
    return b.text()


def _e4m3x4_scaled_bf16x2x2_fma_asm() -> str:
    """Packed SM80 ``fma.rn.bf16x2`` E4M3x4 -> scaled BF16x2x2 with NaN handling.

    Each E4M3 magnitude ``0x00..0x7F`` is positioned at BF16 bits ``[10:4]``
    (values ``0x0000..0x07F0``).  Adding ``0x0010`` sets bit 11 (``0x0800``)
    only for the NaN code ``0x7F`` (no carry between lanes); multiplying that
    bit by 15 produces ``0x7800``, turning ``0x07F0`` into quiet NaN ``0x7FF0``
    before the bias-correction and scale ``fma.rn.bf16x2`` instructions.
    """
    b = _PtxBlock()
    z, x0, x1 = b.reg("b32"), b.reg("b32"), b.reg("b32")
    s0, s1, n0, n1 = b.reg("b32"), b.reg("b32"), b.reg("b32"), b.reg("b32")
    v0, v1, bias, nz = b.reg("b32"), b.reg("b32"), b.reg("b32"), b.reg("b32")
    b.emit(f"mov.b32 {z}, 0")
    b.emit(f"mov.b32 {bias}, 0x7B807B80")
    b.emit(f"mov.b32 {nz}, 0x80008000")
    b.emit(f"prmt.b32 {x0}, $2, {z}, 0x1404")
    b.emit(f"prmt.b32 {x1}, $2, {z}, 0x3424")
    b.emit(f"shr.u32 {s0}, {x0}, 4")
    b.emit(f"shr.u32 {s1}, {x1}, 4")
    b.emit(f"and.b32 {s0}, {s0}, 0x07F007F0")
    b.emit(f"and.b32 {s1}, {s1}, 0x07F007F0")
    b.emit(f"add.u32 {n0}, {s0}, 0x00100010")
    b.emit(f"add.u32 {n1}, {s1}, 0x00100010")
    b.emit(f"and.b32 {n0}, {n0}, 0x08000800")
    b.emit(f"and.b32 {n1}, {n1}, 0x08000800")
    b.emit(f"mul.lo.u32 {n0}, {n0}, 15")
    b.emit(f"mul.lo.u32 {n1}, {n1}, 15")
    b.emit(f"lop3.b32 {v0}, {x0}, {nz}, {s0}, 0xEA")
    b.emit(f"lop3.b32 {v1}, {x1}, {nz}, {s1}, 0xEA")
    b.emit(f"or.b32 {v0}, {v0}, {n0}")
    b.emit(f"or.b32 {v1}, {v1}, {n1}")
    b.emit(f"fma.rn.bf16x2 {v0}, {v0}, {bias}, {nz}")
    b.emit(f"fma.rn.bf16x2 {v1}, {v1}, {bias}, {nz}")
    b.emit(f"fma.rn.bf16x2 $0, {v0}, $3, {nz}")
    b.emit(f"fma.rn.bf16x2 $1, {v1}, $3, {nz}")
    return b.text()


def _ue8m0_asm() -> str:
    b = _PtxBlock()
    _emit_ue8m0_dup(b, "$0", "$1")
    return b.text()


def _ue8m0x2_pair_asm() -> str:
    b = _PtxBlock()
    hi_byte = b.reg("b32")
    b.emit(f"shr.u32 {hi_byte}, $2, 8")
    _emit_ue8m0_dup(b, "$0", "$2")
    _emit_ue8m0_dup(b, "$1", hi_byte)
    return b.text()


def _e4m3_bf16_dup_asm(n_bytes: int) -> str:
    """Duplicated BF16x2 for each of the first ``n_bytes`` E4M3 bytes in ``$n``."""
    b = _PtxBlock()
    for i in range(n_bytes):
        f = b.reg("f32")
        _emit_e4m3_to_f32(b, f, f"${n_bytes}", 8 * i)
        b.emit(f"cvt.rn.bf16x2.f32 ${i}, {f}, {f}")
    return b.text()


def _e4m3x4_scaled_asm() -> str:
    b = _PtxBlock()
    slo, shi = _emit_bf16x2_scale_halves(b, "$3")
    w = [b.reg("f32") for _ in range(4)]
    for i in range(4):
        _emit_e4m3_to_f32(b, w[i], "$2", 8 * i)
    for out, (lo, hi) in enumerate(((w[0], w[1]), (w[2], w[3]))):
        b.emit(f"mul.rn.f32 {lo}, {lo}, {slo}")
        b.emit(f"mul.rn.f32 {hi}, {hi}, {shi}")
        b.emit(f"cvt.rn.bf16x2.f32 ${out}, {hi}, {lo}")
    return b.text()


# E2M1 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} as BF16 high/low bytes, indexed by
# the 3 magnitude bits, packed little-endian into two prmt source words each.
_E2M1_BF16_HI_LUT = (0x3F3F3F00, 0x40404040)
_E2M1_BF16_LO_LUT = (0xC0800000, 0xC0804000)


def _e2m1x8_scaled_asm() -> str:
    b = _PtxBlock()
    slo, shi = _emit_bf16x2_scale_halves(b, "$5")
    luts = []
    for word in (*_E2M1_BF16_HI_LUT, *_E2M1_BF16_LO_LUT):
        r = b.reg("b32")
        b.emit(f"mov.b32 {r}, 0x{word:08X}")
        luts.append(r)
    hi_a, hi_b, lo_a, lo_b = luts
    sel = [b.reg("b32"), b.reg("b32")]
    b.emit(f"and.b32 {sel[0]}, $4, 0x7777")
    b.emit(f"shr.u32 {sel[1]}, $4, 16")
    b.emit(f"and.b32 {sel[1]}, {sel[1]}, 0x7777")
    v = [b.reg("b32") for _ in range(4)]
    for half in range(2):
        hi_bytes, lo_bytes = b.reg("b32"), b.reg("b32")
        b.emit(f"prmt.b32 {hi_bytes}, {hi_a}, {hi_b}, {sel[half]}")
        b.emit(f"prmt.b32 {lo_bytes}, {lo_a}, {lo_b}, {sel[half]}")
        # Byte 2*half holds nibbles (0, 1); byte 2*half+1 holds nibbles (2, 3).
        b.emit(f"prmt.b32 {v[2 * half]}, {lo_bytes}, {hi_bytes}, 0x5140")
        b.emit(f"prmt.b32 {v[2 * half + 1]}, {lo_bytes}, {hi_bytes}, 0x7362")
    t = b.reg("b32")
    xlo, xhi = b.reg("f32"), b.reg("f32")
    for i in range(4):
        # Sign of each nibble is bit 3; move bits 3 and 7 of byte i to bits 15/31.
        src = "$4"
        if i:
            b.emit(f"shr.u32 {t}, $4, {8 * i}")
            src = t
        b.emit(f"and.b32 {t}, {src}, 0x88")
        b.emit(f"mul.lo.u32 {t}, {t}, 0x1001000")
        b.emit(f"and.b32 {t}, {t}, 0x80008000")
        b.emit(f"or.b32 {v[i]}, {v[i]}, {t}")
        b.emit(f"shl.b32 {t}, {v[i]}, 16")
        b.emit(f"mov.b32 {xlo}, {t}")
        b.emit(f"and.b32 {t}, {v[i]}, 0xFFFF0000")
        b.emit(f"mov.b32 {xhi}, {t}")
        b.emit(f"mul.rn.f32 {xlo}, {xlo}, {slo}")
        b.emit(f"mul.rn.f32 {xhi}, {xhi}, {shi}")
        b.emit(f"cvt.rn.bf16x2.f32 ${i}, {xhi}, {xlo}")
    return b.text()


def _int8x4_asm() -> str:
    b = _PtxBlock()
    f = [b.reg("f32") for _ in range(4)]
    q = b.reg("s32")
    for i in range(4):
        b.emit(f"bfe.s32 {q}, $2, {8 * i}, 8")
        b.emit(f"cvt.rn.f32.s32 {f[i]}, {q}")
    b.emit(f"cvt.rn.bf16x2.f32 $0, {f[1]}, {f[0]}")
    b.emit(f"cvt.rn.bf16x2.f32 $1, {f[3]}, {f[2]}")
    return b.text()


# Public PTX bodies (also consumed by the PTX assembly and bit-exactness tests).
UE8M0_TO_BF16X2_ASM = _ue8m0_asm()
UE8M0X2_TO_BF16X2_PAIR_ASM = _ue8m0x2_pair_asm()
UE8M0_HALF_TO_F32_ASM = _ue8m0_half_to_f32_asm()
E4M3_TO_BF16X2_ASM = _e4m3_bf16_dup_asm(1)
E4M3X2_TO_BF16X2_PAIR_ASM = _e4m3_bf16_dup_asm(2)
E4M3X4_TO_BF16X2_QUAD_ASM = _e4m3_bf16_dup_asm(4)
E4M3_HALF_TO_F32_ASM = _e4m3_half_to_f32_asm()
E4M3X4_SCALED_TO_BF16X2X2_ASM = _e4m3x4_scaled_asm()
E4M3X4_SCALED_BF16X2X2_FMA_ASM = _e4m3x4_scaled_bf16x2x2_fma_asm()
E2M1X8_SCALED_TO_BF16X2X4_ASM = _e2m1x8_scaled_asm()
INT8X4_TO_BF16X2X2_ASM = _int8x4_asm()


def _unpack_struct(res, n: int, *, loc, ip):
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n)
    )


def _scalar_asm(asm: str, args, *, loc, ip) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip) for a in args],
            asm,
            "=r" + ",r" * len(args),
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _struct_asm(asm: str, n_out: int, args, *, loc, ip):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * n_out),
        [Uint32(a).ir_value(loc=loc, ip=ip) for a in args],
        asm,
        _outputs(n_out) + ",r" * len(args),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return _unpack_struct(res, n_out, loc=loc, ip=ip)


def _f32_asm(asm: str, args, *, loc, ip) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(a).ir_value(loc=loc, ip=ip) for a in args],
            asm,
            "=f" + ",r" * len(args),
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ue8m0_to_bf16x2_sm8x(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    return _scalar_asm(UE8M0_TO_BF16X2_ASM, (scale_byte,), loc=loc, ip=ip)


@dsl_user_op
def ue8m0x2_to_bf16x2_pair_sm8x(scale_u16: Uint32, *, loc=None, ip=None):
    return _struct_asm(UE8M0X2_TO_BF16X2_PAIR_ASM, 2, (scale_u16,), loc=loc, ip=ip)


@dsl_user_op
def ue8m0_half_to_f32_sm8x(scale_byte: Uint32, *, loc=None, ip=None) -> Float32:
    return _f32_asm(UE8M0_HALF_TO_F32_ASM, (scale_byte,), loc=loc, ip=ip)


@dsl_user_op
def e4m3_to_bf16x2_sm8x(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    return _scalar_asm(E4M3_TO_BF16X2_ASM, (scale_byte,), loc=loc, ip=ip)


@dsl_user_op
def e4m3x2_to_bf16x2_pair_sm8x(scale_u16: Uint32, *, loc=None, ip=None):
    return _struct_asm(E4M3X2_TO_BF16X2_PAIR_ASM, 2, (scale_u16,), loc=loc, ip=ip)


@dsl_user_op
def e4m3x4_to_bf16x2_quad_sm8x(scale_u32: Uint32, *, loc=None, ip=None):
    return _struct_asm(E4M3X4_TO_BF16X2_QUAD_ASM, 4, (scale_u32,), loc=loc, ip=ip)


@dsl_user_op
def e4m3_half_to_f32_sm8x(scale_byte: Uint32, *, loc=None, ip=None) -> Float32:
    return _f32_asm(E4M3_HALF_TO_F32_ASM, (scale_byte,), loc=loc, ip=ip)


@dsl_user_op
def e4m3x4_scaled_to_bf16x2x2_sm8x(
    packed4: Uint32, factors_bf16x2: Uint32, *, loc=None, ip=None
):
    return _struct_asm(
        E4M3X4_SCALED_TO_BF16X2X2_ASM, 2, (packed4, factors_bf16x2), loc=loc, ip=ip
    )


@dsl_user_op
def e4m3x4_scaled_bf16x2x2_fma_sm8x(
    packed4: Uint32, scale_bf16x2: Uint32, *, loc=None, ip=None
):
    return _struct_asm(
        E4M3X4_SCALED_BF16X2X2_FMA_ASM, 2, (packed4, scale_bf16x2), loc=loc, ip=ip
    )


@dsl_user_op
def e2m1x8_scaled_to_bf16x2x4_sm8x(
    packed8: Uint32, factors_bf16x2: Uint32, *, loc=None, ip=None
):
    return _struct_asm(
        E2M1X8_SCALED_TO_BF16X2X4_ASM, 4, (packed8, factors_bf16x2), loc=loc, ip=ip
    )


@dsl_user_op
def int8x4_to_bf16x2x2_sm8x(packed4: Uint32, *, loc=None, ip=None):
    return _struct_asm(INT8X4_TO_BF16X2X2_ASM, 2, (packed4,), loc=loc, ip=ip)


@dsl_user_op
def _ld_global_nc_noalloc_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return _unpack_struct(res, 4, loc=loc, ip=ip)


@dsl_user_op
def _ld_global_noalloc_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return _unpack_struct(res, 4, loc=loc, ip=ip)


@cute.jit
def ld_global_v8_as_2xv4_sm8x(addr: Int64, coherent: cutlass.Constexpr[bool] = False):
    """Load 256 bits as two 128-bit ``L1::no_allocate`` loads (no v8 on SM8x)."""
    if cutlass.const_expr(coherent):
        p0, p1, p2, p3 = _ld_global_noalloc_v4_u32(addr)
        p4, p5, p6, p7 = _ld_global_noalloc_v4_u32(addr + Int64(16))
    else:
        p0, p1, p2, p3 = _ld_global_nc_noalloc_v4_u32(addr)
        p4, p5, p6, p7 = _ld_global_nc_noalloc_v4_u32(addr + Int64(16))
    return (p0, p1, p2, p3, p4, p5, p6, p7)

"""PTX intrinsics shared by the CuTe DSL PCIe collectives.

The communication kernels specify the scope and ordering of every protocol
record access. CUDA's default global-memory operations are not a cross-device
visibility contract; the explicit ``.sys`` operations below are. Keeping these
operations isolated also makes generated-code inspection deterministic while
the surrounding kernels remain in Python/CuTe DSL.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Tuple

from b12x._lib.compiler import has_offline_compile_target, target_compute_capability
from cutlass import Float32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch


_TARGET_DEVICE_LOCAL = threading.local()


def _valid_capability(value: object) -> tuple[int, int] | None:
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(type(v) is int and v >= 0 for v in value)
    ):
        return (int(value[0]), int(value[1]))
    return None


@contextmanager
def comm_target_device_context(device: object = None):
    """Bind an explicit target device across capability checks and CuTe compilation.

    Sets a thread-local target device override for ``comm_target_capability(None)``
    and, on live CUDA hosts with a valid ordinal, enters ``torch.cuda.device(ordinal)``
    so ``b12x_compile`` and emitted PTX resolve from the same device as cache keys.
    """
    prev = getattr(_TARGET_DEVICE_LOCAL, "device", None)
    _TARGET_DEVICE_LOCAL.device = device
    cuda_ctx = None
    try:
        if (
            device is not None
            and not has_offline_compile_target()
            and torch.cuda.is_available()
        ):
            ordinal: int | None = None
            if isinstance(device, int) and not isinstance(device, bool):
                ordinal = int(device)
            elif isinstance(device, (torch.device, str)):
                try:
                    dev = torch.device(device)
                    if dev.type == "cuda":
                        ordinal = dev.index
                except (RuntimeError, TypeError, ValueError):
                    ordinal = None
            if ordinal is not None and 0 <= ordinal < torch.cuda.device_count():
                cuda_ctx = torch.cuda.device(ordinal)
                cuda_ctx.__enter__()
        yield
    finally:
        if cuda_ctx is not None:
            cuda_ctx.__exit__(None, None, None)
        _TARGET_DEVICE_LOCAL.device = prev


def comm_target_capability(device: object = None) -> tuple[int, int] | None:
    """Resolve the target ``(major, minor)`` capability, failing closed to ``None``.

    Checks explicit device capability attributes, any active
    ``comm_target_device_context`` binding, pinned offline compile targets in
    ``b12x._lib.compiler``, and live ``torch.cuda.get_device_capability``.
    """
    if device is None:
        device = getattr(_TARGET_DEVICE_LOCAL, "device", None)

    if device is not None:
        cap = _valid_capability(getattr(device, "compute_capability", None))
        if cap is not None:
            return cap
        identity = getattr(device, "identity", None)
        if identity is not None:
            cap = _valid_capability(getattr(identity, "compute_capability", None))
            if cap is not None:
                return cap

    ordinal: int | None = None
    if device is None:
        ordinal = None
    elif isinstance(device, int) and not isinstance(device, bool):
        ordinal = int(device)
    elif isinstance(device, (torch.device, str)):
        try:
            dev = torch.device(device)
        except (RuntimeError, TypeError, ValueError):
            return None
        if dev.type != "cuda":
            return None
        ordinal = dev.index
    else:
        return None

    return target_compute_capability(ordinal)


def comm_target_supports_clusters(device: object = None) -> bool:
    """Return True when the target architecture supports CTA clusters (major >= 9)."""
    cap = comm_target_capability(device)
    return cap is not None and cap[0] >= 9


def comm_target_supports_pdl(device: object = None) -> bool:
    """Return True when the target architecture supports Programmatic Dependent Launch (major >= 9)."""
    cap = comm_target_capability(device)
    return cap is not None and cap[0] >= 9


def comm_target_supports_native_bf16x2_add(device: object = None) -> bool:
    """Return True when the target architecture supports native ``add.rn.bf16x2`` (major >= 9)."""
    cap = comm_target_capability(device)
    return cap is not None and cap[0] >= 9


def comm_target_supports_acquire_fence(device: object = None) -> bool:
    """Return True when the target architecture supports acquire-only PTX fences (major >= 9)."""
    cap = comm_target_capability(device)
    return cap is not None and cap[0] >= 9


def comm_target_supports_fp8_hw(device: object = None) -> bool:
    """Return True when the target architecture supports hardware E4M3FN PTX conversions."""
    cap = comm_target_capability(device)
    return cap is not None and cap >= (8, 9)


def comm_launch_cluster(
    cluster: tuple[int, int, int] = (1, 1, 1),
    *,
    device: object = None,
) -> tuple[int, int, int] | None:
    """Return ``cluster`` on cluster-capable targets (major >= 9).

    Omits singleton ``(1, 1, 1)`` cluster metadata on ``major < 9`` and fails
    closed with ``ValueError`` if a multi-CTA cluster is requested on a
    non-cluster target.
    """
    if comm_target_supports_clusters(device):
        return cluster
    if cluster != (1, 1, 1):
        raise ValueError(
            f"multi-CTA cluster {cluster} requires a cluster-capable GPU (major >= 9)"
        )
    return None


@dsl_user_op
def mul_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def add_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_as_u32(value: Float32, *, loc=None, ip=None) -> Uint32:
    """Bitcast float32 to uint32 without numeric conversion."""

    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_u64(addr: Int64, *, loc=None, ip=None) -> Uint64:
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_u64(addr: Int64, *, loc=None, ip=None) -> Uint64:
    """Read an immutable device table entry through the read-only cache."""

    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_generic_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Load an f32 through a generic/UVA address."""

    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_global_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_relaxed_sys_global_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load one NCCL-style PCIe data-and-epoch line at system scope."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.sys.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [index], loc=loc, ip=ip))
        for index in range(4)
    )


@dsl_user_op
def st_relaxed_sys_global_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Store one NCCL-style PCIe data-and-epoch line at system scope."""

    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.sys.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_acquire_sys_global_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load a four-word generation flag with system acquire ordering."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.sys.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [index], loc=loc, ip=ip))
        for index in range(4)
    )


@dsl_user_op
def st_release_sys_global_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish a four-word generation flag with system release ordering."""

    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.release.sys.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def add_f16x2(left: Uint32, right: Uint32, *, loc=None, ip=None) -> Uint32:
    """Add two packed FP16 lanes with round-to-nearest semantics."""

    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(left).ir_value(loc=loc, ip=ip),
                Uint32(right).ir_value(loc=loc, ip=ip),
            ],
            "add.rn.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def add_bf16x2(left: Uint32, right: Uint32, *, loc=None, ip=None) -> Uint32:
    """Add two packed BF16 lanes with round-to-nearest semantics."""
    if comm_target_supports_native_bf16x2_add():
        return Uint32(
            llvm.inline_asm(
                T.i32(),
                [
                    Uint32(left).ir_value(loc=loc, ip=ip),
                    Uint32(right).ir_value(loc=loc, ip=ip),
                ],
                "add.rn.bf16x2 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(left).ir_value(loc=loc, ip=ip),
                Uint32(right).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 a0, a1, b0, b1;
                .reg .f32 fa0, fa1, fb0, fb1, s0, s1;
                mov.b32 {a0, a1}, $1;
                mov.b32 {b0, b1}, $2;
                cvt.f32.bf16 fa0, a0;
                cvt.f32.bf16 fa1, a1;
                cvt.f32.bf16 fb0, b0;
                cvt.f32.bf16 fb1, b1;
                add.rn.f32 s0, fa0, fb0;
                add.rn.f32 s1, fa1, fb1;
                cvt.rn.bf16x2.f32 $0, s1, s0;
            }
            """,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _sw_f32x4_to_e4m3x4_ptx() -> str:
    lines = [
        "{",
        "    .reg .u32 bits, sgn, abs_b, sub_b, mag_sub, lsb, rbias, rnd, mag_norm, mag, bval, acc;",
        "    .reg .f32 abs_f, sub_f;",
        "    .reg .pred p_sub, p_ovf, p_nan;",
        "    mov.u32 acc, 0;",
    ]
    for idx in range(4):
        shift = idx * 8
        lines.extend(
            [
                f"    mov.b32 bits, ${idx + 1};",
                "    shr.u32 sgn, bits, 24;",
                "    and.b32 sgn, sgn, 0x80;",
                "    and.b32 abs_b, bits, 0x7fffffff;",
                "    mov.b32 abs_f, abs_b;",
                "    add.rn.f32 sub_f, abs_f, 0f46800000;",
                "    mov.b32 sub_b, sub_f;",
                "    and.b32 mag_sub, sub_b, 0xf;",
                "    shr.u32 lsb, abs_b, 20;",
                "    and.b32 lsb, lsb, 1;",
                "    add.u32 rbias, lsb, 0x7ffff;",
                "    add.u32 rnd, abs_b, rbias;",
                "    sub.u32 rnd, rnd, 0x3c000000;",
                "    shr.u32 mag_norm, rnd, 20;",
                "    setp.lt.u32 p_sub, abs_b, 0x3c800000;",
                "    selp.b32 mag, mag_sub, mag_norm, p_sub;",
                "    setp.ge.u32 p_ovf, abs_b, 0x43e00000;",
                "    selp.b32 mag, 0x7e, mag, p_ovf;",
                "    setp.gt.u32 p_nan, abs_b, 0x7f800000;",
                "    selp.b32 mag, 0x7f, mag, p_nan;",
                "    or.b32 bval, sgn, mag;",
                f"    shl.b32 bval, bval, {shift};" if shift else "    // lane 0",
                "    or.b32 acc, acc, bval;",
            ]
        )
    lines.extend(["    mov.b32 $0, acc;", "}"])
    return "\n".join(lines)


def _sw_e4m3x4_to_f32x4_ptx() -> str:
    lines = [
        "{",
        "    .reg .u32 b, sgn, mag, exp, mant, n_exp, m_bits, norm_bits, sub_bits, res_bits;",
        "    .reg .f32 sub_f;",
        "    .reg .pred p_sub, p_nan;",
    ]
    for idx in range(4):
        shift = idx * 8
        lines.extend(
            [
                f"    shr.u32 b, $4, {shift};" if shift else "    mov.b32 b, $4;",
                "    and.b32 sgn, b, 0x80;",
                "    shl.b32 sgn, sgn, 24;",
                "    and.b32 mag, b, 0x7f;",
                "    shr.u32 exp, mag, 3;",
                "    and.b32 mant, mag, 7;",
                "    add.u32 n_exp, exp, 120;",
                "    shl.b32 n_exp, n_exp, 23;",
                "    shl.b32 m_bits, mant, 20;",
                "    or.b32 norm_bits, n_exp, m_bits;",
                "    or.b32 sub_bits, m_bits, 0x3c800000;",
                "    mov.b32 sub_f, sub_bits;",
                "    sub.rn.f32 sub_f, sub_f, 0f3C800000;",
                "    mov.b32 sub_bits, sub_f;",
                "    setp.eq.u32 p_sub, exp, 0;",
                "    selp.b32 res_bits, sub_bits, norm_bits, p_sub;",
                "    setp.eq.u32 p_nan, mag, 127;",
                "    selp.b32 res_bits, 0x7fc00000, res_bits, p_nan;",
                "    or.b32 res_bits, res_bits, sgn;",
                f"    mov.b32 ${idx}, res_bits;",
            ]
        )
    lines.append("}")
    return "\n".join(lines)


_SW_F32X4_TO_E4M3X4_PTX = _sw_f32x4_to_e4m3x4_ptx()
_SW_E4M3X4_TO_F32X4_PTX = _sw_e4m3x4_to_f32x4_ptx()


@dsl_user_op
def comm_cvt_f32x4_to_e4m3x4(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Convert 4 float32 values to 4 packed E4M3FN bytes (hw on >= SM89, bit-exact sw on SM80/SM86)."""
    if comm_target_supports_fp8_hw():
        from b12x._lib.intrinsics.conversion import cvt_f32x4_to_e4m3x4

        return cvt_f32x4_to_e4m3x4(v0, v1, v2, v3, loc=loc, ip=ip)
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            _SW_F32X4_TO_E4M3X4_PTX,
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def comm_cvt_e4m3x4_to_f32x4(
    packed_u32: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Decode 4 packed E4M3FN bytes to 4 float32 values (hw on >= SM89, bit-exact sw on SM80/SM86)."""
    if comm_target_supports_fp8_hw():
        from b12x._lib.intrinsics.conversion import (
            cvt_e4m3x2_to_f16x2_pair,
            f16x2_to_f32x2,
        )

        h01, h23 = cvt_e4m3x2_to_f16x2_pair(packed_u32, loc=loc, ip=ip)
        f0, f1 = f16x2_to_f32x2(h01, loc=loc, ip=ip)
        f2, f3 = f16x2_to_f32x2(h23, loc=loc, ip=ip)
        return (f0, f1, f2, f3)
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Uint32(packed_u32).ir_value(loc=loc, ip=ip)],
        _SW_E4M3X4_TO_F32X4_PTX,
        "=&f,=&f,=&f,=&f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def st_global_f32(addr: Int64, value: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def unpack_f16x2(value: Uint32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(value).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 lo, hi;
            mov.b32 {lo, hi}, $2;
            cvt.f32.f16 $0, lo;
            cvt.f32.f16 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def unpack_bf16x2(value: Uint32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(value).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 lo, hi;
            mov.b32 {lo, hi}, $2;
            cvt.f32.bf16 $0, lo;
            cvt.f32.bf16 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def pack_f32x2_to_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Match two scalar ``__float2bfloat16`` conversions without saturation."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 blo, bhi;
                cvt.rn.bf16.f32 blo, $1;
                cvt.rn.bf16.f32 bhi, $2;
                mov.b32 $0, {blo, bhi};
            }
            """,
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def nanosleep_u32(nanoseconds: Uint32, *, loc=None, ip=None) -> None:
    """Suspend the executing thread for approximately ``nanoseconds`` ns."""
    llvm.inline_asm(
        None,
        [Uint32(nanoseconds).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pcie_arrive_and_wait(
    self_counter_addr: Int64,
    peer_counter_slot0_addr: Int64,
    wait_counter_slot0_addr: Int64,
    slot_stride_bytes: Int64,
    *,
    nanosleep_ns: int = 0,
    loc=None,
    ip=None,
) -> None:
    """Publish prior writes and acquire peer writes through alternating flags."""
    ns = int(nanosleep_ns)
    if not 0 <= ns <= 1_000_000:
        raise ValueError(f"nanosleep_ns must be in [0, 1000000], got {ns}")
    sleep_line = f"            @!done nanosleep.u32 {ns};\n" if ns > 0 else ""
    llvm.inline_asm(
        None,
        [
            Int64(self_counter_addr).ir_value(loc=loc, ip=ip),
            Int64(peer_counter_slot0_addr).ir_value(loc=loc, ip=ip),
            Int64(wait_counter_slot0_addr).ir_value(loc=loc, ip=ip),
            Int64(slot_stride_bytes).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .pred done;
            .reg .b32 val, seen, parity;
            .reg .b64 slot_off, peer_addr, wait_addr;
            ld.global.u32 val, [$0];
            add.u32 val, val, 1;
            st.global.u32 [$0], val;
            and.b32 parity, val, 1;
            cvt.u64.u32 slot_off, parity;
            mul.lo.u64 slot_off, slot_off, $3;
            add.u64 peer_addr, $1, slot_off;
            add.u64 wait_addr, $2, slot_off;
            st.release.sys.global.u32 [peer_addr], val;
        wait_again:
            ld.acquire.sys.global.u32 seen, [wait_addr];
            setp.eq.u32 done, seen, val;
{sleep_line}            @!done bra wait_again;
        }}
        """,
        "l,l,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_relaxed_gpu_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atomic_add_global_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(value).ir_value(loc=loc, ip=ip),
            ],
            "atom.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sync_threads_after_u32(val: Uint32, *, loc=None, ip=None) -> Uint32:
    """CTA barrier with a hardware data dependency on ``val``.

    A plain ``bar.sync 0`` does not take ``val`` as an operand, so ``ptxas``
    may schedule ``BAR.SYNC.DEFER_BLOCKING`` before waiting on the scoreboard
    of a prior ``ld.relaxed.gpu.global.u32`` whose result is only consumed
    after the barrier.  Routing ``val`` through ``bar.red.and.pred`` forces
    every warp to complete the load of ``val`` before arriving at the CTA
    barrier while acting as an exact mathematical identity on all 32-bit
    values of ``val`` (``selp`` returns ``0xffffffff`` only when every thread
    in the CTA observed ``0xffffffff``).
    """

    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p, q;
                setp.eq.u32 p, $1, 0xffffffff;
                bar.red.and.pred q, 0, p;
                selp.u32 $0, 0xffffffff, $1, q;
            }
            """,
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def graph_epoch_arrive_serialized(
    epoch_addr: Int64,
    arrived_addr: Int64,
    blocks: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Advance an epoch for execution-ordered kernels on one local GPU.

    Every CTA must call this once after all epoch-loading threads have
    completed their ``ld.relaxed.gpu.global`` epoch load and passed
    ``sync_threads_after_u32``.  ``atom.release.gpu.global.inc`` releases
    every arriving CTA's prior epoch loads into the arrival counter's release
    sequence; the final CTA executes ``fence.acquire.gpu`` on ``major >= 9``
    (or ``fence.acq_rel.gpu`` on ``major < 9``, where acquire-only fences are
    unavailable) before its ``st.relaxed.gpu.global`` epoch update,
    establishing GPU-scope happens-before without invalidating L1 caches on
    non-final CTAs. Same-stream kernel execution ordering publishes the updated
    epoch before the next launch.
    """

    ptx = """
        {
            .reg .pred not_last;
            .reg .b32 prior, last, generation;
            sub.u32 last, $2, 1;
            atom.release.gpu.global.inc.u32 prior, [$1], last;
            setp.ne.u32 not_last, prior, last;
            @not_last bra serialized_epoch_arrive_done;
            fence.acquire.gpu;
            ld.relaxed.gpu.global.u32 generation, [$0];
            add.u32 generation, generation, 1;
            st.relaxed.gpu.global.u32 [$0], generation;
        serialized_epoch_arrive_done:
        }
        """
    if not comm_target_supports_acquire_fence():
        ptx = ptx.replace("fence.acquire.gpu;", "fence.acq_rel.gpu;")
    llvm.inline_asm(
        None,
        [
            Int64(epoch_addr).ir_value(loc=loc, ip=ip),
            Int64(arrived_addr).ir_value(loc=loc, ip=ip),
            Uint32(blocks).ir_value(loc=loc, ip=ip),
        ],
        ptx,
        "l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def plain_graph_epoch_arrive(
    epoch_addr: Int64,
    arrived_addr: Int64,
    blocks: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Advance a plain peer-push epoch, reserving wire tags zero and one.

    Every CTA must call this once after all epoch-loading threads have
    completed their ``ld.relaxed.gpu.global`` epoch load and passed
    ``sync_threads_after_u32``.  ``atom.release.gpu.global.inc`` releases
    every CTA's epoch loads into the arrival counter's release sequence; the
    final CTA executes ``fence.acquire.gpu`` on ``major >= 9`` (or
    ``fence.acq_rel.gpu`` on ``major < 9``, where acquire-only fences are
    unavailable) before its ``st.relaxed.gpu.global`` epoch advance,
    establishing GPU-scope happens-before without issuing an L1 invalidation on
    non-final CTAs. The final epoch's kernel drains peers and clears both
    incoming slots before returning. Pull and fused collectives use separate
    counters.
    """

    ptx = """
        {
            .reg .pred not_last, rollover;
            .reg .b32 prior, last, generation, next_generation;
            sub.u32 last, $2, 1;
            atom.release.gpu.global.inc.u32 prior, [$1], last;
            setp.ne.u32 not_last, prior, last;
            @not_last bra plain_epoch_arrive_done;
            fence.acquire.gpu;
            ld.relaxed.gpu.global.u32 generation, [$0];
            setp.eq.u32 rollover, generation, 0xfffffffd;
            add.u32 next_generation, generation, 1;
            selp.u32 next_generation, 0, next_generation, rollover;
            st.relaxed.gpu.global.u32 [$0], next_generation;
        plain_epoch_arrive_done:
        }
        """
    if not comm_target_supports_acquire_fence():
        ptx = ptx.replace("fence.acquire.gpu;", "fence.acq_rel.gpu;")
    llvm.inline_asm(
        None,
        [
            Int64(epoch_addr).ir_value(loc=loc, ip=ip),
            Int64(arrived_addr).ir_value(loc=loc, ip=ip),
            Uint32(blocks).ir_value(loc=loc, ip=ip),
        ],
        ptx,
        "l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def threadfence_gpu(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.sc.gpu;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def spin_until_changed_acquire_gpu(
    addr: Int64, generation: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(generation).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred same;
            .reg .b32 seen;
        generation_wait:
            ld.acquire.gpu.global.u32 seen, [$0];
            setp.eq.u32 same, seen, $1;
            @same bra generation_wait;
        }
        """,
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def rsqrt_approx_f32(value: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def float_order_key(value: Float32, *, loc=None, ip=None) -> Uint32:
    """Map a float onto a u32 whose unsigned order matches float order.

    Lets a (score, expert) pair be packed into one integer key, so "better
    candidate" becomes a plain integer max and the tie-break stops costing a
    second comparison.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .u32 bits, mask;
                mov.b32 bits, $1;
                shr.u32 mask, bits, 31;
                mul.lo.u32 mask, mask, 0x7fffffff;
                or.b32 mask, mask, 0x80000000;
                xor.b32 $0, bits, mask;
            }
            """,
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def redux_max_u32(value: Uint32, *, loc=None, ip=None) -> Uint32:
    """Warp-wide unsigned max in one instruction.

    ``cute.arch.warp_redux_sync`` exposes the float variant, which libNVVM
    rejects for sm_120a; the integer one is what the kernel actually needs.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(value).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _globaltimer(*, loc=None, ip=None):
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )

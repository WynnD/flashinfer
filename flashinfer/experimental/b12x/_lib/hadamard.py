"""Pure CuTe DSL 128-point Walsh-Hadamard transform for EXL3 rotations."""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.intrinsics.memory import ld_global_nc_v2_u32, st_global_v2_u32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2, pack_f32x2_to_half2
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_HADAMARD_CACHE: dict = {}
_INV_SQRT_128 = 1.0 / math.sqrt(128.0)


def _memoize_hadamard(fn):
    def wrapper(*args):
        key = (fn.__name__, args)
        val = _HADAMARD_CACHE.get(key)
        if val is None:
            val = fn(*args)
            _HADAMARD_CACHE[key] = val
        return val

    wrapper.__name__ = fn.__name__
    return wrapper


def _cutlass_dtype(dtype: torch.dtype):
    if dtype == torch.float16:
        return Float16
    if dtype == torch.bfloat16:
        return BFloat16
    raise TypeError(f"had_r_128 supports float16 and bfloat16, got {dtype}")


@dsl_user_op
def _unpack_f16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 h0, h1;
            mov.b32 {h0, h1}, $2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)), Float32(
        llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    )


@dsl_user_op
def _unpack_bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xFFFF0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)), Float32(
        llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    )


@cute.jit
def _load4_f32(base_addr: Int64, is_bf16: cutlass.Constexpr[bool]):
    w0, w1 = ld_global_nc_v2_u32(base_addr)
    if cutlass.const_expr(is_bf16):
        v0, v1 = _unpack_bf16x2_to_f32x2(w0)
        v2, v3 = _unpack_bf16x2_to_f32x2(w1)
    else:
        v0, v1 = _unpack_f16x2_to_f32x2(w0)
        v2, v3 = _unpack_f16x2_to_f32x2(w1)
    return v0, v1, v2, v3


@cute.jit
def _store4_f32(
    base_addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    is_bf16: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(is_bf16):
        st_global_v2_u32(
            base_addr,
            pack_f32x2_to_bfloat2(v0, v1),
            pack_f32x2_to_bfloat2(v2, v3),
        )
    else:
        st_global_v2_u32(
            base_addr,
            pack_f32x2_to_half2(v0, v1),
            pack_f32x2_to_half2(v2, v3),
        )


@cute.jit
def _wht128_body(v0: Float32, v1: Float32, v2: Float32, v3: Float32, lane: Int32):
    a0, a1, a2, a3 = v0 + v1, v0 - v1, v2 + v3, v2 - v3
    b0, b1, b2, b3 = a0 + a2, a1 + a3, a0 - a2, a1 - a3
    for stage in cutlass.range_constexpr(5):
        mask = 1 << stage
        p0 = cute.arch.shuffle_sync_bfly(b0, offset=mask)
        p1 = cute.arch.shuffle_sync_bfly(b1, offset=mask)
        p2 = cute.arch.shuffle_sync_bfly(b2, offset=mask)
        p3 = cute.arch.shuffle_sync_bfly(b3, offset=mask)
        neg = (lane & Int32(mask)) != Int32(0)
        b0 = p0 - b0 if neg else b0 + p0
        b1 = p1 - b1 if neg else b1 + p1
        b2 = p2 - b2 if neg else b2 + p2
        b3 = p3 - b3 if neg else b3 + p3
    return b0, b1, b2, b3


class Hadamard128Kernel:
    """Vectorized 64-bit load/store warp-shuffle 128-point orthonormal WHT."""

    def __init__(
        self,
        in_dtype,
        out_dtype,
        scale_dtype,
        has_pre: bool,
        has_post: bool,
        warps_per_cta: int = 4,
    ):
        self.in_dtype = in_dtype
        self.out_dtype = out_dtype
        self.scale_dtype = scale_dtype
        self.in_is_bf16 = in_dtype is BFloat16
        self.out_is_bf16 = out_dtype is BFloat16
        self.scale_is_bf16 = scale_dtype is BFloat16
        self.has_pre = bool(has_pre)
        self.has_post = bool(has_post)
        self.warps_per_cta = int(warps_per_cta)

    @cute.jit
    def __call__(
        self,
        inp: Int64,
        out: Int64,
        pre_scale: Int64,
        post_scale: Int64,
        num_chunks: Int32,
        chunks_per_row: Int32,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        grid_x = (num_chunks + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            inp, out, pre_scale, post_scale, num_chunks, chunks_per_row, scale
        ).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        inp: Int64,
        out: Int64,
        pre_scale: Int64,
        post_scale: Int64,
        num_chunks: Int32,
        chunks_per_row: Int32,
        scale: Float32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        chunk = Int32(cta_x) * Int32(self.warps_per_cta) + warp
        if chunk < num_chunks:
            base_bytes = (Int64(chunk) * Int64(128) + Int64(lane * 4)) * Int64(2)
            col_bytes = Int64((chunk % chunks_per_row) * 128 + lane * 4) * Int64(2)
            v0, v1, v2, v3 = _load4_f32(inp + base_bytes, self.in_is_bf16)
            if cutlass.const_expr(self.has_pre):
                s0, s1, s2, s3 = _load4_f32(pre_scale + col_bytes, self.scale_is_bf16)
                v0 = v0 * s0
                v1 = v1 * s1
                v2 = v2 * s2
                v3 = v3 * s3

            b0, b1, b2, b3 = _wht128_body(v0, v1, v2, v3, lane)
            factor = Float32(_INV_SQRT_128) * scale
            b0 = b0 * factor
            b1 = b1 * factor
            b2 = b2 * factor
            b3 = b3 * factor
            if cutlass.const_expr(self.has_post):
                p0, p1, p2, p3 = _load4_f32(post_scale + col_bytes, self.scale_is_bf16)
                b0 = b0 * p0
                b1 = b1 * p1
                b2 = b2 * p2
                b3 = b3 * p3

            _store4_f32(out + base_bytes, b0, b1, b2, b3, self.out_is_bf16)


@program_cache(scope="process")
def _compile_hadamard_128(
    in_dtype_name: str,
    out_dtype_name: str,
    scale_dtype_name: str,
    has_pre: bool,
    has_post: bool,
    device_index: int,
):
    dtype_map = {"float16": Float16, "bfloat16": BFloat16}
    in_dt = dtype_map[in_dtype_name]
    out_dt = dtype_map[out_dtype_name]
    sc_dt = dtype_map[scale_dtype_name]
    entry = Hadamard128Kernel(in_dt, out_dt, sc_dt, has_pre, has_post)
    cache_key = (
        in_dtype_name,
        out_dtype_name,
        scale_dtype_name,
        has_pre,
        has_post,
        device_index,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int32(1),
            Int32(1),
            Float32(1.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "lib.hadamard_128",
                2,
                (in_dtype_name, out_dtype_name, scale_dtype_name, has_pre, has_post),
            ),
        )


def had_r_128(
    inp: torch.Tensor,
    out: torch.Tensor,
    pre_scale: torch.Tensor | None = None,
    post_scale: torch.Tensor | None = None,
    scale: float = 1.0,
) -> None:
    """Apply orthonormal 128-point Walsh-Hadamard transform with optional pre/post scale vectors."""
    if inp.ndim < 1 or inp.shape[-1] % 128 != 0:
        raise ValueError(
            f"had_r_128 requires last dim divisible by 128, got {tuple(inp.shape)}"
        )
    if not inp.is_contiguous() or not out.is_contiguous():
        raise ValueError("had_r_128 requires contiguous input and output tensors")
    if inp.numel() == 0:
        return
    in_name = "float16" if inp.dtype == torch.float16 else "bfloat16"
    out_name = "float16" if out.dtype == torch.float16 else "bfloat16"
    ref_scale = (
        pre_scale
        if pre_scale is not None
        else (post_scale if post_scale is not None else inp)
    )
    sc_name = "float16" if ref_scale.dtype == torch.float16 else "bfloat16"
    compiled = _compile_hadamard_128(
        in_name,
        out_name,
        sc_name,
        pre_scale is not None,
        post_scale is not None,
        inp.device.index,
    )
    num_chunks = inp.numel() // 128
    chunks_per_row = inp.shape[-1] // 128
    pre_addr = Int64((pre_scale if pre_scale is not None else ref_scale).data_ptr())
    post_addr = Int64((post_scale if post_scale is not None else ref_scale).data_ptr())
    run_compiled(
        compiled,
        (
            Int64(inp.data_ptr()),
            Int64(out.data_ptr()),
            pre_addr,
            post_addr,
            Int32(num_chunks),
            Int32(chunks_per_row),
            Float32(float(scale)),
            current_cuda_stream(),
        ),
    )


had_r_128._supports_mixed_dtype = True


class Hadamard128ExpertPreKernel:
    """Vectorized gather token row, multiply by per-expert suh[e], apply H128 -> FP16 [T*top_k, K]."""

    def __init__(self, in_dtype, top_k: int, warps_per_cta: int = 4):
        self.in_dtype = in_dtype
        self.in_is_bf16 = in_dtype is BFloat16
        self.top_k = int(top_k)
        self.warps_per_cta = int(warps_per_cta)

    @cute.jit
    def __call__(
        self,
        inp: Int64,
        out: Int64,
        suh: Int64,
        topk_ids: cute.Pointer,
        num_tokens: Int32,
        chunks_per_row: Int32,
        stream: cuda.CUstream,
    ):
        total_chunks = num_tokens * Int32(self.top_k) * chunks_per_row
        grid_x = (total_chunks + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(inp, out, suh, topk_ids, total_chunks, chunks_per_row).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        inp: Int64,
        out: Int64,
        suh: Int64,
        topk_ids: cute.Pointer,
        total_chunks: Int32,
        chunks_per_row: Int32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        chunk = Int32(cta_x) * Int32(self.warps_per_cta) + warp
        if chunk < total_chunks:
            flat_row = chunk // chunks_per_row
            chunk_in_row = chunk - flat_row * chunks_per_row
            tok = flat_row // Int32(self.top_k)
            expert = Int32(topk_ids[flat_row])
            width_bytes = Int64(chunks_per_row) * Int64(256)
            col_bytes = Int64(chunk_in_row * 128 + lane * 4) * Int64(2)
            out_addr = out + Int64(flat_row) * width_bytes + col_bytes
            if expert < Int32(0):
                st_global_v2_u32(out_addr, Uint32(0), Uint32(0))
            else:
                v0, v1, v2, v3 = _load4_f32(
                    inp + Int64(tok) * width_bytes + col_bytes, self.in_is_bf16
                )
                s0, s1, s2, s3 = _load4_f32(
                    suh + Int64(expert) * width_bytes + col_bytes, False
                )
                b0, b1, b2, b3 = _wht128_body(v0 * s0, v1 * s1, v2 * s2, v3 * s3, lane)
                f = Float32(_INV_SQRT_128)
                _store4_f32(out_addr, b0 * f, b1 * f, b2 * f, b3 * f, False)


class Hadamard128ExpertClampedRelu2BridgeKernel:
    """Vectorized fused post-W1 H128 * w1_svh -> clamped_relu2(scale) -> * w2_suh -> pre-W2 H128."""

    def __init__(self, warps_per_cta: int = 4):
        self.warps_per_cta = int(warps_per_cta)

    @cute.jit
    def __call__(
        self,
        inp: Int64,
        out: Int64,
        w1_svh: Int64,
        w2_suh: Int64,
        topk_ids: cute.Pointer,
        num_flat_rows: Int32,
        chunks_per_row: Int32,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
        stream: cuda.CUstream,
    ):
        total_chunks = num_flat_rows * chunks_per_row
        grid_x = (total_chunks + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            inp,
            out,
            w1_svh,
            w2_suh,
            topk_ids,
            total_chunks,
            chunks_per_row,
            clamp_scale,
            inv_clamp_scale,
        ).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        inp: Int64,
        out: Int64,
        w1_svh: Int64,
        w2_suh: Int64,
        topk_ids: cute.Pointer,
        total_chunks: Int32,
        chunks_per_row: Int32,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        chunk = Int32(cta_x) * Int32(self.warps_per_cta) + warp
        if chunk < total_chunks:
            flat_row = chunk // chunks_per_row
            chunk_in_row = chunk - flat_row * chunks_per_row
            expert = Int32(topk_ids[flat_row])
            width_bytes = Int64(chunks_per_row) * Int64(256)
            col_bytes = Int64(chunk_in_row * 128 + lane * 4) * Int64(2)
            base_bytes = Int64(flat_row) * width_bytes + col_bytes
            if expert < Int32(0):
                st_global_v2_u32(out + base_bytes, Uint32(0), Uint32(0))
            else:
                v0, v1, v2, v3 = _load4_f32(inp + base_bytes, False)
                b0, b1, b2, b3 = _wht128_body(v0, v1, v2, v3, lane)
                f = Float32(_INV_SQRT_128)
                s_bytes = Int64(expert) * width_bytes + col_bytes
                sv0, sv1, sv2, sv3 = _load4_f32(w1_svh + s_bytes, False)
                x0, x1, x2, x3 = b0 * f * sv0, b1 * f * sv1, b2 * f * sv2, b3 * f * sv3
                c0 = clamp_scale * cute.math.tanh(x0 * inv_clamp_scale, fastmath=False)
                c1 = clamp_scale * cute.math.tanh(x1 * inv_clamp_scale, fastmath=False)
                c2 = clamp_scale * cute.math.tanh(x2 * inv_clamp_scale, fastmath=False)
                c3 = clamp_scale * cute.math.tanh(x3 * inv_clamp_scale, fastmath=False)
                r0 = c0 * c0 if c0 > Float32(0.0) else Float32(0.0)
                r1 = c1 * c1 if c1 > Float32(0.0) else Float32(0.0)
                r2 = c2 * c2 if c2 > Float32(0.0) else Float32(0.0)
                r3 = c3 * c3 if c3 > Float32(0.0) else Float32(0.0)
                su0, su1, su2, su3 = _load4_f32(w2_suh + s_bytes, False)
                u0 = Float32(BFloat16(r0)) * su0
                u1 = Float32(BFloat16(r1)) * su1
                u2 = Float32(BFloat16(r2)) * su2
                u3 = Float32(BFloat16(r3)) * su3
                e0, e1, e2, e3 = _wht128_body(u0, u1, u2, u3, lane)
                _store4_f32(out + base_bytes, e0 * f, e1 * f, e2 * f, e3 * f, False)


class Hadamard128ExpertPostReduceKernel:
    """Vectorized fused post-W2 H128 * w2_svh[e] * topk_weights[t, k], summed over k -> BF16/FP16 [T, K]."""

    def __init__(self, out_dtype, top_k: int, warps_per_cta: int = 4):
        self.out_dtype = out_dtype
        self.out_is_bf16 = out_dtype is BFloat16
        self.top_k = int(top_k)
        self.warps_per_cta = int(warps_per_cta)

    @cute.jit
    def __call__(
        self,
        inp: Int64,
        out: Int64,
        w2_svh: Int64,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        num_tokens: Int32,
        chunks_per_row: Int32,
        stream: cuda.CUstream,
    ):
        total_chunks = num_tokens * chunks_per_row
        grid_x = (total_chunks + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            inp, out, w2_svh, topk_ids, topk_weights, total_chunks, chunks_per_row
        ).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        inp: Int64,
        out: Int64,
        w2_svh: Int64,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        total_chunks: Int32,
        chunks_per_row: Int32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        chunk = Int32(cta_x) * Int32(self.warps_per_cta) + warp
        if chunk < total_chunks:
            tok = chunk // chunks_per_row
            chunk_in_row = chunk - tok * chunks_per_row
            width_bytes = Int64(chunks_per_row) * Int64(256)
            col_bytes = Int64(chunk_in_row * 128 + lane * 4) * Int64(2)
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            f = Float32(_INV_SQRT_128)
            for k in cutlass.range_constexpr(self.top_k):
                flat_row = tok * Int32(self.top_k) + Int32(k)
                expert = Int32(topk_ids[flat_row])
                if expert >= Int32(0):
                    w_val = Float32(topk_weights[flat_row]) * f
                    v0, v1, v2, v3 = _load4_f32(
                        inp + Int64(flat_row) * width_bytes + col_bytes, False
                    )
                    b0, b1, b2, b3 = _wht128_body(v0, v1, v2, v3, lane)
                    s0, s1, s2, s3 = _load4_f32(
                        w2_svh + Int64(expert) * width_bytes + col_bytes, False
                    )
                    acc0 = acc0 + b0 * s0 * w_val
                    acc1 = acc1 + b1 * s1 * w_val
                    acc2 = acc2 + b2 * s2 * w_val
                    acc3 = acc3 + b3 * s3 * w_val
            _store4_f32(
                out + Int64(tok) * width_bytes + col_bytes,
                acc0,
                acc1,
                acc2,
                acc3,
                self.out_is_bf16,
            )


@_memoize_hadamard
def _compile_expert_pre(in_dtype_name: str, top_k: int, device_index: int):
    in_dt = Float16 if in_dtype_name == "float16" else BFloat16
    entry = Hadamard128ExpertPreKernel(in_dt, top_k)
    cache_key = ("expert_pre", in_dtype_name, top_k, device_index)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "lib.hadamard_128_expert_pre", 2, (in_dtype_name, top_k)
            ),
        )


@_memoize_hadamard
def _compile_expert_bridge(device_index: int):
    entry = Hadamard128ExpertClampedRelu2BridgeKernel()
    cache_key = ("expert_bridge", device_index)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            Float32(16.0),
            Float32(1.0 / 16.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "lib.hadamard_128_expert_bridge", 2, ()
            ),
        )


@_memoize_hadamard
def _compile_expert_post_reduce(out_dtype_name: str, top_k: int, device_index: int):
    out_dt = Float16 if out_dtype_name == "float16" else BFloat16
    entry = Hadamard128ExpertPostReduceKernel(out_dt, top_k)
    cache_key = ("expert_post_reduce", out_dtype_name, top_k, device_index)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "lib.hadamard_128_expert_post_reduce", 2, (out_dtype_name, top_k)
            ),
        )


def had_r_128_expert_pre(
    inp: torch.Tensor,
    out: torch.Tensor,
    suh: torch.Tensor,
    topk_ids: torch.Tensor,
) -> None:
    top_k = int(topk_ids.shape[1])
    in_name = "float16" if inp.dtype == torch.float16 else "bfloat16"
    compiled = _compile_expert_pre(in_name, top_k, inp.device.index)
    run_compiled(
        compiled,
        (
            Int64(inp.data_ptr()),
            Int64(out.data_ptr()),
            Int64(suh.data_ptr()),
            make_ptr(
                Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32(inp.shape[0]),
            Int32(inp.shape[1] // 128),
            current_cuda_stream(),
        ),
    )


def had_r_128_expert_clamped_relu2_bridge(
    inp: torch.Tensor,
    out: torch.Tensor,
    w1_svh: torch.Tensor,
    w2_suh: torch.Tensor,
    topk_ids: torch.Tensor,
    clamp_scale: float = 16.0,
) -> None:
    compiled = _compile_expert_bridge(inp.device.index)
    cs = float(clamp_scale)
    run_compiled(
        compiled,
        (
            Int64(inp.data_ptr()),
            Int64(out.data_ptr()),
            Int64(w1_svh.data_ptr()),
            Int64(w2_suh.data_ptr()),
            make_ptr(
                Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32(inp.shape[0]),
            Int32(inp.shape[1] // 128),
            Float32(cs),
            Float32(1.0 / cs),
            current_cuda_stream(),
        ),
    )


def had_r_128_expert_post_reduce(
    inp: torch.Tensor,
    out: torch.Tensor,
    w2_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> None:
    top_k = int(topk_ids.shape[1])
    out_name = "float16" if out.dtype == torch.float16 else "bfloat16"
    compiled = _compile_expert_post_reduce(out_name, top_k, inp.device.index)
    run_compiled(
        compiled,
        (
            Int64(inp.data_ptr()),
            Int64(out.data_ptr()),
            Int64(w2_svh.data_ptr()),
            make_ptr(
                Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Float32,
                topk_weights.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            Int32(out.shape[0]),
            Int32(out.shape[1] // 128),
            current_cuda_stream(),
        ),
    )

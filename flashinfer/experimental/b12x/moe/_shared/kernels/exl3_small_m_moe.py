"""2-kernel Ampere/Ada small-M (T <= 8) fused EXL3 MUL1 MoE pipeline for Mistral 5.

Replaces the 6-kernel routed MoE pipeline (pack_routes + had_pre + W1 W4A16 +
clamped_relu2_bridge + W2 W4A16 + had_post_reduce) with TWO fused kernels:

1. ``EXL3MoESmallMW1BridgeKernel``:
   - Grid: ``(I // 128, T * top_k, 1)`` — ZERO route packing, ZERO M=16 padding!
   - Parallel upfront ``had_pre`` (all warps compute ``hidden[tok] * w1_suh[e] -> H128``
     into ``smem_x`` with vectorized 64-bit loads and a single ``sync_threads()``).
   - 3-stage 16-byte coalesced ``cp.async.cg.shared.global`` over 8 N-tiles (128 cols).
   - Native ``m16n8k16`` FP16 Tensor Core accumulation.
   - Fuses post-W1 ``H128 * w1_svh[e] -> clamped_relu2(scale) (BF16 rounded) -> * w2_suh[e] -> pre-W2 H128``
     directly into ``w2_in[flat_row, :]`` (FP16).

2. ``EXL3MoESmallMW2ReduceKernel``:
   - Grid: ``(H // 128, T * top_k, split_k)`` — reads pre-rotated ``w2_in[flat_row, :]`` directly!
   - 3-stage 16-byte coalesced ``cp.async`` over 8 N-tiles (128 cols) with split-K parallelism.
   - Because H128 is linear, each ``(route, sk)`` CTA fuses post-W2
     ``H128 * w2_svh[e] * topk_weights[flat_row]`` -> stores FP32 partial into L2.
   - Deterministic ``atom.acq_rel.gpu.global.add`` last-CTA across ``top_k * split_k`` sums all
     partials in L2, auto-resets counter to 0, and writes final BF16/FP16 ``output``.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.hadamard import _load4_f32
from b12x._lib.intrinsics.atomics import (
    atom_add_acq_rel_gpu_u32,
    ld_shared_f32,
    ld_shared_u32,
    st_shared_f32,
    st_shared_u32,
)
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    ld_global_nc_u32,
    ld_global_v4_f32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_f32,
)
from b12x._lib.intrinsics.mma import f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2, pack_f32x2_to_half2
from b12x._lib.intrinsics.trellis import (
    packed_dequant_mul1_stream_to_half2x4,
    packed_dequant_mul1_to_half2x4,
    trellis_align_stream_u32x2,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.trellis_ring import (
    trellis256_half_lane_geom_bits,
    trellis256_half_lane_geom_pair,
    trellis256_lane_geom_bits,
)
from b12x.moe._shared.trellis_codebooks import (
    is_half_bit_trellis,
    normalize_trellis_bits,
    trellis_half_bits,
)

_INV_SQRT_128 = 1.0 / math.sqrt(128.0)
_NUM_STAGES = 2


def get_moe_small_m_counters(
    device: torch.device, scratch: torch.Tensor, min_slots: int
) -> torch.Tensor:
    """Return a zero-initialized uint32 counter buffer via ``b12x._lib.device_constants``."""
    from b12x._lib.device_constants import get_device_constant

    needed = max(1024, int(min_slots))
    bucket = 1 << (needed - 1).bit_length()
    key = ("moe.exl3_small_m_counters", int(scratch.data_ptr()), bucket)
    return get_device_constant(
        key,
        device,
        lambda dev, alloc: alloc((bucket,), dtype=torch.uint32, device=dev).zero_(),
    )


def choose_moe_small_m_schedule(
    tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    sms: int,
) -> tuple[int, int, int]:
    """Return ``(w1_warps_k, w2_warps_k, w2_split_k)`` tuned for GA102/Ada."""
    del hidden_size, top_k, sms
    k_tiles = intermediate_size // 16
    w1_warps_k = 4
    w2_warps_k = 4
    if int(tokens) <= 4 and k_tiles % 4 == 0 and (k_tiles // 4) >= 16:
        w2_split_k = 4
    elif k_tiles % 2 == 0 and (k_tiles // 2) >= 16:
        w2_split_k = 2
    else:
        w2_split_k = 1
    return w1_warps_k, w2_warps_k, w2_split_k


@cute.jit
def _funnel256(a: Uint32, b: Uint32, s2: Int32) -> Uint32:
    merged = (Int64(a) << Int64(32)) | Int64(b)
    return Uint32(merged >> Int64(s2))


@cute.jit
def _wht128_warp(v0: Float32, v1: Float32, v2: Float32, v3: Float32, lane: Int32):
    a0, a1, a2, a3 = v0 + v1, v0 - v1, v2 + v3, v2 - v3
    b0, b1, b2, b3 = a0 + a2, a1 + a3, a0 - a2, a1 - a3
    for mask in (1, 2, 4, 8, 16):
        sign = Float32(-1.0) if (lane & Int32(mask)) != Int32(0) else Float32(1.0)
        p0 = cute.arch.shuffle_sync_bfly(b0, offset=mask)
        p1 = cute.arch.shuffle_sync_bfly(b1, offset=mask)
        p2 = cute.arch.shuffle_sync_bfly(b2, offset=mask)
        p3 = cute.arch.shuffle_sync_bfly(b3, offset=mask)
        b0 = p0 + sign * b0
        b1 = p1 + sign * b1
        b2 = p2 + sign * b2
        b3 = p3 + sign * b3
    inv = Float32(_INV_SQRT_128)
    return b0 * inv, b1 * inv, b2 * inv, b3 * inv


class EXL3MoESmallMW1BridgeKernel:
    """Fused pre-W1 H128 + W1 EXL3 MUL1 GEMV + post-W1 H128 * w1_svh -> clamped_relu2 -> * w2_suh -> pre-W2 H128."""

    def __init__(
        self,
        *,
        size_k: int,
        size_n: int,
        top_k: int,
        bits: int | float,
        in_is_bf16: bool = True,
        warps_k: int = 4,
    ):
        assert size_k % 128 == 0 and size_n % 128 == 0
        assert warps_k in (2, 4, 8)
        self.size_k = int(size_k)
        self.size_n = int(size_n)
        self.top_k = int(top_k)
        self.bits = normalize_trellis_bits(bits)
        self.half_bits = trellis_half_bits(self.bits)
        self.is_half_bit = is_half_bit_trellis(self.bits)
        self.tile_u32 = 4 * self.half_bits
        self.block8_u32 = 8 * self.tile_u32
        self.block8_v4 = self.block8_u32 // 4
        self.in_is_bf16 = bool(in_is_bf16)
        self.warps_k = int(warps_k)
        self.k128_chunks = self.size_k // 128
        self.k_tiles = self.size_k // 16
        self.n_tiles = self.size_n // 16
        self.n_blocks = self.size_n // 128
        self.w_pool_u32 = self.warps_k * _NUM_STAGES * self.block8_u32
        self.red_pool_u32 = self.warps_k * 128
        self.union_pool_u32 = max(self.w_pool_u32, self.red_pool_u32)
        self.smem_x_u32 = self.size_k // 2  # entire rotated FP16 vector [K]

    @cute.jit
    def __call__(
        self,
        hidden_ptr: Int64,  # [T, K] bf16 or fp16
        w1_suh_ptr: Int64,  # [E, K] fp16
        w1_trellis_ptr: Int64,  # [E, K//16, N//16, tile_u32] uint32
        w1_svh_ptr: Int64,  # [E, N] fp16
        w2_suh_ptr: Int64,  # [E, N] fp16
        topk_ids: cute.Pointer,  # [T * top_k] int32
        out_ptr: Int64,  # [T * top_k, N] fp16 (w2_in)
        num_flat_rows: Int32,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hidden_ptr,
            w1_suh_ptr,
            w1_trellis_ptr,
            w1_svh_ptr,
            w2_suh_ptr,
            topk_ids,
            out_ptr,
            clamp_scale,
            inv_clamp_scale,
        ).launch(
            grid=(num_flat_rows, self.n_blocks, 1),
            block=(self.warps_k * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_cp_async_8tiles(
        self,
        smem_stage_u32: Int32,
        gmem_row_base: Int64,
        lane: Int32,
    ):
        iters = (self.block8_v4 + 31) // 32
        for i in cutlass.range_constexpr(iters):
            v_idx = Int32(i * 32) + lane
            if cutlass.const_expr((i + 1) * 32 <= self.block8_v4):
                off = v_idx * Int32(16)
                cp_async4_shared_global(
                    smem_stage_u32 + off, gmem_row_base + Int64(off)
                )
            else:
                if v_idx < Int32(self.block8_v4):
                    off = v_idx * Int32(16)
                    cp_async4_shared_global(
                        smem_stage_u32 + off, gmem_row_base + Int64(off)
                    )

    @cute.kernel
    def kernel(
        self,
        hidden_ptr: Int64,
        w1_suh_ptr: Int64,
        w1_trellis_ptr: Int64,
        w1_svh_ptr: Int64,
        w2_suh_ptr: Int64,
        topk_ids: cute.Pointer,
        out_ptr: Int64,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
    ):
        flat_row, n_block, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        n_block = Int32(n_block)
        flat_row = Int32(flat_row)
        tid = Int32(tid)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        t4 = lane & Int32(3)

        expert = Int32(topk_ids[flat_row])
        col_base = n_block * Int32(128) + lane * Int32(4)
        out_addr = out_ptr + (
            Int64(flat_row) * Int64(self.size_n) + Int64(col_base)
        ) * Int64(2)

        if expert < Int32(0):
            if warp == Int32(0):
                st_global_v2_u32(out_addr, Uint32(0), Uint32(0))
        else:
            tok = flat_row // Int32(self.top_k)

            smem = cutlass.memory.SmemAllocator()
            smem_union = smem.allocate_tensor(
                Uint32, cute.make_layout((self.union_pool_u32,)), byte_alignment=16
            )
            smem_x = smem.allocate_tensor(
                Uint32, cute.make_layout((self.smem_x_u32,)), byte_alignment=16
            )
            smem_union_base = shared_ptr_to_u32(smem_union.iterator)
            smem_x_base = shared_ptr_to_u32(smem_x.iterator)
            stage_w_stride_bytes = Int32(self.block8_u32 * 4)
            warp_w_stride_bytes = Int32(_NUM_STAGES * self.block8_u32 * 4)
            my_w_base = smem_union_base + warp * warp_w_stride_bytes

            k_tile_stride_bytes = Int64(self.n_tiles) * Int64(self.tile_u32) * Int64(4)
            expert_stride_bytes = Int64(self.k_tiles) * k_tile_stride_bytes
            exp_trellis_base = (
                w1_trellis_ptr
                + Int64(expert) * expert_stride_bytes
                + Int64(n_block * Int32(8)) * Int64(self.tile_u32) * Int64(4)
            )

            # Kick off first weight cp.async stage BEFORE upfront had_pre so DRAM fetch overlaps H128!
            kt0 = warp
            if kt0 < Int32(self.k_tiles):
                self._issue_cp_async_8tiles(
                    my_w_base,
                    exp_trellis_base + Int64(kt0) * k_tile_stride_bytes,
                    lane,
                )
            cute.arch.cp_async_commit_group()

            # Parallel upfront had_pre across all warps_k warps into smem_x[size_k] (1 sync_threads total!)
            hidden_row_addr = hidden_ptr + Int64(tok) * Int64(self.size_k) * Int64(2)
            suh_row_addr = w1_suh_ptr + Int64(expert) * Int64(self.size_k) * Int64(2)
            c = warp
            while c < Int32(self.k128_chunks):
                k_col = c * Int32(128) + lane * Int32(4)
                x0, x1, x2, x3 = _load4_f32(
                    hidden_row_addr + Int64(k_col) * Int64(2), self.in_is_bf16
                )
                s0, s1, s2_h, s3 = _load4_f32(
                    suh_row_addr + Int64(k_col) * Int64(2), False
                )
                h0, h1, h2, h3 = _wht128_warp(
                    x0 * s0, x1 * s1, x2 * s2_h, x3 * s3, lane
                )
                sx = smem_x_base + k_col * Int32(2)
                st_shared_u32(sx, pack_f32x2_to_half2(h0, h1))
                st_shared_u32(sx + Int32(4), pack_f32x2_to_half2(h2, h3))
                c = c + Int32(self.warps_k)
            cute.arch.sync_threads()

            if cutlass.const_expr(self.is_half_bit and self.half_bits in (3, 5)):
                ia, ib, s2 = trellis256_half_lane_geom_pair(lane, self.half_bits)
                early_shift = s2 + Int32(2 * self.half_bits)
            elif cutlass.const_expr(self.is_half_bit):
                ib0, ib1, sb = trellis256_half_lane_geom_bits(lane, 0, self.half_bits)
                ia0, ia1, sa = trellis256_half_lane_geom_bits(lane, 4, self.half_bits)
            elif cutlass.const_expr(self.bits <= 4):
                ia, ib, s2, _ = trellis256_lane_geom_bits(lane, 0, 8, int(self.bits))
            elif cutlass.const_expr(self.bits == 5):
                ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, 5)
                ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, 5)
            else:
                i0, i2, s2, delta = trellis256_lane_geom_bits(lane, 0, 8, 6)
                i1 = i0 + Int32(1)
                i1 = i1 - Int32(self.tile_u32) * (i1 >= Int32(self.tile_u32)).to(Int32)

            acc = cute.make_rmem_tensor((8, 4), Float32)
            for jj in cutlass.range_constexpr(8):
                acc[jj, 0] = Float32(0.0)
                acc[jj, 1] = Float32(0.0)
                acc[jj, 2] = Float32(0.0)
                acc[jj, 3] = Float32(0.0)

            x_valid = gid == Int32(0)
            x_t4_off = t4 * Int32(4)

            # Barrier-free 2-stage pipelined K-loop
            stage = Int32(0)
            kt = warp
            while kt < Int32(self.k_tiles):
                next_stage = stage ^ Int32(1)
                kt_next = kt + Int32(self.warps_k)
                if kt_next < Int32(self.k_tiles):
                    self._issue_cp_async_8tiles(
                        my_w_base + next_stage * stage_w_stride_bytes,
                        exp_trellis_base + Int64(kt_next) * k_tile_stride_bytes,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)

                a0 = Uint32(0)
                a1 = Uint32(0)
                if x_valid:
                    xs = smem_x_base + kt * Int32(32) + x_t4_off
                    a0 = ld_shared_u32(xs)
                    a1 = ld_shared_u32(xs + Int32(16))

                cur_smem_w = my_w_base + stage * stage_w_stride_bytes
                for jj in cutlass.range_constexpr(8):
                    t_s_base = cur_smem_w + Int32(jj * self.tile_u32 * 4)
                    if cutlass.const_expr(
                        self.is_half_bit and self.half_bits in (3, 5)
                    ):
                        va = ld_shared_u32(t_s_base + ia * Int32(4))
                        vb = ld_shared_u32(t_s_base + ib * Int32(4))
                        wa = _funnel256(va, vb, s2)
                        wb = _funnel256(va, vb, early_shift)
                        o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.is_half_bit):
                        vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, sb)
                        wa = _funnel256(va0, va1, sa)
                        o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.bits <= 4):
                        va = ld_shared_u32(t_s_base + ia * Int32(4))
                        vb = ld_shared_u32(t_s_base + ib * Int32(4))
                        wa = _funnel256(va, vb, s2)
                        wb = _funnel256(va, vb, s2 + Int32(4 * int(self.bits)))
                        o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.bits == 5):
                        vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, sb)
                        wa = _funnel256(va0, va1, sa)
                        o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(wa, wb, 5)
                    else:
                        z0 = ld_shared_u32(t_s_base + i0 * Int32(4))
                        z1 = ld_shared_u32(t_s_base + i1 * Int32(4))
                        z2 = ld_shared_u32(t_s_base + i2 * Int32(4))
                        wa, wb = trellis_align_stream_u32x2(z0, z1, z2, s2, delta)
                        o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(
                            wa, wb, 6
                        )

                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj, 0],
                        acc[jj, 1],
                        acc[jj, 2],
                        acc[jj, 3],
                        o0,
                        o2,
                        o1,
                        o3,
                        a0,
                        a1,
                    )
                    acc[jj, 0] = d0
                    acc[jj, 1] = d1
                    acc[jj, 2] = d2
                    acc[jj, 3] = d3

                stage = next_stage
                kt = kt_next

            cute.arch.sync_threads()

            if t4 == Int32(0):
                red_my_base = smem_union_base + warp * Int32(128 * 4)
                for jj in cutlass.range_constexpr(8):
                    st_shared_f32(
                        red_my_base + (Int32(jj * 16) + gid) * Int32(4), acc[jj, 0]
                    )
                    st_shared_f32(
                        red_my_base + (Int32(jj * 16 + 8) + gid) * Int32(4), acc[jj, 2]
                    )
            cute.arch.sync_threads()

            if warp == Int32(0):
                c0 = lane * Int32(4)
                v0 = Float32(0.0)
                v1 = Float32(0.0)
                v2 = Float32(0.0)
                v3 = Float32(0.0)
                for w in cutlass.range_constexpr(self.warps_k):
                    rbase = smem_union_base + Int32(w * 128 * 4) + c0 * Int32(4)
                    v0 = v0 + ld_shared_f32(rbase + Int32(0))
                    v1 = v1 + ld_shared_f32(rbase + Int32(4))
                    v2 = v2 + ld_shared_f32(rbase + Int32(8))
                    v3 = v3 + ld_shared_f32(rbase + Int32(12))

                b0, b1, b2, b3 = _wht128_warp(v0, v1, v2, v3, lane)
                s_off = (Int64(expert) * Int64(self.size_n) + Int64(col_base)) * Int64(
                    2
                )
                sv0, sv1, sv2, sv3 = _load4_f32(w1_svh_ptr + s_off, False)
                su0, su1, su2, su3 = _load4_f32(w2_suh_ptr + s_off, False)

                x0 = b0 * sv0
                x1 = b1 * sv1
                x2 = b2 * sv2
                x3 = b3 * sv3
                c_0 = clamp_scale * cute.math.tanh(x0 * inv_clamp_scale, fastmath=False)
                c_1 = clamp_scale * cute.math.tanh(x1 * inv_clamp_scale, fastmath=False)
                c_2 = clamp_scale * cute.math.tanh(x2 * inv_clamp_scale, fastmath=False)
                c_3 = clamp_scale * cute.math.tanh(x3 * inv_clamp_scale, fastmath=False)
                r0 = c_0 * c_0 if c_0 > Float32(0.0) else Float32(0.0)
                r1 = c_1 * c_1 if c_1 > Float32(0.0) else Float32(0.0)
                r2 = c_2 * c_2 if c_2 > Float32(0.0) else Float32(0.0)
                r3 = c_3 * c_3 if c_3 > Float32(0.0) else Float32(0.0)

                u0 = Float32(BFloat16(r0)) * su0
                u1 = Float32(BFloat16(r1)) * su1
                u2 = Float32(BFloat16(r2)) * su2
                u3 = Float32(BFloat16(r3)) * su3

                e0, e1, e2, e3 = _wht128_warp(u0, u1, u2, u3, lane)
                st_global_v2_u32(
                    out_addr, pack_f32x2_to_half2(e0, e1), pack_f32x2_to_half2(e2, e3)
                )


class EXL3MoESmallMW2ReduceKernel:
    """Fused W2 EXL3 MUL1 GEMV (pre-rotated input) + split-K + post-W2 H128 * w2_svh * topk_weight + deterministic reduce."""

    def __init__(
        self,
        *,
        size_k: int,
        size_n: int,
        top_k: int,
        bits: int | float,
        out_is_bf16: bool = True,
        warps_k: int = 4,
        split_k: int = 1,
    ):
        assert size_k % 16 == 0 and size_n % 128 == 0
        assert warps_k in (2, 4, 8)
        assert (size_k // 16) % split_k == 0
        self.size_k = int(size_k)
        self.size_n = int(size_n)
        self.top_k = int(top_k)
        self.bits = normalize_trellis_bits(bits)
        self.half_bits = trellis_half_bits(self.bits)
        self.is_half_bit = is_half_bit_trellis(self.bits)
        self.tile_u32 = 4 * self.half_bits
        self.block8_u32 = 8 * self.tile_u32
        self.block8_v4 = self.block8_u32 // 4
        self.out_is_bf16 = bool(out_is_bf16)
        self.warps_k = int(warps_k)
        self.split_k = int(split_k)
        self.total_partials = self.top_k * self.split_k
        self.k_tiles = self.size_k // 16
        self.k_tiles_per_split = self.k_tiles // self.split_k
        self.n_tiles = self.size_n // 16
        self.n_blocks = self.size_n // 128
        self.w_pool_u32 = self.warps_k * _NUM_STAGES * self.block8_u32
        self.red_pool_u32 = self.warps_k * 128
        self.union_pool_u32 = max(self.w_pool_u32, self.red_pool_u32)

    @cute.jit
    def __call__(
        self,
        w2_in_ptr: Int64,  # [T * top_k, K] fp16 (already H128 rotated!)
        w2_trellis_ptr: Int64,  # [E, K//16, N//16, tile_u32] uint32
        w2_svh_ptr: Int64,  # [E, N] fp16
        topk_ids: cute.Pointer,  # [T * top_k] int32
        topk_weights: cute.Pointer,  # [T * top_k] float32
        out_ptr: Int64,  # [T, N] bf16 or fp16
        partials_ptr: Int64,  # [T * top_k * split_k, N] float32 (in c_tmp!)
        counters_ptr: Int64,  # [T * n_blocks] uint32 (zero-init, auto-reset)
        num_flat_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w2_in_ptr,
            w2_trellis_ptr,
            w2_svh_ptr,
            topk_ids,
            topk_weights,
            out_ptr,
            partials_ptr,
            counters_ptr,
        ).launch(
            grid=(num_flat_rows, self.n_blocks, self.split_k),
            block=(self.warps_k * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_cp_async_8tiles(
        self,
        smem_stage_u32: Int32,
        gmem_row_base: Int64,
        lane: Int32,
    ):
        iters = (self.block8_v4 + 31) // 32
        for i in cutlass.range_constexpr(iters):
            v_idx = Int32(i * 32) + lane
            if cutlass.const_expr((i + 1) * 32 <= self.block8_v4):
                off = v_idx * Int32(16)
                cp_async4_shared_global(
                    smem_stage_u32 + off, gmem_row_base + Int64(off)
                )
            else:
                if v_idx < Int32(self.block8_v4):
                    off = v_idx * Int32(16)
                    cp_async4_shared_global(
                        smem_stage_u32 + off, gmem_row_base + Int64(off)
                    )

    @cute.kernel
    def kernel(
        self,
        w2_in_ptr: Int64,
        w2_trellis_ptr: Int64,
        w2_svh_ptr: Int64,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        out_ptr: Int64,
        partials_ptr: Int64,
        counters_ptr: Int64,
    ):
        flat_row, n_block, sk = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        n_block = Int32(n_block)
        flat_row = Int32(flat_row)
        sk = Int32(sk)
        tid = Int32(tid)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        t4 = lane & Int32(3)

        tok = flat_row // Int32(self.top_k)
        expert = Int32(topk_ids[flat_row])
        col_base = n_block * Int32(128) + lane * Int32(4)

        smem = cutlass.memory.SmemAllocator()
        smem_union = smem.allocate_tensor(
            Uint32, cute.make_layout((self.union_pool_u32,)), byte_alignment=16
        )
        smem_flag = smem.allocate_tensor(
            Int32, cute.make_layout((4,)), byte_alignment=16
        )

        part_row = flat_row * Int32(self.split_k) + sk
        part_my_addr = partials_ptr + (
            Int64(part_row) * Int64(self.size_n) + Int64(col_base)
        ) * Int64(4)

        if expert < Int32(0):
            if warp == Int32(0):
                st_global_v4_f32(
                    part_my_addr, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                )
        else:
            smem_union_base = shared_ptr_to_u32(smem_union.iterator)
            stage_w_stride_bytes = Int32(self.block8_u32 * 4)
            warp_w_stride_bytes = Int32(_NUM_STAGES * self.block8_u32 * 4)
            my_w_base = smem_union_base + warp * warp_w_stride_bytes

            if cutlass.const_expr(self.is_half_bit and self.half_bits in (3, 5)):
                ia, ib, s2 = trellis256_half_lane_geom_pair(lane, self.half_bits)
                early_shift = s2 + Int32(2 * self.half_bits)
            elif cutlass.const_expr(self.is_half_bit):
                ib0, ib1, sb = trellis256_half_lane_geom_bits(lane, 0, self.half_bits)
                ia0, ia1, sa = trellis256_half_lane_geom_bits(lane, 4, self.half_bits)
            elif cutlass.const_expr(self.bits <= 4):
                ia, ib, s2, _ = trellis256_lane_geom_bits(lane, 0, 8, int(self.bits))
            elif cutlass.const_expr(self.bits == 5):
                ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, 5)
                ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, 5)
            else:
                i0, i2, s2, delta = trellis256_lane_geom_bits(lane, 0, 8, 6)
                i1 = i0 + Int32(1)
                i1 = i1 - Int32(self.tile_u32) * (i1 >= Int32(self.tile_u32)).to(Int32)

            acc = cute.make_rmem_tensor((8, 4), Float32)
            for jj in cutlass.range_constexpr(8):
                acc[jj, 0] = Float32(0.0)
                acc[jj, 1] = Float32(0.0)
                acc[jj, 2] = Float32(0.0)
                acc[jj, 3] = Float32(0.0)

            k_tile_stride_bytes = Int64(self.n_tiles) * Int64(self.tile_u32) * Int64(4)
            expert_stride_bytes = Int64(self.k_tiles) * k_tile_stride_bytes
            exp_trellis_base = (
                w2_trellis_ptr
                + Int64(expert) * expert_stride_bytes
                + Int64(n_block * Int32(8)) * Int64(self.tile_u32) * Int64(4)
            )
            x_row_base = (
                w2_in_ptr
                + Int64(flat_row) * Int64(self.size_k) * Int64(2)
                + Int64(t4) * Int64(4)
            )
            x_valid = gid == Int32(0)

            kt_start = sk * Int32(self.k_tiles_per_split)
            kt_end = kt_start + Int32(self.k_tiles_per_split)

            kt0 = kt_start + warp
            if kt0 < kt_end:
                self._issue_cp_async_8tiles(
                    my_w_base,
                    exp_trellis_base + Int64(kt0) * k_tile_stride_bytes,
                    lane,
                )
            cute.arch.cp_async_commit_group()

            stage = Int32(0)
            kt = kt0
            while kt < kt_end:
                next_stage = stage ^ Int32(1)
                kt_next = kt + Int32(self.warps_k)
                if kt_next < kt_end:
                    self._issue_cp_async_8tiles(
                        my_w_base + next_stage * stage_w_stride_bytes,
                        exp_trellis_base + Int64(kt_next) * k_tile_stride_bytes,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)

                a0 = Uint32(0)
                a1 = Uint32(0)
                if x_valid:
                    xa = x_row_base + Int64(kt) * Int64(32)
                    a0 = ld_global_nc_u32(xa)
                    a1 = ld_global_nc_u32(xa + Int64(16))

                cur_smem_w = my_w_base + stage * stage_w_stride_bytes
                for jj in cutlass.range_constexpr(8):
                    t_s_base = cur_smem_w + Int32(jj * self.tile_u32 * 4)
                    if cutlass.const_expr(
                        self.is_half_bit and self.half_bits in (3, 5)
                    ):
                        va = ld_shared_u32(t_s_base + ia * Int32(4))
                        vb = ld_shared_u32(t_s_base + ib * Int32(4))
                        wa = _funnel256(va, vb, s2)
                        wb = _funnel256(va, vb, early_shift)
                        o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.is_half_bit):
                        vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, sb)
                        wa = _funnel256(va0, va1, sa)
                        o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.bits <= 4):
                        va = ld_shared_u32(t_s_base + ia * Int32(4))
                        vb = ld_shared_u32(t_s_base + ib * Int32(4))
                        wa = _funnel256(va, vb, s2)
                        wb = _funnel256(va, vb, s2 + Int32(4 * int(self.bits)))
                        o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.bits == 5):
                        vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, sb)
                        wa = _funnel256(va0, va1, sa)
                        o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(wa, wb, 5)
                    else:
                        z0 = ld_shared_u32(t_s_base + i0 * Int32(4))
                        z1 = ld_shared_u32(t_s_base + i1 * Int32(4))
                        z2 = ld_shared_u32(t_s_base + i2 * Int32(4))
                        wa, wb = trellis_align_stream_u32x2(z0, z1, z2, s2, delta)
                        o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(
                            wa, wb, 6
                        )

                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj, 0],
                        acc[jj, 1],
                        acc[jj, 2],
                        acc[jj, 3],
                        o0,
                        o2,
                        o1,
                        o3,
                        a0,
                        a1,
                    )
                    acc[jj, 0] = d0
                    acc[jj, 1] = d1
                    acc[jj, 2] = d2
                    acc[jj, 3] = d3

                stage = next_stage
                kt = kt_next

            cute.arch.sync_threads()

            if t4 == Int32(0):
                red_my_base = smem_union_base + warp * Int32(128 * 4)
                for jj in cutlass.range_constexpr(8):
                    st_shared_f32(
                        red_my_base + (Int32(jj * 16) + gid) * Int32(4), acc[jj, 0]
                    )
                    st_shared_f32(
                        red_my_base + (Int32(jj * 16 + 8) + gid) * Int32(4), acc[jj, 2]
                    )
            cute.arch.sync_threads()

            if warp == Int32(0):
                c0 = lane * Int32(4)
                v0 = Float32(0.0)
                v1 = Float32(0.0)
                v2 = Float32(0.0)
                v3 = Float32(0.0)
                for w in cutlass.range_constexpr(self.warps_k):
                    rbase = smem_union_base + Int32(w * 128 * 4) + c0 * Int32(4)
                    v0 = v0 + ld_shared_f32(rbase + Int32(0))
                    v1 = v1 + ld_shared_f32(rbase + Int32(4))
                    v2 = v2 + ld_shared_f32(rbase + Int32(8))
                    v3 = v3 + ld_shared_f32(rbase + Int32(12))
                b0, b1, b2, b3 = _wht128_warp(v0, v1, v2, v3, lane)
                w_val = Float32(topk_weights[flat_row])
                s_off = (Int64(expert) * Int64(self.size_n) + Int64(col_base)) * Int64(
                    2
                )
                sv0, sv1, sv2, sv3 = _load4_f32(w2_svh_ptr + s_off, False)
                st_global_v4_f32(
                    part_my_addr,
                    b0 * sv0 * w_val,
                    b1 * sv1 * w_val,
                    b2 * sv2 * w_val,
                    b3 * sv3 * w_val,
                )

        # Deterministic last-CTA reduction across top_k * split_k partials for (tok, n_block)
        cute.arch.sync_threads()
        if tid == Int32(0):
            cnt_idx = tok * Int32(self.n_blocks) + n_block
            cnt_addr = counters_ptr + Int64(cnt_idx) * Int64(4)
            old = atom_add_acq_rel_gpu_u32(cnt_addr, Uint32(1))
            is_last = Int32(1) if old == Uint32(self.total_partials - 1) else Int32(0)
            if is_last == Int32(1):
                st_global_u32(cnt_addr, Uint32(0))
            smem_flag[0] = is_last
        cute.arch.sync_threads()

        if smem_flag[0] == Int32(1) and warp == Int32(0):
            s0 = Float32(0.0)
            s1 = Float32(0.0)
            s2_v = Float32(0.0)
            s3 = Float32(0.0)
            tok_part_base = tok * Int32(self.total_partials)
            for k in cutlass.range_constexpr(self.total_partials):
                paddr = partials_ptr + (
                    Int64(tok_part_base + Int32(k)) * Int64(self.size_n)
                    + Int64(col_base)
                ) * Int64(4)
                q0, q1, q2, q3 = ld_global_v4_f32(paddr)
                s0 = s0 + q0
                s1 = s1 + q1
                s2_v = s2_v + q2
                s3 = s3 + q3
            out_addr = out_ptr + (
                Int64(tok) * Int64(self.size_n) + Int64(col_base)
            ) * Int64(2)
            if cutlass.const_expr(self.out_is_bf16):
                st_global_v2_u32(
                    out_addr,
                    pack_f32x2_to_bfloat2(s0, s1),
                    pack_f32x2_to_bfloat2(s2_v, s3),
                )
            else:
                st_global_v2_u32(
                    out_addr, pack_f32x2_to_half2(s0, s1), pack_f32x2_to_half2(s2_v, s3)
                )


@program_cache(scope="process")
def compile_moe_small_m_w1_bridge(
    size_k: int,
    size_n: int,
    top_k: int,
    bits: int | float,
    in_dtype_name: str,
    device_ordinal: int,
    warps_k: int = 4,
):
    canonical_bits = normalize_trellis_bits(bits)
    in_is_bf16 = in_dtype_name == "bfloat16"
    entry = EXL3MoESmallMW1BridgeKernel(
        size_k=size_k,
        size_n=size_n,
        top_k=top_k,
        bits=canonical_bits,
        in_is_bf16=in_is_bf16,
        warps_k=warps_k,
    )
    cache_key = (
        "moe_small_m_w1_v3",
        size_k,
        size_n,
        top_k,
        canonical_bits,
        in_dtype_name,
        warps_k,
        device_ordinal,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_ordinal):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int64(16),
            Int32(1),
            Float32(16.0),
            Float32(1.0 / 16.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.exl3_small_m_w1_bridge",
                3,
                (size_k, size_n, top_k, canonical_bits, in_dtype_name, warps_k),
            ),
        )


@program_cache(scope="process")
def compile_moe_small_m_w2_reduce(
    size_k: int,
    size_n: int,
    top_k: int,
    bits: int | float,
    out_dtype_name: str,
    device_ordinal: int,
    warps_k: int = 4,
    split_k: int = 1,
):
    canonical_bits = normalize_trellis_bits(bits)
    out_is_bf16 = out_dtype_name == "bfloat16"
    entry = EXL3MoESmallMW2ReduceKernel(
        size_k=size_k,
        size_n=size_n,
        top_k=top_k,
        bits=canonical_bits,
        out_is_bf16=out_is_bf16,
        warps_k=warps_k,
        split_k=split_k,
    )
    cache_key = (
        "moe_small_m_w2_v3",
        size_k,
        size_n,
        top_k,
        canonical_bits,
        out_dtype_name,
        warps_k,
        split_k,
        device_ordinal,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_ordinal):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int64(16),
            Int64(16),
            Int64(16),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.exl3_small_m_w2_reduce",
                3,
                (
                    size_k,
                    size_n,
                    top_k,
                    canonical_bits,
                    out_dtype_name,
                    warps_k,
                    split_k,
                ),
            ),
        )


def run_moe_small_m(
    *,
    hidden: torch.Tensor,
    w1_suh: torch.Tensor,
    w1_trellis: torch.Tensor,
    w1_svh: torch.Tensor,
    w2_suh: torch.Tensor,
    w2_trellis: torch.Tensor,
    w2_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w2_in: torch.Tensor,
    partials: torch.Tensor,
    counters: torch.Tensor,
    output: torch.Tensor,
    clamp_scale: float,
    w1_compiled,
    w2_compiled,
) -> torch.Tensor:
    num_flat = int(topk_ids.numel())
    cs = float(clamp_scale)
    stream = current_cuda_stream()
    run_compiled(
        w1_compiled,
        (
            Int64(hidden.data_ptr()),
            Int64(w1_suh.data_ptr()),
            Int64(w1_trellis.data_ptr()),
            Int64(w1_svh.data_ptr()),
            Int64(w2_suh.data_ptr()),
            make_ptr(
                Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            Int64(w2_in.data_ptr()),
            Int32(num_flat),
            Float32(cs),
            Float32(1.0 / cs),
            stream,
        ),
    )
    run_compiled(
        w2_compiled,
        (
            Int64(w2_in.data_ptr()),
            Int64(w2_trellis.data_ptr()),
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
            Int64(output.data_ptr()),
            Int64(partials.data_ptr()),
            Int64(counters.data_ptr()),
            Int32(num_flat),
            stream,
        ),
    )
    return output

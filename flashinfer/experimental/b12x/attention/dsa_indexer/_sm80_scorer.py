"""SM8x (Ampere / Ada) Tensor Core CuTe DSL paged DSA indexer scorer feeding tiled_topk."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics.atomics import ld_shared_u32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import fp8x4_e4m3_to_bfloat2x2_native_sm120


class Sm80PagedSupertileKernel:
    """SM8x BF16 Tensor Core paged DSA indexer scorer with exact tiled-logits output layout."""

    def __init__(
        self,
        num_heads: int,
        tile_block_q: int,
        tile_block_k: int,
        supertile: bool = True,
        shared_pt: bool = True,
    ):
        self.num_heads = int(num_heads)
        self.tile_block_q = int(tile_block_q)
        self.tile_block_k = int(tile_block_k)
        self.supertile = bool(supertile)
        self.shared_pt = bool(shared_pt)
        self.tile_q = 16 if self.shared_pt else 1

    @cute.jit
    def __call__(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        k_quant_bytes: cute.Tensor,
        k_tma_desc_ptrs: cute.Tensor,
        use_scalar_k_load: cute.Tensor,
        k_scales: cute.Tensor,
        real_page_table: cute.Tensor,
        seqlens_per_query: cute.Tensor,
        active_width,
        source_page_offset: Int32,
        output_width_tokens: Int32,
        tile_logits: cute.Tensor,
        stream: cuda.CUstream,
    ):
        rows = q_bytes.shape[0]
        num_pages = output_width_tokens // Int32(64)
        q_blocks = (rows + Int32(self.tile_q - 1)) // Int32(self.tile_q)
        self.kernel(
            q_bytes,
            weights,
            k_quant_bytes,
            k_scales,
            real_page_table,
            seqlens_per_query,
            active_width,
            source_page_offset,
            output_width_tokens,
            tile_logits,
        ).launch(grid=(q_blocks, num_pages, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def _store_logit(
        self,
        tile_logits: cute.Tensor,
        q_row: Int32,
        local_page: Int32,
        k_in_page: Int32,
        num_k_tiles: Int32,
        val: Float32,
    ):
        local_k = local_page * Int32(64) + k_in_page
        q_tile = q_row // Int32(self.tile_block_q)
        q_local = q_row - q_tile * Int32(self.tile_block_q)
        k_tile = local_k // Int32(self.tile_block_k)
        k_local = local_k - k_tile * Int32(self.tile_block_k)
        tile_size = Int32(self.tile_block_q * self.tile_block_k)
        out_idx = (
            q_tile * num_k_tiles * tile_size
            + q_local * Int32(self.tile_block_k)
            + k_tile * tile_size
            + k_local
        )
        tile_logits[out_idx] = val

    @cute.kernel
    def kernel(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        k_quant_bytes: cute.Tensor,
        k_scales: cute.Tensor,
        real_page_table: cute.Tensor,
        seqlens_per_query: cute.Tensor,
        active_width,
        source_page_offset: Int32,
        output_width_tokens: Int32,
        tile_logits: cute.Tensor,
    ):
        q_block, local_page, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        q_block = Int32(q_block)
        local_page = Int32(local_page)
        tid = Int32(tid)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        t4 = lane & Int32(3)

        global_page = source_page_offset + local_page
        global_token_base = global_page * Int32(64)
        max_pages = Int32(real_page_table.shape[1])

        in_range = global_page < max_pages
        if cutlass.const_expr(active_width is not None):
            live_width = Int32(active_width[Int32(0)])
            in_range = in_range and (global_token_base < live_width)

        if in_range:
            rows = Int32(q_bytes.shape[0])
            q_base = q_block * Int32(self.tile_q)
            num_k_tiles = output_width_tokens // Int32(self.tile_block_k)

            allocator = cutlass.memory.SmemAllocator()
            smem_k = allocator.allocate_tensor(
                Uint32, cute.make_layout((64, 64)), byte_alignment=16
            )
            smem_q = allocator.allocate_tensor(
                Uint32, cute.make_layout((16, 64)), byte_alignment=16
            )
            smem_ks = allocator.allocate_tensor(
                Float32, cute.make_layout((64,)), byte_alignment=16
            )
            smem_seq = allocator.allocate_tensor(
                Int32, cute.make_layout((16,)), byte_alignment=16
            )
            smem_w = allocator.allocate_tensor(
                Float32, cute.make_layout((16, self.num_heads)), byte_alignment=16
            )

            if tid < Int32(16):
                qr = q_base + tid
                if cutlass.const_expr(self.tile_q == 1):
                    smem_seq[tid] = (
                        Int32(seqlens_per_query[q_base])
                        if tid == Int32(0)
                        else Int32(0)
                    )
                else:
                    smem_seq[tid] = (
                        Int32(seqlens_per_query[qr]) if qr < rows else Int32(0)
                    )
            cute.arch.sync_threads()

            max_seq = Int32(0)
            for qi in cutlass.range_constexpr(self.tile_q):
                s_i = smem_seq[Int32(qi)]
                if s_i > max_seq:
                    max_seq = s_i

            pt_row = Int32(0) if cutlass.const_expr(self.shared_pt) else q_base
            phys_page = Int32(real_page_table[pt_row, global_page])

            if global_token_base >= max_seq or phys_page < Int32(0):
                neg_inf = Float32(-float("inf"))
                if cutlass.const_expr(self.tile_q == 1):
                    if tid < Int32(64):
                        self._store_logit(
                            tile_logits, q_base, local_page, tid, num_k_tiles, neg_inf
                        )
                else:
                    for it in cutlass.range_constexpr(8):
                        idx = Int32(it * 128) + tid
                        qi = idx >> Int32(6)
                        ki = idx & Int32(63)
                        qr = q_base + qi
                        if qr < rows:
                            self._store_logit(
                                tile_logits, qr, local_page, ki, num_k_tiles, neg_inf
                            )
            else:
                if tid < Int32(64):
                    smem_ks[tid] = Float32(k_scales[phys_page, tid])

                if tid < Int32(self.tile_q):
                    qr = q_base + tid
                    if qr < rows:
                        for h in cutlass.range_constexpr(self.num_heads):
                            smem_w[tid, Int32(h)] = Float32(weights[qr, Int32(h)])
                    else:
                        for h in cutlass.range_constexpr(self.num_heads):
                            smem_w[tid, Int32(h)] = Float32(0.0)

                smem_k_base = shared_ptr_to_u32(smem_k.iterator)
                smem_q_base = shared_ptr_to_u32(smem_q.iterator)
                k_base_ptr = Int64(k_quant_bytes.iterator.toint())
                k_page_stride = Int64(k_quant_bytes.stride[0])
                k_tok_stride = Int64(k_quant_bytes.stride[1])
                k_page_addr = k_base_ptr + Int64(phys_page) * k_page_stride

                for c in cutlass.range_constexpr(4):
                    chunk_id = Int32(c * 128) + tid
                    k_tok = chunk_id >> Int32(3)
                    d_chunk = chunk_id & Int32(7)
                    g_addr = (
                        k_page_addr
                        + Int64(k_tok) * k_tok_stride
                        + Int64(d_chunk * Int32(16))
                    )
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(g_addr)
                    y00, y01 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x0)
                    y10, y11 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x1)
                    y20, y21 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x2)
                    y30, y31 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x3)
                    s_off = (k_tok * Int32(64) + d_chunk * Int32(8)) * Int32(4)
                    st_shared_v4_u32(smem_k_base + s_off, y00, y01, y10, y11)
                    st_shared_v4_u32(
                        smem_k_base + s_off + Int32(16), y20, y21, y30, y31
                    )

                acc0_0 = Float32(0.0)
                acc0_1 = Float32(0.0)
                acc0_2 = Float32(0.0)
                acc0_3 = Float32(0.0)
                acc1_0 = Float32(0.0)
                acc1_1 = Float32(0.0)
                acc1_2 = Float32(0.0)
                acc1_3 = Float32(0.0)

                q_base_ptr = Int64(q_bytes.iterator.toint())
                q_row_stride = Int64(q_bytes.stride[0])
                q_head_stride = Int64(q_bytes.stride[1])

                k_warp_base = warp * Int32(16)
                k_n0_base = smem_k_base + (k_warp_base + gid) * Int32(256)
                k_n1_base = smem_k_base + (k_warp_base + Int32(8) + gid) * Int32(256)
                q_m0_base = smem_q_base + gid * Int32(256)
                q_m1_base = smem_q_base + (gid + Int32(8)) * Int32(256)

                for h in cutlass.range_constexpr(self.num_heads):
                    qi = tid >> Int32(3)
                    d_chunk = tid & Int32(7)
                    s_q_off = (qi * Int32(64) + d_chunk * Int32(8)) * Int32(4)
                    qr = q_base + qi
                    if qi < Int32(self.tile_q) and qr < rows:
                        q_addr = (
                            q_base_ptr
                            + Int64(qr) * q_row_stride
                            + Int64(h) * q_head_stride
                            + Int64(d_chunk * Int32(16))
                        )
                        qx0, qx1, qx2, qx3 = ld_global_nc_v4_u32(q_addr)
                        qy00, qy01 = fp8x4_e4m3_to_bfloat2x2_native_sm120(qx0)
                        qy10, qy11 = fp8x4_e4m3_to_bfloat2x2_native_sm120(qx1)
                        qy20, qy21 = fp8x4_e4m3_to_bfloat2x2_native_sm120(qx2)
                        qy30, qy31 = fp8x4_e4m3_to_bfloat2x2_native_sm120(qx3)
                        st_shared_v4_u32(smem_q_base + s_q_off, qy00, qy01, qy10, qy11)
                        st_shared_v4_u32(
                            smem_q_base + s_q_off + Int32(16), qy20, qy21, qy30, qy31
                        )
                    else:
                        st_shared_v4_u32(
                            smem_q_base + s_q_off,
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        st_shared_v4_u32(
                            smem_q_base + s_q_off + Int32(16),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )

                    cute.arch.sync_threads()

                    d0_0 = Float32(0.0)
                    d0_1 = Float32(0.0)
                    d0_2 = Float32(0.0)
                    d0_3 = Float32(0.0)
                    d1_0 = Float32(0.0)
                    d1_1 = Float32(0.0)
                    d1_2 = Float32(0.0)
                    d1_3 = Float32(0.0)
                    for k16 in cutlass.range_constexpr(8):
                        k_off = (Int32(k16 * 8) + t4) * Int32(4)
                        a0 = ld_shared_u32(q_m0_base + k_off)
                        a1 = ld_shared_u32(q_m1_base + k_off)
                        a2 = ld_shared_u32(q_m0_base + k_off + Int32(16))
                        a3 = ld_shared_u32(q_m1_base + k_off + Int32(16))

                        b0_0 = ld_shared_u32(k_n0_base + k_off)
                        b0_1 = ld_shared_u32(k_n0_base + k_off + Int32(16))
                        d0_0, d0_1, d0_2, d0_3 = bf16_mma_m16n8k16_f32(
                            d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1
                        )

                        b1_0 = ld_shared_u32(k_n1_base + k_off)
                        b1_1 = ld_shared_u32(k_n1_base + k_off + Int32(16))
                        d1_0, d1_1, d1_2, d1_3 = bf16_mma_m16n8k16_f32(
                            d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_0, b1_1
                        )

                    w0 = smem_w[gid, Int32(h)]
                    w1 = (
                        smem_w[gid + Int32(8), Int32(h)]
                        if cutlass.const_expr(self.tile_q > 8)
                        else Float32(0.0)
                    )
                    zero = Float32(0.0)
                    if d0_0 > zero:
                        acc0_0 = acc0_0 + w0 * d0_0
                    if d0_1 > zero:
                        acc0_1 = acc0_1 + w0 * d0_1
                    if d0_2 > zero:
                        acc0_2 = acc0_2 + w1 * d0_2
                    if d0_3 > zero:
                        acc0_3 = acc0_3 + w1 * d0_3
                    if d1_0 > zero:
                        acc1_0 = acc1_0 + w0 * d1_0
                    if d1_1 > zero:
                        acc1_1 = acc1_1 + w0 * d1_1
                    if d1_2 > zero:
                        acc1_2 = acc1_2 + w1 * d1_2
                    if d1_3 > zero:
                        acc1_3 = acc1_3 + w1 * d1_3

                    if cutlass.const_expr(h + 1 < self.num_heads):
                        cute.arch.sync_threads()

                neg_inf = Float32(-float("inf"))
                k0 = k_warp_base + t4 * Int32(2)
                k1 = k0 + Int32(1)
                k2 = k0 + Int32(8)
                k3 = k1 + Int32(8)
                ks0 = smem_ks[k0]
                ks1 = smem_ks[k1]
                ks2 = smem_ks[k2]
                ks3 = smem_ks[k3]

                qr0 = q_base + gid
                if gid < Int32(self.tile_q) and qr0 < rows:
                    seq0 = smem_seq[gid]
                    self._store_logit(
                        tile_logits,
                        qr0,
                        local_page,
                        k0,
                        num_k_tiles,
                        acc0_0 * ks0 if (global_token_base + k0) < seq0 else neg_inf,
                    )
                    self._store_logit(
                        tile_logits,
                        qr0,
                        local_page,
                        k1,
                        num_k_tiles,
                        acc0_1 * ks1 if (global_token_base + k1) < seq0 else neg_inf,
                    )
                    self._store_logit(
                        tile_logits,
                        qr0,
                        local_page,
                        k2,
                        num_k_tiles,
                        acc1_0 * ks2 if (global_token_base + k2) < seq0 else neg_inf,
                    )
                    self._store_logit(
                        tile_logits,
                        qr0,
                        local_page,
                        k3,
                        num_k_tiles,
                        acc1_1 * ks3 if (global_token_base + k3) < seq0 else neg_inf,
                    )

                if cutlass.const_expr(self.tile_q > 8):
                    qr1 = q_base + gid + Int32(8)
                    if qr1 < rows:
                        seq1 = smem_seq[gid + Int32(8)]
                        self._store_logit(
                            tile_logits,
                            qr1,
                            local_page,
                            k0,
                            num_k_tiles,
                            acc0_2 * ks0
                            if (global_token_base + k0) < seq1
                            else neg_inf,
                        )
                        self._store_logit(
                            tile_logits,
                            qr1,
                            local_page,
                            k1,
                            num_k_tiles,
                            acc0_3 * ks1
                            if (global_token_base + k1) < seq1
                            else neg_inf,
                        )
                        self._store_logit(
                            tile_logits,
                            qr1,
                            local_page,
                            k2,
                            num_k_tiles,
                            acc1_2 * ks2
                            if (global_token_base + k2) < seq1
                            else neg_inf,
                        )
                        self._store_logit(
                            tile_logits,
                            qr1,
                            local_page,
                            k3,
                            num_k_tiles,
                            acc1_3 * ks3
                            if (global_token_base + k3) < seq1
                            else neg_inf,
                        )

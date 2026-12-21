"""SM8x (Ampere / Ada) Tensor Core CuTe DSL paged DSA indexer scorer feeding tiled_topk."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import fp8x4_e4m3_to_bfloat2x2_native_sm120

_PAGES_PER_CTA = 4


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
        grid_y = (num_pages + Int32(_PAGES_PER_CTA - 1)) // Int32(_PAGES_PER_CTA)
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
            num_pages,
            grid_y,
            tile_logits,
        ).launch(grid=(q_blocks, grid_y, 1), block=(128, 1, 1), stream=stream)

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
        num_pages: Int32,
        grid_y: Int32,
        tile_logits: cute.Tensor,
    ):
        q_block, bid_y, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        q_block = Int32(q_block)
        bid_y = Int32(bid_y)
        tid = Int32(tid)

        # Fast exit for inactive supertiles: strided page 0 has the smallest
        # global token index owned by this CTA, so if it is already >= live_width
        # (or >= max_pages) the entire CTA has zero work.
        max_pages = Int32(real_page_table.shape[1])
        first_global_page = source_page_offset + bid_y
        has_work = (bid_y < num_pages) and (first_global_page < max_pages)
        live_width = Int32(0)
        if cutlass.const_expr(active_width is not None):
            live_width = Int32(active_width[Int32(0)])
            has_work = has_work and (first_global_page * Int32(64) < live_width)

        if has_work:
            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            gid = lane >> Int32(2)
            t4 = lane & Int32(3)

            rows = Int32(q_bytes.shape[0])
            q_base = q_block * Int32(self.tile_q)
            num_k_tiles = output_width_tokens // Int32(self.tile_block_k)

            # Static SMEM: 16 KB K + 8 KB double-buffered Q + 256 B K-scales + 64 B seq = 24.3 KB
            # (4 CTAs/SM on SM86/SM89, 256 CTAs/64K supertile fit in <1 wave).
            allocator = cutlass.memory.SmemAllocator()
            smem_k = allocator.allocate_tensor(
                Uint32, cute.make_layout((64, 64)), byte_alignment=16
            )
            smem_q = allocator.allocate_tensor(
                Uint32, cute.make_layout((2, 16, 64)), byte_alignment=16
            )
            smem_ks = allocator.allocate_tensor(
                Float32, cute.make_layout((64,)), byte_alignment=16
            )
            smem_seq = allocator.allocate_tensor(
                Int32, cute.make_layout((16,)), byte_alignment=16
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

            smem_k_base = shared_ptr_to_u32(smem_k.iterator)
            smem_q_base = shared_ptr_to_u32(smem_q.iterator)
            k_base_ptr = Int64(k_quant_bytes.iterator.toint())
            k_page_stride = Int64(k_quant_bytes.stride[0])
            k_tok_stride = Int64(k_quant_bytes.stride[1])
            q_base_ptr = Int64(q_bytes.iterator.toint())
            q_row_stride = Int64(q_bytes.stride[0])
            q_head_stride = Int64(q_bytes.stride[1])

            k_warp_base = warp * Int32(16)
            # Precompute per-lane ldmatrix.m8n8.x4 row bases and swizzle masks:
            # Q: lanes 0..15 load chunk 2*k16 of rows 0..15; lanes 16..31 load chunk 2*k16+1 of rows 0..15.
            ldm_q_row = lane & Int32(15)
            ldm_q_row_base = smem_q_base + ldm_q_row * Int32(256)
            ldm_q_half = lane >> Int32(4)
            ldm_q_swz = ldm_q_row & Int32(7)
            # K: lanes 0..7/8..15 load chunks 2*k16 / 2*k16+1 of k_n0 (rows 0..7);
            #    lanes 16..23/24..31 load chunks 2*k16 / 2*k16+1 of k_n1 (rows 8..15).
            ldm_k_row = (
                k_warp_base + ((lane >> Int32(4)) * Int32(8)) + (lane & Int32(7))
            )
            ldm_k_row_base = smem_k_base + ldm_k_row * Int32(256)
            ldm_k_half = (lane >> Int32(3)) & Int32(1)
            ldm_k_swz = ldm_k_row & Int32(7)

            pt_row = Int32(0) if cutlass.const_expr(self.shared_pt) else q_base
            qr0 = q_base + gid
            qr1 = q_base + gid + Int32(8)
            qr0_valid = (gid < Int32(self.tile_q)) and (qr0 < rows)
            qr1_valid = (self.tile_q > 8) and (qr1 < rows)
            neg_inf = Float32(-float("inf"))
            zero = Float32(0.0)

            for p in cutlass.range(_PAGES_PER_CTA, unroll=1):
                local_page = bid_y + Int32(p) * grid_y
                global_page = source_page_offset + local_page
                global_token_base = global_page * Int32(64)
                page_in_range = (local_page < num_pages) and (global_page < max_pages)
                if cutlass.const_expr(active_width is not None):
                    page_in_range = page_in_range and (global_token_base < live_width)

                if page_in_range:
                    phys_page = Int32(real_page_table[pt_row, global_page])

                    if global_token_base >= max_seq or phys_page < Int32(0):
                        if cutlass.const_expr(self.tile_q == 1):
                            if tid < Int32(64):
                                self._store_logit(
                                    tile_logits,
                                    q_base,
                                    local_page,
                                    tid,
                                    num_k_tiles,
                                    neg_inf,
                                )
                        else:
                            for it in cutlass.range_constexpr(8):
                                idx = Int32(it * 128) + tid
                                qi = idx >> Int32(6)
                                ki = idx & Int32(63)
                                qr = q_base + qi
                                if qr < rows:
                                    self._store_logit(
                                        tile_logits,
                                        qr,
                                        local_page,
                                        ki,
                                        num_k_tiles,
                                        neg_inf,
                                    )
                    else:
                        if tid < Int32(64):
                            smem_ks[tid] = Float32(k_scales[phys_page, tid])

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
                            k_swz = k_tok & Int32(7)
                            c0 = (d_chunk * Int32(2)) ^ k_swz
                            c1 = (d_chunk * Int32(2) + Int32(1)) ^ k_swz
                            row_base = smem_k_base + k_tok * Int32(256)
                            st_shared_v4_u32(
                                row_base + c0 * Int32(16), y00, y01, y10, y11
                            )
                            st_shared_v4_u32(
                                row_base + c1 * Int32(16), y20, y21, y30, y31
                            )

                        acc0_0 = Float32(0.0)
                        acc0_1 = Float32(0.0)
                        acc0_2 = Float32(0.0)
                        acc0_3 = Float32(0.0)
                        acc1_0 = Float32(0.0)
                        acc1_1 = Float32(0.0)
                        acc1_2 = Float32(0.0)
                        acc1_3 = Float32(0.0)

                        qi_load = tid >> Int32(3)
                        d_chunk_load = tid & Int32(7)
                        q_swz = qi_load & Int32(7)
                        qc0 = (d_chunk_load * Int32(2)) ^ q_swz
                        qc1 = (d_chunk_load * Int32(2) + Int32(1)) ^ q_swz
                        q_row_smem = smem_q_base + qi_load * Int32(256)
                        qr_load = q_base + qi_load
                        q_load_valid = (qi_load < Int32(self.tile_q)) and (
                            qr_load < rows
                        )
                        q_row_gmem = (
                            q_base_ptr
                            + Int64(qr_load) * q_row_stride
                            + Int64(d_chunk_load * Int32(16))
                        )

                        # Runtime loop (unroll=1) with double-buffered smem_q (1 sync/head)
                        # and ldmatrix.m8n8.x4 (2 SMEM loads per k16 instead of 8).
                        for h in cutlass.range(self.num_heads, unroll=1):
                            q_buf_off = (h & Int32(1)) * Int32(4096)
                            q_row_cur = q_row_smem + q_buf_off
                            if q_load_valid:
                                q_addr = q_row_gmem + Int64(h) * q_head_stride
                                qx0, qx1, qx2, qx3 = ld_global_nc_v4_u32(q_addr)
                                qy00, qy01 = fp8x4_e4m3_to_bfloat2x2_native_sm120(qx0)
                                qy10, qy11 = fp8x4_e4m3_to_bfloat2x2_native_sm120(qx1)
                                qy20, qy21 = fp8x4_e4m3_to_bfloat2x2_native_sm120(qx2)
                                qy30, qy31 = fp8x4_e4m3_to_bfloat2x2_native_sm120(qx3)
                                st_shared_v4_u32(
                                    q_row_cur + qc0 * Int32(16),
                                    qy00,
                                    qy01,
                                    qy10,
                                    qy11,
                                )
                                st_shared_v4_u32(
                                    q_row_cur + qc1 * Int32(16),
                                    qy20,
                                    qy21,
                                    qy30,
                                    qy31,
                                )
                            else:
                                st_shared_v4_u32(
                                    q_row_cur + qc0 * Int32(16),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                                st_shared_v4_u32(
                                    q_row_cur + qc1 * Int32(16),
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
                            q_ldm_cur = ldm_q_row_base + q_buf_off
                            for k16 in cutlass.range_constexpr(8):
                                q_chunk = (Int32(k16 * 2) + ldm_q_half) ^ ldm_q_swz
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                    q_ldm_cur + q_chunk * Int32(16)
                                )
                                k_chunk = (Int32(k16 * 2) + ldm_k_half) ^ ldm_k_swz
                                b0_0, b0_1, b1_0, b1_1 = ldmatrix_m8n8x4_b16(
                                    ldm_k_row_base + k_chunk * Int32(16)
                                )
                                d0_0, d0_1, d0_2, d0_3 = bf16_mma_m16n8k16_f32(
                                    d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1
                                )
                                d1_0, d1_1, d1_2, d1_3 = bf16_mma_m16n8k16_f32(
                                    d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_0, b1_1
                                )

                            w0 = Float32(weights[qr0, h]) if qr0_valid else zero
                            w1 = Float32(weights[qr1, h]) if qr1_valid else zero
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

                        k0 = k_warp_base + t4 * Int32(2)
                        k1 = k0 + Int32(1)
                        k2 = k0 + Int32(8)
                        k3 = k1 + Int32(8)
                        ks0 = smem_ks[k0]
                        ks1 = smem_ks[k1]
                        ks2 = smem_ks[k2]
                        ks3 = smem_ks[k3]

                        if qr0_valid:
                            seq0 = smem_seq[gid]
                            self._store_logit(
                                tile_logits,
                                qr0,
                                local_page,
                                k0,
                                num_k_tiles,
                                acc0_0 * ks0
                                if (global_token_base + k0) < seq0
                                else neg_inf,
                            )
                            self._store_logit(
                                tile_logits,
                                qr0,
                                local_page,
                                k1,
                                num_k_tiles,
                                acc0_1 * ks1
                                if (global_token_base + k1) < seq0
                                else neg_inf,
                            )
                            self._store_logit(
                                tile_logits,
                                qr0,
                                local_page,
                                k2,
                                num_k_tiles,
                                acc1_0 * ks2
                                if (global_token_base + k2) < seq0
                                else neg_inf,
                            )
                            self._store_logit(
                                tile_logits,
                                qr0,
                                local_page,
                                k3,
                                num_k_tiles,
                                acc1_1 * ks3
                                if (global_token_base + k3) < seq0
                                else neg_inf,
                            )

                        if qr1_valid:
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
                        # Ensure all warps finish reading smem_k/smem_ks before next page.
                        cute.arch.sync_threads()

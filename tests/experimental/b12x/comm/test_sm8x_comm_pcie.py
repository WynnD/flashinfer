# Copyright (c) 2025 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contract, offline-compile, and live SM8x parity tests for b12x.comm.pcie."""

from contextlib import contextmanager

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
import pytest
import torch

from b12x._lib import compiler as b12x_compiler
from b12x.comm.pcie import api as pcie_api
from b12x.comm.pcie import _cute_intrinsics as intrinsics
from b12x.comm.pcie._tuning import pairwise_device
from b12x.preparation import DeviceIdentity


SM80_A100 = DeviceIdentity("nvidia", (8, 0), 108, "NVIDIA A100")
SM86_3090 = DeviceIdentity("nvidia", (8, 6), 82, "NVIDIA GeForce RTX 3090")
SM89_4090 = DeviceIdentity("nvidia", (8, 9), 128, "NVIDIA GeForce RTX 4090")
SM120_6000 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000")
SM121_GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


@contextmanager
def _offline_target(cap: tuple[int, int], sm_count: int = 82):
    prev_ord = b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL
    prev_no_jit = b12x_compiler._OFFLINE_CUTE_NO_JIT
    prev_keys = dict(b12x_compiler._DEVICE_ARCH_KEYS)
    try:
        b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL = None
        b12x_compiler._configure_offline_compile_target(0, cap, sm_count)
        yield
    finally:
        b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL = prev_ord
        b12x_compiler._OFFLINE_CUTE_NO_JIT = prev_no_jit
        b12x_compiler._DEVICE_ARCH_KEYS.clear()
        b12x_compiler._DEVICE_ARCH_KEYS.update(prev_keys)


@pytest.mark.cpu_only
def test_comm_target_capability_predicates_and_fail_closed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert intrinsics.comm_target_capability(None) is None
    assert intrinsics.comm_target_supports_clusters_and_pdl(None) is False
    assert intrinsics.comm_target_supports_fp8_hw(None) is False
    assert intrinsics.comm_launch_cluster(device=None) is None

    for dev in (SM80_A100, SM86_3090):
        assert intrinsics.comm_target_capability(dev) == dev.compute_capability
        assert intrinsics.comm_target_supports_clusters_and_pdl(dev) is False
        assert intrinsics.comm_target_supports_fp8_hw(dev) is False
        assert intrinsics.comm_launch_cluster(device=dev) is None
        assert pairwise_device(dev) is False

    assert intrinsics.comm_target_capability(SM89_4090) == (8, 9)
    assert intrinsics.comm_target_supports_clusters_and_pdl(SM89_4090) is False
    assert intrinsics.comm_target_supports_fp8_hw(SM89_4090) is True
    assert intrinsics.comm_launch_cluster(device=SM89_4090) is None
    assert pairwise_device(SM89_4090) is False

    for dev in (SM120_6000, SM121_GB10):
        assert intrinsics.comm_target_capability(dev) == dev.compute_capability
        assert intrinsics.comm_target_supports_clusters_and_pdl(dev) is True
        assert intrinsics.comm_target_supports_fp8_hw(dev) is True
        assert intrinsics.comm_launch_cluster(device=dev) == (1, 1, 1)
        assert intrinsics.comm_launch_cluster((8, 1, 1), device=dev) == (8, 1, 1)


@pytest.mark.cpu_only
def test_comm_target_capability_respects_offline_compile_target(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with _offline_target((8, 6), 82):
        assert intrinsics.comm_target_capability() == (8, 6)
        assert intrinsics.comm_target_supports_clusters_and_pdl() is False
        assert intrinsics.comm_target_supports_fp8_hw() is False
        assert intrinsics.comm_launch_cluster() is None

    with _offline_target((8, 9), 128):
        assert intrinsics.comm_target_capability() == (8, 9)
        assert intrinsics.comm_target_supports_clusters_and_pdl() is False
        assert intrinsics.comm_target_supports_fp8_hw() is True
        assert intrinsics.comm_launch_cluster() is None

    with _offline_target((12, 0), 188):
        assert intrinsics.comm_target_capability() == (12, 0)
        assert intrinsics.comm_target_supports_clusters_and_pdl() is True
        assert intrinsics.comm_target_supports_fp8_hw() is True
        assert intrinsics.comm_launch_cluster() == (1, 1, 1)


@pytest.mark.cpu_only
def test_pcie_is_supported_accepts_sm8x_and_sm12x_with_multi_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        pcie_api,
        "is_b12x",
        lambda dev=None: intrinsics.comm_target_capability(dev) in ((12, 0), (12, 1)),
    )

    for dev in (SM80_A100, SM86_3090, SM89_4090, SM120_6000, SM121_GB10):
        assert pcie_api.is_supported(dev) is True

    sm75 = DeviceIdentity("nvidia", (7, 5), 68, "RTX 2080 Ti")
    assert pcie_api.is_supported(sm75) is False
    assert pcie_api.is_supported(None) is False

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert pcie_api.is_supported(SM86_3090) is False
    assert pcie_api.is_supported(SM120_6000) is False


@pytest.mark.cpu_only
def test_sm8x_pdl_and_pairwise_cluster_guards(monkeypatch):
    from b12x.comm.pcie._dcp_a2a_cute import _LseReduceScatterLaunch
    from b12x.comm.pcie._oneshot_cute import _OneshotLaunch, _oneshot_process_key
    from b12x.comm.pcie._twoshot_bf16_cute import (
        _TwoShotBf16Launch,
        _TwoShotPullAllReduceLaunch,
    )
    from b12x.comm.pcie._wire_mxfp8_cute import _WireMxfp8RSAGLaunch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with _offline_target((8, 6), 82):
        oneshot = _OneshotLaunch(
            "bfloat16", 2, 0, True, False, 0, "pull", 128, has_addend=True, use_pdl=True
        )
        assert oneshot._pdl is False
        key_sm86 = _oneshot_process_key(
            "bfloat16",
            2,
            0,
            True,
            False,
            0,
            "pull",
            128,
            0,
            has_addend=True,
            use_pdl=True,
        )
        assert key_sm86[-1] is False

        ts_pull = _TwoShotPullAllReduceLaunch(
            2, 0, False, 0, 128, 128, has_addend=True, use_pdl=True
        )
        assert ts_pull._pdl is False

        wire = _WireMxfp8RSAGLaunch(
            world_size=2,
            rank=0,
            rs_wire="mxfp8",
            row_elems=128,
            has_residual=True,
            write_residual_out=True,
            write_scale_rows=True,
            write_scale_mma=True,
            zero_centered=False,
            threads=256,
            pairwise=False,
            release_dependents=True,
        )
        assert wire._release_dependents is False

        with pytest.raises(ValueError, match="pairwise 8-CTA cluster"):
            _TwoShotBf16Launch(
                "reduce_scatter", 4, 0, False, 0, 128, 128, pairwise=True
            )
        with pytest.raises(ValueError, match="pairwise 8-CTA cluster"):
            _LseReduceScatterLaunch(4, 0, "bf16", 128, False, pairwise=True)

    with _offline_target((12, 0), 188):
        oneshot_sm120 = _OneshotLaunch(
            "bfloat16", 2, 0, True, False, 0, "pull", 128, has_addend=True, use_pdl=True
        )
        assert oneshot_sm120._pdl is True
        ts_pull_sm120 = _TwoShotPullAllReduceLaunch(
            2, 0, False, 0, 128, 128, has_addend=True, use_pdl=True
        )
        assert ts_pull_sm120._pdl is True
        wire_sm120 = _WireMxfp8RSAGLaunch(
            world_size=2,
            rank=0,
            rs_wire="mxfp8",
            row_elems=128,
            has_residual=True,
            write_residual_out=True,
            write_scale_rows=True,
            write_scale_mma=True,
            zero_centered=False,
            threads=256,
            pairwise=False,
            release_dependents=True,
        )
        assert wire_sm120._release_dependents is True


def _is_sm8x_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability(0)
    return cap[0] == 8


@pytest.mark.skipif(
    not _is_sm8x_cuda(), reason="requires live SM8x (Ampere/Ada) CUDA GPU"
)
def test_sm8x_live_add_bf16x2_and_fp8_conversions_bit_exact():
    """Verify add_bf16x2, comm_cvt_e4m3x4_to_f32x4, and comm_cvt_f32x4_to_e4m3x4 on SM8x GPU."""
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    class _IntrinsicsCheckKernel:
        @cute.jit
        def __call__(
            self,
            a_ptr: cute.Pointer,
            b_ptr: cute.Pointer,
            out_add_ptr: cute.Pointer,
            fp8_in_ptr: cute.Pointer,
            f32_out_ptr: cute.Pointer,
            f32_in_ptr: cute.Pointer,
            fp8_out_ptr: cute.Pointer,
            n_add: Int32,
            n_e4m3_words: Int32,
            n_f32_quads: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                a_ptr,
                b_ptr,
                out_add_ptr,
                fp8_in_ptr,
                f32_out_ptr,
                f32_in_ptr,
                fp8_out_ptr,
                n_add,
                n_e4m3_words,
                n_f32_quads,
            ).launch(
                grid=(64, 1, 1),
                block=(128, 1, 1),
                cluster=intrinsics.comm_launch_cluster(),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            a_ptr: cute.Pointer,
            b_ptr: cute.Pointer,
            out_add_ptr: cute.Pointer,
            fp8_in_ptr: cute.Pointer,
            f32_out_ptr: cute.Pointer,
            f32_in_ptr: cute.Pointer,
            fp8_out_ptr: cute.Pointer,
            n_add: Int32,
            n_e4m3_words: Int32,
            n_f32_quads: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gid = Int32(bidx) * Int32(128) + Int32(tidx)
            stride = Int32(64 * 128)

            i = gid
            while i < n_add:
                off = Int64(i) * Int64(4)
                av = intrinsics.ld_global_u32(Int64(a_ptr.toint()) + off)
                bv = intrinsics.ld_global_u32(Int64(b_ptr.toint()) + off)
                intrinsics.st_global_u32(
                    Int64(out_add_ptr.toint()) + off, intrinsics.add_bf16x2(av, bv)
                )
                i += stride

            i = gid
            while i < n_e4m3_words:
                packed = intrinsics.ld_global_u32(
                    Int64(fp8_in_ptr.toint()) + Int64(i) * Int64(4)
                )
                f0, f1, f2, f3 = intrinsics.comm_cvt_e4m3x4_to_f32x4(packed)
                base = Int64(f32_out_ptr.toint()) + Int64(i) * Int64(16)
                intrinsics.st_global_f32(base + Int64(0), f0)
                intrinsics.st_global_f32(base + Int64(4), f1)
                intrinsics.st_global_f32(base + Int64(8), f2)
                intrinsics.st_global_f32(base + Int64(12), f3)
                i += stride

            i = gid
            while i < n_f32_quads:
                base = Int64(f32_in_ptr.toint()) + Int64(i) * Int64(16)
                v0 = intrinsics.ld_global_f32(base + Int64(0))
                v1 = intrinsics.ld_global_f32(base + Int64(4))
                v2 = intrinsics.ld_global_f32(base + Int64(8))
                v3 = intrinsics.ld_global_f32(base + Int64(12))
                packed = intrinsics.comm_cvt_f32x4_to_e4m3x4(v0, v1, v2, v3)
                intrinsics.st_global_u32(
                    Int64(fp8_out_ptr.toint()) + Int64(i) * Int64(4), packed
                )
                i += stride

    device = torch.device("cuda:0")
    torch.manual_seed(0)

    # 1. BF16x2 add inputs (edges + random)
    edge_bf16 = torch.tensor(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.5,
            -1.5,
            65504.0,
            -65504.0,
            1e-38,
            -1e-38,
            float("inf"),
            float("-inf"),
        ],
        dtype=torch.bfloat16,
        device=device,
    )
    a_bf16 = torch.cat(
        [edge_bf16, torch.randn(4096, dtype=torch.bfloat16, device=device)]
    )
    b_bf16 = torch.cat(
        [edge_bf16.flip(0), torch.randn(4096, dtype=torch.bfloat16, device=device)]
    )
    out_bf16 = torch.empty_like(a_bf16)

    # 2. All 256 E4M3FN byte values
    all_u8 = torch.arange(256, dtype=torch.uint8, device=device)
    f32_decoded = torch.empty(256, dtype=torch.float32, device=device)

    # 3. Edge + random FP32 values for E4M3FN encoding
    step = 2.0**-9
    edges = [
        0.0,
        -0.0,
        0.25 * step,
        0.5 * step,
        0.75 * step,
        1.0 * step,
        1.5 * step,
        2.5 * step,
        3.5 * step,
        7.0 * step,
        7.5 * step,
        8.0 * step,
        -0.5 * step,
        -1.5 * step,
        -7.5 * step,
        2.0**-6,
        1.0625 * 2.0**-6,
        1.1875 * 2.0**-6,
        400.0,
        416.0,
        432.0,
        447.999,
        448.0,
        448.1,
        1e10,
        -400.0,
        -432.0,
        -448.0,
        -1e10,
        float("inf"),
        float("-inf"),
        float("nan"),
    ]
    rand_scales = torch.tensor([1e-4, 1e-2, 1.0, 100.0, 600.0], device=device)
    rand_vals = (torch.randn(3200, 5, device=device) * rand_scales).reshape(-1)
    f32_in = torch.cat(
        [torch.tensor(edges, dtype=torch.float32, device=device), rand_vals]
    )
    f32_in = f32_in[: (f32_in.numel() // 4) * 4].contiguous()
    fp8_encoded = torch.empty(f32_in.numel(), dtype=torch.uint8, device=device)

    kern = _IntrinsicsCheckKernel()
    stream = current_cuda_stream()
    compiled = cute.compile(
        kern,
        make_ptr(
            cutlass.Uint32, a_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Uint32, b_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Uint32, out_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Uint32, all_u8.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Float32,
            f32_decoded.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32, f32_in.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        make_ptr(
            cutlass.Uint32,
            fp8_encoded.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        Int32(a_bf16.numel() // 2),
        Int32(all_u8.numel() // 4),
        Int32(f32_in.numel() // 4),
        stream,
    )
    compiled(
        make_ptr(
            cutlass.Uint32, a_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Uint32, b_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Uint32, out_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Uint32, all_u8.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Float32,
            f32_decoded.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32, f32_in.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        make_ptr(
            cutlass.Uint32,
            fp8_encoded.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        Int32(a_bf16.numel() // 2),
        Int32(all_u8.numel() // 4),
        Int32(f32_in.numel() // 4),
        stream,
    )
    torch.cuda.synchronize()

    # Verify add_bf16x2
    ref_add = (a_bf16.float() + b_bf16.float()).bfloat16()
    nan_mask = torch.isnan(ref_add)
    assert torch.equal(torch.isnan(out_bf16), nan_mask)
    assert torch.equal(
        out_bf16[~nan_mask].view(torch.uint16), ref_add[~nan_mask].view(torch.uint16)
    )

    # Verify all 256 E4M3FN -> FP32 decodes bit-exact
    ref_dec = all_u8.view(torch.float8_e4m3fn).float()
    dec_nan = torch.isnan(ref_dec)
    assert torch.equal(torch.isnan(f32_decoded), dec_nan)
    assert torch.equal(
        f32_decoded[~dec_nan].view(torch.uint32), ref_dec[~dec_nan].view(torch.uint32)
    )

    # Verify FP32 -> E4M3FN encodes bit-exact (handling Inf saturation to ±448.0 per PTX .satfinite)
    clamped_ref = f32_in.clamp(-448.0, 448.0)
    clamped_ref = torch.where(torch.isnan(f32_in), f32_in, clamped_ref)
    ref_enc = clamped_ref.to(torch.float8_e4m3fn).view(torch.uint8)
    enc_nan = torch.isnan(f32_in)
    assert torch.all((fp8_encoded[enc_nan] & 0x7F) == 0x7F)
    assert torch.equal(fp8_encoded[~enc_nan], ref_enc[~enc_nan])


@pytest.mark.skipif(
    not _is_sm8x_cuda(), reason="requires live SM8x (Ampere/Ada) CUDA GPU"
)
def test_sm8x_live_compile_core_comm_kernels():
    """Compile core PCIe TP2/TP4 collective kernels cleanly on live SM8x CUDA hardware."""
    from b12x.comm.pcie._oneshot_cute import get_oneshot_launcher
    from b12x.comm.pcie._sm_allgather_cute import _get_compiled_sm_p2p_all_gather
    from b12x.comm.pcie._twoshot_bf16_cute import get_twoshot_bf16_allreduce_launcher
    from b12x.comm.pcie._twoshot_cute import get_twoshot_launcher
    from b12x.comm.pcie._vocab_argmax_cute import get_vocab_argmax_launcher
    from b12x.comm.pcie._wire_mxfp8_cute import get_wire_mxfp8_rsag_launcher

    # Oneshot BF16 pull + remote_push_full (TP2 & TP4) with fused addend & use_pdl=True
    assert callable(
        get_oneshot_launcher(
            "bfloat16",
            2,
            0,
            True,
            False,
            0,
            "pull",
            128,
            0,
            has_addend=True,
            use_pdl=True,
        )
    )
    assert callable(
        get_oneshot_launcher(
            "bfloat16",
            4,
            0,
            True,
            True,
            0,
            "remote_push_full",
            128,
            0,
            has_addend=True,
            use_pdl=True,
        )
    )
    # Two-shot BF16 pull all-reduce (TP4) with fused addend & use_pdl=True
    assert callable(
        get_twoshot_bf16_allreduce_launcher(
            4, 0, False, 0, 128, 128, 0, has_addend=True, use_pdl=True
        )
    )
    # Two-shot FP8 reduce-scatter (exercises comm_cvt_e4m3x4_to_f32x4 on SM80/SM86)
    assert callable(get_twoshot_launcher("reduce_scatter", 4, 0, False, 0, 128, 128, 0))
    # Wire MXFP8 RS+RMSNorm+AG (exercises both comm_cvt_f32x4_to_e4m3x4 & comm_cvt_e4m3x4_to_f32x4 + release_dependents)
    assert callable(
        get_wire_mxfp8_rsag_launcher(
            world_size=4,
            rank=0,
            rs_wire="mxfp8",
            row_elems=128,
            has_residual=True,
            write_residual_out=True,
            release_dependents=True,
            device=0,
        )
    )
    # SM P2P all-gather & vocab-parallel argmax
    assert callable(_get_compiled_sm_p2p_all_gather(4, 0, 256, 0))
    assert callable(get_vocab_argmax_launcher(8, 0, 0, wait_nanosleep_cycles=0))

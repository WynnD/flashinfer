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

"""Contract, offline-compile, PTX non-regression, and live SM8x tests for b12x.comm.pcie."""

from contextlib import contextmanager
from importlib import import_module
import tempfile
from unittest.mock import Mock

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
        b12x_compiler._DEVICE_ARCH_KEYS.clear()
        b12x_compiler._configure_offline_compile_target(0, cap, sm_count)
        yield
    finally:
        b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL = prev_ord
        b12x_compiler._OFFLINE_CUTE_NO_JIT = prev_no_jit
        b12x_compiler._DEVICE_ARCH_KEYS.clear()
        b12x_compiler._DEVICE_ARCH_KEYS.update(prev_keys)


def _offline_compile_factory(
    monkeypatch,
    tmp_path,
    module_name: str,
    factory_name: str,
    args: tuple,
    kwargs: dict | None = None,
    *,
    arch: str,
) -> str:
    """Invoke a comm/pcie factory with b12x_compile redirected to offline CuTe PTX compilation."""
    del tmp_path
    mod = import_module(f"b12x.comm.pcie.{module_name}")
    captured_ptx: list[str] = []

    def _compile_offline(func, *c_args, **c_kwargs):
        del c_kwargs
        with tempfile.TemporaryDirectory(prefix="ptx_") as dump_dir:
            compiled = cute.compile(
                func,
                *c_args,
                options=f"--gpu-arch {arch} --keep-ptx --dump-dir {dump_dir}",
                no_jit_engine=True,
            )
            ptx = getattr(compiled, "__ptx__", None)
            if not ptx:
                from pathlib import Path

                ptx_files = sorted(Path(dump_dir).glob("*.ptx"))
                assert ptx_files, f"no PTX emitted for {module_name}.{factory_name}"
                ptx = ptx_files[-1].read_text()
        captured_ptx.append(ptx)
        return Mock(__b12x_programs__=())

    monkeypatch.setattr(mod, "b12x_compile", _compile_offline)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
    if hasattr(mod, "raise_if_kernel_resolution_frozen"):
        monkeypatch.setattr(
            mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
        )
    factory = getattr(mod, factory_name)
    target = getattr(factory, "__wrapped__", factory)
    target(*args, **(kwargs or {}))
    assert len(captured_ptx) == 1
    return captured_ptx[0]


@pytest.mark.cpu_only
def test_comm_target_capability_predicates_and_fail_closed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    for invalid in (None, "cpu", torch.device("cpu"), "not_a_device", object(), True):
        assert intrinsics.comm_target_capability(invalid) is None
        assert intrinsics.comm_target_supports_clusters(invalid) is False
        assert intrinsics.comm_target_supports_pdl(invalid) is False
        assert intrinsics.comm_target_supports_native_bf16x2_add(invalid) is False
        assert intrinsics.comm_target_supports_acquire_fence(invalid) is False
        assert intrinsics.comm_target_supports_fp8_hw(invalid) is False
        assert intrinsics.comm_launch_cluster(device=invalid) is None

    for dev in (SM80_A100, SM86_3090):
        assert intrinsics.comm_target_capability(dev) == dev.compute_capability
        assert intrinsics.comm_target_supports_clusters(dev) is False
        assert intrinsics.comm_target_supports_pdl(dev) is False
        assert intrinsics.comm_target_supports_native_bf16x2_add(dev) is False
        assert intrinsics.comm_target_supports_acquire_fence(dev) is False
        assert intrinsics.comm_target_supports_fp8_hw(dev) is False
        assert intrinsics.comm_launch_cluster(device=dev) is None
        with pytest.raises(ValueError, match="multi-CTA cluster"):
            intrinsics.comm_launch_cluster((8, 1, 1), device=dev)
        assert pairwise_device(dev) is False

    assert intrinsics.comm_target_capability(SM89_4090) == (8, 9)
    assert intrinsics.comm_target_supports_clusters(SM89_4090) is False
    assert intrinsics.comm_target_supports_pdl(SM89_4090) is False
    assert intrinsics.comm_target_supports_native_bf16x2_add(SM89_4090) is False
    assert intrinsics.comm_target_supports_acquire_fence(SM89_4090) is False
    assert intrinsics.comm_target_supports_fp8_hw(SM89_4090) is True
    assert intrinsics.comm_launch_cluster(device=SM89_4090) is None
    assert pairwise_device(SM89_4090) is False

    for dev in (SM120_6000, SM121_GB10):
        assert intrinsics.comm_target_capability(dev) == dev.compute_capability
        assert intrinsics.comm_target_supports_clusters(dev) is True
        assert intrinsics.comm_target_supports_pdl(dev) is True
        assert intrinsics.comm_target_supports_native_bf16x2_add(dev) is True
        assert intrinsics.comm_target_supports_acquire_fence(dev) is True
        assert intrinsics.comm_target_supports_fp8_hw(dev) is True
        assert intrinsics.comm_launch_cluster(device=dev) == (1, 1, 1)
        assert intrinsics.comm_launch_cluster((8, 1, 1), device=dev) == (8, 1, 1)


@pytest.mark.cpu_only
def test_comm_target_capability_respects_offline_compile_target(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with _offline_target((8, 6), 82):
        assert intrinsics.comm_target_capability() == (8, 6)
        assert intrinsics.comm_target_supports_clusters() is False
        assert intrinsics.comm_target_supports_pdl() is False
        assert intrinsics.comm_target_supports_native_bf16x2_add() is False
        assert intrinsics.comm_target_supports_acquire_fence() is False
        assert intrinsics.comm_target_supports_fp8_hw() is False
        assert intrinsics.comm_launch_cluster() is None

    with _offline_target((8, 9), 128):
        assert intrinsics.comm_target_capability() == (8, 9)
        assert intrinsics.comm_target_supports_clusters() is False
        assert intrinsics.comm_target_supports_pdl() is False
        assert intrinsics.comm_target_supports_fp8_hw() is True
        assert intrinsics.comm_launch_cluster() is None

    with _offline_target((12, 0), 188):
        assert intrinsics.comm_target_capability() == (12, 0)
        assert intrinsics.comm_target_supports_clusters() is True
        assert intrinsics.comm_target_supports_pdl() is True
        assert intrinsics.comm_target_supports_native_bf16x2_add() is True
        assert intrinsics.comm_target_supports_acquire_fence() is True
        assert intrinsics.comm_target_supports_fp8_hw() is True
        assert intrinsics.comm_launch_cluster() == (1, 1, 1)


@pytest.mark.cpu_only
def test_offline_worker_survives_clear_compile_cache(monkeypatch):
    """Clearing _DEVICE_ARCH_KEYS inside an offline worker must not downgrade SM120."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: (12, 0),
    )

    with _offline_target((12, 0), 188):
        b12x_compiler.clear_compile_cache()
        assert b12x_compiler._DEVICE_ARCH_KEYS == {}
        assert intrinsics.comm_target_capability() == (12, 0)
        assert intrinsics.comm_target_supports_clusters() is True
        assert intrinsics.comm_target_supports_pdl() is True
        assert intrinsics.comm_launch_cluster() == (1, 1, 1)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cuda_available", [False, True])
def test_pcie_is_supported_accepts_sm8x_and_sm12x_with_multi_gpu(
    monkeypatch, cuda_available
):
    """Verify is_supported handles CUTLASS DSL gating, DeviceIdentity, strings, and ordinals."""
    from b12x._lib import gating as b12x_gating

    monkeypatch.setattr(b12x_gating, "has_cutlass_dsl", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda dev=None: (8, 6) if dev in (None, 0) else (12, 0),
    )

    for dev in (SM80_A100, SM86_3090, SM89_4090, SM120_6000, SM121_GB10):
        assert pcie_api.is_supported(dev) is True

    sm75 = DeviceIdentity("nvidia", (7, 5), 68, "RTX 2080 Ti")
    assert pcie_api.is_supported(sm75) is False
    assert pcie_api.is_supported("cpu") is False
    assert pcie_api.is_supported("not_a_device") is False
    assert pcie_api.is_supported(object()) is False
    assert pcie_api.is_supported(None) is cuda_available

    monkeypatch.setattr(b12x_gating, "has_cutlass_dsl", lambda: False)
    assert pcie_api.is_supported(SM86_3090) is False
    assert pcie_api.is_supported(SM120_6000) is False
    monkeypatch.setattr(b12x_gating, "has_cutlass_dsl", lambda: True)

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert pcie_api.is_supported(SM86_3090) is False
    assert pcie_api.is_supported(SM120_6000) is False


@pytest.mark.cpu_only
def test_sm8x_pdl_and_pairwise_cluster_guards(monkeypatch, tmp_path):
    from b12x._lib.utils.pointers import make_ptr
    from b12x.comm.pcie._dcp_a2a_cute import _LseReduceScatterLaunch
    from b12x.comm.pcie._oneshot_cute import _OneshotLaunch, _oneshot_process_key
    from b12x.comm.pcie._phased_gather_cute import PhasedGather
    from b12x.comm.pcie._twoshot_bf16_cute import (
        _TwoShotBf16Launch,
        _TwoShotPullAllReduceLaunch,
    )
    from b12x.comm.pcie._wire_mxfp8_cute import _WireMxfp8RSAGLaunch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Constructors succeed without CUDA so KernelCompileSpec planning works offline.
    ts_pairwise = _TwoShotBf16Launch(
        "reduce_scatter", 4, 0, False, 0, 128, 128, pairwise=True
    )
    lse_pairwise = _LseReduceScatterLaunch(4, 0, "bf16", 128, False, pairwise=True)
    phased = PhasedGather(4, 0, 16, 128, 8, 1, True)
    assert ts_pairwise._pairwise is True
    assert lse_pairwise._pairwise is True
    assert phased.blocks == 8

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

        # All three 8-CTA cluster kernels reject SM86 consistently at CuTe trace/compile time.
        with pytest.raises(ValueError, match="pairwise 8-CTA cluster"):
            _offline_compile_factory(
                monkeypatch,
                tmp_path,
                "_twoshot_bf16_cute",
                "get_twoshot_bf16_launcher",
                ("reduce_scatter", 4, 0, False, 0, 128, 128, 0, True),
                arch="sm_86",
            )
        with pytest.raises(ValueError, match="pairwise 8-CTA cluster"):
            _offline_compile_factory(
                monkeypatch,
                tmp_path,
                "_dcp_a2a_cute",
                "_get_compiled_lse_reduce_scatter",
                (4, 0, "bf16", 128, False, True),
                arch="sm_86",
            )
        u8_ptr = make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
        u32_ptr = make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
        with pytest.raises(ValueError, match="phased 8-CTA cluster"):
            cute.compile(
                phased,
                u8_ptr,
                u8_ptr,
                u32_ptr,
                tuple(u8_ptr for _ in range(4)),
                tuple(u32_ptr for _ in range(4)),
                Int32(1),
                Int64(64),
                Int64(0),
                Int64(0),
                cuda.CUstream(0),
                options=f"--gpu-arch sm_86 --keep-ptx --dump-dir {tmp_path}",
                no_jit_engine=True,
            )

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

        # Pairwise and phased 8-CTA cluster kernels continue to compile cleanly on SM120.
        ptx_ts_pw = _offline_compile_factory(
            monkeypatch,
            tmp_path,
            "_twoshot_bf16_cute",
            "get_twoshot_bf16_launcher",
            ("reduce_scatter", 4, 0, False, 0, 128, 128, 0, True),
            arch="sm_120a",
        )
        assert ".target sm_120a" in ptx_ts_pw
        ptx_lse_pw = _offline_compile_factory(
            monkeypatch,
            tmp_path,
            "_dcp_a2a_cute",
            "_get_compiled_lse_reduce_scatter",
            (4, 0, "bf16", 128, False, True),
            arch="sm_120a",
        )
        assert ".target sm_120a" in ptx_lse_pw
        with tempfile.TemporaryDirectory(prefix="ptx_") as dump_dir:
            compiled_phased = cute.compile(
                phased,
                u8_ptr,
                u8_ptr,
                u32_ptr,
                tuple(u8_ptr for _ in range(4)),
                tuple(u32_ptr for _ in range(4)),
                Int32(1),
                Int64(64),
                Int64(0),
                Int64(0),
                cuda.CUstream(0),
                options=f"--gpu-arch sm_120a --keep-ptx --dump-dir {dump_dir}",
                no_jit_engine=True,
            )
            assert ".target sm_120a" in compiled_phased.__ptx__


@pytest.mark.cpu_only
def test_explicit_device_index_binds_compile_target_consistently(monkeypatch):
    """Explicit device_index must bind launch flags, cache keys, and implicit codegen capability."""
    from b12x.comm.pcie import _oneshot_cute as oneshot_mod
    from b12x.comm.pcie import _twoshot_bf16_cute as ts_mod
    from b12x.comm.pcie import _wire_mxfp8_cute as wire_mod

    caps = {0: (8, 6), 1: (12, 0)}
    active_cuda_device = [0]

    class _FakeCudaDevice:
        def __init__(self, idx):
            self._idx = int(idx)
            self._prev = None

        def __enter__(self):
            self._prev = active_cuda_device[0]
            active_cuda_device[0] = self._idx
            return self

        def __exit__(self, exc_type, exc, tb):
            active_cuda_device[0] = self._prev
            return False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active_cuda_device[0])
    monkeypatch.setattr(torch.cuda, "device", _FakeCudaDevice)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda dev=None: caps[active_cuda_device[0] if dev is None else int(dev)],
    )

    records: list[tuple[str, int, tuple[int, int] | None, bool, object]] = []

    def _make_fake_compile(tag: str):
        def _fake(launch, *args, **kwargs):
            del args
            pdl_flag = getattr(
                launch, "_pdl", getattr(launch, "_release_dependents", False)
            )
            records.append(
                (
                    tag,
                    active_cuda_device[0],
                    intrinsics.comm_target_capability(None),
                    bool(pdl_flag),
                    kwargs.get("compile_spec"),
                )
            )
            return Mock(__b12x_programs__=())

        return _fake

    for mod, tag in (
        (oneshot_mod, "oneshot"),
        (ts_mod, "twoshot_bf16"),
        (wire_mod, "wire_mxfp8"),
    ):
        monkeypatch.setattr(mod, "b12x_compile", _make_fake_compile(tag))
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(
            mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
        )

    oneshot_mod.get_oneshot_launcher.cache_clear()
    ts_mod.get_twoshot_bf16_allreduce_launcher.cache_clear()
    wire_mod._compiled_wire_mxfp8_rsag.cache_clear()
    try:
        # current_device is 0 (SM86); request compilation for device 1 (SM120) and device 0 (SM86).
        for dev_idx, expected_cap, expected_pdl in (
            (1, (12, 0), True),
            (0, (8, 6), False),
        ):
            records.clear()
            oneshot_mod.get_oneshot_launcher(
                "bfloat16",
                2,
                0,
                True,
                False,
                0,
                "pull",
                128,
                dev_idx,
                has_addend=True,
                use_pdl=True,
            )
            assert oneshot_mod.is_oneshot_launcher_prepared(
                "bfloat16",
                2,
                0,
                True,
                False,
                0,
                "pull",
                128,
                dev_idx,
                has_addend=True,
                use_pdl=True,
            )
            ts_mod.get_twoshot_bf16_allreduce_launcher(
                2, 0, False, 0, 128, 128, dev_idx, has_addend=True, use_pdl=True
            )
            wire_mod.get_wire_mxfp8_rsag_launcher(
                world_size=2,
                rank=0,
                rs_wire="mxfp8",
                row_elems=128,
                release_dependents=True,
                device=dev_idx,
            )
            assert len(records) == 3
            for tag, cuda_dev, codegen_cap, pdl_flag, spec in records:
                assert cuda_dev == dev_idx, tag
                assert codegen_cap == expected_cap, tag
                assert pdl_flag is expected_pdl, tag
                assert spec is not None, tag
            assert active_cuda_device[0] == 0
    finally:
        oneshot_mod.get_oneshot_launcher.cache_clear()
        ts_mod.get_twoshot_bf16_allreduce_launcher.cache_clear()
        wire_mod._compiled_wire_mxfp8_rsag.cache_clear()


@pytest.mark.cpu_only
def test_remaining_device_index_factories_bind_compile_target_consistently(monkeypatch):
    """All device_index-taking @program_cache factories bind torch.cuda.device and target capability."""
    from b12x.comm.pcie import _dcp_kv_gather_cute as kv_gather_mod
    from b12x.comm.pcie import _dcp_kv_reconstruct_cute as kv_reconstruct_mod
    from b12x.comm.pcie import _hierarchical_cute as hier_mod
    from b12x.comm.pcie import _island_rs_cute as island_mod
    from b12x.comm.pcie import _sm_allgather_cute as sm_ag_mod
    from b12x.comm.pcie import _tp8_ro_fused_cute as tp8_ro_mod
    from b12x.comm.pcie import _vocab_argmax_cute as vocab_mod

    caps = {0: (8, 6), 1: (12, 0)}
    active_cuda_device = [0]

    class _FakeCudaDevice:
        def __init__(self, idx):
            self._idx = int(idx)
            self._prev = None

        def __enter__(self):
            self._prev = active_cuda_device[0]
            active_cuda_device[0] = self._idx
            return self

        def __exit__(self, exc_type, exc, tb):
            active_cuda_device[0] = self._prev
            return False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active_cuda_device[0])
    monkeypatch.setattr(torch.cuda, "device", _FakeCudaDevice)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda dev=None: caps[active_cuda_device[0] if dev is None else int(dev)],
    )

    records: list[
        tuple[str, int, tuple[int, int] | None, tuple[int, int, int] | None]
    ] = []

    def _make_fake_compile(tag: str):
        def _fake(launch, *args, **kwargs):
            del launch, args, kwargs
            records.append(
                (
                    tag,
                    active_cuda_device[0],
                    intrinsics.comm_target_capability(None),
                    intrinsics.comm_launch_cluster(),
                )
            )
            return Mock(__b12x_programs__=())

        return _fake

    modules = (
        (tp8_ro_mod, "tp8_ro"),
        (hier_mod, "hierarchical"),
        (island_mod, "island_rs"),
        (vocab_mod, "vocab_argmax"),
        (kv_gather_mod, "dcp_kv_gather"),
        (kv_reconstruct_mod, "dcp_kv_reconstruct"),
        (sm_ag_mod, "sm_allgather"),
    )
    for mod, tag in modules:
        monkeypatch.setattr(mod, "b12x_compile", _make_fake_compile(tag))
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        if hasattr(mod, "raise_if_kernel_resolution_frozen"):
            monkeypatch.setattr(
                mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
            )

    factories = (
        tp8_ro_mod.get_tp8_ro_mix7168_launcher,
        tp8_ro_mod.get_tp8_ro_norm3584_launcher,
        tp8_ro_mod.get_tp8_ro_resnorm7168_launcher,
        hier_mod.get_hierarchical_launcher,
        island_mod.get_island_rs_launcher,
        island_mod.get_island_norm3584_launcher,
        island_mod.get_island_resnorm7168_launcher,
        vocab_mod.get_vocab_argmax_launcher,
        kv_gather_mod._get_compiled_kv_gather,
        kv_reconstruct_mod._get_compiled_dcp_kv_reconstruct,
        sm_ag_mod._get_compiled_sm_p2p_all_gather,
    )
    for factory in factories:
        factory.cache_clear()
    try:
        for dev_idx, expected_cap, expected_cluster in (
            (1, (12, 0), (1, 1, 1)),
            (0, (8, 6), None),
        ):
            records.clear()
            pcie_api.get_tp8_ro_mix7168_launcher(
                0, 1, 8, 256, "pull", False, 0, 1, 1, 0, False, False, dev_idx
            )
            pcie_api.get_tp8_ro_norm3584_launcher(
                0, 1, 8, 256, "pull", False, 0, dev_idx
            )
            pcie_api.get_tp8_ro_resnorm7168_launcher(
                0, 1, 8, 256, "pull", False, 0, dev_idx
            )
            hier_mod.get_hierarchical_launcher(9, 0, dev_idx)
            island_mod.get_island_rs_launcher(16, 0, dev_idx)
            island_mod.get_island_norm3584_launcher(0, 4, dev_idx)
            island_mod.get_island_resnorm7168_launcher(0, 4, dev_idx)
            vocab_mod.get_vocab_argmax_launcher(8, 0, dev_idx, wait_nanosleep_cycles=0)
            kv_gather_mod._get_compiled_kv_gather(
                4, 0, 32, 288, 256, False, True, dev_idx
            )
            kv_reconstruct_mod._get_compiled_dcp_kv_reconstruct(
                4, 0, 256, False, False, dev_idx
            )
            sm_ag_mod._get_compiled_sm_p2p_all_gather(4, 0, 256, dev_idx)
            assert len(records) == len(factories)
            for tag, cuda_dev, codegen_cap, cluster in records:
                assert cuda_dev == dev_idx, tag
                assert codegen_cap == expected_cap, tag
                assert cluster == expected_cluster, tag
            assert active_cuda_device[0] == 0
    finally:
        for factory in factories:
            factory.cache_clear()


@pytest.mark.cpu_only
def test_offline_sm86_resolve_compile_options_and_b12x_compile_arch_tagging(
    monkeypatch, tmp_path
):
    """Exercise real resolve_compile_options and b12x_compile arch-key tagging for offline SM86."""
    from b12x._lib import compile_options
    from b12x._lib.utils.pointers import make_ptr
    from b12x.comm.pcie._sm_allgather_cute import _MAX_PEERS, _SmP2PAllGatherLaunch
    from cutlass.base_dsl.compiler import GPUArch
    from cutlass.cutlass_dsl import CuTeDSL

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "compile_cache"))

    dsl_envar = CuTeDSL._get_dsl().envar
    prev_arch = dsl_envar.arch
    compile_options.clear_options_cache()
    b12x_compiler.clear_compile_cache()
    try:
        launch = _SmP2PAllGatherLaunch(world_size=2, rank=0, threads=256)
        u8_ptr = make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
        u32_ptr = make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
        spec = b12x_compiler.KernelCompileSpec.from_key(
            "comm.pcie.sm_p2p_all_gather.test_offline_sm86",
            1,
            (2, 0, 256),
            labels=("world_size", "rank", "threads"),
        )
        args = (
            u8_ptr,
            u8_ptr,
            *(u8_ptr for _ in range(_MAX_PEERS)),
            *(u32_ptr for _ in range(_MAX_PEERS)),
            256,
            256,
            1,
            cuda.CUstream(0),
        )

        with _offline_target((8, 6), 82):
            dsl_envar.arch = "sm_86"
            compile_options.clear_options_cache()
            resolved_sm86 = compile_options.resolve_compile_options(cute.compile)
            assert resolved_sm86._compile_options.options[GPUArch].value == "sm_86"
            assert "GPUArch=sm_86" in resolved_sm86._b12x_options_key

            _, device_arch, opt_key = b12x_compiler._device_compile_cache_context(
                resolved_sm86
            )
            assert device_arch == ("cuda", (8, 6), 82)
            assert "GPUArch=sm_86" in opt_key

            sm86_kwargs = {"__dsl_compile_options_key": resolved_sm86._b12x_options_key}
            payload_sm86 = b12x_compiler._compile_disk_cache_payload(
                resolved_sm86, launch, args, sm86_kwargs, compile_spec=spec
            )
            assert ("cuda", (8, 6), 82) in payload_sm86
            assert any("GPUArch=sm_86" in str(item) for item in payload_sm86)
            key_sm86 = b12x_compiler._build_compile_disk_cache_key(
                resolved_sm86, launch, args, sm86_kwargs, compile_spec=spec
            )

            compiled = b12x_compiler.compile(
                launch,
                *args,
                compile_spec=spec,
            )
            assert compiled is not None
            assert compiled.__b12x_programs__[0].key == key_sm86

            expected_obj = tmp_path / "compile_cache" / key_sm86[:2] / f"{key_sm86}.o"
            assert expected_obj.is_file() and expected_obj.stat().st_size > 0

        b12x_compiler.clear_compile_cache()
        with _offline_target((12, 0), 188):
            dsl_envar.arch = "sm_120a"
            compile_options.clear_options_cache()
            resolved_sm120 = compile_options.resolve_compile_options(cute.compile)
            assert resolved_sm120._compile_options.options[GPUArch].value == "sm_120a"
            assert "GPUArch=sm_120a" in resolved_sm120._b12x_options_key
            sm120_kwargs = {
                "__dsl_compile_options_key": resolved_sm120._b12x_options_key
            }
            key_sm120 = b12x_compiler._build_compile_disk_cache_key(
                resolved_sm120, launch, args, sm120_kwargs, compile_spec=spec
            )
            assert key_sm120 != key_sm86
    finally:
        dsl_envar.arch = prev_arch
        compile_options.clear_options_cache()
        b12x_compiler.clear_compile_cache()


@pytest.mark.cpu_only
def test_offline_ptx_sm86_sm89_sm120_codegen_contract(monkeypatch, tmp_path):
    """Verify lowered SM86/SM89 PTX and unchanged SM120 PTX (fences, add_bf16x2, FP8, PDL)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # 1. Oneshot BF16 pull (has_addend=True, use_pdl=True): PDL + add_bf16x2 + _fence_acquire_sys.
    with _offline_target((8, 6), 82):
        ptx_os_sm86 = _offline_compile_factory(
            monkeypatch,
            tmp_path / "os_sm86",
            "_oneshot_cute",
            "get_oneshot_launcher",
            ("bfloat16", 2, 0, True, False, 0, "pull", 128, 0),
            {"has_addend": True, "use_pdl": True},
            arch="sm_86",
        )
    assert ".target sm_86" in ptx_os_sm86
    assert "griddepcontrol" not in ptx_os_sm86
    assert "add.rn.bf16x2" not in ptx_os_sm86
    assert "cvt.rn.bf16x2.f32" in ptx_os_sm86
    assert "fence.acquire.sys" not in ptx_os_sm86
    assert "fence.acq_rel.sys" in ptx_os_sm86
    assert "fence.acquire.gpu" not in ptx_os_sm86

    with _offline_target((12, 0), 188):
        ptx_os_sm120 = _offline_compile_factory(
            monkeypatch,
            tmp_path / "os_sm120",
            "_oneshot_cute",
            "get_oneshot_launcher",
            ("bfloat16", 2, 0, True, False, 0, "pull", 128, 0),
            {"has_addend": True, "use_pdl": True},
            arch="sm_120a",
        )
    assert ".target sm_120a" in ptx_os_sm120
    assert "griddepcontrol" in ptx_os_sm120
    assert "add.rn.bf16x2" in ptx_os_sm120
    assert "fence.acquire.sys" in ptx_os_sm120

    # 2. Two-shot BF16 reduce_scatter with device_slot_selection=True: graph_epoch_arrive_serialized.
    with _offline_target((8, 6), 82):
        ptx_ts_sm86 = _offline_compile_factory(
            monkeypatch,
            tmp_path / "ts_sm86",
            "_twoshot_bf16_cute",
            "get_twoshot_bf16_launcher",
            ("reduce_scatter", 4, 0, True, 0, 128, 128, 0, False),
            arch="sm_86",
        )
    assert "fence.acquire.gpu" not in ptx_ts_sm86
    assert "fence.acq_rel.gpu" in ptx_ts_sm86

    with _offline_target((12, 0), 188):
        ptx_ts_sm120 = _offline_compile_factory(
            monkeypatch,
            tmp_path / "ts_sm120",
            "_twoshot_bf16_cute",
            "get_twoshot_bf16_launcher",
            ("reduce_scatter", 4, 0, True, 0, 128, 128, 0, False),
            arch="sm_120a",
        )
    assert "fence.acquire.gpu" in ptx_ts_sm120

    # 3. Wire MXFP8 RS+RMSNorm+AG: software E4M3FN on SM86 vs hardware E4M3FN on SM89 & SM120,
    #    plus release_dependents (griddepcontrol.launch_dependents) on SM120 only.
    wire_args = (
        4,
        0,
        "mxfp8",
        128,
        True,
        True,
        True,
        True,
        False,
        256,
        False,
        True,
        0,
    )
    with _offline_target((8, 6), 82):
        ptx_wire_sm86 = _offline_compile_factory(
            monkeypatch,
            tmp_path / "wire_sm86",
            "_wire_mxfp8_cute",
            "_compiled_wire_mxfp8_rsag",
            wire_args,
            arch="sm_86",
        )
    assert "cvt.rn.satfinite.e4m3x2.f32" not in ptx_wire_sm86
    assert "cvt.rn.f16x2.e4m3x2" not in ptx_wire_sm86
    assert "griddepcontrol" not in ptx_wire_sm86
    assert "0f46800000" in ptx_wire_sm86

    with _offline_target((8, 9), 128):
        ptx_wire_sm89 = _offline_compile_factory(
            monkeypatch,
            tmp_path / "wire_sm89",
            "_wire_mxfp8_cute",
            "_compiled_wire_mxfp8_rsag",
            wire_args,
            arch="sm_89",
        )
    assert "cvt.rn.satfinite.e4m3x2.f32" in ptx_wire_sm89
    assert "cvt.rn.f16x2.e4m3x2" in ptx_wire_sm89
    assert "griddepcontrol" not in ptx_wire_sm89

    with _offline_target((12, 0), 188):
        ptx_wire_sm120 = _offline_compile_factory(
            monkeypatch,
            tmp_path / "wire_sm120",
            "_wire_mxfp8_cute",
            "_compiled_wire_mxfp8_rsag",
            wire_args,
            arch="sm_120a",
        )
    assert "cvt.rn.satfinite.e4m3x2.f32" in ptx_wire_sm120
    assert "cvt.rn.f16x2.e4m3x2" in ptx_wire_sm120
    assert "griddepcontrol" in ptx_wire_sm120


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case_id,module,factory,args,kwargs",
    [
        (
            "dcp_a2a_lse_rs",
            "_dcp_a2a_cute",
            "_get_compiled_lse_reduce_scatter",
            (4, 0, "bf16", 128, False, False),
            {},
        ),
        (
            "dma_quant_mx",
            "_dma_kernels",
            "_compiled_quant",
            ("mx",),
            {},
        ),
        (
            "dma_dequant_mx",
            "_dma_kernels",
            "_compiled_dequant_store",
            ("mx",),
            {},
        ),
        (
            "hierarchical",
            "_hierarchical_cute",
            "get_hierarchical_launcher",
            (9, 0, 0),
            {"threads": 128},
        ),
        (
            "island_rs",
            "_island_rs_cute",
            "get_island_rs_launcher",
            (16, 0, 0),
            {"threads": 128},
        ),
        (
            "dcp_kv_gather",
            "_dcp_kv_gather_cute",
            "_get_compiled_kv_gather",
            (4, 0, 512, 288, 256, False, True, 0),
            {},
        ),
        (
            "dcp_kv_reconstruct",
            "_dcp_kv_reconstruct_cute",
            "_get_compiled_dcp_kv_reconstruct",
            (4, 0, 256, False, False, 0),
            {},
        ),
        (
            "dcp_topk",
            "_dcp_topk_cute",
            "_get_compiled_topk_stage",
            (4, 0, 16, 128, False),
            {},
        ),
        (
            "tp8_ro_norm3584",
            "_tp8_ro_fused_cute",
            "get_tp8_ro_norm3584_launcher",
            (0, 4, 8, 128, "remote_push_full", True, 0, 0),
            {},
        ),
        (
            "sm_allgather",
            "_sm_allgather_cute",
            "_get_compiled_sm_p2p_all_gather",
            (4, 0, 256, 0),
            {},
        ),
        (
            "twoshot_fp8",
            "_twoshot_cute",
            "get_twoshot_launcher",
            ("reduce_scatter", 4, 0, False, 0, 128, 128, 0),
            {},
        ),
        (
            "twoshot_bf16_pull_ar",
            "_twoshot_bf16_cute",
            "get_twoshot_bf16_allreduce_launcher",
            (4, 0, False, 0, 128, 128, 0),
            {"has_addend": True, "use_pdl": True},
        ),
        (
            "vocab_argmax",
            "_vocab_argmax_cute",
            "get_vocab_argmax_launcher",
            (8, 0, 0),
            {"wait_nanosleep_cycles": 0},
        ),
    ],
)
def test_offline_sm86_compile_all_modified_comm_modules(
    monkeypatch, tmp_path, case_id, module, factory, args, kwargs
):
    """Compile every non-clustered modified comm/pcie module cleanly to sm_86 PTX/cubin."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with _offline_target((8, 6), 82):
        ptx = _offline_compile_factory(
            monkeypatch,
            tmp_path / case_id,
            module,
            factory,
            args,
            kwargs,
            arch="sm_86",
        )
    assert ".target sm_86" in ptx
    assert "fence.acquire.gpu" not in ptx
    assert "fence.acquire.sys" not in ptx
    assert "add.rn.bf16x2" not in ptx
    assert "griddepcontrol" not in ptx
    assert "cvt.rn.satfinite.e4m3x2.f32" not in ptx
    assert "cvt.rn.f16x2.e4m3x2" not in ptx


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

    # Verify FP32 -> E4M3FN encodes bit-exact (handling Inf saturation to +-448.0 per PTX .satfinite)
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

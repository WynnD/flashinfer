"""Unit and regression tests for Ampere (SM80/SM86) and Ada (SM89) portability in b12x."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib import compiler
from b12x._lib.intrinsics import arch as arch_mod
from b12x._lib.intrinsics import memory as memory_mod
from b12x._lib.intrinsics import packed as packed_mod
from b12x.attention.dsa_indexer import _glm_pool_kernels as glm_kernels
from b12x.attention.dsa_indexer import glm_pool
from b12x.attention.dsa_indexer import kernel as dsa_kernel
from b12x.attention.dsa_indexer import scratch as dsa_scratch
from b12x.attention.dsa_indexer._sm80_scorer import Sm80PagedSupertileKernel
from b12x.attention.paged import _controls as paged_controls
from b12x.gemm.bf16_gemv import _tuning as bf16_tuning
from b12x.preparation.device import DetectedDevice
from b12x.preparation.types import DeviceIdentity
from b12x.sequence.gdp_prefill import _cute_kernels as gdp_kernels


REPO = Path(__file__).resolve().parents[3]


# =============================================================================
# 1. Target architecture helpers & fail-closed behavior
# =============================================================================


@pytest.mark.parametrize(
    "cap,pdl,v8,fmax3,bf16x2,native_fp8,cvt_tier,clamped_120",
    [
        (None, False, False, False, False, False, "sw", 80),
        ((8, 0), False, False, False, False, False, "sw", 80),
        ((8, 6), False, False, False, False, False, "sw", 86),
        ((8, 9), False, False, False, False, True, "sm89", 89),
        ((9, 0), True, False, False, True, True, "sm89", 90),
        ((10, 0), True, True, True, True, True, "sm89", 100),
        ((12, 0), True, True, True, True, True, "sm120", 120),
        ((12, 1), True, True, True, True, True, "sm120", 120),
    ],
)
def test_arch_predicates_across_capabilities_and_fail_closed(
    cap,
    pdl,
    v8,
    fmax3,
    bf16x2,
    native_fp8,
    cvt_tier,
    clamped_120,
) -> None:
    with arch_mod.compile_target_capability(cap):
        assert arch_mod.target_compute_capability() == cap
        assert arch_mod.supports_pdl() is pdl
        assert arch_mod.supports_v8_global_load() is v8
        assert arch_mod.supports_fmax3() is fmax3
        assert arch_mod.supports_bf16x2_alu() is bf16x2
        assert arch_mod.supports_native_fp8() is native_fp8
        assert arch_mod.fp8_bf16_cvt_tier() == cvt_tier
        assert arch_mod.target_sm_version(120) == clamped_120


def test_arch_predicates_fail_closed_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert arch_mod.target_compute_capability() is None
    assert arch_mod.supports_pdl() is False
    assert arch_mod.supports_v8_global_load() is False
    assert arch_mod.supports_fmax3() is False
    assert arch_mod.supports_bf16x2_alu() is False
    assert arch_mod.supports_native_fp8() is False
    assert arch_mod.fp8_bf16_cvt_tier() == "sw"
    assert arch_mod.target_sm_version(100) == 80


def test_explicit_device_does_not_probe_ambient_current_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom():
        raise AssertionError("should not probe torch.cuda.current_device()")

    monkeypatch.setattr(torch.cuda, "current_device", _boom)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda ordinal: (8, 6) if ordinal == 1 else (12, 0),
    )

    sm86_identity = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(8, 6),
        sm_count=82,
        product_name="RTX 3090",
    )
    sm86_detected = DetectedDevice(ordinal=1, identity=sm86_identity)

    assert arch_mod.target_compute_capability(sm86_identity) == (8, 6)
    assert arch_mod.target_compute_capability(sm86_detected) == (8, 6)
    assert arch_mod.target_compute_capability(1) == (8, 6)
    assert arch_mod.target_compute_capability(0) == (12, 0)
    assert arch_mod.target_compute_capability("cuda:1") == (8, 6)
    assert arch_mod.target_compute_capability("cpu") is None
    assert arch_mod.target_compute_capability("meta") is None
    assert arch_mod.target_compute_capability(-1) is None


def test_offline_target_ordinal_miss_does_not_probe_live_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(*_args, **_kwargs):
        raise AssertionError(
            "must not probe live torch.cuda while offline target is active"
        )

    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 1)
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {1: ("cuda", (12, 0), 170)})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", _boom)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _boom)

    assert arch_mod.target_compute_capability(1) == (12, 0)
    assert arch_mod.target_compute_capability(torch.device("cuda", 1)) == (12, 0)
    assert arch_mod.target_compute_capability(torch.device("cuda")) == (12, 0)
    assert arch_mod.target_compute_capability(None) == (12, 0)
    assert arch_mod.target_compute_capability(0) == (12, 0)
    assert arch_mod.target_compute_capability(torch.device("cuda", 0)) == (12, 0)
    assert arch_mod.target_compute_capability("cpu") is None
    assert arch_mod.supports_pdl(torch.device("cuda")) is True
    assert arch_mod.supports_pdl(0) is True


def test_call_cute_compile_binds_compile_target_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[tuple[int, int] | None, bool, str]] = []

    def _fake_compile_callable(func, *args, **kwargs):
        observed.append(
            (
                arch_mod.target_compute_capability(),
                arch_mod.supports_pdl(),
                arch_mod.fp8_bf16_cvt_tier(),
            )
        )
        return "compiled"

    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    monkeypatch.setattr(compiler, "_cute_compile_progress_enabled", lambda: False)

    compiler._call_cute_compile(
        _fake_compile_callable,
        lambda: None,
        (),
        {},
        compile_spec=None,
        cache_key="k1",
        device_arch=("cuda", (8, 6), 82),
    )
    compiler._call_cute_compile(
        _fake_compile_callable,
        lambda: None,
        (),
        {},
        compile_spec=None,
        cache_key="k2",
        device_arch=None,
    )

    assert observed == [
        ((8, 6), False, "sw"),
        (None, False, "sw"),
    ]


# =============================================================================
# 2. PTX codegen gates (packed.py, memory.py, gdp_prefill/_cute_kernels.py)
# =============================================================================


def test_gdp_prefill_cp_async_mbarrier_arrive_ptx_gated_by_arch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emitted: list[str] = []

    def _fake_inline_asm(_ret, _args, ptx, _constraints, **_kwargs):
        emitted.append(ptx)
        return None

    class _FakeInt32:
        def __init__(self, v):
            self.v = v

        def ir_value(self, loc=None, ip=None):
            return self.v

    monkeypatch.setattr(gdp_kernels.llvm, "inline_asm", _fake_inline_asm)
    monkeypatch.setattr(gdp_kernels, "Int32", _FakeInt32)

    with arch_mod.compile_target_capability((12, 0)):
        gdp_kernels._cp_async_mbarrier_arrive_noinc(0)
    with arch_mod.compile_target_capability((8, 6)):
        gdp_kernels._cp_async_mbarrier_arrive_noinc(0)
    with arch_mod.compile_target_capability(None):
        gdp_kernels._cp_async_mbarrier_arrive_noinc(0)

    assert emitted == [
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "cp.async.mbarrier.arrive.noinc.shared.b64 [$0];",
        "cp.async.mbarrier.arrive.noinc.shared.b64 [$0];",
    ]


def test_packed_bf16x2_and_fp8_cvt_ptx_tiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emitted: list[str] = []

    def _fake_inline_asm(_ret, _args, ptx, _constraints, **_kwargs):
        emitted.append(ptx)
        return 0

    class _FakeUint32:
        def __init__(self, v):
            self.v = v

        def ir_value(self, loc=None, ip=None):
            return self.v

    monkeypatch.setattr(packed_mod.llvm, "inline_asm", _fake_inline_asm)
    monkeypatch.setattr(packed_mod.llvm, "extractvalue", lambda _t, _r, _i, **_kw: 0)
    monkeypatch.setattr(packed_mod.llvm.StructType, "get_literal", lambda types: types)
    monkeypatch.setattr(packed_mod.T, "i32", lambda: "i32")
    monkeypatch.setattr(packed_mod, "Uint32", _FakeUint32)

    via_f16_calls = []
    monkeypatch.setattr(
        packed_mod,
        "fp8x4_e4m3_to_bfloat2x2_via_f16",
        lambda packed, **_kw: (
            via_f16_calls.append(packed) or (_FakeUint32(0), _FakeUint32(0))
        ),
    )

    with arch_mod.compile_target_capability((12, 0)):
        packed_mod.bfloat2_mul(0, 0)
        packed_mod.bfloat2_add(0, 0)
        packed_mod.bfloat2_hmax2(0, 0)
        packed_mod.fp8x4_e4m3_to_bfloat2x2_native_sm120(0)
    assert emitted[0] == "mul.bf16x2 $0, $1, $2;"
    assert emitted[1] == "add.bf16x2 $0, $1, $2;"
    assert emitted[2] == "max.bf16x2 $0, $1, $2;"
    assert "cvt.rn.bf16x2.e4m3x2" in emitted[3]

    emitted.clear()
    with arch_mod.compile_target_capability((8, 9)):
        packed_mod.bfloat2_mul(0, 0)
        packed_mod.fp8x4_e4m3_to_bfloat2x2_native_sm120(42)
    assert "mul.rn.f32" in emitted[0]
    assert via_f16_calls == [42]

    emitted.clear()
    for cap in ((8, 6), None):
        with arch_mod.compile_target_capability(cap):
            packed_mod.bfloat2_mul(0, 0)
            packed_mod.bfloat2_add(0, 0)
            packed_mod.bfloat2_hmax2(0, 0)
            packed_mod.fp8x4_e4m3_to_bfloat2x2_native_sm120(0)
        assert "mul.rn.f32" in emitted[-4]
        assert "add.rn.f32" in emitted[-3]
        assert "max.f32" in emitted[-2]
        assert emitted[-1] == packed_mod._SW_FP8X4_TO_BF16X2X2_PTX


def test_memory_v8_loads_fall_back_to_v4_below_sm100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        memory_mod,
        "ld_global_nc_evict_v4_u32",
        lambda ptr, **_kw: calls.append("nc_v4") or (0, 1, 2, 3),
    )
    monkeypatch.setattr(
        memory_mod,
        "ld_global_evict_v4_u32",
        lambda ptr, **_kw: calls.append("evict_v4") or (0, 1, 2, 3),
    )
    monkeypatch.setattr(memory_mod, "Int64", lambda v: v)

    for cap in ((8, 6), (9, 0), None):
        calls.clear()
        with arch_mod.compile_target_capability(cap):
            out_nc = memory_mod.ld_global_nc_evict_v8_u32(0)
            out_ev = memory_mod.ld_global_evict_v8_u32(0)
        assert len(out_nc) == 8
        assert len(out_ev) == 8
        assert calls == ["nc_v4", "nc_v4", "evict_v4", "evict_v4"]


# =============================================================================
# 3. Blocker 1 regression: forward_paged.py use_q64_laguna_verifier without PDL
# =============================================================================


def test_forward_paged_laguna_verifier_branch_is_not_gated_by_pdl() -> None:
    """Verify use_q64_laguna_verifier binds max_chunks_kv even when supports_pdl() is False."""
    src_path = REPO / "flashinfer/experimental/b12x/attention/paged/forward_paged.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    cls_node = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        and node.name == "PagedFp8ExtendRawForwardKernel"
    )
    kernel_fn = next(
        item
        for item in cls_node.body
        if isinstance(item, ast.FunctionDef) and item.name == "kernel"
    )

    verifier_ifs = [
        stmt
        for stmt in kernel_fn.body
        if isinstance(stmt, ast.If)
        and "use_q64_laguna_verifier" in ast.unparse(stmt.test)
        and stmt.orelse
        and any(
            isinstance(sub, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "max_chunks_kv" for t in sub.targets
            )
            for sub in ast.walk(stmt)
        )
    ]
    assert len(verifier_ifs) == 1
    verifier_if = verifier_ifs[0]
    test_src = ast.unparse(verifier_if.test)
    assert "supports_pdl" not in test_src, (
        f"use_q64_laguna_verifier branch must not be gated on supports_pdl(): {test_src}"
    )
    first_stmt = verifier_if.body[0]
    assert isinstance(first_stmt, ast.If)
    assert "supports_pdl" in ast.unparse(first_stmt.test)
    assert "griddepcontrol_wait" in ast.unparse(first_stmt.body[0])


# =============================================================================
# 4. Blocker 2 regression: glm_pool.py & _glm_pool_kernels.py SM8x STORE_U8
# =============================================================================


def test_glm_pool_kernels_accept_and_forward_store_u8() -> None:
    for fn in (glm_kernels._decode_update_kernel, glm_kernels._prefill_pool_kernel):
        sig = inspect.signature(fn.fn)
        assert "STORE_U8" in sig.parameters
        assert sig.parameters["STORE_U8"].default is False
        src = inspect.getsource(fn.fn)
        assert "STORE_U8=STORE_U8" in src


@pytest.mark.parametrize(
    "cap,expected_u8", [((8, 6), True), ((8, 9), False), ((12, 0), False)]
)
@pytest.mark.parametrize("mode", ["quantize", "decode", "prefill"])
def test_glm_pool_compile_pool_passes_store_u8_and_pointer_dtype(
    monkeypatch: pytest.MonkeyPatch,
    cap: tuple[int, int],
    expected_u8: bool,
    mode: str,
) -> None:
    monkeypatch.setattr(glm_pool, "supports_native_fp8", lambda _dev: cap >= (8, 9))
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    calls: dict[str, tuple] = {}

    def _recorder(name):
        def _warmup(*args, **kwargs):
            calls[name] = (args, kwargs)
            return SimpleNamespace(name=name)

        return SimpleNamespace(warmup=_warmup)

    monkeypatch.setattr(glm_kernels, "_fwht_quant_kernel", _recorder("quantize"))
    monkeypatch.setattr(glm_kernels, "_decode_update_kernel", _recorder("decode"))
    monkeypatch.setattr(glm_kernels, "_prefill_pool_kernel", _recorder("prefill"))
    monkeypatch.setattr(glm_kernels, "_prefill_tail_kernel", _recorder("tail"))

    query = glm_pool.PoolQuery(
        mode=mode,
        rows=8,
        requests=2 if mode != "quantize" else 0,
        strides=(64 * 132, 2 * 4 * 128, 4 * 128, 128, 128, 128, 128)
        if mode != "quantize"
        else (),
    )
    payload = glm_pool._CONTRACT.encode_query(query)
    glm_pool.compile_pool.__wrapped__(payload, 0)

    expected_dtype = torch.uint8 if expected_u8 else torch.float8_e4m3fn
    args, _kwargs = calls[mode]
    if mode == "quantize":
        assert args[1].dtype == expected_dtype
        assert args[-1] is expected_u8
    elif mode == "decode":
        assert args[0].dtype == expected_dtype
        assert args[-1] is expected_u8
    else:
        assert args[0].dtype == expected_dtype
        assert args[-1] is expected_u8


@pytest.mark.parametrize("store_u8", [True, False])
@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_glm_pool_state_update_matches_warmed_store_u8_signature(
    monkeypatch: pytest.MonkeyPatch,
    store_u8: bool,
    mode: str,
) -> None:
    # Ensure runtime _State.update never probes torch.cuda.get_device_capability.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("should use cached store_u8 on _State")
        ),
    )

    launched: list[tuple] = []

    class _FakeProgram:
        def __getitem__(self, grid):
            def _launch(*args):
                launched.append((grid, args))

            return _launch

    cache = torch.zeros((2, 64, 132), dtype=torch.uint8)
    tail = torch.zeros((2, 2, 4, 128), dtype=torch.bfloat16)
    state_slots = torch.tensor([0, 1], dtype=torch.int64)
    starts = torch.tensor([0, 4, 8], dtype=torch.int32)
    key = torch.zeros((8, 128), dtype=torch.bfloat16)
    gate = torch.zeros((8, 128), dtype=torch.bfloat16)
    ape = torch.zeros((4, 128), dtype=torch.bfloat16)
    slots = torch.arange(8, dtype=torch.int64)
    positions = torch.arange(8, dtype=torch.int64)
    strides = glm_pool._pool_strides(cache, tail, key, gate, ape)

    query = glm_pool.PoolQuery(
        mode=mode,
        rows=8,
        requests=2,
        tail_capacity=4,
        strides=strides,
    )
    programs = (
        (_FakeProgram(),) if mode == "decode" else (_FakeProgram(), _FakeProgram())
    )
    state = glm_pool._State(query=query, programs=programs, store_u8=store_u8)
    state.update(cache, tail, state_slots, starts, key, gate, ape, slots, positions)

    _grid, args = launched[0]
    expected_dtype = torch.uint8 if store_u8 else torch.float8_e4m3fn
    assert args[0].dtype == expected_dtype
    assert args[-1] is store_u8


@pytest.mark.parametrize(
    "identity_cap,live_ordinal_cap,expected_u8",
    [
        ((8, 6), (12, 0), True),
        ((12, 0), (8, 6), False),
    ],
)
def test_glm_pool_plan_and_materialize_share_single_store_u8_source(
    monkeypatch: pytest.MonkeyPatch,
    identity_cap: tuple[int, int],
    live_ordinal_cap: tuple[int, int],
    expected_u8: bool,
) -> None:
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _ord: live_ordinal_cap
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())

    recorded: list[tuple[torch.dtype, bool]] = []

    def _fake_warmup(*args, **_kwargs):
        recorded.append((args[1].dtype, args[-1]))
        return SimpleNamespace(name="quantize")

    monkeypatch.setattr(
        glm_kernels, "_fwht_quant_kernel", SimpleNamespace(warmup=_fake_warmup)
    )
    monkeypatch.setattr(glm_pool, "load_programs", lambda programs: programs)

    query = glm_pool.PoolQuery(mode="quantize", rows=8, hadamard=True)
    plan = glm_pool._plan(query, torch.device("cuda", 0))
    detected = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=identity_cap,
            sm_count=82,
            product_name="synthetic",
        ),
    )

    (job,) = plan._compile_jobs(None, detected)
    assert dict(job.kwargs)["store_u8"] is expected_u8

    state = plan._materialize(None, detected)
    expected_dtype = torch.uint8 if expected_u8 else torch.float8_e4m3fn
    assert state.store_u8 is expected_u8
    assert recorded == [(expected_dtype, expected_u8)]


# =============================================================================
# 5. Blocker 3 & Should Fix 1 regression: DSA indexer cache key & SM8x/SM89 routing
# =============================================================================


def test_sm80_scorer_init_and_cache_key_separates_shared_pt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    k_shared = Sm80PagedSupertileKernel(16, 16, 128, shared_pt=True)
    k_unshared = Sm80PagedSupertileKernel(16, 16, 128, shared_pt=False)
    assert k_shared.tile_q == 16
    assert k_unshared.tile_q == 1
    assert not hasattr(k_shared, "supertile")

    seen_specs: list[tuple[object, compiler.KernelCompileSpec]] = []
    seen_pdl_devices: list[object] = []

    def _fake_supports_pdl(device=None):
        seen_pdl_devices.append(device)
        return False

    monkeypatch.setattr(arch_mod, "supports_pdl", _fake_supports_pdl)
    monkeypatch.setattr(dsa_kernel, "compile_only_launches_enabled", lambda: True)
    monkeypatch.setattr(
        dsa_kernel, "_needs_paged_index_k_scalar_load", lambda *_a, **_kw: False
    )
    monkeypatch.setattr(dsa_kernel, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(dsa_kernel, "_to_kernel_tensor", lambda t, *_a, **_kw: t)
    monkeypatch.setattr(dsa_kernel, "_resolve_dsa_persistent_ctas", lambda **_kw: 82)
    monkeypatch.setattr(
        dsa_kernel,
        "b12x_launch",
        lambda kernel, *, compile_spec, **_kw: seen_specs.append(
            (kernel, compile_spec)
        ),
    )

    with FakeTensorMode():
        dev = torch.device("cuda", 1)
        q_fp8 = torch.empty((8, 16, 128), dtype=torch.float8_e4m3fn, device=dev)
        weights = torch.empty((8, 16), dtype=torch.float32, device=dev)
        index_k_cache = torch.empty((16, 64 * 132), dtype=torch.uint8, device=dev)
        seqlens = torch.empty((8,), dtype=torch.int32, device=dev)
        tile_logits = torch.empty((16 * 1024,), dtype=torch.float32, device=dev)
        pt_shared = torch.empty((1, 16), dtype=torch.int32, device=dev)
        pt_per_row = torch.empty((8, 16), dtype=torch.int32, device=dev)

        for pt in (pt_shared, pt_per_row):
            dsa_kernel._run_paged_tiled_logits_kernel_common(
                q_fp8=q_fp8,
                weights=weights,
                index_k_cache=index_k_cache,
                real_page_table=pt,
                seqlens_per_query=seqlens,
                active_width=None,
                tile_logits=tile_logits,
                page_size=64,
                tile_block_q=16,
                tile_block_k=512,
                preinitialize_tile_logits=False,
                output_width_tokens=1024,
                supertile=True,
                stream_scorer=True,
            )

    assert seen_pdl_devices == [dev, dev]
    assert len(seen_specs) == 2
    (k0, spec0), (k1, spec1) = seen_specs
    assert isinstance(k0, Sm80PagedSupertileKernel) and k0.shared_pt is True
    assert isinstance(k1, Sm80PagedSupertileKernel) and k1.shared_pt is False
    assert spec0.hash_key != spec1.hash_key
    assert spec0.json_key != spec1.json_key


def test_dsa_indexer_unindexed_cuda_device_respects_nonzero_offline_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 1)
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {1: ("cuda", (12, 0), 170)})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("must not probe live CUDA")
        ),
    )
    monkeypatch.setattr(dsa_kernel, "compile_only_launches_enabled", lambda: True)
    monkeypatch.setattr(
        dsa_kernel, "_needs_paged_index_k_scalar_load", lambda *_a, **_kw: False
    )
    monkeypatch.setattr(dsa_kernel, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(dsa_kernel, "_to_kernel_tensor", lambda t, *_a, **_kw: t)
    monkeypatch.setattr(dsa_kernel, "_resolve_dsa_persistent_ctas", lambda **_kw: 170)
    monkeypatch.setattr(dsa_kernel, "_resolve_stream_scorer_ctas", lambda **_kw: 170)
    seen_kernels: list[object] = []
    monkeypatch.setattr(
        dsa_kernel,
        "_build_dsa_paged_stream_supertile_kernel",
        lambda *_a, **_kw: SimpleNamespace(kind="sm120_stream_supertile"),
    )
    monkeypatch.setattr(
        dsa_kernel,
        "b12x_launch",
        lambda kernel, **_kw: seen_kernels.append(kernel),
    )

    with FakeTensorMode():
        dev = torch.device("cuda")
        assert dev.index is None
        q_fp8 = torch.empty((8, 16, 128), dtype=torch.float8_e4m3fn, device=dev)
        weights = torch.empty((8, 16), dtype=torch.float32, device=dev)
        index_k_cache = torch.empty((16, 64 * 132), dtype=torch.uint8, device=dev)
        seqlens = torch.empty((8,), dtype=torch.int32, device=dev)
        tile_logits = torch.empty((16 * 1024,), dtype=torch.float32, device=dev)
        pt_shared = torch.empty((1, 16), dtype=torch.int32, device=dev)

        dsa_kernel._run_paged_tiled_logits_kernel_common(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=index_k_cache,
            real_page_table=pt_shared,
            seqlens_per_query=seqlens,
            active_width=None,
            tile_logits=tile_logits,
            page_size=64,
            tile_block_q=16,
            tile_block_k=512,
            preinitialize_tile_logits=False,
            output_width_tokens=1024,
            supertile=True,
            stream_scorer=True,
        )

    assert len(seen_kernels) == 1
    assert not isinstance(seen_kernels[0], Sm80PagedSupertileKernel)
    assert getattr(seen_kernels[0], "kind", None) == "sm120_stream_supertile"


def test_dsa_indexer_route_resolution_sm86_vs_sm89() -> None:
    def _caps(**overrides):
        base = dict(
            device="cpu",
            num_q_heads=4,
            max_q_rows=8,
            max_page_table_width=16,
            page_size=64,
            topk=2048,
            mode="decode",
            route=dsa_scratch.INDEXER_PAGED_ROUTE_AUTO,
            has_request_ids=True,
            index_k_cache_row_stride=64 * 132,
            index_k_cache_alignment=16,
            q_fp8_alignment=16,
        )
        base.update(overrides)
        return dsa_scratch.B12XIndexerPagedScratchCaps(**base)

    # SM86: auto and explicit tiled use tiled route; explicit native-FP8/SM120 routes raise.
    assert dsa_scratch._resolve_indexer_paged_route(
        _caps(route=dsa_scratch.INDEXER_PAGED_ROUTE_AUTO),
        supertile_tokens=1024,
        compute_capability=(8, 6),
    ) == (dsa_scratch.INDEXER_PAGED_ROUTE_TILED, None)
    assert dsa_scratch._resolve_indexer_paged_route(
        _caps(route=dsa_scratch.INDEXER_PAGED_ROUTE_TILED, has_request_ids=False),
        supertile_tokens=1024,
        compute_capability=(8, 6),
    ) == (dsa_scratch.INDEXER_PAGED_ROUTE_TILED, None)
    for bad_route in (
        dsa_scratch.INDEXER_PAGED_ROUTE_GROUPED,
        dsa_scratch.INDEXER_PAGED_ROUTE_PACKED_CONTIGUOUS,
        dsa_scratch.INDEXER_PAGED_ROUTE_FUSED,
        dsa_scratch.INDEXER_PAGED_ROUTE_PREFILL_FUSED,
    ):
        with pytest.raises(ValueError, match="compute capability >= \\(8, 9\\)"):
            dsa_scratch._resolve_indexer_paged_route(
                _caps(route=bad_route),
                supertile_tokens=1024,
                compute_capability=(8, 6),
            )

    # SM89 (Ada): retains native-FP8 grouped decode when eligible, routes prefill auto to tiled.
    assert dsa_scratch._resolve_indexer_paged_route(
        _caps(route=dsa_scratch.INDEXER_PAGED_ROUTE_AUTO, has_request_ids=True),
        supertile_tokens=1024,
        compute_capability=(8, 9),
    ) == (dsa_scratch.INDEXER_PAGED_ROUTE_GROUPED, None)
    assert dsa_scratch._resolve_indexer_paged_route(
        _caps(route=dsa_scratch.INDEXER_PAGED_ROUTE_GROUPED, has_request_ids=True),
        supertile_tokens=1024,
        compute_capability=(8, 9),
    ) == (dsa_scratch.INDEXER_PAGED_ROUTE_GROUPED, None)
    assert dsa_scratch._resolve_indexer_paged_route(
        _caps(
            route=dsa_scratch.INDEXER_PAGED_ROUTE_AUTO,
            mode="prefill",
            shared_page_table=True,
            has_request_ids=False,
        ),
        supertile_tokens=1024,
        compute_capability=(8, 9),
    ) == (dsa_scratch.INDEXER_PAGED_ROUTE_TILED, None)


# =============================================================================
# 6. bf16_gemv TMA gate & paged/_controls use_selected_forward_fp8
# =============================================================================


def test_bf16_gemv_disables_tma_prefill_on_sm86(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sm86_device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(8, 6),
        sm_count=82,
        product_name="RTX 3090",
    )
    sm120_device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=170,
        product_name="RTX PRO 6000",
    )
    query = bf16_tuning.GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=32,
        in_features=4096,
        out_features=32768,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
    )

    assert bf16_tuning._prefill_eligible(query, sm86_device) is False
    assert bf16_tuning._prefill_eligible(query, sm120_device) is True
    assert bf16_tuning._prefill_eligible(query, None) is True

    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda ordinal: (8, 6) if ordinal == 1 else (12, 0),
    )
    assert bf16_tuning._device_supports_tma(1) is False
    assert bf16_tuning._device_supports_tma(torch.device("cuda", 1)) is False
    assert bf16_tuning._device_supports_tma(0) is True
    assert bf16_tuning._device_supports_tma(torch.device("cuda", 0)) is True
    assert bf16_tuning._device_supports_tma(None) is True

    with pytest.raises(ValueError, match="ineligible"):
        bf16_tuning.validate_config(
            query, bf16_tuning.GemvConfig(backend="prefill"), sm86_device
        )
    bf16_tuning.validate_config(
        query, bf16_tuning.GemvConfig(backend="prefill"), sm120_device
    )
    choices_sm86 = list(bf16_tuning.TUNING.choices(query, sm86_device))
    assert choices_sm86
    assert all(cfg.backend != "prefill" for _assignment, cfg in choices_sm86)
    assert bf16_tuning.default_config(query, sm86_device).backend != "prefill"


def test_use_selected_forward_fp8_respects_explicit_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        lambda: (_ for _ in ()).throw(AssertionError("ambient probe")),
    )
    sm86 = DeviceIdentity(
        vendor="nvidia", compute_capability=(8, 6), sm_count=82, product_name="RTX 3090"
    )
    sm89 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(8, 9),
        sm_count=128,
        product_name="RTX 4090",
    )
    sm90 = DeviceIdentity(
        vendor="nvidia", compute_capability=(9, 0), sm_count=132, product_name="H100"
    )
    sm100 = DeviceIdentity(
        vendor="nvidia", compute_capability=(10, 0), sm_count=148, product_name="B200"
    )
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=170,
        product_name="RTX PRO 6000",
    )
    sm121 = DeviceIdentity(
        vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="GB10"
    )
    common = dict(fp8_kv=True, head_dim=256, q_heads=16, kv_heads=1, enabled=True)
    assert paged_controls.use_selected_forward_fp8(**common, device=sm86) is False
    assert paged_controls.use_selected_forward_fp8(**common, device=sm89) is False
    assert paged_controls.use_selected_forward_fp8(**common, device=sm90) is False
    assert paged_controls.use_selected_forward_fp8(**common, device=sm100) is False
    assert paged_controls.use_selected_forward_fp8(**common, device=sm120) is True
    assert paged_controls.use_selected_forward_fp8(**common, device=sm121) is True
    assert paged_controls.use_selected_forward_fp8(**common, device=None) is True


# =============================================================================
# 7. Bit-exact CPU verification of software FP8 E4M3FN encode & decode formulas
# =============================================================================


def _ref_sw_f32_to_e4m3fn_u8(x: torch.Tensor) -> torch.Tensor:
    """CPU tensor mirror of b12x._lib.utils.fp8_sw.f32_to_e4m3fn_u8."""
    x = x.to(torch.float32)
    bits = x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (bits >> 24) & 0x80
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    clamped = torch.minimum(torch.abs(x), torch.tensor(448.0, dtype=torch.float32))
    cbits = clamped.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exp = (cbits >> 23) & 0xFF
    mant = cbits & 0x7FFFFF
    e_norm = exp - 120
    mant_hi = mant >> 20
    mant_rem = mant & 0xFFFFF
    round_up = (mant_rem > 0x80000) | ((mant_rem == 0x80000) & ((mant_hi & 1) != 0))
    m_norm = mant_hi + round_up.to(torch.int64)
    carry = m_norm >= 8
    e_norm = e_norm + carry.to(torch.int64)
    m_norm = torch.where(carry, torch.zeros_like(m_norm), m_norm)
    norm_u8 = torch.minimum(
        (((e_norm & 0xFFFFFFFF) << 3) | m_norm), torch.tensor(0x7E, dtype=torch.int64)
    )
    sub_scaled = clamped * 512.0
    sub_floor = torch.floor(sub_scaled)
    sub_frac = sub_scaled - sub_floor
    sub_i = sub_floor.to(torch.int64)
    sub_up = (sub_frac > 0.5) | ((sub_frac == 0.5) & ((sub_i & 1) != 0))
    sub_u8 = sub_i + sub_up.to(torch.int64)
    mag_u8 = torch.where(exp >= 121, norm_u8, sub_u8)
    out = torch.where(is_nan, torch.tensor(0x7F, dtype=torch.int64), mag_u8) | sign
    return out.to(torch.uint8)


def _ref_sw_e4m3fn_u8_to_bf16_u16(b: torch.Tensor) -> torch.Tensor:
    """CPU tensor mirror of packed._SW_FP8X4_TO_BF16X2X2_PTX decode per byte."""
    b_i64 = b.to(torch.int64)
    s = (b_i64 & 0x80) << 8
    em = b_i64 & 0x7F
    n = (em << 4) + 0x3C00
    f = em.to(torch.float32) * float.fromhex("0x1.0p-9")
    sub_r = (f.view(torch.int32).to(torch.int64) & 0xFFFFFFFF) >> 16
    r = torch.where(em < 8, sub_r, n)
    r = torch.where(em == 0x7F, torch.tensor(0x7FC0, dtype=torch.int64), r)
    return (r | s).to(torch.int32)


def test_software_fp8_encode_and_decode_bit_exact_cpu() -> None:
    # Exhaustive check over all 256 E4M3FN byte patterns.
    all_u8 = torch.arange(256, dtype=torch.uint8)
    all_fp8 = all_u8.view(torch.float8_e4m3fn)
    all_f32 = all_fp8.to(torch.float32)

    # Round-trip encode matches all 256 E4M3FN bytes bit-for-bit.
    encoded = _ref_sw_f32_to_e4m3fn_u8(all_f32)
    assert torch.equal(encoded, all_u8)

    # Midpoints, subnormal->normal carry boundary (7.5 * 2^-9 -> 0x08), saturation, signed zeros, NaN.
    edge_vals = torch.tensor(
        [
            0.0,
            -0.0,
            0.5 * 2**-9,
            1.5 * 2**-9,
            2.5 * 2**-9,
            7.5 * 2**-9,
            -7.5 * 2**-9,
            1.0 + 1.0 / 16.0,
            1.0 + 3.0 / 16.0,
            447.0,
            448.0,
            1000.0,
            -1000.0,
            float("nan"),
        ],
        dtype=torch.float32,
    )
    edge_actual = _ref_sw_f32_to_e4m3fn_u8(edge_vals)
    edge_expected = (
        edge_vals.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    # Compare finite values bit-exact and NaN payload as E4M3FN NaN (0x7F / 0xFF).
    assert torch.equal(edge_actual[:-1], edge_expected[:-1])
    assert int(edge_actual[-1].item()) & 0x7F == 0x7F

    # Exhaustive decode check: _SW_FP8X4_TO_BF16X2X2_PTX matches torch E4M3FN -> BF16
    # bit-exact across all 254 finite values + positive NaN (0x7F), and preserves NaN for 0xFF.
    decoded_u16 = _ref_sw_e4m3fn_u8_to_bf16_u16(all_u8)
    expected_u16 = all_fp8.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    assert torch.equal(decoded_u16[:-1], expected_u16[:-1])
    assert int(decoded_u16[0xFF].item()) == 0xFFC0
    assert torch.isnan(decoded_u16[0xFF].to(torch.uint16).view(torch.bfloat16))


# =============================================================================
# 8. Offline CuTe-DSL & Triton compilation (real PTX/cubin emission on CPU)
# =============================================================================

_OFFLINE_COMPILE_WORKER = r"""
import json
import multiprocessing
import os
import sys
from dataclasses import dataclass
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

cfg = json.loads(sys.argv[1])
arch = tuple(cfg["arch"])

from b12x._lib import compile_pool, compiler
from b12x._lib.compile_plan import compile_only_launches

compile_pool._initialize_worker(
    0,
    arch,
    "00000000-0000-0000-0000-000000000000",
    f"Offline SM{arch[0]}{arch[1]}",
    cfg["sm_count"],
    cfg["smem"],
    cfg["smem"],
    multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
compiler._OFFLINE_CUTE_NO_JIT = True

@dataclass(frozen=True)
class _Ptr:
    dtype: torch.dtype
    def data_ptr(self):
        return 16

out = {}

if cfg["check_sm86_suite"]:
    from b12x.attention.dsa_indexer import glm_pool, kernel as dsa_kernel
    from b12x.attention.qsa import _fp8_block128_kv as qsa_kv

    # 1. Sm80PagedSupertileKernel (shared_pt=True and False)
    for shared_pt in (True, False):
        with FakeTensorMode(), compile_only_launches():
            dev = torch.device("cuda", 0)
            rows = 16
            q_fp8 = torch.empty((rows, 16, 128), dtype=torch.float8_e4m3fn, device=dev)
            weights = torch.empty((rows, 16), dtype=torch.float32, device=dev)
            index_k_cache = torch.empty((16, 64 * 132), dtype=torch.uint8, device=dev)
            seqlens = torch.empty((rows,), dtype=torch.int32, device=dev)
            active_width = torch.empty((1,), dtype=torch.int32, device=dev)
            tile_logits = torch.empty((16 * 1024,), dtype=torch.float32, device=dev)
            pt = torch.empty((1 if shared_pt else rows, 16), dtype=torch.int32, device=dev)
            dsa_kernel._run_paged_tiled_logits_kernel_common(
                q_fp8=q_fp8,
                weights=weights,
                index_k_cache=index_k_cache,
                real_page_table=pt,
                seqlens_per_query=seqlens,
                active_width=active_width,
                tile_logits=tile_logits,
                page_size=64,
                tile_block_q=16,
                tile_block_k=512,
                preinitialize_tile_logits=False,
                output_width_tokens=1024,
                supertile=True,
                stream_scorer=True,
            )

    # 2. GLM pool Triton kernels with store_u8=True
    glm_cubins = {}
    for mode in ("quantize", "decode", "prefill"):
        q = glm_pool.PoolQuery(
            mode=mode,
            rows=16,
            requests=2 if mode != "quantize" else 0,
            strides=(64 * 132, 2 * 4 * 128, 4 * 128, 128, 128, 128, 128)
            if mode != "quantize"
            else (),
        )
        payload = glm_pool._CONTRACT.encode_query(q)
        progs = glm_pool.compile_pool(payload, 0, store_u8=True)
        glm_cubins[mode] = sum(len(p.asm.get("cubin", b"")) for p in progs)
    out["glm_cubins"] = glm_cubins

    # 3. QSA FP8 block128 KV writer with SOFTWARE_FP8=True
    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        key = torch.empty((16, 4, 256), dtype=torch.bfloat16, device=dev)
        value = torch.empty((16, 4, 256), dtype=torch.bfloat16, device=dev)
        k_cache = torch.empty((4, 64, 4, 256), dtype=torch.float8_e4m3fn, device=dev)
        v_cache = torch.empty((4, 64, 4, 256), dtype=torch.float8_e4m3fn, device=dev)
        k_scales = torch.empty((4, 64, 4, 2), dtype=torch.float32, device=dev)
        v_scales = torch.empty((4, 64, 4, 2), dtype=torch.float32, device=dev)
        slots = torch.empty((16,), dtype=torch.int64, device=dev)
        grid, args, kwargs = qsa_kv._kernel_args(
            key, value, k_cache, v_cache, k_scales, v_scales, slots, 1e-12
        )
    assert kwargs["SOFTWARE_FP8"] is True
    warm_args = tuple(_Ptr(a.dtype) if isinstance(a, torch.Tensor) else a for a in args)
    compiled_kv = qsa_kv._write_fp8_block128_kv_kernel.warmup(*warm_args, **kwargs, grid=grid)
    out["qsa_kv_cubin"] = len(compiled_kv.asm.get("cubin", b""))

# 4. Selected-forward FP8 block128 (must disable SM120 MXFP8 MMA on < SM120)
from b12x.attention.paged import _selected_forward as sf

with FakeTensorMode():
    dev = torch.device("cuda", 0)
    q = torch.empty((2, 16, 256), dtype=torch.bfloat16, device=dev)
    kc = torch.empty((8, 64, 1, 256), dtype=torch.float8_e4m3fn, device=dev)
    vc = torch.empty((8, 64, 1, 256), dtype=torch.float8_e4m3fn, device=dev)
    ks = torch.empty((8, 64, 1, 2), dtype=torch.float32, device=dev)
    vs = torch.empty((8, 64, 1, 2), dtype=torch.float32, device=dev)
    req = torch.empty((2,), dtype=torch.int32, device=dev)
    key, _fn = sf._compile(
        query=q,
        key_cache=kc,
        value_cache=vc,
        request_ids=req,
        direct_output=True,
        return_lse=False,
        kv_warps=2,
        selected_forward_fp8=True,
        selection_width=2048,
        key_scales=ks,
        value_scales=vs,
    )
out["selected_forward_use_fp8_tc"] = key[-3]

cache_root = os.environ["B12X_COMPILE_CACHE_DIR"]
o_files = []
for root, _, filenames in os.walk(cache_root):
    for fn in filenames:
        if fn.endswith(".o"):
            o_files.append(os.path.getsize(os.path.join(root, fn)))
out["cute_o_sizes"] = sorted(o_files)
print(json.dumps(out))
"""


@pytest.mark.parametrize(
    "arch,sm_count,check_sm86_suite,expected_o_count",
    [
        ((8, 6), 82, True, 3),
        ((8, 9), 128, False, 1),
    ],
)
def test_offline_compilation_emits_cubins_without_live_gpu(
    tmp_path: Path,
    arch: tuple[int, int],
    sm_count: int,
    check_sm86_suite: bool,
    expected_o_count: int,
) -> None:
    """Compile SM86/SM89 kernels end-to-end offline (CuTe + Triton -> cubin) with no GPU."""
    pytest.importorskip("triton")
    pytest.importorskip("cutlass")

    b12x_cache = tmp_path / "b12x_cache"
    triton_cache = tmp_path / "triton_cache"
    b12x_cache.mkdir()
    triton_cache.mkdir()

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["B12X_COMPILE_CACHE_DIR"] = str(b12x_cache)
    env["TRITON_CACHE_DIR"] = str(triton_cache)
    env["CUTE_DSL_ARCH"] = f"sm_{arch[0]}{arch[1]}"

    payload = json.dumps(
        {
            "arch": list(arch),
            "sm_count": sm_count,
            "smem": 101376,
            "check_sm86_suite": check_sm86_suite,
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", _OFFLINE_COMPILE_WORKER, payload],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["selected_forward_use_fp8_tc"] is False
    assert len(result["cute_o_sizes"]) == expected_o_count
    assert all(size > 0 for size in result["cute_o_sizes"])
    if check_sm86_suite:
        assert all(sz > 0 for sz in result["glm_cubins"].values())
        assert result["qsa_kv_cubin"] > 0

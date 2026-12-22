"""CPU contract tests for SM8x (Ampere/Ada) varlen attention default tiles."""

from __future__ import annotations

from dataclasses import replace

import pytest

from b12x.attention.varlen._tuning import (
    TUNING,
    VarlenAttentionConfig,
    VarlenAttentionQuery,
)
from b12x.preparation import DeviceIdentity

SM80 = DeviceIdentity("nvidia", (8, 0), 108, "NVIDIA A100")
SM86 = DeviceIdentity("nvidia", (8, 6), 82, "NVIDIA GeForce RTX 3090")
SM89 = DeviceIdentity("nvidia", (8, 9), 128, "NVIDIA GeForce RTX 4090")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

SM8X_DEVICES = [
    pytest.param(SM80, id="sm80"),
    pytest.param(SM86, id="sm86"),
    pytest.param(SM89, id="sm89"),
]

# (q_head_dim, v_head_dim, expected (tile_m, tile_n) on SM8x)
HEAD_DIMS = [
    pytest.param(64, 64, (64, 32), id="d64"),
    pytest.param(72, 72, (64, 32), id="d72"),
    pytest.param(128, 128, (64, 32), id="d128"),
    pytest.param(192, 128, (64, 32), id="d192x128"),
    pytest.param(256, 256, (64, 16), id="d256"),
]


def _query(
    *,
    variant: str = "varlen",
    dtype: str = "bfloat16",
    causal: bool = True,
    batch_size: int = 1,
    q_heads: int = 16,
    kv_heads: int = 16,
    q_head_dim: int = 128,
    v_head_dim: int = 128,
    query_rows: int | None = None,
    kv_rows: int | None = None,
    max_seqlen_q: int = 2048,
    max_seqlen_k: int = 2048,
    math_mode: str = "flash",
    window_size_left: int = -1,
    window_size_right: int = -1,
    block_sparse: bool = False,
    block_tile_m: int = 0,
    block_tile_n: int = 0,
    autotune_effort: str = "default",
) -> VarlenAttentionQuery:
    return VarlenAttentionQuery(
        variant=variant,
        dtype=dtype,
        causal=causal,
        batch_size=batch_size,
        q_heads=q_heads,
        kv_heads=kv_heads,
        q_head_dim=q_head_dim,
        v_head_dim=v_head_dim,
        query_rows=batch_size * max_seqlen_q if query_rows is None else query_rows,
        kv_rows=batch_size * max_seqlen_k if kv_rows is None else kv_rows,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        math_mode=math_mode,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        block_sparse=block_sparse,
        block_tile_m=block_tile_m,
        block_tile_n=block_tile_n,
        autotune_effort=autotune_effort,
    )


def _assert_contract(
    query: VarlenAttentionQuery,
    device: DeviceIdentity | None,
) -> VarlenAttentionConfig:
    TUNING.validate_query(query, device)
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    TUNING.parameter_space(query, device).validate(TUNING.config_payload(cfg))
    for effort in ("off", "default", "audit"):
        active = replace(query, autotune_effort=effort)
        choices = {cand for _, cand in TUNING.choices(active, device)}
        assert cfg in choices, (effort, device, query, cfg)
        if effort == "off":
            assert choices == {cfg}
    return cfg


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
@pytest.mark.parametrize(("dq", "dv", "want_tile"), HEAD_DIMS)
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "noncausal"])
@pytest.mark.parametrize("variant", ["varlen", "batched"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_sm8x_default_tiles(device, dq, dv, want_tile, causal, variant, dtype):
    query = _query(
        variant=variant,
        dtype=dtype,
        causal=causal,
        batch_size=2,
        q_head_dim=dq,
        v_head_dim=dv,
        max_seqlen_q=1024,
        max_seqlen_k=1024,
    )
    cfg = _assert_contract(query, device)
    assert (cfg.tile_m, cfg.tile_n) == want_tile


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
@pytest.mark.parametrize(("dq", "dv", "want_tile"), HEAD_DIMS)
def test_sm8x_default_tiles_eager_bf16(device, dq, dv, want_tile):
    query = _query(
        dtype="bfloat16",
        causal=False,
        math_mode="eager_bf16",
        q_head_dim=dq,
        v_head_dim=dv,
    )
    cfg = _assert_contract(query, device)
    assert (cfg.tile_m, cfg.tile_n) == want_tile


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
@pytest.mark.parametrize(
    ("max_seqlen_q", "max_seqlen_k"),
    [(1, 4096), (64, 64), (4096, 4096)],
)
def test_sm8x_default_tiles_independent_of_seqlen(device, max_seqlen_q, max_seqlen_k):
    for dq, dv, want_tile in ((128, 128, (64, 32)), (256, 256, (64, 16))):
        query = _query(
            q_head_dim=dq,
            v_head_dim=dv,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
        )
        cfg = _assert_contract(query, device)
        assert (cfg.tile_m, cfg.tile_n) == want_tile


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
def test_sm8x_block_sparse_honors_block_tile(device):
    query = _query(
        block_sparse=True,
        block_tile_m=64,
        block_tile_n=64,
        q_head_dim=128,
        v_head_dim=128,
    )
    cfg = TUNING.default_config(query, device)
    assert (cfg.tile_m, cfg.tile_n) == (64, 64)


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
def test_sm8x_unsupported_head_dim_raises(device):
    query = _query(q_head_dim=160, v_head_dim=160)
    with pytest.raises(ValueError, match="unsupported contiguous head_dim=160"):
        TUNING.default_config(query, device)


# Expected defaults on non-SM8x targets, pinned from the pre-SM8x behavior.
# Keys: (q_head_dim, v_head_dim, causal) for a 2048x2048 BF16 flash query.
_UNCHANGED = {
    "sm120": {
        (64, 64, True): (128, 128),
        (64, 64, False): (128, 128),
        (72, 72, True): (128, 64),
        (72, 72, False): (128, 64),
        (128, 128, True): (128, 64),
        (128, 128, False): (128, 64),
        (192, 128, True): (128, 64),
        (192, 128, False): (128, 64),
        (256, 256, True): (64, 32),
        (256, 256, False): (64, 48),
    },
    "sm121": {
        (64, 64, True): (128, 64),
        (64, 64, False): (128, 128),
        (72, 72, True): (128, 64),
        (72, 72, False): (128, 128),
        (128, 128, True): (128, 64),
        (128, 128, False): (128, 64),
        (192, 128, True): (128, 48),
        (192, 128, False): (128, 64),
        (256, 256, True): (64, 64),
        (256, 256, False): (64, 48),
    },
}
_UNCHANGED["none"] = _UNCHANGED["sm120"]
_UNCHANGED_DEVICES = {"sm120": SM120, "sm121": SM121, "none": None}


@pytest.mark.cpu_only
@pytest.mark.parametrize("target", ["sm120", "sm121", "none"])
@pytest.mark.parametrize(
    ("dq", "dv", "causal"),
    list(_UNCHANGED["sm120"]),
)
def test_non_sm8x_defaults_unchanged(target, dq, dv, causal):
    device = _UNCHANGED_DEVICES[target]
    query = _query(q_head_dim=dq, v_head_dim=dv, causal=causal)
    cfg = _assert_contract(query, device)
    assert (cfg.tile_m, cfg.tile_n) == _UNCHANGED[target][(dq, dv, causal)]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("cap", "sm_count", "want_sm8x"),
    [
        pytest.param((8, 0), 108, True, id="sm80"),
        pytest.param((8, 6), 82, True, id="sm86"),
        pytest.param((8, 7), 16, False, id="sm87"),
        pytest.param((8, 9), 128, True, id="sm89"),
        pytest.param((12, 0), 188, False, id="sm120"),
        pytest.param((12, 1), 48, False, id="sm121"),
    ],
)
def test_is_sm8x_target_respects_offline_compile_target_without_cuda(
    monkeypatch, cap, sm_count, want_sm8x
):
    cutlass = pytest.importorskip("cutlass")
    torch = pytest.importorskip("torch")
    from b12x._lib import compiler, gating
    from b12x.attention._shared.contiguous import forward
    from b12x.attention.varlen import _tuning

    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    compiler._configure_offline_compile_target(0, cap, sm_count)

    assert gating.is_sm8x_arch(cap) is want_sm8x
    assert (
        _tuning._is_sm8x_device(DeviceIdentity("nvidia", cap, sm_count, "test"))
        is want_sm8x
    )
    assert compiler.current_compile_arch_key() == ("cuda", cap, sm_count)
    assert compiler.is_sm8x_compile_target() is want_sm8x
    assert forward._is_sm8x_target() is want_sm8x

    kernel = forward.ContiguousAttentionForwardKernel(
        cutlass.BFloat16,
        head_dim=128,
        pack_gqa=True,
    )
    assert kernel._use_sm8x_cpasync is want_sm8x
    assert kernel.pack_gqa is (not want_sm8x)


@pytest.mark.cpu_only
def test_sm8x_kernel_rejects_multi_stage(monkeypatch):
    cutlass = pytest.importorskip("cutlass")
    torch = pytest.importorskip("torch")
    from b12x._lib import compiler
    from b12x.attention._shared.contiguous import forward

    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    compiler._configure_offline_compile_target(0, (8, 6), 82)
    with pytest.raises(ValueError, match="num_stages=1"):
        forward.ContiguousAttentionForwardKernel(
            cutlass.BFloat16, head_dim=128, num_stages=2
        )

    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    compiler._configure_offline_compile_target(0, (12, 0), 188)
    kernel = forward.ContiguousAttentionForwardKernel(
        cutlass.BFloat16, head_dim=128, num_stages=2
    )
    assert kernel.num_stages == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype_name", ["BFloat16", "Float16"])
@pytest.mark.parametrize("head_dim", [64, 72, 128, 192, 256])
@pytest.mark.parametrize("tile_rows", [16, 32, 48, 64, 80, 128])
def test_sm8x_make_tiled_copy_supported_dims_and_non_pow2_tiles(
    monkeypatch, dtype_name, head_dim, tile_rows
):
    cutlass = pytest.importorskip("cutlass")
    torch = pytest.importorskip("torch")
    from b12x._lib import compiler
    from b12x.attention._shared.contiguous import forward

    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    compiler._configure_offline_compile_target(0, (8, 6), 82)

    dtype = getattr(cutlass, dtype_name)
    kernel = forward.ContiguousAttentionForwardKernel(dtype, head_dim=head_dim)
    kernel.num_mma_threads = kernel.num_compute_warps * kernel.num_threads_per_warp

    from cutlass._mlir import ir

    with ir.Context() as ctx, ir.Location.unknown(ctx):
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            tiled_copy, copy_threads = kernel._make_sm8x_tiled_copy(
                tile_rows, kernel.tile_hdim
            )
    assert 1 <= copy_threads <= kernel.num_mma_threads
    assert tiled_copy.size == copy_threads

    # Recompute expected 128-bit vector coverage bounds and verify exact divisibility.
    vec_cols = kernel.tile_hdim // (128 // dtype.width)
    t_cols = 1
    while (t_cols * 2) <= 16 and vec_cols % (t_cols * 2) == 0:
        t_cols *= 2
    t_rows = copy_threads // t_cols
    assert copy_threads == t_rows * t_cols
    assert vec_cols % t_cols == 0
    assert tile_rows % t_rows == 0


def _disable_live_green_ctx_probe(monkeypatch) -> None:
    import sys

    for name in (
        "b12x._lib.utils.device",
        "flashinfer.experimental.b12x._lib.utils.device",
    ):
        dev_mod = sys.modules.get(name)
        if dev_mod is not None:
            monkeypatch.setattr(
                dev_mod, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
            )
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        monkeypatch.setattr(torch_mod.cuda, "is_initialized", lambda: False)


@pytest.mark.cpu_only
def test_compile_attention_program_cache_isolates_arch_and_device(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    pytest.importorskip("cutlass")
    torch = pytest.importorskip("torch")
    from b12x._lib import compiler
    from b12x.attention._shared.contiguous import api as contig_api

    _disable_live_green_ctx_probe(monkeypatch)
    contig_api.clear_attention_caches()
    calls: list[tuple[str, bool, tuple[object, ...] | None]] = []

    def fake_compile(launch, *args, **kwargs):
        del args, kwargs
        entry = (
            type(launch).__name__,
            compiler.is_sm8x_compile_target(),
            compiler.current_compile_arch_key(),
        )
        calls.append(entry)
        return SimpleNamespace(entry=entry)

    monkeypatch.setattr(contig_api, "b12x_compile", fake_compile)
    monkeypatch.setattr(contig_api, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(contig_api, "attach_programs", lambda plan, _prog: plan)
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    try:
        # 1. Direct _compile_attention / _compile_varlen_attention under offline SM120 vs SM86.
        compiler._configure_offline_compile_target(0, (12, 0), 188)
        batched_sm120 = contig_api._compile_attention(
            (1, 64, 4, 128),
            (1, 64, 4, 128),
            (1, 64, 4, 128),
            torch.bfloat16,
            True,
            -1,
            -1,
            False,
            64,
            32,
        )
        assert (
            contig_api._compile_attention(
                (1, 64, 4, 128),
                (1, 64, 4, 128),
                (1, 64, 4, 128),
                torch.bfloat16,
                True,
                -1,
                -1,
                False,
                64,
                32,
            )
            is batched_sm120
        )
        varlen_sm120 = contig_api._compile_varlen_attention(
            (64, 4, 128),
            (64, 4, 128),
            (64, 4, 128),
            (2,),
            (2,),
            torch.bfloat16,
            True,
            -1,
            -1,
            False,
            64,
            64,
            64,
            32,
        )

        monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
        monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
        compiler._configure_offline_compile_target(0, (8, 6), 82)
        batched_sm86 = contig_api._compile_attention(
            (1, 64, 4, 128),
            (1, 64, 4, 128),
            (1, 64, 4, 128),
            torch.bfloat16,
            True,
            -1,
            -1,
            False,
            64,
            32,
        )
        varlen_sm86 = contig_api._compile_varlen_attention(
            (64, 4, 128),
            (64, 4, 128),
            (64, 4, 128),
            (2,),
            (2,),
            torch.bfloat16,
            True,
            -1,
            -1,
            False,
            64,
            64,
            64,
            32,
        )
        assert batched_sm86 is not batched_sm120
        assert varlen_sm86 is not varlen_sm120
        assert batched_sm120.entry[1] is False
        assert batched_sm86.entry[1] is True
        assert varlen_sm120.entry[1] is False
        assert varlen_sm86.entry[1] is True

        # 2. Heterogeneous device_index selection in _get_attention_plan / _get_varlen_attention_plan.
        contig_api.clear_attention_caches()
        monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
        monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
        current_dev = {"idx": 0}
        props_by_dev = {
            0: SimpleNamespace(major=12, minor=0, multi_processor_count=188),
            1: SimpleNamespace(major=8, minor=6, multi_processor_count=82),
        }

        @contextmanager
        def fake_cuda_device(index):
            prev = current_dev["idx"]
            current_dev["idx"] = int(index)
            try:
                yield
            finally:
                current_dev["idx"] = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: current_dev["idx"])
        monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda idx: props_by_dev[int(idx)]
        )

        # Current device stays 0 (SM120) while planning for device 1 (SM86).
        plan_dev0 = contig_api._get_varlen_attention_plan(
            (64, 4, 128),
            (64, 4, 128),
            (64, 4, 128),
            (2,),
            (2,),
            0,
            torch.bfloat16,
            True,
            -1,
            -1,
            False,
            64,
            64,
            64,
            32,
        )
        plan_dev1 = contig_api._get_varlen_attention_plan(
            (64, 4, 128),
            (64, 4, 128),
            (64, 4, 128),
            (2,),
            (2,),
            1,
            torch.bfloat16,
            True,
            -1,
            -1,
            False,
            64,
            64,
            64,
            32,
        )
        assert current_dev["idx"] == 0
        assert plan_dev0.compiled.entry == (
            "_VarlenAttentionForwardLaunch",
            False,
            ("cuda", (12, 0), 188),
        )
        assert plan_dev1.compiled.entry == (
            "_VarlenAttentionForwardLaunch",
            True,
            ("cuda", (8, 6), 82),
        )
    finally:
        contig_api.clear_attention_caches()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("cap", "want_varlen", "want_default"),
    [
        pytest.param((8, 0), True, False, id="sm80"),
        pytest.param((8, 6), True, False, id="sm86"),
        pytest.param((8, 9), True, False, id="sm89"),
        pytest.param((12, 0), True, True, id="sm120"),
        pytest.param((12, 1), True, True, id="sm121"),
        pytest.param((7, 5), False, False, id="sm75"),
        pytest.param((8, 7), False, False, id="sm87"),
        pytest.param(None, False, False, id="no-cuda"),
    ],
)
def test_varlen_is_supported_and_meta_archs_include_sm8x(
    monkeypatch, cap, want_varlen, want_default
):
    from b12x._lib import gating
    from b12x.attention import varlen

    assert varlen.META.archs == ("sm80", "sm86", "sm89", "sm120a", "sm121a")
    monkeypatch.setattr(gating, "get_compute_capability", lambda _device=None: cap)
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda *_a, **_kw: True)

    assert varlen.is_supported() is want_varlen
    assert gating.default_is_supported() is want_default

    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda *_a, **_kw: False)
    assert varlen.is_supported() is False

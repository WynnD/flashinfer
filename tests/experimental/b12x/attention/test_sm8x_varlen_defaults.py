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

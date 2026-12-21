"""CPU contract tests for SM8x (Ampere/Ada) blended blockscaled GEMM defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest

from b12x.gemm.blockscaled._tuning import (
    TUNING,
    BlockscaledConfig,
    BlockscaledQuery,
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

RECIPES = ["q8_0", "mxfp4", "nvfp4", "mxfp8"]


def _query(
    *,
    recipe: str,
    num_tokens: int,
    in_features: int = 4096,
    out_features: int = 4096,
    activation_mode: str = "auto",
    activation_scale_available: bool = False,
    autotune_effort: str = "default",
    source_activation: str = "identity",
) -> BlockscaledQuery:
    return BlockscaledQuery(
        recipe=recipe,
        num_tokens=num_tokens,
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
        activation_mode=activation_mode,
        activation_scale_available=activation_scale_available,
        autotune_effort=autotune_effort,
        source_activation=source_activation,
    )


def _assert_contract(
    query: BlockscaledQuery,
    device: DeviceIdentity | None,
) -> BlockscaledConfig:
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
@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("num_tokens", [1, 8, 32])
def test_sm8x_small_m_selects_tc_gemv(device, recipe, num_tokens):
    query = _query(recipe=recipe, num_tokens=num_tokens)
    cfg = _assert_contract(query, device)
    assert cfg.mode == "a16"
    assert cfg.a16_backend == "tc_gemv"


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("num_tokens", [33, 64, 512, 2048])
def test_sm8x_large_m_selects_sm8x_gemm(device, recipe, num_tokens):
    query = _query(recipe=recipe, num_tokens=num_tokens)
    cfg = _assert_contract(query, device)
    assert cfg == BlockscaledConfig(
        mode="a16",
        tile_m=64,
        tile_n=128,
        tile_k=64,
        split_k=1,
        mma_warps=8,
        a16_backend="sm8x_gemm",
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
@pytest.mark.parametrize("recipe", RECIPES)
def test_sm8x_search_space_excludes_sm120_tma_and_quantized(device, recipe):
    for num_tokens in (8, 512):
        query = _query(
            recipe=recipe,
            num_tokens=num_tokens,
            activation_scale_available=(recipe == "nvfp4"),
            autotune_effort="audit",
        )
        choices = [cand for _, cand in TUNING.choices(query, device)]
        assert choices
        for cand in choices:
            assert cand.mode == "a16"
            assert cand.a16_backend in ("tc_gemv", "sm8x_gemm")


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", [SM120, SM121, None], ids=["sm120", "sm121", "none"])
@pytest.mark.parametrize("recipe", RECIPES)
def test_non_sm8x_rejects_sm8x_gemm_and_keeps_contract(device, recipe):
    query = _query(
        recipe=recipe,
        num_tokens=512,
        activation_scale_available=(recipe == "nvfp4"),
    )
    with pytest.raises(ValueError, match="SM8x GEMM backend is ineligible"):
        TUNING.validate_config(
            query,
            BlockscaledConfig(
                mode="a16",
                tile_m=64,
                tile_n=128,
                tile_k=64,
                split_k=1,
                mma_warps=8,
                a16_backend="sm8x_gemm",
            ),
            device,
        )
    cfg = TUNING.default_config(query, device)
    assert cfg.a16_backend != "sm8x_gemm"
    assert TUNING.candidate_contract_version == 85


@pytest.mark.cpu_only
@pytest.mark.parametrize("recipe", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("device", [SM80, SM86, SM89], ids=["sm80", "sm86", "sm89"])
def test_sm8x_swiglu_bf16_large_m_uses_sm8x_gemm(
    recipe: str, device: DeviceIdentity
) -> None:
    """SM8x routes M>32 swiglu_bf16 projections through sm8x_gemm with activation staging."""
    q = _query(
        recipe=recipe,
        num_tokens=256,
        out_features=1024,
        in_features=2048,
        source_activation="swiglu_bf16",
    )
    cfg = TUNING.default_config(q, device)
    assert cfg.mode == "a16"
    assert cfg.a16_backend == "sm8x_gemm"
    TUNING.validate_config(q, cfg, device)
    assert cfg in [c for _, c in TUNING.choices(q, device)]

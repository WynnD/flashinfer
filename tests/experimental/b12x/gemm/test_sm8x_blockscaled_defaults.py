"""CPU contract tests for SM8x (SM80/SM86/SM89) blended blockscaled GEMM defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest

from b12x.gemm.blockscaled import _mxfp8_tc_gemv, _nvfp4_tc_gemv
from b12x.gemm.blockscaled._tuning import (
    TUNING,
    BlockscaledConfig,
    BlockscaledQuery,
    _is_sm8x_device,
    sm8x_gemm_eligible,
)
from b12x.preparation import DeviceIdentity

SM80 = DeviceIdentity("nvidia", (8, 0), 108, "NVIDIA A100")
SM86 = DeviceIdentity("nvidia", (8, 6), 82, "NVIDIA GeForce RTX 3090")
SM87 = DeviceIdentity("nvidia", (8, 7), 16, "NVIDIA Jetson Orin")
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
    padded_in_features: int | None = None,
    out_features: int = 4096,
    activation_mode: str = "auto",
    activation_scale_available: bool = False,
    source_contiguous: bool = True,
    source_aligned: bool = True,
    workspace_nbytes: int | None = None,
    autotune_effort: str = "default",
    source_activation: str = "identity",
) -> BlockscaledQuery:
    return BlockscaledQuery(
        recipe=recipe,
        num_tokens=num_tokens,
        in_features=in_features,
        padded_in_features=(
            in_features if padded_in_features is None else padded_in_features
        ),
        out_features=out_features,
        activation_mode=activation_mode,
        activation_scale_available=activation_scale_available,
        source_contiguous=source_contiguous,
        source_aligned=source_aligned,
        workspace_nbytes=workspace_nbytes,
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
        if _is_sm8x_device(device):
            for cand in choices:
                assert cand.mode == "a16"
                assert cand.a16_backend in ("tc_gemv", "sm8x_gemm")
                TUNING.validate_config(active, cand, device)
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
    assert TUNING.candidate_contract_version == 87


@pytest.mark.cpu_only
@pytest.mark.parametrize("recipe", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("device", SM8X_DEVICES)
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
    cfg = _assert_contract(q, device)
    assert cfg.mode == "a16"
    assert cfg.a16_backend == "sm8x_gemm"


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
@pytest.mark.parametrize("recipe", RECIPES)
def test_sm8x_rejects_out_features_not_multiple_of_8(device, recipe):
    q = _query(recipe=recipe, num_tokens=512, out_features=100)
    assert not sm8x_gemm_eligible(q, device)
    with pytest.raises(ValueError, match="no eligible backend"):
        TUNING.validate_query(q, device)
    with pytest.raises(ValueError, match="SM8x GEMM backend is ineligible"):
        TUNING.validate_config(
            q,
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


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
@pytest.mark.parametrize("recipe", ["mxfp4", "nvfp4", "mxfp8"])
@pytest.mark.parametrize("num_tokens", [8, 48])
def test_sm8x_padded_k_falls_back_to_tc_gemv_without_sm120_leaks(
    device, recipe, num_tokens
):
    q = _query(
        recipe=recipe,
        num_tokens=num_tokens,
        in_features=4080,
        padded_in_features=4096,
        out_features=4096,
        activation_scale_available=(recipe == "nvfp4"),
    )
    assert not sm8x_gemm_eligible(q, device)
    cfg = _assert_contract(q, device)
    assert cfg.mode == "a16"
    assert cfg.a16_backend == "tc_gemv"


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
@pytest.mark.parametrize("recipe", ["mxfp4", "nvfp4", "mxfp8"])
def test_sm8x_tight_workspace_falls_back_to_tc_gemv_without_leaks(device, recipe):
    q = _query(
        recipe=recipe,
        num_tokens=48,
        out_features=4096,
        workspace_nbytes=0,
        activation_scale_available=(recipe == "nvfp4"),
    )
    cfg = _assert_contract(q, device)
    if recipe == "mxfp8":
        assert cfg.a16_backend == "sm8x_gemm"
    else:
        assert not sm8x_gemm_eligible(q, device)
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.split_k == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
def test_sm8x_rejects_quantized_and_unserviceable_queries(device):
    for recipe in ("mxfp4", "nvfp4", "mxfp8"):
        q_quant = _query(
            recipe=recipe,
            num_tokens=512,
            activation_mode="quantized",
            activation_scale_available=(recipe == "nvfp4"),
        )
        with pytest.raises(ValueError, match="SM120/SM121"):
            TUNING.validate_query(q_quant, device)

        q_auto = _query(
            recipe=recipe,
            num_tokens=512,
            activation_scale_available=(recipe == "nvfp4"),
        )
        with pytest.raises(ValueError, match="SM120/SM121"):
            TUNING.validate_config(q_auto, BlockscaledConfig(mode="quantized"), device)

        q_padded_large = _query(
            recipe=recipe,
            num_tokens=512,
            in_features=4080,
            padded_in_features=4096,
        )
        with pytest.raises(ValueError, match="no eligible backend"):
            TUNING.validate_query(q_padded_large, device)

    q_tight_swiglu = _query(
        recipe="mxfp8",
        num_tokens=64,
        in_features=2048,
        out_features=1024,
        source_activation="swiglu_bf16",
        workspace_nbytes=0,
    )
    with pytest.raises(ValueError, match="no eligible backend"):
        TUNING.validate_query(q_tight_swiglu, device)


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
@pytest.mark.parametrize("num_tokens,out_features", [(512, 4096), (48, 512)])
def test_sm8x_explicit_mxfp4_a16_large_m_uses_sm8x_gemm(
    device, num_tokens, out_features
):
    q = _query(
        recipe="mxfp4",
        num_tokens=num_tokens,
        out_features=out_features,
        activation_mode="a16",
    )
    cfg = _assert_contract(q, device)
    assert cfg.mode == "a16"
    assert cfg.a16_backend == "sm8x_gemm"


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", SM8X_DEVICES)
def test_sm8x_rejects_explicit_dsmem_and_pdl(device, monkeypatch):
    for recipe in ("mxfp8", "nvfp4", "mxfp4"):
        q = _query(recipe=recipe, num_tokens=8, in_features=4096, out_features=1024)
        for sk in (2, 4, 8):
            bad = BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=16,
                tile_k=64,
                split_k=sk,
                mma_warps=4,
                a16_backend="tc_gemv",
                tc_gemv_dsmem=True,
            )
            with pytest.raises(ValueError, match=f"invalid {recipe.upper()} TC-GEMV"):
                TUNING.validate_config(q, bad, device)
            ok_false = replace(bad, tc_gemv_dsmem=False)
            TUNING.validate_config(q, ok_false, device)

    q_gemm = _query(recipe="nvfp4", num_tokens=512, in_features=4096, out_features=4096)
    with pytest.raises(ValueError, match="invalid SM8x GEMM configuration"):
        TUNING.validate_config(
            q_gemm,
            BlockscaledConfig(
                mode="a16",
                tile_m=64,
                tile_n=128,
                tile_k=64,
                split_k=1,
                mma_warps=8,
                a16_backend="sm8x_gemm",
                tc_gemv_evict_ck128=True,
            ),
            device,
        )

    with pytest.raises(ValueError, match="use_dsmem=True"):
        _mxfp8_tc_gemv.MXFP8MultiRowTCGemvKernel(
            256, 256, 256, 1, split_k=2, use_dsmem=True, sm8x=True
        )
    with pytest.raises(ValueError, match="use_pdl=True"):
        _mxfp8_tc_gemv.MXFP8MultiRowTCGemvKernel(
            256, 256, 256, 1, split_k=1, use_pdl=True, sm8x=True
        )
    with pytest.raises(ValueError, match="use_dsmem=True"):
        _nvfp4_tc_gemv.NVFP4MultiRowTCGemvKernel(
            256, 256, 256, 1, split_k=2, use_dsmem=True, sm8x=True
        )
    with pytest.raises(ValueError, match="use_pdl=True"):
        _nvfp4_tc_gemv.NVFP4MultiRowTCGemvKernel(
            256, 256, 256, 1, split_k=1, use_pdl=True, sm8x=True
        )

    monkeypatch.setattr(_mxfp8_tc_gemv, "is_sm8x_target", lambda _ordinal=None: True)
    monkeypatch.setattr(_nvfp4_tc_gemv, "is_sm8x_target", lambda _ordinal=None: True)
    with pytest.raises(ValueError, match="DSMEM"):
        _mxfp8_tc_gemv.compile_mxfp8_tc_gemv(0, 256, 256, 256, 8, 2, 4, use_dsmem=True)
    with pytest.raises(ValueError, match="use_pdl=True"):
        _mxfp8_tc_gemv.compile_mxfp8_tc_gemv(0, 256, 256, 256, 8, 1, 4, use_pdl=True)
    with pytest.raises(ValueError, match="DSMEM"):
        _mxfp8_tc_gemv.compile_mxfp8_tc_gemv_rope(
            0, 256, 256, 256, 8, 2, 4, head_dim=128, use_dsmem=True
        )
    with pytest.raises(ValueError, match="DSMEM"):
        _nvfp4_tc_gemv.compile_nvfp4_tc_gemv(0, 256, 256, 256, 8, 2, 4, use_dsmem=True)
    with pytest.raises(ValueError, match="use_pdl=True"):
        _nvfp4_tc_gemv.compile_nvfp4_tc_gemv(0, 256, 256, 256, 8, 1, 4, use_pdl=True)


@pytest.mark.cpu_only
def test_sm8x_device_filter_matches_only_sm80_sm86_sm89():
    assert _is_sm8x_device(SM80)
    assert _is_sm8x_device(SM86)
    assert _is_sm8x_device(SM89)
    assert not _is_sm8x_device(SM87)
    assert not _is_sm8x_device(SM120)
    assert not _is_sm8x_device(SM121)
    assert not _is_sm8x_device(None)

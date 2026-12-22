"""SM80/SM86/SM89 contract and numerical parity tests for W4A16 NVFP4/MXFP4 MoE."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flashinfer.experimental.b12x._lib.intrinsics.reference import swizzle_block_scale
from flashinfer.experimental.b12x.moe import fused_moe
from flashinfer.experimental.b12x.moe._shared.kernels.w4a16.kernel.direct import (
    MoEMicroKernelW4A16SmallMDirect,
)
from flashinfer.experimental.b12x.moe._shared.kernels.w4a16.kernel.gemm import (
    W4A16GemmKernel,
)
from flashinfer.experimental.b12x.moe.fused_moe._tuning import (
    MoeDecodeQuery,
    _default_config,
    _tuning_parameters,
)
from flashinfer.experimental.b12x.preparation import DeviceIdentity, FrozenMapping


_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _require_sm8x_or_newer_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        pytest.skip(f"requires SM80+, found SM{major}x")


def _make_multi_query(
    *,
    quant_modes: tuple[str, ...],
    source_format: str,
    scale_format: str,
    w4a16_layout: str = "modelopt",
    num_tokens: int = 32,
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode="multi",
        quant_modes=quant_modes,
        source_format=source_format,
        activation="silu",
        io_dtype="bfloat16",
        num_experts=16,
        hidden_size=512,
        intermediate_size=256,
        top_k=2,
        num_tokens=num_tokens,
        routed_rows=num_tokens * 2,
        route_num_experts=16,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=("mma_packed", "source_native"),
        w4a16_weight_layout=w4a16_layout,
        w4a16_scale_format=scale_format,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(),
    )


def _dequant_fp4_matrix(
    packed: torch.Tensor,
    scales_unswizzled: torch.Tensor,
    global_scales: torch.Tensor | None,
    *,
    group_size: int,
    e8m0: bool,
) -> torch.Tensor:
    """Reference FP32 dequantization of [E, N, K//2] E2M1 weights."""
    lut = _E2M1_LUT.to(device=packed.device)
    lo = lut[(packed & 0x0F).to(torch.long)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        packed.shape[0], packed.shape[1], packed.shape[2] * 2
    )
    if e8m0:
        sf = torch.pow(2.0, scales_unswizzled.to(torch.float32) - 127.0)
    else:
        sf = scales_unswizzled.to(torch.float32)
    sf = sf.repeat_interleave(group_size, dim=-1)
    out = vals * sf
    if global_scales is not None:
        out = out * global_scales.to(torch.float32)[:, None, None]
    return out


def _reference_moe_silu(
    a: torch.Tensor,
    w13_f32: torch.Tensor,
    w2_f32: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    a_f32 = a.to(torch.float32)
    out = torch.zeros_like(a_f32)
    inter = w13_f32.shape[1] // 2
    for t in range(a.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k].item())
            w = float(topk_weights[t, k].item())
            gate_up = a_f32[t] @ w13_f32[e].T
            up, gate = gate_up[:inter], gate_up[inter:]
            hidden = F.silu(gate) * up
            out[t] += w * (hidden @ w2_f32[e].T)
    return out


@pytest.mark.parametrize(
    ("capability", "sm_count"),
    [((8, 0), 108), ((8, 6), 82), ((8, 9), 128)],
)
@pytest.mark.parametrize(
    ("quant_modes", "source_format", "scale_format"),
    [
        (("nvfp4", "w4a16"), "modelopt_nvfp4", "e4m3_k16"),
        (("w4a8_mx", "w4a16"), "fp4_e8m0_k32", "e8m0_k32"),
    ],
)
def test_multi_recipe_defaults_and_tuning_route_to_w4a16_on_sm8x(
    capability: tuple[int, int],
    sm_count: int,
    quant_modes: tuple[str, ...],
    source_format: str,
    scale_format: str,
) -> None:
    query = _make_multi_query(
        quant_modes=quant_modes,
        source_format=source_format,
        scale_format=scale_format,
    )
    device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=capability,
        sm_count=sm_count,
        product_name=f"Synthetic SM{capability[0]}{capability[1]}",
    )
    cfg = _default_config(query, device)
    assert cfg.backend == "w4a16"

    space = _tuning_parameters(query, device)
    backend_knob = next(knob for knob in space.knobs if knob.name == "backend")
    assert backend_knob.values == ("w4a16",)


def test_multi_recipe_preserves_non_a16_default_on_sm120() -> None:
    query = _make_multi_query(
        quant_modes=("nvfp4", "w4a16"),
        source_format="modelopt_nvfp4",
        scale_format="e4m3_k16",
    )
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=170,
        product_name="Synthetic SM120",
    )
    cfg = _default_config(query, sm120)
    assert cfg.backend != "w4a16"


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((8, 0), False),
        ((8, 6), False),
        ((8, 9), False),
        ((12, 0), True),
        ((12, 1), True),
    ],
)
def test_small_m_direct_micro_gated_off_below_sm120(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected: bool,
) -> None:
    monkeypatch.setattr(
        "flashinfer.experimental.b12x.moe._shared.kernels.w4a16.kernel.direct._w4a16_target_capability",
        lambda: capability,
    )
    assert (
        MoEMicroKernelW4A16SmallMDirect.is_supported(
            m=4,
            hidden_size=256,
            intermediate_size=256,
            topk=2,
            num_experts=4,
            scale_format="e4m3_k16",
        )
        is expected
    )


@pytest.mark.parametrize(
    ("capability", "expect_sm120_fp4", "expect_fp8_f16"),
    [
        ((8, 0), False, False),
        ((8, 6), False, False),
        ((8, 9), False, True),
        ((12, 0), True, True),
    ],
)
def test_w4a16_gemm_kernel_capability_flags_and_cache_key(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expect_sm120_fp4: bool,
    expect_fp8_f16: bool,
) -> None:
    monkeypatch.setattr(
        "flashinfer.experimental.b12x.moe._shared.kernels.w4a16.kernel.gemm._w4a16_target_capability",
        lambda: capability,
    )
    kernel = W4A16GemmKernel(
        size_m=32,
        size_n=256,
        size_k=256,
        num_experts=4,
        top_k=2,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=128,
        moe_block_size=16,
        max_m_blocks=8,
        element_dtype="bf16",
        weight_layout="modelopt",
        scale_format="e4m3_k16",
    )
    assert kernel.target_has_sm120_fp4_cvt is expect_sm120_fp4
    assert kernel.target_has_fp8_f16_cvt is expect_fp8_f16
    assert kernel.nrv2_native_bf16_cvt is False


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [4, 32])
def test_nvfp4_w4a16_mma_packed_numerical_parity_cuda(
    dtype: torch.dtype,
    num_tokens: int,
) -> None:
    _require_sm8x_or_newer_cuda()
    torch.manual_seed(20261222)

    from flashinfer.experimental.b12x.testing.reference.helpers import (
        make_tp_moe_fp4_binding,
    )

    num_experts, hidden_size, intermediate_size, topk = 4, 256, 256, 2
    a = (torch.randn(num_tokens, hidden_size, device="cuda") * 0.25).to(dtype)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    w13_sf_raw = (
        torch.rand(num_experts, 2 * intermediate_size, hidden_size // 16, device="cuda")
        * 0.25
        + 0.03125
    ).to(torch.float8_e4m3fn)
    w2_sf_raw = (
        torch.rand(num_experts, hidden_size, intermediate_size // 16, device="cuda")
        * 0.25
        + 0.03125
    ).to(torch.float8_e4m3fn)
    w13_alpha = (torch.rand(num_experts, device="cuda") * 0.1 + 0.05).float()
    w2_alpha = (torch.rand(num_experts, device="cuda") * 0.1 + 0.05).float()

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat.MODELOPT_NVFP4,
            w13_layout=fused_moe.W13Layout.W13,
        ),
        activation=fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A16,
            nonlinearity="silu",
            io_dtype=dtype,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=swizzle_block_scale(w13_sf_raw),
            w2_block_scales=swizzle_block_scale(w2_sf_raw),
            w13_global_scales=w13_alpha.clone(),
            w2_global_scales=w2_alpha.clone(),
        ),
    )
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device="cuda"
    )
    topk_weights = torch.softmax(torch.randn(num_tokens, topk, device="cuda"), dim=-1)
    out = torch.empty_like(a)

    with make_tp_moe_fp4_binding(
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out,
        quant_mode="w4a16",
    ) as binding:
        actual = fused_moe.run(binding=binding).clone()
        torch.cuda.synchronize()

    w13_f32 = _dequant_fp4_matrix(w13, w13_sf_raw, w13_alpha, group_size=16, e8m0=False)
    w2_f32 = _dequant_fp4_matrix(w2, w2_sf_raw, w2_alpha, group_size=16, e8m0=False)
    ref = _reference_moe_silu(a, w13_f32, w2_f32, topk_ids, topk_weights)

    assert torch.isfinite(actual).all()
    cos = F.cosine_similarity(
        actual.to(torch.float32).flatten(), ref.flatten(), dim=0
    ).item()
    assert cos > 0.999, f"cosine similarity {cos:.6f} too low"
    torch.testing.assert_close(actual.to(torch.float32), ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("num_tokens", [4, 32])
def test_nvfp4_w4a16_source_native_bf16_numerical_parity_cuda(
    num_tokens: int,
) -> None:
    """Exercise native ModelOpt NVFP4 scales on W4A16 (software E4M3 lift on SM8x)."""
    _require_sm8x_or_newer_cuda()
    torch.manual_seed(20261224)

    from flashinfer.experimental.b12x.testing.reference.helpers import (
        make_tp_moe_fp4_binding,
    )

    num_experts, hidden_size, intermediate_size, topk = 4, 256, 256, 2
    a = (torch.randn(num_tokens, hidden_size, device="cuda") * 0.25).to(torch.bfloat16)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    w13_sf_raw = (
        torch.rand(num_experts, 2 * intermediate_size, hidden_size // 16, device="cuda")
        * 0.25
        + 0.03125
    ).to(torch.float8_e4m3fn)
    w2_sf_raw = (
        torch.rand(num_experts, hidden_size, intermediate_size // 16, device="cuda")
        * 0.25
        + 0.03125
    ).to(torch.float8_e4m3fn)
    w13_alpha = (torch.rand(num_experts, device="cuda") * 0.1 + 0.05).float()
    w2_alpha = (torch.rand(num_experts, device="cuda") * 0.1 + 0.05).float()
    unit = torch.ones(num_experts, dtype=torch.float32, device="cuda")

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat.MODELOPT_NVFP4,
            w13_layout=fused_moe.W13Layout.W13,
        ),
        activation=fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A4,
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            a16_max_tokens=32,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=swizzle_block_scale(w13_sf_raw),
            w2_block_scales=swizzle_block_scale(w2_sf_raw),
            w13_global_scales=w13_alpha.clone(),
            w2_global_scales=w2_alpha.clone(),
            input_scale=unit.clone(),
            intermediate_scale=unit.clone(),
        ),
    )
    assert experts.plan._impl.w4a16_weight_layout == "modelopt"
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device="cuda"
    )
    topk_weights = torch.softmax(torch.randn(num_tokens, topk, device="cuda"), dim=-1)
    out = torch.empty_like(a)

    with make_tp_moe_fp4_binding(
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out,
    ) as binding:
        actual = fused_moe.run(binding=binding).clone()
        torch.cuda.synchronize()

    w13_f32 = _dequant_fp4_matrix(w13, w13_sf_raw, w13_alpha, group_size=16, e8m0=False)
    w2_f32 = _dequant_fp4_matrix(w2, w2_sf_raw, w2_alpha, group_size=16, e8m0=False)
    ref = _reference_moe_silu(a, w13_f32, w2_f32, topk_ids, topk_weights)

    assert torch.isfinite(actual).all()
    cos = F.cosine_similarity(
        actual.to(torch.float32).flatten(), ref.flatten(), dim=0
    ).item()
    assert cos > 0.999, f"cosine similarity {cos:.6f} too low"
    torch.testing.assert_close(actual.to(torch.float32), ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("num_tokens", [4, 32])
def test_nvfp4_w4a16_source_native_fp16_numerical_parity_cuda(
    num_tokens: int,
) -> None:
    """Exercise native ModelOpt NVFP4 FP16 scales/weights (software E4M3 + E2M1 on SM8x)."""
    _require_sm8x_or_newer_cuda()
    torch.manual_seed(20261225)

    num_experts, hidden_size, intermediate_size, topk = 4, 256, 256, 2
    a = (torch.randn(num_tokens, hidden_size, device="cuda") * 0.25).to(torch.float16)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    w13_sf_raw = (
        torch.rand(num_experts, 2 * intermediate_size, hidden_size // 16, device="cuda")
        * 0.25
        + 0.03125
    ).to(torch.float8_e4m3fn)
    w2_sf_raw = (
        torch.rand(num_experts, hidden_size, intermediate_size // 16, device="cuda")
        * 0.25
        + 0.03125
    ).to(torch.float8_e4m3fn)
    w13_alpha = (torch.rand(num_experts, device="cuda") * 0.1 + 0.05).float()
    w2_alpha = (torch.rand(num_experts, device="cuda") * 0.1 + 0.05).float()
    unit = torch.ones(num_experts, dtype=torch.float32, device="cuda")

    wplan = fused_moe.plan_weights(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        params_dtype=torch.float16,
        quant_modes=("nvfp4", "w4a16"),
        w4a16_layout="source_native",
        source_format="modelopt_nvfp4",
        activation="silu",
    )
    prepared = fused_moe.prepare_weights(
        plan=wplan,
        params_dtype=torch.float16,
        a1_gscale=unit.clone(),
        w1_fp4=w13.clone(),
        w1_blockscale=swizzle_block_scale(w13_sf_raw),
        w1_global_scale=w13_alpha.clone(),
        a2_gscale=unit.clone(),
        w2_fp4=w2.clone(),
        w2_blockscale=swizzle_block_scale(w2_sf_raw),
        w2_global_scale=w2_alpha.clone(),
    )
    caps = fused_moe.Caps(
        max_tokens=num_tokens,
        num_topk=topk,
        device=a.device,
        weight_plan=wplan,
        quant_mode="w4a16",
    )
    plan = fused_moe.plan(caps)
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device="cuda"
    )
    topk_weights = torch.softmax(torch.randn(num_tokens, topk, device="cuda"), dim=-1)
    out = torch.empty_like(a)
    scratch_nbytes = max(1, sum(spec.nbytes for spec in plan.scratch_specs()))
    scratch = torch.empty(scratch_nbytes, dtype=torch.uint8, device="cuda")
    binding = fused_moe.bind(
        plan,
        scratch=scratch,
        a=a,
        experts=prepared,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out,
    )
    actual = fused_moe.run(binding=binding).clone()
    torch.cuda.synchronize()

    w13_f32 = _dequant_fp4_matrix(w13, w13_sf_raw, w13_alpha, group_size=16, e8m0=False)
    w2_f32 = _dequant_fp4_matrix(w2, w2_sf_raw, w2_alpha, group_size=16, e8m0=False)
    ref = _reference_moe_silu(a, w13_f32, w2_f32, topk_ids, topk_weights)

    assert torch.isfinite(actual).all()
    cos = F.cosine_similarity(
        actual.to(torch.float32).flatten(), ref.flatten(), dim=0
    ).item()
    assert cos > 0.999, f"cosine similarity {cos:.6f} too low"
    torch.testing.assert_close(actual.to(torch.float32), ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [4, 32])
def test_mxfp4_w4a16_moe_numerical_parity_cuda(
    dtype: torch.dtype,
    num_tokens: int,
) -> None:
    _require_sm8x_or_newer_cuda()
    torch.manual_seed(20261223)

    from flashinfer.experimental.b12x.testing.reference.helpers import (
        make_tp_moe_fp4_binding,
    )

    num_experts, hidden_size, intermediate_size, topk = 4, 256, 256, 2
    a = (torch.randn(num_tokens, hidden_size, device="cuda") * 0.25).to(dtype)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    w13_sf_raw = torch.randint(
        121,
        125,
        (num_experts, 2 * intermediate_size, hidden_size // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    w2_sf_raw = torch.randint(
        121,
        125,
        (num_experts, hidden_size, intermediate_size // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    unit = torch.ones(num_experts, dtype=torch.float32, device="cuda")

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat.MXFP4_E8M0_K32,
            w13_layout=fused_moe.W13Layout.W13,
        ),
        activation=fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A16,
            nonlinearity="silu",
            io_dtype=dtype,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=w13_sf_raw.clone(),
            w2_block_scales=w2_sf_raw.clone(),
            w13_global_scales=unit.clone(),
            w2_global_scales=unit.clone(),
        ),
    )
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device="cuda"
    )
    topk_weights = torch.softmax(torch.randn(num_tokens, topk, device="cuda"), dim=-1)
    out = torch.empty_like(a)

    with make_tp_moe_fp4_binding(
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out,
        quant_mode="w4a16",
    ) as binding:
        actual = fused_moe.run(binding=binding).clone()
        torch.cuda.synchronize()

    w13_f32 = _dequant_fp4_matrix(w13, w13_sf_raw, None, group_size=32, e8m0=True)
    w2_f32 = _dequant_fp4_matrix(w2, w2_sf_raw, None, group_size=32, e8m0=True)
    ref = _reference_moe_silu(a, w13_f32, w2_f32, topk_ids, topk_weights)

    assert torch.isfinite(actual).all()
    cos = F.cosine_similarity(
        actual.to(torch.float32).flatten(), ref.flatten(), dim=0
    ).item()
    assert cos > 0.999, f"cosine similarity {cos:.6f} too low"
    torch.testing.assert_close(actual.to(torch.float32), ref, rtol=3e-2, atol=3e-2)

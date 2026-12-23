"""SM80/SM86/SM89 contract, PTX, converter, and numerical parity tests for W4A16 NVFP4/MXFP4 MoE."""

from __future__ import annotations

from dataclasses import replace

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
import pytest
import torch
import torch.nn.functional as F

from b12x._lib import compiler as b12x_compiler
from b12x._lib.intrinsics import arch as b12x_arch
from b12x._lib.intrinsics.arch import get_sm_version, target_compute_capability
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.utils.device import get_active_sm_count
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.w4a16.host import make_w4a16_packed_buffers
from b12x.moe._shared.kernels.w4a16.kernel.config import (
    _DEFAULT_MAX_SHARED_MEM,
    _sw_bfloat2_mul,
    _sw_dequant_native_fp4_word_fp16,
    _sw_fp8x4_e4m3_to_bfloat2x2,
    _sw_fp8x4_e4m3_to_bfloat2x2_lifted_119,
    _sw_fp8x4_e4m3_to_half2x2,
)
from b12x.moe._shared.kernels.w4a16.kernel.direct import (
    MoEMicroKernelW4A16SmallMDirect,
)
from b12x.moe._shared.kernels.w4a16.kernel.execution import run_w4a16_moe
from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel
from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import compile_w4a16_fused_moe
from b12x.moe._shared.kernels.w4a16.kernel.gemm import W4A16GemmKernel
from b12x.moe._shared.kernels.w4a16.prefill_a4_config import a4_prefill_supported
from b12x.moe._shared.kernels.w4a16.prepare import (
    prepare_w4a16_modelopt_native_weights,
    prepare_w4a16_modelopt_nvfp4_weights,
)
from b12x.moe.fused_moe._tuning import (
    MoeDecodeQuery,
    _default_config,
    _tuning_parameters,
    validate_moe_decode_config,
)
from b12x.preparation import DeviceIdentity, FrozenMapping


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


@cute.kernel
def _sw_e4m3_probe_kernel(
    in_words: cute.Tensor,
    out_bf16: cute.Tensor,
    out_bf16_lifted: cute.Tensor,
    out_fp16: cute.Tensor,
    n_words: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    if tid < n_words:
        word = Uint32(in_words[tid])
        bf_lo, bf_hi = _sw_fp8x4_e4m3_to_bfloat2x2(word)
        out_bf16[tid * Int32(2)] = Int32(bf_lo)
        out_bf16[tid * Int32(2) + Int32(1)] = Int32(bf_hi)

        lf_lo, lf_hi = _sw_fp8x4_e4m3_to_bfloat2x2_lifted_119(word)
        out_bf16_lifted[tid * Int32(2)] = Int32(lf_lo)
        out_bf16_lifted[tid * Int32(2) + Int32(1)] = Int32(lf_hi)

        fp_lo, fp_hi = _sw_fp8x4_e4m3_to_half2x2(word)
        out_fp16[tid * Int32(2)] = Int32(fp_lo)
        out_fp16[tid * Int32(2) + Int32(1)] = Int32(fp_hi)


@cute.jit
def _sw_e4m3_probe_launch(
    in_words: cute.Tensor,
    out_bf16: cute.Tensor,
    out_bf16_lifted: cute.Tensor,
    out_fp16: cute.Tensor,
    n_words: Int32,
):
    _sw_e4m3_probe_kernel(
        in_words, out_bf16, out_bf16_lifted, out_fp16, n_words
    ).launch(grid=(1, 1, 1), block=(128, 1, 1))


@cute.kernel
def _sw_fp4_and_bf16mul_probe_kernel(
    fp4_words: cute.Tensor,
    out_fp16: cute.Tensor,
    n_fp4: Int32,
    mul_a: cute.Tensor,
    mul_b: cute.Tensor,
    out_mul: cute.Tensor,
    n_mul: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    idx = bid * Int32(256) + tid
    if idx < n_fp4:
        w = Uint32(fp4_words[idx])
        h0, h1, h2, h3 = _sw_dequant_native_fp4_word_fp16(w)
        base = idx * Int32(4)
        out_fp16[base] = Int32(h0)
        out_fp16[base + Int32(1)] = Int32(h1)
        out_fp16[base + Int32(2)] = Int32(h2)
        out_fp16[base + Int32(3)] = Int32(h3)
    if idx < n_mul:
        out_mul[idx] = Int32(_sw_bfloat2_mul(Uint32(mul_a[idx]), Uint32(mul_b[idx])))


@cute.jit
def _sw_fp4_and_bf16mul_probe_launch(
    fp4_words: cute.Tensor,
    out_fp16: cute.Tensor,
    n_fp4: Int32,
    mul_a: cute.Tensor,
    mul_b: cute.Tensor,
    out_mul: cute.Tensor,
    n_mul: Int32,
    grid_x: Int32,
):
    _sw_fp4_and_bf16mul_probe_kernel(
        fp4_words, out_fp16, n_fp4, mul_a, mul_b, out_mul, n_mul
    ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1))


def _make_query(
    *,
    quant_mode: str,
    quant_modes: tuple[str, ...],
    source_format: str,
    scale_format: str,
    w4a16_layout: str = "modelopt",
    num_tokens: int = 32,
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode=quant_mode,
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


def test_target_compute_capability_fails_closed_and_respects_offline_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b12x_arch._cuda_device_capability.cache_clear()
    monkeypatch.setattr(b12x_compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(b12x_compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert target_compute_capability(None) == (8, 0)
    assert get_sm_version(None) == 80
    assert target_compute_capability(torch.device("cpu")) == (8, 0)
    assert target_compute_capability((8, 9)) == (8, 9)
    sm86 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(8, 6),
        sm_count=82,
        product_name="Synthetic SM86",
    )
    assert target_compute_capability(sm86) == (8, 6)

    # Active offline compile target takes precedence over live CUDA probing.
    monkeypatch.setattr(b12x_compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 0)
    monkeypatch.setattr(
        b12x_compiler,
        "_DEVICE_ARCH_KEYS",
        {0: ("cuda", (8, 6), 82)},
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _ord: (12, 0))
    assert target_compute_capability(None) == (8, 6)
    assert target_compute_capability(0) == (8, 6)

    # Clearing _DEVICE_ARCH_KEYS while offline mode is active must fail closed
    # to (8, 0) rather than falling through to live CUDA or (12, 0).
    b12x_compiler._DEVICE_ARCH_KEYS.clear()
    assert target_compute_capability(None) == (8, 0)
    assert target_compute_capability(0) == (8, 0)

    # RuntimeError / AttributeError from CUDA capability probing must fail closed.
    monkeypatch.setattr(b12x_compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    b12x_arch._cuda_device_capability.cache_clear()

    def _raise_runtime(_ord: int) -> tuple[int, int]:
        raise RuntimeError("cuda driver unavailable")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _raise_runtime)
    assert target_compute_capability(None) == (8, 0)
    assert target_compute_capability(0) == (8, 0)
    b12x_arch._cuda_device_capability.cache_clear()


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
@pytest.mark.parametrize("num_tokens", [4, 32])
def test_multi_recipe_defaults_and_tuning_route_to_w4a16_on_sm8x(
    capability: tuple[int, int],
    sm_count: int,
    quant_modes: tuple[str, ...],
    source_format: str,
    scale_format: str,
    num_tokens: int,
) -> None:
    query = _make_query(
        quant_mode="multi",
        quant_modes=quant_modes,
        source_format=source_format,
        scale_format=scale_format,
        w4a16_layout="modelopt",
        num_tokens=num_tokens,
    )
    device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=capability,
        sm_count=sm_count,
        product_name=f"Synthetic SM{capability[0]}{capability[1]}",
    )
    cfg = _default_config(query, device)
    assert cfg.backend == "w4a16"
    validate_moe_decode_config(query, cfg, device)
    if num_tokens <= 8:
        assert cfg.w4a16_route_mode == "packed"
        with pytest.raises(ValueError, match="W4A16 direct routing"):
            validate_moe_decode_config(
                query, replace(cfg, w4a16_route_mode="direct"), device
            )

    space = _tuning_parameters(query, device)
    backend_knob = next(knob for knob in space.knobs if knob.name == "backend")
    assert backend_knob.values == ("w4a16",)


def test_small_m_modelopt_planning_uses_explicit_device_capability() -> None:
    query = _make_query(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="modelopt_nvfp4",
        scale_format="e4m3_k16",
        w4a16_layout="modelopt",
        num_tokens=4,
    )
    sm86 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(8, 6),
        sm_count=82,
        product_name="Synthetic SM86",
    )
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=170,
        product_name="Synthetic SM120",
    )

    cfg_sm86 = _default_config(query, sm86)
    assert cfg_sm86.backend == "w4a16"
    assert cfg_sm86.w4a16_route_mode == "packed"
    validate_moe_decode_config(query, cfg_sm86, sm86)
    with pytest.raises(ValueError, match="W4A16 direct routing"):
        validate_moe_decode_config(
            query, replace(cfg_sm86, w4a16_route_mode="direct"), sm86
        )

    cfg_sm120 = _default_config(query, sm120)
    assert cfg_sm120.backend == "w4a16"
    assert cfg_sm120.w4a16_route_mode == "direct"
    validate_moe_decode_config(query, cfg_sm120, sm120)


def test_multi_recipe_preserves_non_a16_default_on_sm120() -> None:
    query = _make_query(
        quant_mode="multi",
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
    capability: tuple[int, int],
    expected: bool,
) -> None:
    device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=capability,
        sm_count=82,
        product_name=f"Synthetic SM{capability[0]}{capability[1]}",
    )
    assert (
        MoEMicroKernelW4A16SmallMDirect.is_supported(
            m=4,
            hidden_size=256,
            intermediate_size=256,
            topk=2,
            num_experts=4,
            scale_format="e4m3_k16",
            compute_capability=capability,
        )
        is expected
    )
    assert (
        MoEMicroKernelW4A16SmallMDirect.is_supported(
            m=4,
            hidden_size=256,
            intermediate_size=256,
            topk=2,
            num_experts=4,
            scale_format="e4m3_k16",
            device=device,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("capability", "expect_sm120_fp4", "expect_sm90", "expect_fp8_f16"),
    [
        ((8, 0), False, False, False),
        ((8, 6), False, False, False),
        ((8, 9), False, False, True),
        ((9, 0), False, True, True),
        ((12, 0), True, True, True),
    ],
)
def test_w4a16_gemm_kernel_capability_flags_and_cache_key(
    capability: tuple[int, int],
    expect_sm120_fp4: bool,
    expect_sm90: bool,
    expect_fp8_f16: bool,
) -> None:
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
        target_capability=capability,
    )
    assert kernel.target_has_sm120_fp4_cvt is expect_sm120_fp4
    assert kernel.target_has_sm90_features is expect_sm90
    assert kernel.target_has_fp8_f16_cvt is expect_fp8_f16
    assert kernel.nrv2_native_bf16_cvt is False


def test_w4a16_gemm_kernel_cache_key_and_sm90_reduction_guards() -> None:
    common = dict(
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
        weight_layout="packed",
        scale_format="e4m3_k16",
    )
    keys = {
        cap: W4A16GemmKernel(**common, target_capability=cap).__cache_key__
        for cap in ((8, 6), (8, 9), (9, 0), (12, 0))
    }
    assert len(set(keys.values())) == 4

    with pytest.raises(ValueError, match="SM90\\+"):
        W4A16GemmKernel(
            **common,
            fused_topk_sum=True,
            fused_sum_fp32=False,
            fused_sum_topk=2,
            target_capability=(8, 6),
        )

    # FP32 fused sum uses SM80+ scalar red.global.add.f32 below SM90.
    fp32_sum_kernel = W4A16GemmKernel(
        **common,
        fused_topk_sum=True,
        fused_sum_fp32=True,
        fused_sum_topk=2,
        target_capability=(8, 6),
    )
    assert fp32_sum_kernel.fused_sum_fp32 is True
    assert fp32_sum_kernel.target_has_sm90_features is False


@pytest.mark.parametrize(
    ("capability", "expected"),
    [((8, 0), False), ((8, 6), False), ((8, 9), False), ((12, 0), True)],
)
def test_a4_prefill_gated_off_below_sm120(
    capability: tuple[int, int],
    expected: bool,
) -> None:
    device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=capability,
        sm_count=82,
        product_name=f"Synthetic SM{capability[0]}{capability[1]}",
    )
    assert (
        a4_prefill_supported(
            prepared_layout="packed",
            scale_format="e4m3_k16",
            activation="silu",
            is_gated=True,
            swiglu_limit=None,
            dtype=torch.bfloat16,
            hidden_size=512,
            intermediate_size=256,
            device=device,
        )
        is expected
    )


@pytest.mark.parametrize(
    (
        "capability",
        "element_dtype",
        "weight_layout",
        "scale_format",
        "prefill_fused_sum",
    ),
    [
        ((8, 0), "bf16", "modelopt", "e4m3_k16", False),
        ((8, 6), "bf16", "packed", "e4m3_k16", True),
        ((8, 6), "fp16", "modelopt", "e4m3_k16", False),
        ((8, 9), "bf16", "modelopt", "e4m3_k16", False),
        ((8, 9), "fp16", "modelopt", "e4m3_k16", False),
        ((8, 0), "bf16", "packed", "e8m0_k32", False),
    ],
)
def test_w4a16_offline_ptxas_compile_for_sm80_sm86_sm89(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    element_dtype: str,
    weight_layout: str,
    scale_format: str,
    prefill_fused_sum: bool,
) -> None:
    """Verify W4A16 fused MoE kernels compile cleanly with real ptxas for SM80/SM86/SM89."""
    from b12x._lib.compile_plan import ProgramKey, tag_compiled
    from b12x.moe._shared.kernels.w4a16.kernel import fused_launch as w4a16_fused_launch

    major, minor = capability
    monkeypatch.setattr(w4a16_fused_launch, "_FUSED_CACHE", {})
    monkeypatch.setattr(
        w4a16_fused_launch,
        "current_cuda_stream",
        lambda: cute.runtime.make_fake_stream(),
    )

    def _compile_for_arch(func, *args, **_kwargs):
        compiled = cute.compile(
            func,
            *args,
            options=f"--gpu-arch sm_{major}{minor} --opt-level 2",
            no_jit_engine=True,
        )
        return tag_compiled(
            compiled,
            ProgramKey(
                "cute", f"sm{major}{minor}-{element_dtype}-{weight_layout}", "w4a16"
            ),
        )

    monkeypatch.setattr(w4a16_fused_launch, "b12x_compile", _compile_for_arch)
    result = compile_w4a16_fused_moe(
        size_m=16,
        hidden_size=256,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        moe_block_size=16,
        max_m_blocks=8,
        element_dtype=element_dtype,
        sms=82,
        max_shared_mem=_DEFAULT_MAX_SHARED_MEM,
        weight_layout=weight_layout,
        scale_format=scale_format,
        w13_layout="w13" if weight_layout == "modelopt" else "packed",
        prefill_fused_sum_fp32=prefill_fused_sum,
        target_capability=capability,
    )
    assert result.compiled is not None
    assert not result.small_m_direct_launches


def test_sw_converters_and_bf16_mul_bit_exact_cuda() -> None:
    """Bit-exact GPU verification of all SM8x software E4M3, E2M1, and BF16x2 PTX helpers."""
    _require_sm8x_or_newer_cuda()

    # 1) All 254 finite E4M3FN byte encodings (0x00..0x7E and 0x80..0xFE).
    finite_bytes = [b for b in range(256) if (b & 0x7F) != 0x7F]
    assert len(finite_bytes) == 254
    padded = finite_bytes + [0, 0]
    in_u8 = torch.tensor(padded, dtype=torch.uint8, device="cuda")
    in_words = in_u8.view(torch.int32)
    n_words = int(in_words.numel())

    out_bf16 = torch.empty(n_words * 2, dtype=torch.int32, device="cuda")
    out_bf16_lifted = torch.empty(n_words * 2, dtype=torch.int32, device="cuda")
    out_fp16 = torch.empty(n_words * 2, dtype=torch.int32, device="cuda")

    compiled_e4m3 = cute.compile(
        _sw_e4m3_probe_launch,
        cute.runtime.from_dlpack(in_words),
        cute.runtime.from_dlpack(out_bf16),
        cute.runtime.from_dlpack(out_bf16_lifted),
        cute.runtime.from_dlpack(out_fp16),
        Int32(n_words),
    )
    compiled_e4m3(
        cute.runtime.from_dlpack(in_words),
        cute.runtime.from_dlpack(out_bf16),
        cute.runtime.from_dlpack(out_bf16_lifted),
        cute.runtime.from_dlpack(out_fp16),
        Int32(n_words),
    )
    torch.cuda.synchronize()

    fp8 = in_u8[:254].view(torch.float8_e4m3fn)
    ref_f32 = fp8.to(torch.float32)
    ref_bf16_bits = ref_f32.to(torch.bfloat16).view(torch.uint16)
    ref_lifted_bits = (ref_f32 * float(2**119)).to(torch.bfloat16).view(torch.uint16)
    ref_fp16_bits = ref_f32.to(torch.float16).view(torch.uint16)

    got_bf16_bits = out_bf16.view(torch.uint16)[:254]
    got_lifted_bits = out_bf16_lifted.view(torch.uint16)[:254]
    got_fp16_bits = out_fp16.view(torch.uint16)[:254]

    assert torch.equal(got_bf16_bits, ref_bf16_bits)
    assert torch.equal(got_lifted_bits, ref_lifted_bits)
    assert torch.equal(got_fp16_bits, ref_fp16_bits)

    # 2) All 256 E2M1 byte pairs across all 4 byte positions in a 32-bit word
    # (1024 words covering every (byte_pos, lo_nibble, hi_nibble) combination).
    byte_vals = torch.arange(256, dtype=torch.int64, device="cuda")
    fp4_word_list = []
    for pos in range(4):
        shift = pos * 8
        other = (byte_vals * 73 + pos * 19) & 0xFF
        word = (
            (other << ((shift + 8) % 32))
            | (other << ((shift + 16) % 32))
            | (other << ((shift + 24) % 32))
            | (byte_vals << shift)
        )
        fp4_word_list.append(word.to(torch.uint32).view(torch.int32))
    fp4_words = torch.cat(fp4_word_list, dim=0).contiguous()
    n_fp4 = int(fp4_words.numel())
    out_fp4_fp16 = torch.empty(n_fp4 * 4, dtype=torch.int32, device="cuda")

    # 3) _sw_bfloat2_mul across edge cases (+0.0, -0.0, subnormals, negatives,
    # normals, rounding ties, max E4M3 scale products).
    edge_bf16_bits = torch.tensor(
        [
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x0001,  # min positive subnormal
            0x8001,  # min negative subnormal
            0x007F,  # max positive subnormal
            0x0080,  # min positive normal
            0x3F80,  # +1.0
            0xBF80,  # -1.0
            0x3F81,  # 1 + 2^-7 (tie-to-even test)
            0x3F83,  # 1 + 3*2^-7
            0x43E0,  # +448.0
            0xC3E0,  # -448.0
            0x40C0,  # +6.0
            0xC040,  # -3.0
            0x3D4D,  # ~0.05
            0xBD4D,  # ~-0.05
        ],
        dtype=torch.uint16,
        device="cuda",
    )
    ga, gb = torch.meshgrid(edge_bf16_bits, edge_bf16_bits, indexing="ij")
    ga_flat = ga.reshape(-1)
    gb_flat = gb.reshape(-1)
    mul_a = ga_flat.view(torch.int32).contiguous()
    mul_b = gb_flat.view(torch.int32).contiguous()
    n_mul = int(mul_a.numel())
    out_mul = torch.empty(n_mul, dtype=torch.int32, device="cuda")

    grid_x = (max(n_fp4, n_mul) + 255) // 256
    compiled_fp4 = cute.compile(
        _sw_fp4_and_bf16mul_probe_launch,
        cute.runtime.from_dlpack(fp4_words),
        cute.runtime.from_dlpack(out_fp4_fp16),
        Int32(n_fp4),
        cute.runtime.from_dlpack(mul_a),
        cute.runtime.from_dlpack(mul_b),
        cute.runtime.from_dlpack(out_mul),
        Int32(n_mul),
        Int32(grid_x),
    )
    compiled_fp4(
        cute.runtime.from_dlpack(fp4_words),
        cute.runtime.from_dlpack(out_fp4_fp16),
        Int32(n_fp4),
        cute.runtime.from_dlpack(mul_a),
        cute.runtime.from_dlpack(mul_b),
        cute.runtime.from_dlpack(out_mul),
        Int32(n_mul),
        Int32(grid_x),
    )
    torch.cuda.synchronize()

    lut_fp16_i16 = _E2M1_LUT.to(device="cuda", dtype=torch.float16).view(torch.int16)
    w_u64 = fp4_words.view(torch.uint32).to(torch.int64)
    expected_fp4_lanes = []
    for lo_shift, hi_shift in ((0, 16), (4, 20), (8, 24), (12, 28)):
        lo_bits = lut_fp16_i16[(w_u64 >> lo_shift) & 0xF]
        hi_bits = lut_fp16_i16[(w_u64 >> hi_shift) & 0xF]
        expected_fp4_lanes.append(lo_bits)
        expected_fp4_lanes.append(hi_bits)
    expected_fp4_u16 = (
        torch.stack(expected_fp4_lanes, dim=-1).reshape(-1).view(torch.uint16)
    )
    assert torch.equal(out_fp4_fp16.view(torch.uint16), expected_fp4_u16)

    ref_mul_bits = (
        (
            ga_flat.view(torch.bfloat16).to(torch.float32)
            * gb_flat.view(torch.bfloat16).to(torch.float32)
        )
        .to(torch.bfloat16)
        .view(torch.uint16)
    )
    assert torch.equal(out_mul.view(torch.uint16), ref_mul_bits)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [4, 32])
def test_nvfp4_w4a16_mma_packed_numerical_parity_cuda(
    dtype: torch.dtype,
    num_tokens: int,
) -> None:
    _require_sm8x_or_newer_cuda()
    torch.manual_seed(20261222)

    from b12x.testing.reference.helpers import make_tp_moe_fp4_binding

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

    from b12x.testing.reference.helpers import make_tp_moe_fp4_binding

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


@pytest.mark.parametrize("num_tokens", [4, 32])
def test_nvfp4_multi_recipe_end_to_end_cuda(num_tokens: int) -> None:
    """Exercise quant_mode='multi' end-to-end without a16_max_tokens lowering."""
    _require_sm8x_or_newer_cuda()
    torch.manual_seed(20261226)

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

    from b12x.moe.fused_moe import _preparation as moe_prep
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared

    wplan_shared = fused_moe.plan_weights(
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
    # Remove the fixed a16_max_tokens cutoff so planning constructs a true
    # quant_mode="multi" query with quant_modes=("nvfp4", "w4a16").
    wplan = replace(
        wplan_shared,
        activation=replace(wplan_shared.activation, a16_max_tokens=0),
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
    cap = fused_moe.ExecutionCapacity(max_tokens=num_tokens, top_k=topk)
    query = moe_prep._query(
        experts,
        cap,
        num_tokens,
        fused_moe.RoutingSpec(),
        FrozenMapping(),
        FrozenMapping(),
    )
    assert query.quant_mode == "multi"
    assert query.quant_modes == ("nvfp4", "w4a16")

    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device="cuda"
    )
    topk_weights = torch.softmax(torch.randn(num_tokens, topk, device="cuda"), dim=-1)
    out = torch.empty_like(a)

    exec_plan = fused_moe.plan_execution(
        experts=experts, capacity=cap, routing=fused_moe.RoutingSpec()
    )

    def _allocate(state):
        return tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in state.scratch.scratch_specs()
        )

    def _primer(state):
        scratch = _allocate(state)
        binding = state.bind(
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out,
        )
        return PreparedCall(run=lambda: state.run(binding), owners=scratch)

    with PreparationSession(device=a.device, autotune=False) as session:
        request = exec_plan.request(name="sm8x-multi-recipe", prepare_call=_primer)
        session.prepare((request,))
        state = require_prepared(request.plan, "moe.decode")
        if target_compute_capability(a.device)[0] < 12:
            assert state.config.backend == "w4a16"
            assert state.config.w4a16_route_mode == "packed"
        scratch = _allocate(state)
        binding = fused_moe.bind(
            request.plan,
            scratch=scratch,
            a=a,
            experts=experts,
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
    assert cos > 0.985, f"cosine similarity {cos:.6f} too low"


def test_eager_small_m_packed_bf16_run_w4a16_moe_cuda() -> None:
    """Exercise eager small-M packed BF16 run_w4a16_moe (auto routing, fused_launch=None)."""
    _require_sm8x_or_newer_cuda()
    torch.manual_seed(20261227)

    num_tokens, num_experts, hidden_size, intermediate_size, topk = 4, 4, 256, 256, 2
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

    prepared = prepare_w4a16_modelopt_nvfp4_weights(
        w13,
        swizzle_block_scale(w13_sf_raw),
        w13_alpha,
        w2,
        swizzle_block_scale(w2_sf_raw),
        w2_alpha,
        activation="silu",
        params_dtype=torch.bfloat16,
    )
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device="cuda"
    )
    topk_weights = torch.softmax(torch.randn(num_tokens, topk, device="cuda"), dim=-1)
    buffers = make_w4a16_packed_buffers(
        prepared, m=num_tokens, topk=topk, dtype=torch.bfloat16, device=a.device
    )
    actual = run_w4a16_moe(
        a,
        prepared,
        topk_weights,
        topk_ids,
        activation="silu",
        intermediate_cache13=buffers.intermediate_cache13,
        intermediate_cache2=buffers.intermediate_cache2,
        output=buffers.output,
        fc1_c_tmp=buffers.fc1_c_tmp,
        fc2_c_tmp=buffers.fc2_c_tmp,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        route_mode="auto",
    ).clone()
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


@pytest.mark.parametrize(
    ("dtype", "weight_layout", "prefill_fused_sum"),
    [
        (torch.bfloat16, "modelopt", False),
        (torch.float16, "modelopt", False),
        (torch.bfloat16, "packed", True),
    ],
)
def test_sm86_software_codegen_path_numerical_parity_cuda(
    dtype: torch.dtype,
    weight_layout: str,
    prefill_fused_sum: bool,
) -> None:
    """Execute W4A16FusedMoeKernel compiled with target_capability=(8, 6) on any SM80+ GPU."""
    _require_sm8x_or_newer_cuda()
    torch.manual_seed(20261228)

    num_tokens = 16 if prefill_fused_sum else 8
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

    if weight_layout == "modelopt":
        prepared = prepare_w4a16_modelopt_native_weights(
            w13,
            swizzle_block_scale(w13_sf_raw),
            w13_alpha,
            w2,
            swizzle_block_scale(w2_sf_raw),
            w2_alpha,
            activation="silu",
            params_dtype=dtype,
        )
    else:
        prepared = prepare_w4a16_modelopt_nvfp4_weights(
            w13,
            swizzle_block_scale(w13_sf_raw),
            w13_alpha,
            w2,
            swizzle_block_scale(w2_sf_raw),
            w2_alpha,
            activation="silu",
            params_dtype=dtype,
        )

    props = torch.cuda.get_device_properties(a.device)
    sms = get_active_sm_count(a.device)
    max_shared_mem = int(
        getattr(props, "shared_memory_per_block_optin", _DEFAULT_MAX_SHARED_MEM)
    )
    fused_launch = compile_w4a16_fused_moe(
        size_m=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=topk,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        moe_block_size=16,
        max_m_blocks=8,
        element_dtype="fp16" if dtype == torch.float16 else "bf16",
        sms=sms,
        max_shared_mem=max_shared_mem,
        weight_layout=weight_layout,
        scale_format="e4m3_k16",
        w13_layout="w13" if weight_layout == "modelopt" else "packed",
        prefill_fused_sum_fp32=prefill_fused_sum,
        target_capability=(8, 6),
    )
    assert not fused_launch.small_m_direct_launches
    buffers = make_w4a16_packed_buffers(
        prepared,
        m=num_tokens,
        topk=topk,
        dtype=dtype,
        device=a.device,
        block_size_m=16,
    )
    prefill_sum_accum = (
        torch.empty((num_tokens, hidden_size), dtype=torch.float32, device=a.device)
        if prefill_fused_sum
        else None
    )
    from b12x.moe._shared.kernels.w4a16.route_pack import (
        compile_w4a16_route_pack_launches,
    )

    route_pack_launches = compile_w4a16_route_pack_launches(
        tokens=num_tokens,
        topk=topk,
        block_size=16,
        num_experts=num_experts,
        ordinal=a.device.index,
    )
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device="cuda"
    )
    topk_weights = torch.softmax(torch.randn(num_tokens, topk, device="cuda"), dim=-1)
    actual = run_w4a16_moe(
        a,
        prepared,
        topk_weights,
        topk_ids,
        activation="silu",
        intermediate_cache13=buffers.intermediate_cache13,
        intermediate_cache2=buffers.intermediate_cache2,
        output=buffers.output,
        prefill_sum_accum=prefill_sum_accum,
        fc1_c_tmp=buffers.fc1_c_tmp,
        fc2_c_tmp=buffers.fc2_c_tmp,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        fused_launch=fused_launch,
        route_pack_launches=route_pack_launches,
        route_block_size_m=16,
        route_mode="packed",
    ).clone()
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

    from b12x.testing.reference.helpers import make_tp_moe_fp4_binding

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

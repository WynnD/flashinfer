"""Contract and SM86 CUDA tests for SM86 uniform trellis_t256 prefill defaults."""

from __future__ import annotations

import pytest
import torch

from b12x.moe.fused_moe._tuning import MoeDecodeQuery, TUNING
from b12x.preparation import DeviceIdentity, FrozenMapping

SM80 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA A100-SXM4-80GB",
    compute_capability=(8, 0),
    sm_count=108,
)
SM86 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA GeForce RTX 3090",
    compute_capability=(8, 6),
    sm_count=82,
)
SM87 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA Jetson AGX Orin",
    compute_capability=(8, 7),
    sm_count=16,
)
SM89 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA GeForce RTX 4090",
    compute_capability=(8, 9),
    sm_count=128,
)
SM120 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA RTX PRO 6000",
    compute_capability=(12, 0),
    sm_count=188,
)
SM121 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA GB10",
    compute_capability=(12, 1),
    sm_count=48,
)


def _trellis_query(
    *,
    num_tokens: int = 64,
    hidden_size: int = 768,
    intermediate_size: int = 4096,
    num_experts: int = 512,
    top_k: int = 10,
    activation: str = "silu",
    source_format: str = "exl3",
    trellis_bits: int | float = 2,
    trellis_codebook: str = "mul1",
    trellis_rate_granularity: str = "uniform",
    trellis_pair_kinds: tuple[str, ...] | None = None,
    intermediate_hadamard: bool = False,
    w4a16_block_size_m: int | None = None,
    autotune_effort: str = "default",
    controls: dict[str, object] | None = None,
) -> MoeDecodeQuery:
    default_tile = (
        (64, 256, 64, 256)
        if hidden_size % 256 == 0 and intermediate_size % 256 == 0
        else (64, 128, 64, 128)
    )
    return MoeDecodeQuery(
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        io_dtype="bfloat16",
        activation=activation,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        route_num_experts=num_experts,
        route_logits_dtype="float32",
        source_format=source_format,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w31",
        weight_layouts=("trellis_native",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=w4a16_block_size_m,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(controls or {}),
        autotune_effort=autotune_effort,
        trellis_bits=trellis_bits,
        trellis_tile_config=default_tile,
        intermediate_hadamard=intermediate_hadamard,
        trellis_codebook=trellis_codebook,
        trellis_rate_granularity=trellis_rate_granularity,
        trellis_pair_kinds=trellis_pair_kinds,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_sm86_exl3_prefill_defaults_and_representability(effort: str) -> None:
    """SM86 promotes M>=32 uniform trellis_t256 m8 prefill to 3 stages and occ=2."""
    expected_by_m = {
        1: (None, None, None, 1),
        8: (None, None, None, 1),
        16: (None, None, None, 1),
        32: ((64, 256, 64, 256), 8, 3, 2),
        64: ((64, 256, 64, 256), 8, 3, 2),
        128: ((64, 256, 64, 256), 8, 3, 2),
        256: ((64, 256, 64, 256), 8, 3, 2),
        512: (None, None, None, 1),
        1024: (None, None, None, 1),
    }
    for m, (exp_tile, exp_bsm, exp_stages, exp_occ) in expected_by_m.items():
        q = _trellis_query(num_tokens=m, autotune_effort=effort)
        cfg = TUNING.default_config(q, SM86)
        TUNING.validate_config(q, cfg, SM86)
        choices = [c for _, c in TUNING.choices(q, SM86)]
        assert cfg in choices
        assert cfg.w4a16_tile_config == exp_tile
        assert cfg.w4a16_block_size_m == exp_bsm
        assert cfg.w4a16_pipeline_stages == exp_stages
        assert cfg.w4a16_small_m_occupancy == exp_occ


@pytest.mark.cpu_only
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_sm86_gated_trellis_shapes_and_representability(activation: str) -> None:
    """SM86 selects valid 2-CTA/SM tiles across 256-aligned and 128-aligned shapes."""
    shape_cases = (
        (5120, 1152, 2.5, (128, 128, 64, 256)),
        (5120, 2304, 3, (64, 256, 64, 256)),
        (5248, 1152, 3, (128, 128, 128, 128)),
        (5120, 2048, 4, (64, 256, 64, 256)),
        (5120, 1152, 6, (128, 128, 64, 256)),
    )
    for hidden_size, inter_size, bits, expected_tile in shape_cases:
        for m in (1, 16, 32, 96, 512, 4096):
            q = _trellis_query(
                num_tokens=m,
                hidden_size=hidden_size,
                intermediate_size=inter_size,
                num_experts=384,
                top_k=8,
                activation=activation,
                source_format="b12x_trellis",
                trellis_bits=bits,
            )
            cfg = TUNING.default_config(q, SM86)
            TUNING.validate_config(q, cfg, SM86)
            assert cfg in [c for _, c in TUNING.choices(q, SM86)]
            if 32 <= m <= 96:
                assert cfg.w4a16_block_size_m == 8
                assert cfg.w4a16_pipeline_stages == 3
                assert cfg.w4a16_small_m_occupancy == 2
                assert cfg.w4a16_tile_config == expected_tile
            else:
                assert cfg.w4a16_tile_config is None
                assert cfg.w4a16_pipeline_stages is None
                assert cfg.w4a16_small_m_occupancy == 1


@pytest.mark.cpu_only
def test_sm86_trellis_respects_pins_and_exclusions() -> None:
    """Explicit occupancy pins, full decode table, Hadamard, and pair kinds are honored."""
    q_pinned_1 = _trellis_query(
        num_tokens=64,
        controls={"w4a16_small_m_occupancy": 1, "w4a16_small_m_occupancy_pinned": True},
    )
    cfg_pinned_1 = TUNING.default_config(q_pinned_1, SM86)
    TUNING.validate_config(q_pinned_1, cfg_pinned_1, SM86)
    assert cfg_pinned_1 in [c for _, c in TUNING.choices(q_pinned_1, SM86)]
    assert cfg_pinned_1.w4a16_small_m_occupancy == 1
    assert cfg_pinned_1.w4a16_pipeline_stages is None

    q_pinned_2 = _trellis_query(
        num_tokens=64,
        controls={"w4a16_small_m_occupancy": 2, "w4a16_small_m_occupancy_pinned": True},
    )
    cfg_pinned_2 = TUNING.default_config(q_pinned_2, SM86)
    TUNING.validate_config(q_pinned_2, cfg_pinned_2, SM86)
    assert cfg_pinned_2 in [c for _, c in TUNING.choices(q_pinned_2, SM86)]
    assert cfg_pinned_2.w4a16_small_m_occupancy == 2
    assert cfg_pinned_2.w4a16_pipeline_stages == 3
    assert cfg_pinned_2.w4a16_tile_config == (64, 256, 64, 256)

    q_full = _trellis_query(
        num_tokens=64,
        controls={"trellis_decode_table": "full"},
    )
    cfg_full = TUNING.default_config(q_full, SM86)
    TUNING.validate_config(q_full, cfg_full, SM86)
    assert cfg_full in [c for _, c in TUNING.choices(q_full, SM86)]
    assert cfg_full.w4a16_small_m_occupancy == 1
    assert cfg_full.w4a16_pipeline_stages is None

    for bad_q in (
        _trellis_query(num_tokens=64, intermediate_hadamard=True),
        _trellis_query(num_tokens=64, trellis_pair_kinds=("r2",)),
    ):
        cfg = TUNING.default_config(bad_q, SM86)
        TUNING.validate_config(bad_q, cfg, SM86)
        assert cfg.w4a16_tile_config is None
        assert cfg.w4a16_pipeline_stages is None
        assert cfg.w4a16_small_m_occupancy == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "device",
    [SM80, SM87, SM89, SM120, SM121, None],
    ids=["sm80", "sm87", "sm89", "sm120", "sm121", "none"],
)
def test_non_sm86_and_deviceless_aligned_trellis_defaults_unchanged(
    device: DeviceIdentity | None,
) -> None:
    """SM80, SM87, SM89, SM120, SM121, and deviceless defaults stay unchanged."""
    for m in (1, 32, 64, 256, 512, 1024):
        q = _trellis_query(num_tokens=m, activation="silu")
        cfg = TUNING.default_config(q, device)
        TUNING.validate_config(q, cfg, device)
        assert cfg.w4a16_tile_config is None
        assert cfg.w4a16_pipeline_stages is None
        assert cfg.w4a16_small_m_occupancy == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "device",
    [SM80, SM87, SM89, SM120, None],
    ids=["sm80", "sm87", "sm89", "sm120", "none"],
)
def test_non_sm86_unaligned_trellis_defaults_unchanged(
    device: DeviceIdentity | None,
) -> None:
    """Non-SM86 devices other than SM121 keep unaligned trellis defaults unchanged."""
    for m in (1, 32, 64, 96):
        q = _trellis_query(
            num_tokens=m,
            hidden_size=5120,
            intermediate_size=1152,
            num_experts=384,
            top_k=8,
            source_format="b12x_trellis",
            trellis_bits=3,
        )
        cfg = TUNING.default_config(q, device)
        TUNING.validate_config(q, cfg, device)
        assert cfg.w4a16_tile_config is None
        assert cfg.w4a16_pipeline_stages is None
        assert cfg.w4a16_small_m_occupancy == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm86_uniform_trellis_prefill_occupancy_and_parity_cuda() -> None:
    """Verify SM86 default reaches 2 CTAs/SM with numerical parity and frozen-pool wiring."""
    if torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("SM86 GPU required")

    from b12x.moe._shared.kernels.w4a16.host import (
        make_w4a16_packed_buffers,
        route_pack_capacity,
        select_route_block_size_m,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.execution import run_w4a16_moe
    from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import (
        compile_w4a16_fused_moe,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
    from b12x.moe._shared.trellis_codebooks import MUL1, trellis_tile_i16
    from b12x.moe.fused_moe import (
        ActivationSpec,
        MoEGeometry,
        TrellisConfig,
        TrellisSource,
        plan_weights,
    )
    from b12x.moe.fused_moe._impl import (
        TPMoEScratchCaps,
        _resolve_workspace,
        allocate_tp_moe_workspace_pool,
        materialize_tp_moe_arena_workspaces,
        plan_tp_moe_execution,
    )

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    sms = props.multi_processor_count
    max_smem = props.shared_memory_per_block_optin

    E, H, I, K, bits, m = 64, 768, 1024, 6, 2, 64
    q = _trellis_query(
        num_tokens=m,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        top_k=K,
        trellis_bits=bits,
    )
    cfg = TUNING.default_config(q, SM86)
    assert cfg.w4a16_tile_config == (64, 256, 64, 256)
    assert cfg.w4a16_block_size_m == 8
    assert cfg.w4a16_pipeline_stages == 3
    assert cfg.w4a16_small_m_occupancy == 2

    tile_i16 = trellis_tile_i16(bits)
    gen = torch.Generator(device="cpu").manual_seed(123)
    w13 = torch.randint(
        -32768,
        32768,
        (2, E, H // 16, I // 16, tile_i16),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    w2 = torch.randint(
        -32768, 32768, (E, I // 16, H // 16, tile_i16), generator=gen, dtype=torch.int16
    ).to(device)
    scales = lambda shape: (
        0.05 + 0.05 * torch.rand(shape, generator=gen, dtype=torch.float32)
    ).to(device=device, dtype=torch.float16)
    tile = cfg.w4a16_tile_config
    prepared = prepare_trellis256_moe_weights(
        w13,
        w2,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        activation="silu",
        fc1_tile_n=tile[1],
        fc2_tile_n=tile[3],
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=bits,
        codebook=MUL1,
        gate_suh=scales((E, H)),
        up_suh=scales((E, H)),
        intermediate_rotations=scales((E, 3 * I)),
        down_svh=scales((E, H)),
        tile_config=tile,
    )
    bsm = cfg.w4a16_block_size_m or select_route_block_size_m(m, K, E)
    _, _, max_mb = route_pack_capacity(m * K, bsm, E, topk=K, bucket_tokens=True)

    fl_base = compile_w4a16_fused_moe(
        size_m=m,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        top_k=K,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        moe_block_size=bsm,
        max_m_blocks=max_mb,
        element_dtype="fp16",
        fast_math=True,
        sms=sms,
        max_shared_mem=max_smem,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=bits,
        trellis_codebook="mul1",
        force_tile_config=tile,
        pipeline_stages=None,
        small_m_occupancy=1,
        intermediate_rotation=True,
        full_rotation=True,
        rotation_input_dtype="bf16",
    )
    fl_promo = compile_w4a16_fused_moe(
        size_m=m,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        top_k=K,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        moe_block_size=bsm,
        max_m_blocks=max_mb,
        element_dtype="fp16",
        fast_math=True,
        sms=sms,
        max_shared_mem=max_smem,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=bits,
        trellis_codebook="mul1",
        force_tile_config=tile,
        pipeline_stages=cfg.w4a16_pipeline_stages,
        small_m_occupancy=cfg.w4a16_small_m_occupancy,
        intermediate_rotation=True,
        full_rotation=True,
        rotation_input_dtype="bf16",
    )
    assert fl_base.blocks_per_sm == 1
    assert fl_promo.blocks_per_sm == 2

    x = (0.1 * torch.randn((m, H), generator=gen, dtype=torch.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    logits = torch.randn((m, E), generator=gen, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(logits, k=K, dim=-1)
    topk_w = torch.softmax(topk_vals, dim=-1).to(device=device, dtype=torch.float32)
    topk_ids = topk_ids.to(device=device, dtype=torch.int32)

    bufs = make_w4a16_packed_buffers(
        prepared,
        m=m,
        topk=K,
        dtype=torch.float16,
        device=device,
        full_rotation=True,
        block_size_m=bsm,
    )
    out_base = torch.zeros((m, H), dtype=torch.float32, device=device)
    out_promo = torch.zeros((m, H), dtype=torch.float32, device=device)
    common_kw = dict(
        activation="silu",
        intermediate_cache13=bufs.intermediate_cache13,
        intermediate_cache2=bufs.intermediate_cache2,
        fc1_c_tmp=bufs.fc1_c_tmp,
        fc2_c_tmp=bufs.fc2_c_tmp,
        packed_route_indices=bufs.packed_route_indices,
        block_expert_ids=bufs.block_expert_ids,
        packed_route_count=bufs.packed_route_count,
        expert_offsets=bufs.expert_offsets,
        expert_counts=bufs.expert_counts,
        intermediate_rotation_scales=prepared.intermediate_rotations,
        full_rotation=True,
        suh_gate_table=prepared.gate_suh,
        suh_up_table=prepared.up_suh,
        svh_table=prepared.down_svh,
        rotation_a_gate=bufs.rotation_a_gate,
        rotation_a_up=bufs.rotation_a_up,
        route_mode="packed",
        route_block_size_m=bsm,
    )
    run_w4a16_moe(
        x,
        prepared,
        topk_w,
        topk_ids,
        output=out_base,
        fused_launch=fl_base,
        **common_kw,
    )
    run_w4a16_moe(
        x,
        prepared,
        topk_w,
        topk_ids,
        output=out_promo,
        fused_launch=fl_promo,
        **common_kw,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_base).all()
    assert torch.isfinite(out_promo).all()
    assert (out_promo - out_base).abs().max().item() == 0.0

    # Verify frozen-pool workspace propagation preserves stages=3 and occ=2.
    trellis_cfg = TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": "mul1",
            "rate": {"granularity": "uniform"},
            "scale": {
                "input_scales": {"vectors": "per_expert", "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": "per_expert", "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": {"kind": "none"},
            },
        }
    )
    wp = plan_weights(
        source=TrellisSource(config=trellis_cfg, uniform_bits=bits),
        activation=ActivationSpec(
            mode="a16",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )
    caps = TPMoEScratchCaps(
        max_tokens=m,
        num_topk=K,
        device=device,
        weight_plan=wp._impl,
        quant_mode="w4a16",
        decode_config=cfg,
        core_token_counts=(m,),
    )
    pool = allocate_tp_moe_workspace_pool()
    materialize_tp_moe_arena_workspaces(pool, caps=caps)
    pool.frozen = True
    exec_plan = plan_tp_moe_execution(
        num_tokens=m,
        num_topk=K,
        device=device,
        weight_plan=wp._impl,
        quant_mode="w4a16",
        decode_config=cfg,
    )
    ws = _resolve_workspace(
        pool,
        plan=exec_plan,
        a1_gscale=None,
        a2_gscale=None,
        input_scales_static=True,
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        collect_activation_amax=False,
    )
    assert ws.trellis_tile_config == (64, 256, 64, 256)
    assert ws.planned_pipeline_stages == 3
    assert ws.planned_small_m_occupancy == 2

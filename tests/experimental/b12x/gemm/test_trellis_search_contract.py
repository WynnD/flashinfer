"""Host launch legality and heuristic membership for dense Trellis."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm.trellis_linear._tuning import (
    TUNING,
    TrellisConfig,
    TrellisQuery,
    _shared_memory_bytes,
)
from b12x.moe._shared.kernels.w4a16.kernel.gemm import W4A16GemmKernel
from b12x.preparation import DeviceIdentity


DEVICE = DeviceIdentity("nvidia", (12, 0), 120, "SM120")


def query(layout="native", **changes):
    paired = layout != "native"
    axis = layout[-1] if paired else None
    return replace(
        TrellisQuery(
            max_rows=128,
            in_features=256 if axis == "k" else 4096,
            out_features=256 if axis == "n" else 4096,
            input_dtype="float16",
            compute_dtype="float16",
            output_dtype="float16",
            codebook="mcg",
            bits=3,
            weight_layout=layout,
            pair_kind=layout[:3].upper() if paired else None,
            rate_axis=axis,
        ),
        **changes,
    )


def kernel(q, config):
    return W4A16GemmKernel(
        size_m=q.max_rows,
        size_n=q.out_features,
        size_k=q.in_features,
        num_experts=1,
        top_k=1,
        mul_topk_weights=False,
        tile_n=config.tile_n,
        tile_k=config.tile_k,
        moe_block_size=config.block_rows,
        max_m_blocks=(q.max_rows + config.block_rows - 1) // config.block_rows,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=q.bits,
        trellis_codebook=q.codebook,
        trellis_pair_kind=q.pair_kind,
        trellis_rate_axis=q.rate_axis,
        dense_route_fast_path=True,
        schedule_whole_tiles=True,
    )


def test_three_bit_large_tile_matches_kernel_allocation():
    q = query(autotune_effort="audit")
    config = TrellisConfig(backend="cutedsl", block_rows=64, tile_k=128, tile_n=128)
    assert _shared_memory_bytes(q, config) == 93_184
    assert kernel(q, config).shared_words * 4 == 93_184
    assert config in {config for _, config in TUNING.choices(q, DEVICE)}


@pytest.mark.parametrize("layout", ("native", "p24_k", "p33_k", "p24_n", "p33_n"))
def test_search_memory_accounting_matches_kernel(layout):
    for bits in (2, 3, 4, 5, 6) if layout == "native" else (3,):
        q = query(layout, bits=bits)
        for _, config in TUNING.choices(q, DEVICE):
            assert _shared_memory_bytes(q, config) == kernel(q, config).shared_words * 4


@pytest.mark.parametrize("layout", ("native", "p24_k", "p33_k", "p24_n", "p33_n"))
@pytest.mark.parametrize("rows", (1, 128, 7681, 15361))
def test_defaults_belong_to_every_effort(layout, rows):
    q = query(layout, max_rows=rows)
    default = TUNING.default_config(q, DEVICE)
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        configured = TUNING.configure(active, device=DEVICE)
        configured.space.validate(TUNING.config_payload(default))
        choices = {config for _, config in TUNING.choices(active, DEVICE)}
        assert default in choices
        if effort == "off":
            assert choices == {default}
    if layout.endswith("_n"):
        assert default.tile_n == 256


def test_effort_is_captured_at_query_construction(monkeypatch):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    q = query()
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "max")
    assert q.autotune_effort == "off"
    assert TUNING.parameter_space(q, DEVICE).autotune_effort == "off"


def test_effort_does_not_change_plan_compile_jobs():
    import torch

    from b12x.gemm.trellis_linear._preparation import plan
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight

    low = query(autotune_effort="off")
    maximum = replace(low, autotune_effort="audit")
    empty = torch.empty(0)
    weight = PreparedTrellis256DenseWeight(
        trellis=empty,
        suh=empty,
        svh=empty,
        scale=empty,
        global_scale=empty,
        workspace=empty,
        in_features=low.in_features,
        out_features=low.out_features,
        params_dtype=torch.float16,
        trellis_bits=low.bits,
        trellis_codebook=low.codebook,
    )
    low_plan = plan(low, weight=weight)
    maximum_plan = plan(maximum, weight=weight)
    config = TUNING.default_config(low, DEVICE)
    device = SimpleNamespace(ordinal=0, identity=DEVICE)
    assert TUNING.encode_query(low) != TUNING.encode_query(maximum)
    jobs = low_plan._compile_jobs(config, device)
    assert jobs == maximum_plan._compile_jobs(config, device)
    assert jobs[0].args[0]["autotune_effort"] == "default"


SM121_DEVICE = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
SM120_84_DEVICE = DeviceIdentity("nvidia", (12, 0), 84, "SM120")
SM103_DEVICE = DeviceIdentity("nvidia", (10, 3), 148, "SM103")


@pytest.mark.parametrize(
    ("max_rows", "out_features", "expected"),
    [
        (1, 1024, (8, 128, 64)),
        (8, 3072, (8, 128, 64)),
        (9, 2048, (16, 128, 64)),
        (16, 3072, (16, 128, 64)),
        (17, 2560, (32, 128, 64)),
        (33, 1536, (48, 128, 64)),
        (49, 3072, (64, 128, 64)),
        (64, 3072, (64, 128, 64)),
        (1, 4096, (8, 64, 128)),
        (16, 5120, (16, 64, 128)),
        (64, 6144, (64, 64, 128)),
        (1, 8192, (8, 64, 256)),
        (48, 12288, (48, 64, 256)),
        (64, 12288, (64, 64, 256)),
        (65, 1024, (64, 128, 64)),
        (128, 1536, (64, 128, 64)),
        (128, 2048, (64, 64, 128)),
        (128, 3072, (64, 64, 128)),
        (128, 4096, (64, 64, 256)),
        (128, 6144, (64, 64, 256)),
        # Multi-wave wide projections (N > 48 * 256 = 12288) keep tight row
        # tiles and narrow tile_n only when SM wave utilization strictly improves.
        (1, 12800, (16, 64, 128)),
        (16, 12800, (16, 64, 128)),
        (32, 12800, (32, 128, 64)),
        (48, 12800, (48, 128, 64)),
        (64, 12800, (64, 128, 64)),
        (65, 12800, (48, 64, 128)),
        (96, 12800, (48, 64, 128)),
        (128, 12800, (64, 64, 128)),
        (1, 12928, (16, 64, 128)),
        (32, 12928, (32, 128, 64)),
        (128, 12928, (64, 64, 128)),
        (1, 14336, (16, 64, 128)),
        (32, 14336, (32, 128, 64)),
        (96, 14336, (48, 64, 128)),
        (128, 14336, (64, 64, 128)),
        (1, 15360, (16, 64, 128)),
        (48, 15360, (48, 128, 64)),
        (65, 15360, (48, 64, 128)),
        (128, 15360, (64, 64, 128)),
        (1, 16384, (16, 64, 128)),
        (32, 16384, (32, 64, 128)),
        (64, 16384, (64, 64, 128)),
        (96, 16384, (48, 64, 256)),
        (128, 16384, (64, 64, 256)),
        (1, 18432, (16, 64, 128)),
        (32, 18432, (32, 64, 128)),
        (64, 18432, (64, 64, 128)),
        (96, 18432, (48, 64, 256)),
        (128, 18432, (64, 64, 256)),
        (1, 20480, (16, 64, 256)),
        (32, 20480, (32, 64, 256)),
        (64, 20480, (64, 64, 256)),
        (96, 20480, (48, 64, 128)),
        (128, 20480, (64, 64, 128)),
        (1, 24576, (16, 64, 256)),
        (64, 24576, (64, 64, 256)),
        (96, 24576, (48, 64, 256)),
        (128, 24576, (64, 64, 256)),
        (1, 36864, (16, 64, 256)),
        (128, 36864, (64, 64, 256)),
        # Narrow prefill (max_rows > 128 with M64 tasks < 48) fills one SM121 wave;
        # already-saturated or non-overflowing prefill falls through to generic geometry.
        (129, 1024, (64, 128, 64)),
        (129, 18432, (64, 64, 256)),
        (256, 4096, (48, 64, 128)),
        (512, 4096, (64, 64, 256)),
    ],
)
def test_sm121_wave_filling_defaults(max_rows, out_features, expected):
    q = query(max_rows=max_rows, in_features=4096, out_features=out_features, bits=4)
    default = TUNING.default_config(q, SM121_DEVICE)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected
    TUNING.validate_config(q, default, SM121_DEVICE)


@pytest.mark.parametrize("layout", ("native", "p24_k", "p33_k", "p24_n", "p33_n"))
@pytest.mark.parametrize("rows", (1, 16, 64, 128, 256))
def test_sm121_defaults_valid_and_in_choices_across_rates(layout, rows):
    for bits in (2, 3, 4, 5, 6) if layout == "native" else (3,):
        q = query(layout, max_rows=rows, bits=bits)
        default = TUNING.default_config(q, SM121_DEVICE)
        TUNING.validate_config(q, default, SM121_DEVICE)
        if layout.endswith("_n"):
            assert default.tile_n == 256
        for effort in ("off", "default", "audit"):
            active = replace(q, autotune_effort=effort)
            choices = {cfg for _, cfg in TUNING.choices(active, SM121_DEVICE)}
            assert default in choices
            if effort == "off":
                assert choices == {default}


@pytest.mark.parametrize(
    "out_features", (12800, 12928, 14336, 15360, 16384, 18432, 20480, 24576)
)
@pytest.mark.parametrize("rows", (1, 16, 32, 48, 64, 65, 96, 128))
def test_sm121_wide_multiwave_defaults_valid_and_in_choices_across_rates(
    out_features, rows
):
    for bits in (2, 3, 4, 5, 6):
        q = query(max_rows=rows, in_features=4096, out_features=out_features, bits=bits)
        default = TUNING.default_config(q, SM121_DEVICE)
        TUNING.validate_config(q, default, SM121_DEVICE)
        for effort in ("off", "default", "audit"):
            active = replace(q, autotune_effort=effort)
            choices = {cfg for _, cfg in TUNING.choices(active, SM121_DEVICE)}
            assert default in choices
            if effort == "off":
                assert choices == {default}


@pytest.mark.parametrize("non_sm121", (DEVICE, SM120_84_DEVICE, SM103_DEVICE))
@pytest.mark.parametrize("out_features", (1024, 2048, 4096, 6144, 8192, 14336, 18432))
@pytest.mark.parametrize("rows", (1, 16, 64, 128))
def test_non_sm121_defaults_preserved(non_sm121, out_features, rows):
    q = query(max_rows=rows, in_features=4096, out_features=out_features, bits=4)
    default = TUNING.default_config(q, non_sm121)
    assert (default.block_rows, default.tile_k, default.tile_n) == (64, 64, 256)
    assert TUNING.candidate_contract_version == 6


SM89_DEVICE = DeviceIdentity("nvidia", (8, 9), 128, "SM89")


@pytest.mark.parametrize(
    ("max_rows", "in_features", "out_features", "bits", "expected"),
    [
        # Narrow prefill single-wave SM121 fill (base M64 tasks < 48).
        (129, 4096, 128, 4, (16, 128, 64)),
        (192, 5120, 128, 4, (16, 128, 64)),
        (512, 5120, 128, 4, (32, 128, 64)),
        (2048, 4096, 128, 4, (48, 128, 128)),
        (129, 4096, 256, 4, (16, 128, 64)),
        (192, 5120, 256, 4, (16, 128, 64)),
        (256, 5120, 256, 4, (32, 128, 64)),
        (512, 5120, 256, 4, (48, 128, 64)),
        (1024, 5120, 256, 4, (48, 128, 128)),
        (2048, 4096, 256, 4, (48, 64, 256)),
        (129, 4096, 512, 4, (32, 128, 64)),
        (192, 5120, 512, 4, (32, 128, 64)),
        (256, 5120, 512, 4, (48, 128, 64)),
        (512, 5120, 512, 4, (48, 128, 128)),
        (1024, 5120, 512, 4, (48, 64, 256)),
        (256, 5120, 640, 4, (64, 128, 64)),
        (512, 5120, 640, 4, (64, 64, 128)),
        (192, 5120, 1024, 4, (64, 128, 64)),
        (256, 5120, 1024, 4, (48, 128, 128)),
        (512, 5120, 1024, 4, (48, 64, 256)),
        (192, 5120, 1408, 4, (48, 128, 128)),
        (256, 5120, 1408, 4, (64, 64, 128)),
        (160, 5120, 1536, 4, (48, 128, 128)),
        (192, 5120, 1536, 4, (48, 128, 128)),
        (192, 5120, 1536, 6, (48, 64, 128)),
        (256, 5120, 1536, 3, (64, 128, 128)),
        (256, 5120, 1536, 4, (64, 64, 128)),
        (256, 5120, 1536, 6, (64, 64, 128)),
        (384, 5120, 1536, 4, (48, 64, 256)),
        (192, 4096, 2048, 3, (64, 128, 128)),
        (192, 4096, 2048, 4, (64, 64, 128)),
        (192, 4096, 2048, 6, (64, 64, 128)),
        (160, 4096, 2560, 4, (48, 64, 256)),
        (256, 4096, 2560, 4, (64, 64, 256)),
        (160, 4096, 3072, 4, (48, 64, 256)),
        (192, 4096, 3072, 4, (48, 64, 256)),
        (256, 4096, 3072, 4, (64, 64, 256)),
        # Multi-wave mid-batch N <= 12288 (N % 256 == 0).
        (65, 4096, 8448, 4, (48, 64, 128)),
        (96, 4096, 8448, 4, (48, 64, 128)),
        (128, 4096, 8448, 4, (64, 64, 128)),
        (65, 4096, 9216, 4, (48, 64, 128)),
        (96, 4096, 9216, 4, (48, 64, 128)),
        (96, 4096, 9216, 6, (48, 64, 128)),
        (128, 4096, 9216, 4, (64, 64, 128)),
        (128, 4096, 9216, 6, (64, 64, 128)),
        (96, 4096, 9472, 4, (48, 64, 256)),
        (128, 4096, 9472, 4, (64, 64, 256)),
        (96, 5120, 10240, 4, (48, 64, 256)),
        (128, 5120, 10240, 4, (64, 64, 256)),
        (96, 4096, 12288, 4, (48, 64, 256)),
        (128, 4096, 12288, 4, (64, 64, 256)),
        # 2-CTA/SM shared-memory boundary at 97..128 rows, N <= 8192 (bits <= 5 vs bits == 6).
        (128, 7168, 7168, 4, (48, 64, 128)),
        (128, 7168, 7168, 5, (48, 64, 128)),
        (128, 7168, 7168, 6, (64, 64, 128)),
        (128, 4096, 8192, 4, (48, 64, 128)),
        (128, 4096, 8192, 6, (64, 64, 128)),
        # Multi-wave non-256-multiple N (N % 256 == 128, N <= 12288).
        (1, 4096, 6272, 4, (16, 64, 128)),
        (16, 4096, 6272, 4, (16, 64, 128)),
        (32, 4096, 6272, 4, (32, 64, 128)),
        (48, 4096, 6272, 4, (48, 64, 128)),
        (64, 4096, 6272, 4, (64, 128, 64)),
        (96, 4096, 6272, 4, (48, 64, 128)),
        (128, 4096, 6272, 4, (48, 64, 128)),
        (128, 4096, 6272, 6, (64, 64, 128)),
        (16, 4096, 7296, 4, (16, 64, 128)),
        (64, 4096, 7296, 4, (64, 128, 64)),
        (128, 4096, 7296, 4, (48, 64, 128)),
        (16, 4096, 8320, 4, (16, 64, 128)),
        (64, 4096, 8320, 4, (64, 128, 64)),
        (96, 4096, 8320, 4, (48, 64, 128)),
        (128, 4096, 8320, 4, (64, 64, 128)),
        (64, 4096, 9344, 4, (64, 64, 128)),
        (96, 5120, 3200, 4, (48, 64, 128)),
        (128, 5120, 3200, 4, (48, 64, 128)),
        (96, 4096, 3968, 4, (48, 64, 128)),
        (128, 4096, 3968, 4, (48, 64, 128)),
        (128, 4096, 3968, 6, (64, 64, 128)),
        (128, 4096, 5248, 4, (48, 64, 128)),
        (128, 4096, 5248, 6, (64, 64, 128)),
        (96, 4096, 10368, 4, (48, 64, 128)),
        (128, 4096, 10368, 4, (64, 64, 128)),
        # 3-wave spill overflow guard vs preserved 3-wave M48/N256 cases.
        (256, 4096, 6400, 4, (64, 64, 256)),
        (256, 4096, 6912, 4, (64, 64, 256)),
        (256, 7168, 7168, 4, (64, 64, 256)),
        (256, 7168, 7168, 6, (64, 64, 256)),
        (512, 4096, 3584, 4, (64, 64, 256)),
        (192, 4096, 9472, 4, (64, 64, 256)),
        (129, 4096, 9472, 4, (48, 64, 256)),
        (160, 4096, 9216, 4, (48, 64, 256)),
        (192, 4096, 9216, 4, (48, 64, 256)),
        (320, 5120, 5120, 4, (48, 64, 256)),
        (384, 4096, 4608, 4, (48, 64, 256)),
        (448, 4096, 3584, 4, (48, 64, 256)),
    ],
)
def test_sm121_prefill_and_midbatch_defaults(
    max_rows, in_features, out_features, bits, expected
):
    q = query(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
    )
    default = TUNING.default_config(q, SM121_DEVICE)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected
    TUNING.validate_config(q, default, SM121_DEVICE)
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        plan = TUNING.eligible_plan(active, SM121_DEVICE)
        configs = {cfg for _, cfg in plan.candidates}
        assert default in configs
        if effort == "off":
            assert configs == {default}


@pytest.mark.parametrize(
    ("layout", "max_rows", "in_features", "out_features", "expected"),
    [
        ("p24_n", 160, 3584, 256, (16, 64, 256)),
        ("p24_n", 256, 3584, 256, (16, 64, 256)),
        ("p24_n", 512, 3584, 256, (16, 64, 256)),
        ("p24_n", 1024, 3584, 256, (32, 64, 256)),
        ("p33_n", 256, 3584, 256, (16, 64, 256)),
        ("p24_k", 192, 256, 1536, (48, 128, 128)),
        ("p24_k", 256, 256, 1536, (64, 64, 128)),
        ("p33_k", 192, 256, 1536, (48, 128, 128)),
    ],
)
def test_sm121_paired_layout_prefill_defaults(
    layout, max_rows, in_features, out_features, expected
):
    q = query(
        layout,
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=3,
    )
    default = TUNING.default_config(q, SM121_DEVICE)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected
    TUNING.validate_config(q, default, SM121_DEVICE)
    if layout.endswith("_n"):
        assert default.tile_n == 256


@pytest.mark.parametrize("bad_sm_count", (None, 0, -1, True))
def test_sm121_defensive_sm_count_guard(bad_sm_count):
    from b12x.gemm.trellis_linear._tuning import _sm121_wave_filling_default

    q = query(max_rows=192, in_features=5120, out_features=1536, bits=4)
    bad_device = SimpleNamespace(compute_capability=(12, 1), sm_count=bad_sm_count)
    assert _sm121_wave_filling_default(q, bad_device) is None


@pytest.mark.parametrize(
    "non_sm121", (DEVICE, SM120_84_DEVICE, SM103_DEVICE, SM89_DEVICE)
)
@pytest.mark.parametrize(
    ("max_rows", "in_features", "out_features", "bits", "expected"),
    [
        (192, 5120, 256, 4, (64, 64, 256)),
        (192, 5120, 1536, 4, (64, 64, 256)),
        (256, 7168, 7168, 4, (64, 64, 256)),
        (96, 4096, 9216, 4, (64, 64, 256)),
        (128, 4096, 9216, 4, (64, 64, 256)),
        (16, 4096, 6272, 4, (64, 64, 128)),
        (96, 4096, 3968, 4, (64, 64, 128)),
        (128, 4096, 3968, 4, (64, 64, 128)),
    ],
)
def test_non_sm121_prefill_and_midbatch_defaults_unchanged(
    non_sm121, max_rows, in_features, out_features, bits, expected
):
    q = query(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
    )
    default = TUNING.default_config(q, non_sm121)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected


def test_sm121_and_non_sm121_fuzz_sweep_validity_and_reachability():
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        _trellis256_dense_launch_geometry,
    )

    shapes = [
        (1, 4096, 256),
        (16, 4096, 6272),
        (48, 4096, 7296),
        (64, 4096, 8320),
        (65, 4096, 9216),
        (96, 4096, 3968),
        (96, 4096, 9216),
        (96, 5120, 10240),
        (128, 4096, 3968),
        (128, 4096, 7168),
        (128, 4096, 9216),
        (128, 4096, 12288),
        (128, 7168, 18432),
        (129, 4096, 256),
        (160, 5120, 1536),
        (192, 5120, 1536),
        (192, 4096, 9472),
        (256, 7168, 7168),
        (256, 4096, 3968),
        (512, 5120, 512),
        (512, 4096, 3584),
        (1024, 5120, 256),
        (2048, 5120, 5120),
    ]
    for max_rows, in_features, out_features in shapes:
        for bits, codebook in ((2, "mcg"), (3, "lut_e4m3"), (4, "mcg"), (6, "mcg")):
            for dtype in ("float16", "bfloat16"):
                q = query(
                    max_rows=max_rows,
                    in_features=in_features,
                    out_features=out_features,
                    bits=bits,
                    codebook=codebook,
                    input_dtype=dtype,
                    compute_dtype=dtype,
                    output_dtype=dtype,
                )
                sm121_default = TUNING.default_config(q, SM121_DEVICE)
                TUNING.validate_config(q, sm121_default, SM121_DEVICE)
                off_plan = TUNING.eligible_plan(
                    replace(q, autotune_effort="off"), SM121_DEVICE
                )
                assert {cfg for _, cfg in off_plan.candidates} == {sm121_default}
                default_plan = TUNING.eligible_plan(
                    replace(q, autotune_effort="default"), SM121_DEVICE
                )
                assert sm121_default in {cfg for _, cfg in default_plan.candidates}
                for non_sm121 in (DEVICE, SM103_DEVICE, SM89_DEVICE):
                    br, (tk, tn) = _trellis256_dense_launch_geometry(
                        size_m=max_rows,
                        size_k=in_features,
                        size_n=out_features,
                        sms=non_sm121.sm_count,
                    )
                    assert TUNING.default_config(q, non_sm121) == TrellisConfig(
                        backend="cutedsl", block_rows=br, tile_k=tk, tile_n=tn
                    )


SM80_DEVICE = DeviceIdentity("nvidia", (8, 0), 108, "SM80")
SM86_DEVICE = DeviceIdentity("nvidia", (8, 6), 82, "SM86")
SM87_DEVICE = DeviceIdentity("nvidia", (8, 7), 16, "SM87")


@pytest.mark.parametrize("device", (SM80_DEVICE, SM86_DEVICE, SM89_DEVICE))
@pytest.mark.parametrize("bits", (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6))
@pytest.mark.parametrize("rows", (1, 4, 8))
@pytest.mark.parametrize("dtype", ("float16", "bfloat16"))
def test_small_m_gemv_eligible_defaults_and_smem_contract(device, bits, rows, dtype):
    from b12x.gemm.trellis_linear._small_m_gemv import (
        TrellisMul1FusedSmallMKernel,
        _SM8X_MAX_SHARED_BYTES,
        is_small_m_gemv_eligible,
        select_small_m_config,
        small_m_gemv_scratch_elements,
        small_m_gemv_shared_memory_bytes,
    )

    q = query(
        max_rows=rows,
        in_features=4096,
        out_features=4096,
        input_dtype=dtype,
        compute_dtype="float16",
        output_dtype=dtype,
        codebook="mul1",
        bits=bits,
    )
    assert is_small_m_gemv_eligible(q, device)
    default = TUNING.default_config(q, device)
    assert default == TrellisConfig(
        backend="small_m_gemv", block_rows=8, tile_k=128, tile_n=128
    )
    TUNING.validate_config(q, default, device)
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        choices = {cfg for _, cfg in TUNING.choices(active, device)}
        if effort == "off":
            assert choices == {default}
        else:
            assert default in choices
            assert any(cfg.backend == "cutedsl" for cfg in choices)

    warps_k, split_k = select_small_m_config(
        m_rows=rows,
        size_k=q.in_features,
        size_n=q.out_features,
        bits=bits,
        sm_count=device.sm_count,
    )
    kernel_obj = TrellisMul1FusedSmallMKernel(
        m_rows=rows,
        size_k=q.in_features,
        size_n=q.out_features,
        bits=bits,
        in_is_bf16=(dtype == "bfloat16"),
        out_is_bf16=(dtype == "bfloat16"),
        warps_k=warps_k,
        split_k=split_k,
    )
    smem = small_m_gemv_shared_memory_bytes(
        m_rows=rows,
        size_k=q.in_features,
        size_n=q.out_features,
        bits=bits,
        sm_count=device.sm_count,
    )
    assert smem == kernel_obj.shared_memory_bytes <= _SM8X_MAX_SHARED_BYTES
    scratch_elems = small_m_gemv_scratch_elements(
        m_rows=rows,
        size_k=q.in_features,
        size_n=q.out_features,
        bits=bits,
        sm_count=device.sm_count,
    )
    expected_scratch = (
        128 if split_k <= 1 else (q.out_features // 128) * split_k * rows * 128
    )
    assert scratch_elems == expected_scratch


@pytest.mark.parametrize(
    ("device", "changes"),
    [
        # Untested Jetson SM87 and SM12x are excluded.
        (SM87_DEVICE, {}),
        (DEVICE, {}),
        (SM121_DEVICE, {}),
        # M > 8, non-MUL1 codebook, BF16 compute, and paired layouts fall back to cutedsl.
        (SM86_DEVICE, {"max_rows": 9}),
        (SM86_DEVICE, {"codebook": "mcg"}),
        (SM89_DEVICE, {"codebook": "lut_e4m3"}),
        (SM86_DEVICE, {"compute_dtype": "bfloat16"}),
        # Custom supplied transforms must never silently run the hardcoded WHT.
        (SM86_DEVICE, {"transform_mode": "supplied"}),
        # Any caller-provided intermediate workspace stays on cutedsl.
        (SM86_DEVICE, {"gemm_output_provided": True}),
        (SM86_DEVICE, {"input_f16_provided": True}),
        (SM86_DEVICE, {"rotated_f16_provided": True}),
        (SM86_DEVICE, {"rotated_compute_provided": True}),
        (SM86_DEVICE, {"gemm_output_f16_provided": True}),
        (SM86_DEVICE, {"output_f16_provided": True}),
    ],
)
def test_small_m_gemv_ineligible_cases_stay_on_cutedsl(device, changes):
    from b12x.gemm.trellis_linear._small_m_gemv import is_small_m_gemv_eligible

    base = query(
        max_rows=4,
        in_features=4096,
        out_features=4096,
        input_dtype="bfloat16",
        compute_dtype="float16",
        output_dtype="bfloat16",
        codebook="mul1",
        bits=4,
    )
    q = replace(base, **changes)
    assert not is_small_m_gemv_eligible(q, device)
    default = TUNING.default_config(q, device)
    assert default.backend == "cutedsl"
    TUNING.validate_config(q, default, device)
    with pytest.raises(ValueError, match="invalid small_m_gemv"):
        TUNING.validate_config(
            q,
            TrellisConfig(backend="small_m_gemv", block_rows=8, tile_k=128, tile_n=128),
            device,
        )


@pytest.mark.parametrize(
    ("device", "layout", "changes"),
    [
        (
            SM80_DEVICE,
            "native",
            {"codebook": "lut_e4m3", "bits": 3, "compute_dtype": "float16"},
        ),
        (
            SM86_DEVICE,
            "native",
            {"codebook": "lut_e4m3", "bits": 3, "compute_dtype": "float16"},
        ),
        (
            SM86_DEVICE,
            "native",
            {"codebook": "lut_e4m3", "bits": 3, "compute_dtype": "bfloat16"},
        ),
        (
            SM89_DEVICE,
            "native",
            {"codebook": "lut_e4m3", "bits": 3, "compute_dtype": "bfloat16"},
        ),
        (SM86_DEVICE, "p24_k", {}),
        (SM89_DEVICE, "p33_n", {}),
    ],
)
def test_sm8x_unsupported_codebooks_and_pair_layouts_fail_closed(
    device, layout, changes
):
    q = query(layout, **changes)
    cfg = TUNING.default_config(q, device)
    with pytest.raises(ValueError):
        TUNING.validate_query(q, device)
    with pytest.raises(ValueError):
        TUNING.validate_config(q, cfg, device)


@pytest.mark.parametrize(
    ("device", "layout", "changes"),
    [
        (SM80_DEVICE, "native", {"codebook": "mul1", "bits": 1}),
        (SM86_DEVICE, "native", {"codebook": "mcg", "bits": 4}),
        (SM86_DEVICE, "native", {"codebook": "lut_fp16", "bits": 5}),
        (
            SM89_DEVICE,
            "native",
            {"codebook": "lut_e4m3", "bits": 3, "compute_dtype": "float16"},
        ),
        (
            DEVICE,
            "native",
            {"codebook": "lut_e4m3", "bits": 3, "compute_dtype": "bfloat16"},
        ),
    ],
)
def test_sm8x_supported_codebooks_and_layouts_pass(device, layout, changes):
    q = query(layout, **changes)
    cfg = TUNING.default_config(q, device)
    TUNING.validate_query(q, device)
    TUNING.validate_config(q, cfg, device)


def test_compile_jobs_gate_builtin_hadamard_and_expose_dependencies(monkeypatch):
    import sys
    import types
    import torch

    from b12x._lib.hadamard import had_r_128
    from b12x.gemm.trellis_linear._preparation import (
        _TrellisExecutionState,
        _uses_builtin_hadamard,
        plan,
        query_from_weight,
    )
    from b12x.gemm.trellis_linear._small_m_gemv import is_small_m_gemv_eligible
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        _resolve_exl3_hadamard_128,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight

    empty = torch.empty(0)
    weight = PreparedTrellis256DenseWeight(
        trellis=empty,
        suh=empty,
        svh=empty,
        scale=empty,
        global_scale=empty,
        workspace=empty,
        in_features=4096,
        out_features=4096,
        params_dtype=torch.float16,
        trellis_bits=4,
        trellis_codebook="mul1",
    )
    device_sm120 = SimpleNamespace(ordinal=0, identity=DEVICE)
    device_sm86 = SimpleNamespace(
        ordinal=0, compute_capability=(8, 6), identity=SM86_DEVICE
    )
    cutedsl_cfg = TrellisConfig(backend="cutedsl", block_rows=64, tile_k=64, tile_n=256)
    small_m_cfg = TrellisConfig(
        backend="small_m_gemv", block_rows=8, tile_k=128, tile_n=128
    )

    # Custom supplied transform does not compile builtin had_pre/had_post.
    custom_had = lambda *a, **kw: None  # noqa: E731
    q_custom = query(
        max_rows=4,
        codebook="mul1",
        bits=4,
        transform_mode="supplied",
    )
    assert not _uses_builtin_hadamard(custom_had)
    jobs_custom = plan(q_custom, weight=weight, hadamard_128=custom_had)._compile_jobs(
        cutedsl_cfg, device_sm120
    )
    assert jobs_custom[0].args[-1] is False

    # Explicit b12x._lib.hadamard.had_r_128 compiles builtin had_pre/had_post on cutedsl.
    assert _uses_builtin_hadamard(had_r_128)
    jobs_builtin = plan(q_custom, weight=weight, hadamard_128=had_r_128)._compile_jobs(
        cutedsl_cfg, device_sm120
    )
    assert jobs_builtin[0].args[-1] is True

    q_ext = query(max_rows=4, codebook="mul1", bits=4, transform_mode="extension")
    q_builtin = query(max_rows=4, codebook="mul1", bits=4, transform_mode="builtin")
    assert is_small_m_gemv_eligible(q_ext, device_sm86)
    assert is_small_m_gemv_eligible(q_builtin, device_sm86)
    assert not is_small_m_gemv_eligible(q_custom, device_sm86)

    # When exllamav3_ext is importable, transform_mode="extension" skips builtin had_pre/had_post.
    fake_ext = types.ModuleType("exllamav3_ext")
    fake_ext.had_r_128 = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "exllamav3_ext", fake_ext)
    assert (
        query_from_weight(
            weight, max_rows=4, input_dtype=torch.bfloat16
        ).transform_mode
        == "extension"
    )
    assert not _uses_builtin_hadamard(None)
    assert _resolve_exl3_hadamard_128(None) is fake_ext.had_r_128
    jobs_ext = plan(q_ext, weight=weight)._compile_jobs(cutedsl_cfg, device_sm120)
    assert jobs_ext[0].args[-1] is False
    jobs_builtin = plan(q_builtin, weight=weight)._compile_jobs(
        cutedsl_cfg, device_sm120
    )
    assert jobs_builtin[0].args[-1] is True
    jobs_builtin_small = plan(q_builtin, weight=weight)._compile_jobs(
        small_m_cfg, device_sm86
    )
    assert jobs_builtin_small[0].args[-1] is False

    # Stub/namespace exllamav3_ext lacking had_r_128 falls back to builtin had_r_128.
    stub_ext = types.ModuleType("exllamav3_ext")
    monkeypatch.setitem(sys.modules, "exllamav3_ext", stub_ext)
    assert _uses_builtin_hadamard(None)
    assert (
        query_from_weight(
            weight, max_rows=4, input_dtype=torch.bfloat16
        ).transform_mode
        == "builtin"
    )
    jobs_ext_stub = plan(q_ext, weight=weight)._compile_jobs(
        cutedsl_cfg, device_sm120
    )
    assert jobs_ext_stub[0].args[-1] is False
    assert _resolve_exl3_hadamard_128(None) is had_r_128

    # When exllamav3_ext is absent, extension requires the extension transform;
    # builtin compiles had_pre/had_post on cutedsl and skips them on small_m_gemv.
    monkeypatch.setitem(sys.modules, "exllamav3_ext", None)
    assert _uses_builtin_hadamard(None)
    assert (
        query_from_weight(
            weight, max_rows=4, input_dtype=torch.bfloat16
        ).transform_mode
        == "builtin"
    )
    with pytest.raises(RuntimeError, match="requires exllamav3_ext.had_r_128"):
        _resolve_exl3_hadamard_128(None, allow_builtin_fallback=False)
    jobs_fallback = plan(q_ext, weight=weight)._compile_jobs(cutedsl_cfg, device_sm120)
    assert jobs_fallback[0].args[-1] is False
    jobs_builtin_fallback = plan(q_builtin, weight=weight)._compile_jobs(
        cutedsl_cfg, device_sm120
    )
    assert jobs_builtin_fallback[0].args[-1] is True
    jobs_builtin_small = plan(q_builtin, weight=weight)._compile_jobs(
        small_m_cfg, device_sm86
    )
    assert jobs_builtin_small[0].args[-1] is False

    # __b12x_dependencies__ exposes hadamard programs alongside launch.kernel when present.
    gemm_prog = object()
    had_pre_prog = object()
    had_pre_f16_prog = object()
    had_post_prog = object()
    state = _TrellisExecutionState(
        query=q_ext,
        weight=weight,
        device=torch.device("cpu"),
        launch=SimpleNamespace(kernel=gemm_prog),
        execution_lut=None,
        hadamard_128=had_r_128,
        grid_cap=1,
        c_tmp_owner=None,
        hadamard_programs=(had_pre_prog, had_pre_f16_prog, had_post_prog),
    )
    assert state.__b12x_dependencies__ == (
        gemm_prog,
        had_pre_prog,
        had_pre_f16_prog,
        had_post_prog,
    )


def test_compile_trellis_prefetches_had_pre_f16_fallback_for_bf16(monkeypatch):
    from contextlib import contextmanager
    import torch

    from b12x._lib import hadamard as had_mod
    from b12x.gemm.trellis_linear._preparation import _compile_trellis
    from b12x.moe._shared.kernels.w4a16.kernel import gemm_launch

    @contextmanager
    def fake_cuda_device(_ordinal):
        yield

    had_calls = []
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(gemm_launch, "compile_w4a16_gemm", lambda **kw: "gemm_prog")
    monkeypatch.setattr(
        had_mod,
        "_compile_hadamard_128",
        lambda *args: (had_calls.append(args), ("had", args))[1],
    )
    _compile_trellis.cache_clear()
    try:
        cfg_payload = TUNING.encode_config(
            TrellisConfig(backend="cutedsl", block_rows=64, tile_k=64, tile_n=256)
        )
        # BF16 with input_f16_provided=False must prefetch both BF16->FP16 and FP16->FP16
        # had_pre specializations so misaligned BF16 runtime inputs never miss under freeze.
        q_bf16 = query(
            max_rows=4,
            codebook="mul1",
            bits=4,
            input_dtype="bfloat16",
            compute_dtype="float16",
            output_dtype="bfloat16",
            input_f16_provided=False,
        )
        progs_bf16 = _compile_trellis(
            TUNING.encode_query(q_bf16), cfg_payload, 0, 82, True
        )
        assert set(progs_bf16.keys()) == {
            "gemm",
            "had_pre",
            "had_pre_f16_fallback",
            "had_post",
        }
        assert had_calls == [
            ("bfloat16", "float16", "float16", True, False, 0),
            ("float16", "float16", "float16", True, False, 0),
            ("float16", "bfloat16", "float16", False, True, 0),
        ]

        # When input_f16_provided=True, had_pre is already float16 so no duplicate fallback is needed.
        had_calls.clear()
        q_bf16_staged = replace(q_bf16, input_f16_provided=True)
        progs_staged = _compile_trellis(
            TUNING.encode_query(q_bf16_staged), cfg_payload, 0, 82, True
        )
        assert set(progs_staged.keys()) == {"gemm", "had_pre", "had_post"}
        assert had_calls == [
            ("float16", "float16", "float16", True, False, 0),
            ("float16", "bfloat16", "float16", False, True, 0),
        ]
    finally:
        _compile_trellis.cache_clear()


def test_small_m_counters_device_constant_contract_and_persistent_memory():
    import torch
    from _flashinfer_device_constants import (
        DeviceConstantScope,
        clear_device_constants,
        lookup_device_constant,
        persistent_constant_allocator,
    )
    from b12x.gemm.trellis_linear._preparation import plan
    from b12x.gemm.trellis_linear._small_m_gemv import (
        _SMALL_M_COUNTERS_CONSTANT,
        get_small_m_counters,
        small_m_counters_bucket,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight

    scope = DeviceConstantScope()
    with persistent_constant_allocator(None, scope=scope):
        c1 = get_small_m_counters(torch.device("cpu"), 32)
        c2 = get_small_m_counters(torch.device("cpu"), 64)
        assert c1 is c2
        assert c1.dtype == torch.uint32
        assert c1.numel() == small_m_counters_bucket(32) == 4096
        assert int(c1.sum().item()) == 0
        assert (
            lookup_device_constant(
                _SMALL_M_COUNTERS_CONSTANT, torch.device("cpu"), key=(4096,)
            )
            is c1
        )
        clear_device_constants(name=_SMALL_M_COUNTERS_CONSTANT, scope=scope)
        assert (
            lookup_device_constant(
                _SMALL_M_COUNTERS_CONSTANT, torch.device("cpu"), key=(4096,)
            )
            is None
        )

    # PersistentMemory accounts for small_m_counters on small_m_gemv plans.
    empty = torch.empty(0)
    weight = PreparedTrellis256DenseWeight(
        trellis=empty,
        suh=empty,
        svh=empty,
        scale=empty,
        global_scale=empty,
        workspace=empty,
        in_features=4096,
        out_features=4096,
        params_dtype=torch.float16,
        trellis_bits=4,
        trellis_codebook="mul1",
    )
    from b12x.preparation.types import _plan_scope

    q = query(max_rows=2, codebook="mul1", bits=4)
    p = plan(q, weight=weight)
    cfg = TrellisConfig(backend="small_m_gemv", block_rows=8, tile_k=128, tile_n=128)
    with _plan_scope(p):
        mem = p._memory_requirements(
            cfg, SimpleNamespace(ordinal=0, identity=SM86_DEVICE)
        )
    counter_entries = [
        entry
        for entry in mem.persistent
        if isinstance(entry.key, tuple)
        and entry.key[0] == "gemm.trellis_linear.small_m_counters"
    ]
    assert len(counter_entries) == 1
    assert counter_entries[0].key == (
        "gemm.trellis_linear.small_m_counters",
        p,
        0,
    )
    assert counter_entries[0].required_nbytes == (4096 // 128) * 4


def test_small_m_counters_are_isolated_per_plan(monkeypatch):
    import torch

    from b12x.gemm.trellis_linear import _preparation as prep
    from b12x.gemm.trellis_linear._preparation import plan
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight
    from b12x.preparation.types import _plan_scope

    empty = torch.empty(0)
    weight = PreparedTrellis256DenseWeight(
        trellis=empty,
        suh=empty,
        svh=empty,
        scale=empty,
        global_scale=empty,
        workspace=empty,
        in_features=4096,
        out_features=4096,
        params_dtype=torch.float16,
        trellis_bits=4,
        trellis_codebook="mul1",
    )
    q = query(max_rows=2, codebook="mul1", bits=4)
    p1 = plan(q, weight=weight)
    p2 = plan(q, weight=weight)
    cfg = TrellisConfig(backend="small_m_gemv", block_rows=8, tile_k=128, tile_n=128)
    device = SimpleNamespace(ordinal=0, identity=SM86_DEVICE)
    cpu_device = torch.device("cpu")
    monkeypatch.setattr(
        prep, "_compile_trellis", lambda *args, **kwargs: {"small_m_gemv": object()}
    )
    monkeypatch.setattr(prep, "load_programs", lambda programs: None)
    monkeypatch.setattr(
        prep,
        "torch",
        SimpleNamespace(
            device=lambda *args: cpu_device,
            empty=torch.empty,
            zeros=torch.zeros,
            float32=torch.float32,
            uint32=torch.uint32,
        ),
    )

    with _plan_scope(p1):
        mem1 = p1._memory_requirements(cfg, device)
        st1 = p1._materialize(SimpleNamespace(config=cfg), device)
    with _plan_scope(p2):
        mem2 = p2._memory_requirements(cfg, device)
        st2 = p2._materialize(SimpleNamespace(config=cfg), device)

    entries1 = [
        e for e in mem1.persistent if e.key[0] == "gemm.trellis_linear.small_m_counters"
    ]
    entries2 = [
        e for e in mem2.persistent if e.key[0] == "gemm.trellis_linear.small_m_counters"
    ]
    assert entries1[0].key == ("gemm.trellis_linear.small_m_counters", p1, 0)
    assert entries2[0].key == ("gemm.trellis_linear.small_m_counters", p2, 0)
    assert entries1[0].key != entries2[0].key
    assert st1.small_m_counters is not st2.small_m_counters
    for counters in (st1.small_m_counters, st2.small_m_counters):
        assert counters.dtype == torch.uint32
        assert counters.numel() == 4096 // 128
        assert int(counters.sum().item()) == 0


def test_run_small_m_gemv_validates_inputs_alignment_capture_and_device_context(
    monkeypatch,
):
    from contextlib import contextmanager
    import torch

    from b12x.gemm.trellis_linear import _small_m_gemv as mod

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, base: torch.Tensor, *, ptr: int, dev: torch.device):
            obj = torch.Tensor._make_subclass(cls, base, require_grad=False)
            obj._fake_ptr = ptr
            obj._fake_dev = dev
            return obj

        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self) -> torch.device:
            return self._fake_dev

        def data_ptr(self) -> int:
            return self._fake_ptr

    dev = torch.device("cuda", 1)
    x = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.bfloat16), ptr=0x1000, dev=dev
    )
    suh = _FakeCudaTensor(torch.ones((128,), dtype=torch.float16), ptr=0x2000, dev=dev)
    svh = _FakeCudaTensor(torch.ones((128,), dtype=torch.float16), ptr=0x3000, dev=dev)
    trellis = _FakeCudaTensor(
        torch.zeros((8, 8, 64), dtype=torch.int16), ptr=0x4000, dev=dev
    )
    partials = _FakeCudaTensor(
        torch.zeros((1024,), dtype=torch.float32), ptr=0x5000, dev=dev
    )
    counters = _FakeCudaTensor(
        torch.zeros((4096,), dtype=torch.uint32), ptr=0x6000, dev=dev
    )
    out = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.bfloat16), ptr=0x7000, dev=dev
    )
    weight = SimpleNamespace(
        in_features=128, out_features=128, trellis=trellis, suh=suh, svh=svh
    )
    marker = object()
    compiled_sk4 = mod.SmallMGemvCompileResult(
        compiled=marker,
        m_rows=2,
        size_k=128,
        size_n=128,
        bits=4,
        in_dtype_name="bfloat16",
        out_dtype_name="bfloat16",
        warps_k=4,
        split_k=4,
    )

    # Raw unannotated compiled object rejected.
    with pytest.raises(TypeError, match="SmallMGemvCompileResult"):
        mod.run_small_m_gemv(
            x,
            weight,
            compiled=object(),
            partials=partials,
            counters=counters,
            output=out,
        )

    # Non-CUDA x rejected.
    with pytest.raises(ValueError, match="CUDA tensor"):
        mod.run_small_m_gemv(
            torch.zeros((2, 128), dtype=torch.bfloat16),
            weight,
            compiled=compiled_sk4,
            partials=partials,
            counters=counters,
            output=out,
        )

    # Non-contiguous x rejected.
    non_contig = _FakeCudaTensor(
        torch.zeros((128, 2), dtype=torch.bfloat16).t(), ptr=0x1000, dev=dev
    )
    with pytest.raises(ValueError, match="contiguous, 2-byte-aligned"):
        mod.run_small_m_gemv(
            non_contig,
            weight,
            compiled=compiled_sk4,
            partials=partials,
            counters=counters,
            output=out,
        )

    # Odd-byte misaligned x rejected.
    misaligned_x = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.bfloat16), ptr=0x1001, dev=dev
    )
    with pytest.raises(ValueError, match="contiguous, 2-byte-aligned"):
        mod.run_small_m_gemv(
            misaligned_x,
            weight,
            compiled=compiled_sk4,
            partials=partials,
            counters=counters,
            output=out,
        )

    # Misaligned suh rejected.
    bad_suh_weight = SimpleNamespace(
        in_features=128,
        out_features=128,
        trellis=trellis,
        suh=_FakeCudaTensor(
            torch.ones((128,), dtype=torch.float16), ptr=0x2002, dev=dev
        ),
        svh=svh,
    )
    with pytest.raises(ValueError, match="suh must be contiguous and 8-byte aligned"):
        mod.run_small_m_gemv(
            x,
            bad_suh_weight,
            compiled=compiled_sk4,
            partials=partials,
            counters=counters,
            output=out,
        )

    # Non-FP16 suh/svh rejected instead of silent BF16-as-FP16 bit reinterpretation.
    bf16_suh_weight = SimpleNamespace(
        in_features=128,
        out_features=128,
        trellis=trellis,
        suh=_FakeCudaTensor(
            torch.ones((128,), dtype=torch.bfloat16), ptr=0x2000, dev=dev
        ),
        svh=svh,
    )
    with pytest.raises(TypeError, match="suh must be float16"):
        mod.run_small_m_gemv(
            x,
            bf16_suh_weight,
            compiled=compiled_sk4,
            partials=partials,
            counters=counters,
            output=out,
        )

    # Short svh rejected.
    short_svh_weight = SimpleNamespace(
        in_features=128,
        out_features=128,
        trellis=trellis,
        suh=suh,
        svh=_FakeCudaTensor(
            torch.ones((64,), dtype=torch.float16), ptr=0x3000, dev=dev
        ),
    )
    with pytest.raises(ValueError, match="svh must have shape"):
        mod.run_small_m_gemv(
            x,
            short_svh_weight,
            compiled=compiled_sk4,
            partials=partials,
            counters=counters,
            output=out,
        )

    # Short trellis payload rejected.
    short_trellis_weight = SimpleNamespace(
        in_features=128,
        out_features=128,
        trellis=_FakeCudaTensor(
            torch.zeros((4, 8, 64), dtype=torch.int16), ptr=0x4000, dev=dev
        ),
        suh=suh,
        svh=svh,
    )
    with pytest.raises(ValueError, match="trellis payload has"):
        mod.run_small_m_gemv(
            x,
            short_trellis_weight,
            compiled=compiled_sk4,
            partials=partials,
            counters=counters,
            output=out,
        )

    # Undersized partials for split_k=4 rejected (needs 1*4*2*128 = 1024 elements, not 128).
    short_partials = _FakeCudaTensor(
        torch.zeros((256,), dtype=torch.float32), ptr=0x5000, dev=dev
    )
    with pytest.raises(ValueError, match=">= 1024 elements"):
        mod.run_small_m_gemv(
            x,
            weight,
            compiled=compiled_sk4,
            partials=short_partials,
            counters=counters,
            output=out,
        )

    # Device context switching + capture guard + output validation.
    entered_devices = []

    @contextmanager
    def fake_cuda_device(d):
        entered_devices.append(d)
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        mod.run_small_m_gemv(
            x,
            weight,
            compiled=compiled_sk4,
            partials=partials,
            counters=counters,
            output=None,
        )
    assert entered_devices == [dev]

    # Wrong-shape output rejected via _trellis_dense_buffer.
    bad_out = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x7000, dev=dev
    )
    with pytest.raises(ValueError, match="output must be contiguous"):
        mod.run_small_m_gemv(
            x,
            weight,
            compiled=compiled_sk4,
            partials=partials,
            counters=counters,
            output=bad_out,
        )

    # Valid call enters torch.cuda.device(x.device) and launches run_compiled.
    launched = []
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: "fake_stream")
    monkeypatch.setattr(
        mod, "run_compiled", lambda compiled, args: launched.append((compiled, args))
    )
    monkeypatch.setattr(mod, "_trellis_dense_buffer", lambda *a, **kw: out)
    res = mod.run_small_m_gemv(
        x,
        weight,
        compiled=compiled_sk4,
        partials=partials,
        counters=counters,
        output=out,
    )
    assert res is out
    assert entered_devices[-1] == dev
    assert len(launched) == 1 and launched[0][0] is marker

    # A 2-byte-aligned BF16 slice is accepted by the scalar-2-byte-read kernel.
    aligned_bf16_slice = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.bfloat16), ptr=0x1002, dev=dev
    )
    res_slice = mod.run_small_m_gemv(
        aligned_bf16_slice,
        weight,
        compiled=compiled_sk4,
        partials=partials,
        counters=counters,
        output=out,
    )
    assert res_slice is out
    assert len(launched) == 2 and launched[1][0] is marker

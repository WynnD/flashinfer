"""CPU-only tests for 1-bit MUL1 trellis metadata and SwiGLU small-M MoE geometry."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import random
import subprocess
import sys

import pytest
import torch

from b12x.moe._shared.kernels import exl3_small_m_moe as moe_mod
from b12x.moe._shared.trellis_codebooks import (
    TRELLIS256_BITS,
    decode_trellis_rate_nibble,
    encode_trellis_rate_nibble,
    normalize_trellis_bits,
    trellis_half_bits,
    trellis_tile_bytes,
    trellis_tile_i16,
    trellis_tile_u32,
    trellis_unit_bytes,
    validate_codebook_bits,
)


def _ring_geom(
    lane: int, weight_offset: int, weight_count: int, bits: int
) -> tuple[int, int, int, int]:
    """Python mirror of ``trellis256_lane_geom_bits`` for integer bitrates."""
    ring = 8 * bits
    b1 = (8 * lane + weight_offset + 257) * bits
    b0 = b1 - 16
    b2 = b1 + (weight_count - 1) * bits
    i0 = b0 >> 5
    i2 = (b2 - 1) >> 5
    ia = i0 - ring * (1 if i0 >= ring else 0)
    ib = i2 - ring * (1 if i2 >= ring else 0)
    s2 = (i2 + 1) * 32 - b2
    return ia, ib, s2, i2 - i0


def test_one_bit_trellis_rate_metadata():
    assert normalize_trellis_bits(1) == 1
    assert trellis_half_bits(1) == 2
    assert trellis_tile_i16(1) == 16
    assert trellis_tile_u32(1) == 8
    assert trellis_tile_bytes(1) == 32
    assert trellis_unit_bytes(1) == 4
    assert encode_trellis_rate_nibble(1) == 1
    assert decode_trellis_rate_nibble(1) == 1
    assert 1 in TRELLIS256_BITS


def test_one_bit_codebook_restricted_to_mul1():
    validate_codebook_bits("mul1", 1)
    for codebook in ("mcg", "lut_e4m3", "lut_fp16", "procedural_npk"):
        with pytest.raises(ValueError, match="1-bit trellis rate is defined only"):
            validate_codebook_bits(codebook, 1)


@pytest.mark.parametrize(
    ("gate_bits", "up_bits"),
    [(1, 1), (1.5, 1.5), (1, 1.5), (1.5, 1), *[(b, b) for b in (2, 3, 4, 5, 6)]],
)
def test_swiglu_w13_bridge_kernel_shared_memory_budget(gate_bits, up_bits):
    kernel = moe_mod.EXL3MoESmallMSwiGLUW13BridgeKernel(
        size_k=2560,
        size_n=640,
        top_k=10,
        gate_bits=gate_bits,
        up_bits=up_bits,
        warps_k=4,
    )
    assert kernel.size_k == 2560 and kernel.size_n == 640
    assert kernel.top_k == 10
    assert kernel.shared_memory_bytes <= moe_mod._SM8X_MAX_SHARED_BYTES
    assert (
        kernel.shared_memory_bytes
        == (
            max(
                kernel.w_pool_u32,
                kernel.red_pool_u32,
            )
            + kernel.size_k // 2
        )
        * 4
    )


@pytest.mark.parametrize(
    ("gate_bits", "up_bits"),
    [(1, 1), (1.5, 1.5), (1, 1.5), (1.5, 1)],
)
def test_swiglu_w13_bridge_compile_result_trellis_bytes(gate_bits, up_bits):
    result = moe_mod.MoESmallMSwiGLUW13CompileResult(
        compiled="bridge",
        size_k=2560,
        size_n=640,
        top_k=10,
        gate_bits=gate_bits,
        up_bits=up_bits,
        in_dtype_name="bfloat16",
        warps_k=4,
    )
    gate_tile = 4 * trellis_half_bits(gate_bits)
    up_tile = 4 * trellis_half_bits(up_bits)
    assert result.gate_expert_trellis_bytes == (
        (2560 // 16) * (640 // 16) * gate_tile * 4
    )
    assert result.up_expert_trellis_bytes == ((2560 // 16) * (640 // 16) * up_tile * 4)


def test_w2_reduce_kernel_accepts_one_bit_trellis():
    w2 = moe_mod.EXL3MoESmallMW2ReduceKernel(
        size_k=640,
        size_n=2560,
        top_k=10,
        bits=1,
        out_is_bf16=True,
        warps_k=4,
        split_k=1,
    )
    assert w2.bits == 1
    assert w2.tile_u32 == 8
    assert w2.shared_memory_bytes <= moe_mod._SM8X_MAX_SHARED_BYTES


def test_lane_geom_bits_1_reference_all_lanes():
    """Bit-exact Python reference of ``trellis256_lane_geom_bits`` for bits=1."""
    bits = 1
    ring_words = 8 * bits
    rng = random.Random(0x1B17)
    words = [rng.getrandbits(32) for _ in range(ring_words)]
    for lane in range(32):
        ia, ib, s2, span = _ring_geom(lane, 0, 8, bits)
        # The 8 weights of a 1 bpw lane occupy 8 consecutive ring bits plus
        # the 15-bit window overlap, so at most two 32-bit words cover them.
        assert 0 <= ia < ring_words
        assert 0 <= ib < ring_words
        assert span <= 1
        assert 0 <= s2 < 32
        merged = (words[ia] << 32) | words[ib]
        win_a = (merged >> s2) & 0xFFFFFFFF
        win_b = (merged >> (s2 + 4 * bits)) & 0xFFFFFFFF
        for slot in range(8):
            source = win_b if slot < 4 else win_a
            shift = (3 - (slot & 3)) * bits
            got = (source >> shift) & 0xFFFF
            idx = lane * 8 + slot
            end_bit = (idx + 257) * bits
            start_bit = end_bit - 16
            first_word = (start_bit // 32) % ring_words
            last_word = ((end_bit - 1) // 32) % ring_words
            extra_shift = ((end_bit - 1) // 32) * 32 + 32 - end_bit
            reference_merge = (words[first_word] << 32) | words[last_word]
            expected = (reference_merge >> extra_shift) & 0xFFFF
            assert got == expected, (lane, slot, got, expected)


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


def test_prepare_exl3_small_m_swiglu_moe_validates_and_forwards_geometry(monkeypatch):
    calls = []

    def fake_w13(*args, **kwargs):
        calls.append(("w13", args, kwargs))
        return "w13_compiled"

    def fake_w2(*args, **kwargs):
        calls.append(("w2", args, kwargs))
        return "w2_compiled"

    monkeypatch.setattr(moe_mod, "compile_moe_small_m_swiglu_w13_bridge", fake_w13)
    monkeypatch.setattr(moe_mod, "compile_moe_small_m_w2_reduce", fake_w2)

    for kwargs, match in (
        (
            {"top_k": 2, "gate_bits": 1, "up_bits": 1, "down_bits": 1},
            "required",
        ),
        (
            {
                "size_k": 256,
                "hidden_size": 512,
                "size_n": 256,
                "top_k": 2,
                "gate_bits": 1,
                "up_bits": 1,
                "down_bits": 1,
            },
            "disagree",
        ),
        (
            {
                "size_k": 256,
                "size_n": 256,
                "intermediate_size": 512,
                "top_k": 2,
                "gate_bits": 1,
                "up_bits": 1,
                "down_bits": 1,
            },
            "disagree",
        ),
        (
            {
                "size_k": 256,
                "size_n": 256,
                "top_k": 2,
                "gate_bits": 1,
                "up_bits": 1,
                "down_bits": 1,
                "in_dtype_name": "float32",
            },
            "input dtype",
        ),
        (
            {
                "size_k": 256,
                "size_n": 256,
                "top_k": 2,
                "gate_bits": 1,
                "up_bits": 1,
                "down_bits": 1,
                "out_dtype_name": "float32",
            },
            "output dtype",
        ),
        (
            {
                "size_k": 256,
                "size_n": 256,
                "top_k": 2,
                "gate_bits": 2.25,
                "up_bits": 1,
                "down_bits": 1,
            },
            "trellis bitrate",
        ),
        (
            {
                "size_k": 256,
                "size_n": 256,
                "top_k": 2,
                "gate_bits": 1,
                "up_bits": 1,
                "down_bits": 7,
            },
            "trellis bitrate",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            moe_mod.prepare_exl3_small_m_swiglu_moe(**kwargs)
    # The incomplete-hidden call needs the aliases as well.
    with pytest.raises(ValueError, match="required"):
        moe_mod.prepare_exl3_small_m_swiglu_moe(
            hidden_size=256, top_k=2, gate_bits=1, up_bits=1, down_bits=1
        )
    assert not calls

    result = moe_mod.prepare_exl3_small_m_swiglu_moe(
        hidden_size=256,
        intermediate_size=512,
        top_k=3,
        gate_bits=1,
        up_bits=1.5,
        down_bits=2,
        in_dtype_name="float16",
        out_dtype_name="bfloat16",
        device_ordinal=1,
        warps_k=8,
        split_k=2,
    )
    assert result == ("w13_compiled", "w2_compiled")
    assert [name for name, _, _ in calls] == ["w13", "w2"]
    assert calls[0][1] == (256, 512, 3, 1, 1.5, "float16", 1)
    assert calls[0][2] == {"warps_k": 8}
    assert calls[1][1] == (512, 256, 3, 2, "bfloat16", 1)
    assert calls[1][2] == {"warps_k": 8, "split_k": 2}


def test_run_exl3_small_m_swiglu_moe_validation_and_device_context(monkeypatch):
    dev = torch.device("cuda", 1)
    hidden = _FakeCudaTensor(
        torch.zeros((3, 256), dtype=torch.bfloat16), ptr=0x1000, dev=dev
    )
    w_gate_suh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0x2000, dev=dev
    )
    w_gate_trellis = _FakeCudaTensor(
        torch.zeros((4, 16, 16, 16), dtype=torch.int16), ptr=0x3000, dev=dev
    )
    w_gate_svh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0x4000, dev=dev
    )
    w_up_suh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0x5000, dev=dev
    )
    w_up_trellis = _FakeCudaTensor(
        torch.zeros((4, 16, 16, 24), dtype=torch.int16), ptr=0x6000, dev=dev
    )
    w_up_svh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0x7000, dev=dev
    )
    w_down_suh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0x8000, dev=dev
    )
    w_down_trellis = _FakeCudaTensor(
        torch.zeros((4, 16, 16, 16), dtype=torch.int16), ptr=0x9000, dev=dev
    )
    w_down_svh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0xA000, dev=dev
    )
    topk_ids = _FakeCudaTensor(
        torch.zeros((3, 2), dtype=torch.int32), ptr=0xB000, dev=dev
    )
    topk_weights = _FakeCudaTensor(
        torch.ones((3, 2), dtype=torch.float32), ptr=0xC000, dev=dev
    )
    w2_in = _FakeCudaTensor(
        torch.zeros((6, 256), dtype=torch.float16), ptr=0xD000, dev=dev
    )
    partials = _FakeCudaTensor(
        torch.zeros((12, 256), dtype=torch.float32), ptr=0xE000, dev=dev
    )
    counters = _FakeCudaTensor(
        torch.zeros((1024,), dtype=torch.uint32), ptr=0xF000, dev=dev
    )
    output = _FakeCudaTensor(
        torch.zeros((3, 256), dtype=torch.bfloat16), ptr=0x11000, dev=dev
    )
    w13_compiled = moe_mod.MoESmallMSwiGLUW13CompileResult(
        compiled="w13",
        size_k=256,
        size_n=256,
        top_k=2,
        gate_bits=1,
        up_bits=1.5,
        in_dtype_name="bfloat16",
        warps_k=4,
    )
    w2_compiled = moe_mod.MoESmallMW2CompileResult(
        compiled="w2",
        size_k=256,
        size_n=256,
        top_k=2,
        bits=1,
        out_dtype_name="bfloat16",
        warps_k=4,
        split_k=2,
    )
    base_kwargs = dict(
        hidden=hidden,
        w_gate_suh=w_gate_suh,
        w_gate_trellis=w_gate_trellis,
        w_gate_svh=w_gate_svh,
        w_up_suh=w_up_suh,
        w_up_trellis=w_up_trellis,
        w_up_svh=w_up_svh,
        w_down_suh=w_down_suh,
        w_down_trellis=w_down_trellis,
        w_down_svh=w_down_svh,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w2_in=w2_in,
        partials=partials,
        counters=counters,
        output=output,
        w13_compiled=w13_compiled,
        w2_compiled=w2_compiled,
    )

    with pytest.raises(TypeError, match="MoESmallMSwiGLUW13CompileResult"):
        moe_mod.run_exl3_small_m_swiglu_moe(**{**base_kwargs, "w13_compiled": "w13"})
    with pytest.raises(TypeError, match="MoESmallMW2CompileResult"):
        moe_mod.run_exl3_small_m_swiglu_moe(**{**base_kwargs, "w2_compiled": "w2"})
    with pytest.raises(ValueError, match="8-byte aligned"):
        moe_mod.run_exl3_small_m_swiglu_moe(
            **{
                **base_kwargs,
                "hidden": _FakeCudaTensor(
                    torch.zeros((3, 256), dtype=torch.bfloat16), ptr=0x1002, dev=dev
                ),
            }
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        moe_mod.run_exl3_small_m_swiglu_moe(
            **{
                **base_kwargs,
                "w_gate_trellis": _FakeCudaTensor(
                    torch.zeros((4, 16, 16, 16), dtype=torch.int16),
                    ptr=0x3008,
                    dev=dev,
                ),
            }
        )
    with pytest.raises(TypeError, match="w_gate_svh must be float16"):
        moe_mod.run_exl3_small_m_swiglu_moe(
            **{
                **base_kwargs,
                "w_gate_svh": _FakeCudaTensor(
                    torch.ones((4, 256), dtype=torch.bfloat16), ptr=0x4000, dev=dev
                ),
            }
        )
    with pytest.raises(
        TypeError, match="w_down_trellis must be int16/uint16/int32/uint32"
    ):
        moe_mod.run_exl3_small_m_swiglu_moe(
            **{
                **base_kwargs,
                "w_down_trellis": _FakeCudaTensor(
                    torch.zeros((4, 16, 16, 16), dtype=torch.int8),
                    ptr=0x9000,
                    dev=dev,
                ),
            }
        )
    with pytest.raises(TypeError, match="hidden must be fp16 or bf16"):
        moe_mod.run_exl3_small_m_swiglu_moe(
            **{
                **base_kwargs,
                "hidden": _FakeCudaTensor(
                    torch.zeros((3, 256), dtype=torch.float32), ptr=0x1000, dev=dev
                ),
            }
        )
    with pytest.raises(ValueError, match="matching 2D hidden and output"):
        moe_mod.run_exl3_small_m_swiglu_moe(
            **{
                **base_kwargs,
                "output": _FakeCudaTensor(
                    torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x11000, dev=dev
                ),
            }
        )
    with pytest.raises(ValueError, match="w_gate_svh must have shape"):
        moe_mod.run_exl3_small_m_swiglu_moe(
            **{
                **base_kwargs,
                "w_gate_svh": _FakeCudaTensor(
                    torch.ones((3, 256), dtype=torch.float16), ptr=0x4000, dev=dev
                ),
            }
        )
    with pytest.raises(ValueError, match="w_gate_trellis has"):
        moe_mod.run_exl3_small_m_swiglu_moe(
            **{
                **base_kwargs,
                "w_gate_trellis": _FakeCudaTensor(
                    torch.zeros((4, 16, 16, 8), dtype=torch.int16),
                    ptr=0x3000,
                    dev=dev,
                ),
            }
        )

    entered = []
    launched = []

    @contextmanager
    def fake_cuda_device(d):
        entered.append(d)
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(moe_mod, "current_cuda_stream", lambda: "stream")
    monkeypatch.setattr(
        moe_mod,
        "run_compiled",
        lambda compiled, args: launched.append((compiled, args)),
    )
    res = moe_mod.run_exl3_small_m_swiglu_moe(**base_kwargs)
    assert res is output
    assert entered == [dev]
    assert [c for c, _ in launched] == ["w13", "w2"]
    for _, args in launched:
        assert int(args[-2]) == 4
        assert int(args[-3]) == 6
        assert args[-1] == "stream"


_OFFLINE_COMPILE_WORKER = r"""
import json
import multiprocessing
import os
import sys

cfg = json.loads(sys.argv[1])
arch = tuple(cfg["arch"])
sm_count = int(cfg["sm_count"])
smem = int(cfg["smem"])

from b12x._lib import compile_pool, compiler

compile_pool._initialize_worker(
    0,
    arch,
    "00000000-0000-0000-0000-000000000000",
    f"Offline SM{arch[0]}{arch[1]}",
    sm_count,
    smem,
    smem,
    multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
compiler._OFFLINE_CUTE_NO_JIT = True

from b12x._lib import hadamard
from b12x.gemm.trellis_linear._small_m_gemv import compile_small_m_gemv
from b12x.moe._shared.kernels.exl3_small_m_moe import (
    compile_moe_small_m_swiglu_w13_bridge,
    compile_moe_small_m_w1_bridge,
    compile_moe_small_m_w2_reduce,
)
from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import compile_w4a16_fused_moe
from b12x.moe._shared.kernels.w4a16.kernel.gemm_launch import compile_w4a16_gemm

compile_small_m_gemv(
    m_rows=2,
    size_k=256,
    size_n=256,
    bits=1,
    in_dtype_name="bfloat16",
    out_dtype_name="bfloat16",
    sm_count=sm_count,
    device_ordinal=0,
)
compile_moe_small_m_w1_bridge(
    size_k=256,
    size_n=256,
    top_k=2,
    bits=1,
    in_dtype_name="bfloat16",
    device_ordinal=0,
    warps_k=4,
)
compile_moe_small_m_swiglu_w13_bridge(
    size_k=256,
    size_n=256,
    top_k=2,
    gate_bits=1,
    up_bits=1.5,
    in_dtype_name="bfloat16",
    device_ordinal=0,
    warps_k=4,
)
compile_moe_small_m_w2_reduce(
    size_k=256,
    size_n=256,
    top_k=2,
    bits=1,
    out_dtype_name="bfloat16",
    device_ordinal=0,
    warps_k=4,
    split_k=1,
)
hadamard._compile_expert_pre("bfloat16", 2, 0)
hadamard._compile_expert_bridge(0)
hadamard._compile_expert_swiglu_bridge(0)
hadamard._compile_expert_post_reduce("bfloat16", 2, 0)


def compile_trellis_gemm(**overrides):
    kwargs = dict(
        size_m=4,
        size_n=256,
        size_k=256,
        num_experts=1,
        top_k=1,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=64,
        moe_block_size=16,
        max_m_blocks=1,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=1,
        trellis_codebook="mul1",
        dense_route_fast_path=True,
    )
    kwargs.update(overrides)
    return compile_w4a16_gemm(**kwargs)


compile_trellis_gemm()
if arch[0] == 8:
    compile_trellis_gemm(
        element_dtype="bf16", trellis_bits=4, trellis_codebook="mcg"
    )
    compile_trellis_gemm(
        element_dtype="fp16", trellis_bits=5, trellis_codebook="lut_fp16"
    )
    if arch == (8, 9):
        compile_trellis_gemm(
            element_dtype="fp16", trellis_bits=3, trellis_codebook="lut_e4m3"
        )
if arch[0] == 12:
    compile_w4a16_fused_moe(
        size_m=1,
        hidden_size=256,
        intermediate_size=128,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        moe_block_size=8,
        max_m_blocks=4,
        element_dtype="fp16",
        fast_math=True,
        sms=sm_count,
        max_shared_mem=smem,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=1,
        trellis_codebook="mul1",
        force_tile_config=(64, 128, 64, 128),
        intermediate_rotation=True,
        full_rotation=True,
        external_input_boundary=False,
        rotation_input_dtype="fp16",
    )

cache_root = os.environ["B12X_COMPILE_CACHE_DIR"]
o_sizes = []
for root, _, filenames in os.walk(cache_root):
    for fn in filenames:
        if fn.endswith(".o"):
            o_sizes.append(os.path.getsize(os.path.join(root, fn)))
print(
    json.dumps(
        {
            "o_count": len(o_sizes),
            "o_non_empty": sum(1 for size in o_sizes if size > 0),
        }
    )
)
"""


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "arch,sm_count,cute_arch",
    [
        ((8, 0), 108, "sm_80"),
        ((8, 6), 82, "sm_86"),
        ((8, 9), 128, "sm_89"),
        ((12, 0), 148, "sm_120a"),
        ((12, 1), 48, "sm_121a"),
    ],
)
def test_offline_compilation_exl3_small_m_paths_across_archs(
    tmp_path, arch, sm_count, cute_arch
):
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
    env["CUTE_DSL_ARCH"] = cute_arch
    payload = json.dumps({"arch": list(arch), "sm_count": sm_count, "smem": 101376})
    proc = subprocess.run(
        [sys.executable, "-c", _OFFLINE_COMPILE_WORKER, payload],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, f"{cute_arch} offline compile failed:\n{proc.stderr}"
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    expected_min = 9
    if arch[0] == 8:
        expected_min += 2
        if arch == (8, 9):
            expected_min += 1
    if arch[0] == 12:
        expected_min += 1
    assert result["o_non_empty"] >= expected_min, result

"""CPU contract and SM8x GPU parity tests for exl3_small_m_moe."""

from __future__ import annotations

from contextlib import contextmanager
import math

import pytest
import torch

from b12x.moe._shared.kernels import exl3_small_m_moe as moe_mod


def _sm8x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    cc = torch.cuda.get_device_capability()
    return cc in ((8, 0), (8, 6), (8, 9))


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


@pytest.mark.parametrize(
    ("tokens", "inter", "expected_sk"),
    [
        (1, 1024, 4),
        (4, 1024, 4),
        (5, 1024, 2),
        (8, 1024, 2),
        (4, 512, 2),
        (4, 256, 1),
    ],
)
def test_choose_moe_small_m_schedule(tokens, inter, expected_sk):
    w1_wk, w2_wk, w2_sk = moe_mod.choose_moe_small_m_schedule(
        tokens=tokens,
        hidden_size=4096,
        intermediate_size=inter,
        top_k=4,
        sms=82,
    )
    assert (w1_wk, w2_wk, w2_sk) == (4, 4, expected_sk)


def test_moe_small_m_kernel_geometry_and_smem_guards():
    w1 = moe_mod.EXL3MoESmallMW1BridgeKernel(
        size_k=4096, size_n=1024, top_k=4, bits=2, in_is_bf16=True, warps_k=4
    )
    assert w1.shared_memory_bytes <= moe_mod._SM8X_MAX_SHARED_BYTES

    w2 = moe_mod.EXL3MoESmallMW2ReduceKernel(
        size_k=1024,
        size_n=4096,
        top_k=4,
        bits=2.5,
        out_is_bf16=True,
        warps_k=4,
        split_k=4,
    )
    assert w2.shared_memory_bytes <= moe_mod._SM8X_MAX_SHARED_BYTES

    # Oversized K that exceeds 48 KiB CTA SMEM must fail loudly at construction.
    with pytest.raises(ValueError, match="shared memory"):
        moe_mod.EXL3MoESmallMW1BridgeKernel(
            size_k=32768, size_n=1024, top_k=4, bits=6, in_is_bf16=True, warps_k=4
        )

    # Non-divisor split_k rejected cleanly.
    with pytest.raises(ValueError, match="split_k must divide"):
        moe_mod.EXL3MoESmallMW2ReduceKernel(
            size_k=256,
            size_n=1024,
            top_k=4,
            bits=4,
            out_is_bf16=True,
            warps_k=4,
            split_k=3,
        )


def test_moe_small_m_counters_device_constant_contract():
    from _flashinfer_device_constants import (
        DeviceConstantScope,
        clear_device_constants,
        lookup_device_constant,
        persistent_constant_allocator,
    )

    scope = DeviceConstantScope()
    s1 = torch.empty((16,), dtype=torch.float32)
    s2 = torch.empty((16,), dtype=torch.float32)
    with persistent_constant_allocator(None, scope=scope):
        c1 = moe_mod.get_moe_small_m_counters(torch.device("cpu"), s1, 128)
        c2 = moe_mod.get_moe_small_m_counters(torch.device("cpu"), s2, 256)
        # Distinct scratch pointers do not leak distinct counter allocations.
        assert c1 is c2
        assert c1.dtype == torch.uint32
        assert c1.numel() == 1024
        assert int(c1.sum().item()) == 0
        assert (
            lookup_device_constant(
                moe_mod._MOE_SMALL_M_COUNTERS_CONSTANT,
                torch.device("cpu"),
                key=(1024,),
            )
            is c1
        )
        clear_device_constants(name=moe_mod._MOE_SMALL_M_COUNTERS_CONSTANT, scope=scope)
        assert (
            lookup_device_constant(
                moe_mod._MOE_SMALL_M_COUNTERS_CONSTANT,
                torch.device("cpu"),
                key=(1024,),
            )
            is None
        )


def test_run_moe_small_m_validation_and_device_context(monkeypatch):
    dev = torch.device("cuda", 1)
    hidden = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x1000, dev=dev
    )
    w1_suh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0x2000, dev=dev
    )
    w1_trellis = _FakeCudaTensor(
        torch.zeros((4, 16, 16, 64), dtype=torch.int16), ptr=0x3000, dev=dev
    )
    w1_svh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0x4000, dev=dev
    )
    w2_suh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0x5000, dev=dev
    )
    w2_trellis = _FakeCudaTensor(
        torch.zeros((4, 16, 16, 64), dtype=torch.int16), ptr=0x6000, dev=dev
    )
    w2_svh = _FakeCudaTensor(
        torch.ones((4, 256), dtype=torch.float16), ptr=0x7000, dev=dev
    )
    topk_ids = _FakeCudaTensor(
        torch.zeros((2, 2), dtype=torch.int32), ptr=0x8000, dev=dev
    )
    topk_weights = _FakeCudaTensor(
        torch.ones((2, 2), dtype=torch.float32), ptr=0x9000, dev=dev
    )
    w2_in = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0xA000, dev=dev
    )
    partials = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float32), ptr=0xB000, dev=dev
    )
    counters = _FakeCudaTensor(
        torch.zeros((1024,), dtype=torch.uint32), ptr=0xC000, dev=dev
    )
    output = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0xD000, dev=dev
    )

    base_kwargs = dict(
        hidden=hidden,
        w1_suh=w1_suh,
        w1_trellis=w1_trellis,
        w1_svh=w1_svh,
        w2_suh=w2_suh,
        w2_trellis=w2_trellis,
        w2_svh=w2_svh,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w2_in=w2_in,
        partials=partials,
        counters=counters,
        output=output,
        clamp_scale=16.0,
        w1_compiled="w1",
        w2_compiled="w2",
    )

    # Misaligned hidden rejected.
    with pytest.raises(ValueError, match="8-byte aligned"):
        moe_mod.run_moe_small_m(
            **{
                **base_kwargs,
                "hidden": _FakeCudaTensor(
                    torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x1002, dev=dev
                ),
            }
        )

    # Invalid clamp_scale rejected.
    with pytest.raises(ValueError, match="clamp_scale must be finite and positive"):
        moe_mod.run_moe_small_m(**{**base_kwargs, "clamp_scale": -1.0})

    # Too-small counters rejected.
    with pytest.raises(ValueError, match="counters needs >="):
        moe_mod.run_moe_small_m(
            **{
                **base_kwargs,
                "counters": _FakeCudaTensor(
                    torch.zeros((2,), dtype=torch.uint32), ptr=0xC000, dev=dev
                ),
            }
        )

    # Valid call switches CUDA device and invokes both compiled kernels.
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
    res = moe_mod.run_moe_small_m(**base_kwargs)
    assert res is output
    assert entered == [dev]
    assert [c for c, _ in launched] == ["w1", "w2"]


@pytest.mark.skipif(not _sm8x_available(), reason="requires an SM80/SM86/SM89 GPU")
@pytest.mark.parametrize("bits", (2, 4))
def test_moe_small_m_sm8x_cuda_graph_stability(bits):
    """Verify 2-kernel small-M MoE executes cleanly and replays with zero drift on SM8x."""
    torch.manual_seed(0xE13 + int(bits * 10))
    device = torch.device("cuda", torch.cuda.current_device())
    tokens, hidden_size, inter_size, num_experts, top_k = 2, 256, 256, 4, 2
    tile_i16 = int(round(16 * bits))
    hidden = (
        torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device) * 0.1
    )
    w1_trellis = torch.randint(
        -32768,
        32767,
        (num_experts, hidden_size // 16, inter_size // 16, tile_i16),
        dtype=torch.int16,
        device=device,
    )
    w2_trellis = torch.randint(
        -32768,
        32767,
        (num_experts, inter_size // 16, hidden_size // 16, tile_i16),
        dtype=torch.int16,
        device=device,
    )
    w1_suh = torch.ones((num_experts, hidden_size), dtype=torch.float16, device=device)
    w1_svh = torch.ones((num_experts, inter_size), dtype=torch.float16, device=device)
    w2_suh = torch.ones((num_experts, inter_size), dtype=torch.float16, device=device)
    w2_svh = torch.ones((num_experts, hidden_size), dtype=torch.float16, device=device)
    topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    topk_weights = torch.tensor(
        [[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32, device=device
    )

    w1_wk, w2_wk, w2_sk = moe_mod.choose_moe_small_m_schedule(
        tokens, hidden_size, inter_size, top_k, 82
    )
    w1_compiled = moe_mod.compile_moe_small_m_w1_bridge(
        hidden_size, inter_size, top_k, bits, "bfloat16", device.index, warps_k=w1_wk
    )
    w2_compiled = moe_mod.compile_moe_small_m_w2_reduce(
        inter_size,
        hidden_size,
        top_k,
        bits,
        "bfloat16",
        device.index,
        warps_k=w2_wk,
        split_k=w2_sk,
    )
    w2_in = torch.empty(
        (tokens * top_k, inter_size), dtype=torch.float16, device=device
    )
    partials = torch.empty(
        (tokens * top_k * w2_sk, hidden_size), dtype=torch.float32, device=device
    )
    counters = moe_mod.get_moe_small_m_counters(
        device, partials, tokens * (hidden_size // 128)
    )
    output = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=device)

    kwargs = dict(
        hidden=hidden,
        w1_suh=w1_suh,
        w1_trellis=w1_trellis,
        w1_svh=w1_svh,
        w2_suh=w2_suh,
        w2_trellis=w2_trellis,
        w2_svh=w2_svh,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w2_in=w2_in,
        partials=partials,
        counters=counters,
        output=output,
        clamp_scale=16.0,
        w1_compiled=w1_compiled,
        w2_compiled=w2_compiled,
    )
    eager = moe_mod.run_moe_small_m(**kwargs).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(eager).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        moe_mod.run_moe_small_m(**kwargs)
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(output, eager)
    assert math.isfinite(float(output.float().abs().max().item()))

"""CPU contract and SM8x GPU parity tests for exl3_small_m_moe."""

from __future__ import annotations

from contextlib import contextmanager
import math

import numpy as np
import pytest
import torch

from b12x.moe._shared.kernels import exl3_small_m_moe as moe_mod
from b12x.moe._shared.trellis_codebooks import (
    is_half_bit_trellis,
    trellis_half_bits,
)

_MUL1_MULT = np.uint64(0x83DCD12D)
_MUL1_K_INV = np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0]
_MUL1_K_BIAS = np.array([0xC931], dtype=np.uint16).view(np.float16)[0]


def _decode_mul1_fp16_numpy(states: np.ndarray) -> np.ndarray:
    product = ((states.astype(np.uint64) * _MUL1_MULT) & np.uint64(0xFFFFFFFF)).astype(
        np.uint32
    )
    byte_sum = (
        (product & np.uint32(0xFF))
        + ((product >> np.uint32(8)) & np.uint32(0xFF))
        + ((product >> np.uint32(16)) & np.uint32(0xFF))
        + ((product >> np.uint32(24)) & np.uint32(0xFF))
    )
    acc_fp16 = (byte_sum + np.uint32(0x6400)).astype(np.uint16).view(np.float16)
    exact = acc_fp16.astype(np.float64) * np.float64(_MUL1_K_INV) + np.float64(
        _MUL1_K_BIAS
    )
    return exact.astype(np.float16)


def _mul1_lut_fp16_torch(device: torch.device) -> torch.Tensor:
    states = np.arange(65536, dtype=np.uint32)
    return torch.from_numpy(_decode_mul1_fp16_numpy(states).copy()).to(device=device)


def _reconstruct_mul1_native_matrix(
    trellis: torch.Tensor,
    *,
    codebook_lut: torch.Tensor,
    bits: int | float | None = None,
) -> torch.Tensor:
    """Reconstruct ``[K, N]`` FP32 weight matrix from integer or half-bit native i16 tiles."""
    device = trellis.device
    k_tiles, n_tiles, tile_i16 = trellis.shape
    if bits is None:
        if tile_i16 % 16 == 0:
            bits = tile_i16 // 16
        else:
            bits = (tile_i16 // 8) / 2.0
    half_bits = trellis_half_bits(bits)
    assert tile_i16 == 8 * half_bits
    width = 4 * half_bits
    words = (
        trellis.view(torch.uint16).to(torch.int64).reshape(k_tiles, n_tiles, width, 2)
    )
    tile_u32 = words[..., 0] | (words[..., 1] << 16)
    idx = torch.arange(256, device=device, dtype=torch.int64)
    if is_half_bit_trellis(bits):
        ka = int(bits)
        pair = idx >> 1
        end_bit = (
            torch.where(
                (idx & 1) == 0, pair * half_bits + ka, (pair + 1) * half_bits
            )
            + 128 * half_bits
        )
    else:
        end_bit = (idx + 257) * int(bits)
    start_bit = end_bit - 16
    first_word = (start_bit // 32) % width
    last_word = ((end_bit - 1) // 32) % width
    shift = (end_bit - 1) // 32 * 32 + 32 - end_bit
    merged = (tile_u32[:, :, first_word] << 32) | tile_u32[:, :, last_word]
    states = (merged >> shift) & 0xFFFF
    vals = codebook_lut[states].to(torch.float32)

    lanes = idx // 8
    j = idx % 8
    r = lanes % 4
    n_local = 2 * (lanes // 8) + ((lanes >> 2) & 1) + torch.where(j >= 4, 8, 0)
    k_offsets = torch.stack((2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9), dim=-1)
    k_local = k_offsets[torch.arange(256, device=device), j % 4]

    blocks = torch.empty((k_tiles, n_tiles, 16, 16), dtype=torch.float32, device=device)
    blocks[:, :, k_local, n_local] = vals
    return blocks.permute(0, 2, 1, 3).reshape(k_tiles * 16, n_tiles * 16).contiguous()


def _hadamard_128_matrix(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / math.sqrt(128.0)).to(device=device, dtype=torch.float32)


def _apply_h128(x: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    return (x.reshape(-1, x.shape[-1] // 128, 128).float() @ h128).reshape(x.shape)


def _reference_exl3_clamped_relu2_moe(
    *,
    hidden: torch.Tensor,
    w1_suh: torch.Tensor,
    w1_trellis: torch.Tensor,
    w1_svh: torch.Tensor,
    w2_suh: torch.Tensor,
    w2_trellis: torch.Tensor,
    w2_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Independent FP32 + BF16-clamped_relu2 reference for 2-layer EXL3 MUL1 MoE."""
    device = hidden.device
    tokens, hidden_size = hidden.shape
    top_k = topk_ids.shape[1]
    h128 = _hadamard_128_matrix(device)
    lut = _mul1_lut_fp16_torch(device)
    w1_cache: dict[int, torch.Tensor] = {}
    w2_cache: dict[int, torch.Tensor] = {}
    num_experts = int(w1_svh.shape[0])
    out = torch.zeros((tokens, hidden_size), dtype=torch.float32, device=device)

    for t in range(tokens):
        x_row = hidden[t : t + 1].float()
        for k in range(top_k):
            e = int(topk_ids[t, k].item())
            if e < 0 or e >= num_experts:
                continue
            if e not in w1_cache:
                w1_cache[e] = _reconstruct_mul1_native_matrix(
                    w1_trellis[e], codebook_lut=lut
                )
                w2_cache[e] = _reconstruct_mul1_native_matrix(
                    w2_trellis[e], codebook_lut=lut
                )
            x_rot = (
                _apply_h128(x_row * w1_suh[e].float(), h128).to(torch.float16).float()
            )
            h1 = _apply_h128(x_rot @ w1_cache[e], h128) * w1_svh[e].float()
            clamped = (clamp_scale * torch.tanh(h1 / clamp_scale)).to(torch.bfloat16)
            act = torch.relu(clamped).square().float()
            w2_in = _apply_h128(act * w2_suh[e].float(), h128).to(torch.float16).float()
            y_e = _apply_h128(w2_in @ w2_cache[e], h128) * w2_svh[e].float()
            out[t] += y_e.squeeze(0) * float(topk_weights[t, k].item())
    return out.to(out_dtype)


def _reference_exl3_swiglu_moe(
    *,
    hidden: torch.Tensor,
    w_gate_suh: torch.Tensor,
    w_gate_trellis: torch.Tensor,
    w_gate_svh: torch.Tensor,
    w_up_suh: torch.Tensor,
    w_up_trellis: torch.Tensor,
    w_up_svh: torch.Tensor,
    w_down_suh: torch.Tensor,
    w_down_trellis: torch.Tensor,
    w_down_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_bits: int | float,
    up_bits: int | float,
    down_bits: int | float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Independent FP32+BF16-rounded SwiGLU reference for 2-layer EXL3 MUL1 MoE."""
    device = hidden.device
    tokens, hidden_size = hidden.shape
    top_k = topk_ids.shape[1]
    num_experts = int(w_gate_svh.shape[0])
    h128 = _hadamard_128_matrix(device)
    lut = _mul1_lut_fp16_torch(device)
    w_gate_cache: dict[int, torch.Tensor] = {}
    w_up_cache: dict[int, torch.Tensor] = {}
    w_down_cache: dict[int, torch.Tensor] = {}
    out = torch.zeros((tokens, hidden_size), dtype=torch.float32, device=device)

    for t in range(tokens):
        x_row = hidden[t : t + 1].float()
        for k in range(top_k):
            e = int(topk_ids[t, k].item())
            if e < 0 or e >= num_experts:
                continue
            if e not in w_gate_cache:
                w_gate_cache[e] = _reconstruct_mul1_native_matrix(
                    w_gate_trellis[e], codebook_lut=lut, bits=gate_bits
                )
                w_up_cache[e] = _reconstruct_mul1_native_matrix(
                    w_up_trellis[e], codebook_lut=lut, bits=up_bits
                )
                w_down_cache[e] = _reconstruct_mul1_native_matrix(
                    w_down_trellis[e], codebook_lut=lut, bits=down_bits
                )
            gate_in = (
                _apply_h128(x_row * w_gate_suh[e].float(), h128)
                .to(torch.float16)
                .float()
            )
            gate = (
                _apply_h128(gate_in @ w_gate_cache[e], h128)
                * w_gate_svh[e].float()
            )
            up_in = (
                _apply_h128(x_row * w_up_suh[e].float(), h128)
                .to(torch.float16)
                .float()
            )
            up = _apply_h128(up_in @ w_up_cache[e], h128) * w_up_svh[e].float()
            act = (
                (torch.nn.functional.silu(gate) * up)
                .to(torch.bfloat16)
                .float()
            )
            w2_in = (
                _apply_h128(act * w_down_suh[e].float(), h128)
                .to(torch.float16)
                .float()
            )
            y_e = _apply_h128(w2_in @ w_down_cache[e], h128) * w_down_svh[e].float()
            out[t] += y_e.squeeze(0) * float(topk_weights[t, k].item())
    return out.to(out_dtype)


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
    ("tokens", "inter", "sms", "expected_sk"),
    [
        (1, 1024, 82, 4),
        (4, 1024, 82, 4),
        (5, 1024, 82, 2),
        (8, 1024, 82, 2),
        (5, 1024, 128, 4),
        (8, 1024, 24, 1),
        (4, 512, 82, 2),
        (4, 256, 82, 1),
    ],
)
def test_choose_moe_small_m_schedule(tokens, inter, sms, expected_sk):
    w1_wk, w2_wk, w2_sk = moe_mod.choose_moe_small_m_schedule(
        tokens=tokens,
        hidden_size=4096,
        intermediate_size=inter,
        top_k=4,
        sms=sms,
    )
    assert (w1_wk, w2_wk, w2_sk) == (4, 4, expected_sk)


def test_reference_exl3_clamped_relu2_moe_cpu_invariants():
    torch.manual_seed(0xC901)
    hidden = torch.randn((2, 128), dtype=torch.bfloat16) * 0.2
    w1_trellis = torch.randint(-32768, 32767, (2, 8, 8, 32), dtype=torch.int16)
    w2_trellis = torch.randint(-32768, 32767, (2, 8, 8, 32), dtype=torch.int16)
    ones = torch.ones((2, 128), dtype=torch.float16)
    # All negative expert IDs produce exact zeros.
    out_zero = _reference_exl3_clamped_relu2_moe(
        hidden=hidden,
        w1_suh=ones,
        w1_trellis=w1_trellis,
        w1_svh=ones,
        w2_suh=ones,
        w2_trellis=w2_trellis,
        w2_svh=ones,
        topk_ids=torch.full((2, 2), -1, dtype=torch.int32),
        topk_weights=torch.ones((2, 2), dtype=torch.float32),
        clamp_scale=16.0,
        out_dtype=torch.bfloat16,
    )
    assert torch.equal(out_zero, torch.zeros_like(hidden))

    # Valid routes produce finite non-trivial outputs.
    out_active = _reference_exl3_clamped_relu2_moe(
        hidden=hidden,
        w1_suh=ones,
        w1_trellis=w1_trellis,
        w1_svh=ones,
        w2_suh=ones,
        w2_trellis=w2_trellis,
        w2_svh=ones,
        topk_ids=torch.tensor([[0, 1], [1, -1]], dtype=torch.int32),
        topk_weights=torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32),
        clamp_scale=16.0,
        out_dtype=torch.bfloat16,
    )
    assert out_active.shape == hidden.shape
    assert out_active.dtype == torch.bfloat16
    assert torch.isfinite(out_active).all()
    assert float(out_active.float().abs().max().item()) > 0.0


def test_reference_exl3_swiglu_moe_cpu_invariants():
    torch.manual_seed(0x5A17)
    tokens, hidden_size, inter_size, num_experts, top_k = 2, 128, 128, 2, 2
    gate_bits, up_bits, down_bits = 1, 1.5, 2
    hidden = torch.randn((tokens, hidden_size), dtype=torch.bfloat16) * 0.2
    w_gate_trellis = torch.randint(
        -32768,
        32767,
        (
            num_experts,
            hidden_size // 16,
            inter_size // 16,
            8 * trellis_half_bits(gate_bits),
        ),
        dtype=torch.int16,
    )
    w_up_trellis = torch.randint(
        -32768,
        32767,
        (
            num_experts,
            hidden_size // 16,
            inter_size // 16,
            8 * trellis_half_bits(up_bits),
        ),
        dtype=torch.int16,
    )
    w_down_trellis = torch.randint(
        -32768,
        32767,
        (
            num_experts,
            inter_size // 16,
            hidden_size // 16,
            8 * trellis_half_bits(down_bits),
        ),
        dtype=torch.int16,
    )
    ones_hidden = torch.ones((num_experts, hidden_size), dtype=torch.float16)
    ones_inter = torch.ones((num_experts, inter_size), dtype=torch.float16)
    topk_ids = torch.tensor(
        [[0, num_experts], [-1, num_experts]], dtype=torch.int32
    )
    topk_weights = torch.ones((tokens, top_k), dtype=torch.float32)
    out = _reference_exl3_swiglu_moe(
        hidden=hidden,
        w_gate_suh=ones_hidden,
        w_gate_trellis=w_gate_trellis,
        w_gate_svh=ones_inter,
        w_up_suh=ones_hidden,
        w_up_trellis=w_up_trellis,
        w_up_svh=ones_inter,
        w_down_suh=ones_inter,
        w_down_trellis=w_down_trellis,
        w_down_svh=ones_hidden,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        gate_bits=gate_bits,
        up_bits=up_bits,
        down_bits=down_bits,
        out_dtype=torch.bfloat16,
    )
    assert out.shape == hidden.shape
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert torch.equal(out[1], torch.zeros_like(out[1]))
    assert float(out[0].float().abs().max().item()) > 0.0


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
    # With split_k=2, partials needs num_flat * split_k * hidden_size = 4 * 2 * 256 = 2048 elements.
    partials = _FakeCudaTensor(
        torch.zeros((8, 256), dtype=torch.float32), ptr=0xB000, dev=dev
    )
    counters = _FakeCudaTensor(
        torch.zeros((1024,), dtype=torch.uint32), ptr=0xC000, dev=dev
    )
    output = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0xD000, dev=dev
    )
    w1_compiled = moe_mod.MoESmallMW1CompileResult(
        compiled="w1",
        size_k=256,
        size_n=256,
        top_k=2,
        bits=4,
        in_dtype_name="bfloat16",
        warps_k=4,
    )
    w2_compiled = moe_mod.MoESmallMW2CompileResult(
        compiled="w2",
        size_k=256,
        size_n=256,
        top_k=2,
        bits=4,
        out_dtype_name="bfloat16",
        warps_k=4,
        split_k=2,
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
        w1_compiled=w1_compiled,
        w2_compiled=w2_compiled,
    )

    # Raw unannotated compiled handles rejected.
    with pytest.raises(TypeError, match="MoESmallMW1CompileResult"):
        moe_mod.run_moe_small_m(**{**base_kwargs, "w1_compiled": "w1"})
    with pytest.raises(TypeError, match="MoESmallMW2CompileResult"):
        moe_mod.run_moe_small_m(**{**base_kwargs, "w2_compiled": "w2"})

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

    # BF16 scale tensors rejected instead of silent BF16-as-FP16 reinterpretation.
    for scale_name in ("w1_suh", "w1_svh", "w2_suh", "w2_svh"):
        with pytest.raises(TypeError, match=f"{scale_name} must be float16"):
            moe_mod.run_moe_small_m(
                **{
                    **base_kwargs,
                    scale_name: _FakeCudaTensor(
                        torch.ones((4, 256), dtype=torch.bfloat16), ptr=0x2000, dev=dev
                    ),
                }
            )

    # Wrong scale shape rejected.
    with pytest.raises(ValueError, match="w1_svh must have shape"):
        moe_mod.run_moe_small_m(
            **{
                **base_kwargs,
                "w1_svh": _FakeCudaTensor(
                    torch.ones((3, 256), dtype=torch.float16), ptr=0x4000, dev=dev
                ),
            }
        )

    # Short trellis tensor rejected.
    with pytest.raises(ValueError, match="w1_trellis has"):
        moe_mod.run_moe_small_m(
            **{
                **base_kwargs,
                "w1_trellis": _FakeCudaTensor(
                    torch.zeros((4, 8, 16, 64), dtype=torch.int16), ptr=0x3000, dev=dev
                ),
            }
        )

    # Undersized partials rejected (split_k=2 requires 4 * 2 * 256 = 2048 elements).
    with pytest.raises(ValueError, match="partials needs >= 2048"):
        moe_mod.run_moe_small_m(
            **{
                **base_kwargs,
                "partials": _FakeCudaTensor(
                    torch.zeros((4, 256), dtype=torch.float32), ptr=0xB000, dev=dev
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
@pytest.mark.parametrize("bits", (1, 2, 4))
@pytest.mark.parametrize("inter_size", (256, 512))
def test_moe_small_m_sm8x_matches_reference_and_replays_cuda_graph(bits, inter_size):
    """Verify 2-kernel small-M MoE matches FP32+BF16-clamped_relu2 reference and replays cleanly on SM8x."""
    torch.manual_seed(0xE13 + int(bits * 10) + inter_size)
    device = torch.device("cuda", torch.cuda.current_device())
    tokens, hidden_size, num_experts, top_k = 3, 256, 4, 2
    tile_i16 = int(round(16 * bits))
    hidden = (
        torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device) * 0.2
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
    w1_suh = (
        torch.randn((num_experts, hidden_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    w1_svh = (
        torch.randn((num_experts, inter_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    w2_suh = (
        torch.randn((num_experts, inter_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    w2_svh = (
        torch.randn((num_experts, hidden_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    topk_ids = torch.tensor(
        [[0, 1], [num_experts, -1], [-1, -1]], dtype=torch.int32, device=device
    )
    topk_weights = torch.tensor(
        [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=torch.float32, device=device
    )

    sms = torch.cuda.get_device_properties(device).multi_processor_count
    w1_wk, w2_wk, w2_sk = moe_mod.choose_moe_small_m_schedule(
        tokens, hidden_size, inter_size, top_k, sms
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

    ref = _reference_exl3_clamped_relu2_moe(
        hidden=hidden,
        w1_suh=w1_suh,
        w1_trellis=w1_trellis,
        w1_svh=w1_svh,
        w2_suh=w2_suh,
        w2_trellis=w2_trellis,
        w2_svh=w2_svh,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        clamp_scale=16.0,
        out_dtype=torch.bfloat16,
    )
    # Token with all negative expert IDs must be exact zero.
    assert torch.equal(eager[1], torch.zeros_like(eager[1]))
    assert torch.equal(eager[2], torch.zeros_like(eager[2]))
    cos = torch.nn.functional.cosine_similarity(
        eager[:2].float().flatten(), ref[:2].float().flatten(), dim=0
    )
    assert float(cos) >= 0.999, (
        f"exl3_small_m_moe K{bits} I={inter_size} split_k={w2_sk} cos={cos}"
    )
    torch.testing.assert_close(eager, ref, rtol=5e-2, atol=5e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        moe_mod.run_moe_small_m(**kwargs)
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(output, eager)


@pytest.mark.skipif(not _sm8x_available(), reason="requires an SM80/SM86/SM89 GPU")
@pytest.mark.parametrize(
    ("gate_bits", "up_bits", "down_bits"),
    ((1, 1, 2), (1, 1, 1), (1, 1.5, 2), (2, 2, 2)),
)
def test_exl3_small_m_swiglu_moe_sm8x_matches_reference_and_replays_cuda_graph(
    gate_bits, up_bits, down_bits
):
    torch.manual_seed(
        0x5A21
        + int(round(gate_bits * 10)) * 7
        + int(round(up_bits * 10)) * 11
        + int(round(down_bits * 10)) * 13
    )
    device = torch.device("cuda", torch.cuda.current_device())
    tokens, hidden_size, inter_size, num_experts, top_k = 3, 256, 256, 4, 2
    hidden = (
        torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device) * 0.2
    )
    w_gate_trellis = torch.randint(
        -32768,
        32767,
        (
            num_experts,
            hidden_size // 16,
            inter_size // 16,
            8 * trellis_half_bits(gate_bits),
        ),
        dtype=torch.int16,
        device=device,
    )
    w_up_trellis = torch.randint(
        -32768,
        32767,
        (
            num_experts,
            hidden_size // 16,
            inter_size // 16,
            8 * trellis_half_bits(up_bits),
        ),
        dtype=torch.int16,
        device=device,
    )
    w_down_trellis = torch.randint(
        -32768,
        32767,
        (
            num_experts,
            inter_size // 16,
            hidden_size // 16,
            8 * trellis_half_bits(down_bits),
        ),
        dtype=torch.int16,
        device=device,
    )
    w_gate_suh = (
        torch.randn((num_experts, hidden_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    w_gate_svh = (
        torch.randn((num_experts, inter_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    w_up_suh = (
        torch.randn((num_experts, hidden_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    w_up_svh = (
        torch.randn((num_experts, inter_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    w_down_suh = (
        torch.randn((num_experts, inter_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    w_down_svh = (
        torch.randn((num_experts, hidden_size), dtype=torch.float16, device=device)
        * 0.25
        + 1.0
    )
    topk_ids = torch.tensor(
        [[0, 1], [num_experts, -1], [-1, 2]],
        dtype=torch.int32,
        device=device,
    )
    topk_weights = torch.tensor(
        [[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]],
        dtype=torch.float32,
        device=device,
    )
    w13_compiled, w2_compiled = moe_mod.prepare_exl3_small_m_swiglu_moe(
        size_k=hidden_size,
        size_n=inter_size,
        top_k=top_k,
        gate_bits=gate_bits,
        up_bits=up_bits,
        down_bits=down_bits,
        in_dtype_name="bfloat16",
        out_dtype_name="bfloat16",
        device_ordinal=device.index,
        warps_k=4,
        split_k=1,
    )
    w2_in = torch.empty(
        (tokens * top_k, inter_size), dtype=torch.float16, device=device
    )
    partials = torch.empty(
        (tokens * top_k, hidden_size), dtype=torch.float32, device=device
    )
    counters = moe_mod.get_moe_small_m_counters(
        device, partials, tokens * (hidden_size // 128)
    )
    output = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    kwargs = dict(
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
    eager = moe_mod.run_exl3_small_m_swiglu_moe(**kwargs).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(eager).all()
    assert torch.equal(eager[1], torch.zeros_like(eager[1]))
    ref = _reference_exl3_swiglu_moe(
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
        gate_bits=gate_bits,
        up_bits=up_bits,
        down_bits=down_bits,
        out_dtype=torch.bfloat16,
    )
    cos = torch.nn.functional.cosine_similarity(
        eager.float().flatten(), ref.float().flatten(), dim=0
    )
    assert float(cos) >= 0.999, f"swiglu bits={gate_bits, up_bits, down_bits} cos={cos}"
    torch.testing.assert_close(eager, ref, rtol=5e-2, atol=5e-2)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            moe_mod.run_exl3_small_m_swiglu_moe(**kwargs)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(output, eager)
    finally:
        graph.reset()

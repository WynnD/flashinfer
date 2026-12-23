"""CPU contract and CUDA parity tests for b12x._lib.hadamard."""

from __future__ import annotations

from contextlib import contextmanager
import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from b12x._lib import hadamard as had_mod
from b12x._lib.program_cache import program_cache_snapshot
from b12x.moe._shared.kernels.w4a16.kernel import execution as exec_mod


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


def _hadamard_128_matrix(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(128.0)


def test_hadamard_compilers_use_registered_program_cache():
    assert not hasattr(had_mod, "_HADAMARD_CACHE")
    assert not hasattr(had_mod, "_memoize_hadamard")
    for fn in (
        had_mod._compile_hadamard_128,
        had_mod._compile_expert_pre,
        had_mod._compile_expert_bridge,
        had_mod._compile_expert_swiglu_bridge,
        had_mod._compile_expert_post_reduce,
    ):
        assert hasattr(fn, "cache_clear")
        assert callable(fn.cache_clear)
    # Program cache snapshot succeeds cleanly with all five registered caches.
    snap = program_cache_snapshot()
    assert isinstance(snap, dict)


def test_had_r_128_input_validation_and_device_context(monkeypatch):
    dev = torch.device("cuda", 1)
    other_dev = torch.device("cuda", 0)
    inp = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x1000, dev=dev
    )
    out = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.float16), ptr=0x2000, dev=dev
    )
    pre = _FakeCudaTensor(torch.ones((256,), dtype=torch.float16), ptr=0x3000, dev=dev)
    post = _FakeCudaTensor(torch.ones((256,), dtype=torch.float16), ptr=0x4000, dev=dev)

    # Non-CUDA rejected.
    with pytest.raises(ValueError, match="CUDA tensor"):
        had_mod.had_r_128(torch.zeros((2, 256), dtype=torch.float16), out)

    # Unsupported dtype (float32) rejected instead of silent BF16 coercion.
    f32_inp = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.float32), ptr=0x1000, dev=dev
    )
    with pytest.raises(TypeError, match="supports float16 and bfloat16"):
        had_mod.had_r_128(f32_inp, out)

    # Shape mismatch rejected.
    bad_out = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.float16), ptr=0x2000, dev=dev
    )
    with pytest.raises(ValueError, match="out.shape == inp.shape"):
        had_mod.had_r_128(inp, bad_out)

    # Device mismatch rejected.
    wrong_dev_out = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.float16), ptr=0x2000, dev=other_dev
    )
    with pytest.raises(ValueError, match="must be on cuda:1"):
        had_mod.had_r_128(inp, wrong_dev_out)

    # Misaligned inp / out / scale rejected before hitting ld.global.nc.v2.u32.
    misaligned_inp = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x1002, dev=dev
    )
    with pytest.raises(ValueError, match="8-byte aligned"):
        had_mod.had_r_128(misaligned_inp, out)

    misaligned_pre = _FakeCudaTensor(
        torch.ones((256,), dtype=torch.float16), ptr=0x3002, dev=dev
    )
    with pytest.raises(ValueError, match="8-byte aligned"):
        had_mod.had_r_128(inp, out, pre_scale=misaligned_pre)

    # Short scale vector rejected instead of OOB read.
    short_pre = _FakeCudaTensor(
        torch.ones((128,), dtype=torch.float16), ptr=0x3000, dev=dev
    )
    with pytest.raises(ValueError, match="pre_scale must have shape"):
        had_mod.had_r_128(inp, out, pre_scale=short_pre)

    # Mixed pre_scale / post_scale dtypes rejected.
    bf16_post = _FakeCudaTensor(
        torch.ones((256,), dtype=torch.bfloat16), ptr=0x4000, dev=dev
    )
    with pytest.raises(TypeError, match="matching pre_scale and post_scale dtypes"):
        had_mod.had_r_128(inp, out, pre_scale=pre, post_scale=bf16_post)

    # Valid call enters torch.cuda.device(inp.device) and dispatches compiled kernel.
    entered = []
    launched = []

    @contextmanager
    def fake_cuda_device(d):
        entered.append(d)
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(
        had_mod, "_compile_hadamard_128", lambda *args: ("compiled", args)
    )
    monkeypatch.setattr(had_mod, "current_cuda_stream", lambda: "stream")
    monkeypatch.setattr(
        had_mod,
        "run_compiled",
        lambda compiled, args: launched.append((compiled, args)),
    )
    had_mod.had_r_128(inp, out, pre_scale=pre, post_scale=post, scale=0.5)
    assert entered == [dev]
    assert len(launched) == 1
    assert launched[0][0] == (
        "compiled",
        ("bfloat16", "float16", "float16", True, True, 1),
    )


def test_expert_hadamard_wrappers_validate_and_switch_device(monkeypatch):
    dev = torch.device("cuda", 0)
    inp = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x1000, dev=dev
    )
    out = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0x2000, dev=dev
    )
    suh = _FakeCudaTensor(
        torch.ones((8, 256), dtype=torch.float16), ptr=0x3000, dev=dev
    )
    topk_ids = _FakeCudaTensor(
        torch.zeros((2, 2), dtype=torch.int32), ptr=0x4000, dev=dev
    )

    # Misaligned inp rejected.
    bad_inp = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x1002, dev=dev
    )
    with pytest.raises(ValueError, match="8-byte aligned"):
        had_mod.had_r_128_expert_pre(bad_inp, out, suh, topk_ids)

    # Invalid clamp_scale rejected on bridge.
    bridge_in = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0x1000, dev=dev
    )
    bridge_out = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0x2000, dev=dev
    )
    with pytest.raises(ValueError, match="clamp_scale must be finite and positive"):
        had_mod.had_r_128_expert_clamped_relu2_bridge(
            bridge_in, bridge_out, suh, suh, topk_ids, clamp_scale=0.0
        )

    # Wrong topk_weights dtype rejected on post_reduce.
    post_out = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x5000, dev=dev
    )
    bad_weights = _FakeCudaTensor(
        torch.ones((2, 2), dtype=torch.float16), ptr=0x6000, dev=dev
    )
    with pytest.raises(TypeError, match="topk_weights must be float32"):
        had_mod.had_r_128_expert_post_reduce(
            bridge_in, post_out, suh, topk_ids, bad_weights
        )


def test_expert_hadamard_wrappers_forward_num_experts_and_swiglu_validates(
    monkeypatch,
):
    dev = torch.device("cuda", 0)
    pre_in = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x1000, dev=dev
    )
    pre_out = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0x2000, dev=dev
    )
    pre_suh = _FakeCudaTensor(
        torch.ones((8, 256), dtype=torch.float16), ptr=0x3000, dev=dev
    )
    topk_ids = _FakeCudaTensor(
        torch.zeros((2, 2), dtype=torch.int32), ptr=0x4000, dev=dev
    )
    bridge_in = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0x5000, dev=dev
    )
    bridge_out = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0x6000, dev=dev
    )
    bridge_svh = _FakeCudaTensor(
        torch.ones((8, 256), dtype=torch.float16), ptr=0x7000, dev=dev
    )
    bridge_suh = _FakeCudaTensor(
        torch.ones((8, 256), dtype=torch.float16), ptr=0x8000, dev=dev
    )
    gate_in = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0x9000, dev=dev
    )
    up_in = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0xA000, dev=dev
    )
    gate_svh = _FakeCudaTensor(
        torch.ones((6, 256), dtype=torch.float16), ptr=0xB000, dev=dev
    )
    up_svh = _FakeCudaTensor(
        torch.ones((6, 256), dtype=torch.float16), ptr=0xC000, dev=dev
    )
    down_suh = _FakeCudaTensor(
        torch.ones((6, 256), dtype=torch.float16), ptr=0xD000, dev=dev
    )
    expert_ids = _FakeCudaTensor(
        torch.zeros((4,), dtype=torch.int32), ptr=0xE000, dev=dev
    )
    swiglu_out = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0xF000, dev=dev
    )
    post_in = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float16), ptr=0x11000, dev=dev
    )
    post_out = _FakeCudaTensor(
        torch.zeros((2, 256), dtype=torch.bfloat16), ptr=0x12000, dev=dev
    )
    post_svh = _FakeCudaTensor(
        torch.ones((10, 256), dtype=torch.float16), ptr=0x13000, dev=dev
    )
    topk_weights = _FakeCudaTensor(
        torch.ones((2, 2), dtype=torch.float32), ptr=0x14000, dev=dev
    )

    # Invalid swiglu shapes, dtypes, and alignments fail closed before CUDA.
    with pytest.raises(TypeError, match="requires float16"):
        had_mod.had_r_128_expert_swiglu_bridge(
            _FakeCudaTensor(
                torch.zeros((4, 256), dtype=torch.float32), ptr=0x9000, dev=dev
            ),
            up_in,
            gate_svh,
            up_svh,
            down_suh,
            expert_ids,
            swiglu_out,
        )
    with pytest.raises(TypeError, match="expert_ids must be int32"):
        had_mod.had_r_128_expert_swiglu_bridge(
            gate_in,
            up_in,
            gate_svh,
            up_svh,
            down_suh,
            _FakeCudaTensor(torch.zeros((4,), dtype=torch.int64), ptr=0xE000, dev=dev),
            swiglu_out,
        )
    with pytest.raises(ValueError, match="matching 2D"):
        had_mod.had_r_128_expert_swiglu_bridge(
            gate_in,
            _FakeCudaTensor(
                torch.zeros((4, 128), dtype=torch.float16), ptr=0xA000, dev=dev
            ),
            gate_svh,
            up_svh,
            down_suh,
            expert_ids,
            swiglu_out,
        )
    with pytest.raises(ValueError, match="matching 2D"):
        had_mod.had_r_128_expert_swiglu_bridge(
            _FakeCudaTensor(
                torch.zeros((4, 192), dtype=torch.float16), ptr=0x9000, dev=dev
            ),
            _FakeCudaTensor(
                torch.zeros((4, 192), dtype=torch.float16), ptr=0xA000, dev=dev
            ),
            _FakeCudaTensor(
                torch.ones((6, 192), dtype=torch.float16), ptr=0xB000, dev=dev
            ),
            _FakeCudaTensor(
                torch.ones((6, 192), dtype=torch.float16), ptr=0xC000, dev=dev
            ),
            _FakeCudaTensor(
                torch.ones((6, 192), dtype=torch.float16), ptr=0xD000, dev=dev
            ),
            expert_ids,
            _FakeCudaTensor(
                torch.zeros((4, 192), dtype=torch.float16), ptr=0xF000, dev=dev
            ),
        )
    with pytest.raises(ValueError, match="gate_svh, up_svh, and down_suh of shape"):
        had_mod.had_r_128_expert_swiglu_bridge(
            gate_in,
            up_in,
            _FakeCudaTensor(
                torch.ones((5, 256), dtype=torch.float16), ptr=0xB000, dev=dev
            ),
            up_svh,
            down_suh,
            expert_ids,
            swiglu_out,
        )
    with pytest.raises(ValueError, match="expert_ids numel"):
        had_mod.had_r_128_expert_swiglu_bridge(
            gate_in,
            up_in,
            gate_svh,
            up_svh,
            down_suh,
            _FakeCudaTensor(torch.zeros((3,), dtype=torch.int32), ptr=0xE000, dev=dev),
            swiglu_out,
        )
    with pytest.raises(ValueError, match="gate_in must be 8-byte aligned"):
        had_mod.had_r_128_expert_swiglu_bridge(
            _FakeCudaTensor(
                torch.zeros((4, 256), dtype=torch.float16), ptr=0x9002, dev=dev
            ),
            up_in,
            gate_svh,
            up_svh,
            down_suh,
            expert_ids,
            swiglu_out,
        )
    with pytest.raises(ValueError, match="expert_ids must be 4-byte aligned"):
        had_mod.had_r_128_expert_swiglu_bridge(
            gate_in,
            up_in,
            gate_svh,
            up_svh,
            down_suh,
            _FakeCudaTensor(torch.zeros((4,), dtype=torch.int32), ptr=0xE002, dev=dev),
            swiglu_out,
        )

    entered = []
    launched = []

    @contextmanager
    def fake_cuda_device(d):
        entered.append(d)
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(had_mod, "current_cuda_stream", lambda: "stream")
    monkeypatch.setattr(
        had_mod,
        "run_compiled",
        lambda compiled, args: launched.append((compiled, args)),
    )
    monkeypatch.setattr(
        had_mod, "_compile_expert_pre", lambda *args: "pre_compiled"
    )
    monkeypatch.setattr(
        had_mod, "_compile_expert_bridge", lambda *args: "bridge_compiled"
    )
    monkeypatch.setattr(
        had_mod, "_compile_expert_swiglu_bridge", lambda *args: "swiglu_compiled"
    )
    monkeypatch.setattr(
        had_mod, "_compile_expert_post_reduce", lambda *args: "post_compiled"
    )

    had_mod.had_r_128_expert_pre(pre_in, pre_out, pre_suh, topk_ids)
    had_mod.had_r_128_expert_clamped_relu2_bridge(
        bridge_in, bridge_out, bridge_svh, bridge_suh, topk_ids, clamp_scale=8.0
    )
    had_mod.had_r_128_expert_swiglu_bridge(
        gate_in, up_in, gate_svh, up_svh, down_suh, expert_ids, swiglu_out
    )
    had_mod.had_r_128_expert_post_reduce(
        post_in, post_out, post_svh, topk_ids, topk_weights
    )
    assert entered == [dev, dev, dev, dev]
    assert [compiled for compiled, _ in launched] == [
        "pre_compiled",
        "bridge_compiled",
        "swiglu_compiled",
        "post_compiled",
    ]
    pre_args = launched[0][1]
    bridge_args = launched[1][1]
    swiglu_args = launched[2][1]
    post_args = launched[3][1]
    assert int(pre_args[-2]) == 8 and pre_args[-1] == "stream"
    assert int(bridge_args[-4]) == 8 and bridge_args[-1] == "stream"
    assert int(swiglu_args[-2]) == 6 and swiglu_args[-1] == "stream"
    assert int(post_args[-2]) == 10 and post_args[-1] == "stream"


def test_resolve_exl3_hadamard_128_prefers_extension_and_falls_back(monkeypatch):
    ext_fn = lambda *a, **kw: None  # noqa: E731
    fake_ext = types.ModuleType("exllamav3_ext")
    fake_ext.had_r_128 = ext_fn
    monkeypatch.setitem(sys.modules, "exllamav3_ext", fake_ext)
    assert exec_mod._resolve_exl3_hadamard_128(None) is ext_fn

    stub_ext = types.ModuleType("exllamav3_ext")
    monkeypatch.setitem(sys.modules, "exllamav3_ext", stub_ext)
    assert exec_mod._resolve_exl3_hadamard_128(None) is had_mod.had_r_128

    monkeypatch.setitem(sys.modules, "exllamav3_ext", None)
    assert exec_mod._resolve_exl3_hadamard_128(None) is had_mod.had_r_128


def test_execution_mixed_had_stages_misaligned_bf16_through_input_f16(monkeypatch):
    dev = torch.device("cuda", 0)
    # Misaligned BF16 x (data_ptr % 8 == 2) must stage through input_f16 rather than
    # being fed directly into mixed-dtype had_r_128.
    x = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.bfloat16), ptr=0x1002, dev=dev
    )
    out = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.bfloat16), ptr=0x2000, dev=dev
    )
    gemm_out = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.float16), ptr=0x3000, dev=dev
    )
    rot_f16 = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.float16), ptr=0x4000, dev=dev
    )
    staged_in = _FakeCudaTensor(
        torch.zeros((2, 128), dtype=torch.float16), ptr=0x5000, dev=dev
    )
    suh = _FakeCudaTensor(torch.ones((128,), dtype=torch.float16), ptr=0x6000, dev=dev)
    svh = _FakeCudaTensor(torch.ones((128,), dtype=torch.float16), ptr=0x7000, dev=dev)
    trellis = _FakeCudaTensor(
        torch.zeros((8 * 8 * 32,), dtype=torch.uint32), ptr=0x8000, dev=dev
    )
    scale = _FakeCudaTensor(torch.zeros((16,), dtype=torch.uint8), ptr=0x9000, dev=dev)
    gscale = _FakeCudaTensor(torch.ones((1,), dtype=torch.float32), ptr=0xA000, dev=dev)
    ws = _FakeCudaTensor(torch.zeros((16,), dtype=torch.int32), ptr=0xB000, dev=dev)
    c_tmp = _FakeCudaTensor(
        torch.zeros((1024,), dtype=torch.float32), ptr=0xC000, dev=dev
    )

    prepared_dense = SimpleNamespace(
        weight_layout="trellis_t256",
        num_experts=1,
        trellis_codebook="mul1",
        trellis_bits=4,
        trellis_pair_kind=None,
        trellis_rate_axis=None,
        params_dtype=torch.float16,
        in_features=128,
        out_features=128,
        trellis=trellis,
        suh=suh,
        svh=svh,
        scale=scale,
        global_scale=gscale,
        workspace=ws,
    )
    launch = SimpleNamespace(
        kernel=SimpleNamespace(
            moe_block_size=16,
            max_m_blocks=1,
            weight_layout="trellis_t256",
            dense_route_fast_path=True,
            w13_layout="packed",
            size_k=128,
            size_n=128,
            num_experts=1,
            trellis_bits=4,
            trellis_codebook="mul1",
            trellis_pair_kind=None,
            trellis_rate_axis=None,
            tile_n=128,
            compiled=lambda *args: None,
        ),
        c_tmp=c_tmp,
    )

    had_calls = []

    def fake_had(src, dst, pre_s, post_s, sc):
        had_calls.append((src, dst))

    fake_had._supports_mixed_dtype = True

    def fake_buffer(name, buf, *, shape, dtype, device):
        if buf is not None:
            return buf
        if name == "input_f16":
            return staged_in
        raise AssertionError(f"unexpected buffer request {name}")

    monkeypatch.setattr(exec_mod, "_trellis_dense_buffer", fake_buffer)
    monkeypatch.setattr(exec_mod, "_validate_trellis256_payload_u32", lambda t, **kw: t)
    monkeypatch.setattr(exec_mod, "current_cuda_stream", lambda: "stream")

    exec_mod._run_trellis256_dense_current_device(
        x,
        prepared_dense,
        launch=launch,
        execution_lut=None,
        grid_cap=1,
        output=out,
        gemm_output=gemm_out,
        rotated_f16=rot_f16,
        hadamard_128=fake_had,
        stream="stream",
    )
    # First hadamard call must receive 16-byte-aligned staged_in (float16), NOT misaligned x.
    assert had_calls[0][0] is staged_in
    assert had_calls[0][1] is rot_f16
    # Second hadamard call uses mixed-dtype directly into 16-byte-aligned BF16 out.
    assert had_calls[1][0] is gemm_out
    assert had_calls[1][1] is out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("in_dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("out_dtype", (torch.float16, torch.bfloat16))
def test_had_r_128_cuda_matches_reference(in_dtype, out_dtype):
    torch.manual_seed(0x4AD128)
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn((4, 512), dtype=in_dtype, device=device)
    pre = torch.randn((512,), dtype=torch.float16, device=device)
    post = torch.randn((512,), dtype=torch.float16, device=device)
    out = torch.empty((4, 512), dtype=out_dtype, device=device)
    had_mod.had_r_128(x, out, pre_scale=pre, post_scale=post, scale=1.0)
    torch.cuda.synchronize(device)

    h = _hadamard_128_matrix(device)
    ref = ((x.float() * pre.float()).view(4, 4, 128) @ h).view(4, 512) * post.float()
    ref = ref.to(out_dtype)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("in_dtype", (torch.float16, torch.bfloat16))
def test_had_r_128_expert_pre_cuda_matches_reference(in_dtype):
    torch.manual_seed(0x4AD101)
    device = torch.device("cuda", torch.cuda.current_device())
    tokens, top_k, num_experts, width = 3, 2, 4, 256
    x = torch.randn((tokens, width), dtype=in_dtype, device=device)
    suh = torch.randn((num_experts, width), dtype=torch.float16, device=device)
    topk_ids = torch.tensor(
        [[0, 2], [num_experts, 3], [1, -1]], dtype=torch.int32, device=device
    )
    out = torch.full(
        (tokens * top_k, width), float("nan"), dtype=torch.float16, device=device
    )

    had_mod.had_r_128_expert_pre(x, out, suh, topk_ids)
    torch.cuda.synchronize(device)

    h = _hadamard_128_matrix(device)
    ref = torch.zeros((tokens * top_k, width), dtype=torch.float16, device=device)
    for t in range(tokens):
        for k in range(top_k):
            e = int(topk_ids[t, k].item())
            if 0 <= e < num_experts:
                row = ((x[t].float() * suh[e].float()).view(-1, 128) @ h).view(width)
                ref[t * top_k + k] = row.to(torch.float16)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_had_r_128_expert_clamped_relu2_bridge_cuda_matches_reference():
    torch.manual_seed(0x4AD102)
    device = torch.device("cuda", torch.cuda.current_device())
    flat_rows, num_experts, width = 6, 4, 256
    clamp_scale = 8.0
    inp = torch.randn((flat_rows, width), dtype=torch.float16, device=device) * 4.0
    w1_svh = torch.randn((num_experts, width), dtype=torch.float16, device=device)
    w2_suh = torch.randn((num_experts, width), dtype=torch.float16, device=device)
    topk_ids = torch.tensor(
        [[0, 2], [num_experts, 3], [1, -1]], dtype=torch.int32, device=device
    )
    out = torch.full(
        (flat_rows, width), float("nan"), dtype=torch.float16, device=device
    )

    had_mod.had_r_128_expert_clamped_relu2_bridge(
        inp, out, w1_svh, w2_suh, topk_ids, clamp_scale=clamp_scale
    )
    torch.cuda.synchronize(device)

    h = _hadamard_128_matrix(device)
    flat_ids = topk_ids.reshape(-1)
    ref = torch.zeros((flat_rows, width), dtype=torch.float16, device=device)
    for r in range(flat_rows):
        e = int(flat_ids[r].item())
        if 0 <= e < num_experts:
            x = (inp[r].float().view(-1, 128) @ h).view(width) * w1_svh[e].float()
            clamped = (clamp_scale * torch.tanh(x / clamp_scale)).to(torch.bfloat16)
            act = torch.relu(clamped).square().float()
            u = act * w2_suh[e].float()
            ref[r] = (u.view(-1, 128) @ h).view(width).to(torch.float16)
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("out_dtype", (torch.float16, torch.bfloat16))
def test_had_r_128_expert_post_reduce_cuda_matches_reference(out_dtype):
    torch.manual_seed(0x4AD103)
    device = torch.device("cuda", torch.cuda.current_device())
    tokens, top_k, num_experts, width = 3, 2, 4, 256
    inp = torch.randn((tokens * top_k, width), dtype=torch.float16, device=device)
    w2_svh = torch.randn((num_experts, width), dtype=torch.float16, device=device)
    topk_ids = torch.tensor(
        [[0, 2], [num_experts, 3], [1, -1]], dtype=torch.int32, device=device
    )
    topk_weights = torch.tensor(
        [[0.7, 0.3], [0.4, 0.6], [0.5, 0.5]], dtype=torch.float32, device=device
    )
    out = torch.full((tokens, width), float("nan"), dtype=out_dtype, device=device)

    had_mod.had_r_128_expert_post_reduce(inp, out, w2_svh, topk_ids, topk_weights)
    torch.cuda.synchronize(device)

    h = _hadamard_128_matrix(device)
    ref = torch.zeros((tokens, width), dtype=torch.float32, device=device)
    for t in range(tokens):
        for k in range(top_k):
            e = int(topk_ids[t, k].item())
            if 0 <= e < num_experts:
                rot = (inp[t * top_k + k].float().view(-1, 128) @ h).view(width)
                ref[t] += rot * w2_svh[e].float() * float(topk_weights[t, k].item())
    torch.testing.assert_close(out, ref.to(out_dtype), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_had_r_128_expert_swiglu_bridge_cuda_matches_reference():
    torch.manual_seed(0x4AD104)
    device = torch.device("cuda", torch.cuda.current_device())
    flat_rows, num_experts, width = 6, 4, 256
    gate_in = torch.randn((flat_rows, width), dtype=torch.float16, device=device) * 0.5
    up_in = torch.randn((flat_rows, width), dtype=torch.float16, device=device) * 0.5
    gate_svh = torch.randn((num_experts, width), dtype=torch.float16, device=device)
    up_svh = torch.randn((num_experts, width), dtype=torch.float16, device=device)
    down_suh = torch.randn((num_experts, width), dtype=torch.float16, device=device)
    expert_ids = torch.tensor(
        [0, 2, -1, num_experts, 3, 1], dtype=torch.int32, device=device
    )
    out = torch.full(
        (flat_rows, width), float("nan"), dtype=torch.float16, device=device
    )

    had_mod.had_r_128_expert_swiglu_bridge(
        gate_in, up_in, gate_svh, up_svh, down_suh, expert_ids, out
    )
    torch.cuda.synchronize(device)

    h = _hadamard_128_matrix(device)
    ref = torch.zeros((flat_rows, width), dtype=torch.float16, device=device)
    for r in range(flat_rows):
        e = int(expert_ids[r].item())
        if 0 <= e < num_experts:
            g = (gate_in[r].float().view(-1, 128) @ h).view(width) * gate_svh[e].float()
            u = (up_in[r].float().view(-1, 128) @ h).view(width) * up_svh[e].float()
            act = (torch.nn.functional.silu(g) * u).to(torch.bfloat16).float()
            u2 = act * down_suh[e].float()
            ref[r] = (u2.view(-1, 128) @ h).view(width).to(torch.float16)
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)

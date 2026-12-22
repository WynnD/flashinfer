"""PTX assembly, dequant bit-exactness, and GPU refcheck tests for SM8x kernels."""

from __future__ import annotations

import ast
import math
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile

import pytest
import torch

from b12x.gemm.blockscaled import _sm8x_dequant as dq


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f32_to_u32(f: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f))[0]


def _bf16_to_f32(h: int) -> float:
    return _u32_to_f32((h & 0xFFFF) << 16)


def _parse_inline_asm_constraints(constraints: str) -> tuple[list[str], list[str]]:
    tokens = [tok.strip() for tok in constraints.split(",") if tok.strip()]
    outputs = [tok for tok in tokens if tok.startswith(("=", "+"))]
    inputs = [tok for tok in tokens if not tok.startswith(("=", "+"))]
    return outputs, inputs


def _reg_class(constraint: str) -> str | None:
    match = re.search(r"[a-zA-Z]", constraint)
    return match.group(0) if match is not None else None


@pytest.mark.cpu_only
def test_sm8x_multi_output_inline_asm_uses_early_clobber():
    """Multi-output SM8x PTX helpers sharing a register class with inputs must use '=&'."""
    for n in (2, 3, 4):
        assert dq._outputs(n) == ",".join(["=&r"] * n)

    base_dir = pathlib.Path(dq.__file__).parent
    allowed_dynamic = {"_scalar_asm", "_struct_asm", "_f32_asm"}
    checked_calls = 0

    for fname in ("_sm8x_dequant.py", "_sm8x_int8_gemm.py"):
        tree = ast.parse((base_dir / fname).read_text(), filename=fname)
        for func in ast.walk(tree):
            if not isinstance(func, ast.FunctionDef):
                continue
            for node in ast.walk(func):
                if (
                    not isinstance(node, ast.Call)
                    or not isinstance(node.func, ast.Attribute)
                    or node.func.attr != "inline_asm"
                ):
                    continue
                checked_calls += 1
                constraint_arg = node.args[3]
                if not (
                    isinstance(constraint_arg, ast.Constant)
                    and isinstance(constraint_arg.value, str)
                ):
                    assert func.name in allowed_dynamic, (
                        f"{fname}:{func.name} uses non-literal inline_asm constraints"
                    )
                    continue
                outputs, inputs = _parse_inline_asm_constraints(constraint_arg.value)
                if len(outputs) < 2:
                    continue
                input_classes = {
                    cls for tok in inputs if (cls := _reg_class(tok)) is not None
                }
                for out_tok in outputs:
                    if _reg_class(out_tok) in input_classes:
                        assert out_tok.startswith("=&"), (
                            f"{fname}:{func.name} multi-output constraint "
                            f"{constraint_arg.value!r} missing early-clobber on {out_tok!r}"
                        )

    assert checked_calls >= 20


@pytest.mark.cpu_only
def test_sm8x_act_workspace_validation_cpu():
    """_act_workspace_ptrs rejects missing or host workspaces."""
    from b12x.gemm.blockscaled._sm8x_int8_gemm import _act_workspace_ptrs

    dev = torch.device("cuda", 0)
    with pytest.raises(ValueError, match="workspace is required"):
        _act_workspace_ptrs(None, 64, 256, dev)
    with pytest.raises(ValueError, match="CUDA tensor"):
        _act_workspace_ptrs(torch.empty((65536,), dtype=torch.uint8), 64, 256, dev)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["sm_80", "sm_86", "sm_89"])
def test_sm8x_ptx_assembles_cleanly(arch: str):
    """Assemble every SM8x dequant and INT8 MMA/scaling PTX body via ptxas."""
    ptxas = shutil.which("ptxas")
    if ptxas is None:
        pytest.skip("ptxas not available in PATH")

    bodies = {
        "ue8m0_to_bf16x2": (dq.UE8M0_TO_BF16X2_ASM, [("b32", "%r0")], [("b32", "%r1")]),
        "ue8m0x2_pair": (
            dq.UE8M0X2_TO_BF16X2_PAIR_ASM,
            [("b32", "%r0"), ("b32", "%r1")],
            [("b32", "%r2")],
        ),
        "ue8m0_half_f32": (
            dq.UE8M0_HALF_TO_F32_ASM,
            [("f32", "%f0")],
            [("b32", "%r1")],
        ),
        "e4m3_to_bf16x2": (dq.E4M3_TO_BF16X2_ASM, [("b32", "%r0")], [("b32", "%r1")]),
        "e4m3x2_pair": (
            dq.E4M3X2_TO_BF16X2_PAIR_ASM,
            [("b32", "%r0"), ("b32", "%r1")],
            [("b32", "%r2")],
        ),
        "e4m3x4_quad": (
            dq.E4M3X4_TO_BF16X2_QUAD_ASM,
            [("b32", "%r0"), ("b32", "%r1"), ("b32", "%r2"), ("b32", "%r3")],
            [("b32", "%r4")],
        ),
        "e4m3_half_f32": (
            dq.E4M3_HALF_TO_F32_ASM,
            [("f32", "%f0")],
            [("b32", "%r1")],
        ),
        "e4m3x4_scaled": (
            dq.E4M3X4_SCALED_TO_BF16X2X2_ASM,
            [("b32", "%r0"), ("b32", "%r1")],
            [("b32", "%r2"), ("b32", "%r3")],
        ),
        "e4m3x4_scaled_fma": (
            dq.E4M3X4_SCALED_BF16X2X2_FMA_ASM,
            [("b32", "%r0"), ("b32", "%r1")],
            [("b32", "%r2"), ("b32", "%r3")],
        ),
        "e2m1x8_scaled": (
            dq.E2M1X8_SCALED_TO_BF16X2X4_ASM,
            [("b32", "%r0"), ("b32", "%r1"), ("b32", "%r2"), ("b32", "%r3")],
            [("b32", "%r4"), ("b32", "%r5")],
        ),
        "int8x4": (
            dq.INT8X4_TO_BF16X2X2_ASM,
            [("b32", "%r0"), ("b32", "%r1")],
            [("b32", "%r2")],
        ),
    }

    funcs = [".version 7.8", f".target {arch}", ".address_size 64"]
    for name, (asm, outs, ins) in bodies.items():
        all_ops = outs + ins
        body = asm
        for idx in range(len(all_ops) - 1, -1, -1):
            body = body.replace(f"${idx}", all_ops[idx][1])
        decls = []
        r_cnt = sum(1 for t, _ in all_ops if t == "b32")
        f_cnt = sum(1 for t, _ in all_ops if t == "f32")
        if r_cnt:
            decls.append(f".reg .b32 %r<{r_cnt + 2}>;")
        if f_cnt:
            decls.append(f".reg .f32 %f<{f_cnt + 2}>;")
        params = [".param .u64 out_ptr"]
        param_loads = []
        for i, (_, reg) in enumerate(ins):
            params.append(f".param .u32 in_{i}")
            param_loads.append(f"ld.param.u32 {reg}, [in_{i}];")
        stores = ["ld.param.u64 %rd0, [out_ptr];"]
        for i, (t, reg) in enumerate(outs):
            stores.append(f"st.global.{t} [%rd0 + {i * 4}], {reg};")
        funcs.append(
            f".visible .entry test_{name}({', '.join(params)}) {{\n"
            f"  .reg .u64 %rd<2>;\n  "
            + "\n  ".join(decls)
            + "\n  "
            + "\n  ".join(param_loads)
            + "\n"
            + body
            + "\n  "
            + "\n  ".join(stores)
            + "\n  ret;\n}"
        )

    funcs.append(
        """
.visible .entry test_int8_mma_and_helpers(
    .param .u64 out_ptr,
    .param .u32 a,
    .param .f32 f1,
    .param .f32 f2,
    .param .f32 f3
) {
  .reg .u64 %rd0;
  .reg .b32 %r<14>;
  .reg .f32 %f<6>;
  ld.param.u64 %rd0, [out_ptr];
  ld.param.u32 %r4, [a];
  mov.b32 %r5, %r4;
  mov.b32 %r6, %r4;
  mov.b32 %r7, %r4;
  mov.b32 %r8, %r4;
  mov.b32 %r9, %r4;
  mov.b32 %r10, 0x4B400000;
  mov.b32 %r11, 0x4B400000;
  mov.b32 %r12, 0x4B400000;
  mov.b32 %r13, 0x4B400000;
  mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
    {%r0, %r1, %r2, %r3},
    {%r4, %r5, %r6, %r7},
    {%r8, %r9},
    {%r10, %r11, %r12, %r13};
  ld.param.f32 %f1, [f1];
  ld.param.f32 %f2, [f2];
  ld.param.f32 %f3, [f3];
  {
    .reg .f32 x, d, s;
    mov.b32 x, %r0;
    sub.rn.f32 d, x, 0f4B400000;
    mul.rn.f32 s, %f1, %f2;
    fma.rn.f32 %f0, d, s, %f3;
  }
  max.NaN.f32 %f4, %f0, 0f2B8CBCCC;
  rcp.rn.f32 %f5, %f4;
  st.global.f32 [%rd0], %f5;
  ret;
}
"""
    )

    with tempfile.TemporaryDirectory() as td:
        ptx_path = pathlib.Path(td) / f"{arch}.ptx"
        cubin_path = pathlib.Path(td) / f"{arch}.cubin"
        ptx_path.write_text("\n".join(funcs))
        res = subprocess.run(
            [ptxas, f"--gpu-name={arch}", "-o", str(cubin_path), str(ptx_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"ptxas failed for {arch}:\n{res.stderr}"


@pytest.mark.cpu_only
def test_sm8x_e4m3_and_ue8m0_edge_value_bit_model():
    """Verify bit-exact E4M3 NaN and UE8M0 [0..255] / high-exponent sub-FMA math."""
    all_e4m3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    for b in range(256):
        mag = b & 0x7F
        f = _u32_to_f32(mag << 20) * math.ldexp(1.0, 119)
        if mag == 0x7F:
            f = _u32_to_f32(0x7FC00000)
        got = _u32_to_f32(_f32_to_u32(f) | ((b & 0x80) << 24))
        ref = float(all_e4m3[b].float().item()) * 0.5
        if math.isnan(ref):
            assert math.isnan(got)
        else:
            assert got == ref

        # Verify packed BF16 FMA NaN patch across all 256 bytes paired with 0x7F/0xFF.
        for b1 in (0x00, 0x01, 0x7E, 0x7F, 0xFF):
            x0 = (b << 8) | (b1 << 24)
            s0 = (x0 >> 4) & 0x07F007F0
            n0 = (((s0 + 0x00100010) & 0x08000800) * 15) & 0xFFFFFFFF
            v0 = ((x0 & 0x80008000) | s0 | n0) & 0xFFFFFFFF
            for lane, byte in ((0, b), (1, b1)):
                val = _bf16_to_f32((v0 >> (16 * lane)) & 0xFFFF) * math.ldexp(1.0, 120)
                ref_full = float(all_e4m3[byte].float().item())
                if math.isnan(ref_full):
                    assert math.isnan(val)
                else:
                    assert val == ref_full

    for e in range(256):
        bits = 0x00400000 if e == 0 else (0x7FC00000 if e == 255 else (e << 23))
        s_w = _u32_to_f32(bits) * 0.5
        if e == 255:
            assert math.isnan(s_w)
            continue
        assert s_w == math.ldexp(1.0, -128 if e == 0 else e - 128)
        if e >= 233:
            # Verify sub.rn.f32 recovery stays finite where s_w * (-MAGIC_F32) overflows.
            for block_sum in (-48768, 0, 48768):
                x = _u32_to_f32((0x4B400000 + block_sum) & 0xFFFFFFFF)
                d = x - _u32_to_f32(0x4B400000)
                assert d == float(block_sum)
                s_a = 1e-12 if block_sum == 0 else 1e-35
                prod = d * (s_w * s_a)
                assert math.isfinite(prod)
                if block_sum == 0:
                    assert prod == 0.0


def _require_sm80_plus():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        pytest.skip(f"SM80+ required, got SM{major}x")


def _require_sm8x():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cap = torch.cuda.get_device_capability()
    if cap not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip(f"SM80/SM86/SM89 required, got SM{cap[0]}{cap[1]}")


def _make_recipe_weight(recipe: str, n: int, k: int, device: torch.device):
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.gemm import blockscaled

    gen = torch.Generator(device="cpu").manual_seed(42 + n + k)
    if recipe == "q8_0":
        from b12x.testing.q8_0_reference import dequantize_blocks

        raw = torch.randint(0, 256, (n, k // 32, 34), generator=gen, dtype=torch.uint8)
        scales = torch.randn((n, k // 32, 1), generator=gen).half() / 128
        raw[..., :2] = scales.contiguous().view(torch.uint8)
        weight = blockscaled.pack_weight(raw.to(device), recipe="q8_0")
        ref_w = dequantize_blocks(raw).to(device)
        return weight, ref_w

    if recipe == "mxfp4":
        codes = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.uint8).to(
            device
        )
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).contiguous()
        exponents = torch.randint(
            122, 131, (n, k // 32), generator=gen, dtype=torch.uint8
        ).to(device)
        storage = swizzle_block_scale(exponents)
        weight = blockscaled.pack_weight(packed, storage, recipe="mxfp4")
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device=device,
            dtype=torch.float32,
        )
        ref_w = lut[codes.long()] * torch.exp2(
            exponents.float() - 127.0
        ).repeat_interleave(32, dim=1)
        return weight, ref_w

    if recipe == "nvfp4":
        codes = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.uint8).to(
            device
        )
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).contiguous()
        scales = (
            (torch.rand((n, k // 16), generator=gen) * 1.5 + 0.125)
            .to(torch.float8_e4m3fn)
            .to(device)
        )
        storage = swizzle_block_scale(scales)
        global_scale = torch.tensor([0.25], dtype=torch.float32, device=device)
        weight = blockscaled.pack_weight(
            packed, storage, recipe="nvfp4", global_scale=global_scale
        )
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device=device,
            dtype=torch.float32,
        )
        ref_w = (
            lut[codes.long()]
            * scales.float().repeat_interleave(16, dim=1)
            * global_scale
        )
        return weight, ref_w

    if recipe == "mxfp8":
        values = (
            (torch.randn((n, k), generator=gen) * 1.5)
            .to(torch.float8_e4m3fn)
            .to(device)
        )
        exponents = torch.randint(
            122, 131, (n, k // 32), generator=gen, dtype=torch.uint8
        ).to(device)
        weight = blockscaled.pack_weight(values, exponents)
        ref_w = values.float() * torch.exp2(
            exponents.float() - 127.0
        ).repeat_interleave(32, dim=1)
        return weight, ref_w

    raise ValueError(f"unexpected recipe {recipe!r}")


@pytest.mark.parametrize("recipe", ["q8_0", "mxfp4", "nvfp4", "mxfp8"])
@pytest.mark.parametrize(
    "m,n,k",
    [(64, 256, 256), (73, 1536, 1024)],
    ids=["aligned", "tail_73x1536x1024"],
)
def test_sm8x_gemm_compiled_refcheck_and_graph_replay(
    recipe: str, m: int, n: int, k: int
):
    """Execute compile_sm8x_gemm on GPU and verify numerical parity + CUDA Graph replay."""
    _require_sm80_plus()
    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.gemm.blockscaled._sm8x_int8_gemm import (
        compile_sm8x_gemm,
        sm8x_gemm_workspace_bytes,
    )

    device = torch.device("cuda")
    ordinal = torch.cuda.current_device()
    weight, ref_w = _make_recipe_weight(recipe, n, k, device)
    values, scales, global_scale, _ = _weight_parts(weight)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    expected = (x.float() @ ref_w.T).to(torch.bfloat16)

    runner = compile_sm8x_gemm(ordinal, recipe, n, k)
    ws_bytes = sm8x_gemm_workspace_bytes(recipe, m, k)
    ws = (
        torch.empty((ws_bytes,), dtype=torch.uint8, device=device)
        if ws_bytes > 0
        else None
    )
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    gs = global_scale if recipe == "nvfp4" else None

    runner(x, values, scales, gs, out, ws, None)
    torch.cuda.synchronize()

    rel_err = float(
        torch.linalg.vector_norm(out.float() - expected.float())
        / torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
    )
    tol = 0.004 if recipe == "mxfp8" else 0.02
    assert rel_err < tol, f"{recipe} ({m}x{n}x{k}) rel_err={rel_err}"

    # Verify zero-drift CUDA Graph replay.
    eager_ref = out.clone()
    out.fill_(float("nan"))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        runner(x, values, scales, gs, out, ws, None)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager_ref)


def test_sm8x_gemm_mxfp4_high_exponents_and_nan_propagation():
    """Verify MXFP4 UE8M0 e in [233, 254] never corrupts to -Inf and NaNs propagate."""
    _require_sm80_plus()
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.gemm.blockscaled._sm8x_int8_gemm import (
        compile_sm8x_gemm,
        quantize_bf16_to_int8_k32,
        quantize_bf16_to_int8_per_row,
        sm8x_gemm_workspace_bytes,
    )

    device = torch.device("cuda")
    ordinal = torch.cuda.current_device()
    m, n, k = 64, 128, 128

    # 1. MXFP4 high UE8M0 exponents e in [233, 254] on all-zero weights must stay 0.0,
    # and a non-zero e=233 block with small activations must stay finite and non-zero.
    packed_zero = torch.zeros((n, k // 2), dtype=torch.uint8, device=device)
    high_exp = torch.full((n, k // 32), 240, dtype=torch.uint8, device=device)
    high_exp[:, 0] = 233
    high_exp[:, 1] = 254
    w_mxfp4 = blockscaled.pack_weight(
        packed_zero, swizzle_block_scale(high_exp), recipe="mxfp4"
    )
    vals, scales, _, _ = _weight_parts(w_mxfp4)
    x_zero = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    ws = torch.empty(
        (sm8x_gemm_workspace_bytes("mxfp4", m, k),), dtype=torch.uint8, device=device
    )
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    compile_sm8x_gemm(ordinal, "mxfp4", n, k)(x_zero, vals, scales, None, out, ws, None)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))

    # Non-zero e=233 weight (code 2 -> +1.0) in K-block 0 with tiny BF16 activation 1e-10.
    packed_blk0 = torch.zeros((n, k // 2), dtype=torch.uint8, device=device)
    packed_blk0[:, :16] = 0x22  # E2M1 code 2 (+1.0) for both nibbles
    x_small = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    x_small[:, :32] = 1e-10
    w_mxfp4_nz = blockscaled.pack_weight(
        packed_blk0, swizzle_block_scale(high_exp), recipe="mxfp4"
    )
    vals_nz, scales_nz, _, _ = _weight_parts(w_mxfp4_nz)
    compile_sm8x_gemm(ordinal, "mxfp4", n, k)(
        x_small, vals_nz, scales_nz, None, out, ws, None
    )
    torch.cuda.synchronize()
    expected_val = (
        float(x_small[0, 0].float().item()) * 32.0 * math.ldexp(1.0, 233 - 127)
    )
    assert torch.isfinite(out).all()
    assert (out.float() > 0).all()
    assert ((out.float() - expected_val).abs().max().item() / expected_val) < 0.02

    # 2. MXFP4 UE8M0 e == 255 (NaN) propagates NaN.
    nan_exp = torch.full((n, k // 32), 255, dtype=torch.uint8, device=device)
    w_mxfp4_nan = blockscaled.pack_weight(
        packed_zero, swizzle_block_scale(nan_exp), recipe="mxfp4"
    )
    vals_n, scales_n, _, _ = _weight_parts(w_mxfp4_nan)
    compile_sm8x_gemm(ordinal, "mxfp4", n, k)(
        x_zero, vals_n, scales_n, None, out, ws, None
    )
    torch.cuda.synchronize()
    assert torch.isnan(out).all()

    # 3. NVFP4 E4M3 NaN scale (0x7F / 0xFF) propagates NaN rather than ±240.0.
    nv_scales = torch.full((n, k // 16), 0x7F, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    nv_scales[n // 2 :] = torch.tensor(0xFF, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    nv_storage = swizzle_block_scale(nv_scales)
    nv_gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    w_nvfp4_nan = blockscaled.pack_weight(
        packed_zero, nv_storage, recipe="nvfp4", global_scale=nv_gs
    )
    v_nv, s_nv, g_nv, _ = _weight_parts(w_nvfp4_nan)
    compile_sm8x_gemm(ordinal, "nvfp4", n, k)(x_zero, v_nv, s_nv, g_nv, out, ws, None)
    torch.cuda.synchronize()
    assert torch.isnan(out).all()

    # 4. MXFP8 E4M3 NaN weight (0x7F / 0xFF) propagates NaN rather than ±480.0.
    fp8_nan = torch.full((n, k), 0x7F, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    fp8_nan[n // 2 :] = torch.tensor(0xFF, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    unit_exp = torch.full((n, k // 32), 127, dtype=torch.uint8, device=device)
    w_mxfp8_nan = blockscaled.pack_weight(fp8_nan, unit_exp)
    v_fp8, s_fp8, _, _ = _weight_parts(w_mxfp8_nan)
    x_one = torch.ones((m, k), dtype=torch.bfloat16, device=device)
    compile_sm8x_gemm(ordinal, "mxfp8", n, k)(
        x_one, v_fp8, s_fp8, None, out, None, None
    )
    torch.cuda.synchronize()
    assert torch.isnan(out).all()

    # 5. Dynamic BF16->INT8 quantizers propagate NaN activations into scales.
    x_nan = torch.ones((4, 128), dtype=torch.bfloat16, device=device)
    x_nan[1, 37] = float("nan")
    q_row = torch.empty((4, 128), dtype=torch.int8, device=device)
    s_row = torch.empty((4,), dtype=torch.float32, device=device)
    quantize_bf16_to_int8_per_row(x_nan, q_row, s_row)
    q_k32 = torch.empty((4, 128), dtype=torch.int8, device=device)
    s_k32 = torch.empty((4, 4), dtype=torch.float32, device=device)
    quantize_bf16_to_int8_k32(x_nan, q_k32, s_k32)
    torch.cuda.synchronize()
    assert torch.isnan(s_row[1]) and torch.isfinite(s_row[[0, 2, 3]]).all()
    assert torch.isnan(s_k32[1, 1]) and torch.isfinite(s_k32[0]).all()


def test_sm8x_gemm_workspace_validation_gpu():
    """compile_sm8x_gemm validates workspace presence, contiguity, alignment, and size."""
    _require_sm80_plus()
    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.gemm.blockscaled._sm8x_int8_gemm import (
        compile_sm8x_gemm,
        sm8x_gemm_workspace_bytes,
    )

    device = torch.device("cuda")
    ordinal = torch.cuda.current_device()
    m, n, k = 64, 128, 128
    weight, _ = _make_recipe_weight("mxfp4", n, k, device)
    vals, scales, _, _ = _weight_parts(weight)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    runner = compile_sm8x_gemm(ordinal, "mxfp4", n, k)
    need = sm8x_gemm_workspace_bytes("mxfp4", m, k)

    with pytest.raises(ValueError, match="workspace is required"):
        runner(x, vals, scales, None, out, None, None)

    small_ws = torch.empty((need - 1,), dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="workspace needs"):
        runner(x, vals, scales, None, out, small_ws, None)

    big_ws = torch.empty((need + 32,), dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="16-byte aligned"):
        runner(x, vals, scales, None, out, big_ws[1 : need + 1], None)

    noncontig_ws = torch.empty((need, 2), dtype=torch.uint8, device=device)[:, 0]
    with pytest.raises(ValueError, match="contiguous"):
        runner(x, vals, scales, None, out, noncontig_ws, None)


@pytest.mark.parametrize(
    "m,n,k,expected_tile_m",
    [
        (1, 256, 256, 64),
        (17, 256, 256, 64),
        (73, 256, 256, 64),
        (1024, 4096, 256, 128),
    ],
    ids=["m1_tm64", "m17_tm64", "m73_tm64", "m1024_tm128"],
)
def test_sm8x_w8a8_per_channel_gemm_refcheck(
    m: int, n: int, k: int, expected_tile_m: int
):
    """Execute standalone sm8x_w8a8_per_channel_gemm + per-row quantizer on GPU."""
    _require_sm80_plus()
    from b12x.gemm.blockscaled._sm8x_int8_gemm import (
        _TILE_N,
        _pick_tile_m,
        quantize_bf16_to_int8_per_row,
        sm8x_w8a8_per_channel_gemm,
    )

    device = torch.device("cuda")
    ordinal = torch.cuda.current_device()
    assert (
        _pick_tile_m(m, (n + _TILE_N - 1) // _TILE_N, ordinal, True) == expected_tile_m
    )
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    q_a = torch.empty((m, k), dtype=torch.int8, device=device)
    s_a = torch.empty((m,), dtype=torch.float32, device=device)
    quantize_bf16_to_int8_per_row(x, q_a, s_a)
    w_q = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=device)
    s_w = (torch.rand((n,), dtype=torch.float32, device=device) + 0.05) * 0.01

    out = sm8x_w8a8_per_channel_gemm(q_a, s_a, w_q, s_w)
    torch.cuda.synchronize()

    expected = ((q_a.float() @ w_q.float().T) * s_a[:, None] * s_w[None, :]).to(
        torch.bfloat16
    )
    rel_err = float(
        torch.linalg.vector_norm(out.float() - expected.float())
        / torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
    )
    assert rel_err < 0.005


@pytest.mark.parametrize("recipe", ["q8_0", "mxfp4", "nvfp4", "mxfp8"])
@pytest.mark.parametrize(
    "m,n,k,source_activation",
    [
        (8, 512, 512, "identity"),
        (73, 1536, 1024, "identity"),
        (64, 512, 512, "swiglu_bf16"),
    ],
)
def test_sm8x_blockscaled_plan_end_to_end(
    recipe: str, m: int, n: int, k: int, source_activation: str
):
    """End-to-end SM8x blockscaled.plan check across tc_gemv, sm8x_gemm, and swiglu_bf16."""
    _require_sm8x()
    if source_activation == "swiglu_bf16" and recipe not in ("nvfp4", "mxfp8"):
        pytest.skip("swiglu_bf16 is only defined for nvfp4/mxfp8")

    import torch.nn.functional as F

    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.preparation.types import require_prepared
    from tests.experimental.b12x.gemm._blockscaled import prepared

    device = torch.device("cuda")
    weight, ref_w = _make_recipe_weight(recipe, n, k, device)
    if source_activation == "swiglu_bf16":
        raw = torch.randn((m, 2 * k), dtype=torch.bfloat16, device=device)
        gate, up = raw[:, :k], raw[:, k:]
        x_eff = (F.silu(gate.float()).to(torch.bfloat16).float() * up.float()).to(
            torch.bfloat16
        )
        source = raw
    else:
        source = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        x_eff = source
    expected = (x_eff.float() @ ref_w.T).to(torch.bfloat16)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)

    with prepared(
        source,
        weight,
        source_activation=source_activation,
        out=out,
    ) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        expected_backend = "tc_gemv" if m <= 32 else "sm8x_gemm"
        assert state.config.a16_backend == expected_backend
        values, scales, global_scale, _ = _weight_parts(weight)
        state.run(source, values, scales, global_scale, out=out)
        torch.cuda.synchronize()
        rel_err = float(
            torch.linalg.vector_norm(out.float() - expected.float())
            / torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
        )
        tol = 0.005 if (m <= 32 or recipe == "mxfp8") else 0.02
        assert rel_err < tol

# Copyright (c) 2025 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contract, offline multi-arch compilation, and live parity tests for SM8x/SM12x sequence ops."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x._lib import compiler as b12x_compiler
from b12x._lib import gating as b12x_gating
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.sequence import gdn_prefill, kda_prefill, ple_embedding
from b12x.sequence._shared.delta_prefill import _cute_kernels as delta_cute
from b12x.sequence.gdn_prefill._tuning import (
    BACKEND,
    GdnPrefillConfig,
    tiles_capacity,
)
from b12x.sequence.ple_embedding import _preparation as ple_prep
from b12x.sequence.ple_embedding import reference as ple_ref
from b12x.testing.delta_prefill_cases import (
    PrefillCase,
    assert_close,
    make_inputs,
    oracle,
    prepared_binding,
)

_SM8X_CAPS = ((8, 0), (8, 6), (8, 9))
_SM12X_CAPS = ((12, 0), (12, 1))
_EXPECTED_ARCHS = ("sm80", "sm86", "sm89", "sm120a", "sm121a")


@contextmanager
def _offline_target(cap: tuple[int, int], sm_count: int = 82, ordinal: int = 0):
    prev_ord = b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL
    prev_no_jit = b12x_compiler._OFFLINE_CUTE_NO_JIT
    prev_keys = dict(b12x_compiler._DEVICE_ARCH_KEYS)
    try:
        b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL = None
        b12x_compiler._DEVICE_ARCH_KEYS.clear()
        b12x_compiler._configure_offline_compile_target(ordinal, cap, sm_count)
        yield
    finally:
        b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL = prev_ord
        b12x_compiler._OFFLINE_CUTE_NO_JIT = prev_no_jit
        b12x_compiler._DEVICE_ARCH_KEYS.clear()
        b12x_compiler._DEVICE_ARCH_KEYS.update(prev_keys)


def _require_sm8x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    cap = torch.cuda.get_device_capability(0)
    if cap not in _SM8X_CAPS:
        pytest.skip(f"requires SM80/SM86/SM89 GPU, found sm_{cap[0]}{cap[1]}")
    return torch.device("cuda", 0)


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    cap = torch.cuda.get_device_capability(0)
    if cap not in _SM12X_CAPS:
        pytest.skip(f"requires SM120/SM121 GPU, found sm_{cap[0]}{cap[1]}")
    return torch.device("cuda", 0)


def _ref_e4m3fn_u8_to_f32(raw_u8: torch.Tensor) -> torch.Tensor:
    """CPU tensor mirror of b12x.sequence.ple_embedding._kernels._e4m3fn_u8_to_f32."""
    u = raw_u8.to(torch.int64) & 0xFF
    sign = (u & 0x80) << 24
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    is_zero = (exp == 0) & (mant == 0)
    is_sub = (exp == 0) & (mant != 0)
    is_nan = (exp == 15) & (mant == 7)
    norm_bits = (sign | ((exp + 120) << 23) | (mant << 20)).to(torch.uint32)
    norm_f = norm_bits.view(torch.float32)
    sub_mag = mant.to(torch.float32) * (1.0 / 512.0)
    sub_f = torch.where(sign != 0, -sub_mag, sub_mag)
    zero_f = sign.to(torch.uint32).view(torch.float32)
    nan_f = (sign | 0x7FC00000).to(torch.uint32).view(torch.float32)
    return torch.where(
        is_nan,
        nan_f,
        torch.where(is_zero, zero_f, torch.where(is_sub, sub_f, norm_f)),
    )


@pytest.mark.cpu_only
def test_sm8x_sequence_op_gating_and_meta(monkeypatch):
    for op in (gdn_prefill, kda_prefill, ple_embedding):
        assert op.META.archs == _EXPECTED_ARCHS

    monkeypatch.setattr(b12x_gating, "has_cutlass_dsl", lambda *_a, **_kw: True)
    monkeypatch.setattr(b12x_gating, "has_triton", lambda: True)

    for cap in (*_SM8X_CAPS, *_SM12X_CAPS):
        monkeypatch.setattr(
            b12x_gating, "get_compute_capability", lambda _d=None, c=cap: c
        )
        assert b12x_gating.is_b12x() is (cap in _SM12X_CAPS)
        assert b12x_gating.is_sm8x() is (cap in _SM8X_CAPS)
        assert b12x_gating.default_is_supported() is (cap in _SM12X_CAPS)
        assert gdn_prefill.is_supported() is True
        assert kda_prefill.is_supported() is True
        assert ple_embedding.is_supported() is True

    for unsupported in (None, (7, 5), (9, 0)):
        monkeypatch.setattr(
            b12x_gating,
            "get_compute_capability",
            lambda _d=None, c=unsupported: c,
        )
        assert b12x_gating.is_b12x() is False
        assert b12x_gating.is_sm8x() is False
        assert gdn_prefill.is_supported() is False
        assert kda_prefill.is_supported() is False
        assert ple_embedding.is_supported() is False


@pytest.mark.cpu_only
def test_sm8x_delta_prefill_and_ple_arch_predicates(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert delta_cute._delta_prefill_supports_tma_and_stmatrix() is False
    assert ple_prep._ple_uses_software_fp8(0) is True

    for cap in ((8, 0), (8, 6)):
        with _offline_target(cap, 82):
            assert delta_cute._delta_prefill_supports_tma_and_stmatrix(0) is False
            assert ple_prep._ple_uses_software_fp8(0) is True

    with _offline_target((8, 9), 128):
        assert delta_cute._delta_prefill_supports_tma_and_stmatrix(0) is False
        assert ple_prep._ple_uses_software_fp8(0) is False

    for cap in _SM12X_CAPS:
        with _offline_target(cap, 148):
            assert delta_cute._delta_prefill_supports_tma_and_stmatrix(0) is True
            assert ple_prep._ple_uses_software_fp8(0) is False


@pytest.mark.cpu_only
def test_offline_target_ordinal_miss_does_not_probe_live_cuda(monkeypatch):
    def _fail_live(*_args, **_kwargs):
        raise AssertionError("live CUDA probe must not run during offline compilation")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fail_live)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _fail_live)

    with _offline_target((8, 6), 82, ordinal=1):
        sm86_key = b12x_compiler._DEVICE_ARCH_KEYS[1]
        assert sm86_key[1] == (8, 6)
        assert b12x_compiler.current_compile_arch_key(None) == sm86_key
        assert b12x_compiler.current_compile_arch_key(1) == sm86_key
        assert b12x_compiler.current_compile_arch_key(0) is None
        assert delta_cute._delta_prefill_supports_tma_and_stmatrix(None) is False
        assert delta_cute._delta_prefill_supports_tma_and_stmatrix(1) is False
        assert delta_cute._delta_prefill_supports_tma_and_stmatrix(0) is False
        assert ple_prep._ple_uses_software_fp8(None) is True
        assert ple_prep._ple_uses_software_fp8(1) is True
        assert ple_prep._ple_uses_software_fp8(0) is True

    with _offline_target((12, 0), 148, ordinal=1):
        sm120_key = b12x_compiler._DEVICE_ARCH_KEYS[1]
        assert sm120_key[1] == (12, 0)
        assert b12x_compiler.current_compile_arch_key(None) == sm120_key
        assert b12x_compiler.current_compile_arch_key(1) == sm120_key
        assert b12x_compiler.current_compile_arch_key(0) is None
        assert delta_cute._delta_prefill_supports_tma_and_stmatrix(None) is True
        assert delta_cute._delta_prefill_supports_tma_and_stmatrix(1) is True
        assert delta_cute._delta_prefill_supports_tma_and_stmatrix(0) is False
        assert ple_prep._ple_uses_software_fp8(None) is False
        assert ple_prep._ple_uses_software_fp8(1) is False
        assert ple_prep._ple_uses_software_fp8(0) is True


@pytest.mark.cpu_only
def test_ple_resolve_software_fp8_prefers_detected_identity():
    for cap, expected in (
        ((8, 0), True),
        ((8, 6), True),
        ((8, 9), False),
        ((12, 0), False),
        ((12, 1), False),
    ):
        detected = SimpleNamespace(
            ordinal=0,
            identity=DeviceIdentity("nvidia", cap, 82, f"synthetic SM{cap[0]}{cap[1]}"),
        )
        assert ple_prep._resolve_software_fp8(detected) is expected


@pytest.mark.cpu_only
def test_ple_software_e4m3fn_decode_bit_exact_all_256_bytes():
    all_u8 = torch.arange(256, dtype=torch.uint8)
    expected = all_u8.view(torch.float8_e4m3fn).to(torch.float32)
    actual = _ref_e4m3fn_u8_to_f32(all_u8)

    finite_mask = (all_u8 != 0x7F) & (all_u8 != 0xFF)
    assert torch.equal(
        actual[finite_mask].view(torch.int32),
        expected[finite_mask].view(torch.int32),
    )
    assert torch.isnan(actual[0x7F]) and torch.isnan(actual[0xFF])


_OFFLINE_COMPILE_WORKER = r"""
from dataclasses import replace
import json
import multiprocessing
import os
import sys

cfg = json.loads(sys.argv[1])
arch = tuple(cfg["arch"])
sm_count = int(cfg["sm_count"])
smem = int(cfg["smem"])

from b12x._lib import compile_pool, compiler
from b12x.preparation import DeviceIdentity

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

identity = DeviceIdentity("nvidia", arch, sm_count, f"Offline SM{arch[0]}{arch[1]}")

from b12x.sequence._shared.delta_prefill.preparation import compile_prefill
from b12x.sequence.gdn_prefill._tuning import (
    TUNING as GDN_TUNING,
    GdnPrefillQuery,
    tiles_capacity,
)
from b12x.sequence.kda_prefill._tuning import (
    TUNING as KDA_TUNING,
    KdaPrefillQuery,
)
from b12x.sequence.ple_embedding._preparation import compile_embedding
from b12x.sequence.ple_embedding._tuning import (
    TUNING as PLE_TUNING,
    PleEmbeddingQuery,
)

# 1. GDN prefill: sequential and chunk_parallel
gdn_query = GdnPrefillQuery(
    key_heads=2,
    value_heads=4,
    head_dim=128,
    model_dtype="bfloat16",
    state_dtype="float32",
    qk_l2norm=True,
    checkpoint_export=False,
    max_tokens=256,
    max_seqs=2,
    max_state_slots=8,
    null_state_index=0,
)
gdn_seq_cfg = GDN_TUNING.default_config(gdn_query, identity)
compile_prefill(
    "gdn_prefill",
    gdn_query.to_dict(),
    GDN_TUNING.encode_config(gdn_seq_cfg),
    0,
)
segments = (gdn_query.max_tokens + 127) // 128 + gdn_query.max_seqs
gdn_par_cfg = replace(
    gdn_seq_cfg,
    algorithm="chunk_parallel",
    segment_tokens=128,
    v_split=64,
    k_split=1,
    stages=2,
    window_tiles=tiles_capacity(gdn_query.max_tokens, segments),
)
compile_prefill(
    "gdn_prefill",
    gdn_query.to_dict(),
    GDN_TUNING.encode_config(gdn_par_cfg),
    0,
)

# 2. KDA prefill
kda_query = KdaPrefillQuery(
    heads=4,
    head_dim=128,
    model_dtype="bfloat16",
    state_dtype="float32",
    qk_l2norm=True,
    checkpoint_export=False,
    max_tokens=128,
    max_seqs=2,
    max_state_slots=8,
    null_state_index=0,
)
kda_cfg = KDA_TUNING.default_config(kda_query, identity)
compile_prefill(
    "kda_prefill",
    kda_query.to_dict(),
    KDA_TUNING.encode_config(kda_cfg),
    0,
)

# 3. PLE embedding: all four quantization modes
ple_cubins = {}
ple_ptx_has_e4m3 = {}
for quant_mode in (
    "bf16",
    "fp8_e4m3_per_tensor",
    "nvfp4_group16",
    "exl3_ngram_4bit",
):
    ple_query = PleEmbeddingQuery(
        max_tokens=8,
        max_seqs=2,
        vocab_size=128,
        eos_token_id=127,
        max_order=3,
        heads_per_order=2,
        base_table_size=7,
        table_alignment=8,
        geometry=((7, 11, 13, 17), (0, 7, 18, 31), (11, 13, 17), 48),
        input_alignments=(16,) * 10,
        quant_mode=quant_mode,
        table_memory="device",
        output_dtype="bfloat16",
        embedding_dim=128,
        tp_size=1,
        tp_rank=0,
        lookup_alignments=(16, 16, 16, 16),
    )
    _hash_progs, lookup, _gather = compile_embedding(
        PLE_TUNING.encode_query(ple_query),
        {"backend": "triton"},
        0,
    )
    ple_cubins[quant_mode] = len(lookup.asm.get("cubin", b""))
    ptx_text = lookup.asm.get("ptx", "")
    if isinstance(ptx_text, bytes):
        ptx_text = ptx_text.decode("utf-8", errors="ignore")
    ple_ptx_has_e4m3[quant_mode] = "e4m3" in ptx_text

cache_root = os.environ["B12X_COMPILE_CACHE_DIR"]
o_sizes = []
for root, _, filenames in os.walk(cache_root):
    for fn in filenames:
        if fn.endswith(".o"):
            o_sizes.append(os.path.getsize(os.path.join(root, fn)))

print(
    json.dumps(
        {
            "cute_o_count": len(o_sizes),
            "cute_o_min_bytes": min(o_sizes) if o_sizes else 0,
            "ple_cubins": ple_cubins,
            "ple_ptx_has_e4m3": ple_ptx_has_e4m3,
        }
    )
)
"""


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "arch,sm_count,cute_arch,expect_sw_fp8",
    [
        ((8, 0), 108, "sm_80", True),
        ((8, 6), 82, "sm_86", True),
        ((8, 9), 128, "sm_89", False),
        ((12, 0), 148, "sm_120a", False),
        ((12, 1), 48, "sm_121a", False),
    ],
)
def test_offline_compilation_delta_prefill_and_ple_across_archs(
    tmp_path: Path,
    arch: tuple[int, int],
    sm_count: int,
    cute_arch: str,
    expect_sw_fp8: bool,
):
    """Compile GDN (sequential + chunk_parallel), KDA, and PLE offline on SM80/86/89/120/121."""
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

    payload = json.dumps(
        {
            "arch": list(arch),
            "sm_count": sm_count,
            "smem": 101376,
        }
    )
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
    # Prologue + prepare + recurrence for GDN seq, GDN chunk_parallel (+4 aux), and KDA.
    assert result["cute_o_count"] >= 10, result
    assert result["cute_o_min_bytes"] > 0, result
    assert all(sz > 0 for sz in result["ple_cubins"].values()), result
    assert result["ple_cubins"]["exl3_ngram_4bit"] > 0, result
    if expect_sw_fp8:
        assert result["ple_ptx_has_e4m3"]["fp8_e4m3_per_tensor"] is False
        assert result["ple_ptx_has_e4m3"]["nvfp4_group16"] is False


def _run_gdn_prefill_parity(device: torch.device, algorithm: str) -> None:
    lengths = (384, 144) if algorithm == "chunk_parallel" else (96, 48)
    case = PrefillCase("gdn", 2, 4, lengths)
    max_tokens = sum(lengths)
    max_seqs = len(lengths)
    tensors = make_inputs(case, device=device, seed=1234)
    ref_out, ref_pool = oracle(case, tensors, qk_l2norm=True)

    config = None
    if algorithm == "chunk_parallel":
        seg = 128
        segments = (max_tokens + seg - 1) // seg + max_seqs
        config = GdnPrefillConfig(
            backend=BACKEND,
            v_split=64,
            k_split=1,
            stages=3,
            window_tiles=tiles_capacity(max_tokens, segments),
            algorithm="chunk_parallel",
            segment_tokens=seg,
        )

    with prepared_binding(
        case,
        tensors,
        qk_l2norm=True,
        config=None if config is None else config.to_dict(),
    ) as binding:
        gdn_prefill.run(binding)
        torch.cuda.synchronize(device)
        out = tensors["output"]
        final_slots = tensors["recurrent_state"][tensors["final_state_indices"]]
        ref_slots = ref_pool[tensors["final_state_indices"]]

    assert_close(f"gdn_prefill[{algorithm}].output", out, ref_out, ratio=0.02)
    assert_close(f"gdn_prefill[{algorithm}].state", final_slots, ref_slots, ratio=0.02)


def _run_kda_prefill_parity(device: torch.device) -> None:
    case = PrefillCase("kda", 4, 4, (96, 48))
    tensors = make_inputs(case, device=device, seed=4321)
    ref_out, ref_pool = oracle(case, tensors, qk_l2norm=True)

    with prepared_binding(case, tensors, qk_l2norm=True) as binding:
        kda_prefill.run(binding)
        torch.cuda.synchronize(device)
        out = tensors["output"]
        final_slots = tensors["recurrent_state"][tensors["final_state_indices"]]
        ref_slots = ref_pool[tensors["final_state_indices"]]

    assert_close("kda_prefill.output", out, ref_out, ratio=0.02)
    assert_close("kda_prefill.state", final_slots, ref_slots, ratio=0.02)


def _run_ple_embedding_parity(
    device: torch.device,
    quant_mode: str,
    *,
    table_memory: str = "device",
    scale_dtype: torch.dtype = torch.bfloat16,
) -> None:
    caps_kwargs = dict(
        device=device,
        max_tokens=8,
        max_seqs=2,
        vocab_size=128,
        eos_token_id=127,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=7,
        embedding_dim=128,
        tp_size=1,
        tp_rank=0,
        table_alignment=8,
        quant_mode=quant_mode,
        table_memory=table_memory,
    )
    if quant_mode == "exl3_ngram_4bit":
        caps_kwargs["scale_dtype"] = scale_dtype
    caps = ple_embedding.Caps(**caps_kwargs)
    geom = ple_embedding.compute_geometry(
        caps,
        prime_sizes=torch.tensor([7, 11, 13, 17], dtype=torch.int64),
        table_offsets=torch.tensor([0, 7, 18, 31], dtype=torch.int64),
        multipliers=torch.tensor([11, 13, 17], dtype=torch.int64),
    )
    layout = ple_embedding.storage_layout(caps, geometry=geom)
    storage = None
    if quant_mode == "bf16":
        weight = (
            torch.randn(layout.weight_shape, device=device)
            .to(torch.bfloat16)
            .contiguous()
        )
        weight_scale = None
        weight_scale_2 = None
    elif quant_mode == "fp8_e4m3_per_tensor":
        # Cover all 254 finite E4M3FN byte codes (skip 0x7F/0xFF NaNs).
        codes = (
            torch.arange(layout.weight_shape[0] * layout.weight_shape[1], device=device)
            % 256
        )
        codes = torch.where(
            (codes == 0x7F) | (codes == 0xFF), torch.zeros_like(codes), codes
        )
        weight = (
            codes.to(torch.uint8)
            .view(layout.weight_shape)
            .view(torch.float8_e4m3fn)
            .contiguous()
        )
        weight_scale = torch.tensor([0.25], dtype=torch.bfloat16, device=device)
        weight_scale_2 = None
    elif quant_mode == "exl3_ngram_4bit":
        storage = layout.allocate_storage()
        rows, words = layout.weight_shape
        head_dim = layout.head_dim
        generator = torch.Generator().manual_seed(0xE13C4)
        nibbles = torch.randint(
            0, 16, (rows, head_dim), generator=generator, dtype=torch.int64
        )
        shifts = torch.arange(4, dtype=torch.int64) * 4
        packed = (nibbles.reshape(rows, words - 1, 4) << shifts).sum(dim=-1)
        weight_cpu = torch.empty((rows, words), dtype=torch.int16)
        scales_fp16 = (
            torch.randint(
                1, 17, (rows,), generator=generator, dtype=torch.int64
            ).float()
            / 16.0
        ).to(torch.float16)
        weight_cpu[:, 0] = scales_fp16.view(torch.int16)
        weight_cpu[:, 1:] = (packed - 0x10000 * (packed >= 0x8000)).to(torch.int16)
        bias_cpu = (
            torch.randn(
                layout.weight_scale_shape, generator=generator, dtype=torch.float32
            )
            * 0.25
        ).to(scale_dtype)
        storage.weight_load_view.copy_(weight_cpu)
        assert storage.weight_scale_load_view is not None
        storage.weight_scale_load_view.copy_(bias_cpu)
        weight = storage.weight
        weight_scale = storage.weight_scale
        weight_scale_2 = storage.weight_scale_2
    else:
        raw = torch.randint(
            0, 256, layout.weight_shape, dtype=torch.uint8, device=device
        )
        weight = raw.contiguous()
        sc = (
            torch.arange(
                layout.weight_scale_shape[0] * layout.weight_scale_shape[1],
                device=device,
            )
            .remainder(120)
            .add(1)
            .to(torch.uint8)
            .view(layout.weight_scale_shape)
            .view(torch.float8_e4m3fn)
            .contiguous()
        )
        weight_scale = sc
        weight_scale_2 = torch.tensor([0.125], dtype=torch.float32, device=device)

    if quant_mode == "exl3_ngram_4bit":
        live_tokens = 5
        query_start_loc = torch.tensor([0, 3, 5], dtype=torch.int32, device=device)
    else:
        live_tokens = 8
        query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
    tensors = {
        "weight": weight,
        "weight_scale": weight_scale,
        "weight_scale_2": weight_scale_2,
        "token_ids": torch.arange(8, dtype=torch.int64, device=device).add_(5),
        "query_start_loc": query_start_loc,
        "committed_history": torch.tensor(
            [[127, 127], [3, 9]], dtype=torch.int64, device=device
        ),
        "num_seqs": torch.tensor([2], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([live_tokens], dtype=torch.int32, device=device),
        "out": torch.zeros(
            layout.output_shape, dtype=layout.output_dtype, device=device
        ),
    }
    inv = ple_embedding.invocation_from_tensors(**tensors)
    plan = ple_embedding.plan(caps, geometry=geom, invocation=inv)

    def _prepare_call(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        binding = state.bind(**tensors, scratch=scratch)
        return PreparedCall(run=lambda: state.run(binding))

    try:
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as sess:
            req = plan.request(name=f"ple-{quant_mode}", prepare_call=_prepare_call)
            with sess.prepare((req,)):
                state = plan.prepared.state
                (spec,) = state.layout.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                binding = state.bind(**tensors, scratch=scratch)
                got = state.run(binding).clone()
                torch.cuda.synchronize(device)
                geom_dev = binding._hash_binding.geometry
                reference_kwargs = dict(
                    quant_mode=quant_mode,
                    weight_scale_2=binding.weight_scale_2,
                    num_seqs=2,
                    num_tokens=live_tokens,
                    eos_token_id=127,
                    multipliers=geom_dev.multipliers,
                    prime_sizes=geom_dev.prime_sizes,
                    table_offsets=geom_dev.table_offsets,
                    heads_per_order=2,
                    shard_start=layout.shard_start,
                    embedding_dim=128,
                    output_dtype=layout.output_dtype,
                )
                ref = ple_ref.fused(
                    binding.weight,
                    binding.weight_scale,
                    binding.token_ids,
                    binding.query_start_loc,
                    binding.committed_history,
                    **reference_kwargs,
                )
                torch.testing.assert_close(got.float(), ref.float(), atol=0.0, rtol=0.0)

                if quant_mode == "exl3_ngram_4bit":
                    graph = torch.cuda.CUDAGraph()
                    try:
                        with sess.capture(), torch.cuda.graph(graph):
                            captured = state.run(binding)
                        binding.out.fill_(float("nan"))
                        graph.replay()
                        torch.cuda.synchronize(device)
                        assert captured.data_ptr() == binding.out.data_ptr()
                        assert torch.equal(captured, got)
                        binding.token_ids[:live_tokens].copy_(
                            torch.tensor(
                                [9, 8, 7, 6, 5], dtype=torch.int64, device=device
                            )
                        )
                        graph.replay()
                        torch.cuda.synchronize(device)
                        ref_replayed = ple_ref.fused(
                            binding.weight,
                            binding.weight_scale,
                            binding.token_ids,
                            binding.query_start_loc,
                            binding.committed_history,
                            **reference_kwargs,
                        )
                        torch.testing.assert_close(
                            captured.float(), ref_replayed.float(), atol=0.0, rtol=0.0
                        )
                    finally:
                        graph.reset()
    finally:
        if storage is not None:
            storage.close()


@pytest.mark.parametrize("algorithm", ["sequential", "chunk_parallel"])
def test_sm8x_gdn_prefill_parity(algorithm):
    device = _require_sm8x()
    assert gdn_prefill.is_supported(device) is True
    _run_gdn_prefill_parity(device, algorithm)


def test_sm8x_kda_prefill_parity():
    device = _require_sm8x()
    assert kda_prefill.is_supported(device) is True
    _run_kda_prefill_parity(device)


@pytest.mark.parametrize(
    "quant_mode", ["bf16", "fp8_e4m3_per_tensor", "nvfp4_group16", "exl3_ngram_4bit"]
)
def test_sm8x_ple_embedding_parity(quant_mode):
    device = _require_sm8x()
    assert ple_embedding.is_supported(device) is True
    _run_ple_embedding_parity(device, quant_mode)


@pytest.mark.parametrize("scale_dtype", (torch.float16, torch.bfloat16))
def test_sm8x_ple_embedding_exl3_ngram_mapped_host_parity_and_graph(scale_dtype):
    device = _require_sm8x()
    assert ple_embedding.is_supported(device) is True
    _run_ple_embedding_parity(
        device,
        "exl3_ngram_4bit",
        table_memory="mapped_host",
        scale_dtype=scale_dtype,
    )


@pytest.mark.parametrize("algorithm", ["sequential", "chunk_parallel"])
def test_sm12x_non_regression_gdn_prefill_parity(algorithm):
    device = _require_sm12x()
    assert gdn_prefill.is_supported(device) is True
    _run_gdn_prefill_parity(device, algorithm)


def test_sm12x_non_regression_kda_prefill_parity():
    device = _require_sm12x()
    assert kda_prefill.is_supported(device) is True
    _run_kda_prefill_parity(device)


@pytest.mark.parametrize(
    "quant_mode", ["bf16", "fp8_e4m3_per_tensor", "nvfp4_group16", "exl3_ngram_4bit"]
)
def test_sm12x_non_regression_ple_embedding_parity(quant_mode):
    device = _require_sm12x()
    assert ple_embedding.is_supported(device) is True
    _run_ple_embedding_parity(device, quant_mode)


@pytest.mark.parametrize("scale_dtype", (torch.float16, torch.bfloat16))
def test_sm12x_non_regression_ple_embedding_exl3_ngram_mapped_host_parity_and_graph(
    scale_dtype,
):
    device = _require_sm12x()
    assert ple_embedding.is_supported(device) is True
    _run_ple_embedding_parity(
        device,
        "exl3_ngram_4bit",
        table_memory="mapped_host",
        scale_dtype=scale_dtype,
    )

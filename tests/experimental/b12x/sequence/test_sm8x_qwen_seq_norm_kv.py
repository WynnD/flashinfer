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

"""Contract and live SM8x parity tests for Qwen3.8 sequence/norm/KV kernels."""

from contextlib import contextmanager

import pytest
import torch

from b12x._lib import compiler as b12x_compiler
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdn_decode, gdn_prefill, ple_embedding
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


@contextmanager
def _offline_target(cap: tuple[int, int], sm_count: int = 82):
    prev_ord = b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL
    prev_no_jit = b12x_compiler._OFFLINE_CUTE_NO_JIT
    prev_keys = dict(b12x_compiler._DEVICE_ARCH_KEYS)
    try:
        b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL = None
        b12x_compiler._configure_offline_compile_target(0, cap, sm_count)
        yield
    finally:
        b12x_compiler._OFFLINE_COMPILE_DEVICE_ORDINAL = prev_ord
        b12x_compiler._OFFLINE_CUTE_NO_JIT = prev_no_jit
        b12x_compiler._DEVICE_ARCH_KEYS.clear()
        b12x_compiler._DEVICE_ARCH_KEYS.update(prev_keys)


@pytest.mark.cpu_only
def test_sm8x_delta_prefill_and_ple_arch_predicates(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert delta_cute._delta_prefill_supports_tma_and_stmatrix() is False
    assert ple_prep._ple_uses_software_fp8(0) is False

    for cap in ((8, 0), (8, 6)):
        with _offline_target(cap, 82):
            assert delta_cute._delta_prefill_supports_tma_and_stmatrix() is False
            assert ple_prep._ple_uses_software_fp8(0) is True

    with _offline_target((8, 9), 128):
        assert delta_cute._delta_prefill_supports_tma_and_stmatrix() is False
        assert ple_prep._ple_uses_software_fp8(0) is False

    for cap in ((12, 0), (12, 1)):
        with _offline_target(cap, 148):
            assert delta_cute._delta_prefill_supports_tma_and_stmatrix() is True
            assert ple_prep._ple_uses_software_fp8(0) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("algorithm", ["sequential", "chunk_parallel"])
def test_sm8x_gdn_prefill_parity(algorithm):
    device = torch.device("cuda", 0)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("quant_mode", ["bf16", "fp8_e4m3_per_tensor", "nvfp4_group16"])
def test_sm8x_ple_embedding_parity(quant_mode):
    device = torch.device("cuda", 0)
    caps = ple_embedding.Caps(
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
        table_memory="device",
    )
    geom = ple_embedding.compute_geometry(
        caps,
        prime_sizes=torch.tensor([7, 11, 13, 17], dtype=torch.int64),
        table_offsets=torch.tensor([0, 7, 18, 31], dtype=torch.int64),
        multipliers=torch.tensor([11, 13, 17], dtype=torch.int64),
    )
    layout = ple_embedding.storage_layout(caps, geometry=geom)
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

    tensors = {
        "weight": weight,
        "weight_scale": weight_scale,
        "weight_scale_2": weight_scale_2,
        "token_ids": torch.arange(8, dtype=torch.int64, device=device).add_(5),
        "query_start_loc": torch.tensor([0, 4, 8], dtype=torch.int32, device=device),
        "committed_history": torch.tensor(
            [[127, 127], [3, 9]], dtype=torch.int64, device=device
        ),
        "num_seqs": torch.tensor([2], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([8], dtype=torch.int32, device=device),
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

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        req = plan.request(name=f"ple-{quant_mode}", prepare_call=_prepare_call)
        with sess.prepare((req,)):
            state = plan.prepared.state
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            binding = state.bind(**tensors, scratch=scratch)
            got = state.run(binding).clone()
            torch.cuda.synchronize(device)
            geom_dev = binding._hash_binding.geometry
            ref = ple_ref.fused(
                binding.weight,
                binding.weight_scale,
                binding.token_ids,
                binding.query_start_loc,
                binding.committed_history,
                quant_mode=quant_mode,
                weight_scale_2=binding.weight_scale_2,
                num_seqs=2,
                num_tokens=8,
                eos_token_id=127,
                multipliers=geom_dev.multipliers,
                prime_sizes=geom_dev.prime_sizes,
                table_offsets=geom_dev.table_offsets,
                heads_per_order=2,
                shard_start=layout.shard_start,
                embedding_dim=128,
                output_dtype=layout.output_dtype,
            )

    torch.testing.assert_close(got.float(), ref.float(), atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_sm8x_gdn_decode_and_hyperconnection_smoke():
    from b12x.norm import hyperconnection as hc

    device = torch.device("cuda", 0)

    # 1. GDN decode (recurrent step on SM8x)
    caps = gdn_decode.Caps(
        device=device,
        max_tokens=2,
        max_seqs=2,
        max_state_slots=4,
        key_heads=2,
        value_heads=4,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=True,
    )
    mixed_qkv = (
        torch.randn((2, (2 + 2 + 4) * 128), dtype=torch.bfloat16, device=device) * 0.25
    )
    z = torch.randn((2, 4, 128), dtype=torch.bfloat16, device=device) * 0.25
    a = torch.randn((2, 4), dtype=torch.bfloat16, device=device) * 0.25
    b = torch.randn((2, 4), dtype=torch.bfloat16, device=device) * 0.25
    A_log = torch.randn((4,), dtype=torch.float32, device=device) * 0.25
    dt_bias = torch.randn((4,), dtype=torch.float32, device=device) * 0.25
    norm_weight = torch.ones((128,), dtype=torch.bfloat16, device=device)
    state = torch.randn((4, 4, 128, 128), dtype=torch.float32, device=device) * 0.1
    state_indices = torch.tensor([[0], [1]], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([2], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([2], dtype=torch.int32, device=device)
    num_accepted_tokens = torch.ones((2,), dtype=torch.int32, device=device)
    out = torch.zeros((2, 4, 128), dtype=torch.bfloat16, device=device)
    tensors = dict(
        mixed_qkv=mixed_qkv,
        z=z,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        recurrent_state=state,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        num_accepted_tokens=num_accepted_tokens,
        output=out,
    )
    plan = gdn_decode.plan(
        caps, invocation=gdn_decode.invocation_from_tensors(caps, **tensors)
    )

    def _prep_gdn(st):
        (spec,) = st.layout.scratch_specs()
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        binding = st.bind(**tensors, scratch=sc)
        return PreparedCall(run=lambda: st.run(binding))

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        req = plan.request(name="gdn-decode-sm8x", prepare_call=_prep_gdn)
        with sess.prepare((req,)):
            st = plan.prepared.state
            (spec,) = st.layout.scratch_specs()
            sc = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            binding = st.bind(**tensors, scratch=sc)
            st.run(binding)
            torch.cuda.synchronize(device)
    assert torch.isfinite(out).all()

    # 2. HyperConnection grouped_rmsnorm on SM8x
    hc_caps = hc.Caps(
        device=device, max_tokens=4, hidden_size=256, streams=4, lowrank=64
    )
    hc_plan = hc.plan(hc_caps, invocation={"operation": "grouped_rmsnorm"})
    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        req = hc_plan.request(
            name="hc-sm8x", prepare_call=lambda _st: PreparedCall(run=lambda: None)
        )
        with sess.prepare((req,)):
            x = torch.randn((4, 1024), dtype=torch.bfloat16, device=device)
            w = torch.ones((1024,), dtype=torch.bfloat16, device=device)
            norm_buf = torch.empty((4, 1024), dtype=torch.bfloat16, device=device)
            bot_buf = torch.empty((4, 64), dtype=torch.bfloat16, device=device)
            blk_buf = torch.empty((4, 256), dtype=torch.bfloat16, device=device)
            binding = hc.bind(
                hc_plan, normalized=norm_buf, bottleneck=bot_buf, block_input=blk_buf
            )
            y = hc.run_grouped_rmsnorm(x, w, eps=1e-6, binding=binding)
            torch.cuda.synchronize(device)
    assert torch.isfinite(y).all()

"""CPU-only tests for ExLlamaV3 exl3_ngram_4bit PLE storage and reference decode."""

from __future__ import annotations

import pytest
import torch

from b12x.sequence import ple_embedding
from b12x.sequence.ple_embedding import reference


_HEAD_DIM = 160
_WORDS = 1 + _HEAD_DIM // 4


def _make_exl3_ngram_table(
    rows: int, *, head_count: int, seed: int = 0x4B17
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    nibbles = torch.randint(
        0, 16, (rows, _HEAD_DIM), generator=generator, dtype=torch.int64
    )
    nibble_shifts = torch.arange(4, dtype=torch.int64) * 4
    packed_nibbles = (nibbles.reshape(rows, _WORDS - 1, 4) << nibble_shifts).sum(dim=-1)
    words = torch.empty((rows, _WORDS), dtype=torch.int16)
    scales = (
        torch.randint(1, 17, (rows,), generator=generator, dtype=torch.int64).to(
            torch.float32
        )
        / 16.0
    )
    words[:, 0] = scales.to(torch.float16).view(torch.int16)
    words[:, 1:] = (packed_nibbles - 0x10000 * (packed_nibbles >= 0x8000)).to(
        torch.int16
    )
    bias = (
        torch.randn((head_count, _HEAD_DIM), generator=generator, dtype=torch.float32)
        * 0.25
    ).to(torch.float16)
    return words, bias


def _exact_row_decode(
    word_row: torch.Tensor, bias_row: torch.Tensor, *, head_dim: int
) -> torch.Tensor:
    """Spec-literal ExLlamaV3 mul1 K=4 ring decode for one row."""
    words = [int(value) & 0xFFFF for value in word_row.tolist()]
    scale = (
        torch.tensor([words[0]], dtype=torch.uint16).view(torch.float16).float().item()
    )
    nibbles = [(words[1 + (p >> 2)] >> ((p & 3) * 4)) & 0xF for p in range(head_dim)]
    out = []
    for c in range(head_dim):
        state = 0
        for j in range(4):
            state |= nibbles[(c - j) % head_dim] << (4 * j)
        product = (state * 0x83DCD12D) & 0xFFFFFFFF
        byte_sum = sum((product >> (8 * k)) & 0xFF for k in range(4))
        value = (
            (
                torch.tensor([1024 + byte_sum], dtype=torch.float32)
                * 0.00676727294921875
                - 10.3828125
            )
            .to(torch.float16)
            .to(torch.float32)
            .item()
        )
        out.append((value * scale + bias_row[c].float()).to(torch.bfloat16))
    return torch.stack(out)


@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.bfloat16])
def test_exl3_ngram_reference_matches_exact_exllamav3_formula(bias_dtype):
    rows = 6
    head_count = 4
    weights, bias = _make_exl3_ngram_table(rows, head_count=head_count)
    bias = bias.to(bias_dtype)
    ids = torch.tensor(
        [
            [2, 1, 0, 5],
            [1, 3, 4, 0],
            [-1, 2, 2, 2],
            [0, 0, 0, 0],
            [5, 5, 5, 5],
        ],
        dtype=torch.int64,
    )
    max_tokens = ids.shape[0]
    num_tokens = 3
    out = reference.lookup(
        weights,
        bias,
        ids,
        quant_mode="exl3_ngram_4bit",
        shard_start=0,
        embedding_dim=head_count * _HEAD_DIM,
        num_tokens=num_tokens,
        output_dtype=torch.bfloat16,
    )
    assert out.shape == (max_tokens, head_count * _HEAD_DIM)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out[num_tokens:], torch.zeros_like(out[num_tokens:]))
    for token in range(num_tokens):
        for head in range(head_count):
            embedding_id = int(ids[token, head])
            expected = (
                torch.zeros(_HEAD_DIM, dtype=torch.bfloat16)
                if embedding_id < 0
                else _exact_row_decode(
                    weights[embedding_id], bias[head], head_dim=_HEAD_DIM
                )
            )
            actual = out[token, head * _HEAD_DIM : (head + 1) * _HEAD_DIM]
            assert torch.equal(actual, expected)


def test_exl3_ngram_reference_masks_nonlocal_rows_and_shard_boundaries():
    rows = 5
    head_count = 2
    weights, bias = _make_exl3_ngram_table(rows, head_count=head_count)
    bias_bf16 = bias.float().to(torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 2], [4, -1]], dtype=torch.int64)
    out = reference.lookup(
        weights,
        bias_bf16,
        ids,
        quant_mode="exl3_ngram_4bit",
        shard_start=1,
        embedding_dim=head_count * _HEAD_DIM,
        num_tokens=3,
    )
    expected = torch.zeros((3, head_count * _HEAD_DIM), dtype=torch.bfloat16)
    for token in range(3):
        for head in range(head_count):
            embedding_id = int(ids[token, head])
            if 1 <= embedding_id < 1 + rows:
                expected[token, head * _HEAD_DIM : (head + 1) * _HEAD_DIM] = (
                    _exact_row_decode(
                        weights[embedding_id - 1],
                        bias_bf16[head],
                        head_dim=_HEAD_DIM,
                    )
                )
    assert torch.equal(out, expected)


def test_exl3_ngram_dequantize_helper_accepts_selected_rows():
    rows = 3
    head_count = 2
    weights, bias = _make_exl3_ngram_table(rows, head_count=head_count)
    selected = torch.stack([weights[0], weights[2]], dim=0).reshape(1, 2, _WORDS)
    actual = reference._dequantize_selected_exl3_ngram_4bit(
        selected, bias, head_dim=_HEAD_DIM
    )
    expected = torch.stack(
        [
            _exact_row_decode(weights[0], bias[0], head_dim=_HEAD_DIM),
            _exact_row_decode(weights[2], bias[1], head_dim=_HEAD_DIM),
        ]
    ).reshape(1, 2, _HEAD_DIM)
    assert torch.equal(actual, expected)


def _exl3_caps(*, head_dim=_HEAD_DIM, table_memory="device", device="cpu", **kw):
    return ple_embedding.Caps(
        device=device,
        max_tokens=8,
        max_seqs=2,
        vocab_size=128,
        eos_token_id=127,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=16,
        embedding_dim=4 * head_dim,
        tp_size=2,
        tp_rank=0,
        table_alignment=8,
        quant_mode="exl3_ngram_4bit",
        table_memory=table_memory,
        **kw,
    )


def _exl3_geometry(caps):
    return ple_embedding.compute_geometry(
        caps,
        prime_sizes=torch.tensor([5, 7, 11, 13], dtype=torch.int64),
        table_offsets=torch.tensor([0, 5, 12, 23], dtype=torch.int64),
        multipliers=torch.tensor([11, 13, 17], dtype=torch.int64),
    )


@pytest.mark.parametrize(
    ("table_memory", "device"),
    [("device", "cpu"), ("mapped_host", "cuda:0"), ("io_uring", "cuda:0")],
)
def test_exl3_ngram_caps_and_storage_layout(table_memory, device):
    caps = _exl3_caps(table_memory=table_memory, device=device)
    assert caps.quant_mode == "exl3_ngram_4bit"
    assert caps.scale_dtype == torch.bfloat16
    assert caps.head_dim == _HEAD_DIM
    layout = ple_embedding.storage_layout(caps, geometry=_exl3_geometry(caps))
    assert layout.weight_dtype == torch.int16
    if table_memory == "io_uring":
        assert layout.weight_shape == (caps.max_tokens * caps.head_count, _WORDS)
    else:
        assert layout.weight_shape == (
            layout.padded_vocab_size // caps.tp_size,
            _WORDS,
        )
    assert layout.weight_scale_shape == (caps.head_count, _HEAD_DIM)
    assert layout.weight_scale_dtype == torch.bfloat16
    assert layout.weight_scale_2_shape is None
    assert layout.weight_scale_2_dtype is None


@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.bfloat16])
def test_exl3_ngram_caps_accepts_head_bias_dtypes(scale_dtype):
    caps = _exl3_caps(scale_dtype=scale_dtype)
    layout = ple_embedding.storage_layout(caps, geometry=_exl3_geometry(caps))
    assert layout.weight_scale_dtype == scale_dtype


def test_exl3_ngram_caps_rejects_bad_head_dim_and_scale_dtype():
    with pytest.raises(ValueError, match="divisible by 4"):
        _exl3_caps(head_dim=5)
    with pytest.raises(TypeError, match="head_bias scale"):
        _exl3_caps(scale_dtype=torch.float32)


def test_exl3_ngram_reference_contract_validation():
    rows = 2
    head_count = 4
    weights, bias = _make_exl3_ngram_table(rows, head_count=head_count)
    ids = torch.tensor([[0, 0, 0, 0]], dtype=torch.int64)
    kwargs = dict(
        quant_mode="exl3_ngram_4bit",
        shard_start=0,
        embedding_dim=head_count * _HEAD_DIM,
    )

    with pytest.raises(TypeError, match="weight_scale"):
        reference.lookup(weights, None, ids, **kwargs)
    with pytest.raises(ValueError, match="weight_scale_2"):
        reference.lookup(
            weights, bias, ids, weight_scale_2=torch.tensor([1.0]), **kwargs
        )
    with pytest.raises(TypeError, match="weight_scale"):
        reference.lookup(weights, bias[:, :-1], ids, **kwargs)
    with pytest.raises(TypeError, match="torch.int16"):
        reference.lookup(weights.to(torch.uint16), bias, ids, **kwargs)
    with pytest.raises(ValueError, match="divisible by 4"):
        reference.lookup(
            weights,
            bias,
            ids,
            quant_mode="exl3_ngram_4bit",
            shard_start=0,
            embedding_dim=head_count * 160 + 4,
        )

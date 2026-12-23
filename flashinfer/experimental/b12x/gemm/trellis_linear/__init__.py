"""Trellis-coded dense linear for SM12x and Ampere/Ada small-M MUL1 decode.

The operation consumes the checkpoint-native ``trellis_t256`` payload
(``mcg``, ``mul1``, ``lut_fp16``, or ``lut_e4m3`` codebooks) and its two
Hadamard sign vectors. Preparation validates and records zero-copy views;
execution performs input rotation, a W4A16 or direct E4M3-W4A8 GEMM, and
output rotation (or a single fused ``small_m_gemv`` launch for eligible
``M <= 8`` MUL1 queries on SM80/SM86/SM89). Callers that need CUDA-graph
capture must provide stable ``output``, ``c_tmp``, and (on the ``cutedsl``
backend) ``gemm_output`` / rotation scratch tensors to :func:`run`.

Per-architecture contract:

- SM80/SM86: native-layout ``mul1``, ``mcg``, and ``lut_fp16``
  (``small_m_gemv`` for ``M <= 8`` ``mul1`` FP16-compute, ``cutedsl``
  otherwise); ``lut_e4m3`` and compact pair layouts fail closed.
- SM89: native-layout ``mul1``, ``mcg``, ``lut_fp16``, and FP16-compute
  ``lut_e4m3``; BF16-compute ``lut_e4m3`` and compact pair layouts fail
  closed.
- SM120/SM121: all recipes (``mcg``, ``mul1``, ``lut_fp16``, ``lut_e4m3``
  FP16/BF16, native and compact pair layouts).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="trellis_linear",
    group="gemm",
    api_style="oneshot",
    entry_points=(
        "PreparedWeight",
        "TrellisQuery",
        "prepare_weight",
        "prepare_pair_weight",
        "query_from_weight",
        "plan",
        "run",
        "is_supported",
        "clear_caches",
    ),
    dtypes=("bf16", "fp16"),
    archs=("sm80", "sm86", "sm89", "sm120a", "sm121a"),
    recipes=(
        "w4a16/trellis_mcg",
        "w4a16/trellis_lut_e4m3",
        "w4a8/trellis_lut_e4m3",
    ),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/b12x",
        commit="c58a381",
        paths=(
            "b12x/gemm/trellis_linear/",
            "b12x/moe/_shared/kernels/w4a16/",
        ),
    ),
    test_path="tests/experimental/b12x/gemm/test_trellis_linear.py",
    since="1.0.1",
    notes=(
        "Trellis-coded dense W4A16 and direct E4M3-W4A8 linear. SM80/SM86 "
        "support native mul1/mcg/lut_fp16 (small_m_gemv for M<=8 mul1 "
        "FP16-compute, cutedsl otherwise); lut_e4m3 and pair layouts fail "
        "closed. SM89 adds FP16-compute lut_e4m3; BF16 lut_e4m3 and pair "
        "layouts fail closed. SM120/SM121 support all recipes, dtypes, and "
        "native/compact pair layouts."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        PreparedWeight,
        TrellisQuery,
        clear_caches,
        is_supported,
        plan,
        prepare_weight,
        prepare_pair_weight,
        query_from_weight,
        run,
    )

install_lazy_api(globals(), META)

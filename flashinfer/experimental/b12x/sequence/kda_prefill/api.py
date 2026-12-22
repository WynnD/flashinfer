"""Public surface for :mod:`b12x.sequence.kda_prefill`."""

from __future__ import annotations

from ..._lib.gating import default_is_supported

from . import reference
from .._shared.delta_prefill._cute_kernels import clear_caches
from ._impl import Binding, Caps, Plan, bind, plan, run
from ._ops import _run as kda_prefill_out
from ._segment import segment_finalize, segment_plan, segment_summarize
from ._preparation import invocation_from_tensors
from ._tuning import KdaPrefillConfig, KdaPrefillQuery


def is_supported(device=None) -> bool:
    """True on SM80/SM86/SM89 (Ampere/Ada) and SM120/SM121 (Blackwell) with CuTe DSL."""
    return default_is_supported(device, allow_sm8x=True)


__all__ = [
    "Binding",
    "Caps",
    "KdaPrefillConfig",
    "KdaPrefillQuery",
    "Plan",
    "bind",
    "clear_caches",
    "is_supported",
    "kda_prefill_out",
    "plan",
    "invocation_from_tensors",
    "reference",
    "run",
    "segment_finalize",
    "segment_plan",
    "segment_summarize",
]

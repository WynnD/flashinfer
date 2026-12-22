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

"""Target architecture detection and capability predicates."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import sys

import torch


# =============================================================================
# Architecture Detection
# =============================================================================

_UNSET = object()
_ACTIVE_COMPILE_CAPABILITY: ContextVar[object] = ContextVar(
    "b12x_active_compile_capability", default=_UNSET
)


@functools.lru_cache(maxsize=16)
def get_sm_version(device: int | torch.device | str | None = None) -> int:
    """Get the SM version of a CUDA device.

    Args:
        device: CUDA device to query. Can be an int (device index), torch.device,
            device string (e.g., 'cuda:0'), or None to use current device.

    Returns:
        SM version as an integer (e.g., 120 on the current target).
    """
    if not torch.cuda.is_available():
        return 80
    if device is None:
        device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    return props.major * 10 + props.minor


@contextmanager
def compile_target_capability(capability: tuple[int, int] | None):
    """Bind the resolved target compute capability for CuTe codegen in this context."""
    token = _ACTIVE_COMPILE_CAPABILITY.set(capability)
    try:
        yield
    finally:
        _ACTIVE_COMPILE_CAPABILITY.reset(token)


def _valid_capability(value: object) -> tuple[int, int] | None:
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(type(v) is int and v >= 0 for v in value)
    ):
        return (int(value[0]), int(value[1]))
    return None


def _extract_capability_attr(device: object) -> tuple[int, int] | None:
    cap = _valid_capability(getattr(device, "compute_capability", None))
    if cap is not None:
        return cap
    identity = getattr(device, "identity", None)
    if identity is not None:
        return _valid_capability(getattr(identity, "compute_capability", None))
    return None


def _offline_target_capability(
    ordinal: int | None = None,
) -> tuple[bool, tuple[int, int] | None]:
    """Inspect an active offline compile target without importing ``_lib.compiler``.

    Returns ``(is_offline_active, capability)``. When an offline compile target
    is active, callers must not fall through to live ``torch.cuda`` probing on
    an ordinal miss.
    """
    compiler = sys.modules.get("b12x._lib.compiler") or sys.modules.get(
        "flashinfer.experimental.b12x._lib.compiler"
    )
    if compiler is None:
        return (False, None)
    offline_ordinal = getattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    if offline_ordinal is None:
        return (False, None)
    target_ordinal = int(offline_ordinal) if ordinal is None else int(ordinal)
    arch_keys = getattr(compiler, "_DEVICE_ARCH_KEYS", None)
    if not isinstance(arch_keys, dict):
        return (True, None)
    arch_key = arch_keys.get(target_ordinal)
    if arch_key is None and target_ordinal != int(offline_ordinal):
        arch_key = arch_keys.get(int(offline_ordinal))
    if arch_key is not None and len(arch_key) >= 2:
        return (True, _valid_capability(arch_key[1]))
    return (True, None)


def target_compute_capability(device: object = None) -> tuple[int, int] | None:
    """Resolve the target ``(major, minor)`` capability, failing closed to ``None``.

    Resolution order:
      - Explicit ``device``: inspects ``compute_capability`` / ``identity``,
        then offline target tables, then ``torch.cuda.get_device_capability``
        for CUDA ordinals/devices. Non-CUDA or invalid devices return ``None``.
      - Implicit ``device=None``: uses the active ``compile_target_capability``
        context when set (returning ``None`` directly if bound to ``None``),
        then any configured offline compile target, then the current CUDA
        device if available.
    """
    if device is not None:
        cap = _extract_capability_attr(device)
        if cap is not None:
            return cap
        ordinal: int | None
        if type(device) is int:
            if device < 0:
                return None
            ordinal = device
        elif isinstance(device, (torch.device, str)):
            try:
                dev = torch.device(device)
            except (RuntimeError, TypeError, ValueError):
                return None
            if dev.type != "cuda":
                return None
            ordinal = dev.index
            if ordinal is None:
                return target_compute_capability(None)
        else:
            return None
        offline_active, offline_cap = _offline_target_capability(ordinal)
        if offline_active:
            return offline_cap
        try:
            if not torch.cuda.is_available():
                return None
            major, minor = torch.cuda.get_device_capability(ordinal)
            return (int(major), int(minor))
        except Exception:  # noqa: BLE001 - capability probing must fail closed
            return None

    active = _ACTIVE_COMPILE_CAPABILITY.get()
    if active is not _UNSET:
        return active if isinstance(active, tuple) else None
    offline_active, offline_cap = _offline_target_capability(None)
    if offline_active:
        return offline_cap
    try:
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        return (int(major), int(minor))
    except Exception:  # noqa: BLE001 - capability probing must fail closed
        return None


def supports_pdl(device: object = None) -> bool:
    """Return whether the target supports Programmatic Dependent Launch (major >= 9)."""
    cap = target_compute_capability(device)
    return cap is not None and cap[0] >= 9


def supports_v8_global_load(device: object = None) -> bool:
    """Return whether the target supports 256-bit v8 global loads (major >= 10)."""
    cap = target_compute_capability(device)
    return cap is not None and cap[0] >= 10


def supports_fmax3(device: object = None) -> bool:
    """Return whether the target supports 3-operand fmax (major >= 10)."""
    cap = target_compute_capability(device)
    return cap is not None and cap[0] >= 10


def supports_bf16x2_alu(device: object = None) -> bool:
    """Return whether the target supports packed bf16x2 ALU instructions (major >= 9)."""
    cap = target_compute_capability(device)
    return cap is not None and cap[0] >= 9


def supports_native_fp8(device: object = None) -> bool:
    """Return whether the target supports native E4M3FN FP8 instructions (>= (8, 9))."""
    cap = target_compute_capability(device)
    return cap is not None and cap >= (8, 9)


def fp8_bf16_cvt_tier(device: object = None) -> str:
    """Return the E4M3FNx4 -> BF16x4 conversion tier ('sm120', 'sm89', or 'sw')."""
    cap = target_compute_capability(device)
    if cap is None or cap < (8, 9):
        return "sw"
    if cap[0] >= 12:
        return "sm120"
    return "sm89"


def target_sm_version(arch: int, device: object = None) -> int:
    """Clamp a caller-declared SM version to the target capability (fails closed to 80)."""
    cap = target_compute_capability(device)
    if cap is None:
        return min(int(arch), 80)
    return min(int(arch), cap[0] * 10 + cap[1])


__all__ = [
    "compile_target_capability",
    "fp8_bf16_cvt_tier",
    "get_sm_version",
    "supports_bf16x2_alu",
    "supports_fmax3",
    "supports_native_fp8",
    "supports_pdl",
    "supports_v8_global_load",
    "target_compute_capability",
    "target_sm_version",
]

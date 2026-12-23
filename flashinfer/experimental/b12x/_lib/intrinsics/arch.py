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

"""Target architecture detection and capability helpers."""

from __future__ import annotations

import functools
import sys

import torch


# =============================================================================
# Architecture Detection
# =============================================================================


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
    """Query an active offline compile target without importing ``_lib.compiler``."""
    compiler = sys.modules.get("b12x._lib.compiler") or sys.modules.get(
        "flashinfer.experimental.b12x._lib.compiler"
    )
    if compiler is None:
        return (False, None)
    helper = getattr(compiler, "offline_compile_target_capability", None)
    if callable(helper):
        return helper(ordinal)
    return (False, None)


@functools.lru_cache(maxsize=16)
def _cuda_device_capability(ordinal: int) -> tuple[int, int]:
    major, minor = torch.cuda.get_device_capability(ordinal)
    return (int(major), int(minor))


def target_compute_capability(device: object = None) -> tuple[int, int]:
    """Resolve the target ``(major, minor)`` CUDA capability, failing closed to ``(8, 0)``.

    Args:
        device: Explicit capability tuple ``(major, minor)``, an object carrying
            ``compute_capability`` (such as ``DeviceIdentity``), a CUDA ordinal,
            a ``torch.device`` / device string, or ``None`` for the active
            offline compile target or current CUDA device.

    Returns:
        ``(major, minor)`` compute capability tuple. Fails closed to ``(8, 0)``
        when no CUDA capability can be resolved or when an active offline target
        has no architecture entry.
    """
    if device is not None:
        cap = _valid_capability(device)
        if cap is not None:
            return cap
        cap = _extract_capability_attr(device)
        if cap is not None:
            return cap
        ordinal: int | None
        if type(device) is int:
            if device < 0:
                return (8, 0)
            ordinal = device
        elif isinstance(device, (torch.device, str)):
            try:
                dev = torch.device(device)
            except (RuntimeError, TypeError, ValueError):
                return (8, 0)
            if dev.type != "cuda":
                return (8, 0)
            ordinal = dev.index
            if ordinal is None:
                return target_compute_capability(None)
        else:
            return (8, 0)
        offline_active, offline_cap = _offline_target_capability(ordinal)
        if offline_active:
            return offline_cap if offline_cap is not None else (8, 0)
        try:
            if not torch.cuda.is_available():
                return (8, 0)
            return _cuda_device_capability(ordinal)
        except (AttributeError, RuntimeError):
            return (8, 0)

    offline_active, offline_cap = _offline_target_capability(None)
    if offline_active:
        return offline_cap if offline_cap is not None else (8, 0)
    try:
        if not torch.cuda.is_available():
            return (8, 0)
        ordinal = int(torch.cuda.current_device())
        return _cuda_device_capability(ordinal)
    except (AttributeError, RuntimeError):
        return (8, 0)


def get_sm_version(device: int | torch.device | str | None = None) -> int:
    """Get the SM version of a CUDA device.

    Args:
        device: CUDA device to query. Can be an int (device index), torch.device,
            device string (e.g., 'cuda:0'), or None to use current device.

    Returns:
        SM version as an integer (e.g., 120 on SM120, failing closed to 80).
    """
    major, minor = target_compute_capability(device)
    return major * 10 + minor


__all__ = ["get_sm_version", "target_compute_capability"]

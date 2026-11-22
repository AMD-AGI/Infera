###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Power-model registry.

The built-in ``parametric`` model is the default.  Other models plug in
without changes to this tree, either by calling :func:`register_power_model`
or through the ``infera.power_models`` entry-point group; a factory takes
``(profile, config)`` and returns an object with
``solve(phases, cap_w, cap_mode, base_clock_fraction) -> PowerSolution`` and
``phase_power_w(phase, s, s0) -> float``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from infera.projection.core.projection.power.model import ParametricPowerModel
from infera.projection.core.projection.power.specs import GPUPowerProfile

PowerModelFactory = Callable[[GPUPowerProfile, dict[str, Any]], Any]

_REGISTRY: dict[str, PowerModelFactory] = {
    "parametric": lambda profile, cfg: ParametricPowerModel(profile),
}
_ENTRY_POINTS_LOADED = False


def register_power_model(name: str, factory: PowerModelFactory) -> None:
    _REGISTRY[name.lower()] = factory


def _load_entry_points() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    try:
        from importlib.metadata import entry_points

        eps = entry_points()
        group = (
            eps.select(group="infera.power_models")
            if hasattr(eps, "select")
            else eps.get("infera.power_models", [])
        )
        for ep in group:
            try:
                register_power_model(ep.name, ep.load())
            except Exception as exc:
                print(
                    f"[inferasim:Power] WARNING: failed to load power model plugin '{ep.name}': {exc}"
                )
    except Exception:
        pass  # no plugin metadata available; built-ins only


def available_power_models() -> tuple[str, ...]:
    _load_entry_points()
    return tuple(sorted(_REGISTRY))


def get_power_model(
    name: str | None, profile: GPUPowerProfile, config: dict[str, Any] | None = None
):
    _load_entry_points()
    key = (name or "parametric").lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"unknown power model '{name}'; available: {', '.join(available_power_models())}"
        )
    return _REGISTRY[key](profile, config or {})

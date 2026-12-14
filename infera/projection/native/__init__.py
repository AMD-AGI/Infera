###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Optional native (Rust) kernels for the projection models.

The Python implementation is the reference and is always present. When the
compiled extension ``_inferasim_native`` sits next to this file, hot functions
are answered by it instead -- but only where it can return exactly what the
Python function returns (the same double, bit for bit, in the same Python
type). Whenever it cannot guarantee that, it declines and the Python function
runs. Results therefore do not depend on whether the extension is installed.

Build it with ``rust/inferasim_native/build.sh`` (needs a Rust toolchain).

Environment:

``INFERASIM_NATIVE``
    ``0`` / ``off`` / ``false`` / ``no``: never use the extension.
    ``1`` / ``on`` / ``true`` / ``require``: fail at import if it is missing.
    unset / ``auto``: use it when present.
"""

from __future__ import annotations

import importlib
import os
from types import ModuleType

# Revision of the Python references the extension was written against. Bump it
# here and in ``rust/inferasim_native/src/lib.rs`` together whenever a ported
# Python function changes behaviour; a stale binary is then ignored instead of
# silently answering with yesterday's formulas.
ABI = 1

_OFF = {"0", "off", "false", "no"}
_REQUIRE = {"1", "on", "true", "yes", "require"}

_cached: ModuleType | None = None
_resolved = False
_reason = "not loaded yet"


def mode() -> str:
    """``"off"``, ``"require"`` or ``"auto"`` from ``INFERASIM_NATIVE``."""
    raw = os.environ.get("INFERASIM_NATIVE", "auto").strip().lower()
    if raw in _OFF:
        return "off"
    if raw in _REQUIRE:
        return "require"
    return "auto"


def load() -> ModuleType | None:
    """The extension module, or ``None`` when it is disabled or unusable."""
    global _cached, _resolved, _reason
    if _resolved:
        return _cached
    _resolved = True
    current = mode()
    if current == "off":
        _reason = "disabled by INFERASIM_NATIVE"
        return None
    try:
        module = importlib.import_module(f"{__name__}._inferasim_native")
    except ImportError as exc:
        _reason = f"extension not built ({exc})"
        if current == "require":
            raise ImportError(
                "INFERASIM_NATIVE requires the native extension, but it could not be imported. "
                "Build it with rust/inferasim_native/build.sh."
            ) from exc
        return None
    found = getattr(module, "ABI", None)
    if found != ABI:
        _reason = f"extension built for ABI {found}, this tree needs {ABI}; rebuild it"
        if current == "require":
            raise ImportError(f"INFERASIM_NATIVE: {_reason}")
        return None
    _cached = module
    _reason = f"loaded {getattr(module, '__file__', '?')}"
    return module


def status() -> str:
    """One line saying whether the extension is in use, and why not if not."""
    load()
    return _reason

###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Origami GEMM simulation backend.

Origami is an open-source analytical performance model for GEMM kernels on
AMD GPUs (part of the ROCm ecosystem).  It predicts kernel execution time
based on matrix dimensions, data type, tile configuration, and hardware
characteristics.

This is the **default** backend for GEMM simulation in performance projection.

Installation:
    pip install git+https://github.com/ROCm/rocm-libraries.git#subdirectory=shared/origami/python

Environment variables:
    INFERASIM_GEMM_BACKEND  – set to "origami" (or leave unset) to use this backend.
    INFERASIM_GPU_ARCH      – GPU architecture override (e.g. "gfx942", "gfx950").
    INFERASIM_GPU_DEVICE    – GPU device index for hardware detection (default: 0).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from infera.projection.core.projection.simulation_backends.base import (
    GEMMSimulationBackend,
    SimulationResult,
)

# ---------------------------------------------------------------------------
# Lazy import – we don't want to fail at module-import time.
# ---------------------------------------------------------------------------
_origami = None
_origami_available: bool | None = None


# Everything this backend calls on Origami. All of it lives in the package's
# compiled module; see ``_load_origami_extension``.
_ORIGAMI_API = (
    "select_config",
    "get_hardware_for_arch",
    "get_hardware_for_device",
    "string_to_datatype",
    "architecture_t",
    "transpose_t",
    "model_t",
    "problem_t",
    "config_t",
    "dim3_t",
)

# Load Origami's compiled module on its own rather than through the package.
# A switch for the test that compares the two; there is no reason to turn it
# off otherwise.
_ORIGAMI_EXTENSION_ONLY = True


def _load_origami_extension():
    """Origami's compiled module, without importing the package around it.

    ``import origami`` also imports the package's PyTorch-facing selector, and
    with it torch: about two seconds in every process that prices a GEMM, for
    a module nothing here uses. The analytical model itself is the extension
    module ``origami.origami``, which loads in milliseconds and is where the
    package gets every name in ``_ORIGAMI_API`` from.

    The module is registered under its real name, so a later ``import
    origami`` finds it already loaded and re-exports the same objects.
    Returns ``None`` whenever the package is not laid out that way (or is
    already imported), and the caller imports it the ordinary way.
    """
    import importlib.machinery
    import importlib.util
    import sys

    if "origami" in sys.modules:
        return None
    loaded = sys.modules.get("origami.origami")
    if loaded is not None:
        return loaded
    package = importlib.machinery.PathFinder.find_spec("origami")
    if package is None or not package.submodule_search_locations:
        return None
    spec = importlib.machinery.PathFinder.find_spec(
        "origami.origami", list(package.submodule_search_locations)
    )
    if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not all(hasattr(module, attr) for attr in _ORIGAMI_API):
        return None  # not registered: the ordinary import decides what this package is
    sys.modules["origami.origami"] = module
    return module


def _try_import_origami():
    """Try to import origami and cache the result."""
    global _origami, _origami_available
    if _origami_available is not None:
        return _origami_available

    origami = None
    if _ORIGAMI_EXTENSION_ONLY:
        try:
            origami = _load_origami_extension()
        except Exception:  # noqa: BLE001 - any surprise: import it the ordinary way
            origami = None
    if origami is None:
        try:
            import origami  # type: ignore[import-untyped]
        except ImportError:
            _origami = None
            _origami_available = False
            return _origami_available

    # PyPI carries an unrelated project under this name, so check the API we call.
    if all(hasattr(origami, attr) for attr in ("select_config", "get_hardware_for_arch")):
        _origami = origami
        _origami_available = True
    else:
        _origami = None
        _origami_available = False

    return _origami_available


# ---------------------------------------------------------------------------
# Tile-selection memo.
#
# ``origami.select_config`` is a pure function of the problem, the hardware and
# the candidate configs, and a projection asks it about the same few hundred
# GEMM shapes again for every point of a sweep. The memo is shared by every
# backend in the process and holds only what Origami returned (cycles, tile,
# occupancy); the clock conversion and the roofline cap are redone per call.
#
# A key spells out how each argument was built rather than naming the object,
# so two backends share an entry only when they would have made the same call.
# Hardware read from a local GPU has no such description and is never memoised.
# ---------------------------------------------------------------------------
_SELECT_CACHE_ENABLED = True
_SELECT_CACHE_MAX = 1 << 16
_SELECT_CACHE: dict[tuple, tuple[float, tuple[int, int, int], int]] = {}


def clear_select_cache() -> None:
    """Forget every memoised tile selection."""
    _SELECT_CACHE.clear()


# ---------------------------------------------------------------------------
# Known hardware profiles for GPU-less simulation via get_hardware_for_arch.
# ---------------------------------------------------------------------------
@dataclass
class _HardwareProfile:
    """Parameters required by ``origami.get_hardware_for_arch``."""

    arch_enum_name: str  # attribute name on ``origami.architecture_t``
    n_cu: int
    lds_capacity: int  # bytes
    l2_capacity: int  # bytes (per XCD)
    compute_clock_khz: int
    hbm_bandwidth_gbps: float = 5300.0  # peak HBM bandwidth (GB/s)
    # Peak *dense* BF16 matrix throughput (TFLOP/s). FP8 is taken as 2x. Used
    # only for the roofline sanity-cap in ``simulate_gemm`` (see below), not for
    # the primary Origami tile prediction.
    peak_tflops_bf16: float = 1307.0
    # Register-file capacity per CU (bytes). CDNA3/CDNA4 expose 512 KiB of VGPR
    # per CU; ``origami.get_hardware_for_arch`` requires this argument (matches
    # ``get_hardware_for_device(...).rf_capacity`` on gfx942/gfx950).
    rf_capacity: int = 524288


# Bandwidth to assume when a profile carries none, paired with the 1307 TFLOP/s
# the peak getter falls back to so the two halves of the roofline describe the
# same part. Referenced but never defined, this raised ``NameError`` for any
# architecture without a profile -- the one case it exists to cover.
_FALLBACK_HBM_BW_GBPS: float = 5300.0


def resolve_clock_mhz(gpu_clock_mhz: int | None = None) -> int | None:
    """The compute clock to simulate at: ``gpu_clock_mhz``, else ``INFERASIM_GPU_CLOCK_MHZ``, else ``None`` (the profile's)."""
    if gpu_clock_mhz:
        return int(gpu_clock_mhz)
    env = os.getenv("INFERASIM_GPU_CLOCK_MHZ")
    return int(env) if env else None


def _profile_arch(gpu_arch: str | None) -> str:
    """``gpu_arch`` (or ``INFERASIM_GPU_ARCH``) if it has a profile, else ``mi300x``."""
    arch = (gpu_arch or os.getenv("INFERASIM_GPU_ARCH", "mi300x")).lower().strip()
    return arch if arch in _KNOWN_PROFILES else "mi300x"


def _peak_dtype(arch: str, dtype: str) -> str:
    """The ``_PEAK_TFLOPS`` entry a ``dtype`` matrix kernel runs as on ``arch``."""
    peaks = _PEAK_TFLOPS[arch]
    key = str(dtype or "bf16").lower().strip()
    while key not in peaks and key in _DTYPE_FALLBACK:
        key = _DTYPE_FALLBACK[key]
    return key if key in peaks else "bf16"


def dtype_peak_tflops(
    gpu_arch: str | None = None, dtype: str = "bf16", gpu_clock_mhz: int | None = None
) -> float:
    """Dense matrix peak TFLOP/s of a ``dtype`` kernel on ``gpu_arch``.

    The arch's ``_PEAK_TFLOPS`` entry, or at an explicit clock (``gpu_clock_mhz`` /
    ``INFERASIM_GPU_CLOCK_MHZ``) CUs x FLOPs/CU/clock x clock. An architecture
    without a profile gets MI300X's.
    """
    arch = _profile_arch(gpu_arch)
    key = _peak_dtype(arch, dtype)
    clock = resolve_clock_mhz(gpu_clock_mhz)
    if clock is None:
        return _PEAK_TFLOPS[arch][key]
    profile = _KNOWN_PROFILES[arch]
    return profile.n_cu * _FLOPS_PER_CU_CLOCK[profile.arch_enum_name][key] * clock / 1e6


def spec_peak_tflops(gpu_arch: str | None = None, dtype: str = "bf16") -> float:
    """The most a ``dtype`` matrix kernel can do on ``gpu_arch``: the datasheet's
    dense BF16 peak, scaled by the dtype's rate over BF16 in ``_PEAK_TFLOPS``.
    Never below that table, which is at a sustained clock."""
    arch = _profile_arch(gpu_arch)
    peaks = _PEAK_TFLOPS[arch]
    spec = _KNOWN_PROFILES[arch].peak_tflops_bf16 / peaks["bf16"]
    return peaks[_peak_dtype(arch, dtype)] * max(1.0, spec)


def dtype_clock_mhz(
    gpu_arch: str | None = None, dtype: str = "bf16", gpu_clock_mhz: int | None = None
) -> float:
    """The compute clock a ``dtype`` matrix kernel runs at on ``gpu_arch``.

    An explicit clock applies to every datatype. Otherwise it is the one at which
    the profile's CUs reproduce the datatype's peak, ``peak / (CUs x FLOPs/CU/clock)``.
    """
    clock = resolve_clock_mhz(gpu_clock_mhz)
    if clock is not None:
        return float(clock)
    arch = _profile_arch(gpu_arch)
    profile = _KNOWN_PROFILES[arch]
    key = _peak_dtype(arch, dtype)
    per_cu = _FLOPS_PER_CU_CLOCK[profile.arch_enum_name][key]
    return _PEAK_TFLOPS[arch][key] * 1e6 / (profile.n_cu * per_cu)


def profile_peaks(
    gpu_arch: str | None = None, gpu_clock_mhz: int | None = None, dtype: str = "bf16"
) -> tuple[float, float]:
    """``(dtype_peak_tflops, peak HBM GB/s)`` of ``gpu_arch``; bandwidth does not scale with the clock."""
    hbm = _KNOWN_PROFILES[_profile_arch(gpu_arch)].hbm_bandwidth_gbps
    return dtype_peak_tflops(gpu_arch, dtype, gpu_clock_mhz), hbm


_KNOWN_PROFILES: dict[str, _HardwareProfile] = {
    # MI300X / gfx942: HBM3 ~5.3 TB/s, ~1307 TFLOP/s dense BF16
    "mi300x": _HardwareProfile("gfx942", 304, 65536, 4_194_304, 2_100_000, 5300.0, 1307.0),
    "gfx942": _HardwareProfile("gfx942", 304, 65536, 4_194_304, 2_100_000, 5300.0, 1307.0),
    # MI325X / gfx942 (same die as MI300X, HBM3E upgrade): ~6.0 TB/s
    "mi325x": _HardwareProfile("gfx942", 304, 65536, 4_194_304, 2_100_000, 6000.0, 1307.0),
    # MI350X / gfx950: HBM3E ~8.0 TB/s, ~2300 TFLOP/s dense BF16 at 2.2 GHz (CDNA4)
    "mi350x": _HardwareProfile("gfx950", 256, 65536, 4_194_304, 2_200_000, 8000.0, 2300.0),
    # MI355X / gfx950: HBM3E ~8.0 TB/s, ~2500 TFLOP/s dense BF16 (CDNA4)
    "mi355x": _HardwareProfile("gfx950", 256, 65536, 4_194_304, 2_100_000, 8000.0, 2500.0),
    "gfx950": _HardwareProfile("gfx950", 256, 65536, 4_194_304, 2_100_000, 8000.0, 2500.0),
    # Strix Halo / gfx1151 (Ryzen AI Max+ 395, Radeon 8060S, RDNA 3.5): a client APU.
    # 40 CUs at up to 2.9 GHz behind 2 MB of L2 and a 32 MB MALL; WMMA 16x16x16 is
    # 512 BF16 FLOPs/CU/clock, 59.4 TFLOP/s dense. "HBM" is the 256-bit LPDDR5X-8000
    # the CPU shares, 256 GB/s. 192 KB of VGPRs per SIMD, two SIMDs per CU.
    "gfx1151": _HardwareProfile("gfx1151", 40, 65536, 2_097_152, 2_900_000, 256.0, 59.4, 393216),
    "strix_halo": _HardwareProfile("gfx1151", 40, 65536, 2_097_152, 2_900_000, 256.0, 59.4, 393216),
}

# Dense matrix peaks (TFLOP/s) per datatype. A datatype missing here runs as
# its ``_DTYPE_FALLBACK``.
_PEAK_TFLOPS: dict[str, dict[str, float]] = {
    "mi300x": {"bf16": 579, "fp16": 579, "fp8": 1253, "fp4": 1253, "fp32": 110},
    "mi325x": {"bf16": 827, "fp16": 827, "fp8": 1630},
    "mi350x": {
        "bf16": 1445,
        "fp16": 1345,
        "fp8": 3028,
        "fp6": 3630,
        "mxfp4": 4630,
        "fp32": 130,
    },
    "mi355x": {
        "bf16": 1725,
        "fp8": 3500,
        "mxfp8": 2920,
        "fp6": 4085,
        "mxfp6": 4570,
        "fp4": 5155,
        "mxfp4": 5660,
        "fp32": 137,
    },
}
_PEAK_TFLOPS["gfx942"] = _PEAK_TFLOPS["mi300x"]
_PEAK_TFLOPS["gfx950"] = _PEAK_TFLOPS["mi355x"]
# RDNA 3.5 has no FP8 or FP4 WMMA: those weights are upcast and issue at the
# BF16 rate (the ``_DTYPE_FALLBACK`` chain ends there). IU8 WMMA runs at the
# FP16 rate. FP32 is the dual-issue vector rate.
_PEAK_TFLOPS["gfx1151"] = {"bf16": 59.4, "fp16": 59.4, "fp32": 29.7}
_PEAK_TFLOPS["strix_halo"] = _PEAK_TFLOPS["gfx1151"]

# Dense matrix FLOPs per CU per clock, by Origami arch.
_FLOPS_PER_CU_CLOCK: dict[str, dict[str, int]] = {
    "gfx942": {
        "bf16": 2048,
        "fp16": 2048,
        "fp8": 4096,
        "mxfp8": 4096,
        "fp6": 4096,
        "mxfp6": 4096,
        "fp4": 4096,
        "mxfp4": 4096,
        "fp32": 256,
    },
    "gfx950": {
        "bf16": 4096,
        "fp16": 4096,
        "fp8": 8192,
        "mxfp8": 8192,
        "fp6": 16384,
        "mxfp6": 16384,
        "fp4": 16384,
        "mxfp4": 16384,
        "fp32": 256,
    },
    "gfx1151": {"bf16": 512, "fp16": 512, "fp32": 256},
}

# What a datatype runs as where the arch has no peak for it (sub-byte types
# upcast to BF16 on gfx942).
_DTYPE_FALLBACK: dict[str, str] = {
    "fp16": "bf16",
    "fp8_e4m3": "fp8",
    "fp8_e5m2": "fp8",
    "int8": "fp8",
    "mxfp8": "fp8",
    "mxfp6": "fp6",
    "fp6": "bf16",
    "int4": "fp4",
    "fp4": "bf16",
    "mxfp4": "bf16",
}

# Achievable fractions of peak for the roofline sanity-cap. The cap only exists
# to trim Origami's small-M (memory-bound decode) over-prediction — a spurious
# ~1/M inflation from tile quantisation. It must NOT override Origami's
# compute-bound tile model for large-M / prefill GEMMs (which is accurate,
# including the native FP8 speedup once K>=MI.k tiles are available).
#
# ``_ROOFLINE_MEM_EFF`` sets how tightly the memory-bound floor caps small-M.
# ``_ROOFLINE_COMPUTE_EFF`` is deliberately *low* so the compute ceiling stays
# well above Origami's real compute-bound predictions (which reach ~55-70% of
# peak) and never clips them; it only guards against a pathological case where
# even the compute roofline is exceeded.
_ROOFLINE_MEM_EFF = 0.70
_ROOFLINE_COMPUTE_EFF = 0.40

# A transfer only reaches peak bandwidth once it is big enough to saturate the
# memory system, and a decode step's grouped expert GEMM is often not. Measured
# across expert counts, achieved bandwidth climbs from a small fraction of peak
# on a single expert to a plateau, and the curve collapses onto *bytes moved*
# rather than onto the model the transfer came from.
#
# That effect is real for a transfer in isolation and deliberately *not* wired in
# here, because a decode step's expert GEMMs are not in isolation. The benchmark
# drains the stream between calls; a decode step does the opposite, running
# gate/up/down back-to-back over every layer under one graph replay, so the
# memory system sees a single multi-GB stream and sits at the plateau throughout.
# The ramp applies to the step, not to each call within it: charging it per
# ``_roofline_floor`` call made the ladder dramatically worse, worst at batch 1
# and TP>1, where a lone slice of a multi-GB step gets priced as though it were
# the whole transfer.

# ---------------------------------------------------------------------------
# Dtype mapping:  config dtype string  →  origami datatype string
# (origami.string_to_datatype accepts these short-hand names)
# ---------------------------------------------------------------------------
# Physical operand width, in bytes per element, of each precision the expert /
# projection GEMMs can run at. ``mxfp4`` is block-scaled: 4-bit elements plus one
# E8M0 scale per block of 32 = 4 + 8/32 bits = 0.53125 B/el.
_OPERAND_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "fp8_e5m2": 1.0,
    "int8": 1.0,
    "mxfp4": 0.53125,
    "fp4": 0.5,
    "int4": 0.5,
}

# Dense matrix-throughput of each precision relative to BF16 on CDNA3/CDNA4:
# each halving of operand width doubles the MFMA rate.
_PEAK_MULTIPLE: dict[str, float] = {
    "fp32": 0.5,
    "bf16": 1.0,
    "fp16": 1.0,
    "fp8": 2.0,
    "fp8_e4m3": 2.0,
    "fp8_e5m2": 2.0,
    "int8": 2.0,
    "mxfp4": 4.0,
    "fp4": 4.0,
    "int4": 4.0,
}


def _dtype_operand_bytes(sim_dtype: str, native_fp8: bool = False) -> float:
    key = str(sim_dtype or "bf16").lower().strip()
    if key in _OPERAND_BYTES:
        return _OPERAND_BYTES[key]
    # Unknown precision that the caller flagged as fp8-native, or any non-bf16
    # name we do not recognise, is at worst fp8-width.
    return 1.0 if native_fp8 else 2.0


# Sub-byte operands that only CDNA4 (gfx950) has a matrix instruction for. On
# CDNA3 (gfx942) the engines upcast them to BF16 inside the kernel, so they still
# stream at their packed width but issue at the BF16 rate.
_FP4_FAMILY = frozenset({"mxfp4", "fp4", "mxfp6", "int4"})
_FP8_FAMILY = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2", "int8"})
# RDNA 3.5 (gfx1151) has neither: FP8 and sub-byte weights issue at the BF16
# WMMA rate, and so does IU8.
_NO_FP4_MATRIX = frozenset({"gfx942", "gfx1151"})
_NO_FP8_MATRIX = frozenset({"gfx1151"})


def fp4_mfma_native(arch_enum_name: str | None) -> bool:
    """Whether an architecture (Origami enum name, e.g. ``gfx942``) has FP4 MFMA."""
    return str(arch_enum_name or "").lower() not in _NO_FP4_MATRIX


def fp8_mfma_native(arch_enum_name: str | None) -> bool:
    """Whether an architecture (Origami enum name) has an FP8/INT8 matrix rate above BF16."""
    return str(arch_enum_name or "").lower() not in _NO_FP8_MATRIX


def arch_peak_multiple(gpu_arch: str | None, dtype: str) -> float:
    """Matrix throughput of ``dtype`` relative to BF16 on ``gpu_arch`` (a profile key)."""
    profile = _KNOWN_PROFILES.get(str(gpu_arch or "").lower().strip())
    enum = profile.arch_enum_name if profile is not None else None
    return _dtype_peak_multiple(
        dtype,
        native_fp8=(dtype == "fp8"),
        fp4_native=fp4_mfma_native(enum),
        fp8_native=fp8_mfma_native(enum),
    )


def _dtype_peak_multiple(
    sim_dtype: str, native_fp8: bool = False, fp4_native: bool = True, fp8_native: bool = True
) -> float:
    key = str(sim_dtype or "bf16").lower().strip()
    if key in _FP4_FAMILY and not fp4_native:
        return 1.0
    if key in _FP8_FAMILY and not fp8_native:
        return 1.0
    if key in _PEAK_MULTIPLE:
        return _PEAK_MULTIPLE[key]
    return 2.0 if native_fp8 else 1.0


_DTYPE_MAP: dict[str, str] = {
    "bf16": "bf16",
    "fp16": "f16",
    "fp32": "f32",
    # gfx950 (CDNA4) exposes a native FP8 matrix instruction under the "f8"
    # datatype (16x16x128). The older "bf8_fnuz" name is not accepted by
    # ``string_to_datatype`` in current Origami builds and raised — silently
    # forcing the BF16 fallback on *every* arch. On archs without an FP8 MI
    # (e.g. gfx942) "f8" resolves to a 0x0x0 instruction, which the caller
    # detects and falls back to BF16 (÷2) as before.
    "fp8": "f8",
}

# ---------------------------------------------------------------------------
# Default candidate tile configurations (macro-tile M×N×K + occupancy).
# A wider search space yields better latency predictions at the cost of
# slightly longer selection time (still << 1 ms per GEMM).
# ---------------------------------------------------------------------------
_DEFAULT_TILE_SIZES: list[tuple[int, int, int]] = [
    (64, 64, 32),
    (64, 64, 64),
    (64, 128, 32),
    (64, 128, 64),
    (128, 64, 32),
    (128, 64, 64),
    (128, 128, 32),
    (128, 128, 64),
    (128, 256, 32),
    (128, 256, 64),
    (256, 128, 32),
    (256, 128, 64),
    (256, 256, 32),
    (256, 256, 64),
]
_DEFAULT_OCCUPANCIES: list[int] = [1, 2, 4]

# Widest ``block_K`` in the static list above. When a matrix instruction is
# wider than this in the K dimension, none of the static macro-tiles can fully
# feed it and Origami predicts *no* compute speedup (the MI runs half-empty).
_MAX_STATIC_TILE_K = 64


def _candidate_tile_sizes(mi_k: int) -> list[tuple[int, int, int]]:
    """Macro-tile candidates, widened so at least one tile can feed the MI.

    Origami only ranks the tiles it is given. If every candidate's ``block_K``
    is smaller than the matrix instruction's K dimension, the instruction is
    under-fed and the selected config shows no throughput gain — this is why
    FP8 on gfx950 (MI = 16x16x128) landed at ~BF16 while FP8 on gfx942
    (MI = 16x16x32, fed fine by a K=64 tile) showed the expected speedup.

    We therefore append macro-tiles with ``block_K`` set to a multiple of the
    instruction's K whenever ``mi_k`` exceeds the widest static tile. Smaller
    instructions (all BF16/FP16 MIs, and gfx942 FP8) keep the exact static list
    so their tuned predictions are unchanged.
    """
    if not mi_k or mi_k <= _MAX_STATIC_TILE_K:
        return list(_DEFAULT_TILE_SIZES)

    mn_shapes = sorted({(m, n) for (m, n, _) in _DEFAULT_TILE_SIZES})
    extra = [(m, n, k) for (m, n) in mn_shapes for k in (mi_k, mi_k * 2)]
    return list(_DEFAULT_TILE_SIZES) + extra


class OrigamiGEMMBackend(GEMMSimulationBackend):
    """
    GEMM simulation backend using Origami (open-source).

    Hardware is obtained in one of two ways (in priority order):

    1. **From the local GPU** – ``origami.get_hardware_for_device(device_idx)``
       is called when a ROCm-capable GPU is present.  The device index defaults
       to 0 and can be overridden via the ``INFERASIM_GPU_DEVICE`` env var.
    2. **From a known profile** – when no GPU is available *and* a
       ``--gpu-arch`` / ``INFERASIM_GPU_ARCH`` is provided, the backend falls back
       to ``origami.get_hardware_for_arch`` with hard-coded parameters for
       MI300X, MI355X, etc.
    """

    def __init__(
        self,
        gpu_arch: str | None = None,
        gpu_clock_mhz: int | None = None,
        n_cu_override: int | None = None,
    ):
        """
        Args:
            gpu_arch: Target GPU architecture string (e.g. "gfx942", "mi300x").
                      If *None*, auto-detected from the current GPU or the
                      ``INFERASIM_GPU_ARCH`` env var.
            gpu_clock_mhz: Override the compute clock frequency in MHz.
                      If *None*, uses the profile default or the
                      ``INFERASIM_GPU_CLOCK_MHZ`` env var.
            n_cu_override: Override the number of Compute Units used by
                      Origami's performance model.  Set to ``1`` for
                      per-tile / single-CU simulation (e.g. SDPA tile-level
                      modelling).  If *None*, the profile's default CU
                      count is used.
        """
        self._gpu_arch = gpu_arch or os.getenv("INFERASIM_GPU_ARCH", None)
        if self._gpu_arch is not None:
            self._gpu_arch = self._gpu_arch.lower().strip()

        # Clock override: CLI > env var > profile default
        self._clock_override_mhz: int | None = resolve_clock_mhz(gpu_clock_mhz)

        self._n_cu_override = n_cu_override

        # Lazily initialised origami objects – see ``_ensure_initialized``.
        self._hardware = None  # origami.hardware_t
        self._hardware_by_khz: dict[int, object] = {}  # profile hardware per compute clock
        # id(hardware_t) -> the arguments it was built from; profile hardware only.
        # Every such object is also held in ``_hardware`` / ``_hardware_by_khz``,
        # so an id cannot be reused while it is a key here.
        self._hardware_keys: dict[int, tuple] = {}
        self._configs = None  # list[origami.config_t]
        self._configs_key: tuple | None = None  # how ``_configs`` was built, or None
        self._clock_ghz: float | None = None
        self._initialized = False
        self._init_dtype: str | None = None  # tracks dtype used for config init
        self._fp8_origami_str: str | None = None  # resolved FP8 MI dtype str

    # ------------------------------------------------------------------
    # GEMMSimulationBackend interface
    # ------------------------------------------------------------------

    def name(self) -> str:
        return "origami"

    def is_available(self) -> bool:
        return _try_import_origami()

    @property
    def hbm_bandwidth_gbps(self) -> float | None:
        """Peak HBM bandwidth for the target architecture (GB/s).

        Resolved from the arch profile (``_KNOWN_PROFILES``) or the
        ``INFERASIM_GPU_ARCH`` env var.  Returns ``None`` only when no
        architecture could be determined.
        """
        arch = self._gpu_arch or os.getenv("INFERASIM_GPU_ARCH", "mi300x")
        arch = arch.lower().strip()
        profile = _KNOWN_PROFILES.get(arch)
        return profile.hbm_bandwidth_gbps if profile is not None else None

    @property
    def peak_tflops_bf16(self) -> float:
        """Peak dense BF16 matrix throughput (TFLOP/s) for the roofline cap.

        The BF16 peak, or CUs x FLOPs/CU/clock x the clock override,
        so the roofline cap never clamps the Origami tile time to another clock.
        """
        return dtype_peak_tflops(self._gpu_arch, "bf16", self._clock_override_mhz)

    def peak_multiple(self, sim_dtype: str) -> float:
        """Matrix throughput of ``sim_dtype`` relative to BF16 on this GPU."""
        return arch_peak_multiple(
            self._gpu_arch or os.getenv("INFERASIM_GPU_ARCH", "mi300x"), sim_dtype
        )

    def _roofline_ceiling_ms(
        self, m: int, n: int, k: int, batch: int, sim_dtype: str, native_fp8: bool
    ) -> float:
        """Efficiency-adjusted max(memory, compute) roofline for one (batched) GEMM.

        This is a physical *upper bound* on a well-tuned kernel's time: it can't
        take longer than streaming its operands at achievable HBM bandwidth, nor
        longer than issuing its FLOPs at achievable matrix throughput. Origami's
        tile model is accurate in the compute-bound (large-M) regime but has a
        known small-M over-prediction (a spurious ~1/M inflation for
        memory-bound decode GEMMs); capping at this ceiling removes that
        artifact while leaving compute-bound GEMMs untouched.
        """
        bw = self.hbm_bandwidth_gbps or _FALLBACK_HBM_BW_GBPS  # GB/s
        # Operand width and matrix throughput both follow the *actual* operand
        # precision. Narrower weights are not a tuning multiplier: they are
        # fewer bytes to stream and a wider matrix instruction, and at decode
        # (small M) the byte count is what sets the step. mxfp4 is block-scaled,
        # so it is 4 bits plus one E8M0 scale per 32 elements = 0.53125 B/el.
        in_bytes = _dtype_operand_bytes(sim_dtype, native_fp8)
        out_bytes = 2  # outputs kept at BF16 for accumulation fidelity
        peak_tflops = dtype_peak_tflops(
            self._gpu_arch, "fp8" if native_fp8 else sim_dtype, self._clock_override_mhz
        )

        mem_bytes = (float(m) * k + float(n) * k) * in_bytes + float(m) * n * out_bytes
        mem_bytes *= max(1, batch)
        t_mem_ms = mem_bytes / (bw * 1e9 * _ROOFLINE_MEM_EFF) * 1e3

        flops = 2.0 * m * n * k * max(1, batch)
        t_compute_ms = flops / (peak_tflops * 1e12 * _ROOFLINE_COMPUTE_EFF) * 1e3
        return max(t_mem_ms, t_compute_ms)

    def simulate_gemm(
        self,
        m: int,
        n: int,
        k: int,
        dtype: str = "bf16",
        trans_a: bool = False,
        trans_b: bool = False,
        batch: int = 1,
    ) -> SimulationResult:
        if not self.is_available():
            raise RuntimeError(
                "Origami is not installed.  Install with:\n"
                "  pip install git+https://github.com/ROCm/rocm-libraries.git"
                "#subdirectory=shared/origami/python"
            )

        # FP8 matrix-instruction strategy (see ``_resolve_fp8_mi``)
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # FP8 is always modelled with a *native* matrix instruction:
        #   * gfx950 / MI355X (CDNA4): native OCP FP8 MI = 16x16x128. Requires
        #     the K>=128 candidate tiles (``_candidate_tile_sizes``) to actually
        #     feed the instruction, otherwise it runs half-empty and shows no
        #     speedup.
        #   * gfx942 / MI300X (CDNA3): FP8 shares the INT8 MFMA unit (both
        #     16x16x32, 2x BF16, 1-byte operands). This Origami build doesn't
        #     surface an FP8 datatype for gfx942, so we use the INT8 MI as a
        #     physically-exact throughput proxy → native ~1.8x.
        # ``_ensure_initialized`` raises if an arch has neither, which does not
        # happen for any supported AMD GPU.
        sim_dtype = dtype
        self._ensure_initialized(dtype)
        hardware, clock_ghz = self._hardware_at(dtype)

        # For FP8 the resolved MI datatype may be a native FP8 type (f8/bf8) or
        # an INT8 proxy on archs that share the MFMA unit (see _resolve_fp8_mi).
        if sim_dtype == "fp8" and self._fp8_origami_str:
            origami_dtype_str = self._fp8_origami_str
        else:
            origami_dtype_str = _DTYPE_MAP.get(sim_dtype, "bf16")

        # Memo key: None whenever any argument of the Origami call is not fully
        # described by it (local-GPU hardware, configs that were never built,
        # sizes that are not plain ints), and the call is then made as before.
        select_key = None
        hardware_key = self._hardware_keys.get(id(hardware))
        if (
            _SELECT_CACHE_ENABLED
            and hardware_key is not None
            and self._configs_key is not None
            and type(m) is int
            and type(n) is int
            and type(k) is int
            and type(batch) is int
        ):
            select_key = (
                id(_origami),
                hardware_key,
                self._configs_key,
                m,
                n,
                k,
                batch,
                bool(trans_a),
                bool(trans_b),
                origami_dtype_str,
            )
        selected = _SELECT_CACHE.get(select_key) if select_key is not None else None

        if selected is None:
            selected = self._select_config(
                m, n, k, dtype, trans_a, trans_b, batch, origami_dtype_str, hardware
            )
            if select_key is not None:
                if len(_SELECT_CACHE) >= _SELECT_CACHE_MAX:
                    _SELECT_CACHE.clear()
                _SELECT_CACHE[select_key] = selected
        latency_cycles, best_tile, best_occupancy = selected

        time_ms = latency_cycles / (clock_ghz * 1e6)

        # Roofline sanity-cap: remove Origami's small-M (memory-bound decode)
        # over-prediction by capping at an efficiency-adjusted max(mem, compute)
        # roofline. Compute-bound (large-M / prefill) GEMMs sit below the
        # ceiling and are unaffected. dtype=="fp8" always earns the FP8 roofline
        # (2x throughput, 1-byte operands) regardless of the BF16 fallback.
        ceiling_ms = self._roofline_ceiling_ms(
            m, n, k, batch, sim_dtype, native_fp8=(dtype == "fp8")
        )
        if ceiling_ms > 0:
            time_ms = min(time_ms, ceiling_ms)

        # Compute achieved TFLOPS for metadata
        flops = 2.0 * m * n * k * batch
        time_s = time_ms / 1e3
        tflops = (flops / time_s / 1e12) if time_s > 0 else 0.0

        return SimulationResult(
            forward_time_ms=time_ms,
            tflops=tflops,
            metadata={
                "backend": "origami",
                "gpu_arch": self._gpu_arch,
                "latency_cycles": latency_cycles,
                "clock_ghz": clock_ghz,
                "dtype": dtype,
                "batch": batch,
                "best_tile": best_tile,
                "best_occupancy": best_occupancy,
            },
        )

    def _select_config(
        self,
        m: int,
        n: int,
        k: int,
        dtype: str,
        trans_a: bool,
        trans_b: bool,
        batch: int,
        origami_dtype_str: str,
        hardware,
    ) -> tuple[float, tuple[int, int, int], int]:
        """Ask Origami for the best tile: ``(latency cycles, tile, occupancy)``."""
        # ----- Build origami problem_t -----
        # NOTE: problem.batch models **batched** GEMM (all sub-problems share
        # the same M, N, K).  For MoE experts this is used as an approximation
        # of grouped GEMM under uniform token distribution.  Origami does not
        # currently expose a native grouped-GEMM model.
        problem = _origami.problem_t()
        problem.size = _origami.dim3_t(m, n, k)
        problem.batch = batch
        problem.a_transpose = _origami.transpose_t.T if trans_a else _origami.transpose_t.N
        problem.b_transpose = _origami.transpose_t.T if trans_b else _origami.transpose_t.N

        origami_dtype = _origami.string_to_datatype(origami_dtype_str)
        problem.a_dtype = origami_dtype
        problem.b_dtype = origami_dtype
        problem.c_dtype = origami_dtype
        problem.d_dtype = origami_dtype
        problem.mi_dtype = origami_dtype
        problem.a_mx_block_size = 0
        problem.b_mx_block_size = 0

        # ----- Select best config & predict latency (in clock cycles) -----
        # ``select_config`` takes a ``model_t`` selecting the GEMM (vs attention)
        # cost model as its 4th argument.
        try:
            result = _origami.select_config(problem, hardware, self._configs, _origami.model_t.gemm)
        except Exception as e:
            raise RuntimeError(
                f"Origami select_config failed for (M={m}, N={n}, K={k}, dtype={dtype}): {e}"
            ) from e

        return (
            result.latency,
            (result.config.mt.m, result.config.mt.n, result.config.mt.k),
            result.config.occupancy,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_fp8_mi(self):
        """Resolve the best FP8 matrix instruction for the target arch.

        Tries the native OCP FP8 datatypes first (``f8``/``bf8`` — gfx950/CDNA4
        expose a 16x16x128 MI). On archs whose FP8 shares the INT8 MFMA unit but
        which this Origami build does not surface under an FP8 datatype string
        (gfx942/CDNA3: FP8 and INT8 are both 16x16x32, 2x BF16, 1-byte operands),
        it falls back to the ``i8`` MI as a physically-exact throughput proxy.

        Returns ``(origami_dtype, origami_str, mi)`` for the first datatype that
        yields a non-zero MI, or ``None`` if the arch has no FP8/INT8 MI at all.
        """
        for cand in ("f8", "bf8", "i8"):
            try:
                dt = _origami.string_to_datatype(cand)
            except (ValueError, RuntimeError):
                continue
            mi = self._hardware.get_recommended_matrix_instruction(dt)
            if not (mi.m == 0 and mi.n == 0 and mi.k == 0):
                return dt, cand, mi
        return None

    def _ensure_initialized(self, dtype: str = "bf16") -> None:
        """Lazily initialise hardware and candidate configs.

        If called again with a *different* dtype the candidate config list is
        rebuilt (the matrix-instruction size changes between BF16 and FP8).
        """
        # Hardware only needs to be detected once.
        if self._hardware is None:
            self._hardware = self._get_hardware()
            self._clock_ghz = self._hardware.compute_clock_ghz

        # (Re-)build candidate configs when the dtype changes.
        if self._initialized and self._init_dtype == dtype:
            return

        if dtype == "fp8":
            resolved = self._resolve_fp8_mi()
            if resolved is None:
                raise RuntimeError(
                    "[inferasim:Origami] No FP8/INT8 matrix instruction available for "
                    f"arch '{self._gpu_arch}'. FP8 projection is unsupported on this "
                    "hardware/Origami build."
                )
            origami_dtype, self._fp8_origami_str, mi = resolved
        else:
            origami_str = _DTYPE_MAP.get(dtype, "bf16")
            try:
                origami_dtype = _origami.string_to_datatype(origami_str)
            except (ValueError, RuntimeError):
                return  # Origami doesn't know this dtype string
            mi = self._hardware.get_recommended_matrix_instruction(origami_dtype)
            if mi.m == 0 and mi.n == 0 and mi.k == 0:
                return

        configs: list = []
        tile_sizes = _candidate_tile_sizes(mi.k)
        for mt_m, mt_n, mt_k in tile_sizes:
            for occ in _DEFAULT_OCCUPANCIES:
                cfg = _origami.config_t()
                cfg.mt = _origami.dim3_t(mt_m, mt_n, mt_k)
                cfg.mi = mi
                cfg.occupancy = occ
                configs.append(cfg)
        self._configs = configs
        self._init_dtype = dtype
        # The configs are the tiles and occupancies above around one matrix
        # instruction, which is the hardware's recommendation for one datatype.
        mi_hardware_key = self._hardware_keys.get(id(self._hardware))
        mi_dtype_str = self._fp8_origami_str if dtype == "fp8" else origami_str
        self._configs_key = (
            None
            if mi_hardware_key is None
            else (mi_hardware_key, mi_dtype_str, tuple(tile_sizes), tuple(_DEFAULT_OCCUPANCIES))
        )

        is_rank_0 = int(os.getenv("RANK", "0")) == 0
        if is_rank_0:
            print(
                f"[inferasim:Origami] Initialised: "
                f"N_CU={self._hardware.N_CU}, "
                f"NUM_XCD={self._hardware.NUM_XCD}, "
                f"clock={self._clock_ghz} GHz, "
                f"MI={mi.m}x{mi.n}x{mi.k}, "
                f"dtype={dtype}, "
                f"{len(configs)} candidate configs"
            )

        self._initialized = True

    def _hardware_at(self, dtype: str):
        """``(hardware, clock GHz)`` for a ``dtype`` GEMM: the profile at that dtype's clock, or the detected device."""
        if self._gpu_arch not in _KNOWN_PROFILES:
            return self._hardware, self._clock_ghz
        khz = round(dtype_clock_mhz(self._gpu_arch, dtype, self._clock_override_mhz) * 1000)
        if khz not in self._hardware_by_khz:
            self._hardware_by_khz[khz] = self._profile_hardware(khz)
        return self._hardware_by_khz[khz], khz / 1e6

    def _profile_hardware(self, clock_khz: int):
        profile = _KNOWN_PROFILES[self._gpu_arch]
        n_cu = self._n_cu_override if self._n_cu_override is not None else profile.n_cu
        hw = _origami.get_hardware_for_arch(
            getattr(_origami.architecture_t, profile.arch_enum_name),
            n_cu,
            profile.lds_capacity,
            profile.rf_capacity,
            profile.l2_capacity,
            clock_khz,
        )
        # Exactly the arguments above: what makes this hardware_t what it is.
        self._hardware_keys[id(hw)] = (
            profile.arch_enum_name,
            n_cu,
            profile.lds_capacity,
            profile.rf_capacity,
            profile.l2_capacity,
            clock_khz,
        )
        return hw

    def _get_hardware(self):
        """
        Obtain an ``origami.hardware_t`` instance.

        Priority:
        1. If ``--gpu-arch`` was explicitly provided AND we have a known
           profile for it, use the profile.  This ensures consistent
           results regardless of the local GPU (important for simulation
           mode targeting a *different* GPU, e.g. simulating MI325X on
           MI300X).
        2. Otherwise, try the local GPU.
        3. Fall back to the arch profile if no GPU is available.
        """
        is_rank_0 = int(os.getenv("RANK", "0")) == 0

        # 1. If an explicit arch was requested AND we have a profile, use it.
        if self._gpu_arch is not None and self._gpu_arch in _KNOWN_PROFILES:
            clock_khz = round(
                dtype_clock_mhz(self._gpu_arch, "bf16", self._clock_override_mhz) * 1000
            )
            hw = self._profile_hardware(clock_khz)
            if is_rank_0:
                override_tag = ""
                if self._clock_override_mhz is not None:
                    override_tag = " (overridden via --gpu-clock-mhz, all dtypes)"
                else:
                    override_tag = " (BF16; per-dtype defaults)"
                n_cu = hw.N_CU
                cu_tag = f" (n_cu_override={n_cu})" if self._n_cu_override is not None else ""
                print(
                    f"[inferasim:Origami] Using hardware profile for "
                    f"'{self._gpu_arch}': N_CU={n_cu}, "
                    f"clock={clock_khz / 1e6:.3f} GHz{override_tag}{cu_tag}"
                )
            return hw

        # 2. Try local GPU
        device_idx = int(os.getenv("INFERASIM_GPU_DEVICE", "0"))
        try:
            hw = _origami.get_hardware_for_device(device_idx)
            if is_rank_0:
                print(
                    f"[inferasim:Origami] Hardware detected from device {device_idx}: "
                    f"N_CU={hw.N_CU}, NUM_XCD={hw.NUM_XCD}, "
                    f"clock={hw.compute_clock_ghz} GHz"
                )
            return hw
        except Exception:
            pass  # No GPU – try arch-based profile

        # 3. Fall back to known profile
        if self._gpu_arch is None:
            raise RuntimeError(
                "Origami could not detect a GPU and no --gpu-arch / "
                "INFERASIM_GPU_ARCH was specified.  Either run on a machine with "
                "a ROCm GPU or provide a target architecture "
                "(e.g. --gpu-arch mi300x)."
            )

        profile = _KNOWN_PROFILES.get(self._gpu_arch)
        if profile is None:
            supported = ", ".join(sorted(_KNOWN_PROFILES.keys()))
            raise RuntimeError(
                f"Unknown GPU architecture '{self._gpu_arch}' for origami. "
                f"Supported architectures: {supported}"
            )

        clock_khz = profile.compute_clock_khz
        if self._clock_override_mhz is not None:
            clock_khz = self._clock_override_mhz * 1000
        n_cu = self._n_cu_override if self._n_cu_override is not None else profile.n_cu
        arch_enum = getattr(_origami.architecture_t, profile.arch_enum_name)
        hw = _origami.get_hardware_for_arch(
            arch_enum,
            n_cu,
            profile.lds_capacity,
            profile.rf_capacity,
            profile.l2_capacity,
            clock_khz,
        )
        if is_rank_0:
            override_tag = ""
            if self._clock_override_mhz is not None:
                override_tag = " (overridden via --gpu-clock-mhz)"
            cu_tag = f" (n_cu_override={n_cu})" if self._n_cu_override is not None else ""
            print(
                f"[inferasim:Origami] Using known hardware profile for "
                f"'{self._gpu_arch}': N_CU={n_cu}, "
                f"clock={clock_khz / 1e6:.1f} GHz{override_tag}{cu_tag}"
            )
        return hw


# ---------------------------
# Optional native acceleration
# ---------------------------
#
# ``OrigamiGEMMBackend.simulate_gemm`` above is the reference. A projection
# asks for the same GEMM shapes thousands of times, and every repeat is pure
# bookkeeping: find the hardware already built, find the tile already
# selected, convert cycles to milliseconds, apply the roofline cap. When the
# Rust extension is available (see ``infera.projection.native``) that repeat
# is answered by it, reading this module's tables and the backend's state as
# they are at the time of the call. Anything else -- the first call for a
# datatype, a shape Origami has not been asked about, unusual argument types, a
# subclass, a helper someone replaced -- it declines, and the method above runs.


def _install_native():
    from infera.projection import native as _native

    ext = _native.load()
    if ext is None or os.name != "posix" or not hasattr(ext, "OrigamiFast"):
        return
    reference = OrigamiGEMMBackend.simulate_gemm
    try:
        kernel = ext.OrigamiFast(globals(), OrigamiGEMMBackend)
    except Exception:  # noqa: BLE001 - an environment it does not recognise: stay in Python
        return
    fast = kernel.gemm
    # After the Python method has run, the kernel notes the candidate configs
    # the backend now holds for this dtype. A projection's profilers share one
    # backend and alternate between dtypes, and going back to one it has held
    # before is then a matter of putting those configs back.
    remember = getattr(kernel, "remember", None)

    def simulate_gemm(
        self,
        m: int,
        n: int,
        k: int,
        dtype: str = "bf16",
        trans_a: bool = False,
        trans_b: bool = False,
        batch: int = 1,
    ) -> SimulationResult:
        out = fast(self, m, n, k, dtype, trans_a, trans_b, batch)
        if out is None:
            out = reference(self, m, n, k, dtype, trans_a, trans_b, batch)
            if remember is not None:
                remember(self, dtype)
        return out

    simulate_gemm.__qualname__ = reference.__qualname__
    simulate_gemm.__doc__ = reference.__doc__
    simulate_gemm.__wrapped__ = reference
    simulate_gemm.native_kernel = kernel
    OrigamiGEMMBackend.simulate_gemm = simulate_gemm


_install_native()

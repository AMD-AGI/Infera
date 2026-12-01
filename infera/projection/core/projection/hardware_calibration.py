###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Measured hardware inputs for a projection: compute clock and HBM bandwidth of the target GPUs.

A benchmark on the target GPUs measures two things the simulation otherwise takes from the architecture profile:

* the **compute clock** the GPUs hold under a matrix load (large GEMMs timed and the kernel model inverted, or
  the live clock sampled while they run), and
* the **memory bandwidth** memory-bound kernels sustain (a streaming test, or hardware counters of the bytes the
  kernels moved), expressed as the peak-equivalent the profilers scale their fractions against.

``--hw-calibration FILE`` reads such a result (the calibration payload, or a benchmark file that carries it under
``_hardware_calibration``) and simulates at the measured clock and bandwidth.  The clocks of the individual GPUs
feed ``power.fleet`` (``from_calibration: true``), which prices their spread under a power cap.
"""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass, field
from typing import Any

PAYLOAD_KEY = "_hardware_calibration"
CLOCK_ENV = "INFERASIM_GPU_CLOCK_MHZ"
HBM_BANDWIDTH_ENV = "INFERASIM_HBM_BANDWIDTH_GBPS"

TAG = "[inferasim:HW Calibration]"


@dataclass
class CalibrationInputs:
    """What a projection takes from a hardware calibration."""

    # Median over the measured GPUs: the fleet model prices the others against it.
    clock_mhz: float | None = None
    # Slowest GPU: every GPU of a replica waits on it.
    hbm_bandwidth_gbps: float | None = None
    gpus: int = 0
    clock_range_mhz: tuple[float, float] | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        parts = [f"{self.gpus} GPU(s)"]
        if self.clock_mhz:
            spread = ""
            if self.clock_range_mhz and self.gpus > 1:
                lo, hi = self.clock_range_mhz
                spread = (
                    f" (slowest {lo / self.clock_mhz:.3f}x, fastest {hi / self.clock_mhz:.3f}x)"
                )
            parts.append(f"compute clock {self.clock_mhz:.0f} MHz{spread}")
        if self.hbm_bandwidth_gbps:
            parts.append(f"HBM bandwidth {self.hbm_bandwidth_gbps:.0f} GB/s peak-equivalent")
        return ", ".join(parts)


def load_hardware_calibration(path: str) -> dict[str, Any]:
    """The calibration payload in ``path``: the file itself, or its ``_hardware_calibration`` entry."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, dict) and isinstance(doc.get(PAYLOAD_KEY), dict):
        doc = doc[PAYLOAD_KEY]
    if not isinstance(doc, dict) or not ({"compute", "memory", "per_rank"} & set(doc)):
        raise ValueError(
            f"{path} holds no hardware calibration (no compute, memory or per_rank entry)"
        )
    return doc


def _rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One record per measured GPU: the per-rank summaries, else the payload's own measurement."""
    rows = [r for r in payload.get("per_rank") or [] if isinstance(r, dict) and "error" not in r]
    if rows or "error" in payload:
        return rows
    compute, memory = payload.get("compute") or {}, payload.get("memory") or {}
    return [
        {
            "rank": 0,
            "effective_clock_mhz": compute.get("effective_clock_mhz"),
            "observed_sclk_median_mhz": (compute.get("observed_sclk") or {}).get("median_mhz"),
            "model_hbm_bandwidth_gbps": memory.get("model_hbm_bandwidth_gbps"),
        }
    ]


def calibration_inputs(payload: dict[str, Any]) -> CalibrationInputs:
    """Clock and bandwidth to simulate with, from a calibration payload."""
    rows = _rows(payload)
    # The clock the kernel model reproduces the measured GEMM times at; the live clock only if that is missing.
    clocks: list[float] = []
    for key in ("effective_clock_mhz", "observed_sclk_median_mhz"):
        clocks = [float(r[key]) for r in rows if r.get(key)]
        if clocks:
            break
    bws = [float(r["model_hbm_bandwidth_gbps"]) for r in rows if r.get("model_hbm_bandwidth_gbps")]
    return CalibrationInputs(
        clock_mhz=statistics.median(clocks) if clocks else None,
        hbm_bandwidth_gbps=min(bws) if bws else None,
        gpus=len(rows),
        clock_range_mhz=(min(clocks), max(clocks)) if clocks else None,
        payload=payload,
    )


def apply_hardware_calibration(args) -> CalibrationInputs | None:
    """Apply ``--hw-calibration`` / ``--hbm-bandwidth-gbps`` to this run.

    An explicit ``--gpu-clock-mhz`` or ``--hbm-bandwidth-gbps`` (or their environment variables) wins over the
    calibration file.  The bandwidth reaches the simulation backends through ``INFERASIM_HBM_BANDWIDTH_GBPS``,
    the way the clock does through ``INFERASIM_GPU_CLOCK_MHZ``.
    """
    explicit_bw = getattr(args, "hbm_bandwidth_gbps", None)
    if explicit_bw:
        if float(explicit_bw) <= 0:
            raise ValueError("--hbm-bandwidth-gbps must be positive")
        os.environ[HBM_BANDWIDTH_ENV] = f"{float(explicit_bw):g}"
    path = getattr(args, "hw_calibration", None)
    if not path:
        return None
    inputs = calibration_inputs(load_hardware_calibration(path))
    print(f"{TAG} {path}: {inputs.describe()}")
    if inputs.clock_mhz and not (getattr(args, "gpu_clock_mhz", None) or os.getenv(CLOCK_ENV)):
        args.gpu_clock_mhz = int(round(inputs.clock_mhz))
        print(f"{TAG} simulating at {args.gpu_clock_mhz} MHz")
    if inputs.hbm_bandwidth_gbps and not os.getenv(HBM_BANDWIDTH_ENV):
        os.environ[HBM_BANDWIDTH_ENV] = f"{inputs.hbm_bandwidth_gbps:g}"
        print(f"{TAG} simulating with {inputs.hbm_bandwidth_gbps:.0f} GB/s HBM bandwidth")
    return inputs

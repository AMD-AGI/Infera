###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""A serving stack's measured kernel efficiency, applied to the kernel report.

The kernel report (:mod:`kernel_shapes`) times every kernel as an efficient
implementation of it would run: Origami, the SDPA simulator, a roofline. A real
engine runs some kernels far from that (a top-k over a few experts at 1000x its
roofline) and runs kernels no model lists (a pad's fill, layout copies). One
profile of the stack, matched against a replay of the same deployment, gives
both, and they carry to the stack's other deployments::

    {"schema": "inferasim.kernel_calibration", "version": 1,
     "source": {"model": "...", "engine": "sglang", "image_digest": "..."},
     "factors": [
       {"op": "moe_topk", "factor": 1320.0},
       {"op": "attn_decode", "kind": "attention", "factor": 1.4}
     ],
     "extras": [
       {"op": "engine_fill", "share": 0.36, "kernels": ["FillFunctor ..."]}
     ],
     "steps": {"decode_gap_us": 180.0, "mixed_gap_us": 900.0}}

A factor is measured over estimated time; it matches report rows as a kernel
speedup does (:class:`kernel_speedups.Entry`: ``op``, optionally ``pool``,
``kind``, ``dtype``, ``dims`` and ``ranges``, the most specific match winning)
and multiplies their time. An optional ``min_us`` is the measured time of one
call where the kernel is bound by its launch, not its bytes (a norm over a few
decode rows): a call costs at least that, so a profile of small steps does not
multiply the cost of a prefill's large ones by the launch-bound ratio. An extra is a kernel the engine adds: it is charged
``share`` of the time of the kernels its pool's steps launch, and is listed as
its own row.

This changes the report and how much a step speeds up under kernel speedups
(its share of the step). Without ``steps`` the DES step time stays the
projector's, which its own benchmark calibration sets. With ``steps`` the DES
charges every step the calibrated time of the kernels it launches, the engine
kernels, and the profile's measured gap per step (the step's wall time less its
kernels' time; ``decode_gap_us`` for decode-only steps, ``mixed_gap_us`` for
steps that carry a prefill), optionally per pool under ``pools``. An optional
``prefill_scale`` multiplies what a step's prefill adds to its kernels' time
(the step's kernels less those of its decode rows alone), for a profile that
holds no prefill of the served size.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, field

from .kernel_speedups import Entry

SCHEMA = "inferasim.kernel_calibration"

_ACTIVE: Calibration | None = None


@dataclass
class Extra:
    op: str
    share: float
    pool: str | None = None
    kernels: list = field(default_factory=list)


@dataclass
class Calibration:
    factors: list[Entry]
    extras: list[Extra]
    source: dict = field(default_factory=dict)
    steps: dict | None = None
    mins: list[float] = field(default_factory=list)

    @property
    def prices_steps(self) -> bool:
        return self.steps is not None

    def step_gap_us(self, pool: str, kind: str) -> float:
        """The measured gap one ``kind`` ("decode" or "mixed") step adds on ``pool``."""
        if not self.steps:
            return 0.0
        pools = self.steps.get("pools") or {}
        s = pools.get(pool) or pools.get(pool.split("/", 1)[0]) or self.steps
        return float(s.get(f"{kind}_gap_us", 0.0) or 0.0)

    def prefill_scale(self, pool: str) -> float:
        """What a prefill's kernels cost on ``pool`` over what the factors price them at (1.0 unset).

        The factors come from the steps a profile holds, and a profile of a
        served hour is decode steps of a few rows: Kimi K3's, applied to a
        16,384-token prefill, price an 88k-token cold prompt at 7.8 s where
        the server's bench took 4.5 s. This is the bench's correction.
        """
        if not self.steps:
            return 1.0
        pools = self.steps.get("pools") or {}
        s = pools.get(pool) or pools.get(pool.split("/", 1)[0]) or self.steps
        return float(s.get("prefill_scale", 1.0) or 1.0)

    @classmethod
    def load(cls, path: str) -> Calibration:
        with open(path) as fh:
            return cls.parse(json.load(fh))

    @classmethod
    def parse(cls, raw: dict) -> Calibration:
        if raw.get("schema") != SCHEMA:
            raise ValueError(f"not a kernel calibration file: schema {raw.get('schema')!r}")
        factors, mins = [], []
        for f in raw.get("factors") or []:
            v = float(f["factor"])
            if not math.isfinite(v) or v <= 0:
                raise ValueError(
                    f"kernel calibration factor for {f.get('op')} must be positive: {v}"
                )
            lo = float(f.get("min_us") or 0.0)
            if not math.isfinite(lo) or lo < 0:
                raise ValueError(f"kernel calibration min_us for {f.get('op')} must be >= 0: {lo}")
            mins.append(lo)
            factors.append(
                Entry(
                    op=str(f["op"]),
                    pool=f.get("pool"),
                    kind=f.get("kind"),
                    dtype=f.get("dtype"),
                    dims=dict(f.get("dims") or {}),
                    ranges={k: (v[0], v[1]) for k, v in (f.get("ranges") or {}).items()},
                    speedup=v,
                )
            )
        extras = []
        for e in raw.get("extras") or []:
            share = float(e["share"])
            if not math.isfinite(share) or share < 0:
                raise ValueError(
                    f"kernel calibration share for {e.get('op')} must be >= 0: {share}"
                )
            extras.append(Extra(str(e["op"]), share, e.get("pool"), list(e.get("kernels") or [])))
        steps = raw.get("steps")
        if steps is not None:
            for s in [steps, *(steps.get("pools") or {}).values()]:
                for kind in ("decode", "mixed"):
                    v = float(s.get(f"{kind}_gap_us", 0.0) or 0.0)
                    if not math.isfinite(v) or v < 0:
                        raise ValueError(f"kernel calibration {kind}_gap_us must be >= 0: {v}")
                v = float(s.get("prefill_scale", 1.0) or 1.0)
                if not math.isfinite(v) or v <= 0:
                    raise ValueError(f"kernel calibration prefill_scale must be positive: {v}")
            steps = dict(steps)
        return cls(factors, extras, dict(raw.get("source") or {}), steps, mins)

    def _match(self, row: dict) -> int | None:
        best, rank = None, -1
        for i, e in enumerate(self.factors):
            if e.matches(row) and e.specificity >= rank:
                best, rank = i, e.specificity
        return best

    def factor(self, row: dict) -> float | None:
        i = self._match(row)
        return None if i is None else self.factors[i].speedup

    def min_us(self, row: dict) -> float:
        """The least one call of ``row`` costs (``min_us`` of its factor; 0 without one)."""
        i = self._match(row)
        return self.mins[i] if i is not None and i < len(self.mins) else 0.0

    def launch_us(self) -> float:
        """The cheapest launch the profile measured on this stack: the smallest ``min_us``
        of any factor (0 without one). No call of a kernel of its own is cheaper."""
        seen = [m for m in self.mins if m > 0.0]
        return min(seen) if seen else 0.0

    def extras_for(self, pool: str) -> list[Extra]:
        base = pool.split("/", 1)[0]
        return [e for e in self.extras if e.pool in (None, pool, base) and e.share > 0]


def active() -> Calibration | None:
    return _ACTIVE


@contextlib.contextmanager
def pricing(calibration: Calibration | None) -> Iterator[Calibration | None]:
    """Charge every DES step inside this block its calibrated kernels, when the calibration has ``steps``."""
    global _ACTIVE
    prev, _ACTIVE = (
        _ACTIVE,
        calibration if calibration is not None and calibration.prices_steps else None,
    )
    try:
        yield _ACTIVE
    finally:
        _ACTIVE = prev

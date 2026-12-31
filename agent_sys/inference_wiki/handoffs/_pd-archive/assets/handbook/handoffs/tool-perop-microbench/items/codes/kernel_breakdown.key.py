# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Modified for the Infera Knowledge release: selected excerpts and publication projection.
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# EXCERPT (verbatim) of aklr/benchmarks/models/kernel_breakdown.py @ 33689332
# (byte-identical in AMD-AGI/AKLR @ 9a296161): how per-row Kineto kernel time is calibrated to the
# row's CUDA-graph time and how the top-5 optimisation targets are picked.
# Omitted: Kineto trace parsing (summarize, launch_api, python_api), profile_call
# (one warm-up + one annotated eager replay with with_stack=True), child_ranges,
# HotKernel, and Ranking.section (markdown). Not runnable alone.

from collections import Counter, defaultdict
from collections.abc import Collection
from typing import NamedTuple

# Substrings of a kernel name or of any enclosing frame that mark a cross-rank collective.
COLLECTIVE_MARKS = (
    "all_reduce",
    "allreduce",
    "cross_device_reduce",
    "all_gather",
    "allgather",
    "reduce_scatter",
    "all_to_all",
    "alltoall",
    "nccl",
    "rccl",
    "quickreduce",
    "qr_all_reduce",
    "msccl",
    "epdispatch",
    "epcombine",
    "dp_gather",
)
TRUSTED_COLLECTIVE_SHARE = 0.30
TIE_GAP = 0.10
TOP_TARGETS = 5
TOP_SHOWN = 10


class TimedRow(NamedTuple):
    """One timed leaf row's Kineto kernels, split into collective and compute ms."""

    graph_ms: float
    kernels: dict  # {(kernel, api): (ms, calls, frames)}
    collective: dict  # {(kernel, api): bool}
    collective_ms: float
    compute_ms: float

    @classmethod
    def of(cls, graph_ms: float, kernels: dict) -> "TimedRow":
        collective = {
            key: any(mark in " ".join((key[0], *frames)).lower() for mark in COLLECTIVE_MARKS)
            for key, (_, _, frames) in kernels.items()
        }
        collective_ms = sum(v[0] for key, v in kernels.items() if collective[key])
        compute_ms = sum(v[0] for v in kernels.values()) - collective_ms
        return cls(graph_ms, kernels, collective, collective_ms, compute_ms)

    @property
    def heavy(self) -> bool:
        total = self.collective_ms + self.compute_ms
        return self.collective_ms > TRUSTED_COLLECTIVE_SHARE * total

    @property
    def factor(self) -> float:
        if not self.compute_ms:
            return 1.0
        return max(self.graph_ms - self.collective_ms, 0.0) / self.compute_ms


class Ranking(NamedTuple):
    """Kernel groups of one step, hottest first, calibrated to the timed leaf rows."""

    kernels: list  # list[HotKernel]
    factors: tuple[float, float]  # (lo, hi) over the trusted rows
    clamped: int  # heavy rows clamped into [lo, hi]

    @classmethod
    def of(
        cls, kernels_by_row: dict, leaves: dict[str, float], routed: Collection[str]
    ) -> "Ranking":
        rows = [
            TimedRow.of(leaves[name], kernels)
            for name, kernels in kernels_by_row.items()
            if name in leaves
        ]
        rows = [row for row in rows if row.collective_ms + row.compute_ms > 0]
        trusted = [row.factor for row in rows if not row.heavy]
        lo, hi = (min(trusted), max(trusted)) if trusted else (1.0, 1.0)
        by_last = defaultdict(list)
        for api in routed:
            by_last[api.rpartition(".")[2]].append(api)
        ms_of, calls_of, kineto = Counter(), Counter(), Counter()
        symbols = defaultdict(Counter)
        for row in rows:
            factor = min(max(row.factor, lo), hi) if row.heavy else row.factor
            residual = max(row.graph_ms - factor * row.compute_ms, 0.0)
            for (kernel, api), (ms, calls, frames) in row.kernels.items():
                collective = row.collective[kernel, api]
                if not collective:
                    calibrated = factor * ms
                elif row.collective_ms:
                    calibrated = residual * ms / row.collective_ms
                else:
                    calibrated = 0.0
                hit = None
                # innermost first: exact routed name, else unique last component
                for frame in frames:
                    name = frame.rsplit(":", 1)[0]
                    same = [name] if name in routed else by_last.get(name.rpartition(".")[2], [])
                    if len(same) == 1:
                        hit = same[0]
                        break
                group = (
                    hit or (api if frames else f"unavailable:{kernel}"),
                    collective,
                )
                ms_of[group] += calibrated
                calls_of[group] += calls
                kineto[group] += ms
                symbols[group][kernel] += calibrated
        # (HotKernel assembly and sorting omitted in this excerpt; sorted by calibrated ms, descending.)
        ...

    def targets(self, n: int = TOP_TARGETS) -> list:
        """The first `n` non-collective groups, extended by the tie chain crossing rank `n`."""
        picked = [k for k in self.kernels if not k.collective]
        end = min(n, len(picked))
        while (
            0 < end < len(picked)
            and picked[end - 1].share - picked[end].share < TIE_GAP * picked[end - 1].share
        ):
            end += 1
        return picked[:end]

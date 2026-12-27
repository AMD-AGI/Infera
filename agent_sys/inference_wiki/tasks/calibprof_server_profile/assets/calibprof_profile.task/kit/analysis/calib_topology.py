# SPDX-License-Identifier: Apache-2.0
"""Read the physical scheduler topology supported by the calibrated collector."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple


class CaptureTopology(NamedTuple):
    tp_size: int
    dp_size: int

    @property
    def worker_count(self) -> int:
        return self.tp_size * self.dp_size


def parallel_size(args: dict, names: tuple[str, ...]) -> int:
    values = set()
    for name in names:
        if name not in args:
            continue
        value = args[name]
        if isinstance(value, str) and value.isascii() and value.isdecimal():
            value = int(value)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        values.add(value)
    if len(values) > 1:
        raise ValueError(f"conflicting sizes for {names[0]} aliases")
    return next(iter(values), 1)


def read_topology(config: dict) -> CaptureTopology:
    if not isinstance(config, dict) or not isinstance(config.get("args", {}), dict):
        raise ValueError("server config must contain an args object")
    args = config.get("args", {})
    tp_size = parallel_size(args, ("tensor-parallel-size", "tp-size", "tp_size", "tp"))
    dp_size = parallel_size(args, ("data-parallel-size", "dp-size", "dp_size", "dp"))
    pp_size = parallel_size(args, ("pipeline-parallel-size", "pp-size", "pp_size", "pp"))
    if pp_size != 1:
        raise ValueError("pipeline parallelism above PP=1 needs pipe-rank identities")

    dpa_flags = {
        str(args[name]).lower()
        for name in ("enable-dp-attention", "enable_dp_attention")
        if name in args
    }
    if dpa_flags - {"true", "false", "1", "0"}:
        raise ValueError("enable-dp-attention must be a boolean")
    dpa_enabled = dpa_flags & {"true", "1"}
    if dpa_enabled and dpa_flags & {"false", "0"}:
        raise ValueError("conflicting enable-dp-attention aliases")
    if dp_size != 1 and dpa_enabled:
        raise ValueError("shared-TP DP attention needs explicit scheduler topology evidence")

    # A separate attention-DP axis (attn-dp-size) partitions attention inside
    # the physical TP group. It does not multiply the scheduler population.
    return CaptureTopology(tp_size, dp_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="recorded serving configuration")
    args = parser.parse_args()
    try:
        topology = read_topology(json.loads(args.config.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"Calibrated capture expects {topology.worker_count} scheduler processes "
        f"(TP={topology.tp_size}, independent DP={topology.dp_size}, PP=1)."
    )


if __name__ == "__main__":
    main()

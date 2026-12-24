#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cross-check the load-shape rank population against its verified baseline."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from check_stage_evidence import check_load_topology, read  # noqa: E402


def main():
    ids = read(Path("inputs.json"))
    materials = read(Path("materials.json"))
    try:
        roots = [Path(materials[identifier]) for identifier in ids]
        baseline = next(root for root in roots if "headline" in read(root / "items/text.json"))
        load = next(
            root for root in roots if "attention_dp_ranks" in read(root / "items/text.json")
        )
        check_load_topology(baseline, load)
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
        StopIteration,
    ) as error:
        passed, reason = False, str(error)
    else:
        passed, reason = True, "rank population agrees with verified baseline placement"
    Path("verdict.json").write_text(json.dumps({identifier: passed for identifier in ids}) + "\n")
    Path("validator_report.txt").write_text(reason + "\n")


if __name__ == "__main__":
    main()

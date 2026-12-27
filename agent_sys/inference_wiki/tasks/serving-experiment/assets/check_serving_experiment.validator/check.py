# SPDX-License-Identifier: Apache-2.0
"""Check the single-experiment evidence recording contract."""

import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_fields(record, *keys):
    for key in keys:
        value = record[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must contain text")


def text_list(record, key, *, nonempty=False):
    values = record[key]
    if not isinstance(values, list) or (nonempty and not values):
        raise ValueError(f"{key} must be a list with the required entries")
    for value in values:
        text_fields({key: value}, key)


def one_of(record, key, choices):
    if record[key] not in choices:
        raise ValueError(f"{key} must be one of {choices}")


def optional_boolean(record, key):
    if record[key] is not None and type(record[key]) is not bool:
        raise ValueError(f"{key} must be a boolean or null")


def finite_number(record, key, *, positive=False):
    value = record[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be finite and nonnegative")
    if positive and value == 0:
        raise ValueError(f"{key} must be positive")


def check_record(record):
    text_fields(record, "run_id")
    one_of(record, "status", {"measured", "failed", "invalid"})
    deployment = record["deployment"]
    text_fields(
        deployment,
        "model",
        "engine_revision",
        "image_digest",
        "hardware",
        "layout",
        "launch_recipe",
    )
    if type(deployment["accelerators"]) is not int or deployment["accelerators"] <= 0:
        raise ValueError("accelerators must count all allocated serving accelerators")
    text_fields(record["workload"], "identity", "load", "window_policy")
    text_fields(record["objective"], "metric", "unit")
    one_of(record["objective"], "direction", {"increase", "decrease"})
    control = record["control"]
    one_of(control, "kind", {"baseline", "matched", "operating-point", "unmatched"})
    if control["kind"] != "baseline":
        text_fields(control, "run_id", "conditions")
        if control["run_id"] == record["run_id"]:
            raise ValueError("the control must identify a separate run")
    text_fields(record["change"], "description", "effective_evidence")
    smoke = record["smoke"]
    if "max_tokens" in smoke and (type(smoke["max_tokens"]) is not int or smoke["max_tokens"] <= 0):
        raise ValueError("smoke.max_tokens must be a positive integer")
    if smoke.get("chat_template_kwargs") is not None and not isinstance(
        smoke["chat_template_kwargs"], dict
    ):
        raise ValueError("smoke.chat_template_kwargs must be an object or null")
    for key in ("completion", "needle"):
        optional_boolean(smoke, key)
    if smoke["completion"] is None or smoke["needle"] is None:
        text_fields(smoke, "reason")
    measurement = record["measurement"]
    one_of(measurement, "acceptance", {"native", "simulated", "not-applicable", "unknown"})
    if type(measurement["profiler_off"]) is not bool:
        raise ValueError("profiler_off must be boolean")
    if record["status"] == "measured":
        finite_number(measurement, "duration_seconds", positive=True)
        finite_number(measurement, "score")
        optional_boolean(measurement, "goodput_passed")
        text_fields(measurement, "goodput_evidence")
        if smoke["completion"] is not True or smoke["needle"] is not True:
            raise ValueError("a measured scoring arm must record passing smoke")
    else:
        text_fields(record, "reason")
    text_list(record, "evidence", nonempty=True)
    text_list(record, "limitations")


def main():
    materials = read_json(Path("materials.json"))
    verdict = {}
    for handoff_id in read_json(Path("inputs.json")):
        try:
            content = Path(materials[handoff_id])
            check_record(read_json(content / "items" / "text.json"))
        except (KeyError, OSError, TypeError, ValueError, OverflowError) as error:
            print(f"{handoff_id}: {error}")
            verdict[handoff_id] = False
        else:
            verdict[handoff_id] = True
    Path("verdict.json").write_text(json.dumps(verdict) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

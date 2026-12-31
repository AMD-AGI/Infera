#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Attribute device timeline spans once within explicitly selected trace windows."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


def trace_events(path):
    """Read a Chrome trace event array incrementally, including gzip exports."""
    opener = gzip.open if path.suffix == ".gz" else open
    decoder = json.JSONDecoder()
    with opener(path, "rt", encoding="utf-8") as stream:
        buffer = stream.read(65536)
        if buffer.lstrip().startswith("["):
            buffer = buffer.lstrip()[1:]
        else:
            while not (match := re.search(r'"traceEvents"\s*:\s*\[', buffer)):
                part = stream.read(65536)
                if not part:
                    raise ValueError("missing traceEvents array")
                buffer = buffer[-128:] + part
            buffer = buffer[match.end() :]

        first = True
        while True:
            buffer = buffer.lstrip()
            while not buffer:
                part = stream.read(65536)
                if not part:
                    raise ValueError("incomplete trace event array")
                buffer = part.lstrip()
            if buffer.startswith("]"):
                return
            if not first:
                if not buffer.startswith(","):
                    raise ValueError("missing trace event delimiter")
                buffer = buffer[1:].lstrip()
            while True:
                try:
                    event, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError:
                    part = stream.read(65536)
                    if not part:
                        raise ValueError("incomplete or invalid trace event array") from None
                    buffer += part
                buffer = buffer.lstrip()
            buffer = buffer[end:]
            first = False
            yield event


@dataclass(frozen=True)
class Span:
    start: float
    end: float
    stream: str
    category: str
    communication: bool


def event_field(event, field):
    value = event
    for key in field.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def trace_number(value):
    """Keep JSON integers exact: float64 rounds epoch-nanosecond timestamps to 256 ns."""
    return value if type(value) is int else float(value)


def in_window(start, end, window):
    """A span overlaps the window; a zero-duration event lies in [start, end)."""
    if start == end:
        return window["start"] <= start < window["end"]
    return start < window["end"] and end > window["start"]


def read_spans(path, config):
    rules = [
        (
            rule["category"],
            re.compile(rule["pattern"], re.IGNORECASE),
            rule.get("communication", False),
        )
        for rule in config["rules"]
    ]
    event_categories = set(config["device_categories"])
    device_ids = {str(value) for value in config["device_pids"]}
    spans = []
    coverage = Counter()
    for event in trace_events(path):
        if (
            not isinstance(event, dict)
            or event.get("ph") != "X"
            or event.get("cat") not in event_categories
        ):
            continue
        if str(event.get("pid")) not in device_ids:
            coverage["other_device_events"] += 1
            continue
        try:
            start = trace_number(event["ts"])
            duration = trace_number(event["dur"])
        except (KeyError, TypeError, ValueError):
            coverage["invalid_device_events"] += 1
            continue
        if (
            any(type(value) is not int and not math.isfinite(value) for value in (start, duration))
            or duration < 0
        ):
            coverage["invalid_device_events"] += 1
            continue
        if not any(in_window(start, start + duration, window) for window in config["windows"]):
            coverage["outside_window"] += 1
            continue
        if not duration:
            # It occupies no device time; count it apart from events outside the windows.
            coverage["zero_duration_in_window"] += 1
            continue
        stream = event_field(event, config["stream_field"])
        if stream is None:
            coverage["unknown_stream"] += 1
        category, communication = "unclassified", False
        for name, pattern, is_communication in rules:
            if pattern.search(str(event.get("name", ""))):
                category, communication = name, is_communication
                break
        spans.append(
            Span(
                start,
                start + duration,
                str(stream) if stream is not None else "unknown",
                category,
                communication,
            )
        )
        coverage["selected_device_events"] += 1
    return spans, coverage


def attribute(spans, start, end, main_streams, priorities):
    changes = defaultdict(list)
    changes[start] = []
    changes[end] = []
    summed = Counter()
    for span in spans:
        left, right = max(start, span.start), min(end, span.end)
        if right <= left:
            continue
        key = (span.stream, span.category, span.communication)
        changes[left].append((key, 1))
        changes[right].append((key, -1))
        summed[span.category] += right - left
    active = Counter()
    allocated = Counter()
    category_union = Counter()
    communication_exposed = 0.0
    busy = 0.0
    unknown_stream_busy = 0.0
    previous = start
    for timestamp, events in sorted(changes.items()):
        duration = timestamp - previous
        if active:
            busy += duration
            for category in {key[1] for key in active}:
                category_union[category] += duration
            if any(key[0] == "unknown" for key in active):
                unknown_stream_busy += duration
            if all(key[2] for key in active):
                communication_exposed += duration
            # Prioritize the explicitly selected main stream. Within the same
            # precedence, use the declared category order for reproducibility.
            _, category, _ = min(
                active,
                key=lambda key: (
                    key[0] not in main_streams,
                    key[2],
                    priorities.get(key[1], len(priorities)),
                    key[0],
                    key[1],
                ),
            )
            allocated[category] += duration
        else:
            allocated["idle"] += duration
        for key, delta in events:
            active[key] += delta
            if active[key] == 0:
                del active[key]
        previous = timestamp
    return {
        "device_union_busy": busy,
        "device_union_idle": end - start - busy,
        "communication_only_elapsed": communication_exposed,
        "unknown_stream_elapsed": unknown_stream_busy,
        "summed_device_spans": dict(sorted(summed.items())),
        "category_union_spans": dict(sorted(category_union.items())),
        "exclusive_attribution": dict(sorted(allocated.items())),
        "duration_closure_residual": sum(allocated.values()) - (end - start),
    }


def analyze(path: Path, config: dict) -> dict:
    windows = config["windows"]
    if (
        not isinstance(windows, list)
        or not windows
        or not isinstance(config["device_pids"], list)
        or len(config["device_pids"]) != 1
        or not isinstance(config["device_categories"], list)
        or not config["device_categories"]
        or not isinstance(config["main_streams"], list)
        or not config["main_streams"]
        or not isinstance(config["stream_field"], str)
        or not config["stream_field"]
    ):
        raise ValueError("declare device, stream, event categories and trace windows explicitly")
    if config["timestamp_unit"] not in {"ns", "us", "ms"}:
        raise ValueError("timestamp_unit must match the actual trace format")
    for rule in config["rules"]:
        if not isinstance(rule, dict) or type(rule.get("communication", False)) is not bool:
            raise ValueError("each rule requires a boolean communication flag when provided")
        if not isinstance(rule["category"], str) or rule["category"] in {
            "",
            "idle",
            "unclassified",
        }:
            raise ValueError("use a nonempty category other than idle or unclassified")
    identifiers = set()
    for window in windows:
        if not window["id"] or window["id"] in identifiers:
            raise ValueError("trace windows need unique identifiers")
        identifiers.add(window["id"])
        start, end = window["start"], window["end"]
        if (
            any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in (start, end)
            )
            or end <= start
        ):
            raise ValueError("each trace window requires a finite positive interval")
    spans, coverage = read_spans(path, config)
    if not spans:
        raise ValueError("no selected device spans in the declared trace windows")
    priorities = {}
    for rule in config["rules"]:
        priorities.setdefault(rule["category"], len(priorities))
    observations = []
    for window in windows:
        observations.append(
            {
                "signal": "profile.device_span_attribution",
                "method": "sweep elementary device intervals; main stream and category precedence as declared",
                "unit": config["timestamp_unit"],
                "window": window,
                **attribute(
                    spans,
                    window["start"],
                    window["end"],
                    {str(value) for value in config["main_streams"]},
                    priorities,
                ),
            }
        )
    return {
        "schema_version": 1,
        "task": "kernel_profiling",
        "boundary": {
            "scope": config["scope"],
            "device_pids": config["device_pids"],
            "trace_windows": windows,
            "timestamp_unit": config["timestamp_unit"],
            "stream_field": config["stream_field"],
            "main_streams": config["main_streams"],
        },
        "sources": [str(path)],
        "coverage": dict(coverage),
        "observations": observations,
        "limitations": [
            "A selected trace window may be a warmup capture, a graph step, or a steady serving interval. Its recorded boundary determines the supported claim.",
            "Device events are attributed once for elapsed accounting. Summed kernel spans and per-category unions can overlap; the exclusive attribution closes to window length.",
            "Communication-only elapsed time measures observed intervals with no selected noncommunication span. True dependency-critical exposure requires aligned host/device and synchronization evidence.",
            "Stream fields may represent logical streams or hardware queues. Missing kernel events, profiler overhead, graph interception and capture-phase changes constrain the attribution.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        report = analyze(args.trace, json.loads(args.config.read_text()))
    except (OSError, ValueError, KeyError, TypeError, re.error, EOFError) as error:
        parser.error(str(error))
    report["sources"].append(str(args.config))
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Extract of the profiling module's top-ops ranking logic (in-process GLM-5.2 decode bench,
commit 23f472d2, bench/profiling module, methods _write_top_ops and _row). Logic kept verbatim
in substance; file output and the surrounding class removed so it can be reused standalone.

Why it exists: torch.profiler key_averages() reports record_function spans (SGLang's
`step[TARGET_VERIFY bs=32]`, `draft`, `draft_extend`) as DeviceType.CUDA rows whose device time
OVERLAPS the kernels beneath them. Sorting all rows by self device time put
`step[TARGET_VERIFY bs=32]` (838.93 ms in a 10-iteration window) at rank 1. FunctionEvent
(not FunctionEventAvg) carries is_user_annotation; use it to split rows into
user_annotation / device_kernel / cpu_side and rank device_kernel rows only.

Usage (inside the process that owns the profiler, after prof.stop()):
    tables = rank_rows(prof, top_n=10)
    tables["top_by_self_device_time_device_kernels_only"]   # the ranking to report
"""


def classify_row(event, annotations):
    def value(*names):
        for name in names:
            found = getattr(event, name, None)
            if found is not None:
                return float(found)
        return 0.0

    device_type = str(getattr(event, "device_type", ""))
    key = str(event.key)
    # A user_annotation row reports the device time of everything inside the range: it
    # overlaps the kernels beneath it and must never be summed with them.
    if key in annotations:
        row_kind = "user_annotation"
    elif device_type.endswith("CUDA"):
        row_kind = "device_kernel"
    else:
        row_kind = "cpu_side"
    return {
        "key": key,
        "count": int(event.count),
        "row_kind": row_kind,
        "device_type": device_type,
        "self_device_time_us": value("self_device_time_total", "self_cuda_time_total"),
        "device_time_us": value("device_time_total", "cuda_time_total"),
        "self_cpu_time_us": value("self_cpu_time_total"),
        "cpu_time_us": value("cpu_time_total"),
        "input_shapes": getattr(event, "input_shapes", None) or None,
    }


def rank_rows(prof, top_n=10):
    annotations = {
        str(event.key) for event in prof.events() if getattr(event, "is_user_annotation", False)
    }
    rows = [classify_row(event, annotations) for event in prof.key_averages()]
    kernels = [row for row in rows if row["row_kind"] == "device_kernel"]
    return {
        "num_distinct_ops": len(rows),
        "num_distinct_device_kernels": len(kernels),
        "self_device_time_us_total_device_kernels_only": sum(
            row["self_device_time_us"] for row in kernels
        ),
        "top_by_self_device_time_device_kernels_only": sorted(
            kernels, key=lambda r: r["self_device_time_us"], reverse=True
        )[:top_n],
        "annotations": sorted(
            (row for row in rows if row["row_kind"] == "user_annotation"),
            key=lambda r: r["self_device_time_us"],
            reverse=True,
        ),
        "how_to_read": "rank GPU cost with top_by_self_device_time_device_kernels_only; "
        "annotation rows overlap the kernels beneath them.",
    }

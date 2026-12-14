#!/usr/bin/env python3
"""Build the optimization-path inventory from the linked GLM-5.2 source tables."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from evidence_tags import HANDBOOK_DIR, applicability_tags

GUIDE = Path(__file__).resolve().parents[1]
HISTORICAL = HANDBOOK_DIR / "handoffs/glm52-case-study/items/references"
LEVER_SOURCE = HISTORICAL / "levers-catalog.md"
CASE_SOURCE = HISTORICAL / "case-glm52.md"
CATALOG = GUIDE / "graph/paths.json"
INDEX = GUIDE / "graph/paths/attempts.md"
STATUS = re.compile(r"\b(kept|rejected|neutral|void|open|fixed|info)\b")
REFERENCE = re.compile(r"`(handoff|node):([a-z0-9_-]+)`")
HEADING = re.compile(r"^#{2,3} (\d+(?:\.\d+|[a-z])?)(?:\.|\s|$)")
EVIDENCE = {"E": "experiment", "S": "second-hand", "O": "external", "C": "code", "I": "inference"}


@dataclass(frozen=True)
class Topic:
    id: str
    title: str
    stages: tuple[str, ...]
    bottlenecks: tuple[str, ...]
    discriminate: str
    trial: str
    readout: str


# Each rubric is an experiment-design synthesis. Measurements and verdicts come from the source.
TOPICS = {
    "0b": Topic(
        "concurrency",
        "Concurrency and workload",
        ("p", "d"),
        ("capacity", "load-balance"),
        "Separate a real capacity cliff from a slower request mix and selection of short surviving requests.",
        "Bracket the warm operating point by changing one lane count. Hold traffic, ISL and measurement windows fixed.",
        "Compare completed turns/s, input and output tok/s/chip, TTFT/TPOT tails, dropped requests and P/D queue growth. Re-bracket after a stack change.",
    ),
    "1": Topic(
        "deployment",
        "Deployment placement and P:D shape",
        ("p", "d", "kv"),
        ("capacity", "load-balance", "kv-transfer"),
        "Identify whether a straggler leg, the KV path or a wider shard layout limits the stack. Check device and NIC NUMA placement.",
        "Compare one placement, parallelism or allocation shape at comparable load per leg, then sweep the new stack. Keep node-pair and bundle effects explicit.",
        "Report service rate separately per leg and normalize throughput by every allocated P and D GPU. Compare KV p50/p90 and waiting time before assigning the gain.",
    ),
    "2": Topic(
        "router",
        "Router affinity and load balancing",
        ("router", "p", "d"),
        ("load-balance", "capacity"),
        "Compare cache locality with queued token/KV load by rank. Equal request counts can hide a hot rank and a stale cache directory can hide reuse.",
        "Inspect actual pick changes and worker cache notices in a short matched trace. Toggle one routing affinity, score or control in live traffic only after confirming activation.",
        "Track picks, prefix hit/miss, D prealloc wait, failed requests and which ranks have free KV. Separate a legitimate dispatch improvement from a fast-failing rank absorbing picks.",
    ),
    "3.1": Topic(
        "prefill-parallelism",
        "Prefill pipeline parallelism",
        ("p", "d"),
        ("load-balance", "communication", "capacity"),
        "Look for P-rank imbalance, stage bubbles and queue growth at the same offered workload. Distinguish topology from overlap or MTP settings.",
        "Sweep both P configurations using a fixed D stack. For a PP knob record per-stage progress, last-chunk ordering and the actual flag setting.",
        "Read P queue p90, batch/s, GPU idle gaps and D starvation. One isolated toggle supports attribution. Use long-needle checks for ordinary iterations and strict repeated evaluation at milestones.",
    ),
    "3.2": Topic(
        "prefill-scheduling",
        "Prefill scheduling and chunk size",
        ("p",),
        ("load-balance", "cpu", "capacity"),
        "Separate queue delay caused by long cold input from forward service time, and separate PP from DPA chunk semantics.",
        "Change one policy or chunk size at comparable C. Include a long cold input in the short interaction check to detect starvation that a warm average hides.",
        "Read PP stage cadence, P queue p90, TTFT by ISL band, cache reuse and long-request timeouts. A shorter step with a slower queue warrants re-bracketing.",
    ),
    "3.3": Topic(
        "prefill-device-kv",
        "Prefill device KV and reusable prefix capacity",
        ("p", "kv"),
        ("capacity", "load-balance"),
        "Check cache evictions, warm prefix hit rate and usable post-graph KV rather than nominal device memory. Identify the P-bound operating point.",
        "Change one cache budget or reclaim behavior under equal warm-cache and request-mix conditions. Use non-faithful capacity probes only to identify a resource limit.",
        "Compare tokens available, reuse and reload cost, P queue and TTFT. A capacity gain alone has no established throughput or model-quality benefit.",
    ),
    "3.4": Topic(
        "expert-offload",
        "OffloaderV2 and expert-weight residency",
        ("p",),
        ("capacity", "communication", "kernel"),
        "Estimate the KV capacity freed by lower resident MoE weight memory and the cost of onload. Check the preshuffled-kernel and allocation path.",
        "Hold device KV demand and topology steady while toggling the offloaded group schedule. Inspect host/device traffic, cache size and P service time.",
        "Report peak memory, total device KV, copy time, cache hit and served throughput. Re-evaluate per-topology trade-offs before applying a finding from another P layout.",
    ),
    "3.5": Topic(
        "hierarchical-cache",
        "Prefill HiCache and host KV tiers",
        ("p", "d", "kv"),
        ("capacity", "cpu", "kv-transfer"),
        "Distinguish insufficient retained prefixes from a write fence, lookup miss or host-copy pressure. A machine can have room in DRAM while a PP stage still stalls in eviction.",
        "Sweep one host-tier budget, I/O policy, write mode or synchronization behavior under the same warm state. Track actual hits and eviction before trying a larger tier.",
        "Compare hit by tier, tokens evicted, write/read wait and P TTFT. Verify durable prefix reuse and the operational DRAM budget for the retained setup.",
    ),
    "4": Topic(
        "kv-transfer",
        "Mooncake transport and KV preparation",
        ("p", "d", "kv"),
        ("kv-transfer", "communication", "cpu"),
        "Break D waiting into upstream production, send-queue delay, metadata packing, posting and completion. Compare actual link utilization with time spent waiting.",
        "Match roles, rails and KV layout. Inspect a short trace first, then isolate the implicated CPU pack, stream fence, queue shard or transport setting.",
        "Measure pack/send/complete p50/p90, timeouts, error rates and matched TTFT. Confirm a change in the timed phase before crediting total throughput.",
    ),
    "5.1": Topic(
        "decode-layout",
        "Decode DPA, DCP, TP and EP layout",
        ("d", "kv"),
        ("capacity", "load-balance", "communication"),
        "Compare per-rank KV ownership and resident bytes with the critical step and producer-side transfer fragmentation.",
        "Keep P topology, concurrency, acceptance policy and rank placement stable. Compare one D layout at equal work and probe D separately if needed.",
        "Track usable D KV tokens, uneven rank pressure, prealloc wait, collectives, step time and P/D-normalized throughput. Slow D and high KV use can have different causes.",
    ),
    "5.2": Topic(
        "decode-collectives",
        "Decode collectives and rank coordination",
        ("d",),
        ("communication", "load-balance", "kernel"),
        "Separate communication critical-path cost from hidden overlap, graph padding and work imbalance. Verify which backend and fused path actually dispatch.",
        "Toggle one collective/backend or synchronization behavior with fixed rank mapping and capture sizes. Use a representative short stage profile.",
        "Compare step cadence, collective share, per-rank work and reserved memory. Track the marker during ordinary iteration and evaluate the exact promoted configuration at release gates.",
    ),
    "5.3": Topic(
        "decode-graphs",
        "Decode batch admission and CUDA graph shapes",
        ("d",),
        ("capacity", "kernel", "cpu"),
        "Compare requests running, padded capture batch, graph/eager mode and free memory after capture rather than relying on a single batch-size limit.",
        "Hold acceptance, memory fraction and other capture settings steady. Toggle one max-running or shape setting and sample near the live concurrency frontier.",
        "Record graph dispatch mix, physical/effective batch, step time, VRAM and admissions. An out-of-resources point supplies a capacity bound rather than a throughput sample.",
    ),
    "5.4": Topic(
        "decode-admission",
        "Decode admission and KV allocation policy",
        ("p", "d", "kv"),
        ("capacity", "load-balance"),
        "Distinguish D KV scarcity from rank skew or allocations arriving before the corresponding P work.",
        "Toggle one permit, inflight cap or prefill-completion policy while leaving routing, tier behavior and KV allocation limit fixed.",
        "Report D prealloc and runnable waiting separately by rank, plus failures and long requests. Revisit the direction if another leg becomes the bottleneck.",
    ),
    "5.5": Topic(
        "decode-frontend",
        "Decode frontend and host CPU",
        ("d",),
        ("cpu", "load-balance"),
        "Check active CPU, queue waiting and GPU step cadence to distinguish tokenizer, detokenizer, streaming or poll-loop pressure from a decode kernel bottleneck.",
        "Hold client mix and output cadence fixed. Change only worker count, output interval or poll policy and identify the affected CPU component.",
        "Compare CPU saturation, TTFT/TPOT, interactivity and actual pipeline feed rate. Re-test an apparent throughput improvement if the stream schedule changed the workload.",
    ),
    "6": Topic(
        "mtp",
        "Speculative decoding and draft precision",
        ("p", "d", "kv"),
        ("kernel", "capacity", "communication"),
        "Attribute draft, verify, extend and fallback time individually. Check the P-to-D draft KV contract and record acceptance mode and graph memory.",
        "Toggle one depth or draft-path setting under a stated acceptance policy. Use a short native needle check during iteration.",
        "Track accepted tokens per step, wall-clock step time and P/D KV shape. Retain simulated results as timing evidence and qualify staged and final artifacts in native acceptance.",
    ),
    "7": Topic(
        "kernels",
        "GEMM retune, attention kernels and KernelForge",
        ("p", "d"),
        ("kernel", "communication"),
        "Check actual graph dispatch, target shape coverage, elapsed-time share and fallback before attributing total improvement to a microbenchmark.",
        "Replay matched operator cases and a holdout, then isolate the integrated engine setting. Compare unprofiled end-to-end runs under the same load.",
        "Relate validated operator speedup to active time share and shaped coverage. Retain launches with neutral or negative serving impact as evidence about the activation or integration.",
    ),
    "8": Topic(
        "memory-budget",
        "GPU memory, KV budget and scratch",
        ("p", "d"),
        ("capacity", "communication"),
        "Separate reserved, allocated and device-free memory after graph capture. Identify which KV, communication, weights or scratch allocation owns the bytes.",
        "Alter one memory fraction, reclaim behavior, communicator allocation or precision setting. Take per-rank free-memory snapshots at the same graph and load state.",
        "Check new KV tokens, stability, prealloc wait and served score together. Report a tested envelope instead of treating any observed amount of free memory as a universal threshold.",
    ),
}

CONTEXT = {
    "0": ("headlines", ("intervention", "delta", "where", "transferability", "evidence", "detail")),
    "9": ("quality-hazards", ("intervention", "throughput", "quality_evidence", "reference")),
    "10": ("enablers", ("fix", "unblocked", "evidence", "transferability", "reference")),
    "11": ("measurement-confounds", ("setting", "score_effect", "evidence", "reference")),
    "12": ("follow-up", ("hypothesis", "reason", "reference")),
}

CASE_FIELDS = ("phase", "intervention", "result", "reference_arm", "status", "reference")


def table_rows(text: str, widths: dict[str, int]):
    """Yield data rows under numbered headings, retaining their exact file positions."""
    section = ""
    in_table = False
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("#"):
            match = HEADING.match(line)
            section = match[1] if match else ""
            in_table = False
        if section not in widths:
            continue
        if not (line.startswith("|") and line.endswith("|")):
            in_table = False
            continue
        cells = [cell.strip() for cell in line[1:-1].split("|")]
        if all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            in_table = True
            continue
        if in_table:
            if len(cells) != widths[section]:
                raise ValueError(f"Unexpected table width in section {section}, line {number}")
            yield section, number, cells


def evidence_refs(text: str) -> list[dict]:
    return [
        {"kind": kind, "id": identifier}
        for kind, identifier in dict.fromkeys(REFERENCE.findall(text))
    ]


def labels(
    topic: Topic,
    applies: str,
    result: str,
    transferability: str,
    verdicts: list[str],
    classes: list[str],
) -> list[str]:
    tags = [
        "kind:path",
        "main_propose:analysis",
        "model:glm-5-2",
        "workload:agentic",
        f"topic:{topic.id}",
        *(f"stage:{stage}" for stage in topic.stages),
        *(f"bottleneck:{kind}" for kind in topic.bottlenecks),
        *(f"status:{status}" for status in verdicts),
        *(f"evidence:{evidence}" for evidence in classes),
    ]
    # A borrowed recipe can inspire an SGLang trial. Use the external engine
    # only when the result is explicitly external and no local trial was run.
    if (
        "external" in classes
        and "experiment" not in classes
        and re.search(r"\bATOM\b", f"{applies} {result}")
        and re.search(r"not run|not reproduced|other engine", result, re.IGNORECASE)
    ):
        tags.append("engine:atom")
    elif "external" in classes and "experiment" not in classes and "GB300" in f"{applies} {result}":
        tags.append("hardware:gb300")
    else:
        tags.extend(("engine:sglang", "hardware:mi355x"))
    if len(verdicts) > 1:
        tags.append("status:mixed")
    if re.search(r"\baggregated\b|\bnon-PD\b", applies, re.IGNORECASE):
        tags.extend(("scope:aggregated", "layout:aggregated"))
    else:
        tags.append("scope:di")
    tags.extend(applicability_tags(transferability))
    return sorted(set(tags))


def source_limits(status: str, result: str, risk: str) -> list[str]:
    source = " ".join((status, result, risk))
    tests = {
        "bundled-effects": r"\bbundle\b|\bbundled\b|\b[2-9] variables\b|changes at once",
        "confounded-comparison": r"\bconfound|node differed|not a same-deployment|uncontrolled",
        "within-noise-or-edge": r"\bnoise\b|within spread|inside spread|edge of the",
        "unmeasured-or-unreproduced": r"not run|never run|not measured|not reproduced|no perf run",
        "activation-uncertain": r"no-op|activation not logged|not activat",
        "timing-or-probe-only": r"simulated acceptance|synthetic|non-faithful|capacity probe|not deployable",
    }
    return [name for name, pattern in tests.items() if re.search(pattern, source, re.IGNORECASE)]


def make_catalog(lever_text: str, case_text: str) -> dict:
    widths = {section: 7 for section in TOPICS}
    widths.update({section: len(fields) for section, (_, fields) in CONTEXT.items()})
    counts: Counter[str] = Counter()
    paths = []
    context: dict[str, list[dict]] = {group: [] for group, _ in CONTEXT.values()}
    for section, line, cells in table_rows(lever_text, widths):
        if section in CONTEXT:
            group, fields = CONTEXT[section]
            context[group].append({"source_line": line, **dict(zip(fields, cells, strict=True))})
            continue
        topic = TOPICS[section]
        intervention, applies, result, status_evidence, transferability, risk, references = cells
        _status, separator, evidence = status_evidence.partition(" · ")
        if not separator:
            raise ValueError(f"Missing evidence separator at line {line}")
        verdicts = list(dict.fromkeys(STATUS.findall(_status.lower())))
        # One source row retains the second A/B verdict after its first evidence marker.
        verdicts.extend(
            value
            for value in re.findall(r"/ (kept|rejected|neutral|void|open|fixed|info) ·", evidence)
            if value not in verdicts
        )
        if not verdicts:
            raise ValueError(f"Missing source verdict at line {line}")
        codes = list(dict.fromkeys(re.findall(r"(?<![A-Za-z])([ESCIO])(?![A-Za-z])", evidence)))
        classes = [EVIDENCE[code] for code in codes]
        if not classes:
            raise ValueError(f"Missing source evidence class at line {line}")
        counts[section] += 1
        paths.append(
            {
                "id": f"{topic.id}-{counts[section]:02d}",
                "topic": topic.id,
                "intervention": intervention,
                "applies_when": applies,
                "reported_result": result,
                "source_status_and_evidence": status_evidence,
                "statuses": verdicts,
                "evidence_classes": classes,
                "transferability": transferability,
                "reported_risk": risk,
                "comparison_flags": source_limits(status_evidence, result, risk),
                "references": evidence_refs(references),
                "reference_text": references,
                "source_line": line,
                "tags": labels(
                    topic, f"{intervention} {applies}", result, transferability, verdicts, classes
                ),
            }
        )
    if missing := set(TOPICS) - set(counts):
        raise ValueError(f"Missing primary sections: {sorted(missing)}")
    if empty := [item["id"] for item in paths if not item["references"]]:
        raise ValueError(f"Paths missing source evidence: {empty}")

    ledger = []
    for _, line, cells in table_rows(case_text, {"5": len(CASE_FIELDS)}):
        row = dict(zip(CASE_FIELDS, cells, strict=True))
        if not row["phase"].isdigit():
            continue
        ledger.append({"source_line": line, **row})

    for group, rows in context.items():
        if not rows:
            raise ValueError(f"Missing source appendix {group}")
    if not ledger:
        raise ValueError("Missing the case rejection ledger")
    return {
        "schema_version": 1,
        "lever_source": LEVER_SOURCE.as_posix(),
        "case_source": CASE_SOURCE.as_posix(),
        "topics": [asdict(topic) for topic in TOPICS.values()],
        "paths": paths,
        "context": context,
        "case_ledger": ledger,
    }


def verdict_counts(paths: list[dict]) -> Counter[str]:
    """Count each primary row once, with a single mixed category for multiple verdicts."""
    return Counter(path["statuses"][0] if len(path["statuses"]) == 1 else "mixed" for path in paths)


def markdown(catalog: dict) -> str:
    paths = catalog["paths"]
    counts = Counter(row["topic"] for row in paths)
    verdicts = verdict_counts(paths)
    lines = [
        "# Optimization path inventory",
        "",
        "**Tags** `scope:di` `goal:max-tput` `kind:index` `model:glm-5-2` `method:source-review`",
        "",
        f"The {len(paths)} primary entries cover every variant row in sections 0b–8 of the",
        f"[original GLM-5.2 lever catalog](../../{catalog['lever_source']}).",
        "A row can contain several comparisons, several knobs in a bundle, or an untested proposal.",
        "Separate variants for the same setting stay visible when they were tried under different regimes.",
        "Each entry retains applicability, the measured or proposed result with its units, exact historical",
        "verdicts and evidence classes, risk, source-row location, and graph evidence.",
        "",
        "Read the category's diagnostic signal and first experiment before selecting a variant.",
        "The linked graph node or handoff provides original controls and deployment context.",
        "Most historical GLM-5.2 throughput observations used simulated acceptance. The original",
        "metric, scope, reported risk and experiment boundary still apply.",
        "",
        "Run these commands from the Infera checkout.",
        "",
        "```bash",
        "python3 agent_sys/inference_wiki/tools/paths.py list --tag stage:kv --status rejected",
        "python3 agent_sys/inference_wiki/tools/paths.py list 'write_back' --topic hierarchical-cache",
        "python3 agent_sys/inference_wiki/tools/paths.py show kv-transfer-01",
        "python3 agent_sys/inference_wiki/tools/paths.py stats",
        "```",
        "",
        "## Counts and scope",
        "",
        "| Topic | Variants |",
        "| --- | ---: |",
    ]
    lines.extend(
        f"| [{topic['title']}](#{topic['id']}) | {counts[topic['id']]} |"
        for topic in catalog["topics"]
    )
    lines.extend(
        (
            "",
            "**Primary verdicts**, counting each row once.",
            "",
            "| Normalized verdict | Entries |",
            "| --- | ---: |",
            *(f"| {name} | {number} |" for name, number in sorted(verdicts.items())),
            "",
            "A mixed source verdict is counted once above, and a query for any constituent status",
            "can find it. Filter `evidence:experiment`, `evidence:second-hand`, `evidence:external`,",
            "`evidence:code` or `evidence:inference` by exact tag. A qualified verdict or a second-hand",
            "result retains its complete source wording. Comparison flags match explicit language",
            "in the source and are a screening aid. Read the actual comparison before reusing a score.",
            "",
            "| Other source tables retained in the dataset | Rows | Counting rule |",
            "| --- | ---: | --- |",
            f"| Headline recap | {len(catalog['context']['headlines'])} | The source recaps selected levers. |",
            f"| Quality hazards | {len(catalog['context']['quality-hazards'])} | Overlapping conditions for promotion. |",
            f"| Enablers | {len(catalog['context']['enablers'])} | Startup, capacity or integration prerequisites. Their effects may overlap primary variants. |",
            f"| Measurement confounds | {len(catalog['context']['measurement-confounds'])} | Controls for interpreting a run. |",
            f"| Follow-up | {len(catalog['context']['follow-up'])} | Proposed or unresolved work. Several entries combine ideas. |",
            f"| [Case rejection ledger](../../{catalog['case_source']}#5-rejected--neutral-ledger--nodecase-rejected-ledger) | {len(catalog['case_ledger'])} | Separate case view. Its rejections and neutral results can repeat primary variants. |",
            "",
            "Use [paths.json](../paths.json) for the complete structured entries and ancillary data.",
            "The source snapshot fixes row order. Path IDs identify a row in that snapshot. Compare",
            "the referenced experiment directly before merging or deduplicating variants across regimes.",
        )
    )
    for topic in catalog["topics"]:
        identifier = topic["id"]
        lines.extend(
            (
                "",
                f'<a id="{identifier}"></a>',
                "",
                f"## {topic['title']}",
                "",
                f"**Discriminate.** {topic['discriminate']}",
                "",
                f"**First experiment.** {topic['trial']}",
                "",
                f"**Readout.** {topic['readout']}",
                "",
                "| Path ID | Source intervention | Source verdict and evidence | Evidence |",
                "| --- | --- | --- | --- |",
            )
        )
        for path in paths:
            if path["topic"] != identifier:
                continue
            ref = ", ".join(f"`{ref['id']}`" for ref in path["references"])
            lines.append(
                f"| `{path['id']}` | {path['intervention']} | "
                f"{path['source_status_and_evidence']} | {ref} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify the committed dataset and index"
    )
    parser.add_argument("--lever-source", type=Path, default=GUIDE / LEVER_SOURCE)
    parser.add_argument("--case-source", type=Path, default=GUIDE / CASE_SOURCE)
    args = parser.parse_args()
    catalog = make_catalog(
        args.lever_source.read_text(encoding="utf-8"),
        args.case_source.read_text(encoding="utf-8"),
    )
    outputs = (
        (CATALOG, json.dumps(catalog, indent=2, ensure_ascii=False) + "\n"),
        (INDEX, markdown(catalog)),
    )
    for path, expected in outputs:
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                parser.error(f"{path.relative_to(GUIDE)} differs from the generated output")
        else:
            path.write_text(expected, encoding="utf-8")
    print(
        f"{len(catalog['paths'])} path variants, {len(catalog['topics'])} topics, "
        f"{sum(map(len, catalog['context'].values()))} context rows, "
        f"{len(catalog['case_ledger'])} case-ledger rows"
    )


if __name__ == "__main__":
    main()

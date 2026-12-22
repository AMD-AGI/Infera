"""Native Wiki packages keep their actual contracts and evidence checks in CI."""

import ast
import copy
import csv
import gzip
import importlib.util
import inspect
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import pytest
import yaml

from handoff.content import CONTENT_TYPES, check_items, load
from handoff.readme import check as check_readme

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
FLOW = WIKI / "workflows/decode-kernel-optimization"
TEMPLATES = sorted(
    path for layer in ("tasks", "workflows") for path in (WIKI / layer).glob("*/main.yaml.in")
)
sys.path.insert(0, str(FLOW / "assets/lib"))
sys.path.insert(0, str(WIKI / "utils"))

from check_stage_evidence import (  # noqa: E402
    BRIEFS,
    FAMILY_RULES,
    check_load_topology,
    decode_attention_ranks,
    validate,
)
from export_package import export  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gate_args(step, validator):
    modules = yaml.safe_load((FLOW / f"steps/{step}.yaml.in").read_text())
    return next(m["args"] for m in modules if m["name"] == validator)


def completeness_problems(content, step, validator):
    checker = load_module("native_checker", WIKI / "utils/handoff_check.py")
    return checker.check(content, gate_args(step, validator))[0]


def assert_completeness(content, step, validator):
    assert not completeness_problems(content, step, validator)


# Collect the original specialist test cases under agent_sys's configured testpaths.
for suite in (WIKI / "tasks/calibprof_server_profile/tests", FLOW / "tests"):
    for file in suite.glob("test_*.py"):
        module = load_module("wiki_" + file.stem, file)
        for name, member in vars(module).items():
            if getattr(member, "__module__", None) != module.__name__:
                continue
            if (inspect.isclass(member) and issubclass(member, unittest.TestCase)) or (
                inspect.isfunction(member) and name.startswith("test_")
            ):
                globals()[f"test_{file.stem}_{name}"] = member


def native_examples():
    for template in TEMPLATES:
        task = template.parent
        examples = task / "assets/examples"
        if not examples.is_dir():
            continue
        kinds = []
        for path in (task / "steps").glob("*.yaml.in"):
            kinds.extend(
                module
                for module in yaml.safe_load(path.read_text())
                if module["module"] == "handoff"
            )
        for kind in kinds:
            for fixture in sorted(examples.iterdir()):
                if task.parent.name == "workflows":
                    fixture = fixture / kind["name"]
                if (fixture / "README.md").is_file():
                    yield kind, fixture


@pytest.mark.parametrize(
    "kind,fixture",
    list(native_examples()),
    ids=lambda value: value["name"] if isinstance(value, dict) else value.name,
)
def test_task_examples_satisfy_native_content_contract(kind, fixture):
    ctype = CONTENT_TYPES[kind["content_type"]]
    check_readme(fixture, ctype.readme_sections)
    check_items(load(fixture), ctype, kind.get("items_schema") or {})


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.parent.name)
def test_native_package_loads_and_brief_matches_steps(tmp_path, template):
    package = export(template.parent.name, tmp_path / "package")
    astk = WIKI.parent / "tools/skill/lib/astk.py"
    steps = sorted((package / "steps").glob("*.yaml"))
    variables = {
        key
        for path in [*package.glob("*.yaml"), *steps]
        for key in re.findall(r"\$\{(\w+)\}", path.read_text())
    }
    flags = [item for key in sorted(variables) for item in ("--var", f"{key}=/placeholder")]
    for command in (["show", package, *flags], ["inspect", package, "--allow-unset-vars"]):
        result = subprocess.run([sys.executable, astk, *command], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr

    brief = (package / "assets/main.task/readme.md").read_text()
    header = "| task | agent | inputs | outputs | goal |"
    if header in brief:
        leaves = {
            module["name"]: module["task"]
            for path in steps
            for module in yaml.safe_load(path.read_text())
            if module["module"] == "task"
        }
        rows = brief.partition(header)[2].strip().split("\n\n", 1)[0].splitlines()[1:]
        assert len(rows) == len(leaves)
        for row in rows:
            name, _, inputs, outputs, _ = [cell.strip() for cell in row.strip("|").split("|")]
            task = leaves.pop(name.strip("`"))
            assert inputs == (", ".join(task["inputs"]) or "—")
            assert outputs == (", ".join(task["outputs"]) or "—")


def test_export_standalone_checker_license_and_no_checkout_tests(tmp_path):
    destination = export("decode-kernel-optimization", tmp_path / "flow")
    assert not (destination / "tests").exists()
    for name in ("LICENSE", "NOTICE"):
        assert (destination / name).read_bytes() == (WIKI / name).read_bytes()
    checker = destination / "assets/lib/handoff_check.py"
    assert checker.is_file() and not checker.is_symlink()
    template = WIKI.parent / "tools/skill/lib/skillkit/templates/handoff_check.py"
    canonical = load_module("canonical_checker", template)
    shared = load_module("exported_checker", checker)
    assert shared.PATTERNS == canonical.PATTERNS
    for path in [
        *WIKI.glob("tasks/*/assets/lib/handoff_check.py"),
        *WIKI.glob("workflows/*/assets/lib/handoff_check.py"),
    ]:
        assert path.resolve() == WIKI / "utils/handoff_check.py"


def test_replay_validator_lists_current_replay_and_known_source_versions():
    import hashlib

    checker = (
        WIKI / "tasks/agentx_experiment_review/assets/check_agentx_evidence_contract.validator"
    )
    versions = json.loads((checker / "replay_versions.json").read_text())
    replay = load_module("review_checker", checker / "check.py")
    for relative, trusted in replay.REPLAY_FILES.items():
        assert hashlib.sha256((checker / trusted).read_bytes()).hexdigest() in versions[relative]
    assert (
        "84e29c8129b7d1b2a717f05057dd4d6588943c88f04ced81f0bfd2215d1af7c3"
        in versions["items/code/check.py"]
    )


@pytest.mark.parametrize("phase", ("baseline", "load", "profile", "reintegration", "aklr"))
def test_stage_evidence_rejects_summary_only_record(tmp_path, phase):
    items = tmp_path / "items"
    items.mkdir()
    (items / "text.json").write_text("{}")
    args = {"phase": phase, "bars": {}}
    brief = re.escape(BRIEFS[phase])
    if phase == "profile":
        with pytest.raises(ValueError, match=f"missing required key 'measurements'; see {brief}"):
            validate(tmp_path, args)
        return
    with pytest.raises(ValueError, match=f"summary.json missing or not JSON .*; see {brief}"):
        validate(tmp_path, args)
    (items / "result").mkdir()
    (items / "result/summary.json").write_text("not json")
    with pytest.raises(ValueError, match=f"summary.json: Expecting value.*; see {brief}"):
        validate(tmp_path, args)


def test_forge_gate_checks_scope_and_positive_screen():
    gate = load_module("forge_screen", FLOW / "assets/check_forge_screen.validator/check.py")
    scope = {"bins": {"M": [40]}, "isl_cap": 300117, "osl_cap": 2198}
    parity = {"forge_scope": scope}
    candidate = {
        "status": "ready",
        "candidate_scope": copy.deepcopy(scope),
        "candidates": [{"operator": "synthetic"}],
        "independent_remeasure": [
            {
                "operator": "synthetic",
                "speedup": 2.1,
                "correctness_passed": True,
                "evidence": "test fixture",
            }
        ],
        "inproc_ab": {
            "control_ms": 10,
            "candidate_ms": 8,
            "correctness_passed": True,
            "evidence": "test fixture",
        },
    }
    args = gate_args("reintegrate_decode_kernels", "check_forge_screen")
    gate.check(parity, candidate, args)
    timing = copy.deepcopy(candidate)
    timing["inproc_ab"]["candidate_ms"] = 8.9
    for speedup in (1.6, 1.5):
        timing["independent_remeasure"][0]["speedup"] = speedup
        gate.check(parity, timing, args)
    timing["independent_remeasure"][0]["speedup"] = 1.4
    with pytest.raises(ValueError, match="exception required"):
        gate.check(parity, timing, args)
    timing["user_exception"] = {"authorization": "approved in fixture", "reason": "test"}
    gate.check(parity, timing, args)
    changed = copy.deepcopy(candidate)
    changed["candidate_scope"]["bins"]["M"].append(32)
    with pytest.raises(ValueError, match="widens"):
        gate.check(parity, changed, args)
    changed = copy.deepcopy(candidate)
    changed["status"] = "open"
    with pytest.raises(ValueError, match="not ready"):
        gate.check(parity, changed, args)
    changed = copy.deepcopy(candidate)
    changed["inproc_ab"]["candidate_ms"] = 9.8
    with pytest.raises(ValueError, match="exception required"):
        gate.check(parity, changed, args)
    changed["user_exception"] = {"authorization": "test fixture", "reason": "synthetic exception"}
    gate.check(parity, changed, args)


def test_parity_astk_check_malformed_record_still_writes_verdict(tmp_path, monkeypatch):
    parity = load_module(
        "wiki_parity_malformed", FLOW / "assets/check_recomputed_parity.validator/check.py"
    )
    root = tmp_path / "content/items"
    root.mkdir(parents=True)
    (root / "text.json").write_text("[]")
    (tmp_path / "inputs.json").write_text('["test"]')
    (tmp_path / "materials.json").write_text(json.dumps({"test": str(root.parent)}))
    monkeypatch.chdir(tmp_path)
    parity.astk_check()
    assert json.loads((tmp_path / "verdict.json").read_text()) == {"test": False}


def test_serving_kept_round_requires_measured_improvement_above_noise():
    module = load_module(
        "wiki_serving_record", WIKI / "workflows/serving-optimization/assets/lib/check_record.py"
    )
    round_record = {
        key: "test fixture"
        for key in ("observation", "hypothesis", "alternative", "change", "next_question")
    }
    round_record.update(
        control="base",
        candidate="next",
        evidence=["test fixture"],
        verdict="kept",
        smoke={"completion": True, "needle": True},
    )
    record = {
        "baseline": "base",
        "selected": "next",
        "stop_reason": "test fixture",
        "rounds": [round_record],
    }
    with pytest.raises(KeyError):
        module.check_optimization(record)
    round_record.update(improvement_pct=1, noise_band_pct=2)
    with pytest.raises(ValueError, match="noise"):
        module.check_optimization(record)
    round_record["improvement_pct"] = 3
    module.check_optimization(record)


def reintegration_fixture(content):
    items = content / "items"
    result = items / "result"
    result.mkdir(parents=True)
    rows = [
        {
            "run_tag": "control",
            "arm": "native",
            "node": "test-node",
            "image": "test-image",
            "kernel_set": "native",
            "accuracy": "passed",
            "tpot_p50_ms": 10,
            "d_step_1_20_ms": 30,
            "d_step_21_40_ms": 35,
            "accept_mean": 3.5,
        },
        {
            "run_tag": "candidate",
            "arm": "overlay",
            "node": "test-node",
            "image": "test-image",
            "kernel_set": "test-kernel",
            "accuracy": "passed",
            "tpot_p50_ms": 9,
            "d_step_1_20_ms": 27,
            "d_step_21_40_ms": 32,
            "accept_mean": 3.5,
        },
    ]
    with (result / "e2e_ab.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    evidence = {
        "status": "kept",
        "inproc_ab": {"control_ms": 30, "candidate_ms": 26},
        "e2e": {
            "base_tag": "control",
            "new_tag": "candidate",
            "same_node": True,
            "noise_band_pct": 2,
        },
        "tpot_ms": {"base": 10, "new": 9},
        "engagement": {"status": "measured", "evidence": "synthetic per-op dispatch hits"},
        "accuracy_guard": {
            "run_tag": "candidate",
            "moe_routing_l1": 0.08,
            "independent_reference_passed": True,
            "acceptance_mode": "native",
            "evidence": "synthetic reference",
        },
        "candidate_scope": {"bins": {"M": [40]}},
    }

    def write():
        (result / "summary.json").write_text(json.dumps(evidence))
        record = {
            "status": evidence["status"],
            "inproc_ab": evidence["inproc_ab"],
            "serving_ab": evidence["e2e"],
            "engagement": evidence["engagement"],
            "correctness": evidence["accuracy_guard"],
            "candidate_scope": evidence["candidate_scope"],
        }
        (items / "text.json").write_text(json.dumps(record))

    write()
    return evidence, write


def test_reintegration_source_guard_rejects_wrong_routing(tmp_path):
    evidence, write = reintegration_fixture(tmp_path)
    args = {"phase": "reintegration", "bars": {}}
    validate(tmp_path, args)
    path = tmp_path / "items/text.json"
    record = json.loads(path.read_text())
    record["inproc_ab"] = {"user_gate": "met"}
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="in-process A/B"):
        validate(tmp_path, args)
    evidence["accuracy_guard"]["moe_routing_l1"] = 0.81
    write()
    with pytest.raises(ValueError, match="routing"):
        validate(tmp_path, args)
    evidence["accuracy_guard"]["moe_routing_l1"] = 0.08
    evidence["e2e"]["noise_band_pct"] = 15
    write()
    with pytest.raises(ValueError, match="noise band"):
        validate(tmp_path, args)


@pytest.mark.parametrize("missing", [{}, {"status": "not_measured", "reason": "guard unavailable"}])
def test_unmeasured_reintegration_can_be_open_but_not_kept(tmp_path, missing):
    evidence, write = reintegration_fixture(tmp_path)
    args = gate_args("reintegrate_decode_kernels", "validate_reintegration_evidence")
    evidence.update(status="open", engagement=missing, accuracy_guard=missing)
    write()
    assert_completeness(tmp_path, "reintegrate_decode_kernels", "check_kernel_reintegration_result")
    validate(tmp_path, args)
    evidence["status"] = "kept"
    write()
    with pytest.raises(ValueError, match="(engagement|moe_routing_l1)"):
        validate(tmp_path, args)


@pytest.mark.parametrize(
    "engagement,reason",
    [
        ({"status": "not_measured", "reason": "no dispatch dumps"}, "requires measured engagement"),
        ({"status": "unmeasured", "reason": "no dispatch dumps"}, "engagement status measured"),
        ({"status": "Not_Measured", "reason": "no dispatch dumps"}, "engagement status measured"),
        ({"note": "dispatch not checked"}, "engagement status measured"),
        ({"status": "measured", "evidence": " "}, "engagement status measured"),
    ],
)
def test_kept_reintegration_requires_measured_engagement(tmp_path, engagement, reason):
    # The routing guard and A/B stay valid, so only the engagement rule decides.
    evidence, write = reintegration_fixture(tmp_path)
    args = gate_args("reintegrate_decode_kernels", "validate_reintegration_evidence")
    validate(tmp_path, args)
    evidence["engagement"] = engagement
    write()
    with pytest.raises(ValueError, match=reason):
        validate(tmp_path, args)
    evidence.update(status="open", engagement={"status": "not_measured"})
    write()
    with pytest.raises(ValueError, match="missing engagement requires a reason"):
        validate(tmp_path, args)


def test_workset_can_have_no_coverage_gaps(tmp_path):
    items = tmp_path / "items"
    items.mkdir()
    record = {
        "bin_gaps": {},
        "comparisons": ["test"],
        "exact_rows": {"op": [1]},
        "gemm_shapes": {"1x1": [1]},
    }
    (items / "text.json").write_text(json.dumps(record))
    assert_completeness(tmp_path, "build_operator_workset", "check_operator_workset_summary")
    # Parity reads bin_gaps, so an omitted or non-object value fails at this seal.
    omitted = {key: value for key, value in record.items() if key != "bin_gaps"}
    for changed in (omitted, {**record, "bin_gaps": []}, {**record, "bin_gaps": "none"}):
        (items / "text.json").write_text(json.dumps(changed))
        problems = completeness_problems(
            tmp_path, "build_operator_workset", "check_operator_workset_summary"
        )
        assert any("bin_gaps" in problem for problem in problems)


def test_workflow_native_schema_accepts_actual_file_items(tmp_path):
    for path in (FLOW / "steps").glob("*.yaml.in"):
        for kind in yaml.safe_load(path.read_text()):
            if kind["module"] != "handoff" or "items_schema" not in kind:
                continue
            content = tmp_path / kind["name"]
            items = content / "items"
            items.mkdir(parents=True)
            for key in kind["items_schema"]["properties"]:
                if key == "text.json":
                    (items / key).write_text("{}")
                else:
                    (items / key).mkdir()
                    (items / key / "fixture").write_text("synthetic evidence file")
            check_items(load(content), CONTENT_TYPES["structured_text"], kind["items_schema"])


def test_baseline_recomputes_metrics_and_binds_each_projection(tmp_path):
    items = tmp_path / "items"
    runs = []
    for name in ("base", "repeat"):
        run = items / "result" / name
        run.mkdir(parents=True)
        metrics = {
            "throughput": {"per_gpu": {"total_tput_tps": 100}},
            "latency": {"tpot": {"p50": 0.01}},
        }
        (run / "inferencex_result.json").write_text(json.dumps({"request_metrics": metrics}))
        runs.append(
            {
                "id": name,
                "dir": f"items/result/{name}",
                "image": "image",
                "node": name,
                "tok_s_gpu": 100,
                "tpot_ms_p50": 10,
                "tpot_ms_p90": 11,
            }
        )
    head = items / "result/base"
    (head / "client.log").write_text(
        "00:00:00.0 NOTICE Phase profiling (profiling) started target: 60s"
    )
    with gzip.open(head / "d0_decode_batch.log.gz", "wt") as stream:
        for batch in (10, 30):
            for i in range(500):
                stream.write(
                    f"[2026-01-01 00:00:10 DP{i % 4}] Decode batch, #running-req: {batch}, "
                    "accept len: 1, gen throughput (token/s): 1000\n"
                )
    deltas = {"tok_s_gpu_delta_pct": 0, "tpot_p50_delta_pct": 0}
    summary = {
        "runs": runs,
        "headline_run": "base",
        "image": "image",
        "image_digest": "synthetic-image",
        "layout": {"decode": {"attention_dp_ranks": 4}},
        "concurrency": 320,
        "headline": {"tok_s_gpu": 100, "tpot_ms_p50": 10, "tpot_ms_p90": 11},
        "decode_step_ms": {"bin_1_20_median": 10, "bin_21_40_median": 30},
        "d_running_per_rank": {"p50": 30, "p90": 30},
        "isl_osl": {"isl_p90": 256, "osl_p90": 64},
        "accept_len": {"value": 1, "simulated": True},
        "noise": {"runs": ["base", "repeat"], "replicates": 2, **deltas},
    }
    (items / "result/summary.json").write_text(json.dumps(summary))
    record = {
        **{
            key: summary[key]
            for key in ("runs", "image_digest", "layout", "headline", "decode_step_ms", "isl_osl")
        },
        "workload": {"concurrency": 320},
        "engine_revision": "test",
        "running_per_rank": summary["d_running_per_rank"],
        "acceptance": summary["accept_len"],
        "replicate_delta_pct": deltas,
        "replicate_scope": "cross-node",
    }
    args = gate_args("run_agentx_baseline", "validate_baseline_evidence")
    path = items / "text.json"
    path.write_text(json.dumps(record))
    validate(tmp_path, args)
    for field, new, reason in (
        ("headline", dict(record["headline"], tpot_ms_p90=99), "headline"),
        ("decode_step_ms", dict(record["decode_step_ms"], bin_21_40_median=1), "decode_step_ms"),
        ("isl_osl", dict(record["isl_osl"], isl_p90=32), "isl_osl"),
        ("running_per_rank", {"p50": 30, "p90": 50}, "running_per_rank"),
        ("acceptance", {"value": 1, "simulated": False}, "acceptance"),
        ("replicate_delta_pct", dict(deltas, tpot_p50_delta_pct=1), "replicate_delta_pct"),
        ("replicate_scope", "same-node", "replicate_scope"),
        ("runs", [runs[0], dict(runs[1], tpot_ms_p90=99)], "tpot_ms_p90"),
        # A repeated run keeps the ID set, so only the run count refuses it.
        ("runs", [*runs, runs[1]], "run IDs differ or repeat"),
    ):
        path.write_text(json.dumps({**record, field: new}))
        with pytest.raises(ValueError, match=reason):
            validate(tmp_path, args)
    for key in (
        "decode_step_ms",
        "isl_osl",
        "running_per_rank",
        "acceptance",
        "replicate_delta_pct",
    ):
        path.write_text(json.dumps({name: value for name, value in record.items() if name != key}))
        with pytest.raises(ValueError, match=f"missing required key '{key}'; see run_agentx"):
            validate(tmp_path, args)
        problems = completeness_problems(
            tmp_path, "run_agentx_baseline", "check_agentx_e2e_baseline"
        )
        assert any(key in problem for problem in problems)

    # Source controls change the attached summary and, where needed, its projection.
    repeat = {key: value for key, value in runs[1].items() if key != "node"}
    unscoped = {key: value for key, value in record.items() if key != "replicate_scope"}
    noise = summary["noise"]
    two = "at least two replicates and a list of distinct"
    for changed_summary, changed_record, reason in (
        (
            {**summary, "runs": [runs[0], repeat]},
            {**record, "runs": [runs[0], repeat]},
            "node identities for every repeat",
        ),
        ({**summary, "noise": {**noise, "runs": ["base", "base"]}}, unscoped, two),
        ({**summary, "noise": {**noise, "runs": ["base"], "replicates": 1}}, unscoped, two),
    ):
        (items / "result/summary.json").write_text(json.dumps(changed_summary))
        path.write_text(json.dumps(changed_record))
        with pytest.raises(ValueError, match=reason):
            validate(tmp_path, args)


def test_decode_load_replays_extractor_and_rejects_duplicate_bins(tmp_path):
    result = tmp_path / "items/result"
    inputs = result / "inputs"
    inputs.mkdir(parents=True)
    client = inputs / "client_requests.csv.gz"
    dlog = inputs / "d_decode_lines.log.gz"
    with gzip.open(client, "wt") as stream:
        stream.write("start_ns,end_ns,ttft_ms,isl,osl,phase\n")
        stream.write("0,130000000000,10,256,64,profiling\n" * 100)
    with gzip.open(dlog, "wt") as stream:
        stream.write(
            "Capture target verify CUDA graph begin. num_tokens_per_req=6\n"
            "Capture draft verify CUDA graph begin. num_tokens_per_req=5\n"
            "Capture target verify CUDA graph end. bs=[10, 20, 30, 40]\n"
        )
        for i in range(100):
            stream.write(f"[1970-01-01 00:01:10 DP{i % 4}] Decode batch, #running-req: 30\n")
    subprocess.run(
        [
            sys.executable,
            FLOW / "assets/derive_decode_load_shapes.task/load_shapes.py",
            "analyze",
            "--client",
            client,
            "--dlog",
            dlog,
            "--out",
            result,
            "--steady-from-s",
            "60",
            "--steady-to-s",
            "120",
        ],
        check=True,
    )
    shutil.copyfile(result / "analysis.json", result / "summary.json")
    record = {
        "graph_buckets": [10, 20, 30, 40],
        "verify_tokens": 6,
        "draft_tokens": 5,
        "attention_dp_ranks": 4,
        "isl_cap": 256,
        "osl_cap": 64,
        "source": "test source",
        "bins": [
            {"id": "S", "min_running": 1, "max_running": 20},
            {"id": "M", "min_running": 21, "max_running": 40},
        ],
    }
    args = gate_args("derive_decode_load_shapes", "validate_load_evidence")
    path = result.parent / "text.json"
    path.write_text(json.dumps(record))
    validate(tmp_path, args)
    shifted = [dict(record["bins"][0], max_running=19), dict(record["bins"][1], min_running=20)]
    for field, value, reason in (
        ("attention_dp_ranks", 99, "attention_dp_ranks differs"),
        ("graph_buckets", [10, 20, 30], "graph buckets differ"),
        ("verify_tokens", 7, "VERIFY rows differ"),
        ("draft_tokens", 4, "draft rows differ"),
        ("isl_cap", 257, "isl_cap: source cap differs"),
        ("osl_cap", 65, "osl_cap: source cap differs"),
        ("bins", shifted, "running bins differ"),
    ):
        path.write_text(json.dumps({**record, field: value}))
        with pytest.raises(ValueError, match=reason):
            validate(tmp_path, args)
    record["bins"][0]["id"] = "M"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="unique"):
        validate(tmp_path, args)


def profile_fixture(content):
    """The archived C320 B40 served record over its retained native capture."""
    archive = WIKI / "handoffs/deepseek-v4-1-flash/dsv41-c320-workset-parity/content"
    record = json.loads((archive / "items/text.json").read_text())["evidence"]["served"]
    items = content / "items"
    capture = items / "captures" / record["measurements"][0]["id"]
    example = WIKI / "tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode"
    shutil.copytree(example, capture)
    (items / "result").mkdir()
    # Exercise the CSV contract with the recorded shape set. The raw dispatch export is external.
    with (items / "result/gemm_shape_observations.csv").open("w") as stream:
        stream.write("n,k,m\n")
        for nk, rows in record["gemm_shapes"].items():
            for m in rows:
                stream.write(f"{nk.replace('x', ',')},{m}\n")
    (items / "text.json").write_text(json.dumps(record))
    return record, capture / "items/result"


def rewrite_json(path, change):
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def sidecar_leaves_table_range(record, result):
    # Rank 31326 ran VERIFY at 36-37. A 35 keeps the window range [34, 38].
    def dip(document):
        next(step for step in document["steps"] if step["stage"] == "VERIFY")["bs"] = 35

    rewrite_json(result / "steps/steps-31326.json", dip)


def shift_family_time(record, result):
    # Phase totals stay; 3 ms move from collectives to routed MoE.
    path = result / "calib_families.md"
    text = path.read_text()
    for old, new in (
        ("| collective | 6.794 |", "| collective | 3.794 |"),
        ("| moe_experts | 11.334 |", "| moe_experts | 14.334 |"),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    path.write_text(text)
    family = record["measurements"][0]["family_ms"]
    family["collective"] -= 3
    family["moe_experts"] += 3


def inflate_draft_kernel_time(record, result):
    def inflate(ranks):
        for rank in ranks:
            rank["stages"]["DRAFT"]["kernel_ms_per_step"] *= 1.05

    rewrite_json(result / "table.json", inflate)


def move_record_family_time(record, result):
    record["measurements"][0]["family_ms"]["moe_experts"] += 0.3


def test_archived_profile_requires_observed_batch_sizes_and_phase_totals(tmp_path):
    args = gate_args("profile_served_decode", "validate_profile_evidence")
    profile_fixture(tmp_path / "archived")
    validate(tmp_path / "archived", args)
    for name, change, reason in (
        ("narrow", lambda r, _: r["measurements"][0].update(verify_bs=[8, 8]), "verify_bs"),
        (
            "no-range",
            lambda r, _: r["measurements"][0].pop("verify_bs"),
            "missing required key 'verify_bs'; see profile_served_decode",
        ),
        ("sidecar", sidecar_leaves_table_range, "between worker sidecar and table"),
        ("split", shift_family_time, "VERIFY family split differs from the table.json kernel rows"),
        ("draft", inflate_draft_kernel_time, "DRAFT family timing differs from measured rank mean"),
        ("record", move_record_family_time, "moe_experts: summary differs from source evidence"),
        (
            "gemm",
            lambda r, _: next(iter(r["gemm_shapes"].values())).append(999),
            "GEMM shapes differ from observed rows",
        ),
    ):
        record, result = profile_fixture(tmp_path / name)
        change(record, result)
        (tmp_path / name / "items/text.json").write_text(json.dumps(record))
        with pytest.raises(ValueError, match=reason):
            validate(tmp_path / name, args)


def test_profile_family_rules_match_the_reference_kernel_table():
    kit = "tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/items/kit"
    module = ast.parse((WIKI / kit / "family_remap/kernel_table.py").read_text())
    rules = next(
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and [getattr(target, "id", None) for target in node.targets] == ["DEFAULT_RULES"]
    )
    assert [(rule.pattern, family) for rule, family in FAMILY_RULES] == rules


def test_decode_load_rank_population_is_bound_to_baseline(tmp_path):
    base = tmp_path / "baseline"
    load_root = tmp_path / "load"
    base_result = base / "items/result"
    base_result.mkdir(parents=True)
    run_dir = base_result / "headline"
    run_dir.mkdir()
    load_result = load_root / "items/result/inputs"
    load_result.mkdir(parents=True)
    (base_result / "summary.json").write_text(
        json.dumps(
            {
                "layout": "2P1D: P TP2 attn-DP2; D TP4 attn-DP4 EP4",
                "headline_run": "headline",
                "runs": [{"id": "headline", "dir": "items/result/headline"}],
            }
        )
    )
    baseline_log = run_dir / "d0_decode_batch.log.gz"
    load_log = load_result / "d_decode_lines.log.gz"

    def write_log(path, ranks):
        with gzip.open(path, "wt") as stream:
            for rank in ranks:
                stream.write(f"[2026-12-02 00:00:00 DP{rank} TP{rank}] Decode batch, running: 40\n")

    def write_count(count, ids=("S", "M")):
        (load_root / "items/text.json").write_text(
            json.dumps({"attention_dp_ranks": count, "bins": [{"id": name} for name in ids]})
        )

    write_log(baseline_log, range(4))
    write_log(load_log, range(4))
    write_count(4)
    assert decode_attention_ranks(load_log) == {0, 1, 2, 3}
    check_load_topology(base, load_root)
    write_count(4, ("M", "M"))
    with pytest.raises(ValueError, match="unique"):
        check_load_topology(base, load_root)
    write_count(2)
    with pytest.raises(ValueError, match="population differs"):
        check_load_topology(base, load_root)
    write_log(load_log, range(2))
    with pytest.raises(ValueError, match="population differs"):
        check_load_topology(base, load_root)
    write_log(load_log, (0, 2))
    with pytest.raises(ValueError, match="non-contiguous"):
        check_load_topology(base, load_root)


def test_production_aklr_qualification_requires_all_gates_and_no_unresolved_issues(tmp_path):
    result = tmp_path / "items/result"
    result.mkdir(parents=True)
    pr = {
        "number": 123,
        "state": "OPEN",
        "head": "0123456789abcdef0123456789abcdef01234567",
        "kernel_bar": {"claim": "met", "min": 1.15, "max": 1.15},
        "e2e_bar": {
            "claim": "met",
            "off_ms": 10,
            "on_ms": 9,
            "off_disable": "test_op",
            "same_node": True,
            "gain_pct": 10,
        },
    }
    receipt, write_receipt = reintegration_fixture(result / "reintegration")
    source = {
        "status": "production-qualified",
        "candidate_scope": receipt["candidate_scope"],
        "prs": [pr],
        "serving_correctness": {
            "independent_reference_passed": True,
            "evidence": "synthetic correctness fixture",
            "acceptance_mode": "native",
        },
    }
    unresolved = []
    args = gate_args("qualify_aklr_contribution", "validate_aklr_evidence")

    def write(speedup=1.15):
        (result / "summary.json").write_text(json.dumps(source))
        (result / "speedup_table.csv").write_text(
            "pr,op,schema,workloads,measured,min,max,n_ge_1p05\n"
            f"123,test_op,test_schema,1,1,{speedup},{speedup},{int(speedup >= 1.05)}\n"
        )
        (result.parent / "text.json").write_text(
            json.dumps(
                {
                    "status": source["status"],
                    "contributions": source["prs"],
                    "route_evidence": {"123": pr["e2e_bar"]},
                    "unresolved": unresolved,
                    "source": "controlled test fixture",
                }
            )
        )

    write()
    validate(tmp_path, args)
    for status in ("open", "rejected"):
        receipt["status"] = status
        write_receipt()
        with pytest.raises(ValueError, match="kept reintegration"):
            validate(tmp_path, args)
    receipt["status"] = "kept"
    receipt["accuracy_guard"]["moe_routing_l1"] = 0.81
    write_receipt()
    with pytest.raises(ValueError, match="routing"):
        validate(tmp_path, args)
    receipt["accuracy_guard"]["moe_routing_l1"] = 0.08
    write_receipt()
    source["candidate_scope"] = {"bins": {"M": [32, 40]}}
    write()
    with pytest.raises(ValueError, match="candidate scope"):
        validate(tmp_path, args)
    source["candidate_scope"] = receipt["candidate_scope"]
    unresolved.append("missing final result")
    write()
    with pytest.raises(ValueError, match="outstanding issues"):
        validate(tmp_path, args)
    unresolved.clear()
    pr["kernel_bar"] = {"claim": "not_met", "min": 0.95, "max": 0.95}
    write(0.95)
    with pytest.raises(ValueError, match="kernel merge bars"):
        validate(tmp_path, args)
    pr["kernel_bar"] = {"claim": "met", "min": 1.15, "max": 1.15}
    pr["e2e_bar"] = {"claim": "not_required"}
    write()
    with pytest.raises(ValueError, match="explicit applicability"):
        validate(tmp_path, args)
    pr["e2e_bar"].update(required=False, reason="native operator is outside served route")
    write()
    validate(tmp_path, args)
    pr["kernel_bar"]["max"] = "not measured"
    write()
    with pytest.raises(ValueError, match="PR 123: kernel_bar min/max must be finite"):
        validate(tmp_path, args)
    pr["kernel_bar"]["max"] = 1.15
    write()
    (result / "speedup_table.csv").write_text(
        "pr,op,schema,workloads,measured,min,max,n_ge_1p05\n123,test_op,test_schema,1,0,,,0\n"
    )
    with pytest.raises(ValueError, match="PR 123: no measured min/max"):
        validate(tmp_path, args)
    source["status"] = "open"
    write()
    with pytest.raises(ValueError, match="outstanding issues"):
        validate(tmp_path, args)
    unresolved.append("merge bar still under review")
    write()
    validate(tmp_path, args)

    # Single-table controls on the passing open record.
    source["prs"] = [pr, copy.deepcopy(pr)]
    write()
    with pytest.raises(ValueError, match="distinct positive integer PR numbers"):
        validate(tmp_path, args)
    source["prs"] = [pr]
    for bounds, row, reason in (
        ((1.15, 1.15), "123,test_op,test_schema,1.5,1,1.15,1.15,1", "counts must be integers"),
        ((1.2, 1.1), "123,test_op,test_schema,1,1,1.2,1.1,1", "finite 0 < min <= max"),
    ):
        pr["kernel_bar"].update(min=bounds[0], max=bounds[1])
        write()
        (result / "speedup_table.csv").write_text(
            f"pr,op,schema,workloads,measured,min,max,n_ge_1p05\n{row}\n"
        )
        with pytest.raises(ValueError, match=reason):
            validate(tmp_path, args)

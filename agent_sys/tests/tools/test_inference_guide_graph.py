"""Check the shared cause/solution protocol and its public lookup commands."""

import copy
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(GUIDE / "utils"))

from check_wiki import (  # noqa: E402
    TAG_DIMENSIONS,
    TAG_PATTERN,
    TAG_VALUES,
    validate_tags,
    validate_versions,
)
from route_records import reverse_index, select, validate_coverage, validate_routes  # noqa: E402


def lookup(tool: str, *arguments: str) -> str:
    result = subprocess.run(
        [sys.executable, "-B", str(GUIDE / "utils" / tool), *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


@pytest.mark.parametrize("model", ["glm-5-2", "muse-spark-open", "deepseek-v4-1-flash"])
def test_common_lookup_covers_each_model_and_resolves_reusable_tasks(model):
    routes = json.loads(lookup("route.py", "candidates", "--tag", f"model:{model}", "--json"))
    assert routes, model
    for route in routes:
        assert f"model:{model}" in route["tags"]
        assert route["diagnostics"]
        assert (GUIDE / "graph" / "routes" / f"{route['id']}.json").is_file()
    route = routes[0]
    assert json.loads(lookup("route.py", "show", route["id"], "--json")) == route
    tasks = [route["solution"]["task"], *(item["task"] for item in route["diagnostics"])]
    for task in tasks:
        assert Path(lookup("route.py", "task", task).strip()).is_file()
    if example := next(
        (item["handoff"] for item in route["experiences"] if item.get("handoff")), None
    ):
        assert Path(lookup("route.py", "handoff", example).strip()).is_file()


def test_reverse_lookup_is_a_generated_view_of_all_candidates():
    index = json.loads((GUIDE / "graph/index.json").read_text())
    cause, related = next(
        (cause, related) for cause, related in index["by_cause"].items() if len(related) > 1
    )
    selected = json.loads(lookup("route.py", "candidates", "--cause", cause, "--json"))
    assert [record["id"] for record in selected] == related
    assert "unverified_by_experiment" not in index["by_tag"]
    for resource in index["routes"].values():
        experiences = json.loads((GUIDE / resource).read_text())["experiences"]
        assert experiences and all(item["score"] > 0 for item in experiences)


def test_tag_lookup_uses_canonical_pages_and_graph_relationships():
    handoffs = lookup("find.py", "agent_sys_type:handoff", "main_propose:inprocess")
    assert "handoffs/glm-5-2/tool-inprocess-step-bench/README.md" in handoffs
    assert "_pd-archive" not in handoffs

    workflows = lookup("find.py", "agent_sys_type:task", "main_propose:kernel-forge")
    assert "workflows/decode-kernel-optimization/README.md" in workflows

    routes = lookup("find.py", "kind:route", "model:muse-spark-open")
    assert "graph/routes/" in routes

    diagnostics = lookup("find.py", "agent_sys_type:task", "role:diagnostic")
    tagged_tasks = {Path(line.split("\t", 1)[0]).parent.name for line in diagnostics.splitlines()}
    index = json.loads((GUIDE / "graph/index.json").read_text())
    assert set(index["by_diagnostic_task"]) <= tagged_tasks

    catalogs = lookup("find.py", "kind:index")
    assert "tasks/README.md\t" in catalogs
    assert "tasks/TOOLS.md\t" in catalogs
    assert "tags.md\t" in catalogs

    workflow_guidance = lookup("find.py", "kind:workflow", "method:source-review")
    assert "workflows/reference/reviewed-evidence.md\t" in workflow_guidance

    experiment_loop = lookup("find.py", "kind:workflow", "method:experiment-loop")
    assert (
        "workflows/serving-optimization/procedure.md#5-repeat-the-experiment-and-optimization-loop\t"
        in experiment_loop
    )
    assert "templates/" not in handoffs


@pytest.fixture
def new_contribution(tmp_path):
    """A small independent Wiki increment using the public schema and IDs."""
    wiki = tmp_path / "wiki"
    (wiki / "graph").mkdir(parents=True)
    shutil.copyfile(GUIDE / "graph/route.schema.json", wiki / "graph/route.schema.json")
    for task in ("deploy", "diagnose"):
        package = wiki / "tasks" / task
        package.mkdir(parents=True)
        tags = "`role:diagnostic`" if task == "diagnose" else "`kind:task`"
        (package / "README.md").write_text(f"# {task}\n\n**Tags** {tags}\n")
    handoff = wiki / "handoffs" / "example-model" / "measured-run"
    handoff.mkdir(parents=True)
    (handoff / "README.md").write_text("# Runtime observation\n\n## run-1\n")
    source = {
        "path": "handoffs/example-model/measured-run/README.md",
        "locator": "run-1",
        "description": "Example schema test source.",
    }
    first = {
        "id": "increase-pool-capacity",
        "cause": {
            "id": "allocation-capacity",
            "title": "Allocation capacity",
            "description": "Available allocation is the limiting mechanism.",
            "signals": ["Allocation wait is observed."],
        },
        "solution": {
            "task": "deploy",
            "title": "Increase pool capacity",
            "action": "Compare a larger pool.",
            "parameters": {"capacity": "increase"},
            "mechanism": "Remove allocation pressure.",
            "verification": "Compare the same workload against its control.",
            "pitfalls": ["Check allocation limits."],
        },
        "diagnostics": [
            {
                "task": "diagnose",
                "observations": ["Allocation wait."],
                "discriminate": "Check actual allocation pressure.",
            }
        ],
        "tags": ["model:example-model", "scope:di"],
        "sources": [source],
        "experiences": [
            {
                "id": f"application-{i}",
                "score": 2,
                "handoff": "measured-run",
                "description": "A scoped simulated fixture result.",
                "context": "Synthetic protocol test fixture.",
                # A route-level scope tag must be carried by a rated experience.
                "tags": ["scope:di"],
                "source": source,
            }
            for i in (1, 2)
        ],
    }
    second = copy.deepcopy(first)
    second["id"] = "reduce-pool-demand"
    second["solution"].update(
        title="Reduce pool demand",
        action="Compare lower admission.",
        parameters={"admission": "lower"},
    )
    second["experiences"] = [copy.deepcopy(first["experiences"][0])]
    second["experiences"][0]["id"] = "application-3"
    return wiki, {first["id"]: first, second["id"]: second}


def test_increment_keeps_separate_ratings_and_multiple_solutions(new_contribution):
    wiki, routes = new_contribution
    validate_routes(routes, wiki)
    index = reverse_index(routes)
    assert index["by_cause"]["allocation-capacity"] == sorted(routes)
    assert index["by_diagnostic_task"]["diagnose"] == sorted(routes)
    assert len(select(routes, causes=["allocation-capacity"])) == 2
    assert len(routes["increase-pool-capacity"]["experiences"]) == 2


@pytest.mark.parametrize(
    "problem",
    [
        "rating",
        "float-rating",
        "missing-handoff",
        "duplicate-rating",
        "untested",
        "neutral",
        "negative",
        "unverified-tag",
        "unknown-tag-dimension",
        "unknown-tag-value",
        "invalid-experience-tag",
        "duplicate-binding",
        "stale-qualified-ids",
        "non-diagnostic-task",
        "unresolved-heading",
    ],
)
def test_protocol_rejects_invalid_contribution(new_contribution, problem):
    wiki, routes = new_contribution
    first = routes["increase-pool-capacity"]
    second = routes["reduce-pool-demand"]
    if problem == "rating":
        first["experiences"][0]["score"] = 4
    elif problem == "float-rating":
        first["experiences"][0]["score"] = 2.0
    elif problem == "missing-handoff":
        first["experiences"][0]["handoff"] = "unknown"
    elif problem == "duplicate-rating":
        first["experiences"][1]["id"] = first["experiences"][0]["id"]
    elif problem == "untested":
        second["experiences"] = []
        second["tags"].append("unverified_by_experiment")
    elif problem == "neutral":
        first["experiences"][0]["score"] = 0
    elif problem == "negative":
        first["experiences"][0]["score"] = -1
    elif problem == "unverified-tag":
        second["tags"].append("unverified_by_experiment")
    elif problem == "unknown-tag-dimension":
        first["tags"].append("foo:bar")
    elif problem == "unknown-tag-value":
        first["tags"].append("stage:decode")
    elif problem == "invalid-experience-tag":
        first["experiences"][0]["tags"] = ["future-dimension:sample"]
    elif problem == "duplicate-binding":
        second["solution"] = copy.deepcopy(first["solution"])
        for route in (first, second):
            route["solution"]["parameters"]["qualified_experience_ids"] = [
                item["id"] for item in route["experiences"]
            ]
    elif problem == "stale-qualified-ids":
        first["solution"]["parameters"]["qualified_experience_ids"] = ["unknown"]
    elif problem == "non-diagnostic-task":
        first["diagnostics"][0]["task"] = "deploy"
    elif problem == "unresolved-heading":
        first["experiences"][0]["source"]["locator"] = "missing-heading"
    with pytest.raises(ValueError):
        validate_routes(routes, wiki)


@pytest.mark.parametrize(
    "problem", ["order", "future", "unadopted-source-pr", "non-utc", "duplicate-pr"]
)
def test_source_adoption_history_rejects_invalid_increment(tmp_path, problem):
    entries = [
        {"timestamp": "2026-12-18T10:07:36Z", "knowledge_prs": [2, 3]},
        {"timestamp": "2026-12-14T09:02:50Z", "knowledge_prs": [2]},
    ]
    versions = tmp_path / "versions.json"
    versions.write_text(json.dumps(entries))
    validate_versions(tmp_path)
    if problem == "order":
        entries.reverse()
    elif problem == "future":
        entries[0]["timestamp"] = "2999-12-18T10:07:36Z"
    elif problem == "unadopted-source-pr":
        ledger = tmp_path / "graph/source-coverage/reviews.json"
        ledger.parent.mkdir(parents=True)
        ledger.write_text(json.dumps({"source_reviews": [{"pr": 4}], "records": []}))
    elif problem == "non-utc":
        entries[0]["timestamp"] = "2026-12-18T10:07:36"
    else:
        entries[0]["knowledge_prs"] = [2, 2, 3]
    versions.write_text(json.dumps(entries))
    with pytest.raises(ValueError):
        validate_versions(tmp_path)


def test_source_adoption_history_can_retire_pr(tmp_path):
    (tmp_path / "versions.json").write_text(
        json.dumps(
            [
                {"timestamp": "2026-12-18T10:07:36Z", "knowledge_prs": [3]},
                {"timestamp": "2026-12-14T09:02:50Z", "knowledge_prs": [2]},
            ]
        )
    )
    with pytest.raises(ValueError, match="source retirements disagree"):
        validate_versions(tmp_path)
    path = tmp_path / "graph/source-coverage/acquisition.json"
    path.parent.mkdir(parents=True)
    data = {
        "records": [],
        "source_reviews": [{"pr": 3}],
        "retirements": [
            {
                "pr": 2,
                "timestamp": "2026-12-18T10:07:36Z",
                "revision": "a" * 40,
                "reason": "Withdrawn example.",
            }
        ],
    }
    path.write_text(json.dumps(data))
    validate_versions(tmp_path)
    data["source_reviews"].append({"pr": 2})
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="absent from current adoption"):
        validate_versions(tmp_path)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("blank-reason", "acquisition.json: invalid source retirement"),
        ("missing-revision", "acquisition.json: invalid source retirement"),
        ("unreviewed", "adopted PRs missing source review: [4]"),
        ("ledger-citation", "retired PR 2 revision is still cited by graph/source-coverage/"),
        ("manifest-citation", "retired PR 2 revision is still cited by handoffs/model/run/"),
        ("manifest-pr", "handoffs/model/run/SOURCE.json: source PRs absent from current"),
    ],
)
def test_source_retirement_requires_review_and_withdrawn_citations(tmp_path, problem, message):
    revision = "b" * 40
    versions = [
        {"timestamp": "2026-12-18T10:07:36Z", "knowledge_prs": [3]},
        {"timestamp": "2026-12-14T09:02:50Z", "knowledge_prs": [2]},
    ]
    retirement = {
        "pr": 2,
        "timestamp": "2026-12-18T10:07:36Z",
        "revision": revision,
        "reason": "Withdrawn example.",
    }
    ledger = {"records": [], "source_reviews": [{"pr": 3}], "retirements": [retirement]}
    path = tmp_path / "graph/source-coverage/acquisition.json"
    path.parent.mkdir(parents=True)
    manifest = tmp_path / "handoffs/model/run/SOURCE.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"source_files": []}))

    def write():
        (tmp_path / "versions.json").write_text(json.dumps(versions))
        path.write_text(json.dumps(ledger))

    write()
    validate_versions(tmp_path)
    if problem == "blank-reason":
        retirement["reason"] = " "
    elif problem == "missing-revision":
        retirement.pop("revision")
    elif problem == "unreviewed":
        versions[0]["knowledge_prs"] = [3, 4]
    elif problem == "ledger-citation":
        ledger["records"].append({"provenance": {"knowledge_source_revision": revision}})
    elif problem == "manifest-citation":
        manifest.write_text(json.dumps({"source_files": [{"source_revision": revision}]}))
    else:
        manifest.write_text(json.dumps({"source_pr": 2, "source_files": []}))
    write()
    with pytest.raises(ValueError, match=re.escape(message)):
        validate_versions(tmp_path)


@pytest.fixture
def qualified_ledger(new_contribution):
    wiki, routes = new_contribution
    ledger_path = wiki / "graph/source-coverage/accepted.json"
    ledger_path.parent.mkdir()
    items = [item for route in routes.values() for item in route["experiences"]]
    record = {
        "id": "accepted-comparison",
        "disposition": "route",
        "routes": list(routes),
        "source": items[0]["source"],
        "provenance": {
            "knowledge_source_revision": "a" * 40,
            "knowledge_source_path": "fixture/original-comparison.md",
            "knowledge_source_sha256": "b" * 64,
        },
        "experiences": [item["id"] for item in items],
        "accepted_observations": [
            {"experience": item["id"], "result": item["description"], "context": item["context"]}
            for item in items
        ],
    }
    ledger_path.write_text(json.dumps({"records": [record]}))
    return wiki, routes, ledger_path, record


def test_public_source_ledger_requires_resolved_record_identity(qualified_ledger):
    wiki, routes, _, record = qualified_ledger
    assert validate_coverage(routes, wiki) == 1
    routes["increase-pool-capacity"]["sources"].append(
        {
            **record["source"],
            "path": "graph/source-coverage/accepted.json",
            "locator": "missing-comparison",
        }
    )
    with pytest.raises(ValueError, match="unknown source ledger locator"):
        validate_coverage(routes, wiki)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing", "no matching qualified source ledger"),
        ("held", "cites a held source"),
        ("unknown-experience", "must identify its accepted experiences"),
        ("changed-result", "accepted result or context differs"),
        ("changed-context", "accepted result or context differs"),
        ("unrelated-route", "has no matching relationship"),
        ("missing-provenance", "requires an original source identity"),
        ("invalid-digest", "invalid source digest"),
        ("invalid-routes", "requires a list of route IDs"),
        ("invalid-observations", "invalid accepted observations"),
        ("run-identity", "mismatched source run identity"),
        ("handoff-identity", "mismatched Handoff"),
        ("uncited", "is not cited by"),
        ("observation-credit", "without qualified route evidence"),
        ("unmatched-experience", "no accepted experience for"),
        ("dangling-observation", "refers to unknown experiences"),
    ],
)
def test_public_experiences_require_qualified_source_records(qualified_ledger, problem, message):
    wiki, routes, ledger_path, record = qualified_ledger
    first, second = routes.values()
    citation = {
        "path": ledger_path.relative_to(wiki).as_posix(),
        "locator": record["id"],
        "description": "Ledger reference",
    }
    if problem in {"held", "observation-credit"}:
        record.update(
            disposition="held" if problem == "held" else "observation",
            experiences=[],
            accepted_observations=[],
        )
        first["experiences"][0]["source"] = citation
    elif problem == "unrelated-route":
        record["routes"].remove(second["id"])
        record["experiences"].pop()
        record["accepted_observations"].pop()
        second["sources"].append(citation)
    elif problem == "run-identity":
        record["provenance"]["run_id"] = "another-run"
    elif problem == "handoff-identity":
        record["provenance"]["original_handoff_id"] = "another-handoff"
    elif problem == "uncited":
        record["source"] = {**citation, "locator": "other"}
    elif problem == "dangling-observation":
        record["experiences"].append("unknown")
        record["accepted_observations"].append(
            {**record["accepted_observations"][0], "experience": "unknown"}
        )
    elif problem == "unknown-experience":
        record["experiences"].append("unknown")
    elif problem == "changed-result":
        record["accepted_observations"][0]["result"] = "Rejected comparison"
    elif problem == "changed-context":
        record["accepted_observations"][0]["context"] = "Other measurement"
    elif problem == "missing-provenance":
        record.pop("provenance")
    elif problem == "invalid-digest":
        record["provenance"]["knowledge_source_sha256"] = "invalid"
    elif problem == "invalid-routes":
        record["routes"] = "invalid"
    elif problem == "invalid-observations":
        record["accepted_observations"] = ["invalid"]
    elif problem == "unmatched-experience":
        route = copy.deepcopy(routes["increase-pool-capacity"])
        route["id"] = "unrelated"
        for item in route["experiences"]:
            item["id"] += "-unrelated"
        routes[route["id"]] = route
        record["routes"].append(route["id"])
    ledger_path.write_text(json.dumps({"records": [] if problem == "missing" else [record]}))
    with pytest.raises(ValueError, match=message):
        validate_coverage(routes, wiki)


def test_public_source_ledger_permits_supporting_observation(qualified_ledger):
    wiki, routes, ledger_path, record = qualified_ledger
    observation = {**record, "id": "supporting-data", "disposition": "observation"}
    observation.pop("experiences")
    observation.pop("accepted_observations")
    ledger_path.write_text(json.dumps({"records": [record, observation]}))
    assert validate_coverage(routes, wiki) == 2


def test_handoff_lookup_accepts_historical_prefixes():
    canonical = "tool-inprocess-step-bench"
    expected = lookup("route.py", "handoff", canonical)
    assert lookup("route.py", "handoff", f"pdx:{canonical}") == expected
    assert lookup("route.py", "handoff", f"handoff:{canonical}") == expected


def test_unknown_query_tag_is_reported():
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(GUIDE / "utils/route.py"),
            "candidates",
            "--tag",
            "stage:decode",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "unknown tag" in result.stderr and "stage:d" in result.stderr


@pytest.mark.parametrize("option", ["cause", "handoff", "diagnostic"])
def test_unknown_route_selector_reports_the_bad_id(option):
    result = subprocess.run(
        [sys.executable, str(GUIDE / "utils/route.py"), "candidates", "--" + option, "missing-id"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert f"unknown {option} ID: missing-id" in result.stderr


def test_query_vocabulary_is_independent_of_current_records():
    assert not lookup("find.py", "model:unseen-model-for-test")
    assert lookup("find.py", "--any", "model:unseen-model-for-test", "role:diagnostic") == lookup(
        "find.py", "role:diagnostic"
    )
    assert not lookup("route.py", "causes", "--tag", "model:unseen-model-for-test")


@pytest.mark.parametrize(
    "arguments", [["find.py", "model:glm52"], ["route.py", "candidates", "--tag", "model:glm52"]]
)
def test_valid_query_tag_without_entries_notes_the_values_in_use(arguments):
    result = subprocess.run(
        [sys.executable, "-B", str(GUIDE / "utils" / arguments[0]), *arguments[1:]],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and not result.stdout
    assert "note: no current entries for model:glm52; model values in use:" in result.stderr
    assert "model:glm-5-2" in result.stderr


def test_tag_index_documents_the_validated_vocabulary():
    text = (GUIDE / "tags.md").read_text(encoding="utf-8")
    documented = {}
    for line in text.splitlines():
        if line.startswith("| `"):
            names, _, examples = line.strip().strip("|").split("|")
            values = re.findall(rf"`({TAG_PATTERN})`", examples)
            for name in re.findall(r"`([^`:]+)`", names):
                documented[name] = {
                    tag.partition(":")[2] for tag in values if tag.startswith(name + ":")
                }
    assert set(documented) == set(TAG_DIMENSIONS)
    assert {name: documented[name] for name in TAG_VALUES} == TAG_VALUES
    for tag in set(re.findall(rf"`({TAG_PATTERN})`", text)) - {"dimension:value"}:
        validate_tags([tag])


def test_route_cli_names_a_malformed_handoff_header_without_traceback(qualified_ledger):
    wiki, routes, _, _ = qualified_ledger
    (wiki / "utils").mkdir()
    for name in ("check_wiki.py", "route.py", "route_records.py"):
        shutil.copyfile(GUIDE / "utils" / name, wiki / "utils" / name)
    (wiki / "graph/routes").mkdir()
    for identifier, route in routes.items():
        (wiki / "graph/routes" / f"{identifier}.json").write_text(json.dumps(route))
    page = wiki / "handoffs/example-model/measured-run/README.md"
    page.write_text("# Runtime observation\n\n**Tags** `kind:handoff` see-below\n\n## run-1\n")
    result = subprocess.run(
        [sys.executable, "-B", str(wiki / "utils/route.py"), "build-index", "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "measured-run/README.md: expected one well-formed Tags line" in result.stderr, (
        result.stderr
    )
    assert "Traceback" not in result.stderr


def test_duplicate_cross_layer_ids_and_invalid_diagnostic_header(new_contribution):
    wiki, routes = new_contribution
    page = wiki / "tasks/diagnose/README.md"
    page.write_text("**Tags** broken")
    with pytest.raises(ValueError, match="tasks/diagnose/README.md: expected one well-formed"):
        validate_routes(routes, wiki)
    duplicate = wiki / "workflows/diagnose/README.md"
    duplicate.parent.mkdir(parents=True)
    duplicate.write_text(page.read_text())
    with pytest.raises(ValueError, match="duplicate entry ID diagnose"):
        validate_routes(routes, wiki)

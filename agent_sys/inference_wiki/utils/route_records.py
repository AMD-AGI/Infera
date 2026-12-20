"""Load, validate and index the Wiki's solution-owned routing records."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from check_wiki import entries

WIKI = Path(__file__).resolve().parents[1]
GRAPH = WIKI / "graph"
QUALITY_TAG = "unverified_by_experiment"
MISSING_HANDOFF_TAG = "evidence:handoff-missing"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_routes(wiki: Path = WIKI) -> dict[str, dict]:
    routes = {}
    for path in sorted((wiki / "graph/routes").glob("*.json")):
        route = read_json(path)
        if not isinstance(route, dict) or route.get("id") != path.stem:
            raise ValueError(f"{path}: relationship ID must match the filename")
        routes[path.stem] = route
    return routes


def entry_paths(wiki: Path, layers: tuple[str, ...]) -> dict[str, Path]:
    return {
        page.parent.name: page.relative_to(wiki)
        for layer in layers
        for page in entries(wiki, layer)
    }


def handoff_paths(wiki: Path = WIKI) -> dict[str, Path]:
    paths = entry_paths(wiki, ("handoffs",))
    aliases = {name.removeprefix("pdx-"): path for name, path in paths.items()}
    paths.update(aliases)
    if "misc" in paths:
        paths["tools"] = paths["misc"]
    return paths


def referenced_handoffs(route: dict) -> set[str]:
    identifiers = {item["handoff"] for item in route["experiences"] if item.get("handoff")}
    for source in route["sources"]:
        parts = Path(source.get("path", "")).parts
        if (
            len(parts) >= 4
            and parts[0] == "handoffs"
            and not parts[1].startswith("_")
            and parts[1] != "by-model"
        ):
            identifiers.add(parts[2])
    return identifiers


def validate_source(source: dict, wiki: Path) -> None:
    if "path" not in source:
        return
    target = (wiki / source["path"]).resolve()
    if not target.is_relative_to(wiki.resolve()) or not target.is_file():
        raise ValueError(f"unavailable public source: {source['path']}")


def validate_routes(routes: dict[str, dict], wiki: Path = WIKI) -> None:
    # Keep the schema independently usable by editors, contributors and CI.
    from jsonschema import Draft202012Validator, ValidationError

    validator = Draft202012Validator(read_json(wiki / "graph/route.schema.json"))
    tasks = entry_paths(wiki, ("tasks", "workflows"))
    handoffs = entry_paths(wiki, ("handoffs",))
    if not routes:
        raise ValueError("the shared graph contains no relationship records")

    cause_titles = {}
    solution_keys = set()
    for identifier, route in routes.items():
        try:
            validator.validate(route)
            if not route["experiences"] or QUALITY_TAG in route["tags"]:
                raise ValueError(
                    "public relationship requires experimentally qualified positive evidence"
                )
            cause = route["cause"]
            if cause_titles.setdefault(cause["id"], cause["title"]) != cause["title"]:
                raise ValueError(f"inconsistent title for cause {cause['id']}")
            solution = route["solution"]
            solution_key = (
                cause["id"],
                solution["task"],
                solution["action"],
                json.dumps(solution["parameters"], sort_keys=True),
            )
            if solution_key in solution_keys:
                raise ValueError("duplicate cause/action binding; reuse the existing relationship")
            solution_keys.add(solution_key)
            if route["solution"]["task"] not in tasks:
                raise ValueError(f"unknown action Task {route['solution']['task']}")
            diagnostic_tasks = [item["task"] for item in route["diagnostics"]]
            if missing := set(diagnostic_tasks) - tasks.keys():
                raise ValueError(f"unknown diagnostic Tasks {sorted(missing)}")
            if len(set(diagnostic_tasks)) != len(diagnostic_tasks):
                raise ValueError("combine observations for the same diagnostic Task")
            for source in route["sources"]:
                validate_source(source, wiki)
            if missing := referenced_handoffs(route) - handoffs.keys():
                raise ValueError(f"unknown canonical Handoffs {sorted(missing)}")
            experience_ids = set()
            missing_handoff = False
            for item in route["experiences"]:
                if item["score"] <= 0 or QUALITY_TAG in item.get("tags", []):
                    raise ValueError(
                        f"public experience {item['id']} must be a qualified positive result"
                    )
                if item["id"] in experience_ids:
                    raise ValueError(f"duplicate experience ID {item['id']}")
                experience_ids.add(item["id"])
                has_handoff = bool(item.get("handoff"))
                marked_missing = MISSING_HANDOFF_TAG in item.get("tags", [])
                if has_handoff and item["handoff"] not in handoffs:
                    raise ValueError(f"unknown Handoff {item['handoff']}")
                if has_handoff and marked_missing:
                    raise ValueError(
                        f"{item['id']}: missing Handoff conflicts with a direct Handoff reference"
                    )
                if not has_handoff and not marked_missing:
                    raise ValueError(
                        f"{item['id']}: source-only experience requires {MISSING_HANDOFF_TAG}"
                    )
                missing_handoff |= marked_missing
                validate_source(item["source"], wiki)
            if missing_handoff != (MISSING_HANDOFF_TAG in route["tags"]):
                raise ValueError("missing-Handoff tag must reflect the individual experiences")
        except (ValidationError, ValueError) as exc:
            raise ValueError(f"{identifier}: {exc}") from exc


def reverse_index(routes: dict[str, dict]) -> dict:
    by_cause = defaultdict(list)
    by_diagnostic = defaultdict(list)
    by_task = defaultdict(list)
    by_tag = defaultdict(list)
    by_handoff = defaultdict(list)
    for identifier, route in sorted(routes.items()):
        by_cause[route["cause"]["id"]].append(identifier)
        by_task[route["solution"]["task"]].append(identifier)
        for item in route["diagnostics"]:
            by_diagnostic[item["task"]].append(identifier)
        for tag in route["tags"]:
            by_tag[tag].append(identifier)
        for handoff in referenced_handoffs(route):
            by_handoff[handoff].append(identifier)

    return {
        "schema_version": 1,
        "routes": {key: f"graph/routes/{key}.json" for key in sorted(routes)},
        "by_cause": dict(sorted(by_cause.items())),
        "by_diagnostic_task": dict(sorted(by_diagnostic.items())),
        "by_solution_task": dict(sorted(by_task.items())),
        "by_handoff": dict(sorted(by_handoff.items())),
        "by_tag": dict(sorted(by_tag.items())),
    }


def index_text(routes: dict[str, dict]) -> str:
    return json.dumps(reverse_index(routes), indent=2, ensure_ascii=False) + "\n"


def handoff_index_text(wiki: Path = WIKI) -> str:
    groups = defaultdict(list)
    for page in entries(wiki, "handoffs"):
        groups[page.parent.parent.name].append(page)
    lines = [
        "# Canonical handoffs by model",
        "",
        "Generated from the canonical Handoff pages by `utils/route.py build-index`.",
        "",
    ]
    for model, pages in sorted(groups.items()):
        lines.extend(
            [
                f"## {model}",
                "",
                f"{len(pages)} recorded handoffs.",
                "",
                "| Handoff ID | Evidence | Purpose |",
                "| --- | --- | --- |",
            ]
        )
        for page in pages:
            text = page.read_text(encoding="utf-8")
            title = text.splitlines()[0].removeprefix("# ").replace("|", "\\|")
            purposes = ", ".join(re.findall(r"`main_propose:([a-z-]+)`", text.split("\n## ", 1)[0]))
            link = page.relative_to(wiki / "handoffs").as_posix()
            lines.append(f"| [`{page.parent.name}`]({link}) | {title} | {purposes} |")
        lines.append("")
    return "\n".join(lines)


def coverage_text(routes: dict[str, dict], wiki: Path = WIKI) -> str:
    collected = list(routes.values())
    experiences = [item for route in collected for item in route["experiences"]]
    route_models = Counter(
        tag for route in collected for tag in route["tags"] if tag.startswith("model:")
    )
    experience_models = Counter(
        tag for item in experiences for tag in item.get("tags", []) if tag.startswith("model:")
    )
    tasks = entries(wiki, "tasks")
    native = sum((page.parent / "main.yaml.in").is_file() for page in tasks)
    lines = [
        "# Graph and source coverage",
        "",
        "Generated from the published relationship records and source-disposition ledgers by `utils/route.py build-index`.",
        "",
        "| Record | Count |",
        "| --- | ---: |",
        f"| Canonical Handoffs | {len(entries(wiki, 'handoffs'))} |",
        f"| Native Tasks | {native} |",
        f"| Tool Tasks | {len(tasks) - native} |",
        f"| Workflows | {len(entries(wiki, 'workflows'))} |",
        f"| Cause/solution relationships | {len(collected)} |",
        f"| Distinct causes | {len({route['cause']['id'] for route in collected})} |",
        f"| Individual admitted positive experience ratings | {len(experiences)} |",
        f"| Qualified experiences with missing Handoff | {sum(MISSING_HANDOFF_TAG in item.get('tags', []) for item in experiences)} |",
        "",
        "## Model context",
        "",
        "| Model tag | Relationships | Rated experiences |",
        "| --- | ---: | ---: |",
    ]
    for tag in sorted(route_models.keys() | experience_models.keys()):
        lines.append(f"| `{tag}` | {route_models[tag]} | {experience_models[tag]} |")
    lines.extend(
        [
            "",
            "A relationship or experience can cover multiple model contexts. The per-model counts can therefore overlap. Each score refers to one recorded practice.",
            "",
            "## Reviewed source material",
            "",
            "| Ledger | Records | Connected to routes | Diagnostic or supporting observations | Duplicate evidence | Held |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for path in sorted((wiki / "graph/source-coverage").glob("*.json")):
        rows = read_json(path)["records"]
        counts = Counter(row["disposition"] for row in rows)
        lines.append(
            f"| [{path.stem}](source-coverage/{path.name}) | {len(rows)} | {counts['route']} | {counts['observation']} | {counts['duplicate']} | {counts['held']} |"
        )
    lines.extend(
        [
            "",
            "Read the [source review and migration notes](source-coverage/README.md) and the [source inventory](../workflows/reference/reviewed-evidence.md) for the provenance and adoption decisions. The [release exclusion table](../review/excluded-optimizations.zh-CN.md) records the omitted optimization and experiment identities and disposition reasons.",
            "",
        ]
    )
    return "\n".join(lines)


def select(
    routes: dict[str, dict],
    *,
    causes: Sequence[str] = (),
    tags: Sequence[str] = (),
    diagnostic: str | None = None,
    handoff: str | None = None,
    query: str = "",
) -> list[dict]:
    """Return every eligible relationship, in stable ID order."""
    required = set(tags)
    selected = []
    for route in routes.values():
        if causes and route["cause"]["id"] not in causes:
            continue
        if not required <= set(route["tags"]):
            continue
        if diagnostic and diagnostic not in {item["task"] for item in route["diagnostics"]}:
            continue
        if handoff and handoff.removeprefix("pdx-") not in {
            item.removeprefix("pdx-") for item in referenced_handoffs(route)
        }:
            continue
        if query and query.casefold() not in json.dumps(route, ensure_ascii=False).casefold():
            continue
        selected.append(route)
    return selected


def validate_coverage(routes: dict[str, dict], wiki: Path = WIKI) -> int:
    """Check the source-disposition ledger separately from the routing data."""
    total = 0
    seen = set()
    ledger_records = {}
    for path in sorted((wiki / "graph/source-coverage").glob("*.json")):
        ledger = read_json(path)
        records = ledger["records"]
        ledger_records[path.relative_to(wiki).as_posix()] = {
            record["id"]: record for record in records
        }
        counts = Counter(record["disposition"] for record in records)
        if "disposition_counts" in ledger and ledger["disposition_counts"] != dict(counts):
            raise ValueError(f"{path.name}: stale disposition counts")
        for record in records:
            identifier = record["id"]
            if identifier in seen:
                raise ValueError(f"{path.name}: duplicate source ID {identifier}")
            seen.add(identifier)
            disposition = record["disposition"]
            related = record["routes"]
            if disposition not in {"route", "observation", "duplicate", "held"}:
                raise ValueError(f"{path.name}: invalid disposition for {identifier}")
            if disposition == "route" and not related:
                raise ValueError(f"{path.name}: route disposition without routes for {identifier}")
            if missing := set(related) - routes.keys():
                raise ValueError(
                    f"{path.name}: {identifier} refers to unknown routes {sorted(missing)}"
                )
            validate_source(record["source"], wiki)
        total += len(records)

    for identifier, route in routes.items():
        sources = route["sources"] + [item["source"] for item in route["experiences"]]
        for source in sources:
            path = source.get("path")
            if path not in ledger_records:
                continue
            record = ledger_records[path].get(source["locator"])
            if record is None:
                raise ValueError(
                    f"{identifier}: unknown source ledger locator {path}#{source['locator']}"
                )
            if record["disposition"] == "route" and identifier not in record["routes"]:
                raise ValueError(
                    f"{identifier}: source ledger record {source['locator']} has no matching relationship"
                )
    validate_missing_handoffs(routes, wiki)
    return total


def validate_missing_handoffs(routes: dict[str, dict], wiki: Path = WIKI) -> None:
    """Keep the recovery inventory in sync with qualified, tagged experiences."""
    experiences = {
        (identifier, item["id"]): item
        for identifier, route in routes.items()
        for item in route["experiences"]
        if MISSING_HANDOFF_TAG in item.get("tags", [])
    }
    path = wiki / "graph/missing-handoffs.json"
    if not path.is_file():
        if experiences:
            raise ValueError(
                "qualified missing-Handoff experiences require graph/missing-handoffs.json"
            )
        return
    inventory = read_json(path)
    if (
        not isinstance(inventory, dict)
        or inventory.get("schema_version") != 1
        or not isinstance(inventory.get("records"), list)
    ):
        raise ValueError(f"{path}: invalid recovery inventory format")

    recorded = set()
    for record in inventory["records"]:
        if not isinstance(record, dict):
            raise ValueError(f"{path}: recovery records must be objects")
        relationship, experience = record.get("relationship"), record.get("experience")
        if not isinstance(relationship, str) or not isinstance(experience, str):
            raise ValueError(f"{path}: recovery record requires relationship and experience IDs")
        key = (relationship, experience)
        if key in recorded or key not in experiences:
            raise ValueError(f"{path}: duplicate or untagged missing-Handoff experience {key}")
        recorded.add(key)
        source = experiences[key]["source"]
        if record.get("source") != source:
            raise ValueError(f"{path}: recovery source mismatch for {key}")
        if not isinstance(record.get("run"), str) or not record["run"].strip():
            raise ValueError(f"{path}: missing original run identity for {key}")
        for field in ("missing", "checked"):
            values = record.get(field)
            if (
                not isinstance(values, list)
                or not values
                or any(not isinstance(value, str) or not value.strip() for value in values)
            ):
                raise ValueError(f"{path}: incomplete {field} evidence inventory for {key}")
    if pending := experiences.keys() - recorded:
        raise ValueError(f"{path}: missing recovery records for {sorted(pending)}")

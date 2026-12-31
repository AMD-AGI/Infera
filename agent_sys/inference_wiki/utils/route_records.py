# SPDX-License-Identifier: Apache-2.0
"""Load, validate and index the Wiki's solution-owned routing records."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from check_wiki import entries, page_tags, sections, validate_tags

WIKI = Path(__file__).resolve().parents[1]
GRAPH = WIKI / "graph"
QUALITY_TAG = "unverified_by_experiment"
MISSING_HANDOFF_TAG = "evidence:handoff-missing"
# A Knowledge row alias names the PR and the row ID within its review, such as pr23-DC9.
KNOWLEDGE_ALIAS = re.compile(r"pr[1-9][0-9]*-[A-Z]+[0-9]+[a-z]?")
# Route-level deployment context must be supported by at least one rated experience.
CONTEXT_DIMENSIONS = ("layout", "scope", "workload")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_fields(record, fields: tuple[str, ...]) -> bool:
    return isinstance(record, dict) and all(
        isinstance(record.get(key), str) and record[key].strip() for key in fields
    )


def load_routes(wiki: Path = WIKI) -> dict[str, dict]:
    routes = {}
    for path in sorted((wiki / "graph/routes").glob("*.json")):
        route = read_json(path)
        if not isinstance(route, dict) or route.get("id") != path.stem:
            raise ValueError(f"{path}: relationship ID must match the filename")
        routes[path.stem] = route
    return routes


def entry_paths(wiki: Path, layers: tuple[str, ...]) -> dict[str, Path]:
    paths = {}
    for layer in layers:
        for page in entries(wiki, layer):
            key = page.parent.name
            if key in paths:
                raise ValueError(
                    f"duplicate entry ID {key}: {paths[key]} and {page.relative_to(wiki)}"
                )
            paths[key] = page.relative_to(wiki)
    return paths


def handoff_paths(wiki: Path = WIKI) -> dict[str, Path]:
    paths = entry_paths(wiki, ("handoffs",))
    aliases = {name.removeprefix("pdx-"): path for name, path in paths.items()}
    paths.update(aliases)
    if "misc" in paths:
        paths["tools"] = paths["misc"]
    return paths


def handoff_query(identifier: str) -> str:
    return identifier.removeprefix("handoff:").removeprefix("pdx:")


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
    if target.suffix == ".md":
        if source["locator"] not in sections(target.read_text(encoding="utf-8")):
            raise ValueError(f"unknown source heading: {source['path']}#{source['locator']}")
    elif target.suffix == ".json" and target.parent != (wiki / "graph/source-coverage").resolve():
        payload = read_json(target)
        if (
            isinstance(payload, dict)
            and "run_id" in payload
            and payload["run_id"] != source["locator"]
        ):
            raise ValueError(f"unknown source run: {source['path']}#{source['locator']}")


def validate_original_files(record: dict, handoffs: set[str]) -> None:
    """Verify references in a multi-file experiment, including redacted paths."""
    key = record["id"]
    provenance = record["provenance"]
    files = provenance["source_files"]
    runs = provenance.get("run_ids")
    if (
        not isinstance(runs, list)
        or not runs
        or not all(isinstance(run, str) and run.strip() for run in runs)
        or len(set(runs)) != len(runs)
    ):
        raise ValueError(f"{key}: original experiment requires run IDs")
    aliases = provenance.get("source_records")
    if (
        not isinstance(aliases, list)
        or not all(isinstance(alias, str) and KNOWLEDGE_ALIAS.fullmatch(alias) for alias in aliases)
        or len(set(aliases)) != len(aliases)
    ):
        raise ValueError(f"{key}: expected unique Knowledge source aliases such as pr23-DC9")
    if not isinstance(files, list) or not files:
        raise ValueError(f"{key}: expected original source files")
    for item in files:
        if not text_fields(item, ("path", "revision", "sha256", "lines")):
            raise ValueError(f"{key}: incomplete original file identity")
        path = Path(item["path"])
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != item["path"]
            or "\\" in item["path"]
        ):
            raise ValueError(f"{key}: expected a repository-relative original file path")
        if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", item["revision"]):
            raise ValueError(f"{key}: invalid original source revision")
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError(f"{key}: invalid original file digest")
        # A redacted path is only an alias. It publishes no path digest, because a digest
        # of a short host, cluster or job name is reversed by enumerating candidates. The
        # custodian resolves the alias by its content digest at the recorded revision.
        redacted = item.get("path_redacted", False)
        if type(redacted) is not bool or (
            "path_sha256" in item
            if redacted
            else item.get("path_sha256") != hashlib.sha256(item["path"].encode()).hexdigest()
        ):
            raise ValueError(
                f"{key}: original path digest or redaction flag mismatch; "
                "a redacted alias omits path_sha256"
            )

    if not text_fields(record, ("description", "context", "comparator", "quality_evidence")):
        raise ValueError(f"{key}: incomplete original experiment scope")
    status = provenance.get("handoff_status")
    if status not in ("canonical", "reconstructable", "missing"):
        raise ValueError(f"{key}: unknown original Handoff status")
    if status == "missing":
        if "handoff" in record:
            raise ValueError(f"{key}: missing record also declares a Handoff")
    elif not text_fields(record, ("handoff",)) or record["handoff"] not in handoffs:
        raise ValueError(f"{key}: missing or unknown experiment Handoff")


def validate_provenance(record: dict, wiki: Path, handoffs: set[str]) -> None:
    """Require an original revision or digest-backed source identity."""
    provenance = record.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError(f"{record['id']}: invalid source provenance")
    if "source_files" in provenance:
        validate_original_files(record, handoffs)
    source_forms = (
        ("path", "revision", "sha256", "row_id"),
        ("knowledge_source_path", "knowledge_source_revision", "knowledge_source_sha256"),
        ("source_path", "source_sha256", "packup", "run_id"),
        ("source_manifest", "original_handoff_id", "public_file_sha256"),
    )
    if "source_files" not in provenance and not any(
        text_fields(provenance, form) for form in source_forms
    ):
        raise ValueError(f"{record['id']}: source provenance requires an original source identity")
    for key in ("sha256", "knowledge_source_sha256", "source_sha256", "public_file_sha256"):
        if key in provenance and (
            not isinstance(provenance[key], str)
            or not re.fullmatch(r"[0-9a-f]{64}", provenance[key])
        ):
            raise ValueError(f"{record['id']}: invalid source digest {key}")
    for key in ("revision", "knowledge_source_revision"):
        if key in provenance and (
            not isinstance(provenance[key], str)
            or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", provenance[key])
        ):
            raise ValueError(f"{record['id']}: invalid source revision {key}")
    for key in ("path", "knowledge_source_path", "source_path", "source_manifest"):
        if key in provenance:
            if not text_fields(provenance, (key,)):
                raise ValueError(f"{record['id']}: source provenance requires {key}")
            name = Path(provenance[key])
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"{record['id']}: source provenance requires relative {key}")
    if "source_manifest" in provenance:
        manifest = (wiki / provenance["source_manifest"]).resolve()
        if not manifest.is_relative_to(wiki.resolve()) or not manifest.is_file():
            raise ValueError(f"{record['id']}: unresolved source manifest")


def validate_routes(routes: dict[str, dict], wiki: Path = WIKI) -> None:
    # Keep the schema independently usable by editors, contributors and CI.
    from jsonschema import Draft202012Validator, ValidationError

    validator = Draft202012Validator(read_json(wiki / "graph/route.schema.json"))
    tasks = entry_paths(wiki, ("tasks", "workflows"))
    diagnostic_ids = {
        identifier
        for identifier, path in tasks.items()
        if "role:diagnostic" in page_tags(wiki / path)
    }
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
            validate_tags(route["tags"], {"scope"})
            cause = route["cause"]
            if cause_titles.setdefault(cause["id"], cause["title"]) != cause["title"]:
                raise ValueError(f"inconsistent title for cause {cause['id']}")
            solution = route["solution"]
            parameters = dict(solution["parameters"])
            if "qualified_experience_ids" in parameters:
                qualified_ids = parameters.pop("qualified_experience_ids")
                if qualified_ids != [item["id"] for item in route["experiences"]]:
                    raise ValueError(
                        "qualified_experience_ids must match the relationship experiences"
                    )
            solution_key = (
                cause["id"],
                solution["task"],
                solution["action"],
                json.dumps(parameters, sort_keys=True),
            )
            if solution_key in solution_keys:
                raise ValueError("duplicate cause/action binding; reuse the existing relationship")
            solution_keys.add(solution_key)
            if route["solution"]["task"] not in tasks:
                raise ValueError(f"unknown action Task {route['solution']['task']}")
            diagnostic_tasks = [item["task"] for item in route["diagnostics"]]
            if missing := set(diagnostic_tasks) - diagnostic_ids:
                raise ValueError(f"unknown Tasks or missing role:diagnostic {sorted(missing)}")
            if len(set(diagnostic_tasks)) != len(diagnostic_tasks):
                raise ValueError("combine observations for the same diagnostic Task")
            for source in route["sources"]:
                validate_source(source, wiki)
            if missing := referenced_handoffs(route) - handoffs.keys():
                raise ValueError(f"unknown canonical Handoffs {sorted(missing)}")
            experience_ids = set()
            missing_handoff = False
            for item in route["experiences"]:
                if type(item["score"]) is not int:
                    raise ValueError(f"experience {item['id']} requires an integer score")
                if item["score"] <= 0 or QUALITY_TAG in item.get("tags", []):
                    raise ValueError(
                        f"public experience {item['id']} must be a qualified positive result"
                    )
                if item["id"] in experience_ids:
                    raise ValueError(f"duplicate experience ID {item['id']}")
                experience_ids.add(item["id"])
                validate_tags(item.get("tags", []))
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
            rated = {tag for item in route["experiences"] for tag in item.get("tags", [])}
            if unsupported := sorted(
                tag
                for tag in route["tags"]
                if tag.split(":", 1)[0] in CONTEXT_DIMENSIONS and tag not in rated
            ):
                raise ValueError(f"route context tags without a rated experience: {unsupported}")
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
            tags = page_tags(page)
            purposes = ", ".join(
                dict.fromkeys(
                    tag.removeprefix("main_propose:")
                    for tag in tags
                    if tag.startswith("main_propose:")
                )
            )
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
            "Read the [source review and migration notes](source-coverage/README.md) and the [source inventory](../workflows/reference/reviewed-evidence.md) for the provenance and adoption decisions.",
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
        if handoff and handoff_query(handoff).removeprefix("pdx-") not in {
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
    handoffs = set(entry_paths(wiki, ("handoffs",)))
    ledger_records = {}
    original_runs = {}
    declared_handoffs = {}
    qualified = defaultdict(list)
    experiences = {
        (identifier, item["id"]): item
        for identifier, route in routes.items()
        for item in route["experiences"]
    }
    for path in sorted((wiki / "graph/source-coverage").glob("*.json")):
        ledger = read_json(path)
        if not isinstance(ledger, dict) or not isinstance(ledger.get("records"), list):
            raise ValueError(f"{path.name}: expected a source records array")
        records = ledger["records"]
        for record in records:
            if not text_fields(record, ("id", "disposition")):
                raise ValueError(f"{path.name}: expected source record ID and disposition")
            identifier = record["id"]
            if identifier in seen:
                raise ValueError(f"{path.name}: duplicate source ID {identifier}")
            seen.add(identifier)
            disposition = record["disposition"]
            related = record.get("routes")
            if not isinstance(related, list) or not all(
                isinstance(item, str) and item for item in related
            ):
                raise ValueError(f"{path.name}: {identifier} requires a list of route IDs")
            if disposition not in {"route", "observation", "duplicate", "held"}:
                raise ValueError(f"{path.name}: invalid disposition for {identifier}")
            if disposition == "route" and not related:
                raise ValueError(f"{path.name}: route disposition without routes for {identifier}")
            if missing := set(related) - routes.keys():
                raise ValueError(
                    f"{path.name}: {identifier} refers to unknown routes {sorted(missing)}"
                )
            validate_provenance(record, wiki, handoffs)
            if declared := record.get("handoff") or record.get("provenance", {}).get(
                "original_handoff_id"
            ):
                declared_handoffs[(path.relative_to(wiki).as_posix(), identifier)] = declared
            source = record.get("source")
            if not text_fields(source, ("locator", "description")) or not (
                ("path" in source) != ("url" in source)
                and (text_fields(source, ("path",)) or text_fields(source, ("url",)))
            ):
                raise ValueError(
                    f"{path.name}: {identifier} requires a source path or URL and locator"
                )
            validate_source(source, wiki)
            if "source_files" in record.get("provenance", {}):
                identity = (path.relative_to(wiki).as_posix(), identifier)
                if (source.get("path"), source["locator"]) != identity:
                    raise ValueError(
                        f"{path.name}: mismatched experiment identity for {identifier}"
                    )
                original_runs[identity] = record["provenance"]["run_ids"]
            run_id = record.get("provenance", {}).get("run_id")
            if run_id is not None and record["source"]["locator"] != run_id:
                raise ValueError(f"{path.name}: {identifier} has mismatched source run identity")
            selected = record.get("experiences", [])
            observations = record.get("accepted_observations", [])
            if not isinstance(selected, list) or not all(
                isinstance(item, str) and item for item in selected
            ):
                raise ValueError(f"{path.name}: {identifier} requires a list of experience IDs")
            if not isinstance(observations, list) or not all(
                text_fields(item, ("experience", "result", "context")) for item in observations
            ):
                raise ValueError(f"{path.name}: {identifier} has invalid accepted observations")
            if disposition != "route":
                if selected or observations:
                    raise ValueError(
                        f"{path.name}: {identifier} has positive experiences outside a route disposition"
                    )
                continue
            observation_ids = [item["experience"] for item in observations]
            if (
                not selected
                or len(set(selected)) != len(selected)
                or sorted(selected) != sorted(observation_ids)
            ):
                raise ValueError(
                    f"{path.name}: {identifier} must identify its accepted experiences"
                )
            matched = set()
            for route_id in related:
                route_experiences = [
                    (route_id, item) for item in selected if (route_id, item) in experiences
                ]
                if not route_experiences:
                    raise ValueError(
                        f"{path.name}: {identifier} has no accepted experience for {route_id}"
                    )
                identities = {
                    (path.relative_to(wiki).as_posix(), identifier),
                    (
                        record["source"].get("path", record["source"].get("url")),
                        record["source"]["locator"],
                    ),
                }
                route = routes[route_id]
                citations = route["sources"] + [item["source"] for item in route["experiences"]]
                if not identities & {
                    (item.get("path", item.get("url")), item["locator"]) for item in citations
                }:
                    raise ValueError(f"{path.name}: {identifier} is not cited by {route_id}")
                for key in route_experiences:
                    matched.add(key[1])
                    item = experiences[key]
                    observation = next(row for row in observations if row["experience"] == key[1])
                    if (
                        observation["result"] != item["description"]
                        or observation["context"] != item["context"]
                    ):
                        raise ValueError(
                            f"{path.name}: accepted result or context differs for {key[1]}"
                        )
                    original_handoff = record.get("provenance", {}).get("original_handoff_id")
                    if original_handoff and original_handoff != item.get("handoff"):
                        raise ValueError(f"{path.name}: mismatched Handoff for {key[1]}")
                    if "source_files" in record.get("provenance", {}):
                        # A bundled source can retain an adjacent diagnostic Handoff
                        # even when the exact deployment for this rating is missing.
                        if not text_fields(observation, ("quality_evidence",)):
                            raise ValueError(f"{identifier}: missing quality evidence for {key[1]}")
                        if observation.get("handoff") != item.get("handoff") or (
                            item.get("handoff") and record.get("handoff") != item["handoff"]
                        ):
                            raise ValueError(f"{identifier}: wrong original Handoff for {key[1]}")
                    qualified[key].extend(identities)
            if matched != set(selected):
                raise ValueError(
                    f"{path.name}: {identifier} refers to unknown experiences {sorted(set(selected) - matched)}"
                )
        ledger_records[path.relative_to(wiki).as_posix()] = {
            record["id"]: record for record in records
        }
        counts = Counter(record["disposition"] for record in records)
        if "disposition_counts" in ledger and ledger["disposition_counts"] != dict(counts):
            raise ValueError(f"{path.name}: stale disposition counts")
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
            if record["disposition"] == "held":
                raise ValueError(f"{identifier}: cites a held source {source['locator']}")
            if record["disposition"] == "route" and identifier not in record["routes"]:
                raise ValueError(
                    f"{identifier}: source ledger record {source['locator']} has no matching relationship"
                )
        for item in route["experiences"]:
            source = item["source"]
            if source.get("path") in ledger_records:
                record = ledger_records[source["path"]][source["locator"]]
                if record["disposition"] != "route" or item["id"] not in record.get(
                    "experiences", []
                ):
                    raise ValueError(
                        f"{identifier}: experience {item['id']} cites a source without qualified route evidence"
                    )
            identity = (source.get("path", source.get("url")), source["locator"])
            if identity not in qualified[(identifier, item["id"])]:
                raise ValueError(
                    f"{identifier}: experience {item['id']} has no matching qualified source ledger record"
                )
    validate_missing_handoffs(routes, wiki, original_runs, declared_handoffs)
    return total


def validate_missing_handoffs(
    routes: dict[str, dict],
    wiki: Path = WIKI,
    original_runs: dict[tuple[str, str], list[str]] | None = None,
    declared_handoffs: dict[tuple[str, str], str] | None = None,
) -> None:
    """Keep the recovery inventory in sync with qualified, tagged experiences.

    When the cited source record declares a Handoff, the inventory entry names that
    Handoff under ``declared_handoff`` and states why it does not cover the experience;
    otherwise the experience must link the Handoff instead.
    """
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
        or type(inventory.get("schema_version")) is not int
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
        identity = (source.get("path"), source["locator"])
        if original_runs and identity in original_runs:
            if record["run"] != ", ".join(original_runs[identity]):
                raise ValueError(f"{path}: recovery run mismatch for {key}")
        if declared_handoffs is not None:
            declared = declared_handoffs.get(identity)
            note = record.get("declared_handoff")
            if declared and not (
                isinstance(note, dict)
                and set(note) == {"handoff", "reason"}
                and note["handoff"] == declared
                and text_fields(note, ("reason",))
            ):
                raise ValueError(
                    f"{path}: {key} cites a source that declares Handoff {declared}; link it "
                    "or state in declared_handoff why it does not cover the experience"
                )
            if note is not None and not declared:
                raise ValueError(f"{path}: {key} names a Handoff its source does not declare")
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

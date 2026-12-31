"""Keep the Wiki's lookup output and native Task sources navigable.

* ``route.py show`` prints the recovery inventory record of every experience tagged
  ``evidence:handoff-missing``, so an agent reading the relationship finds the original
  run, the missing material and the locations already checked.
* Task and Workflow pages keep ``## References`` as their last section, as the templates
  order them, so procedure text is not appended after the references.
* A Task's scaffold plan embeds the same leaf brief that the Task ships, so regenerating
  the package from the plan keeps the current guidance.
"""

import contextlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

import route  # noqa: E402
from route_records import load_routes  # noqa: E402

INVENTORY = WIKI / "graph/missing-handoffs.json"
EXPERIENCE = re.compile(r"^  [+-]\d\S*  (\S+)  ")


def recovery_lines(record: dict) -> list[str]:
    return [
        "    Recovery record: graph/missing-handoffs.json",
        f"      Original run: {record['run']}",
        *(f"      Missing: {value}" for value in record["missing"]),
        *(f"      Checked: {value}" for value in record["checked"]),
    ]


def experience_blocks(relationship: dict) -> dict[str, list[str]]:
    """Split ``route.py show`` text output into the lines printed for each experience."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        route.describe(relationship)
    lines = output.getvalue().splitlines()
    blocks, current = {}, None
    for line in lines[lines.index("Individual experiences:") + 1 :]:
        if match := EXPERIENCE.match(line):
            current = blocks.setdefault(match[1], [])
        current.append(line)
    return blocks


def test_show_prints_each_recovery_record_with_its_experience():
    records = json.loads(INVENTORY.read_text(encoding="utf-8"))["records"]
    assert records
    expected = {(item["relationship"], item["experience"]): item for item in records}
    routes = load_routes(WIKI)
    for identifier in sorted({relationship for relationship, _ in expected}):
        blocks = experience_blocks(routes[identifier])
        assert set(blocks) == {item["id"] for item in routes[identifier]["experiences"]}
        for experience, block in blocks.items():
            record = expected.get((identifier, experience))
            if record is None:
                assert not any("Recovery record:" in line for line in block), experience
                continue
            wanted = recovery_lines(record)
            start = block.index(wanted[0])
            assert block[start : start + len(wanted)] == wanted, (identifier, experience)


def test_show_command_points_to_the_recovery_inventory():
    record = json.loads(INVENTORY.read_text(encoding="utf-8"))["records"][0]
    result = subprocess.run(
        [sys.executable, "-B", str(WIKI / "utils/route.py"), "show", record["relationship"]],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Recovery record: graph/missing-handoffs.json" in result.stdout
    assert f"Original run: {record['run']}" in result.stdout


def headings(text: str) -> list[str]:
    found, fence = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        elif not fence and re.match(r"#{1,6} ", line):
            found.append(line)
    return found


def test_task_and_workflow_pages_end_with_references():
    pages = sorted(WIKI.glob("tasks/*/README.md")) + sorted(WIKI.glob("workflows/*/README.md"))
    assert pages
    for page in pages:
        found = headings(page.read_text(encoding="utf-8"))
        if "## References" in found:
            assert found[-1] == "## References", (page.relative_to(WIKI), found[-3:])


def test_scaffold_plans_embed_the_shipped_leaf_briefs():
    plans = sorted(WIKI.glob("tasks/*/plan.task.yaml.txt"))
    assert plans
    for plan_path in plans:
        plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
        for task in plan["tasks"]:
            leaf = plan_path.parent / "assets" / f"{task['name']}.task" / "readme.md"
            # The scaffolder writes str(readme).rstrip() + "\n" as the leaf brief.
            expected = str(task["readme"]).rstrip() + "\n"
            assert leaf.read_text(encoding="utf-8") == expected, leaf.relative_to(WIKI)

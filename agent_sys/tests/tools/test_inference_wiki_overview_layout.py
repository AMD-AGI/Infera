"""The overview diagram keeps every Handoff label readable when a relationship cites many.

The current Graph cites at most four Handoffs per relationship. A scratch copy of the
files overview/render.py reads gives two relationships of one cause 12 and 6 Handoffs,
renders both SVGs and checks the geometry of the Handoff points.
"""

import itertools
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
NS = {"s": "http://www.w3.org/2000/svg"}
PANELS = (42, 1148)
PANEL_W = 1088
# Advance width per em of DejaVu Sans Bold, rounded up: "H" 0.837, digits 0.696.
H_EM, DIGIT_EM = 0.85, 0.70
EVIDENCE = {
    "relationships.svg": "Experience evidence: ",
    "relationships.zh-CN.svg": "实战证据：",
}
RENDER_INPUTS = (
    "overview/render.py",
    "utils/check_wiki.py",
    "tasks/*/README.md",
    "workflows/*/README.md",
    "workflows/*/task-links.json",
    "handoffs/*/*/README.md",
    "graph/routes/*.json",
    "graph/source-coverage/*.json",
)


def scratch_wiki(root: Path) -> Path:
    for pattern in RENDER_INPUTS:
        for source in WIKI.glob(pattern):
            target = root / source.relative_to(WIKI)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    return root


def handoff_rows(svg: Path, evidence: str) -> dict:
    """Map each relationship to its point and its Handoffs' (backing box, label x, label)."""
    elements = list(ET.parse(svg).getroot().find("s:g", NS))
    rows, route = {}, None
    for previous, element in zip(elements, elements[1:]):
        if element.tag != f"{{{NS['s']}}}a":
            continue
        if "data-cause" in element.attrib:
            route = None
        if "data-route" in element.attrib:
            route = element.attrib["data-route"]
            circle = element.find("s:circle", NS)
            rows[route] = (float(circle.attrib["cx"]), float(circle.attrib["cy"]), [])
        elif route and element.find("s:title", NS).text.startswith(evidence):
            assert previous.tag == f"{{{NS['s']}}}rect"
            box = tuple(float(previous.attrib[key]) for key in ("x", "y", "width", "height"))
            label = element.find("s:text", NS)
            rows[route][2].append((box, float(label.attrib["x"]), label.text))
    return rows


def inside(box, outer):
    x, y, w, h = box
    ox, oy, ow, oh = outer
    return ox <= x and x + w <= ox + ow and oy <= y and y + h <= oy + oh


def overlap(a, b):
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def test_many_handoffs_wrap_without_covering_labels(tmp_path):
    wiki = scratch_wiki(tmp_path / "wiki")
    handoffs = sorted(
        page.parent.name
        for page in (wiki / "handoffs").glob("*/*/README.md")
        if not page.parts[-3].startswith("_") and page.parts[-3] != "by-model"
    )
    routes = {}
    for path in (wiki / "graph/routes").glob("*.json"):
        route = json.loads(path.read_text(encoding="utf-8"))
        routes.setdefault(route["cause"]["id"], []).append((route["id"], path))
    # Two relationships of one cause, so the row after a wrapped row is checked too.
    (first, first_path), (second, second_path) = next(
        sorted(group)[:2] for _, group in sorted(routes.items()) if len(group) > 1
    )
    cited = {first: 12, second: 6}
    for route_id, path in ((first, first_path), (second, second_path)):
        route = json.loads(path.read_text(encoding="utf-8"))
        route["experiences"] = [
            {"id": f"layout-{index}", "score": 1, "handoff": name}
            for index, name in enumerate(handoffs[: cited[route_id]])
        ]
        path.write_text(json.dumps(route, indent=2) + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", str(wiki / "overview/render.py")],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    for name, evidence in EVIDENCE.items():
        svg = wiki / "overview" / name
        rows = handoff_rows(svg, evidence)
        for route_id, count in cited.items():
            points = rows[route_id][2]
            assert len(points) == count, (name, route_id)
            assert len({box[1] for box, _, _ in points}) == -(-count // 5), (name, route_id)
        groups = [
            tuple(float(rect.attrib[key]) for key in ("x", "y", "width", "height"))
            for rect in ET.parse(svg).getroot().iter(f"{{{NS['s']}}}rect")
            if rect.attrib.get("stroke") == "#d9e2ea"
        ]
        boxes = [box for _, _, points in rows.values() for box, _, _ in points]
        for a, b in itertools.combinations(boxes, 2):
            assert not overlap(a, b), (name, a, b)
        for _, _, points in rows.values():
            for box, label_x, label in points:
                width = 11 * (H_EM + DIGIT_EM * (len(label) - 1))
                assert label_x + width <= box[0] + box[2], (name, label, box)
                panel = max(x for x in PANELS if x <= box[0])
                assert box[0] + box[2] <= panel + PANEL_W, (name, label, box)
                assert any(inside(box, group) for group in groups), (name, label, box)
        # Each row's Handoffs end above the next relationship row of the same column.
        for column in PANELS:
            ordered = sorted(
                (y, points) for x, y, points in rows.values() if column <= x < column + PANEL_W
            )
            for (_, points), (next_y, _) in zip(ordered, ordered[1:]):
                if points:
                    assert max(box[1] + box[3] for box, _, _ in points) <= next_y - 10, name

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render the overview diagrams from the current Wiki, without duplicating its data model."""

from __future__ import annotations

import argparse
import collections
import html
import json
import pathlib
import sys
import unicodedata
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--check", action="store_true", help="Compare existing overview files without rewriting."
)
args = parser.parse_args()
wiki = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(wiki / "utils"))
from check_wiki import entries, page_tags, related_targets, sections  # noqa: E402

out = wiki / "overview"
by_layer = {layer: entries(wiki, layer) for layer in ("tasks", "workflows", "handoffs")}
pages = {p: p.read_text(encoding="utf-8") for layer in by_layer.values() for p in layer}
docs = {p: sections(s) for p, s in pages.items()}
tags = {p: collections.defaultdict(list) for p in pages}
for p, s in pages.items():
    try:
        header = page_tags(p)
    except ValueError as exc:
        parser.error(str(exc))
    for tag in header:
        key, value = tag.split(":", 1)
        tags[p][key].append(value)


def title(p):
    return pages[p].splitlines()[0].removeprefix("# ")


def code_map(layer, prefix, width=2):
    return {p: f"{prefix}{i:0{width}d}" for i, p in enumerate(by_layer[layer], 1)}


tc = code_map("tasks", "T")
wc = code_map("workflows", "W")
hc = code_map("handoffs", "H", 3)
tids = {p.parent.name: p for p in tc}
hids = {p.parent.name.removeprefix("pdx-"): p for p in hc}
assert len(hids) == len(hc)
tp = {p.resolve(): p for p in tc}
hp = {p.resolve(): p for p in hc}
gh = {}
wt = {}
for p in [*tc, *wc]:
    examples = related_targets(p, docs[p]["Examples and handoffs"])
    gh[p] = sorted({hp[x] for x in examples if x in hp}, key=hc.get)
    if p in wc:
        step_links = json.loads((p.parent / "task-links.json").read_text())
        wt[p] = sorted(set(tids[x] for step in step_links.values() for x in step), key=tc.get)

routes = sorted(
    (json.loads(p.read_text()) for p in (wiki / "graph/routes").glob("*.json")),
    key=lambda r: (r["cause"]["id"], r["id"]),
)
rc = {r["id"]: f"R{i:03d}" for i, r in enumerate(routes, 1)}
groups = collections.defaultdict(list)
for r in routes:
    groups[r["cause"]["id"]].append(r)
cc = {cid: f"C{i:03d}" for i, cid in enumerate(groups, 1)}
rating = collections.Counter(e["score"] for r in routes for e in r["experiences"])
hmodels = collections.defaultdict(list)
for p in hc:
    hmodels[p.parent.parent.name].append(p)


def evidence(r):
    return sorted(
        {hids[e["handoff"].removeprefix("pdx-")] for e in r["experiences"] if e.get("handoff")},
        key=hc.get,
    )


def route_path(r):
    return wiki / "graph/routes" / (r["id"] + ".json")


cov_total = sum(
    len(json.loads(p.read_text())["records"])
    for p in (wiki / "graph/source-coverage").glob("*.json")
)
direct_handoffs = {h for hs in gh.values() for h in hs}
route_handoffs = {h for r in routes for h in evidence(r)}
standalone_handoffs = set(hc) - direct_handoffs - route_handoffs
tool = sum("tool" in tags[p]["kind"] for p in tc)


def rel(p):
    return "../" + p.relative_to(wiki).as_posix()


def rdiag(r):
    return sorted({tids[d["task"]] for d in r["diagnostics"]}, key=tc.get)


# One layout, two languages. Entry titles and IDs stay as authored.
TEXT = {
    "relationships.svg": {
        "font": "DejaVu Sans, Helvetica, Arial, sans-serif",
        "svg_title": "Inference Wiki entries and Graph relationships",
        "title": "Inference Wiki · Entry references and the cause–solution Graph",
        "counts": "{w} Workflows   ·   {t} Tasks ({tool} Tools)   ·   {h} Handoffs   ·   "
        "{c} causes   ·   {r} relationships   ·   {e} rated experiences",
        "hint": "Each point opens its entry. A repeated code is the same entry; "
        "links come from the entries' references or the Graph JSON.",
        "s1": "1  Workflow, Task and Handoff references",
        "s1_note": "Workflow → Task from task-links.json; "
        "Task / Workflow → Handoff from Examples and handoffs.",
        "no_ref": "No direct example reference",
        "s2": "2  All Handoffs, by model",
        "s2_note": "Green points: the {n} Handoffs referenced above or by Graph experiences. "
        "Grey-green points: the other {m} standalone entries.",
        "s3": "3  Graph · diagnostic Task → cause → solution → action Task and Handoffs",
        "s3_note": "Purple cause points link to orange relationship points. Left: the "
        "relationship's diagnostic Tasks. Right: its action Task, rated experiences and Handoffs.",
        "s3_note2": "Every relationship passed the public admission review. "
        "All T, H and R codes are actual links.",
        "diag": "Diagnostic method: {}",
        "action": "Action Task: {}",
        "evidence": "Experience evidence: {}",
        "unverified": "unverified",
        "rated": "{} rated",
    },
    "relationships.zh-CN.svg": {
        "font": "Noto Sans CJK SC, Noto Sans SC, DejaVu Sans, sans-serif",
        "svg_title": "Inference Wiki 条目与 Graph 关系",
        "title": "Inference Wiki · 实际条目关系和病因—解法 Graph",
        "counts": "{w} Workflow   ·   {t} Task（含 {tool} Tool）   ·   {h} Handoff   ·   "
        "{c} 病因   ·   {r} 关系   ·   {e} 条实战点评",
        "hint": "每个点可打开条目。相同编号是同一实体；连接关系取自原始引用或 Graph JSON。",
        "s1": "1  Workflow、Task 与 Handoff 的实际引用",
        "s1_note": "Workflow → Task 取自 task-links.json；"
        "Task / Workflow → Handoff 取自 Examples and handoffs。",
        "no_ref": "无直接范本引用",
        "s2": "2  Handoff 全部节点（按模型）",
        "s2_note": "绿色点表示被上述直接引用或 Graph 实战点评引用的 {n} 个 Handoff，"
        "灰绿色点为其余 {m} 个独立入口。",
        "s3": "3  Graph · 诊断 Task → 病因 → 解法 → 执行 Task 与 Handoff",
        "s3_note": "紫色病因点与橙色关系点连线；每一行左侧为该关系适用的诊断 Task，"
        "右侧为执行 Task、实战点评条数及关联的 Handoff。所有关系均经过公开收录资格审查。",
        "s3_note2": "图中 T、H、R 编号均为实际关联。",
        "diag": "诊断方法：{}",
        "action": "执行 Task：{}",
        "evidence": "实战证据：{}",
        "unverified": "未验证",
        "rated": "{} 条",
    },
}

# Repeated reference points preserve exact relationships without drawing
# hundreds of crossing edges between one occurrence of each node.
svg = []


def esc(x):
    return html.escape(str(x), quote=True)


def elem(s):
    svg.append(s)


def txt(x, y, s, size=15, color="#263b4d", weight="normal", extra=""):
    elem(
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" {extra}>{esc(s)}</text>'
    )


def line(x1, y1, x2, y2, color="#a2adb8", width=1.1):
    elem(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')


def rect(x, y, w, h, fill="#ffffff", stroke="none"):
    elem(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{stroke}"/>')


def point(x, y, label, color, p, tooltip, radius=5, size=13, extra=""):
    elem(
        f'<a href="{esc(rel(p))}" {extra}><title>{esc(tooltip)}</title><circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>'
    )
    txt(x + radius + 3, y + 4, label, size, color, "bold")
    elem("</a>")


def trim(s, limit):
    total = 0
    for i, ch in enumerate(s):
        total += 2 if unicodedata.east_asian_width(ch) in "FW" else 1
        if total > limit:
            return s[:i] + "…"
    return s


COLORS = {
    "workflow": "#4666a9",
    "task": "#177991",
    "handoff": "#278065",
    "cause": "#8045a7",
    "route": "#b25823",
    "unverified": "#7f8995",
}
W = 2240
panel_w = 1088
x0, x1 = 42, 1148
# Five Handoff points fit beside a relationship before the panel edge with their
# label backings clear of each other. More Handoffs wrap onto further lines below
# it, and the following relationship rows move down to make room.
handoffs_per_line = 5
handoff_line_h = 22


def route_h(r):
    lines = max(1, -(-len(evidence(r)) // handoffs_per_line))
    return 31 + handoff_line_h * (lines - 1)


# Link inventory in two columns: Task and Workflow rows, direct reference points.
def reference_row(S, p, x, y, w, code, kind):
    refs = wt[p] if kind == "workflow" else gh[p]
    e_refs = gh[p] if kind == "workflow" else []
    all_groups = [
        (refs, tc if kind == "workflow" else hc, "task" if kind == "workflow" else "handoff")
    ]
    if kind == "workflow":
        all_groups.append((e_refs, hc, "handoff"))
    height = 43 + sum(max(1, (len(group) + 10) // 11) * 27 for group, _, _ in all_groups)
    rect(x, y, w, height - 6, "#f7fafc", "#dbe3e9")
    point(x + 18, y + 23, code, COLORS[kind], p, title(p), radius=6, size=15)
    txt(x + 76, y + 28, trim(p.parent.name + " · " + title(p), 96), 15, "#24384b", "bold")
    yy = y + 46
    for refs, codes, refkind in all_groups:
        chunks = [refs[i : i + 11] for i in range(0, len(refs), 11)] or [[]]
        for chunk in chunks:
            if chunk:
                line(x + 18, y + 30, x + 18, yy, "#b6c6d0")
                line(x + 18, yy, x + 55 + 80 * (len(chunk) - 1), yy, COLORS[refkind])
                for i, q in enumerate(chunk):
                    xp = x + 55 + i * 80
                    # White backing makes labels readable over the trunk.
                    rect(xp - 3, yy - 10, 66, 20, "#f7fafc")
                    point(xp, yy, codes[q], COLORS[refkind], q, title(q), size=14)
            else:
                txt(x + 48, yy + 4, S["no_ref"], 13, "#687b8e")
            yy += 27
    return y + height


def render(S):
    svg.clear()
    txt(42, 54, S["title"], 30, "#132d43", "bold")
    counts = S["counts"].format(
        w=len(wc),
        t=len(tc),
        tool=tool,
        h=len(hc),
        c=len(groups),
        r=len(routes),
        e=sum(rating.values()),
    )
    txt(42, 87, counts, 22)
    txt(42, 115, S["hint"], 18)
    y = 145
    txt(42, y, S["s1"], 24, "#132d43", "bold")
    y += 24
    txt(42, y, S["s1_note"], 16)
    y += 22
    ys = [y, y]
    for p, code in wc.items():
        ys[0] = reference_row(S, p, x0, ys[0], panel_w, code, "workflow")
    for p, code in tc.items():
        c = 0 if ys[0] <= ys[1] else 1
        ys[c] = reference_row(S, p, [x0, x1][c], ys[c], panel_w, code, "task")
    y = max(ys) + 30
    txt(42, y, S["s2"], 24, "#132d43", "bold")
    y += 25
    n = len(set(hc) - standalone_handoffs)
    txt(42, y, S["s2_note"].format(n=n, m=len(standalone_handoffs)), 16)
    y += 25
    for model, hs in hmodels.items():
        txt(42, y + 17, f"{model}  ·  {len(hs)}", 18, "#263b4d", "bold")
        y += 32
        for i, p in enumerate(hs):
            col = i % 4
            row = i // 4
            x = 42 + 548 * col
            yy = y + 26 * row
            color = "#278065" if p not in standalone_handoffs else "#83958f"
            point(x + 6, yy, hc[p], color, p, title(p), radius=5, size=13)
            txt(x + 65, yy + 4, trim(p.parent.name.removeprefix("pdx-"), 54), 13)
        y += 26 * ((len(hs) + 3) // 4) + 24
    y += 18
    txt(42, y, S["s3"], 24, "#132d43", "bold")
    y += 25
    txt(42, y, S["s3_note"], 16)
    y += 24
    txt(42, y, S["s3_note2"], 16)
    y += 20
    # Balance columns using contiguous, ordered cause groups.
    group_h = lambda rr: 45 + sum(route_h(r) for r in rr)
    items = list(groups.items())
    total = sum(group_h(rs) for _, rs in items)
    part = min(
        range(1, len(items)),
        key=lambda k: abs(sum(group_h(rs) for _, rs in items[:k]) - total / 2),
    )
    ys = [y, y]
    for side, itemset in enumerate((items[:part], items[part:])):
        x = [x0, x1][side]
        yy = y
        for cid, rs in itemset:
            h = group_h(rs)
            rect(x, yy, panel_w, h - 5, "#f7fafc", "#d9e2ea")
            point(
                x + 15,
                yy + 20,
                cc[cid],
                COLORS["cause"],
                route_path(rs[0]),
                rs[0]["cause"]["title"] + " · " + cid,
                radius=6,
                size=15,
                extra=f'data-cause="{esc(cid)}"',
            )
            txt(x + 87, yy + 25, trim(cid, 86), 15, COLORS["cause"], "bold")
            txt(x + 1018, yy + 25, f"{len(rs)}", 14, COLORS["cause"], "bold")
            line(x + 15, yy + 26, x + 15, yy + 32, "#a781b9")
            line(x + 15, yy + 32, x + 224, yy + 32, "#a781b9")
            last_ry = yy + 46 + sum(route_h(r) for r in rs[:-1])
            line(x + 224, yy + 32, x + 224, last_ry, "#a781b9")
            ry = yy + 46
            for r in rs:
                color = COLORS["unverified"] if not r["experiences"] else COLORS["route"]
                diag = rdiag(r)
                for k, p in enumerate(diag):
                    dx = x + 28 + k * min(48, 157 // max(1, len(diag) - 1))
                    point(dx, ry, tc[p], COLORS["task"], p, S["diag"].format(title(p)), 4, 10)
                    line(dx, ry + 7, dx, ry + 11, "#a9bdc6")
                    line(dx, ry + 11, x + 231, ry + 11, "#a9bdc6")
                line(x + 231, ry + 11, x + 231, ry, "#a781b9")
                # A narrow colored rule represents the group's shared cause branch.
                line(x + 224, ry, x + 239, ry, "#a781b9")
                point(
                    x + 240,
                    ry,
                    rc[r["id"]],
                    color,
                    route_path(r),
                    r["solution"]["title"] + " · " + r["id"],
                    radius=5,
                    size=13,
                    extra=f'data-route="{esc(r["id"])}"',
                )
                txt(x + 302, ry + 4, trim(r["solution"]["title"], 41), 13)
                action = tids[r["solution"]["task"]]
                line(x + 672, ry, x + 690, ry, COLORS["task"])
                point(
                    x + 690,
                    ry,
                    tc[action],
                    COLORS["task"],
                    action,
                    S["action"].format(title(action)),
                    radius=4,
                    size=12,
                )
                rated = len(r["experiences"])
                txt(x + 737, ry + 4, S["rated"].format(rated) if rated else S["unverified"], 12)
                hs = evidence(r)
                per_line = min(len(hs), handoffs_per_line)
                handoff_gap = min(65, 206 // max(1, per_line - 1))
                # A backing never reaches into the next one, so no label is covered.
                backing_w = min(60, handoff_gap)
                hy = ry
                for start in range(0, len(hs), handoffs_per_line):
                    chunk = hs[start : start + handoffs_per_line]
                    hy = ry + handoff_line_h * (start // handoffs_per_line)
                    line(
                        x + 798, hy, x + 815 + handoff_gap * (len(chunk) - 1), hy, COLORS["handoff"]
                    )
                    for k, p in enumerate(chunk):
                        hx = x + 815 + k * handoff_gap
                        rect(hx - 3, hy - 10, backing_w, 20, "#f7fafc")
                        point(
                            hx,
                            hy,
                            hc[p],
                            COLORS["handoff"],
                            p,
                            S["evidence"].format(title(p)),
                            radius=4,
                            size=11,
                        )
                if hy > ry:
                    line(x + 798, ry, x + 798, hy, COLORS["handoff"])
                ry += route_h(r)
            yy += h
        ys[side] = yy
    H = max(ys) + 42
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img"><title>{esc(S["svg_title"])}</title>'
        "<desc>Actual Workflow, Task, Handoff, diagnostic method, cause and solution relations. "
        "Repeated numbered points identify the same entry.</desc>"
        f'<rect width="{W}" height="{H}" fill="#ffffff"/><g font-family="{S["font"]}">'
    )
    return head + "\n" + "\n".join(svg) + "\n</g></svg>\n", H


outputs = {}
H, anchors = 0, []
for name, S in TEXT.items():
    content, H = render(S)
    tree = ET.fromstring(content)
    ns = {"s": "http://www.w3.org/2000/svg"}
    anchors = tree.findall(".//s:a", ns)
    assert {a.attrib.get("data-route") for a in anchors if "data-route" in a.attrib} == set(rc)
    assert {a.attrib.get("data-cause") for a in anchors if "data-cause" in a.attrib} == set(cc)
    all_linked = {(out / a.attrib["href"]).resolve() for a in anchors}
    assert set(p.resolve() for p in pages) <= all_linked
    assert all(p.exists() for p in all_linked)
    outputs[out / name] = content
for path, content in outputs.items():
    if args.check:
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            parser.error(f"Stale overview file: {path.name}. Run render.py to regenerate.")
    else:
        path.write_text(content, encoding="utf-8")
print(
    f"Overview {'verified' if args.check else 'rendered'}: {len(tc)} Task, {len(wc)} Workflow, {len(hc)} Handoff, {len(groups)} cause, {len(routes)} route, {sum(rating.values())} ratings, {cov_total} source rows. {len(outputs)} SVGs {W}×{H}; {len(anchors)} linked points each."
)

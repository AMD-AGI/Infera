#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render the temporary review from the current Wiki, without duplicating its data model."""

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
    "--check", action="store_true", help="Compare existing review files without rewriting."
)
args = parser.parse_args()
wiki = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(wiki / "utils"))
from check_wiki import entries, page_tags, related_targets, sections  # noqa: E402

out = wiki / "review"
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
gt = {}
gh = {}
wt = {}
for p in [*tc, *wc]:
    examples = related_targets(p, docs[p]["Examples and handoffs"])
    gh[p] = sorted({hp[x] for x in examples if x in hp}, key=hc.get)
    if p in wc:
        step_links = json.loads((p.parent / "task-links.json").read_text())
        gt[p] = step_links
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
unverified = sum("unverified_by_experiment" in r["tags"] for r in routes)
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


cov = {}
for p in sorted((wiki / "graph/source-coverage").glob("*.json")):
    records = json.loads(p.read_text())["records"]
    cov[p] = (len(records), collections.Counter(r["disposition"] for r in records), records)
cov_total = sum(n for n, _, _ in cov.values())
cov_counts = sum((c for _, c, _ in cov.values()), collections.Counter())
task_examples = sum(len(gh[p]) for p in tc)
workflow_examples = sum(len(gh[p]) for p in wc)
workflow_task_links = sum(len(x) for x in wt.values())
route_diag_links = sum(len({d["task"] for d in r["diagnostics"]}) for r in routes)
route_evidence_links = sum(len(evidence(r)) for r in routes)
direct_handoffs = {h for hs in gh.values() for h in hs}
route_handoffs = {h for r in routes for h in evidence(r)}
standalone_handoffs = set(hc) - direct_handoffs - route_handoffs
rated_with_handoff = sum(bool(e.get("handoff")) for r in routes for e in r["experiences"])
native = sum((p.parent / "main.yaml.in").exists() for p in tc)
tool = sum("tool" in tags[p]["kind"] for p in tc)
purpose_names = {
    "e2e": "端到端运行",
    "analysis": "分析",
    "inprocess": "In-process 运行",
    "kernel-forge": "Kernel Forge",
    "auxiliary": "辅助",
}


def purpose(p):
    return "、".join(purpose_names[v] for v in sorted(set(tags[p]["main_propose"])))


def rel(p):
    return "../" + p.relative_to(wiki).as_posix()


def md(s):
    return str(s).replace("|", "\\|").replace("\n", " ").replace("<", "&lt;").replace(">", "&gt;")


def link(p, label):
    return f"[{md(label)}]({rel(p)})"


def links(seq, code):
    return " ".join(link(p, code[p]) for p in seq) or "—"


def rdiag(r):
    return sorted({tids[d["task"]] for d in r["diagnostics"]}, key=tc.get)


def display_ratings(r):
    c = collections.Counter(e["score"] for e in r["experiences"])
    return "未实验证实" if not c else " / ".join(f"{s:+g}×{c[s]}" for s in sorted(c))


def table(head, rows):
    return [
        "| " + " | ".join(head) + " |",
        "| " + " | ".join("---" for _ in head) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


text = [
    "# Inference Wiki 中文审阅清单",
    "",
    "本页为本次 PR 的临时审阅材料，数据直接取自 Wiki 当前的标准条目、Graph 关系和来源处置记录。编号 T、W、H、C、R 只用于本页及连线图的定位。条目名称与图谱字段保留英文，便于追溯具体实现与实验证据。",
    "",
    "[未收录优化与实验审阅表](excluded-optimizations.zh-CN.md) 记录本轮明确排除的条目及原因。公开 Wiki 只收录经过实际验证且有效、符合适用正确性要求的优化。",
    "",
    "## 数量与结构",
    "",
    *table(
        ["条目", "数量", "计数口径"],
        [
            (
                "Handoff / Example",
                len(hc),
                "按模型目录下标准 Handoff 页面计数。一个原始多实验打包可以对应一个 Handoff。",
            ),
            ("Task", len(tc), f"其中 {native} 个原生 Task、{tool} 个 Tool Task。Tool 属于 Task。"),
            ("Workflow", len(wc), "可复用多任务编排，均使用 agent_sys_type:task；单列便于审阅。"),
            ("Graph 病因", len(groups), "按 cause.id 去重。"),
            (
                "Graph 病因及解法关系",
                len(routes),
                "每条记录绑定一个病因、一个具体解法及适用的一个或多个诊断 Task。",
            ),
            (
                "公开实战点评",
                sum(rating.values()),
                f"已通过收录资格审查的正向经验，{rated_with_handoff} 条带标准 Handoff 引用。",
            ),
            (
                "公开来源记录",
                cov_total,
                "保留有效实践、必要对照和诊断证据的来源记录。未收录条目见独立审阅表。",
            ),
        ],
    ),
    "Handoff 保存实际执行产物和复现信息。Task 定义可执行的步骤、输入、输出和验收，引用相关 Handoff 作为范本。Workflow 组合 Task，保存固定流程和分析决策的组织方式。通用 serving 优化流程反复开展实验、采集和分析，再查 Graph 的候选病因及解法，选择一个或多个后续实验。Graph 的原子关系为〈诊断方法，病因，解法〉，共享诊断 Task 可辨析多个病因，同一病因也可对应多个可试验的解法。解法区分具体配置、机制和参数，复用参数化执行 Task。Agent 可结合触发条件、反证、适用范围、实战得失及自主判断选择路线。",
    "",
    "### 实际关联数量",
    "",
    *table(
        ["关系", "边数"],
        [
            (
                "Workflow → 可复用 Task（task-links.json，按 Workflow/Task 对去重）",
                workflow_task_links,
            ),
            ("Task → Handoff（Examples and handoffs）", task_examples),
            ("Workflow → Handoff（Examples and handoffs）", workflow_examples),
            ("Graph 关系 → 诊断 Task", route_diag_links),
            ("Graph 关系 → 解法执行 Task", len(routes)),
            ("Graph 关系 → Handoff（同一关系内逐 Handoff 去重）", route_evidence_links),
        ],
    ),
    f"Task/Workflow 的 Examples and handoffs 直接触达 {len(direct_handoffs)} 个标准 Handoff，Graph 点评触达 {len(route_handoffs)} 个。"
    + (
        f"其余 {len(standalone_handoffs)} 个 Handoff 保留独立案例入口及来源记录。"
        if standalone_handoffs
        else "所有 Handoff 均可通过 Task 或 Workflow 示例章节查阅。"
    )
    + "Workflow 的运行步骤与 Task 复用关系见下面的逐步骤映射。",
    "",
    "[打开连线图 SVG 原图](relationships.zh-CN.svg)。图的上部逐项展开 Workflow、Task 与 Handoff 的实际引用；独立 Handoff 节点以模型分组。下部按共用病因组成 Graph，展示每条诊断方法与解法的关联及 Handoff 点评。重复出现的编号指向同一个实体，点击编号可打开原始条目。",
    "",
    "<details>",
    "<summary>展开连线图</summary>",
    "",
    "![Inference Wiki 的条目与 Graph 关系](relationships.zh-CN.svg)",
    "",
    "</details>",
    "",
    "## Task 和 Tool",
    "",
    "承担诊断职责的独立 Task 带有 role:diagnostic 标签，包括 "
    + "、".join(tc[p] for p in tc if "diagnostic" in tags[p]["role"])
    + "。",
    "",
]
rows = []
for p, code in tc.items():
    typ = "Tool" if "tool" in tags[p]["kind"] else "原生 Task"
    rows.append((code, link(p, p.parent.name), md(title(p)), typ, purpose(p), links(gh[p], hc)))
text.extend(table(["编号", "Task ID", "标题", "类别", "主要用途", "Handoff 范本"], rows))
text.extend(["## Workflow", ""])
for p, code in wc.items():
    text.extend(
        [
            f"### {code} {link(p, p.parent.name)}",
            "",
            md(title(p)),
            "",
            f"共 {len(gt[p])} 个原生编排步骤，复用 {len(wt[p])} 个不同 Task。Handoff 范本 {links(gh[p], hc)}。",
            "",
            *table(
                ["运行步骤", "复用 Task"],
                [(f"`{step}`", links([tids[t] for t in ts], tc)) for step, ts in gt[p].items()],
            ),
        ]
    )
text.extend(
    [
        "## Handoff / Example 完整清单",
        "",
        "每个编号对应一个标准 Handoff 页面。原始 evidence、打包内容和限制从该页面进入。",
        "",
    ]
)
for model, hs in hmodels.items():
    text.extend([f"### {model}（{len(hs)}）", ""])
    rows = []
    for p in hs:
        direct = [tc[t] for t in tc if p in gh[t]] + [wc[w] for w in wc if p in gh[w]]
        refs = [rc[r["id"]] for r in routes if p in evidence(r)]
        rows.append(
            (
                hc[p],
                link(p, p.parent.name.removeprefix("pdx-")),
                md(title(p)),
                purpose(p),
                " ".join(direct) or "—",
                " ".join(refs) or "—",
            )
        )
    text.extend(
        table(
            ["编号", "Handoff ID", "标题", "主要用途", "Task / Workflow 引用", "Graph 点评引用"],
            rows,
        )
    )
text.extend(
    [
        "## Graph 病因与解法完整清单",
        "",
        "按 cause.id 合并展示，每行是一个原子关系 JSON。诊断 T 编号表示该具体关系的辨别方法，执行 T 编号表示具体解法所复用的 Task。点击 R 编号可查看病因定义、表征、诊断观测和辨别条件、机制、参数、验收、风险、来源以及逐次点评。评分协议为 −3 到 +3，公开 Graph 只保留有有效实验证据的正向评分。此处的“×”仅为每个评分的记录数，未生成总评分或排序。",
        "",
        f"总体评分分布：{' / '.join(f'{s:+g}×{rating[s]}' for s in sorted(rating))}。",
        "",
    ]
)
rows = []
for cid, rs in groups.items():
    label = f"{cc[cid]} `{cid}`"
    for i, r in enumerate(rs):
        rows.append(
            (
                label if i == 0 else "〃",
                link(route_path(r), rc[r["id"]]),
                md(r["solution"]["title"]) + f"<br>`{r['id']}`",
                links(rdiag(r), tc),
                link(tids[r["solution"]["task"]], tc[tids[r["solution"]["task"]]]),
                display_ratings(r),
                links(evidence(r), hc),
            )
        )
text.extend(
    table(
        ["病因编号 / ID", "Graph 关系", "解法 / ID", "诊断任务", "执行任务", "实战点评", "Handoff"],
        rows,
    )
)
text.extend(
    [
        "## 原始来源处置",
        "",
        "本节统计已公开的来源记录。route 表示映射到已收录的具体关系；observation 表示用于支持已验证的知识或成功诊断的观测；duplicate 表示重复来源已关联或注明；held 表示仅保留简要处置理由。原始排除项详见独立审阅表。每个 JSON 可追溯保留记录的来源。",
        "",
    ]
)
disposition_order = ["route", "observation", "duplicate", "held"]
text.extend(
    table(
        ["来源账本", "原始行数", *disposition_order],
        [
            (link(p, p.name), n, *(counts[d] for d in disposition_order))
            for p, (n, counts, _) in cov.items()
        ]
        + [("合计", cov_total, *(cov_counts[d] for d in disposition_order))],
    )
)
text.extend(["### 历史来源构成", ""])
for p, (_, _, records) in cov.items():
    if p.name != "legacy-corpus.json":
        continue
    grouped = collections.defaultdict(list)
    for record in records:
        grouped[record.get("kind", "reviewed-source")].append(record)
    text.extend(
        table(
            ["原始来源类型", "行数", *disposition_order],
            [
                (
                    kind,
                    len(rs),
                    *(sum(r["disposition"] == d for r in rs) for d in disposition_order),
                )
                for kind, rs in sorted(grouped.items())
            ],
        )
    )
text.extend(
    [
        "进一步审阅可从 [设计原则](../DESIGN.md)、[维护手册](../MAINTENANCE.md)、[Graph 数据规范](../README.md#graph-records-and-generated-views) 和 [版本记录](../versions.json) 进入。",
        "",
    ]
)
review_markdown = "\n".join(text)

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
y = 0
txt(42, 54, "Inference Wiki · 实际条目关系和病因—解法 Graph", 30, "#132d43", "bold")
txt(
    42,
    87,
    f"{len(wc)} Workflow   ·   {len(tc)} Task（含 {tool} Tool）   ·   {len(hc)} Handoff   ·   {len(groups)} 病因   ·   {len(routes)} 关系   ·   {sum(rating.values())} 条实战点评",
    22,
)
txt(42, 115, "每个点可打开条目。相同编号是同一实体；连接关系取自原始引用或 Graph JSON。", 18)
y = 145
txt(42, y, "1  Workflow、Task 与 Handoff 的实际引用", 24, "#132d43", "bold")
y += 24
txt(
    42,
    y,
    "Workflow → Task 取自 task-links.json；Task / Workflow → Handoff 取自 Examples and handoffs。",
    16,
)
y += 22


# Link inventory in two columns: Task and Workflow rows, direct reference points.
def reference_row(p, x, y, w, code, kind):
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
                txt(x + 48, yy + 4, "无直接范本引用", 13, "#687b8e")
            yy += 27
    return y + height


x0, x1 = 42, 1148
ys = [y, y]
for p, code in wc.items():
    ys[0] = reference_row(p, x0, ys[0], panel_w, code, "workflow")
for p, code in tc.items():
    c = 0 if ys[0] <= ys[1] else 1
    ys[c] = reference_row(p, [x0, x1][c], ys[c], panel_w, code, "task")
y = max(ys) + 30
txt(42, y, "2  Handoff 全部节点（按模型）", 24, "#132d43", "bold")
y += 25
txt(
    42,
    y,
    f"绿色点表示被上述直接引用或 Graph 实战点评引用的 {len(set(hc) - standalone_handoffs)} 个 Handoff，灰绿色点为其余 {len(standalone_handoffs)} 个独立入口。",
    16,
)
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
txt(42, y, "3  Graph · 诊断 Task → 病因 → 解法 → 执行 Task 与 Handoff", 24, "#132d43", "bold")
y += 25
txt(
    42,
    y,
    "紫色病因点与橙色关系点连线；每一行左侧为该关系适用的诊断 Task，右侧为执行 Task、实战点评条数及关联的 Handoff。所有关系均经过公开收录资格审查。",
    16,
)
y += 24
txt(42, y, "图中 T、H、R 编号均为实际关联。全部病例可在中文清单按相同编号查阅。", 16)
y += 20
# Balance columns using contiguous, ordered cause groups.
group_h = lambda rr: 45 + len(rr) * 31
items = list(groups.items())
total = sum(group_h(rs) for _, rs in items)
part = min(
    range(1, len(items)), key=lambda k: abs(sum(group_h(rs) for _, rs in items[:k]) - total / 2)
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
        line(x + 224, yy + 32, x + 224, yy + 46 + (len(rs) - 1) * 31, "#a781b9")
        for j, r in enumerate(rs):
            ry = yy + 46 + j * 31
            color = COLORS["unverified"] if not r["experiences"] else COLORS["route"]
            diag = rdiag(r)
            for k, p in enumerate(diag):
                dx = x + 28 + k * 48
                point(dx, ry, tc[p], COLORS["task"], p, f"诊断方法：{title(p)}", radius=4, size=10)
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
            txt(x + 302, ry + 4, trim(r["solution"]["title"], 45), 13)
            action = tids[r["solution"]["task"]]
            line(x + 672, ry, x + 690, ry, COLORS["task"])
            point(
                x + 690,
                ry,
                tc[action],
                COLORS["task"],
                action,
                f"执行 Task：{title(action)}",
                radius=4,
                size=12,
            )
            txt(
                x + 737,
                ry + 4,
                "未验证" if not r["experiences"] else f"{len(r['experiences'])} 条",
                12,
            )
            hs = evidence(r)
            if hs:
                line(x + 798, ry, x + 815 + 65 * (len(hs) - 1), ry, COLORS["handoff"])
            for k, p in enumerate(hs):
                hx = x + 815 + k * 65
                rect(hx - 3, ry - 10, 60, 20, "#f7fafc")
                point(
                    hx, ry, hc[p], COLORS["handoff"], p, f"实战证据：{title(p)}", radius=4, size=11
                )
        yy += h
    ys[side] = yy
H = max(ys) + 42
head = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"><title>Inference Wiki 条目与 Graph 关系</title><desc>Actual Workflow, Task, Handoff, diagnostic method, cause and solution relations. Repeated numbered points identify the same entry.</desc><rect width="{W}" height="{H}" fill="#ffffff"/><g font-family="Noto Sans CJK SC, Noto Sans SC, DejaVu Sans, sans-serif">'
svg_path = out / "relationships.zh-CN.svg"
review_svg = head + "\n" + "\n".join(svg) + "\n</g></svg>\n"
tree = ET.fromstring(review_svg)
ns = {"s": "http://www.w3.org/2000/svg"}
anchors = tree.findall(".//s:a", ns)
assert {a.attrib.get("data-route") for a in anchors if "data-route" in a.attrib} == set(rc)
assert {a.attrib.get("data-cause") for a in anchors if "data-cause" in a.attrib} == set(cc)
all_linked = {(out / a.attrib["href"]).resolve() for a in anchors}
assert set(p.resolve() for p in pages) <= all_linked
assert all(p.exists() for p in all_linked)
outputs = {out / "README.zh-CN.md": review_markdown, svg_path: review_svg}
for path, content in outputs.items():
    if args.check:
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            parser.error(f"Stale review file: {path.name}. Run render.py to regenerate.")
    else:
        path.write_text(content, encoding="utf-8")
print(
    f"Review {'verified' if args.check else 'rendered'}: {len(tc)} Task, {len(wc)} Workflow, {len(hc)} Handoff, {len(groups)} cause, {len(routes)} route, {sum(rating.values())} ratings, {cov_total} source rows. SVG {W}×{H}; {len(anchors)} linked points."
)

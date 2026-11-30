"""Pareto figure for the Infera vLLM P4D4 recipe PR: tokens/s/GPU against interactivity p90, two panels
(conventional interactivity, 1 / ITL; and InferenceX's E2E normalized interactivity, the dashboard default),
our P4D4 points against Infera + SGLang PD (PR #210 baseline) and the InferenceX GLM-5.2 agentic frontiers.
  python3 plot_pareto.py OURS_JSON_LIST SGL210_DIR INFERENCEX_API_JSON OUT_PREFIX
OURS_JSON_LIST: lines "label|path to agentx_conc*.json"."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ours_list, sgl_dir, api, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]

# Reference palette (dataviz skill, light mode), fixed order; text in ink tokens, never series colors.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"

sgl210 = [  # PR #210 baseline points (Infera + SGLang v0.5.22 PD, MI355X)
    ("pp4-ck8k-2p-c176", "2P1D C176"), ("pp4-ck8k-d4-c80", "1P, 4-GPU D C80"), ("pp4-ck8k-d4-c64", "1P, 4-GPU D C64"),
    ("pp4-ck8k-rb-c88", "1P1D C88"), ("ex-rb-c64", "1P1D C64"), ("ex-rb-c48", "1P1D C48"), ("ex-rb-c32", "1P1D C32"),
]
refs = [  # (legend, color, marker, row filter)
    ("MI355X SGLang (InferenceX)", AQUA, "s",
     lambda r: r["hardware"] == "mi355x" and r["framework"] == "sglang"),
    ("MI355X ATOM / Mooncake-ATOM PD (InferenceX)", YELLOW, "D",
     lambda r: r["hardware"] == "mi355x" and r["framework"] in ("atom", "mooncake-atom") and r["disagg"]),
    ("B300 SGLang (InferenceX)", MAGENTA, "^",
     lambda r: r["hardware"] == "b300" and r["framework"] == "sglang"),
    ("GB300 Dynamo + SGLang (InferenceX)", GREEN, "v",
     lambda r: r["hardware"] == "gb300" and r["framework"] == "dynamo-sglang"),
]
# PR #235 (Infera + SGLang PD 4+4 on one node, 8 GPUs): its table's points; no per-request results were kept, so
# conventional interactivity only (left panel).
PR235 = [(106.8, 23530, "K5 C32"), (97.8, 32819, "K5 C48"), (81.6, 43245, "K5 C64"), (69.3, 50650, "K3 C88"),
         (65.4, 53460, "K3 C104")]
VIOLET = "#6250d6"
AXES = [("intvty", "p90_intvty", "Interactivity p90 (tok/s/user, 1 / ITL)", 200),
        ("e2e_norm_intvty", "p90_e2e_norm_intvty", "E2E normalized interactivity p90 (tok/s/user, InferenceX default)", 140)]


def frontier(pts):
    """Points not dominated in (x up, y up), sorted by x."""
    return sorted(p for p in pts if not any(q[0] >= p[0] and q[1] >= p[1] and q != p for q in pts))


def point(path, metric):
    j = json.loads(Path(path).read_text())
    return j["request_metrics"]["latency"][metric]["p90"], j["request_metrics"]["throughput"]["per_gpu"]["total_tput_tps"]


ours = [line.split("|") for line in ours_list.read_text().splitlines() if line.strip()]
rows = [r for r in json.loads(api.read_text()) if r["benchmark_type"] == "agentic_traces" and r["precision"] == "fp4"]
latest = max(r["date"] for r in rows)

fig, axes = plt.subplots(1, 2, figsize=(17, 7.5), facecolor=SURFACE, sharey=True)
for ax, (metric, api_key, xlabel, xmax) in zip(axes, AXES):
    ax.set_facecolor(SURFACE)
    for name, color, marker, keep in refs:
        f = frontier([(r["metrics"][api_key], r["metrics"]["tput_per_gpu"])
                      for r in rows if keep(r) and (r["metrics"].get(api_key) or 0) > 0 and r["metrics"]["tput_per_gpu"] > 0])
        if not f:  # the site has no E2E normalized values for this line
            continue
        ax.plot(*zip(*f), "-", marker=marker, color=color, ms=8, lw=2, mec=SURFACE, mew=2, label=name, zorder=3)
    s = frontier([point(sgl_dir / f"{d}.json", metric) for d, _ in sgl210])
    ax.plot(*zip(*s), "--o", color=ORANGE, ms=8, lw=2, mec=SURFACE, mew=2,
            label="Infera + SGLang v0.5.22 PD, MI355X (PR #210 baseline)", zorder=4)
    if metric == "intvty":
        ax.plot([p[0] for p in sorted(PR235)], [p[1] for p in sorted(PR235)], "-.P", color=VIOLET, ms=9, lw=2,
                mec=SURFACE, mew=1.5, label="Infera + SGLang PD 4+4, 1 × MI355X node (PR #235)", zorder=4)
    o = [(*point(p, metric), lab) for lab, p in ours]
    o.sort()
    ax.plot([p[0] for p in o], [p[1] for p in o], "-o", color=BLUE, ms=9, lw=3, mec=SURFACE, mew=2,
            label="Infera + vLLM P4D4, 1 × MI355X node (this PR)", zorder=5)
    for x, y, lab in o:  # selective direct labels: concurrency only
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(7, 7), fontsize=9, color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.9))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 78000)
    ax.set_xlabel(xlabel, color=INK2)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
axes[0].set_ylabel("Throughput (tokens/s/GPU, input + output)", color=INK2)
axes[0].set_title("Conventional interactivity", color=INK, loc="left")
axes[1].set_title("E2E normalized interactivity (TTFT included)", color=INK, loc="left")
axes[0].legend(loc="upper right", fontsize=9, frameon=True, facecolor=SURFACE, edgecolor=GRID, labelcolor=INK)
fig.suptitle("GLM-5.2-MXFP4 agentic coding (InferenceX AgentX): tokens/s/GPU vs interactivity p90", color=INK, x=0.01,
             ha="left", fontsize=13)
fig.text(0.01, 0.01,
         "This PR: TP1×PP4 prefill + DP4 decode on 8 GPUs, MTP 4, forced acceptance 3.33, InferenceX d490919c client; C152 is the "
         "validation run of this PR's image; W = 1,000,000 at C96 / C48, 125,000 elsewhere.\n"
         "PR #210: InferenceX 918524ff client, MTP 5, forced acceptance 3.61. PR #235 (left panel only, from its table): EAGLE K3 / K5, 2.99 / 3.61, draft MoE FP8.\n"
         "InferenceX lines: FP4, Pareto frontier of each "
         f"hardware / framework, site data up to {latest}; lines without E2E normalized values on the site are left out of the right panel. "
         "3600 s per point everywhere.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.07, 1, 0.96))
fig.savefig(f"{out}.png", dpi=110, facecolor=SURFACE)
fig.savefig(f"{out}.svg", facecolor=SURFACE)
print(f"wrote {out}.png / .svg")

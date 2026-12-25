# SPDX-License-Identifier: Apache-2.0
"""Render the checked InferenceX operating-point comparison as a local Web report."""

import html
import json
import sys
from pathlib import Path


def render(source: Path, out: Path) -> None:
    evidence = json.loads(source.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in evidence["runs"]}
    sources = {row["id"]: row for row in evidence["sources"]}
    comparison = evidence["comparisons"][0]
    before, after = (by_id[comparison[key][0]] for key in ("control", "candidate"))
    metric = evidence["headline"]["metric"]
    status = evidence["correctness_status"]

    rows = []
    for run in (before, after):
        url = sources[run["source"]]["path"]
        if not url.startswith("https://github.com/SemiAnalysisAI/InferenceX/actions/runs/"):
            raise ValueError("Expected a public InferenceX run")
        width = 100 * run["value"] / max(before["value"], after["value"])
        rows.append(
            f'<tr><th scope="row">C{run["concurrency"]}</th><td>{run["value"]:,.2f}</td>'
            f'<td><span class="bar" style="width:{width:.3f}%"></span></td>'
            f'<td><a href="{html.escape(url)}">Source run</a></td></tr>'
        )

    out.mkdir(parents=True, exist_ok=True)
    report = {
        "source_record": evidence["node_id"],
        "metric": metric,
        "comparison_class": comparison["class"],
        "comparison_id": comparison["id"],
        "delta_pct": comparison["delta_pct"],
        "correctness_status": status,
        "points": [before, after],
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "report.html").write_text(
        """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Muse Spark agentic throughput</title><style>
body {font: 1rem system-ui,sans-serif; color:#183044; margin:3rem auto; padding:0 1rem;
max-width:48rem}
table {border-collapse:collapse;width:100%} th,td {padding:.65rem;text-align:left;
border-bottom:1px solid #dde6ef}
.bar {display:block;background:#0a6283;height:1rem}
</style></head><body><main><h1>Muse Spark agentic throughput</h1>"""
        f"<p>{html.escape(evidence['headline']['shape'])}</p>"
        f"<p>Throughput changed by {comparison['delta_pct']:+.2f}% across two operating points. "
        f"Model correctness was {html.escape(status)}.</p>"
        "<table><thead><tr><th>Concurrency</th>"
        f"<th>{html.escape(metric)}</th><th>Relative rate</th><th>Evidence</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table><p>These two runs use different concurrency and serving overrides. "
        "Use them to compare operating points.</p></main></body></html>\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Hand-written validator: a research report is cited and its citations point at real files.

Checks (all on items/content, plus items/critic when present):
  * at least `min_line_cites` citations of the form <file>.<ext>:<line>[-<line>]  (a FLOOR, ~1/3 of the
    thinnest real report in the history, which had 8);
  * of the distinct cited paths that look repo-relative or absolute, at least `min_resolve_ratio`
    resolve to an existing file under `repo_root` (or absolutely). Paths the report abbreviates
    (".../x.py") or that live on another machine cannot resolve, so the bar is a ratio, not "all".
  * skipped (note only) when repo_root is unset or not a directory on this machine.
Contract: inputs.json / args.json / materials.json in cwd; writes verdict.json + validator_report.txt.
"""

import json
import os
import re
import traceback
from pathlib import Path

CITE = re.compile(
    r"((?:/|~/)?(?:[\w.~-]+/)*[\w.-]+\.(?:py|md|yaml|yml|sh|json|jsonl|js|ts|toml|txt|rs|go)):(\d+)"
)


def check(root, args):
    problems, notes = [], []
    floor = int(float(args.get("min_line_cites", 3)))
    ratio = float(args.get("min_resolve_ratio", 0.5))
    repo = Path(str(args.get("repo_root", ""))) if args.get("repo_root") else None
    files = [p for p in (root / "items" / "content", root / "items" / "critic") if p.exists()]
    texts = []
    for p in files:
        texts += [
            q.read_text(errors="replace") for q in ([p] if p.is_file() else sorted(p.rglob("*.md")))
        ]
    if not texts:
        return ["items/content is missing or holds no .md — write the report there"], notes
    cites = [m.group(1) for t in texts for m in CITE.finditer(t)]
    if len(cites) < floor:
        problems.append(
            f"{len(cites)} file:line citations; the floor is {floor} — cite the file and line "
            "every first-hand claim was read from (a floor that says 'uncited', not a target)"
        )
    if repo is None or not repo.is_dir():
        notes.append(f"repo_root {repo} not a directory here — citation resolution skipped")
        return problems, notes
    index = {}
    skip = {
        ".git",
        "scratch",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        "runs",
        ".pytest_cache",
        ".ruff_cache",
    }
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for f in filenames:
            index.setdefault(f, []).append(Path(dirpath) / f)
    paths = sorted({c for c in cites if not c.startswith(("...", "…"))})

    def resolves(c):
        if c.startswith("/"):
            return Path(c).is_file()
        if c.startswith("~/"):
            return Path(c).expanduser().is_file()
        if (repo / c).is_file():
            return True
        # abbreviated path ('AS/handoff/store.py', 'e2e-flow/shared.yaml', bare 'store.py'):
        # accept when a real file under repo_root ends with the cited parts after the first
        parts = Path(c).parts
        tail = parts[1:] if len(parts) > 2 else parts
        return any(q.parts[-len(tail) :] == tail for q in index.get(Path(c).name, []))

    ok = [c for c in paths if resolves(c)]
    r = len(ok) / len(paths) if paths else 0.0
    notes.append(
        f"{len(ok)}/{len(paths)} distinct cited paths resolve under {repo} (ratio {r:.2f})"
    )
    bad = [c for c in paths if c not in ok][:10]
    if paths and r < ratio:
        problems.append(
            f"only {r:.2f} of cited paths resolve under {repo} (bar {ratio}); unresolved e.g. {bad} — "
            "cite real paths relative to repo_root, or absolute"
        )
    elif bad:
        notes.append(f"unresolved (not failing): {bad}")
    return problems, notes


def main():
    ids = json.loads(Path("inputs.json").read_text())
    args = json.loads(Path("args.json").read_text()) if Path("args.json").is_file() else {}
    mats = json.loads(Path("materials.json").read_text())
    verdict, report = {}, []
    for hid in ids:
        try:
            probs, notes = check(Path(mats[hid]), args)
            verdict[hid] = not probs
            report += (
                [f"{hid}: {'passed' if not probs else 'REFUSED'}"]
                + [f"  PROBLEM: {p}" for p in probs]
                + [f"  note: {n}" for n in notes]
            )
        except Exception:
            verdict[hid] = False
            report.append(f"{hid}: DID NOT RUN\n{traceback.format_exc()}")
    Path("validator_report.txt").write_text("\n".join(report) + "\n")
    Path("verdict.json").write_text(json.dumps(verdict))
    print("\n".join(report))


if __name__ == "__main__":
    main()

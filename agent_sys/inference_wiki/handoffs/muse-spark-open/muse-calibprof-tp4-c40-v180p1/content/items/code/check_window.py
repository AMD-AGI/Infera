"""Recompute scope-limited profile gates from archived aggregate tables."""
import json
from pathlib import Path
import sys

content = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(content / "items/kit/analysis"))
from calib_summary import summarize

def load(relative):
    return json.loads((content / "items" / relative).read_text())

record = load("result/summary.json")
computed = summarize(
    load("result/table.json"),
    load("result/smoke/validate-window.json"),
    load("kit/config/calibprof-tp4-c40-v180p1.json"),
    record["config"],
)
for key, value in computed.items():
    if record[key] != value:
        raise SystemExit(f"{key}: aggregate replay differs")
if computed["provisional"]:
    raise SystemExit("Historical closed-window validation failed")
print(f"{computed['ranks']} ranks; {computed['min_verify_steps']} VERIFY steps/rank; "
      f"unattributed={computed['unattributed_total']} causal violations={computed['causality_violations_total']}")

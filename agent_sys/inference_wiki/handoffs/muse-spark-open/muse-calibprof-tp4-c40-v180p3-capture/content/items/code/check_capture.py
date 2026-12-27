"""Replay retained, scoped attribution statistics without external GPU traces."""
from pathlib import Path
import json
import sys
content = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(content / "items/kit/analysis"))
from calib_summary import summarize

def load(rel):
    return json.loads((content / "items" / rel).read_text())

record = load("result/summary.json")
computed = summarize(load("result/table.json"), load("result/smoke/validate-window.json"),
    load("kit/config/calibprof-tp4-c40-v180p3.json"), record["config"])
for key, value in computed.items():
    if record[key] != value:
        raise SystemExit(f"{key}: aggregate replay differs")
assert computed["ranks"] == 4 and computed["min_verify_steps"] == 20
assert computed["unattributed_total"] == computed["causality_violations_total"] == 0
assert not computed["provisional"]
smoke = load("result/smoke/validate-capture.json")
assert all(v.get("pass") for k,v in smoke.items() if isinstance(v,dict) and "pass" in v)
rows = [json.loads(line) for line in (content / "items/result/capture_attrib.jsonl").read_text().splitlines() if line]
assert sorted(int(row["pid"]) for row in rows) == sorted(computed["rank_pids"])
for row in rows:
    for phase, expected in (("VERIFY",21900),("DRAFT",2680)):
        phase_data = row[phase]
        assert phase_data["graph_dispatches"] == expected
        assert phase_data["graph_exec_frac"] == phase_data["capture_corr_frac"] == phase_data["resolved_frac"] == 1.0
        assert sum(phase_data["captured_ops"].values()) == expected
print("4 ranks x 20 VERIFY steps; saved capture attribution resolves all 21900 VERIFY and 2680 DRAFT graph dispatches/rank")

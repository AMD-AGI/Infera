"""Collect P7 tool2 decode points: name, step ms (fastest synced step), per-step samples median, phases, capacity,
P6/P7 layout line count, failures. Usage: python3 collect_p7.py WORK_ITERATIONS_DIR [prefix...]  (read-only)"""
import json, re, statistics, sys
from pathlib import Path

root = Path(sys.argv[1]); prefixes = sys.argv[2:] or ["d_", "s_"]
print("\t".join(["point", "rc", "conc", "step_ms_min", "step_ms_median", "draft_ms", "verify_ms", "max_total_num_tokens",
                 "uniform_lines", "note"]))
for d in sorted(root.iterdir()):
    if not any(d.name.startswith(p) for p in prefixes) or not (d / "runtime.log").exists():
        continue
    log = (d / "runtime.log").read_text(errors="replace")
    st = json.loads((d / "launch_status.json").read_text()) if (d / "launch_status.json").exists() else {}
    cap = re.findall(r"max_total_num_tokens=(\d+)", log) or re.findall(r"DSV4 pool sizes: full=(\d+)", log)
    uni = len(re.findall(r"\[P6 vllm kv layout\] uniform_fp8=True", log))
    note = ""
    for k in ("BLOCKED_CAPACITY", "Traceback", "evict_for_alloc"):
        if k in log:
            note += k + " "
    samples = re.findall(r"synced per step ms: ([\d. ]+)", log)
    steps = re.findall(r"CONC (\d+) step: synced ([\d.]+) ms", log)
    draft = re.findall(r"draft \(propose\): ([\d.]+) ms", log)
    verify = re.findall(r"verify \(non-compact\): ([\d.]+) ms", log)
    for i, (conc, ms) in (list(enumerate(steps)) or [(0, ("-", "-"))]):
        med = "-"
        if i < len(samples):
            v = [float(x) for x in samples[i].split()][2:]  # drop the first two (warmup) samples
            med = f"{statistics.median(v):.3f}" if v else "-"
        print("\t".join([d.name, str(st.get("exit_code", "?")), conc, ms, med, draft[i] if i < len(draft) else "-",
                         verify[i] if i < len(verify) else "-", cap[0] if cap else "-", str(uni), note.strip()]))

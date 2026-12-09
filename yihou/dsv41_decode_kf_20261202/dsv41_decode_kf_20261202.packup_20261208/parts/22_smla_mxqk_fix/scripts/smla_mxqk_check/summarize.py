"""Summarize a mxqk run dir (/out): mxqk_*.jsonl (cases x MX on/off accuracy, timing) and the two validate reports.
usage: python3 summarize.py <out dir>  > SUMMARY.md. Deletes nothing."""
import json
import math
import pathlib
import re
import statistics
import sys

out = pathlib.Path(sys.argv[1])
print("# dsv4_sparse_decode MX_QK check\n")
rc = out / "lanes.rc"
print("lanes rc:", rc.read_text().replace("\n", "; ") if rc.exists() else "missing", "\n")
for p in sorted(out.glob("mxqk_*.jsonl")):
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    hdr = next((r for r in rows if r.get("kind") == "header"), {})
    recs = [r for r in rows if r.get("kind") == "row"]
    print(f"## {p.name}  device {hdr.get('device')} host {hdr.get('host')} image {hdr.get('image')}\n")
    print("| schema | n_tokens | case | MX on SQNR dB (min over trials) | on passed | MX off SQNR dB | off passed | on vs off SQNR |")
    print("|---|---|---|---|---|---|---|---|")
    for r in recs:
        r["schema"] = f'{r["schema"]} eps{r.get("extra_page_size", "?")}{" small" if r.get("small_pool") else ""}'
    keys = sorted({(r["schema"], r["n_tokens"]) for r in recs})
    for s, m in keys:
        rs = [r for r in recs if (r["schema"], r["n_tokens"]) == (s, m)]
        cases = [c for c in ("base", "q_no384", "q_c0", "q_c1", "q_c2", "kexp127") if any(c in r["cases"] for r in rs)]
        for c in cases:
            cr = [r["cases"][c] for r in rs if c in r["cases"]]
            def mn(mode, k="snr_db"):
                v = [x[mode][k] for x in cr]
                v = [float(x) if not isinstance(x, str) else (math.inf if x == "inf" else -math.inf) for x in v]
                return round(min(v), 2)
            print(f"| {s} | {m} | {c} | {mn('mx_on')} | {sum(x['mx_on']['passed'] for x in cr)}/{len(cr)} | "
                  f"{mn('mx_off')} | {sum(x['mx_off']['passed'] for x in cr)}/{len(cr)} | {mn('on_vs_off')} |")
        errs = {k: v for r in rs for k, v in r["errors"].items()}
        if errs:
            print(f"| {s} | {m} | ERRORS | {json.dumps(errs)[:300]} | | | | |")
    print("\n| schema | n_tokens | MX on us (median) | MX off us (median) | off / on time (>1: F1 slower) | trials |")
    print("|---|---|---|---|---|---|")
    for s, m in keys:
        rs = [r for r in recs if (r["schema"], r["n_tokens"]) == (s, m) and r["ms"]]
        if not rs:
            continue
        on = [r["ms"]["mx_on"] for r in rs if "mx_on" in r["ms"]]
        off = [r["ms"]["mx_off"] for r in rs if "mx_off" in r["ms"]]
        if on and off:
            ratio = math.exp(statistics.mean(math.log(b / a) for a, b in zip(on, off)))
            print(f"| {s} | {m} | {1000 * statistics.median(on):.2f} | {1000 * statistics.median(off):.2f} | "
                  f"{ratio:.3f} | {len(on)} |")
    print()
for arm in ("validate_mx_on", "validate_mx_off"):
    rep = out / arm / "report.md"
    print(f"## {arm}\n")
    if not rep.exists():
        print(f"report missing ({rep})\n")
        continue
    for line in rep.read_text().splitlines():
        if line.startswith("## AKLR validation") or (line.startswith("|") and "dsv4" in line):
            print(re.sub(r"&#95;", "_", line))
        elif line.startswith("- `") and "dsv4" in line:
            print(re.sub(r"&#95;", "_", line))
    print()

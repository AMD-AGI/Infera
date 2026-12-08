"""Summarize the lane JSONL files of bench_gemmps.py into markdown (stdout).
usage: python3 -I summarize.py <dir with n*_k*.jsonl>
Ratios are AKLR Comparison.speedup (exp mean log(opponent/candidate) over trials; > 1 = candidate faster).
Only rows whose every arm passed the contract check in every trial enter the aggregates. Deletes nothing."""
import json
import math
import pathlib
import statistics
import sys

PAIRS = ("forge/aiter_ps", "forge/aiter_plain", "aiter_plain/aiter_ps", "aklr_port/aiter_ps", "forge_ps/aiter_ps",
         "forge_ps/aklr_port")
SETS = (("schema rows", lambda r: r["in_schema"]), ("traced served", lambda r: "served" in r["trace"]),
        ("all rows M<=256", lambda r: r["m"] <= 256), ("all rows", lambda r: True))


def geo(xs):
    return math.exp(statistics.fmean(math.log(x) for x in xs)) if xs else None


def load(d):
    headers, rows = {}, {}
    for p in sorted(pathlib.Path(d).glob("n*_k*.jsonl")):
        for line in p.read_text().splitlines():
            rec = json.loads(line)
            key = (rec.get("n"), rec.get("k"))
            if rec["kind"] == "header":
                headers[key] = rec
            elif rec["kind"] == "row":
                rows.setdefault(key, {})[rec["m"]] = rec  # a re-run row replaces the earlier one
    return headers, rows


def ok(r, pair):
    c, o = pair.split("/")
    return (r["ratios"].get(pair) is not None and r["all_passed"].get(c) and r["all_passed"].get(o))


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    headers, rows = load(sys.argv[1])
    print("# GEMM preshuffle bench summary\n")
    any_h = next(iter(headers.values()), {})
    for k in ("image", "image_id", "host", "device", "gcn_arch", "torch", "hip", "amd_aiter_version", "aiter_file",
              "bpreshuffle_csv", "group32_csv", "aiter_plain_gemm_afp8wfp8_file", "forge_gemm_afp8wfp8_file",
              "forge_commit", "compat_added", "trials", "arms"):
        print(f"- {k}: `{any_h.get(k)}`")
    print("\n## Aggregates (geomean of per-row speedup; rows with every arm accurate)\n")
    print("| (N,K) | set | pair | rows | geomean | min (M) | max (M) | rows >= 1.05 | rows < 1.00 |")
    print("|---|---|---|---|---|---|---|---|---|")
    allrows = {}
    for key in sorted(rows):
        for name, pred in SETS:
            for pair in PAIRS:
                sel = [r for r in rows[key].values() if pred(r) and ok(r, pair)]
                if not sel:
                    continue
                allrows.setdefault((name, pair), []).extend(sel)
                v = [(r["ratios"][pair]["speedup"], r["m"]) for r in sel]
                lo, hi = min(v), max(v)
                print(f"| {key[0]},{key[1]} | {name} | {pair} | {len(v)} | {fmt(geo([x for x, _ in v]))} | "
                      f"{lo[0]:.3f} ({lo[1]}) | {hi[0]:.3f} ({hi[1]}) | {sum(x >= 1.05 for x, _ in v)} | "
                      f"{sum(x < 1.0 for x, _ in v)} |")
    for (name, pair), sel in sorted(allrows.items()):
        v = [r["ratios"][pair]["speedup"] for r in sel]
        print(f"| all 5 | {name} | {pair} | {len(v)} | {fmt(geo(v))} | {min(v):.3f} | {max(v):.3f} | "
              f"{sum(x >= 1.05 for x in v)} | {sum(x < 1.0 for x in v)} |")
    print("\n## Per row\n")
    print("| N,K | M | schema | trace | forge path | forge us | aiter_ps us | aiter_plain us | forge/ps | forge/plain | "
          "plain/ps | ps tuned row | min SNR dB (f/ps/pl) | checks | errors |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(rows):
        for m in sorted(rows[key]):
            r = rows[key][m]
            u = r.get("median_us", {})
            rat = {p: (r["ratios"].get(p) or {}).get("speedup") for p in PAIRS}
            snr = []
            for a in ("forge", "aiter_ps", "aiter_plain"):
                s = [t["check"][a]["snr_db"] for t in r["trials"] if a in t["check"]]
                s = [float(x) for x in s]
                snr.append(fmt(min(s), 1) if s else "-")
            ps_row = r.get("aiter_ps_row")
            ps_row = "untuned" if ps_row is None and "aiter_ps_row" in r else (
                f"{ps_row.get('kernelId')}" if isinstance(ps_row, dict) else "?")
            checks = ",".join(f"{a}:{'ok' if v else 'FAIL'}" for a, v in r["all_passed"].items())
            trace = ",".join(f"{k}" for k in r["trace"]) or "-"
            print(f"| {key[0]},{key[1]} | {m} | {'y' if r['in_schema'] else '-'} | {trace} | {r.get('forge_path')} | "
                  f"{fmt(u.get('forge'), 2)} | {fmt(u.get('aiter_ps'), 2)} | {fmt(u.get('aiter_plain'), 2)} | "
                  f"{fmt(rat['forge/aiter_ps'])} | {fmt(rat['forge/aiter_plain'])} | {fmt(rat['aiter_plain/aiter_ps'])} | "
                  f"{ps_row} | {'/'.join(snr)} | {checks} | {'; '.join(f'{a}: {e[:80]}' for a, e in r['errors'].items()) or '-'} |")


if __name__ == "__main__":
    main()

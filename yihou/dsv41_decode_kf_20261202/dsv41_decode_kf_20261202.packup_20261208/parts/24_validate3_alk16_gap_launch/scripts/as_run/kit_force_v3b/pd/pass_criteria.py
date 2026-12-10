#!/usr/bin/env python3
"""pass_criteria.py <arm>=<run_dir> ...  (force kit v2, 2026-12-08): the serving evidence of every AKLR arm, read from
the D engine log <run_dir>/d0/server.log, plus the expected outcome per arm (PASS/FAIL/INFO lines).
Per arm:
  1. '[aiter] mxscale bpreshuffle' lines: total, per (N, K), and the subset on the 5 mxfp8_linear schema (N, K)
     (the weights forge2's opt-out 4db3492a keeps unshuffled).
  2. mxfp8_linear@1.0 from AKLR_TRACE: [aklr op] served / fallback (reasons) + [aklr plugin] aiter_mxfp8_blockscaled_linear.
  3. dsv4_sparse_decode@1.0 (smla) from AKLR_TRACE: served / not_qualified / inaccurate / no_workload / other.
Counts are DISTINCT points per process (AKLR_TRACE logs each distinct call once per process), as trace_summary.py.
Expected (user 2026-12-08): forces = smla served 84, not_qualified 0, inaccurate 0, GEMM served 0;
force = GEMM served > 0 and fewer bpreshuffle lines on the 5 (N, K) than arm on. Reference aln6: smla 40 / 32 / 12,
GEMM 0 op lines (plugin out_of_contract 4), bpreshuffle 204 lines all N:1280 K:5120 (none on the 5 (N, K))."""
import re
import sys
from collections import Counter

OUR5 = {(1792, 5120), (32768, 1280), (4608, 5120), (5120, 2304), (5120, 8192)}  # api._schema_shapes() of 4db3492a
OP = re.compile(r"\[aklr op\] pid=(\d+) contract=(\S+) scenario=(\S+) point=(.*?) result=(\w+) kernel=(\S+) reason=(\S+)")
PL = re.compile(r"\[aklr plugin\] pid=(\d+) framework=(\S+) target=(\S+) route=(\S+) result=(\w+) reason=(\S+)")
NK = re.compile(r"N:(\d+), *K:(\d+)")
GEMM, SMLA, GEMM_PL = "mxfp8_linear@1.0", "dsv4_sparse_decode@1.0", "aiter_mxfp8_blockscaled_linear"


def scan(path):
    bp, bp_nk, bp_unparsed = 0, Counter(), 0
    op = {GEMM: Counter(), SMLA: Counter()}
    pl = Counter()
    for line in open(path, errors="replace"):
        if "[aiter] mxscale bpreshuffle" in line:
            bp += 1
            m = NK.search(line)
            if m:
                bp_nk[(int(m[1]), int(m[2]))] += 1
            else:
                bp_unparsed += 1
            continue
        m = OP.search(line)
        if m and m[2] in op:
            op[m[2]]["served" if m[5] == "served" else m[7]] += 1
            continue
        m = PL.search(line)
        if m and m[3].rsplit(".", 1)[-1] == GEMM_PL:
            pl["served" if m[5] == "served" else f"{m[5]}:{m[6]}"] += 1
    return dict(bp=bp, bp_nk=bp_nk, bp_unparsed=bp_unparsed, bp_our5=sum(n for nk, n in bp_nk.items() if nk in OUR5),
                gemm=op[GEMM], smla=op[SMLA], gemm_pl=pl)


def fmt(c):
    return ", ".join(f"{k} {v}" for k, v in c.most_common()) or "-"


def main(args):
    arms = [a.split("=", 1) for a in args]
    res = {}
    print("## pass criteria (D server.log; distinct points per process)\n")
    print("| arm | bpreshuffle lines | of which on our 5 (N,K) | bpreshuffle (N,K) | mxfp8_linear op served | mxfp8_linear op "
          "fallback | plugin aiter_mxfp8_blockscaled_linear | smla served | smla not_qualified | smla inaccurate | "
          "smla no_workload | smla other |")
    print("|---" * 12 + "|")
    for name, run in arms:
        try:
            r = res[name] = scan(f"{run}/d0/server.log")
        except OSError as e:
            print(f"| {name} | missing D log: {e} |")
            continue
        g, s = r["gemm"], r["smla"]
        other = sum(v for k, v in s.items() if k not in ("served", "not_qualified", "inaccurate", "no_workload"))
        nk = ", ".join(f"N:{n} K:{k} x{c}" for (n, k), c in sorted(r["bp_nk"].items()))
        unp = f" (+{r['bp_unparsed']} unparsed)" if r["bp_unparsed"] else ""
        print(f"| {name} | {r['bp']} | {r['bp_our5']} | {nk or '-'}{unp} | "
              f"{g['served']} | {fmt(Counter({k: v for k, v in g.items() if k != 'served'}))} | {fmt(r['gemm_pl'])} | "
              f"{s['served']} | {s['not_qualified']} | {s['inaccurate']} | {s['no_workload']} | {other} |")
    print()

    def line(ok, what):
        print(f"- {'PASS' if ok else 'FAIL'} {what}")

    on = res.get("on")
    if "forces" in res:
        r = res["forces"]
        line(r["smla"]["served"] == 84, f"forces: smla served == 84 (got {r['smla']['served']})")
        line(r["smla"]["not_qualified"] == 0 and r["smla"]["inaccurate"] == 0,
             f"forces: smla not_qualified 0 / inaccurate 0 (got {r['smla']['not_qualified']} / {r['smla']['inaccurate']})")
        line(r["gemm"]["served"] == 0, f"forces: mxfp8_linear served == 0 (got {r['gemm']['served']})")
        if on:
            line(r["bp_nk"] == on["bp_nk"], f"forces: bpreshuffle (N,K) counts equal to on (forces {r['bp']}, on {on['bp']})")
    if "force" in res:
        r = res["force"]
        line(r["gemm"]["served"] > 0, f"force: mxfp8_linear served > 0 (got {r['gemm']['served']})")
        if on:
            if on["bp_our5"] == 0:
                print(f"- INFO force: bpreshuffle lines on our 5 (N,K): on 0, force {r['bp_our5']} -> 'fewer than on' cannot "
                      "be shown from this log (arm on logged none on these (N,K); aln6 logged none either)")
            else:
                line(r["bp_our5"] < on["bp_our5"], f"force: bpreshuffle lines on our 5 (N,K) fewer than on ({r['bp_our5']} < {on['bp_our5']})")
        line(r["smla"]["served"] == 84, f"force: smla served == 84 (got {r['smla']['served']})")
    if on:
        print(f"- INFO on: smla served/not_qualified/inaccurate {on['smla']['served']}/{on['smla']['not_qualified']}/"
              f"{on['smla']['inaccurate']} (aln6: 40/32/12); mxfp8_linear served {on['gemm']['served']} (aln6: 0)")


if __name__ == "__main__":
    main(sys.argv[1:])

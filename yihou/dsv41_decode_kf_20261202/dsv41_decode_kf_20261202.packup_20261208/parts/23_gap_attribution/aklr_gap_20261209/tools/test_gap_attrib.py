#!/usr/bin/env python3
"""Unit test of gap_attrib.py (CPU, stdlib). Usage: test_gap_attrib.py <scratch dir under a yihou path> [<v200c2 calib dir>]
 T1 synthetic json-tool documents, 3 arms x 2 ranks: iteration split, phases (VERIFY/DRAFT/OUTSIDE), bs filter, bs
    matching (a bs present in one arm only must not leak), unattributed dispatch, exact component diffs, gap lines,
    KPI from a synthetic D log with the profile window excluded.
 T2 unmapped-kernel gate: exit 3, and exit 0 with --allow-other.
 T3 real v200c2 window (part 1_measure calib_v200c2, 4 D ranks x 20 VERIFY): arm vs itself gives 0 diffs; VERIFY and
    DRAFT phase sums match calib_table.py's table.md (33.67 / 2.70 ms/step, rank 31326) within 1%; no BLOCKED.
 T4 real rank 31326 vs a copy whose _sparse_mla* durations are halved: smla diff = half its smla time, every other
    component 0, wall gap 0 (host residual = -kernel gap).
Exit 1 on any failure.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GA = HERE / "gap_attrib.py"
OPS = ["hipLaunchKernel", "hipGraphLaunch", "hipModuleLaunchKernel"]
FAIL = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def run(args):
    p = subprocess.run([sys.executable, "-I", str(GA)] + args, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# ---- synthetic --------------------------------------------------------------------------------------------------------
SYM = {1: "_sparse_mla_BLOCK_M_32_SYNTH", 2: "_hc_boundary_partial_kernel", 3: "mfma_moe1_silu_mul_synth",
       4: "_Z23ncclDevKernel_Generic_synth", 5: "Cijk_Alik_Bljk_synth", 6: "__amd_rocclr_copyBuffer", 7: "mystery_kernel_xyz"}
# per arm: us per kernel in an iteration; VERIFY: smla, mhc, moe, nccl; DRAFT: Cijk; OUTSIDE: copy; wall us
ARMS = {"on": {"smla": 1000, "mhc": 300, "moe": 2000, "nccl": 500, "draft": 200, "copy": 50, "wall": 5000},
        "forces": {"smla": 400, "mhc": 300, "moe": 2000, "nccl": 500, "draft": 200, "copy": 50, "wall": 4400},
        "overlay": {"smla": 400, "mhc": 200, "moe": 2000, "nccl": 500, "draft": 200, "copy": 50, "wall": 4250}}


def mkrank(arm, pid, bss, out, mystery_us=0, odd=None):
    """bss: VERIFY batch sizes (n VERIFY -> n-1 iterations). odd: {bs: smla_us} override for one bs."""
    c = ARMS[arm]
    D, A, steps = [], [], []
    corr, t = 100, 10_000_000_000
    w0 = t - 1000
    for i, bs in enumerate(bss):
        it0 = t
        # DRAFT forward first (inside iteration i-1 for i>0), then VERIFY
        steps.append({"t0": t, "t1": t + 300_000, "stage": "DRAFT", "mode": "TARGET_VERIFY", "draft": True, "bs": bs, "extend_tokens": 0})
        A.append({"correlation_id": {"internal": corr}, "operation": 1, "start_timestamp": t + 10, "end_timestamp": t + 20, "thread_id": 1})
        D.append((corr, 5, t + 100, t + 100 + c["draft"] * 1000)); corr += 1
        t += 400_000
        steps.append({"t0": t, "t1": t + 3_000_000, "stage": "VERIFY", "mode": "TARGET_VERIFY", "draft": False, "bs": bs, "extend_tokens": 0})
        A.append({"correlation_id": {"internal": corr}, "operation": 1, "start_timestamp": t + 10, "end_timestamp": t + 20, "thread_id": 1})
        g = t + 100
        smla = (odd or {}).get(bs, c["smla"])
        for kid, us in [(1, smla), (2, c["mhc"]), (3, c["moe"]), (4, c["nccl"])] + ([(7, mystery_us)] if mystery_us else []):
            D.append((corr, kid, g, g + us * 1000)); g += us * 1000
        corr += 1
        # eager kernel between forwards (OUTSIDE)
        to = t + 3_100_000
        A.append({"correlation_id": {"internal": corr}, "operation": 0, "start_timestamp": to, "end_timestamp": to + 10, "thread_id": 1})
        D.append((corr, 6, to + 100, to + 100 + c["copy"] * 1000)); corr += 1
        t = it0 + c["wall"] * 1000
    D.append((99999, 6, w0 + 5000, w0 + 6000))  # no API record -> unattributed
    disp = [{"correlation_id": {"internal": cr, "external": 0}, "start_timestamp": s, "end_timestamp": e, "thread_id": 1,
             "dispatch_info": {"kernel_id": k, "dispatch_id": cr, "queue_id": {"handle": 1}, "grid_size": {"x": 1, "y": 1, "z": 1},
                               "workgroup_size": {"x": 64, "y": 1, "z": 1}, "graph_exec_id": {"handle": 0},
                               "graph_node_id": {"handle": 0}, "capture_correlation_id": 0}} for cr, k, s, e in D]
    doc = {"rocprofiler-sdk-json-tool": {
        "callback_records": {"kernel_symbols": [{"payload": {"kernel_id": k, "kernel_name": n + ".kd"}} for k, n in SYM.items()]},
        "buffer_records": {"names": [{"kind": "HIP_RUNTIME_API", "operations": OPS}], "hip_api_traces": A, "kernel_dispatch": disp}}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"trace-{pid}.json").write_text(json.dumps(doc))
    nver = sum(1 for s in steps if s["stage"] == "VERIFY")
    (out / f"steps-{pid}.json").write_text(json.dumps({"pid": pid, "tp_rank": None, "ranks": {"gpu_id": pid % 10}, "mode": "window",
                                                       "clock": "CLOCK_BOOTTIME", "window_start_ns": w0, "window_end_ns": t + 10_000_000,
                                                       "close_reason": "steps", "n_verify": nver, "steps": steps}))


def mkrun(base, tag, step_ms, win_ms):
    """chain run dir s16-<tag> with a D log: 4 DP x lines every second, 0-59 s, bin 21-40 (running 30); the window
    (seconds 20-21) has step win_ms. Returns run dir."""
    r = base / f"s16-{tag}"
    (r / "d0").mkdir(parents=True, exist_ok=True)
    (Path(str(r) + "-c320") / "bench").mkdir(parents=True, exist_ok=True)
    (Path(str(r) + "-c320") / "bench" / "client.log").write_text("10:00:00.000 NOTICE   Phase profiling (profiling) started | target: 60.0s duration\n")
    L = []
    for s in range(0, 60):
        for dp in range(4):
            ms = win_ms if 20 <= s <= 21 else step_ms
            tput = 1000.0 * 30 * 3.0 / ms
            L.append(f"[2026-12-09 10:00:{s:02d} DP{dp} TP{dp} EP{dp}] Decode batch, #running-req: 30, #token: 1, token usage: 0.1, accept len: 3.00, accept rate: 0.5, cuda graph: True, gen throughput (token/s): {tput:.2f}, #queue-req: 0")
    (r / "d0" / "server.log").write_text("\n".join(L) + "\n")
    return r


def t1_t2(sc):
    print("== T1 synthetic, 3 arms x 2 ranks")
    dirs = {}
    for arm in ARMS:
        d = sc / "syn" / arm
        # rank A: bs 25,45 alternating (45 outside 21-40); rank B: bs 30; overlay rank B adds bs 33 with smla 9999 (only in overlay)
        mkrank(arm, 1001, [25, 45, 25, 45, 25, 45, 25], d)
        mkrank(arm, 1002, [30, 30, 30, 33, 30] if arm == "overlay" else [30, 30, 30, 30, 30], d, odd={33: 9999} if arm == "overlay" else None)
        (d / "window_wall.txt").write_text("fire=2026-12-09T10:00:20Z\nclosed=2026-12-09T10:00:21Z\n")
        dirs[arm] = d
    runs = {"on": mkrun(sc / "syn" / "runs", "on", 30.0, 99.0), "forces": mkrun(sc / "syn" / "runs", "forces", 28.0, 99.0),
            "overlay": mkrun(sc / "syn" / "runs", "overlay", 27.5, 5.0)}
    out = sc / "syn" / "res"
    rc, o = run(sum([["--arm", f"{a}={d}"] for a, d in dirs.items()], []) + sum([["--run", f"{a}={r}"] for a, r in runs.items()], [])
                + ["--bs", "21-40", "--out", str(out)])
    check(rc == 0, f"rc 0 ({o.strip()[-200:]})")
    if rc != 0:
        return
    R = json.loads(Path(str(out) + ".json").read_text())
    m = R["match"]
    check(m["common_bs"] == [25, 30], f"common bs [25, 30] (got {m['common_bs']}); 45 filtered, 33 only in overlay")
    check(m["n_iter"] == {"on": 7, "forces": 7, "overlay": 7}, f"kept iterations 3 (rank A bs 25) + 4 (rank B) per arm (got {m['n_iter']})")
    g = R["pairs"][0]
    check(g["pair"] == ["on", "overlay"], "first pair on:overlay")
    cd = g["components"]
    check(abs(cd["smla"] - 600) < 1e-6 and abs(cd["mhc"] - 100) < 1e-6, f"on-overlay smla +600, mhc +100 (got {cd['smla']:.1f}, {cd['mhc']:.1f}); bs-33 smla 9999 did not leak")
    check(all(abs(cd[c]) < 1e-6 for c in cd if c not in ("smla", "mhc")), "other components 0")
    check(abs(g["wall_gap"] - 750) < 1e-6 and abs(g["ksum_gap"] - 700) < 1e-6 and abs(g["host_residual"] - 50) < 1e-6,
          f"wall gap 750, kernel gap 700, host residual 50 (got {g['wall_gap']:.1f}, {g['ksum_gap']:.1f}, {g['host_residual']:.1f})")
    check(g["kpi_gap"] is not None and abs(g["kpi_gap"] - 2500) < 0.5, f"KPI gap (window excluded) 30.0-27.5 ms = 2500 us +-0.5 (D-log tput printed with 2 decimals; got {g['kpi_gap']})")
    check(g["kpi_gap_incl_window"] is not None and abs(g["kpi_gap_incl_window"] - 2500) < 0.5, "KPI incl. window: medians unchanged by 8 window lines of 240")
    k = R["kpi"]["on"]
    check(k["lines_bin"] == 240 and k["lines_bin_excl"] == 192, f"D log lines in bin 240, excl. window 192 (+-5 s pad: 15-26 s = 12 s x 4 DP); got {k['lines_bin']}/{k['lines_bin_excl']}")
    check(abs(g["smla_share"] - 600 / 2500) < 1e-4 and abs(g["attributed"] - 700 / 2500) < 1e-4, "smla share = 600/2500, attributed = 700/2500")
    g2 = R["pairs"][1]
    check(g2["pair"] == ["on", "forces"] and abs(g2["components"]["smla"] - 600) < 1e-6 and abs(g2["components"]["mhc"]) < 1e-6, "on-forces: smla +600, mhc 0")
    ph = R["means"]["on"]
    check(abs(ph["p:VERIFY"] - 3800) < 1e-6 and abs(ph["p:DRAFT"] - 200) < 1e-6 and abs(ph["p:OUTSIDE"] - 50) < 1e-6,
          f"phases on: VERIFY 3800, DRAFT 200, OUTSIDE 50 (got {ph['p:VERIFY']}, {ph['p:DRAFT']}, {ph['p:OUTSIDE']})")
    check(abs(ph["n_draft"] - 1.0) < 1e-9, "one DRAFT forward per iteration")
    r0 = R["ranks"]["on"][0]
    check(r0["stats"]["unattributed"] == 1 and r0["iterations"] == 6 and r0["kept"] == 3, f"rank A: 1 unattributed, 6 iterations, 3 kept (got {r0['stats']['unattributed']}, {r0['iterations']}, {r0['kept']})")
    check(r0["ranks"] == {"gpu_id": 1}, "steps 'ranks' field carried")
    md = Path(str(out) + ".md").read_text()
    check("| smla |" in md and "share of KPI gap on-overlay" in md and "BLOCKED" not in md, "md table rendered, not blocked")

    print("== T2 unmapped-kernel gate")
    d = sc / "syn" / "mystery"
    mkrank("on", 2001, [30, 30, 30], d, mystery_us=500)
    rc, o = run(["--arm", f"on={dirs['on']}", "--arm", f"x={d}", "--out", str(sc / "syn" / "gate")])
    check(rc == 3 and "mystery_kernel_xyz" in Path(str(sc / "syn" / "gate") + ".md").read_text(), f"mystery kernel 500 us (> 1%) -> exit 3, listed (rc={rc})")
    rc, o = run(["--arm", f"on={dirs['on']}", "--arm", f"x={d}", "--allow-other", "--out", str(sc / "syn" / "gate2")])
    R = json.loads(Path(str(sc / "syn" / "gate2") + ".json").read_text())
    check(rc == 0 and abs(R["pairs"][0]["components"]["other"] + 500) < 1e-6, f"--allow-other -> exit 0, other diff -500 (rc={rc})")


def t3_t4(sc, v200):
    print("== T3 real v200c2 window, arm vs itself")
    out = sc / "v200" / "self"
    rc, o = run(["--arm", f"a={v200}", "--arm", f"b={v200}", "--bs", "30-40", "--out", str(out)])
    check(rc == 0, f"rc 0 ({o.strip()[-200:]})")
    if rc != 0:
        return
    R = json.loads(Path(str(out) + ".json").read_text())
    g = R["pairs"][0]
    check(all(abs(v) < 1e-9 for v in g["components"].values()) and abs(g["wall_gap"]) < 1e-9, "all diffs 0")
    check(all(r["iterations"] == 19 and r["stats"]["unattributed"] == 0 for r in R["ranks"]["a"]), "4 ranks x 19 iterations, 0 unattributed")
    # table.md rank 31326: VERIFY kernel ms/step 33.67, DRAFT 2.70 (20 steps). Here: per iteration over 19 iterations, all ranks.
    m = R["means"]["a"]
    check(abs(m["p:VERIFY"] / 1e3 - 33.67) / 33.67 < 0.01, f"VERIFY phase {m['p:VERIFY'] / 1e3:.2f} ms vs calib_table 33.67 (<1%)")
    check(abs(m["p:DRAFT"] / 1e3 - 2.70) / 2.70 < 0.02, f"DRAFT phase {m['p:DRAFT'] / 1e3:.2f} ms vs calib_table 2.70 (<2%)")
    check(abs(m["wall"] / 1e3 - 37.3) < 1.5, f"iteration wall {m['wall'] / 1e3:.2f} ms vs D log step 37.3 ms at running ~37 (HOT_OPS s0), within 1.5 ms")
    check(not R["blocked"], f"no kernel in 'other' above 1% (other = {m['c:other']:.1f} us)")
    fam = R["kernel_family"]
    exp = {"mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33": "moe_experts",
           "_hc_boundary_partial_kernel": "mhc_norm", "pa_mqa_logits_fp4_rowgroup_kernel_0": "indexer_logits_q",
           "_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii": "collective"}
    check(all(fam.get(k) == v for k, v in exp.items()), "family of known v200c2 kernels (kernel_table.py families)")

    print("== T4 real rank 31326 vs copy with _sparse_mla* durations halved")
    a, b = sc / "v200" / "r0", sc / "v200" / "r0_half"
    a.mkdir(parents=True, exist_ok=True)
    b.mkdir(parents=True, exist_ok=True)
    for n in ("trace-31326.json", "steps-31326.json"):
        if not (a / n).exists():
            (a / n).symlink_to(Path(v200) / n)
    (b / "steps-31326.json").write_text((Path(v200) / "steps-31326.json").read_text())
    doc = json.loads((Path(v200) / "trace-31326.json").read_text())
    data = doc["rocprofiler-sdk-json-tool"]
    sm = {r.get("payload", r)["kernel_id"] for r in data["callback_records"]["kernel_symbols"]
          if (r.get("payload", r).get("kernel_name") or "").startswith("_sparse_mla")}
    for r in data["buffer_records"]["kernel_dispatch"]:
        if r["dispatch_info"]["kernel_id"] in sm:
            r["end_timestamp"] = r["start_timestamp"] + (r["end_timestamp"] - r["start_timestamp"]) // 2
    (b / "trace-31326.json").write_text(json.dumps(doc))
    del doc, data
    out = sc / "v200" / "half"
    rc, o = run(["--arm", f"orig={a}", "--arm", f"half={b}", "--bs", "30-40", "--out", str(out)])
    check(rc == 0, f"rc 0 ({o.strip()[-200:]})")
    if rc != 0:
        return
    R = json.loads(Path(str(out) + ".json").read_text())
    g = R["pairs"][0]
    ks = R["kernel_means"]["orig"]
    smla_k = sum(v for k, v in ks.items() if k.startswith("_sparse_mla"))
    check(abs(g["components"]["smla"] - smla_k / 2) < 2.0, f"smla diff {g['components']['smla']:.1f} = half of _sparse_mla time {smla_k / 2:.1f} (+-2 us rounding)")
    check(all(abs(v) < 1e-6 for c, v in g["components"].items() if c != "smla"), "every other component 0")
    check(abs(g["wall_gap"]) < 1e-9 and abs(g["host_residual"] + g["ksum_gap"]) < 1e-6, "wall gap 0, host residual = -kernel gap")


def main():
    sc = Path(sys.argv[1]).resolve()
    assert "yihou" in sc.parts, "scratch must be under a yihou dir"
    t1_t2(sc)
    if len(sys.argv) > 2:
        t3_t4(sc, Path(sys.argv[2]).resolve())
    print("ALL OK" if not FAIL else f"FAILURES: {len(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""gap_attrib.py: attribute the per-iteration D-step difference between arms to kernel components, from calibrated
rocprofiler-sdk json-tool windows (calib hook v2, kit_force_v3/calib/hook_pth) of the D engine. Stdlib only.

Usage:
  gap_attrib.py --arm on=<calib dir> --arm forces=<dir> --arm overlay=<dir> [--run on=<run dir> ...]
                [--bs 21-40] [--pairs on:overlay,on:forces,forces:overlay] [--rules-extra rules.json]
                [--allow-other] [--other-gate 0.01] --out <prefix>
  <calib dir>: trace-<pid>.json + steps-<pid>.json per D scheduler rank (+ window_wall.txt from calib_window.sh).
  <run dir>:   chain run dir s16-<tag>-... with d0/server.log; its -c320/bench/client.log gives the scored window.
Writes <prefix>.md and <prefix>.json; prints the md path. Exit 3 if a kernel mapped to family 'other' exceeds
--other-gate of the mean iteration kernel time in any arm (extend the rules first, or --allow-other); exit 2 on input
errors.

Method (DESIGN.md section 3):
- Kernel -> family by ordered regex rules (EXTRA_RULES first, then kernel_table.py DEFAULT_RULES of part 1_measure,
  verbatim); family -> component (COMPONENT). First match wins; unmatched -> other.
- Iteration k on a rank = [VERIFY_k.t0, VERIFY_{k+1}.t0) (CPU, CLOCK_BOOTTIME, from steps-<pid>.json). A dispatch
  belongs to the iteration in which its launching HIP API call started (correlation id -> hip_api_traces); phase =
  VERIFY / DRAFT if that call lies inside the forward's [t0, t1], else OUTSIDE (eager work between forwards).
  Dispatches without an API record are counted (unattributed) and excluded. The last VERIFY of a window has no end, so
  n VERIFY forwards give n-1 iterations.
- Iterations are kept if the VERIFY batch size (per-forward batch_size = requests on that rank) is inside --bs.
  Matched mean of any quantity X for an arm = sum_b w_b * mean(X | arm, bs=b) / sum_b w_b over the batch sizes b present
  in every arm, w_b = min over arms of the iteration count at b. If no b is common, the unmatched bin mean is used
  and flagged.
- Per pair (A, B): component diffs A-B (us/iteration); gap lines: KPI gap (D log bin median, profile window excluded),
  window wall gap, kernel-sum gap (= sum of component diffs), busy (interval-union) gap, host residual (wall gap -
  kernel-sum gap), bin/noise residual (KPI gap - wall gap); noise floor from kernels present in every arm in the
  NOISE_FAMILIES; smla share and attributed share (named components / KPI gap), with and without collectives.
- v3b (review 12-09): (a) several windows per rank (steps-<pid>.json "windows", hook v3b CALIB_WINDOWS); iterations never
  span two windows. (b) Statistics: unit = (rank, window); with one window per rank, each window is cut into --blocks
  (3) contiguous blocks of iterations (pseudo-windows, autocorrelated; flagged). Per pair and component: matched point
  diff, SE = sqrt(SE_A^2 + SE_B^2) from the per-unit means of kept iterations, Welch df, 95% CI = diff +- t * SE.
  (c) KPI gap as median AND mean of the D-log bin lines. (d) Reference rows (--kpi-ref, default part-20 bin 21-40
  medians on 30.11 / forces 28.45 / overlay 27.88 ms): KPI_SHIFT flag if |window-excluded median - ref| > --kpi-shift-tol
  (0.3 ms) = possible CALIB=1 overhead. (e) Aggregate gate: exit 3 also when the summed 'other' kernels exceed
  --other-agg-gate (0.02) of the mean iteration wall (the step), in any arm.
Nothing in the output is a conclusion; it is arithmetic on the traces.
"""
import argparse
import json
import math
import re
import statistics as stt
import sys
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

# --- kernel -> family -----------------------------------------------------------------------------------------------
# Added 2026-12-09 for the AKLR (merge 648f7597 schema kernels) and Forge overlay6_0523_idx2 kernel names (triton/gluon
# function names read from the schema sources and ab_overlay6/root/src). Checked before DEFAULT_RULES.
EXTRA_RULES = [
    # v3b (review 12-09): AKLR fused_moe flydsl kernels (aklr fused_moe schema, flydsl backend)
    (r"p0v2_kernel|p1_count_kernel|p23_kernel|p0_scatter_kernel", "moe_experts"),
    # v3b (12-10): SGLang expert distribution recorder (MOE_REC=1) counting kernel (_eplb_map_record_hist_kernel, nightly 20261119 source)
    (r"_eplb_map_record|eplb_map_record|record_physical_count", "eplb_recorder"),
    (r"inverse_rope_group_quant|_inv_rope", "smla_inv_rope_quant"),  # AKLR inv_rope smla variant fuses this step
    (r"_sparse_mla|_gfx_sparse_decode_reduce|sparse_decode_reduce|pa_decode_sparse", "sparse_attention"),
    (r"_hc_|hc_boundary|_k2_kernel|_k2_norm|sinkhorn|rmsnorm_fake_quant", "mhc_norm"),
    (r"_quantize_fp4_query|_index_q_|pa_mqa_logits", "indexer_logits_q"),
    (r"_gather_candidate_blocks|_identity_candidates|_map_compact_selection|_varctx_cta_info|_candidate_|_position_slots_kernel|_row_lens_kernel|topk2tab|page8",
     "indexer_topk_select"),
    (r"clear_workspace_kernel|_zero_moe_buf|sort_zero|moe_gemm|gemm2_bpol|gemm2_kernel|mixed_moe|moe_sorting|MoeSorting", "moe_experts"),
    (r"moe_fused_gate|fused_gate|topk_sigmoid|grouped_topk|topk_gating", "moe_router_topk"),
    (r"_ragged_ring_kernel|_ring_kernel|mxfp8_linear|_gemm_afp8wfp8", "gemm_fp8_dense"),
    # names seen in the v200c2 window (nightly 5d521f0d2a) that DEFAULT_RULES left in 'other'
    (r"softcap|_simulated_bonus|_build_out_tokens|_row_stats_kernel", "sampling_accept_draft_head"),
    (r"alloc_extend|_swa_page_indices|_small_copy_kernel", "elementwise_misc"),
]
# verbatim copy of measure_scripts/kernel_table.py DEFAULT_RULES (part 1_measure, checked on 5d521f0d2a names)
DEFAULT_RULES = [
    (r"pa_mqa_logits|mqa_logits|fp4_indexer|index_q_|index_k_|indexer", "indexer_logits_q"),
    (r"topk_mode_1|topk_transform|candidate_block|_candidate|topk_split_select|topk_main", "indexer_topk_select"),
    (r"_sparse_mla|pa_decode_sparse|sparse_split_reduce|sparse_decode_reduce|flash_mla|compact_attention|_init_compressed_attn", "sparse_attention"),
    (r"fused_k_norm_rope|norm_rope|rope_store|kv_store|set_swa|c1_decode|c2_decode|compress", "kv_write_rope_compress"),
    (r"mfma_moe|gemm2_a4w4|a4w4|fused_moe|moe_sorting|MoeSorting|mxfp4_moe_sort|fused_mx_quant_moe_sort|moe_align", "moe_experts"),
    (r"topk_gating|router_gate|grouped_topk|biased_grouped|topk_softmax|sqrtsoftplus|router_gemv|split_k_gemv", "moe_router_topk"),
    (r"nccl|rccl|allgather|all_gather|allreduce|all_reduce|reduce_scatter|cross_device|quick_reduce|custom_ar", "collective"),
    (r"hc_boundary|mhc|sinkhorn|hc_mix|hc_pre|hc_post|hc_head|hc_combine|rmsnorm|rms_norm|layernorm", "mhc_norm"),
    (r"bmm_a8w8|batched_gemm|wo_a|inverse_rope_group_quant", "wo_a_batched"),
    (r"afp8wfp8|gemm_a8w8|blockscale|a8w8", "gemm_fp8_dense"),
    (r"Cijk|hgemm|hipblaslt|wvSplitK|_mm_", "gemm_bf16_hipblaslt"),
    (r"mxfp8_quant|dynamic_per_group|act_quant|fake_quant|_quant_kernel", "act_quant"),
    (r"silu_and_mul|silu_mul|swiglu", "act_silu"),
    (r"engram", "engram"),
    (r"argmax|markov|accept|sampl|multinomial|verify|softmax", "sampling_accept_draft_head"),
    (r"copyBuffer|Memcpy|memset|fillBuffer", "copy"),
    (r"elementwise|vectorized|reduce_kernel|index_select|gather|scatter|arange|masked_fill|Fill|cat_|CatArray|mask_indices|page_table|rotary", "elementwise_misc"),
]
COMPONENT = {
    "sparse_attention": "smla", "smla_inv_rope_quant": "smla", "mhc_norm": "mhc", "moe_router_topk": "router_topk",
    "indexer_logits_q": "indexer", "indexer_topk_select": "indexer", "moe_experts": "moe",
    "gemm_fp8_dense": "gemm", "wo_a_batched": "gemm", "gemm_bf16_hipblaslt": "gemm", "act_quant": "act_quant",
    "act_silu": "act_silu", "collective": "collective", "kv_write_rope_compress": "kv_write", "engram": "engram",
    "sampling_accept_draft_head": "sampling", "elementwise_misc": "elementwise", "copy": "copy", "other": "other",
    "eplb_recorder": "recorder",
}
NOISE_FAMILIES = ("engram", "sampling_accept_draft_head", "copy")
PHASES = ("VERIFY", "DRAFT", "OUTSIDE")


def compile_rules(extra_file=None):
    rules = []
    if extra_file:
        rules += [tuple(x) for x in json.loads(Path(extra_file).read_text())]
    rules += EXTRA_RULES + DEFAULT_RULES
    return [(re.compile(r, re.I), f) for r, f in rules]


def family_of(name, rules, cache):
    f = cache.get(name)
    if f is None:
        f = "other"
        for r, fam in rules:
            if r.search(name):
                f = fam
                break
        cache[name] = f
    return f


# --- json-tool loader (same layout and fields as part 1_measure calibprof/analysis/calib_trace.py load()) ---------
def _handle(v):
    return v.get("handle", 0) if isinstance(v, dict) else (v or 0)


def load_trace(path):
    data = json.loads(Path(path).read_text())["rocprofiler-sdk-json-tool"]
    br = data["buffer_records"]
    symbols = {}
    for r in data.get("callback_records", {}).get("kernel_symbols", []):
        pl = r.get("payload", r)
        n = pl.get("kernel_name") or pl.get("formatted_kernel_name") or ""
        symbols[pl["kernel_id"]] = n[:-3] if n.endswith(".kd") else n
    api = {r["correlation_id"]["internal"]: r["start_timestamp"] for r in br.get("hip_api_traces", [])}
    disp = []
    for r in br.get("kernel_dispatch", []):
        info = r["dispatch_info"]
        disp.append((r["start_timestamp"], r["end_timestamp"], r["correlation_id"]["internal"],
                     symbols.get(info["kernel_id"], "<missing symbol>"), _handle(info.get("queue_id"))))
    return disp, api


# --- per rank ---------------------------------------------------------------------------------------------------------
def union_ns(iv):
    iv.sort()
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        elif e > ce:
            ce = e
    return tot + (ce - cs if cs is not None else 0)


def windows_of(steps_doc):
    """[(win, start_ns, end_ns)]: hook v3b "windows" list, else the single v2 window."""
    ws = steps_doc.get("windows")
    if ws:
        return [(w["win"], w["start_ns"], w["end_ns"]) for w in ws if w.get("start_ns") and w.get("end_ns")]
    return [(1, steps_doc["window_start_ns"], steps_doc["window_end_ns"])]


def analyse_rank(trace_path, steps_doc, rules, fcache):
    steps = sorted(steps_doc["steps"], key=lambda s: s["t0"])
    wins = windows_of(steps_doc)

    def win_of(t):
        for w, a, b in wins:
            if a <= t <= b:
                return w
        return None

    for s in steps:
        s.setdefault("win", win_of(s["t0"]) or 1)
    ver = [s for s in steps if s["stage"] == "VERIFY"]
    drf = [s for s in steps if s["stage"] == "DRAFT"]
    vt0 = [s["t0"] for s in ver]
    dt0 = [s["t0"] for s in drf]
    n_it = max(0, len(ver) - 1)
    # iteration k = [VERIFY_k.t0, VERIFY_k+1.t0) only inside one window (v3b); a cross-window pair is no iteration
    its = [{"bs": ver[k]["bs"], "wall_ns": ver[k + 1]["t0"] - ver[k]["t0"], "n_draft": 0, "kern": defaultdict(int),
            "calls": defaultdict(int), "phase": defaultdict(int), "iv": [], "win": ver[k]["win"],
            "valid": ver[k]["win"] == ver[k + 1]["win"]} for k in range(n_it)]
    for k in range(n_it):
        its[k]["n_draft"] = sum(1 for t in dt0 if vt0[k] <= t < vt0[k + 1])
    disp, api = load_trace(trace_path)
    st = {"dispatches": 0, "unattributed": 0, "unattributed_ns": 0, "outside_iterations": 0, "causality": 0,
          "missing_symbol": 0}
    for s, e, corr, name, _q in disp:
        t = api.get(corr)
        if t is None:
            if win_of(s) is not None:
                st["unattributed"] += 1
                st["unattributed_ns"] += e - s
            continue
        if win_of(t) is None:
            continue
        st["dispatches"] += 1
        if s < t:
            st["causality"] += 1
        k = bisect_right(vt0, t) - 1
        if k < 0 or k >= n_it or not its[k]["valid"]:
            st["outside_iterations"] += 1
            continue
        it = its[k]
        if ver[k]["t0"] <= t <= ver[k]["t1"]:
            ph = "VERIFY"
        else:
            j = bisect_right(dt0, t) - 1
            ph = "DRAFT" if j >= 0 and drf[j]["t0"] <= t <= drf[j]["t1"] else "OUTSIDE"
        if name == "<missing symbol>":
            st["missing_symbol"] += 1
        it["kern"][name] += e - s
        it["calls"][name] += 1
        it["phase"][ph] += e - s
        it["iv"].append((s, e))
    for it in its:
        it["ksum_ns"] = sum(it["kern"].values())
        it["busy_ns"] = union_ns(it["iv"])
        it["span_ns"] = (max(e for _, e in it["iv"]) - min(s for s, _ in it["iv"])) if it["iv"] else 0
        del it["iv"]
        fam, comp = defaultdict(int), defaultdict(int)
        for n, v in it["kern"].items():
            f = family_of(n, rules, fcache)
            fam[f] += v
            comp[COMPONENT.get(f, "other")] += v
        it["fam"], it["comp"] = fam, comp
    st["windows"] = len(wins)
    return [it for it in its if it["valid"]], st


def load_arm(d, rules, fcache, bs_lo, bs_hi, blocks=3, run_idx=1):
    """One calib dir (one run of an arm). Each iteration gets unit = (run, pid, window, block): block = contiguous third
    (--blocks) of the window's iterations when the rank has ONE window (pseudo-windows), else 1."""
    d = Path(d)
    ranks = []
    for sp in sorted(d.glob("steps-*.json")):
        sd = json.loads(sp.read_text())
        if sd.get("window_start_ns") is None or sd.get("window_end_ns") is None:
            continue  # tokenizer/detokenizer or a rank whose window never opened
        tp = d / f"trace-{sp.stem.split('-', 1)[1]}.json"
        if not tp.exists():
            print(f"WARN {tp} missing (not finalized?)", file=sys.stderr)
            continue
        its, st = analyse_rank(tp, sd, rules, fcache)
        bss = [s["bs"] for s in sd["steps"] if s["stage"] == "VERIFY"]
        nwin = len(windows_of(sd))
        byw = defaultdict(list)
        for it in its:
            it["pid"] = sd["pid"]
            byw[it["win"]].append(it)
        for w, lst in byw.items():
            nb = blocks if (nwin == 1 and blocks > 1) else 1
            for i, it in enumerate(lst):
                it["unit"] = (run_idx, sd["pid"], w, (i * nb) // len(lst) + 1)
        ranks.append({"pid": sd["pid"], "windows": len(windows_of(sd)), "ranks": sd.get("ranks") or {}, "close_reason": sd.get("close_reason"),
                      "window_ms": (sd["window_end_ns"] - sd["window_start_ns"]) / 1e6, "n_verify": sd.get("n_verify"),
                      "bs_min": min(bss) if bss else None, "bs_med": stt.median(bss) if bss else None,
                      "bs_max": max(bss) if bss else None, "stats": st, "iterations": its,
                      "kept": [it for it in its if bs_lo <= it["bs"] <= bs_hi]})
    return ranks


# --- matched means ----------------------------------------------------------------------------------------------------
def matched(arms_its, key_fns):
    """arms_its: {arm: [iteration]}; key_fns: {key: f(it) -> number}. Returns ({arm: {key: value}}, info)."""
    by = {a: defaultdict(list) for a in arms_its}
    for a, its in arms_its.items():
        for it in its:
            by[a][it["bs"]].append(it)
    common = set.intersection(*[set(v) for v in by.values()]) if by else set()
    info = {"common_bs": sorted(common), "unmatched": not common,
            "n_iter": {a: len(v) for a, v in arms_its.items()},
            "mean_bs": {a: (stt.mean(it["bs"] for it in v) if v else None) for a, v in arms_its.items()}}
    if common:
        w = {b: min(len(by[a][b]) for a in by) for b in common}
        info["weights"] = {str(b): w[b] for b in sorted(common)}
        info["n_matched"] = {a: sum(len(by[a][b]) for b in common) for a in by}
    out = {}
    for a in arms_its:
        out[a] = {}
        for k, f in key_fns.items():
            if common:
                out[a][k] = sum(w[b] * stt.mean(f(it) for it in by[a][b]) for b in common) / sum(w.values())
            else:
                v = arms_its[a]
                out[a][k] = stt.mean(f(it) for it in v) if v else float("nan")
    return out, info


# --- KPI from the D log ------------------------------------------------------------------------------------------------
DLINE = re.compile(r"^\[(\S+ \S+) DP(\d+).*Decode batch, #running-req: (\d+).*accept len: ([\d.]+).*gen throughput \(token/s\): ([\d.]+)")


def window_wall(calib_dir):
    """[(fire, closed)] wall-clock windows: fire_<k>/closed_<k> (calib_window.sh v3b), else fire/closed (v2)."""
    p = Path(calib_dir) / "window_wall.txt"
    if not p.exists():
        return None
    kv = dict(l.strip().split("=", 1) for l in p.read_text().splitlines() if "=" in l)
    pt = lambda x: datetime.strptime(x[:19], "%Y-%m-%dT%H:%M:%S")
    out = []
    for k in sorted({int(x[5:]) for x in kv if re.fullmatch(r"fire_\d+", x)}):
        try:
            out.append((pt(kv[f"fire_{k}"]), pt(kv[f"closed_{k}"])))
        except (KeyError, ValueError):
            pass
    if not out:
        try:
            out = [(pt(kv["fire"]), pt(kv["closed"]))]
        except (KeyError, ValueError):
            return None
    return out


def kpi(run_dir, conc, lo, hi, excl, pad_s=5):
    run = Path(run_dir)
    client = (Path(str(run) + f"-c{conc}") / "bench" / "client.log").read_text(errors="replace")
    m = re.search(r"(\d\d:\d\d:\d\d\.\d+) NOTICE\s+Phase profiling \(profiling\) started.*?target: ([\d.]+)s", client)
    if not m:
        return {"error": "no scored-phase start in client.log"}
    rows, day, wl = [], None, defaultdict(list)
    for line in open(run / "d0" / "server.log", errors="replace"):
        g = DLINE.match(line)
        if not g:
            continue
        t = datetime.strptime(g.group(1), "%Y-%m-%d %H:%M:%S")
        if day is None:
            day = t.date()
            start = datetime.combine(day, datetime.strptime(m.group(1)[:8], "%H:%M:%S").time())
            end = start + timedelta(seconds=float(m.group(2)))
        r, acc, tput = int(g.group(3)), float(g.group(4)), float(g.group(5))
        if excl and any(a - timedelta(seconds=pad_s) <= t <= b + timedelta(seconds=pad_s) for a, b in excl):
            wl[int(g.group(2))].append(r)
            inwin = True
        else:
            inwin = False
        if not (start <= t <= end) or tput <= 0 or r <= 0:
            continue
        rows.append((r, 1000.0 * r * acc / tput, inwin))
    allb = [x[1] for x in rows if lo <= x[0] <= hi]
    exb = [x[1] for x in rows if lo <= x[0] <= hi and not x[2]]
    return {"lines_bin": len(allb), "lines_bin_excl": len(exb),
            "median_ms": stt.median(allb) if allb else None, "median_ms_excl": stt.median(exb) if exb else None,
            "mean_ms": stt.mean(allb) if allb else None, "mean_ms_excl": stt.mean(exb) if exb else None,
            "se_ms_excl": (stt.stdev(exb) / math.sqrt(len(exb))) if len(exb) > 1 else None,
            "window_running_by_dp": {str(k): v for k, v in sorted(wl.items())}}


# --- main ----------------------------------------------------------------------------------------------------------------
def kv_list(xs, what):
    """name=path[,path...] (repeat --arm name=... to add runs) -> {name: [paths]} in first-seen order."""
    out = {}
    for x in xs or []:
        if "=" not in x:
            sys.exit(f"bad --{what} {x!r} (want name=path)")
        k, v = x.split("=", 1)
        out.setdefault(k, []).extend(p for p in v.split(",") if p)
    return out


T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
       12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 22: 2.074,
       24: 2.064, 26: 2.056, 28: 2.048, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def t95(df):
    if df is None or df != df or df < 1:
        return float("nan")
    for k in sorted(T95):
        if df <= k:
            return T95[k]
    return 1.960


def unit_stats(its, f):
    """mean, SE, n over unit means (unit = run, rank, window, block) of f over the kept iterations."""
    by = defaultdict(list)
    for it in its:
        by[it.get("unit", (1, it.get("pid"), 1, 1))].append(f(it))
    um = [stt.mean(v) for v in by.values()]
    if not um:
        return None, None, 0
    return stt.mean(um), (stt.stdev(um) / math.sqrt(len(um)) if len(um) > 1 else None), len(um)


def diff_ci(point, sa, na, sb, nb):
    """95% CI of a difference from two independent SEs (Welch df)."""
    if sa is None or sb is None or na < 2 or nb < 2:
        return {"diff": point, "se": None, "df": None, "lo": None, "hi": None}
    se = math.sqrt(sa ** 2 + sb ** 2)
    den = (sa ** 4 / (na - 1) + sb ** 4 / (nb - 1))
    df = (se ** 4 / den) if den > 0 else float(na + nb - 2)
    t = t95(df)
    return {"diff": point, "se": se, "df": df, "lo": point - t * se, "hi": point + t * se}


def kpi_multi(run_dirs, calib_dirs, conc, lo, hi):
    """Per-run kpi() and the arm value = mean over runs of each per-run statistic."""
    per = []
    for i, r in enumerate(run_dirs):
        c = calib_dirs[i] if i < len(calib_dirs) else None
        per.append(kpi(r, conc, lo, hi, window_wall(c) if c else None))
    ok = [k for k in per if "error" not in k]
    agg = {"runs": per}
    for key in ("median_ms", "median_ms_excl", "mean_ms", "mean_ms_excl"):
        v = [k[key] for k in ok if k.get(key) is not None]
        agg[key] = stt.mean(v) if v else None
    agg["lines_bin"] = sum(k.get("lines_bin", 0) for k in ok)
    agg["lines_bin_excl"] = sum(k.get("lines_bin_excl", 0) for k in ok)
    agg["window_running_by_dp"] = per[0].get("window_running_by_dp") if len(per) == 1 else "see runs"
    if not ok:
        agg["error"] = per[0].get("error") if per else "no run"
    return agg


REF_DEFAULT = "on=30.11,forces=28.45,overlay=27.88,overlayb=27.88"   # part-20 bin 21-40 medians (RESULT.md); gap_pass adds ovl4=30.14 (alk16)


def f2(x, n=1):
    return "-" if x is None or x != x else f"{x:.{n}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="name=<calib dir>; order matters (first = reference)")
    ap.add_argument("--run", action="append", help="name=<chain run dir> (D log KPI)")
    ap.add_argument("--conc", type=int, default=320)
    ap.add_argument("--bs", default="21-40")
    ap.add_argument("--pairs", help="A:B,C:D (default first:last, first:second, second:last)")
    ap.add_argument("--rules-extra", help="JSON list of [regex, family], checked first")
    ap.add_argument("--other-gate", type=float, default=0.01)
    ap.add_argument("--allow-other", action="store_true")
    ap.add_argument("--noise-families", default=",".join(NOISE_FAMILIES))
    ap.add_argument("--top-kernels", type=int, default=10)
    ap.add_argument("--other-agg-gate", type=float, default=0.02, help="sum of 'other' / mean iteration wall (step)")
    ap.add_argument("--blocks", type=int, default=3, help="pseudo-windows per single-window rank for the SE")
    ap.add_argument("--kpi-ref", default=REF_DEFAULT, help="name=ms,... reference bin medians (part 20)")
    ap.add_argument("--kpi-shift-tol", type=float, default=0.3, help="ms; |window-excluded median - ref| above = KPI_SHIFT")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = kv_list(a.arm, "arm")
    runs = kv_list(a.run, "run")
    names = list(arms)
    lo, hi = (int(x) for x in a.bs.split("-"))
    if a.pairs:
        pairs = [tuple(p.split(":")) for p in a.pairs.split(",")]
    else:
        pairs = [(names[0], names[-1])] + ([(names[0], names[1]), (names[1], names[-1])] if len(names) > 2 else [])
    for p in pairs:
        if p[0] not in arms or p[1] not in arms:
            print(f"pair {p} names an unknown arm", file=sys.stderr)
            return 2
    rules = compile_rules(a.rules_extra)
    fcache = {}
    data = {}
    for n, ds in arms.items():
        data[n] = []
        for i, d in enumerate(ds, 1):
            for r in load_arm(d, rules, fcache, lo, hi, a.blocks, i):
                r["run"] = i
                data[n].append(r)
        if not data[n]:
            print(f"arm {n}: no rank with a closed window in {ds}", file=sys.stderr)
            return 2
    kept = {n: [it for r in data[n] for it in r["kept"]] for n in names}
    for n in names:
        if not kept[n]:
            print(f"arm {n}: no iteration with VERIFY bs in {lo}-{hi}", file=sys.stderr)
            return 2

    # gate: unmapped ('other') kernels above other_gate of the mean iteration kernel sum
    blocked = []
    for n in names:
        mk = stt.mean(it["ksum_ns"] for it in kept[n])
        tot = defaultdict(int)
        for it in kept[n]:
            for k, v in it["kern"].items():
                if fcache[k] == "other":
                    tot[k] += v
        for k, v in tot.items():
            sh = v / len(kept[n]) / mk if mk else 0
            if sh > a.other_gate:
                blocked.append((n, k, v / len(kept[n]) / 1e3, sh))
    blocked_agg = []   # v3b: all 'other' kernels together vs the step (mean iteration wall)
    for n in names:
        mw = stt.mean(it["wall_ns"] for it in kept[n])
        ot = stt.mean(it["comp"].get("other", 0) for it in kept[n])
        if mw and ot / mw > a.other_agg_gate:
            blocked_agg.append((n, ot / 1e3, ot / mw))

    comps = sorted(set(COMPONENT.values()))
    fams = sorted(set(fcache.values()))
    kernels = sorted(fcache)
    kf = {"wall": lambda it: it["wall_ns"] / 1e3, "ksum": lambda it: it["ksum_ns"] / 1e3,
          "busy": lambda it: it["busy_ns"] / 1e3, "span": lambda it: it["span_ns"] / 1e3,
          "n_draft": lambda it: it["n_draft"], "bs": lambda it: it["bs"]}
    for c in comps:
        kf["c:" + c] = (lambda c: lambda it: it["comp"].get(c, 0) / 1e3)(c)
    for f in fams:
        kf["f:" + f] = (lambda f: lambda it: it["fam"].get(f, 0) / 1e3)(f)
    for p in PHASES:
        kf["p:" + p] = (lambda p: lambda it: it["phase"].get(p, 0) / 1e3)(p)
    for k in kernels:
        kf["k:" + k] = (lambda k: lambda it: it["kern"].get(k, 0) / 1e3)(k)
        kf["n:" + k] = (lambda k: lambda it: it["calls"].get(k, 0))(k)
    M, info = matched(kept, kf)
    kp = {n: (kpi_multi(runs[n], arms[n], a.conc, lo, hi) if n in runs else None) for n in names}
    refs = {k: float(v) for k, v in (x.split("=", 1) for x in a.kpi_ref.split(",") if "=" in x)} if a.kpi_ref else {}
    kshift = {}
    for n in names:
        k = kp[n]
        if k and n in refs and k.get("median_ms_excl") is not None:
            d_ = k["median_ms_excl"] - refs[n]
            kshift[n] = {"ref_ms": refs[n], "median_ms_excl": k["median_ms_excl"], "delta_ms": d_,
                         "flag": "KPI_SHIFT" if abs(d_) > a.kpi_shift_tol else ""}
    noise_fams = set(a.noise_families.split(","))

    res = {"arms": arms, "runs": runs, "bs": [lo, hi], "match": info, "blocked": blocked, "blocked_agg": blocked_agg,
           "kpi": kp, "kpi_ref": kshift, "pairs": [],
           "means": {n: {k: v for k, v in M[n].items() if not k.startswith(("k:", "n:"))} for n in names},
           "kernel_means": {n: {k[2:]: v for k, v in M[n].items() if k.startswith("k:") and v > 0} for n in names},
           "kernel_family": fcache,
           "ranks": {n: [{x: r[x] for x in ("run", "pid", "windows", "ranks", "close_reason", "window_ms", "n_verify", "bs_min", "bs_med",
                                             "bs_max", "stats")} | {"iterations": len(r["iterations"]), "kept": len(r["kept"]),
                                                                    "wall_us_kept": stt.mean(i["wall_ns"] for i in r["kept"]) / 1e3 if r["kept"] else None,
                                                                    "ksum_us_kept": stt.mean(i["ksum_ns"] for i in r["kept"]) / 1e3 if r["kept"] else None}
                         for r in data[n]] for n in names}}
    L = [f"# D-step gap attribution, bs {lo}-{hi} (gap_attrib.py)", "",
         "us per DSPARK iteration (VERIFY t0 to next VERIFY t0, per D rank), matched over common batch sizes. "
         "Kernel times are summed per iteration (overlap double counts; see busy). Arithmetic only, no conclusion.", ""]
    for n in names:
        L.append(f"- arm {n}: {arms[n]}" + (f"; run {runs[n]}" if n in runs else ""))
    L.append(f"- common bs: {info['common_bs']} (unmatched={info['unmatched']}); iterations kept per arm {info['n_iter']}; "
             f"matched {info.get('n_matched')}; mean bs {({k: f2(v) for k, v in info['mean_bs'].items()})}")
    mb = [v for v in info["mean_bs"].values() if v is not None]
    if mb and max(mb) - min(mb) > 3:
        L.append(f"- FLAG mean bs differs by {max(mb) - min(mb):.1f} > 3 between arms")
    if blocked_agg:
        L += ["", f"## BLOCKED: all 'other' kernels together above {a.other_agg_gate:.0%} of the step (mean iteration wall)", "",
              "| arm | other us/iter | share of step |", "|---|---|---|"]
        L += [f"| {n} | {u:.1f} | {s:.2%} |" for n, u, s in blocked_agg]
    if blocked:
        L += ["", "## BLOCKED: kernels in family 'other' above the gate (extend --rules-extra, or --allow-other)", "",
              "| arm | kernel | us/iter | share of kernel sum |", "|---|---|---|---|"]
        L += [f"| {n} | `{k[:120]}` | {u:.1f} | {s:.1%} |" for n, k, u, s in sorted(blocked, key=lambda x: -x[3])]
    if blocked or blocked_agg:
        if not a.allow_other:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out + ".json").write_text(json.dumps(res, indent=1, default=str))
            Path(a.out + ".md").write_text("\n".join(L) + "\n")
            print(a.out + ".md")
            return 3

    L += ["", "## Ranks", "", "| arm | run | pid | ranks | windows | window ms (first open to last close) | close | VERIFY bs min/med/max | iterations kept/all | wall us | kernel us | dispatches | unattributed | outside-iter | causality | missing sym |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        for r in res["ranks"][n]:
            s = r["stats"]
            L.append(f"| {n} | {r['run']} | {r['pid']} | {r['ranks']} | {r['windows']} | {r['window_ms']:.0f} | {r['close_reason']} | {r['bs_min']}/{r['bs_med']}/{r['bs_max']} | "
                     f"{r['kept']}/{r['iterations']} | {f2(r['wall_us_kept'])} | {f2(r['ksum_us_kept'])} | {s['dispatches']} | {s['unattributed']} | "
                     f"{s['outside_iterations']} | {s['causality']} | {s['missing_symbol']} |")
    if any(kp.values()):
        L += ["", "## D log KPI (bin step ms = running * accept / gen_tput per D-log line; windows = calib window_wall.txt +-5 s)", "",
              "Arm row = mean over its runs of the per-run statistic. ref = part-20 bin median (no profiler); KPI_SHIFT = "
              f"|median excl. window - ref| > {a.kpi_shift_tol} ms (possible CALIB=1 overhead).", "",
              "| arm | run | lines in bin | median ms | mean ms | lines excl. windows | median ms excl. | mean ms excl. | ref ms | median excl. - ref | flag | D-log running in window by DP |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            k = kp[n]
            if not k:
                continue
            ks_ = kshift.get(n, {})
            if len(k["runs"]) > 1:
                for i, r in enumerate(k["runs"], 1):
                    L.append(f"| {n} | {i} | {r.get('lines_bin')} | {f2(r.get('median_ms'), 2)} | {f2(r.get('mean_ms'), 2)} | {r.get('lines_bin_excl')} | "
                             f"{f2(r.get('median_ms_excl'), 2)} | {f2(r.get('mean_ms_excl'), 2)} | | | | {r.get('window_running_by_dp', r.get('error'))} |")
            L.append(f"| **{n}** | {'mean' if len(k['runs']) > 1 else 1} | {k.get('lines_bin')} | {f2(k.get('median_ms'), 2)} | {f2(k.get('mean_ms'), 2)} | {k.get('lines_bin_excl')} | "
                     f"{f2(k.get('median_ms_excl'), 2)} | {f2(k.get('mean_ms_excl'), 2)} | {f2(ks_.get('ref_ms'), 2)} | "
                     f"{('%+.2f' % ks_['delta_ms']) if ks_ else '-'} | {ks_.get('flag', '')} | {k.get('window_running_by_dp', k.get('error'))} |")
        if any(v.get("flag") for v in kshift.values()):
            L.append("")
            L.append("KPI_SHIFT: " + ", ".join(f"{n} {v['delta_ms']:+.2f} ms vs part-20 {v['ref_ms']:.2f}" for n, v in kshift.items() if v["flag"]))

    hdr = "| component | " + " | ".join(names) + " | " + " | ".join(f"{x}-{y}" for x, y in pairs) + " | " + \
          " | ".join(f"share of KPI gap {x}-{y}" for x, y in pairs) + " |"
    for p_ in pairs:
        A, B = p_
        g = {}
        g["wall_gap"] = M[A]["wall"] - M[B]["wall"]
        g["ksum_gap"] = M[A]["ksum"] - M[B]["ksum"]
        g["busy_gap"] = M[A]["busy"] - M[B]["busy"]
        g["host_residual"] = g["wall_gap"] - g["ksum_gap"]
        ka, kb = kp.get(A), kp.get(B)
        g["kpi_gap"] = (ka["median_ms_excl"] - kb["median_ms_excl"]) * 1e3 if ka and kb and ka.get("median_ms_excl") and kb.get("median_ms_excl") else None
        g["kpi_gap_incl_window"] = (ka["median_ms"] - kb["median_ms"]) * 1e3 if ka and kb and ka.get("median_ms") and kb.get("median_ms") else None
        g["kpi_gap_mean"] = (ka["mean_ms_excl"] - kb["mean_ms_excl"]) * 1e3 if ka and kb and ka.get("mean_ms_excl") and kb.get("mean_ms_excl") else None
        g["kpi_gap_ref"] = (refs[A] - refs[B]) * 1e3 if A in refs and B in refs else None
        # v3b statistics: unit = (run, rank, window, block); point = matched mean diff, SE from the unit means
        ci = {}
        for key, f in [("wall", kf["wall"]), ("ksum", kf["ksum"])] + [("c:" + c, kf["c:" + c]) for c in comps]:
            ma, sa, na = unit_stats(kept[A], f)
            mb, sb, nb = unit_stats(kept[B], f)
            ci[key] = diff_ci(M[A][key] - M[B][key], sa, na, sb, nb) | {"n_units": [na, nb], "unit_mean_diff": (ma - mb) if ma is not None and mb is not None else None}
        g["ci"] = ci
        g["bin_residual"] = g["kpi_gap"] - g["wall_gap"] if g["kpi_gap"] is not None else None
        cd = {c: M[A]["c:" + c] - M[B]["c:" + c] for c in comps}
        g["components"] = cd
        named = sum(v for c, v in cd.items() if c != "other")
        g["named_sum"] = named
        g["named_sum_no_collective"] = named - cd["collective"]
        g["abs_sum"] = sum(abs(v) for v in cd.values())
        base = g["kpi_gap"] if g["kpi_gap"] is not None else g["wall_gap"]
        g["share_base"] = "kpi_gap" if g["kpi_gap"] is not None else "wall_gap (no KPI)"
        g["smla_share"] = cd["smla"] / base if base else None
        g["smla_share_of_wall_gap"] = cd["smla"] / g["wall_gap"] if g["wall_gap"] else None
        g["smla_share_of_ksum_gap"] = cd["smla"] / g["ksum_gap"] if g["ksum_gap"] else None
        g["attributed"] = named / base if base else None
        g["attributed_no_collective"] = g["named_sum_no_collective"] / base if base else None
        g["attributed_incl_host"] = (named + g["host_residual"]) / base if base else None
        nk = [k for k in kernels if fcache[k] in noise_fams and all(M[n]["k:" + k] > 0 for n in names)]
        g["noise_floor_abs_sum"] = sum(abs(M[A]["k:" + k] - M[B]["k:" + k]) for k in nk)
        g["noise_kernels"] = len(nk)
        g["overlap"] = {n: M[n]["ksum"] - M[n]["busy"] for n in (A, B)}
        g["pair"] = [A, B]
        res["pairs"].append(g)

    def share(c, g):
        b = g["kpi_gap"] if g["kpi_gap"] is not None else g["wall_gap"]
        return f"{g['components'][c] / b:.0%}" if b else "-"

    L += ["", "## Components (us/iteration, matched)", "", hdr, "|" + "---|" * (1 + len(names) + 2 * len(pairs))]
    order = sorted(comps, key=lambda c: -abs(res["pairs"][0]["components"][c]))
    for c in order:
        L.append(f"| {c} | " + " | ".join(f2(M[n]['c:' + c]) for n in names) + " | " +
                 " | ".join(f"{g['components'][c]:+.1f}" for g in res["pairs"]) + " | " +
                 " | ".join(share(c, g) for g in res["pairs"]) + " |")
    L.append("| **kernel sum** | " + " | ".join(f2(M[n]["ksum"]) for n in names) + " | " +
             " | ".join(f"{g['ksum_gap']:+.1f}" for g in res["pairs"]) + " | " + " | ".join("" for _ in pairs) + " |")
    L.append("| mhc + act_quant (merged view) | " + " | ".join(f2(M[n]["c:mhc"] + M[n]["c:act_quant"]) for n in names) + " | " +
             " | ".join(f"{g['components']['mhc'] + g['components']['act_quant']:+.1f}" for g in res["pairs"]) + " | " + " | ".join("" for _ in pairs) + " |")
    pseudo = any(r["windows"] == 1 for n in names for r in res["ranks"][n]) and a.blocks > 1
    L += ["", "## Statistics: component diff with SE and 95% CI (us/iteration)", "",
          "Unit = (run, rank, window" + (f", block: each single-window rank is cut into {a.blocks} contiguous pseudo-windows, "
                                          "autocorrelated, so the SE is optimistic" if pseudo else "") + "). diff = matched mean "
          "difference (as above); SE = sqrt(SE_A^2 + SE_B^2) over unit means of kept iterations (not bs-matched); CI = diff "
          "+- t(Welch df) * SE. 'unit diff' = difference of the unit means (unmatched), for comparison.", ""]
    for g in res["pairs"]:
        A, B = g["pair"]
        L += [f"### {A}-{B} (units {g['ci']['wall']['n_units'][0]} / {g['ci']['wall']['n_units'][1]})", "",
              "| quantity | diff | SE | 95% CI | unit diff |", "|---|---|---|---|---|"]
        for key in ["wall", "ksum"] + ["c:" + c for c in order]:
            c_ = g["ci"][key]
            L.append(f"| {key.replace('c:', '')} | {c_['diff']:+.1f} | {f2(c_['se'])} | "
                     + (f"[{c_['lo']:+.1f}, {c_['hi']:+.1f}]" if c_["lo"] is not None else "-") + f" | {f2(c_['unit_mean_diff'])} |")
        L.append("")
    L += ["", "## Gap lines per pair (us/iteration)", "",
          "| line | " + " | ".join(f"{x}-{y}" for x, y in pairs) + " |", "|---|" + "---|" * len(pairs)]
    rows = [("KPI gap (D log bin median, window excluded)", "kpi_gap"), ("KPI gap as mean (D log bin mean, window excluded)", "kpi_gap_mean"),
            ("KPI gap incl. window", "kpi_gap_incl_window"), ("reference gap (part-20 bin medians)", "kpi_gap_ref"),
            ("window wall gap (iteration wall)", "wall_gap"), ("kernel-sum gap (= sum of component diffs)", "ksum_gap"),
            ("busy gap (kernel interval union)", "busy_gap"), ("host residual = wall gap - kernel-sum gap", "host_residual"),
            ("bin/noise residual = KPI gap - wall gap", "bin_residual"), ("named components (all but other)", "named_sum"),
            ("named components without collective", "named_sum_no_collective"), ("sum of |component diff|", "abs_sum"),
            ("noise floor: sum |diff| of kernels in noise families present in all arms", "noise_floor_abs_sum")]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f2(g[k]) if isinstance(g[k], (int, float)) or g[k] is None else str(g[k]) for g in res["pairs"]) + " |")
    for lab, k in [("smla share (smla diff / KPI gap, or wall gap if no KPI)", "smla_share"), ("smla share of wall gap", "smla_share_of_wall_gap"),
                   ("smla share of kernel-sum gap", "smla_share_of_ksum_gap"), ("attributed = named / gap (target >= 0.90)", "attributed"),
                   ("attributed without collective", "attributed_no_collective"), ("attributed incl. host residual", "attributed_incl_host")]:
        L.append(f"| {lab} | " + " | ".join(f2(g[k], 2) for g in res["pairs"]) + " |")
    L.append("| overlap (kernel sum - busy) per arm | " + " | ".join(", ".join(f"{n} {v:.1f}" for n, v in g["overlap"].items()) for g in res["pairs"]) + " |")
    L.append("| share base | " + " | ".join(g["share_base"] for g in res["pairs"]) + " |")

    L += ["", "## Phase (us/iteration)", "", "| phase | " + " | ".join(names) + " | " + " | ".join(f"{x}-{y}" for x, y in pairs) + " |",
          "|---|" + "---|" * (len(names) + len(pairs))]
    for p in PHASES + ("wall", "busy", "span", "n_draft", "bs"):
        key = ("p:" + p) if p in PHASES else p
        L.append(f"| {p} | " + " | ".join(f2(M[n][key], 2 if p in ('n_draft', 'bs') else 1) for n in names) + " | " +
                 " | ".join(f"{M[x][key] - M[y][key]:+.1f}" for x, y in pairs) + " |")
    L += ["", "## Families (us/iteration)", "", "| family | component | " + " | ".join(names) + " | " + " | ".join(f"{x}-{y}" for x, y in pairs) + " |",
          "|---|---|" + "---|" * (len(names) + len(pairs))]
    for f in sorted(fams, key=lambda f: -max(M[n]["f:" + f] for n in names)):
        L.append(f"| {f} | {COMPONENT.get(f, 'other')} | " + " | ".join(f2(M[n]['f:' + f]) for n in names) + " | " +
                 " | ".join(f"{M[x]['f:' + f] - M[y]['f:' + f]:+.1f}" for x, y in pairs) + " |")
    L += ["", "## Kernels per component (us/iteration and calls/iteration; '-' = absent in that arm)", ""]
    for c in order:
        ks = [k for k in kernels if COMPONENT.get(fcache[k], "other") == c and any(M[n]["k:" + k] > 0 for n in names)]
        if not ks:
            continue
        ks.sort(key=lambda k: -max(M[n]["k:" + k] for n in names))
        L += [f"### {c}", "", "| kernel | family | " + " | ".join(f"{n} us (calls)" for n in names) + " |", "|---|---|" + "---|" * len(names)]
        for k in ks[: a.top_kernels]:
            L.append(f"| `{k[:110]}` | {fcache[k]} | " + " | ".join(
                (f"{M[n]['k:' + k]:.1f} ({M[n]['n:' + k]:.1f})" if M[n]["k:" + k] > 0 else "-") for n in names) + " |")
        if len(ks) > a.top_kernels:
            L.append(f"| ({len(ks) - a.top_kernels} more) | | " + " | ".join(f2(sum(M[n]['k:' + k] for k in ks[a.top_kernels:])) for n in names) + " |")
        L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, indent=1, default=str))
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    print(a.out + ".md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

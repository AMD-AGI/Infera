#!/usr/bin/env python3
"""GPU test of instr/engram_xleg.py (analysis/engram-cross-leg-share.zh-CN.md §5.2). Run by engram_xleg_test.sh in the
engine image with instr/ on sys.path. Prints PASS / FAIL lines and writes $OUT/result.json.

Engines are simulated by independent processes, each with its own gloo world (like two vLLM engines) and the real
vllm DPSharedEngramStorage on top of the patched share_host_table:
  C = "prefill" leg, 1 rank on XLEG_C_GPU (default 2, NUMA node 0)
  D = "decode" leg, DP2 (2 ranks, both on XLEG_D_GPU, default 6, NUMA node 1)
Tables: the real Engram sizes (384006168 and 384016682 rows x (256 + 8) B), or scaled down with XLEG_ROWS_SCALE.
Steps: C creates + loads -> D attaches + verifies -> pattern written by C, read back by D (CPU and GPU views) ->
lookup timing (real vLLM Engram lookup kernel) in C (local) and D (remote) -> kill C, D still reads, D takes over ->
restart C, it attaches (no new GTT on the creation card) -> an attacher with a different checkpoint must fail ->
all exit, GTT back to baseline -> fallback when nobody serves -> NUMA placement timing (node 0 / node 1 / interleave)
from a GPU on each socket. GTT per card (mem_info_gtt_used) is recorded at every step.
"""
import glob
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [384006168, 384016682]
DIM, SCALES = 256, 8


# ---------------------------------------------------------------------------------------------------------------------
# helpers shared by driver and workers
# ---------------------------------------------------------------------------------------------------------------------
def gtt():
    """GiB of GTT in use per card, keyed 'cardN(pci)'."""
    out = {}
    for d in sorted(glob.glob("/sys/class/drm/card*/device")):
        f = f"{d}/mem_info_gtt_used"
        if os.path.exists(f"{d}/gpu_busy_percent") and os.path.exists(f):
            name = os.path.basename(os.path.dirname(d))
            pci = os.path.basename(os.path.realpath(d))[5:7]
            out[f"{name}({pci})"] = round(int(open(f).read()) / 2**30, 2)
    return out


def node_free_gib():
    out = {}
    for f in sorted(glob.glob("/sys/devices/system/node/node*/meminfo")):
        for line in open(f):
            if "MemFree" in line:
                out[f.split("/")[-2]] = round(int(line.split()[3]) / 2**20, 1)
    return out


def memavail_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return round(int(line.split()[1]) / 2**20, 1)
    return None


def table_rows():
    scale = float(os.environ.get("XLEG_ROWS_SCALE", "1"))
    return [max(1 << 16, int(r * scale)) for r in ROWS]


def pattern_rows(n, exclude):
    import torch

    g = torch.Generator().manual_seed(7)
    rows = torch.unique(torch.randint(0, n, (65536,), generator=g))
    ex = torch.tensor(sorted(exclude), dtype=torch.long)
    return rows[~torch.isin(rows, ex)]


def pattern_values(rows):
    import torch

    w = ((rows[:, None] * 7 + torch.arange(DIM)[None, :]) % 251).to(torch.uint8)
    s = ((rows[:, None] * 13 + torch.arange(SCALES)[None, :]) % 241).to(torch.uint8)
    return w, s


def base_rows(seed):
    import torch

    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (DIM,), generator=g, dtype=torch.uint8)
    s = torch.randint(0, 256, (SCALES,), generator=g, dtype=torch.uint8)
    return w, s


def time_lookup(wgpu, sgpu, num_rows, tokens_list, iters=20):
    """Median ms of the real vLLM Engram lookup kernel (24 hash columns, BF16 out) on these GPU views."""
    import types

    import torch
    from torch import nn
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding

    emb = ParallelEngramEmbedding.__new__(ParallelEngramEmbedding)
    nn.Module.__init__(emb)
    dev = torch.accelerator.current_device_index()
    for k, v in dict(packed_fp4=False, row_bytes=DIM, part_n_hash_cols=24, n_hash_cols=24, head_start=0,
                     vocab_start_idx=0, vocab_end_idx=num_rows, dim=DIM, block_size=32, peer_rows=0, cpu_offload=True,
                     _packed=None, _num_sms=torch.cuda.get_device_properties(dev).multi_processor_count).items():
        object.__setattr__(emb, k, v)
    object.__setattr__(emb, "_shared_memory", types.SimpleNamespace(huge_pages=True, get_views=lambda w, s: (wgpu, sgpu)))
    object.__setattr__(emb, "weight", None)
    object.__setattr__(emb, "weight_scale_inv", None)
    res = {}
    for tokens in tokens_list:
        for background in (False, True):
            idx = torch.randint(0, num_rows, (tokens, 24), dtype=torch.int64, device="cuda")
            out = torch.empty(tokens, 24, DIM, dtype=torch.bfloat16, device="cuda")
            for _ in range(3):
                emb.lookup(idx, out, background=background)
            torch.cuda.synchronize()
            ts = []
            for _ in range(iters):
                idx = torch.randint(0, num_rows, (tokens, 24), dtype=torch.int64, device="cuda")
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                emb.lookup(idx, out, background=background)
                b.record()
                torch.cuda.synchronize()
                ts.append(a.elapsed_time(b))
            ts.sort()
            med = ts[len(ts) // 2]
            res[f"{tokens}tok{'_bg' if background else ''}"] = {
                "ms_p50": round(med, 3), "ms_p90": round(ts[int(len(ts) * 0.9)], 3),
                "GBps": round(tokens * 24 * (DIM + SCALES) / med / 1e6, 2)}
    return res


# ---------------------------------------------------------------------------------------------------------------------
# worker: one rank of one simulated engine
# ---------------------------------------------------------------------------------------------------------------------
class _Group:
    def __init__(self, rank, world):
        import torch.distributed as dist

        self.rank_in_group, self.world_size, self.cpu_group = rank, world, dist.group.WORLD

    def broadcast_object(self, obj):
        import torch.distributed as dist

        box = [obj]
        dist.broadcast_object_list(box, src=0)
        return box[0]


def worker(name, rank, world, port, seed, ctl):
    import torch
    import torch.distributed as dist

    import engram_xleg

    engram_xleg.install_now()
    from torch import nn

    from vllm.models.deepseek_v41.amd.ops import engram_host_table as eht
    from vllm.models.deepseek_v41.common.engram import DPSharedEngramStorage

    torch.cuda.set_device(0)
    torch.ones(1, device="cuda").add_(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    group = _Group(rank, world)
    me = f"{name}-r{rank}"

    def say(**kw):
        print(json.dumps({"who": me, "t": round(time.time(), 1), **kw}), flush=True)

    say(event="start", gpu=os.environ.get("HIP_VISIBLE_DEVICES"), numa=eht._gpu_numa_node())
    storages, params = [], []
    t0 = time.time()
    for n in table_rows():
        st = DPSharedEngramStorage(n, DIM, 32, group)
        w = nn.Parameter(st.weight, requires_grad=False)
        s = nn.Parameter(st.weight_scale_inv, requires_grad=False)
        for p in (w, s):
            p.engram_vocab_start = 0
        storages.append(st)
        params.append((w, s))
    say(event="allocated", s=round(time.time() - t0, 1), xleg=[getattr(st, "_xleg", None) for st in storages],
        huge_pages=[st.huge_pages for st in storages])
    bw, bs = base_rows(seed)
    try:
        for st, (w, s), n in zip(storages, params, table_rows()):
            st.load_weight(w, bw.view(torch.float8_e4m3fn).expand(n, DIM))
            st.load_weight(s, bs.expand(n, SCALES))
    except Exception as e:  # noqa: BLE001
        say(event="load_failed", error=repr(e)[:400])
        sys.exit(3)
    say(event="loaded", s=round(time.time() - t0, 1))

    def check():
        res = []
        for st, n in zip(storages, table_rows()):
            from engram_xleg import _verify_rows

            rows = pattern_rows(n, _verify_rows(n))
            ew, es = pattern_values(rows)
            cw = st.weight.view(torch.uint8)[rows]
            cs = st.weight_scale_inv[rows]
            gw = st._views[0].view(torch.uint8)[rows.cuda()].cpu()
            gs = st._views[1][rows.cuda()].cpu()
            other = torch.tensor([1, n // 3, n - 2])
            bw_, bs_ = base_rows(seed)
            ok_other = bool((st._views[0].view(torch.uint8)[other.cuda()].cpu() == bw_).all())
            res.append({"rows": int(rows.numel()), "cpu_w": bool(torch.equal(cw, ew)), "cpu_s": bool(torch.equal(cs, es)),
                        "gpu_w": bool(torch.equal(gw, ew)), "gpu_s": bool(torch.equal(gs, es)), "base_rows_gpu": ok_other})
        return res

    seq = 0
    while True:
        cmdf = f"{ctl}/{me}.{seq}.cmd"
        if not os.path.exists(cmdf):
            time.sleep(0.2)
            continue
        cmd = open(cmdf).read().strip()
        out = {"cmd": cmd}
        try:
            if cmd == "pattern":
                for st, n in zip(storages, table_rows()):
                    from engram_xleg import _verify_rows

                    rows = pattern_rows(n, _verify_rows(n))
                    ew, es = pattern_values(rows)
                    st.weight.view(torch.uint8)[rows] = ew
                    st.weight_scale_inv[rows] = es
                out["ok"] = True
            elif cmd == "check":
                out["tables"] = check()
                out["ok"] = all(all(v for k, v in t.items() if k != "rows") for t in out["tables"])
            elif cmd == "time":
                st = storages[0]
                out["timing"] = time_lookup(st._views[0], st._views[1], table_rows()[0], [1536, 32768])
                out["ok"] = True
            elif cmd == "exit":
                out["ok"] = True
                open(f"{ctl}/{me}.{seq}.out", "w").write(json.dumps(out))
                os._exit(0)
        except Exception as e:  # noqa: BLE001
            out["ok"], out["error"] = False, repr(e)[:400]
        open(f"{ctl}/{me}.{seq}.out", "w").write(json.dumps(out))
        seq += 1


# ---------------------------------------------------------------------------------------------------------------------
# NUMA placement timing: one process, one GPU, tables created on node 0 / node 1 / interleaved
# ---------------------------------------------------------------------------------------------------------------------
def numa_timing():
    import torch

    import engram_xleg

    from vllm.models.deepseek_v41.amd.ops import engram_host_table as eht

    torch.cuda.set_device(0)
    n = table_rows()[0]
    num_bytes = n * (DIM + SCALES)
    res = {"gpu": os.environ.get("HIP_VISIBLE_DEVICES"), "gpu_numa": eht._gpu_numa_node(), "rows": n}
    for policy in ("0", "1", "interleave"):
        g0 = gtt()
        n0 = node_free_gib()
        t0 = time.time()
        handles, fds, padded = engram_xleg.create_table(eht, num_bytes, policy)
        try:
            cpu, gpu = eht._map_table(eht.ExportedHostTable(padded, ""), num_bytes, fds, handles)
        finally:
            eht._close(fds)
            eht._release(handles)
        create_s = round(time.time() - t0, 1)
        g1 = gtt()
        n1 = node_free_gib()
        wb = n * DIM
        wgpu = gpu[:wb].view(torch.float8_e4m3fn).view(n, DIM)
        sgpu = gpu[wb:wb + n * SCALES].view(n, SCALES)
        timing = time_lookup(wgpu, sgpu, n, [1536, 32768])
        del wgpu, sgpu, gpu, cpu
        import gc

        gc.collect()
        torch.cuda.synchronize()
        time.sleep(2)
        g2 = gtt()
        res[f"table_on_{policy}"] = {"create_s": create_s, "timing": timing,
                                     "node_free_drop_gib": {k: round(n0[k] - n1[k], 1) for k in n0},
                                     "gtt_delta_created": {k: round(g1[k] - g0[k], 2) for k in g0 if abs(g1[k] - g0[k]) > 0.5},
                                     "gtt_delta_after_free": {k: round(g2[k] - g0[k], 2) for k in g0 if abs(g2[k] - g0[k]) > 0.5}}
        print(json.dumps({"policy": policy, **res[f"table_on_{policy}"]}), flush=True)
    print("NUMA_TIMING " + json.dumps(res), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------------------------------
class Driver:
    def __init__(self, out):
        self.out, self.ctl = out, f"{out}/ctl"
        os.makedirs(self.ctl, exist_ok=True)
        self.procs, self.seq, self.res, self.ok = {}, {}, {"steps": []}, True
        self.port = 29900

    def note(self, step, **kw):
        rec = {"step": step, "t": round(time.time(), 1), "gtt": gtt(), "memavail_gib": memavail_gib(), **kw}
        self.res["steps"].append(rec)
        print("STEP " + json.dumps(rec), flush=True)
        return rec

    def check(self, name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
        self.res.setdefault("checks", []).append({"name": name, "ok": bool(cond), "detail": str(detail)})
        self.ok &= bool(cond)

    def env(self, gpu, leg, xdir, **extra):
        e = dict(os.environ)
        e.update(HIP_VISIBLE_DEVICES=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu), VLLM_ROCM_ENGRAM_HIP_VMM="1",
                 VPD_ENGRAM_XLEG="auto", VPD_ENGRAM_XLEG_LEG=leg, VPD_ENGRAM_XLEG_DIR=xdir,
                 VPD_ENGRAM_XLEG_NUMA=os.environ.get("XLEG_NUMA", "p"), VPD_ENGRAM_XLEG_KEY="xleg-test",
                 VPD_ENGRAM_XLEG_WAIT_S="900", PYTHONUNBUFFERED="1")
        e.update({k: str(v) for k, v in extra.items()})
        return e

    def start(self, name, gpu, leg, world, xdir, seed=11, **extra):
        self.port += 1
        for r in range(world):
            log = open(f"{self.out}/{name}-r{r}.log", "a")
            p = subprocess.Popen([sys.executable, __file__, "worker", name, str(r), str(world), str(self.port), str(seed),
                                  self.ctl], env=self.env(gpu, leg, xdir, **extra), stdout=log, stderr=subprocess.STDOUT)
            self.procs[f"{name}-r{r}"] = p
            self.seq[f"{name}-r{r}"] = 0

    def events(self, who):
        evs = []
        try:
            for line in open(f"{self.out}/{who}.log"):
                if line.startswith("{"):
                    try:
                        evs.append(json.loads(line))
                    except ValueError:
                        pass
        except FileNotFoundError:
            pass
        return evs

    def wait_event(self, who, event, timeout=1800, fail=("load_failed",)):
        t0 = time.time()
        while time.time() - t0 < timeout:
            for ev in self.events(who):
                if ev.get("event") == event:
                    return ev
                if ev.get("event") in fail:
                    return ev
            p = self.procs.get(who)
            if p is not None and p.poll() is not None:
                return {"event": "exited", "rc": p.returncode}
            time.sleep(1)
        return {"event": "timeout"}

    def cmd(self, who, c, timeout=1800):
        n = self.seq[who]
        self.seq[who] += 1
        open(f"{self.ctl}/{who}.{n}.cmd", "w").write(c)
        t0 = time.time()
        while time.time() - t0 < timeout:
            f = f"{self.ctl}/{who}.{n}.out"
            if os.path.exists(f):
                time.sleep(0.1)
                return json.loads(open(f).read())
            if self.procs[who].poll() is not None:
                return {"ok": False, "error": f"exited rc={self.procs[who].returncode}"}
            time.sleep(0.2)
        return {"ok": False, "error": "timeout"}

    def kill(self, prefix):
        for who, p in self.procs.items():
            if who.startswith(prefix) and p.poll() is None:
                p.send_signal(signal.SIGKILL)
                p.wait()

    def log_has(self, who, text):
        try:
            return text in open(f"{self.out}/{who}.log").read()
        except FileNotFoundError:
            return False


def delta(a, b):
    return {k: round(b["gtt"][k] - a["gtt"][k], 2) for k in a["gtt"] if abs(b["gtt"][k] - a["gtt"][k]) > 0.5}


def driver(out):
    cg, dg = os.environ.get("XLEG_C_GPU", "2"), os.environ.get("XLEG_D_GPU", "6")
    run = os.path.basename(out.rstrip("/"))
    xdir = f"/dev/shm/vpd_engram_xleg/test-{run}"
    d = Driver(out)
    rows = table_rows()
    tbl_gib = sum(r * (DIM + SCALES) for r in rows) / 2**30
    d.res.update(rows=rows, tables_gib=round(tbl_gib, 2), c_gpu=cg, d_gpu=dg)
    print(f"tables {rows} = {tbl_gib:.2f} GiB; C on GPU {cg}, D (DP2) on GPU {dg}", flush=True)
    g0 = d.note("baseline")

    # 1. creator
    d.start("C", cg, "p", 1, xdir)
    ev = d.wait_event("C-r0", "loaded")
    g1 = d.note("C created+loaded", ev=ev)
    d.check("C created and loaded both tables", ev.get("event") == "loaded" and d.log_has("C-r0", "table 1: created"))
    d.check("C serves once loaded", d.log_has("C-r0", "table 1: weights loaded; ready to serve"))

    # 2. attacher DP2
    d.start("D", dg, "d", 2, xdir)
    evs = [d.wait_event(f"D-r{r}", "loaded") for r in range(2)]
    g2 = d.note("D attached+verified", ev=evs)
    d.check("D attached both tables", all(e.get("event") == "loaded" for e in evs) and d.log_has("D-r0", "table 1: attached"))
    d.check("D verified the checkpoint rows", d.log_has("D-r0", "table 1: attached copy matches"))
    d.res["gtt_create_and_attach"] = {"C": delta(g0, g1), "D": delta(g1, g2)}

    # 3. pattern + read-back
    r = d.cmd("C-r0", "pattern")
    d.check("C wrote the pattern", r.get("ok"), r)
    for who in ("D-r0", "D-r1", "C-r0"):
        r = d.cmd(who, "check")
        d.check(f"{who} reads the pattern (CPU + GPU views)", r.get("ok"), r.get("tables", r))

    # 4. lookup timing on the shared table: C (its own node) and D (the other socket)
    for who in ("C-r0", "D-r0"):
        r = d.cmd(who, "time")
        d.res[f"timing_shared_{who}"] = r.get("timing", r)
        print(f"TIMING {who} " + json.dumps(r.get("timing", r)), flush=True)

    # 5. kill the creator
    d.kill("C-")
    time.sleep(5)
    g3 = d.note("C killed")
    for who in ("D-r0", "D-r1"):
        r = d.cmd(who, "check")
        d.check(f"{who} still reads after the creator died", r.get("ok"), r.get("tables", r))
    time.sleep(2)
    d.check("D took over the rendezvous", d.log_has("D-r0", "took over the rendezvous"))

    # 6. restart the creator: it must attach to D's copy
    d.start("C2", cg, "p", 1, xdir)
    ev = d.wait_event("C2-r0", "loaded")
    g4 = d.note("C restarted", ev=ev)
    d.check("restarted C attached (no new table)", ev.get("event") == "loaded" and d.log_has("C2-r0", "table 1: attached"))
    d.check("no new creation charge on any card (only the mapping on C's GPU)",
            all(v > 0 for v in delta(g3, g4).values()) and len(delta(g3, g4)) == 1, delta(g3, g4))
    r = d.cmd("C2-r0", "check")
    d.check("restarted C reads the pattern", r.get("ok"), r.get("tables", r))
    d.res["gtt_kill_restart"] = {"kill": delta(g2, g3), "restart": delta(g3, g4)}

    # 7. a leg with another checkpoint must refuse the shared table
    d.start("E", cg, "d", 1, xdir, seed=99)
    ev = d.wait_event("E-r0", "loaded")
    d.check("attacher with a different checkpoint fails in load_weight", ev.get("event") == "load_failed"
            and "differs from this leg's checkpoint" in ev.get("error", ""), ev)
    d.kill("E-")

    # 8. everything exits: GTT back to baseline
    for who in [w for w in d.procs if d.procs[w].poll() is None]:
        d.cmd(who, "exit", timeout=60)
    d.kill("")
    time.sleep(10)
    g5 = d.note("all exited")
    left = delta(g0, g5)
    d.check("GTT back to baseline after every process exited", not left, left)

    # 9. fallback: a decode leg alone, numa=p, nobody serving
    fdir = f"{xdir}-fallback"
    d.start("F", dg, "d", 1, fdir, VPD_ENGRAM_XLEG_WAIT_S="5", XLEG_ROWS_SCALE="0.01")
    ev = d.wait_event("F-r0", "loaded", timeout=600)
    d.check("alone, the decode leg falls back to its own table", ev.get("event") == "loaded"
            and d.log_has("F-r0", "FALLBACK to a per-leg table"), ev)
    d.cmd("F-r0", "exit", timeout=60)
    d.kill("")
    time.sleep(5)

    # 10. NUMA placement timing from a GPU on each socket
    for gpu in (cg, dg):
        log = f"{out}/numa-gpu{gpu}.log"
        e = d.env(gpu, "p", xdir)
        e.pop("VPD_ENGRAM_XLEG")
        subprocess.run([sys.executable, __file__, "numa"], env=e, stdout=open(log, "w"), stderr=subprocess.STDOUT)
        for line in open(log):
            if line.startswith("NUMA_TIMING "):
                d.res[f"numa_timing_gpu{gpu}"] = json.loads(line[len("NUMA_TIMING "):])
        d.check(f"NUMA timing ran on GPU {gpu}", f"numa_timing_gpu{gpu}" in d.res)
    time.sleep(5)
    g6 = d.note("end")
    left = delta(g0, g6)
    d.check("GTT back to baseline at the end", not left, left)
    d.res["ok"] = d.ok
    json.dump(d.res, open(f"{out}/result.json", "w"), indent=1)
    print("RESULT " + ("PASS" if d.ok else "FAIL"), flush=True)
    return 0 if d.ok else 1


if __name__ == "__main__":
    sys.path.insert(0, os.environ.get("XLEG_INSTR", os.path.join(os.path.dirname(HERE), "instr")))
    mode = sys.argv[1] if len(sys.argv) > 1 else "driver"
    if mode == "driver" and os.environ.get("XLEG_MODE") == "numa":
        out = sys.argv[2] if len(sys.argv) > 2 else os.environ["XLEG_OUT"]
        rc = 0
        for gpu in (os.environ.get("XLEG_C_GPU", "2"), os.environ.get("XLEG_D_GPU", "6")):
            e = dict(os.environ, HIP_VISIBLE_DEVICES=gpu, CUDA_VISIBLE_DEVICES=gpu, VLLM_ROCM_ENGRAM_HIP_VMM="1")
            if os.environ.get("XLEG_ROCR") == "1":  # ROCr sees only this GPU, so it is also ROCr's "first GPU"
                e.update(ROCR_VISIBLE_DEVICES=gpu, HIP_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0")
            e.pop("VPD_ENGRAM_XLEG", None)
            rc |= subprocess.run([sys.executable, __file__, "numa"], env=e, stdout=open(f"{out}/numa-gpu{gpu}.log", "w"),
                                 stderr=subprocess.STDOUT).returncode
        sys.exit(rc)
    if mode == "worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    elif mode == "numa":
        numa_timing()
    else:
        sys.exit(driver(sys.argv[2] if len(sys.argv) > 2 else os.environ["XLEG_OUT"]))

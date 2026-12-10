#!/usr/bin/env python3
"""Mooncake cross-node endpoints and the report for scripts/xnode_rdma.sbatch (P8D8 M0).

  target  --tag T --rdv DIR --stop NAME --ip IP --port P --devices CSV --mem gpu|cpu --timeout S
  init    --tag T --rdv DIR --ip IP --port P --devices CSV --mem gpu|cpu --seconds S --out JSON
  summary OUTDIR NODE_A NODE_B         (host python; no mooncake / torch needed)

target (node B, the "decode" side) registers a buffer and publishes {hostname, addr} in RDV/target-T.json; init (node A,
the "prefill" side) WRITES its pattern into it with batch_transfer_sync_write (vLLM's MooncakeConnector direction:
prefill writes into decode's KV blocks), measures GB/s, then the target byte-checks every chunk. Both sides record which
ionic's tx (A) / rx (B) byte counters moved, i.e. which NIC pair actually carried the data.

GPU buffers come from the kit's GEM allocator when INFERA_AMD_GEM_ALLOCATOR is set (same CUDAPluggableAllocator + MemPool
path as infera.engine.vllm.gem_mooncake), so registration takes the production dma-buf path. Rendezvous files are
polled by readdir (NFS negative-stat caching).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import zlib

GPU_CHUNK, CPU_CHUNK, NCHUNK = 32 << 20, 4 << 20, 32  # 1 GiB VRAM / 128 MiB DRAM, 32 requests per batch


def mono():
    return time.monotonic()


def wait_name(path, timeout, stop=None):
    d, n = os.path.split(path)
    end = mono() + timeout
    while mono() < end:
        try:
            names = set(os.listdir(d))
        except OSError:
            names = set()
        if n in names:
            return True
        if stop and stop in names:
            return False
        time.sleep(0.5)
    return False


def put(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def get(path):
    with open(path) as fh:
        return json.load(fh)


def counters():
    out = {}
    for f in glob.glob("/sys/class/infiniband/*/ports/1/*counters/*"):
        name = os.path.basename(f)
        if not re.search(r"(bytes|_data)$", name):
            continue
        try:
            with open(f) as fh:
                out[f"{f.split('/')[4]}/{name}"] = int(fh.read().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return out


def top_nics(before, after, pat):
    per = {}
    for k, v in after.items():
        dev, name = k.split("/", 1)
        if re.search(pat, name):
            per[dev] = max(per.get(dev, 0), v - before.get(k, v))
    return [[d, v] for d, v in sorted(per.items(), key=lambda x: -x[1]) if v > 0][:3]


def val(seed, c):
    return (seed * 37 + c * 11) % 251 + 1


class Buf:
    def __init__(self, mem):
        self.gpu = mem == "gpu"
        self.chunk = GPU_CHUNK if self.gpu else CPU_CHUNK
        self.size = self.chunk * NCHUNK
        if self.gpu:
            import torch

            self.torch = torch
            so = os.environ.get("INFERA_AMD_GEM_ALLOCATOR")
            if so:
                alloc = torch.cuda.memory.CUDAPluggableAllocator(so, "hip_gem_alloc", "hip_gem_free")
                self.pool = torch.cuda.MemPool(alloc.allocator())
                with torch.cuda.use_mem_pool(self.pool):
                    self.t = torch.empty(self.size, dtype=torch.uint8, device="cuda:0")
            else:
                self.t = torch.empty(self.size, dtype=torch.uint8, device="cuda:0")
            self.ptr = self.t.data_ptr()
        else:
            import numpy as np

            self.t = np.zeros(self.size, dtype=np.uint8)
            self.ptr = self.t.ctypes.data

    def fill(self, seed):
        for c in range(NCHUNK):
            v = 0 if seed is None else val(seed, c)
            seg = self.t[c * self.chunk : (c + 1) * self.chunk]
            if self.gpu:
                seg.fill_(v)
            else:
                seg[:] = v
        if self.gpu:
            self.torch.cuda.synchronize()

    def bad_chunks(self, seed):
        bad = 0
        for c in range(NCHUNK):
            seg = self.t[c * self.chunk : (c + 1) * self.chunk]
            ok = bool((seg == val(seed, c)).all().item()) if self.gpu else bool((seg == val(seed, c)).all())
            bad += not ok
        return bad


def engine(ip, port, devices):
    from mooncake.engine import TransferEngine

    eng = TransferEngine()
    rc = eng.initialize(f"{ip}:{port}", "P2PHANDSHAKE", "rdma", devices)
    if rc != 0:
        raise RuntimeError(f"TransferEngine.initialize rc={rc}")
    try:
        rpc = eng.get_rpc_port()
    except Exception:  # older bindings
        rpc = port
    return eng, rpc


def register(eng, buf):
    rc = eng.register_memory(buf.ptr, buf.size)
    if isinstance(rc, int) and rc != 0:
        raise RuntimeError(f"register_memory rc={rc}")


def env_note():
    keys = ("HIP_VISIBLE_DEVICES", "MC_CUSTOM_TOPO_JSON", "MC_ENABLE_DEST_DEVICE_AFFINITY", "MC_GID_INDEX", "LD_PRELOAD")
    return {k: os.environ.get(k) for k in keys if os.environ.get(k) is not None}


def target(a):
    info = {"ok": False, "tag": a.tag, "pid": os.getpid(), "devices": a.devices, "env": env_note()}
    t0 = mono()
    buf = None
    try:
        eng, rpc = engine(a.ip, a.port, a.devices)
        buf = Buf(a.mem)
        buf.fill(None)
        register(eng, buf)
        info.update(ok=True, hostname=f"{a.ip}:{rpc}", addr=buf.ptr, size=buf.size, chunk=buf.chunk,
                    init_s=round(mono() - t0, 1))
    except Exception as e:  # published so the initiator reports the real reason
        info["reason"] = f"{type(e).__name__}: {e}"[:300]
    c0 = counters()
    put(os.path.join(a.rdv, f"target-{a.tag}.json"), info)
    print("target", json.dumps(info), flush=True)
    if not info["ok"]:
        return 1
    done = os.path.join(a.rdv, f"done-{a.tag}.json")
    if wait_name(done, a.timeout, stop=a.stop):
        d = get(done)
        res = {"rx_top": top_nics(c0, counters(), r"rx|rcv")}
        if d.get("seed") is not None:
            res["bad_chunks"] = buf.bad_chunks(d["seed"])
            res["verified"] = res["bad_chunks"] == 0
        put(os.path.join(a.rdv, f"verify-{a.tag}.json"), res)
        print("verify", json.dumps(res), flush=True)
    else:
        print("target: no initiator came (stop file or timeout)", flush=True)
    return 0


def init(a):
    rec = {"tag": a.tag, "gb_s": None, "verified": None, "reason": None, "devices": a.devices, "env": env_note()}
    done = os.path.join(a.rdv, f"done-{a.tag}.json")
    seed = None
    try:
        if not wait_name(os.path.join(a.rdv, f"target-{a.tag}.json"), 240):
            raise RuntimeError("target never published")
        tgt = get(os.path.join(a.rdv, f"target-{a.tag}.json"))
        if not tgt.get("ok"):
            raise RuntimeError(f"target failed: {tgt.get('reason')}")
        rec["target_init_s"] = tgt.get("init_s")
        eng, _ = engine(a.ip, a.port, a.devices)
        buf = Buf(a.mem)
        register(eng, buf)
        n = min(buf.size, tgt["size"]) // buf.chunk
        srcs = [buf.ptr + i * buf.chunk for i in range(n)]
        dsts = [tgt["addr"] + i * buf.chunk for i in range(n)]
        lens = [buf.chunk] * n
        seed = zlib.crc32(a.tag.encode()) % 1000
        buf.fill(seed)
        c0 = counters()
        t = mono()
        rc = eng.batch_transfer_sync_write(tgt["hostname"], srcs, dsts, lens)
        rec["first_batch_s"] = round(mono() - t, 2)  # includes the handshake and QP setup
        if rc < 0:
            raise RuntimeError(f"first batch rc={rc}")
        moved, t1 = 0, mono()
        while mono() - t1 < a.seconds:
            rc = eng.batch_transfer_sync_write(tgt["hostname"], srcs, dsts, lens)
            if rc < 0:
                raise RuntimeError(f"batch rc={rc} after {moved >> 30} GiB")
            moved += n * buf.chunk
        dt = mono() - t1
        rec["gb_s"] = round(moved / dt / 1e9, 2)
        rec["gib"] = round(moved / (1 << 30), 1)
        rec["tx_top"] = top_nics(c0, counters(), r"tx|xmit")
    except Exception as e:
        rec["reason"] = f"{type(e).__name__}: {e}"[:300]
        seed = None
    put(done, {"seed": seed})
    if seed is not None:
        vp = os.path.join(a.rdv, f"verify-{a.tag}.json")
        if wait_name(vp, 120):
            rec.update(get(vp))
        else:
            rec["reason"] = "target verification timed out"
    put(a.out, rec)
    print("init", json.dumps(rec), flush=True)
    return 0 if rec["gb_s"] and rec.get("verified") else 1


# ----------------------------------------------------------------------------------------------------------------------
def read_tsv(path):
    try:
        with open(path) as fh:
            rows = [line.rstrip("\n").split("\t") for line in fh if line.strip() and not line.startswith("#")]
    except OSError:
        return []
    if not rows:
        return []
    head = rows[0]
    return [dict(zip(head, r)) for r in rows[1:]]


def read_kv(path):
    out = {}
    try:
        with open(path) as fh:
            for line in fh:
                if "=" in line:
                    k, v = line.rstrip("\n").split("=", 1)
                    out[k.strip()] = v.strip().strip('"')
    except OSError:
        pass
    return out


def ib_gbs(path):
    """Average GB/s from an ib_write_bw client output (results row: bytes iters peak avg msgrate, Gb/s)."""
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return None, "no output"
    for line in txt.splitlines():
        cols = line.split()
        if len(cols) >= 5:
            try:
                [float(c) for c in cols[:5]]
                return float(cols[3]) / 8.0, ""
            except ValueError:
                pass
    err = [l.strip() for l in txt.splitlines() if re.search(r"(?i)fail|unable|couldn|error|timeout|refused", l)]
    return None, (err[0] if err else (txt.strip().splitlines() or ["empty"])[-1])[:90]


def classify(ok, n):
    if not ok:
        return "NONE"
    diag = {(i, i) for i in range(n)}
    if len(ok) == n * n:
        return "FULL_MESH"
    if ok == diag:
        return "RAIL_ONLY"
    if diag <= ok:
        return f"RAIL+{len(ok) - n}_CROSS"
    return f"PARTIAL({len(ok)}/{n * n}, diag {len(ok & diag)}/{n})"


def matrix_text(title, n, cell):
    lines = [title, "A\\B  " + " ".join(f"{j:>7}" for j in range(n))]
    for i in range(n):
        lines.append(f"{i:>4} " + " ".join(f"{cell(i, j):>7}" for j in range(n)))
    return lines


def summary(outdir, a_node, b_node):
    cfg = read_kv(os.path.join(outdir, "cfg.sh"))
    nics = cfg.get("NICS", "").strip('"').split()
    n = len(nics)
    L = [f"XNODE cross-node RDMA / Mooncake check (P8D8 M0), job {cfg.get('JOB', '?')}: A={a_node} (prefill side, "
         f"initiator) -> B={b_node} (decode side, target); image {cfg.get('IMAGE', '?').strip(chr(34))}; GID index "
         f"{cfg.get('GIDX', '?')}; NICs {' '.join(nics)}", ""]
    tools = {nd: read_kv(os.path.join(outdir, f"tools-{nd}.txt")) for nd in (a_node, b_node)}
    for nd in (a_node, b_node):
        t = tools[nd]
        L.append(f"[{nd}] tools: ib_write_bw ctr={t.get('ib_write_bw')} host={t.get('host_ib_write_bw')}; ibv ports "
                 f"active in ctr {t.get('ibv_ports_active')}; mooncake {t.get('mooncake_version') or '?'}; knows "
                 f"DEST_DEVICE_AFFINITY={t.get('mc_knows_MC_ENABLE_DEST_DEVICE_AFFINITY')} "
                 f"HCA_PEER_AFFINITY={t.get('mc_knows_MC_ENABLE_HCA_PEER_AFFINITY')} IB_TC={t.get('mc_knows_MC_IB_TC')}; "
                 f"te_bench={t.get('te_bench') or 'none'}; gem_so={t.get('gem_so')}; torch GPUs {t.get('torch_gpus')}")
        for r in read_tsv(os.path.join(outdir, f"nics-{nd}.tsv")):
            L.append(f"   {r.get('dev'):<9} {r.get('state'):<7} {r.get('rate'):<14} {r.get('netdev'):<10} gid={r.get('gid')} "
                     f"{r.get('gid_type')} numa={r.get('numa')} pci={r.get('pci')} mtu={r.get('mtu')} v4={r.get('ipv4')} "
                     f"v6={r.get('ipv6')}")
    L.append("")
    verdicts = []

    # ping (L3 reachability rail address to rail address)
    ping = {}
    try:
        for line in open(os.path.join(outdir, "ping.tsv")):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4 and p[0].isdigit():
                ping[(int(p[0]), int(p[1]))] = (p[2] == "0", p[3])
    except OSError:
        pass
    if ping:
        ok = {k for k, v in ping.items() if v[0]}
        L += matrix_text(f"ping A ionic_i netdev -> B ionic_j GID[{cfg.get('GIDX')}] address (rtt ms, '-' = no reply): "
                         f"{classify(ok, n)}", n, lambda i, j: ping.get((i, j), (False, ""))[1] if ping.get((i, j), (0,))[0] else "-")
        verdicts.append(f"ping {len(ok)}/{n * n} {classify(ok, n)}")
        L.append("")
    else:
        verdicts.append("ping n/a")

    # ib_write_bw matrix
    ib, why = {}, {}
    for i in range(n):
        for r in range(n):
            j = (i + r) % n
            p = os.path.join(outdir, "ib", f"r{r}-i{i}-j{j}.cli")
            if os.path.exists(p):
                ib[(i, j)], why[(i, j)] = ib_gbs(p)
    if ib:
        ok = {k for k, v in ib.items() if v}
        cls = classify(ok, n)
        L += matrix_text(f"ib_write_bw A ionic_i -> B ionic_j, GB/s ({cfg.get('IB_SIZE')} B msgs, {cfg.get('IB_DUR')} s, "
                         f"1 QP, all {n} pairs of a round in parallel; '-' = failed): {cls}", n,
                         lambda i, j: f"{ib[(i, j)]:.1f}" if ib.get((i, j)) else "-")
        diag = [ib[(i, i)] for i in range(n) if ib.get((i, i))]
        off = [v for (i, j), v in ib.items() if i != j and v]
        fails = sorted({why[k] for k in ib if not ib[k] and why.get(k)})
        L.append(f"diag {len(diag)}/{n} mean {sum(diag) / len(diag):.1f} GB/s" if diag else "diag 0 ok")
        L.append(f"off-diag {len(off)}/{n * n - n}" + (f" mean {sum(off) / len(off):.1f} GB/s" if off else ""))
        if fails:
            L.append("failure messages: " + " | ".join(fails[:4]))
        tc = {i: ib_gbs(os.path.join(outdir, "ib", f"r{n}-i{i}-j{i}.cli")) for i in range(n)
              if os.path.exists(os.path.join(outdir, "ib", f"r{n}-i{i}-j{i}.cli"))}
        if tc:
            L.append(f"diag with --tclass={cfg.get('IB_TC')}: " + " ".join(
                f"{i}:{v[0]:.1f}" if v[0] else f"{i}:-" for i, v in sorted(tc.items())))
        verdicts.append(f"ib {len(ok)}/{n * n} {cls}" + (f" diag {sum(diag) / len(diag):.1f}GB/s" if diag else "")
                        + (f" off {sum(off) / len(off):.1f}GB/s" if off else ""))
        L.append("")
    # Mooncake DRAM fallback matrix
    mat = {}
    for f in glob.glob(os.path.join(outdir, "mc", "res-mat-r*-i*-j*.json")):
        m = re.search(r"-i(\d+)-j(\d+)\.json$", f)
        try:
            rec = get(f)
        except (OSError, ValueError):
            continue
        mat[(int(m.group(1)), int(m.group(2)))] = rec.get("gb_s") if rec.get("verified") else None
    if mat:
        ok = {k for k, v in mat.items() if v}
        L += matrix_text(f"Mooncake host-DRAM matrix (one device per side), GB/s: {classify(ok, n)}", n,
                         lambda i, j: f"{mat[(i, j)]:.1f}" if mat.get((i, j)) else "-")
        verdicts.append(f"mc-dram {len(ok)}/{n * n} {classify(ok, n)}")
        L.append("")
    if not ib and not mat:
        verdicts.append("NO NIC MATRIX")

    # Mooncake GPU -> GPU variants
    variants = [v.split("|")[0] for v in cfg.get("MC_VARIANTS", "").strip('"').split(";") if v]
    bg = cfg.get("B_GPUS", "").strip('"').split()
    mc_ok = {}
    for v in variants:
        rows = []
        oks = []
        for j in bg:
            p = os.path.join(outdir, "mc", f"res-{v}-b{j}.json")
            try:
                rec = get(p)
            except (OSError, ValueError):
                log = os.path.join(outdir, "mc", f"{v}-b{j}.init.log")
                tail = ""
                try:
                    tl = [l for l in open(log, errors="replace").read().splitlines() if l.strip()]
                    tail = (tl[-1] if tl else "")[:120]
                except OSError:
                    tail = "not run"
                rows.append(f"   B gpu{j}: no result ({tail})")
                continue
            good = bool(rec.get("gb_s")) and rec.get("verified") is True
            if good:
                oks.append(rec["gb_s"])
            tx = ",".join(d for d, _ in rec.get("tx_top", [])[:2]) or "?"
            rx = ",".join(d for d, _ in rec.get("rx_top", [])[:2]) or "?"
            rows.append(f"   B gpu{j}: {rec.get('gb_s') or '-':>6} GB/s verified={rec.get('verified')} first-batch "
                        f"{rec.get('first_batch_s')} s  A tx NIC {tx}  B rx NIC {rx}"
                        + (f"  reason: {rec['reason']}" if rec.get("reason") else ""))
        mc_ok[v] = (len(oks), len(bg))
        L.append(f"Mooncake GPU->GPU '{v}': A gpu{cfg.get('A_GPU')} -> B gpu j, 1 GiB in 32 MiB writes, "
                 f"{len(oks)}/{len(bg)} ok" + (f", {min(oks):.1f}-{max(oks):.1f} GB/s" if oks else ""))
        L += rows
        verdicts.append(f"mc {v} {len(oks)}/{len(bg)}" + (f" {min(oks):.0f}-{max(oks):.0f}GB/s" if oks else ""))
    L.append("")

    # What it means for P8D8
    ibcls = classify({k for k, v in ib.items() if v}, n) if ib else (classify({k for k, v in mat.items() if v}, n) if mat else "?")
    L.append("Reading for P8D8:")
    if ibcls == "FULL_MESH":
        L.append(" - every A NIC reaches every B NIC: a per-GPU NIC map on both sides (RDMA_GPU_NICS=ionic_0..7, the kit's "
                 "topology json) is enough; no Mooncake destination-NIC selection needed.")
    elif ibcls.startswith("RAIL"):
        L.append(" - rail fabric: A ionic_i reaches B ionic_i only (or mostly). Mooncake must pick the SAME rail on both "
                 "ends. Options: per-GPU NIC map + MC_ENABLE_DEST_DEVICE_AFFINITY (if 'rail-destaff' is 8/8 and its B rx "
                 "NIC == A tx NIC), or all KV on one rail ('nic0', ~one NIC of bandwidth), or a Mooncake patch.")
    elif ibcls in ("NONE", "?"):
        L.append(" - no NIC pair connected (or no matrix ran): P8D8 is blocked until cross-node RDMA works at all.")
    else:
        L.append(" - partial connectivity: check failed pairs (down rail / routing) before any P8D8 layout.")
    for v, (k, m) in mc_ok.items():
        L.append(f" - {v}: {k}/{m} B GPUs reachable from A gpu{cfg.get('A_GPU')}" + (" -> usable" if m and k == m else " -> NOT usable as is"))
    verdict = "; ".join(verdicts)
    with open(os.path.join(outdir, "summary.txt"), "w") as fh:
        fh.write("\n".join(L) + "\nVERDICT " + verdict + "\n")
    print(verdict)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(*sys.argv[2:5])
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["target", "init"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rdv", required=True)
    ap.add_argument("--stop", default=None)
    ap.add_argument("--ip", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--devices", default="")
    ap.add_argument("--mem", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--seconds", type=float, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    return target(a) if a.role == "target" else init(a)


if __name__ == "__main__":
    sys.exit(main())

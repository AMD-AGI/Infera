#!/usr/bin/env python3
"""Offline (no GPU, no vLLM) test of instr/engram_xleg.py's rendezvous: the creator-fallback fix of 12-11.

Two "legs" are two independent copies of the module loaded in this process (module state is per copy; the flock and the
unix socket in a temp VPD_ENGRAM_XLEG_DIR behave as between two processes). vLLM's engram_host_table is replaced by a fake
whose chunks are memfds, so the FDs really travel over SCM_RIGHTS. Cases:
  success   creator C creates table 0 and serves it, attacher D attaches (role attached, same chunk count) -- the success path
  late      C's create_table fails (vLLM's 5 % reserve check) BEFORE D connects: D must fall back at once
  waiting   D connects first and waits in _serve_one; C's create_table fails 1.5 s later: D must fall back right after that,
            not after VPD_ENGRAM_XLEG_WAIT_S
  devshm    C falls back and its per-leg table fails too (vLLM goes to /dev/shm): D must still be released
  longdir   (12-11, X/012) VPD_ENGRAM_XLEG_DIR so long that xleg.sock is > 107 bytes (AF_UNIX limit): C must still serve
            (bind / connect through /proc/self/fd/<dir fd>/xleg.sock, the socket file in the real dir) and D attach
  longlate  the same long dir, C's create_table fails: D falls back at once (the failure header reaches it)
  bindfail  C's server cannot start (bind raises 1.5 s after C took the lock, as in X/012): C must release the lock and
            D create the table itself within ~2 s, not wait VPD_ENGRAM_XLEG_WAIT_S for a server that never comes
Usage: python3 scripts/engram_xleg_fallback_test.py [MODULE_PATH]   (default: ../instr/engram_xleg.py next to this file)
With the pre-12-11 module the "late" / "waiting" / "devshm" cases FAIL (D waits for VPD_ENGRAM_XLEG_WAIT_S = 6 s here);
with the module of X/012 (before the AF_UNIX fix) "longdir", "longlate" and "bindfail" FAIL the same way.
"""
import collections
import importlib.util
import io
import os
import sys
import tempfile
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "instr", "engram_xleg.py")
WAIT_S = 6.0
CHUNK = 1 << 20


class Tee(io.TextIOBase):
    def __init__(self, real):
        self.real, self.buf, self.lock = real, [], threading.Lock()

    def write(self, s):
        with self.lock:
            self.buf.append(s)
        return self.real.write(s)

    def flush(self):
        self.real.flush()

    def text(self):
        with self.lock:
            return "".join(self.buf)


def install_fake_vllm(shm_dir):
    """The vLLM names engram_xleg imports outside the patched functions."""
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    for name in ("vllm", "vllm.utils", "vllm.distributed", "vllm.distributed.device_communicators", "vllm.models",
                 "vllm.models.deepseek_v41", "vllm.models.deepseek_v41.common"):
        mod(name)
    mod("vllm.utils.math_utils", round_up=lambda x, m: (x + m - 1) // m * m)
    mod("vllm.distributed.device_communicators.shm_broadcast", SHM_PATH=shm_dir)
    mod("vllm.models.deepseek_v41.common.engram", describe_error=lambda e: f"{type(e).__name__}: {e}",
        gather_errors=lambda group, error: error)


class FakeEHT(types.SimpleNamespace):
    """engram_host_table's helpers as used by engram_xleg; chunk handles are memfds."""

    ExportedHostTable = collections.namedtuple("ExportedHostTable", "padded_bytes socket_path")

    def __init__(self, name, reserve_fail_after=None, own_table_fails=False):
        super().__init__()
        self.name = name
        self.reserve_fail_after = reserve_fail_after  # None = reserve check passes; float = sleep, then raise
        self.own_table_fails = own_table_fails
        self.envs = types.SimpleNamespace(VLLM_ROCM_ENGRAM_HIP_VMM=True)
        self.SOCKET_TIMEOUT_S = 30
        self.logger = types.SimpleNamespace(warning=lambda *a: sys.stderr.write(f"[fake vllm] WARNING {a[0] % a[1:]}\n"))
        self.own_tables = 0

    def host_memory_supported(self):
        return True

    def _gpu_numa_node(self):
        return 0

    def _page_bytes(self):
        return 4096

    def _chunk_ranges(self, padded):
        return [(o, min(CHUNK, padded - o)) for o in range(0, padded, CHUNK)]

    def _create_chunk(self, length, node):
        fd = os.memfd_create(f"xleg-{self.name}")
        os.ftruncate(fd, length)
        return fd

    def _check_reserve(self, node, end, total):
        if self.reserve_fail_after is not None:
            time.sleep(self.reserve_fail_after)
            raise RuntimeError(f"host memory reserve check failed on NUMA node {node} (fake, {self.name})")

    def _export_fd(self, handle):
        return os.dup(handle)

    def _close(self, fds):
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        del fds[:]

    def _release(self, handles):
        self._close(handles)

    def _map_table(self, table, num_bytes, fds, handles):
        return {"views_of": self.name, "chunks": len(fds), "sizes": [os.fstat(fd).st_size for fd in fds]}

    def _create_table(self, num_bytes):
        if self.own_table_fails:
            raise RuntimeError(f"per-leg table failed too (fake, {self.name})")
        self.own_tables += 1
        padded = (num_bytes + 4095) // 4096 * 4096
        handles = [self._create_chunk(n, 0) for _, n in self._chunk_ranges(padded)]
        return handles, [os.dup(h) for h in handles], padded

    def _receive_fds(self, path, count):
        raise AssertionError("world_size 1: no peer receives FDs")

    def share_host_table(self, num_bytes, group):
        raise AssertionError("the original share_host_table must not be called with HIP VMM on")


class Group:
    rank_in_group, world_size = 0, 1

    def broadcast_object(self, obj):
        return obj


def load_leg(tag, xdir):
    os.environ.update(VPD_ENGRAM_XLEG_DIR=xdir, VPD_ENGRAM_XLEG_WAIT_S=str(WAIT_S), VPD_ENGRAM_XLEG_LEG="p",
                      VPD_ENGRAM_XLEG_NUMA="p", VPD_ENGRAM_XLEG_KEY="/models/fake")
    os.environ.pop("VPD_ENGRAM_XLEG", None)  # no import hook: the test patches the fake directly
    spec = importlib.util.spec_from_file_location(f"engram_xleg_{tag}", MODULE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m._cond = threading.Condition()
    return m


def long_dir(name):
    """A rendezvous dir whose xleg.sock path is 114 bytes (> 107), like X/012's
    /dev/shm/vpd_engram_xleg/cr-X-012-amd-recipe-decode-mc4540-destnic-umbp450register-c4608-short-1211T2245."""
    base = tempfile.mkdtemp(prefix=f"xleg-{name}-")
    xdir = os.path.join(base, "r" * max(1, 114 - len(base) - len("//xleg.sock")))
    os.makedirs(xdir)
    assert len(os.path.join(xdir, "xleg.sock")) > 107, xdir
    return xdir


def failing_start_server(module, after_s):
    """Replace module._start_server with one whose bind fails after_s seconds after the lock was taken."""
    def start_server():
        time.sleep(after_s)
        raise OSError("AF_UNIX path too long (simulated)")
    module._start_server = start_server


def run_case(name, c_eht, d_delay, expect_d_role, max_d_s, set_ready=False, xdir=None, c_setup=None):
    """C calls share_host_table at t=0, D at t=d_delay; returns (ok, detail)."""
    xdir = xdir or tempfile.mkdtemp(prefix=f"xleg-{name}-")
    c, d = load_leg(f"c_{name}", xdir), load_leg(f"d_{name}", xdir)
    if c_setup:
        c_setup(c)
    d_eht = FakeEHT("D")
    sh_c, sh_d = c._make_share_host_table(c_eht), d._make_share_host_table(d_eht)
    num_bytes = 3 * CHUNK + 1000
    res = {}

    def leg(tag, sh):
        t = time.monotonic()
        try:
            res[tag] = (sh(num_bytes, Group()), None, time.monotonic() - t)
        except Exception as e:  # noqa: BLE001
            res[tag] = (None, e, time.monotonic() - t)

    def ready_soon():  # in vLLM, DPSharedEngramStorage.load_weight sets "ready" once the creator loaded its weights
        for _ in range(200):
            with c._cond:
                if 0 in c._tables:
                    c._tables[0]["ready"].set()
                    return
            time.sleep(0.05)

    if set_ready:
        threading.Thread(target=ready_soon, daemon=True).start()
    tc = threading.Thread(target=leg, args=("C", sh_c), daemon=True)
    tc.start()
    time.sleep(d_delay)
    td = threading.Thread(target=leg, args=("D", sh_d), daemon=True)
    td.start()
    td.join(WAIT_S * 3)
    tc.join(WAIT_S * 3)
    if "D" not in res or "C" not in res:
        return False, f"a leg did not return: {sorted(res)}"
    d_views, d_err, d_s = res["D"]
    d_role = d._state["role"]
    d_last = d._tables.get(0, {}).get("role") or ("own" if d_eht.own_tables else ("devshm" if d_views is None else "?"))
    detail = (f"C role {c._state['role']} views {res['C'][0]} | D role {d_role} table {d_last} views {d_views} "
              f"error {d_err!r} in {d_s:.2f} s (D connected {d_delay:.1f} s after C)")
    detail += f" | sock path {len(os.path.join(xdir, 'xleg.sock'))} B"
    ok = d_err is None and d_last == expect_d_role and d_s <= max_d_s
    if expect_d_role == "attached":
        ok = ok and d_views is not None and d_views["chunks"] == len(c_eht._chunk_ranges(c._tables[0]["padded"]))
        ok = ok and os.path.exists(os.path.join(xdir, "xleg.sock"))  # the socket file lives in the real dir
    return ok, detail


def main():
    tee = Tee(sys.stderr)
    sys.stderr = tee
    shm = tempfile.mkdtemp(prefix="xleg-shm-")
    install_fake_vllm(shm)
    print(f"module under test: {os.path.realpath(MODULE)}")
    results = []

    results.append(("success", *run_case("success", FakeEHT("C"), 0.5, "attached", 3.0, set_ready=True)))
    # late: C fails before D connects
    results.append(("late", *run_case("late", FakeEHT("C", reserve_fail_after=0.2), 1.0, "own", 2.0)))
    # waiting: D connects and waits; C fails 1.5 s later
    results.append(("waiting", *run_case("waiting", FakeEHT("C", reserve_fail_after=1.5), 0.3, "own", 3.0)))
    # devshm: C's own per-leg table fails as well (vLLM falls back to /dev/shm on C)
    results.append(("devshm", *run_case("devshm", FakeEHT("C", reserve_fail_after=1.0, own_table_fails=True), 0.3,
                                        "own", 3.0)))
    # longdir: the X/012 failure -- the rendezvous socket path is longer than AF_UNIX allows
    results.append(("longdir", *run_case("longdir", FakeEHT("C"), 0.5, "attached", 3.0, set_ready=True,
                                         xdir=long_dir("longdir"))))
    results.append(("longlate", *run_case("longlate", FakeEHT("C", reserve_fail_after=0.2), 1.0, "own", 2.0,
                                          xdir=long_dir("longlate"))))
    # bindfail: whatever stops C's server (here a simulated bind error 1.5 s after C took the lock), D must not wait
    results.append(("bindfail", *run_case("bindfail", FakeEHT("C"), 0.3, "created", 3.0,
                                          c_setup=lambda m: failing_start_server(m, 1.5))))
    log = tee.text()
    fell_back_line = any("[engram_xleg]" in ln and "creator fell back" in ln for ln in log.splitlines())
    print()
    npass = 0
    for name, ok, detail in results:
        npass += ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    if any(n != "success" for n, _, _ in results):
        ok = fell_back_line
        npass += ok
        print(f"{'PASS' if ok else 'FAIL'} log: an attacher logged '[engram_xleg] ... creator fell back'")
    total = len(results) + 1
    print(f"{npass}/{total} passed")
    sys.exit(0 if npass == total else 1)


if __name__ == "__main__":
    main()

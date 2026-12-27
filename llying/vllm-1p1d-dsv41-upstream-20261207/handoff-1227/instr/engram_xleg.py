"""Share ONE copy of the Engram host tables between the prefill and decode engines on a node (analysis/engram-cross-leg-share.zh-CN.md §2.3).

vLLM shares a DeepSeek-V4.1 Engram host table only inside one engine's DP group: group rank 0 creates it in HIP VMM host
memory (VLLM_ROCM_ENGRAM_HIP_VMM=1, models/deepseek_v41/amd/ops/engram_host_table.py) and hands the chunks' dmabuf FDs to
its DP peers over a throw-away unix socket. The P and D legs of a 1P1D deployment run in one container (--ipc=host) and
each create the same 2 x 94.42 GiB, which the driver charges to the first GPU's GTT (card1) for both legs.

This module replaces engram_host_table.share_host_table with a copy whose group rank 0 first looks for the other leg:
  * one rendezvous per node and run in $VPD_ENGRAM_XLEG_DIR: xleg.lock (flock) and xleg.sock (a unix socket server);
  * the process holding the lock is the creator of ALL tables (one role per process, so the two legs never wait on each
    other's weight loading); it serves each table's FDs once its weights are loaded (both parameters through
    DPSharedEngramStorage.load_weight) and keeps dup()s of the FDs for its whole life;
  * the other leg's rank 0 connects, sends the table index, receives (header, FDs), maps the table before telling its own
    DP peers (so a failure can still fall back), and then distributes the FDs to them exactly as vLLM does;
  * an attaching process keeps the FDs too and waits on the lock in a thread: when the creator exits it takes the lock
    and serves the tables, so a restarted creator re-attaches instead of allocating another copy;
  * an attaching rank 0 does not write the table: its load_weight compares 64 rows of the checkpoint shard with the
    shared table (deterministic sample, _verify_rows) and raises on any difference.
Any error or a timeout before attaching falls back to the current behaviour (this leg creates its own table).
If the serving process cannot provide table k itself (12-11: the creator's create_table failed, e.g. vLLM's 5 % host-memory
reserve check on a full node, and it fell back to a per-leg table or /dev/shm), it answers every waiting and later request
for k with a failure header instead of keeping the attachers in wait_for(k in _tables) for VPD_ENGRAM_XLEG_WAIT_S; the
attachers log "creator fell back" and fall back at once (their own table, or vLLM's /dev/shm path).
12-11 (X/012): a unix socket path holds at most 107 bytes; a long run name made $VPD_ENGRAM_XLEG_DIR/xleg.sock 114 bytes,
the creator's bind raised OSError('AF_UNIX path too long') AFTER it had taken the lock, so it fell back to a per-leg table
while the other legs, seeing a held lock and no server, waited VPD_ENGRAM_XLEG_WAIT_S (1800 s; gloo timed out). Now a path
over 107 bytes is reached through /proc/self/fd/<fd of its directory>/xleg.sock (the same file; paths that fit are used
exactly as before), and a creator whose server cannot start releases the lock, so another leg creates and serves instead.

Env (all legs): VPD_ENGRAM_XLEG=auto (anything else: inert), VPD_ENGRAM_XLEG_DIR (/dev/shm/vpd_engram_xleg/default; use
one per run), VPD_ENGRAM_XLEG_LEG=p|d, VPD_ENGRAM_XLEG_NUMA=p (default: only the P leg creates, on its GPU's NUMA node; D
waits for it) | interleave (whichever leg comes first creates, 2 GiB chunks alternating over the NUMA nodes),
VPD_ENGRAM_XLEG_WAIT_S (1800), VPD_ENGRAM_XLEG_KEY (optional identity both legs must agree on, e.g. the model path).
Measured on AUS (amdgpu 6.16.13, scripts/engram_xleg_test.sh, logs/xleg-test-numa2): hipMemCreate's HOST_NUMA node is
not honoured -- every table lands on NUMA node 0 and is charged to card1's GTT whatever node or GPU asks (also with
ROCR_VISIBLE_DEVICES) -- so on this driver the NUMA setting only decides which leg may create (p: prefill only).
Loaded in every Python process through engram_xleg.pth; patches nothing unless VPD_ENGRAM_XLEG=auto.
"""

import os
import sys

_ON = os.environ.get("VPD_ENGRAM_XLEG") == "auto"
_HOST_TABLE = "vllm.models.deepseek_v41.amd.ops.engram_host_table"
_COMMON = "vllm.models.deepseek_v41.common.engram"
_TARGETS = (_HOST_TABLE, _COMMON)

_DIR = os.environ.get("VPD_ENGRAM_XLEG_DIR", "/dev/shm/vpd_engram_xleg/default")
_LEG = os.environ.get("VPD_ENGRAM_XLEG_LEG", "")
_NUMA = os.environ.get("VPD_ENGRAM_XLEG_NUMA", "p")
_WAIT_S = float(os.environ.get("VPD_ENGRAM_XLEG_WAIT_S", "1800"))
_KEY = os.environ.get("VPD_ENGRAM_XLEG_KEY", "")
_FD_BATCH = 32

# Process state (rank 0 of an engine's Engram DP group only).
_state = {
    "role": None,  # "created" | "attached" (decided at the first table)
    "next_k": 0,
    "lock_fd": None,
    "server": False,
    "takeover": False,
    "last": None,  # (k, role) of the latest share_host_table call in this process, read by DPSharedEngramStorage
}
_tables = {}  # k -> {"fds", "padded", "num_bytes", "ready": Event, "ptrs": set, "loaded": set, "role"}
_failed = {}  # k -> reason: tables this serving process will never serve (it fell back); guarded by _cond
_cond = None  # threading.Condition guarding _tables (created lazily)


def _log(msg):
    sys.stderr.write(f"[engram_xleg] pid {os.getpid()}: {msg}\n")
    sys.stderr.flush()


def _gib(n):
    return f"{n / 2**30:.2f} GiB"


def _sock_path():
    return os.path.join(_DIR, "xleg.sock")


_UNIX_PATH_MAX = 107  # sun_path is 108 bytes with the terminating NUL


class _SockAddr:
    """A filesystem unix-socket path usable by bind / connect: the path itself when it fits in sun_path, else
    /proc/self/fd/<fd of its directory>/<name> (the same file; the directory fd stays open inside the with block)."""

    def __init__(self, path):
        self.path, self.fd = path, None

    def __enter__(self):
        if len(os.fsencode(self.path)) <= _UNIX_PATH_MAX:
            return self.path
        self.fd = os.open(os.path.dirname(self.path) or ".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        short = f"/proc/self/fd/{self.fd}/{os.path.basename(self.path)}"
        if len(os.fsencode(short)) > _UNIX_PATH_MAX:
            raise OSError(f"AF_UNIX path too long even via /proc/self/fd: {short}")
        return short

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        return False


def _lock_path():
    return os.path.join(_DIR, "xleg.lock")


def _ensure_dir():
    os.makedirs(_DIR, exist_ok=True)
    try:
        os.chmod(_DIR, 0o777)
    except OSError:
        pass


def _numa_nodes():
    """Host NUMA nodes that have memory."""
    nodes = []
    base = "/sys/devices/system/node"
    for name in sorted(os.listdir(base)):
        if name.startswith("node") and name[4:].isdigit():
            try:
                with open(f"{base}/{name}/meminfo") as f:
                    total = next(int(line.split()[3]) for line in f if "MemTotal" in line)
            except Exception:  # noqa: BLE001
                continue
            if total > 0:
                nodes.append(int(name[4:]))
    return nodes or [0]


def _verify_rows(num_rows):
    """Rows the attaching rank compares with the checkpoint: first 16, last 16, 32 seeded random."""
    import torch

    n = int(num_rows)
    head = list(range(min(16, n)))
    tail = list(range(max(0, n - 16), n))
    g = torch.Generator().manual_seed(1234)
    rand = torch.randint(0, max(n, 1), (32,), generator=g).tolist() if n else []
    return sorted(set(head + tail + rand))


# ---------------------------------------------------------------------------------------------------------------------
# table creation with a NUMA policy
# ---------------------------------------------------------------------------------------------------------------------
def create_table(eht, num_bytes, policy):
    """eht._create_table with a NUMA policy: "local" (the GPU's node, vLLM's own), an int node, or "interleave"."""
    from vllm.utils.math_utils import round_up

    local = eht._gpu_numa_node()
    if policy in ("local", "p", None):
        nodes = [local]
    elif policy == "interleave":
        nodes = _numa_nodes()
    else:
        nodes = [int(policy)]
    padded_bytes = round_up(num_bytes, eht._page_bytes())
    handles, fds = [], []
    try:
        for i, (offset, length) in enumerate(eht._chunk_ranges(padded_bytes)):
            node = nodes[i % len(nodes)]
            handles.append(eht._create_chunk(length, node))
            eht._check_reserve(node, offset + length, padded_bytes)
        for handle in handles:
            fds.append(eht._export_fd(handle))
    except BaseException:
        eht._close(fds)
        eht._release(handles)
        raise
    return handles, fds, padded_bytes


# ---------------------------------------------------------------------------------------------------------------------
# FD server (creator, or an attacher that took over the lock)
# ---------------------------------------------------------------------------------------------------------------------
def _recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return buf


def _serve_one(conn):
    import json
    import socket

    with conn:
        try:
            conn.settimeout(_WAIT_S + 60)
            k = int.from_bytes(_recv_exact(conn, 4), "little")
            with _cond:
                if not _cond.wait_for(lambda: k in _tables or k in _failed, timeout=_WAIT_S):
                    return
                entry = _tables.get(k)
                failed = _failed.get(k) if entry is None else None
            if entry is None:
                header = json.dumps({"k": k, "n": 0, "failed": failed, "key": _KEY, "pid": os.getpid()}).encode()
                conn.sendall(len(header).to_bytes(4, "little") + header)
                _log(f"told a waiting leg that table {k} will not be served ({failed})")
                return
            if not entry["ready"].wait(timeout=_WAIT_S):
                return
            fds = entry["fds"]
            header = json.dumps({"k": k, "num_bytes": entry["num_bytes"], "padded": entry["padded"],
                                 "n": len(fds), "key": _KEY, "pid": os.getpid()}).encode()
            conn.sendall(len(header).to_bytes(4, "little") + header)
            for i in range(0, len(fds), _FD_BATCH):
                socket.send_fds(conn, [b"\0"], fds[i:i + _FD_BATCH])
            _log(f"served table {k} ({_gib(entry['padded'])}, {len(fds)} FDs)")
        except Exception as e:  # noqa: BLE001
            _log(f"serving a connection failed: {e!r}")


def _start_server():
    import socket
    import threading

    if _state["server"]:
        return
    path = _sock_path()
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    server = socket.socket(socket.AF_UNIX)
    try:
        with _SockAddr(path) as addr:
            server.bind(addr)
        os.chmod(path, 0o777)
    except BaseException:
        server.close()
        raise
    server.listen(64)
    _state["server"] = True

    def loop():
        while True:
            conn, _ = server.accept()
            threading.Thread(target=_serve_one, args=(conn,), daemon=True).start()

    threading.Thread(target=loop, daemon=True, name="engram_xleg_server").start()
    _log(f"serving at {path}")


def _try_lock(blocking=False):
    import fcntl

    if _state["lock_fd"] is not None:
        return True
    _ensure_dir()
    fd = os.open(_lock_path(), os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
    except OSError:
        os.close(fd)
        return False
    _state["lock_fd"] = fd  # held (open) for the life of the process
    return True


def _release_lock():
    fd, _state["lock_fd"] = _state["lock_fd"], None
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


def _start_takeover():
    """An attacher waits for the creator's lock; when the creator exits it serves the tables it holds."""
    import threading

    if _state["takeover"]:
        return
    _state["takeover"] = True

    def run():
        try:
            _try_lock(blocking=True)
            _start_server()
            _log("took over the rendezvous (the creator exited); serving the tables this process holds")
        except Exception as e:  # noqa: BLE001
            _release_lock()  # holding the lock without a server would make every later leg wait for nothing
            _log(f"takeover failed: {e!r}")

    threading.Thread(target=run, daemon=True, name="engram_xleg_takeover").start()


def _mark_failed(k, reason):
    """This process serves the rendezvous but will not provide table k: wake and answer the attachers waiting for it."""
    if _cond is None:
        return
    with _cond:
        if k in _tables or k in _failed:
            return
        _failed[k] = reason
        _cond.notify_all()
    _log(f"table {k}: not served by this process ({reason}); waiting legs are told to fall back")


# ---------------------------------------------------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------------------------------------------------
class CreatorFellBack(RuntimeError):
    """The serving process reported that it will not serve the requested table."""


def _connect():
    import socket

    s = socket.socket(socket.AF_UNIX)
    try:
        s.settimeout(10)
        with _SockAddr(_sock_path()) as addr:
            s.connect(addr)
    except OSError:
        s.close()
        return None
    return s


def _fetch(s, k, num_bytes, eht):
    """Receive table k's FDs over the connected socket s (closed here)."""
    import json
    import socket

    from vllm.utils.math_utils import round_up

    fds = []
    with s:
        try:
            s.settimeout(_WAIT_S + 60)
            s.sendall(int(k).to_bytes(4, "little"))
            header = json.loads(_recv_exact(s, int.from_bytes(_recv_exact(s, 4), "little")))
            if header.get("failed"):
                raise CreatorFellBack(f"table {k}: creator fell back (serving pid {header.get('pid')}: {header['failed']})")
            n = int(header["n"])
            while len(fds) < n:
                _, got, _, _ = socket.recv_fds(s, 1, _FD_BATCH)
                if not got:
                    raise ConnectionError("the serving leg closed the socket")
                fds.extend(got)
            padded = int(header["padded"])
            problems = []
            if int(header["num_bytes"]) != num_bytes:
                problems.append(f"num_bytes {header['num_bytes']} != {num_bytes}")
            if header.get("key", "") != _KEY:
                problems.append(f"key {header.get('key')!r} != {_KEY!r}")
            if padded != round_up(num_bytes, eht._page_bytes()):
                problems.append(f"padded {padded} != {round_up(num_bytes, eht._page_bytes())}")
            if n != len(eht._chunk_ranges(padded)):
                problems.append(f"{n} FDs for {len(eht._chunk_ranges(padded))} chunks")
            if problems:
                raise RuntimeError("table mismatch: " + "; ".join(problems))
            return fds, padded, header
        except BaseException:
            eht._close(fds)
            raise


def _attach(eht, k, num_bytes, deadline, may_create):
    """Try to attach table k until deadline. Returns ("attached", fds, padded, info) or ("create", ...) or None."""
    import time

    last_err = None
    while True:
        s = _connect()
        if s is not None:
            try:
                fds, padded, header = _fetch(s, k, num_bytes, eht)
                return ("attached", fds, padded, f"from pid {header.get('pid')}")
            except CreatorFellBack as e:
                _log(f"{e}; not waiting for it any longer")
                return ("fellback", None, None, str(e))
            except Exception as e:  # noqa: BLE001
                last_err = e
        if may_create and _try_lock():
            return ("create", None, None, None)
        if time.monotonic() >= deadline:
            return ("timeout", None, None, f"{last_err!r}" if last_err else "no serving leg")
        time.sleep(0.5)


def _obtain(eht, k, num_bytes):
    """Rank 0: (handles, fds, padded, views, role, how) for table k, or raise to make the caller fall back."""
    import time

    t0 = time.monotonic()
    role = _state["role"]
    may_create = _NUMA != "p" or _LEG != "d"
    if role is None:
        # A live server first (a restarted creator re-attaches); else the lock; else wait for whoever holds it.
        got = _attach(eht, k, num_bytes, t0 + _WAIT_S, may_create)
        if got[0] == "create":
            role = "created"
        elif got[0] == "attached":
            role = "attached"
        elif got[0] == "fellback":
            raise RuntimeError(got[3])
        else:
            raise TimeoutError(f"no table {k} within {_WAIT_S:.0f} s ({got[3]})")
        _state["role"] = role
    elif role == "attached":
        got = _attach(eht, k, num_bytes, t0 + _WAIT_S, False)
        if got[0] == "fellback":
            raise RuntimeError(got[3])
        if got[0] != "attached":
            raise TimeoutError(f"no table {k} from the serving leg ({got[3]})")
    else:
        got = ("create",)

    if role == "created":
        try:
            _start_server()
        except BaseException as e:
            # Nobody can attach to this process: give the lock back (and forget the role) so a waiting leg takes it and
            # creates / serves instead of waiting VPD_ENGRAM_XLEG_WAIT_S for a server that will never come up.
            _release_lock()
            _state["role"] = None
            _log(f"table {k}: cannot serve ({e!r}); released the rendezvous lock")
            raise
        handles, fds, padded = create_table(eht, num_bytes, "interleave" if _NUMA == "interleave" else "local")
        return handles, fds, padded, None, "created", f"NUMA {'interleave' if _NUMA == 'interleave' else eht._gpu_numa_node()}"
    # Map before the group hears of the table, so a failure still falls back to a private table.
    fds, padded = got[1], got[2]
    handles = []
    try:
        views = eht._map_table(eht.ExportedHostTable(padded, ""), num_bytes, fds, handles)
    except BaseException:
        eht._close(fds)
        eht._release(handles)
        raise
    _start_takeover()
    return handles, fds, padded, views, "attached", f"{got[3]}, waited {time.monotonic() - t0:.1f} s"


def _register(k, fds, padded, num_bytes, role):
    import threading

    dups = [os.dup(fd) for fd in fds]
    ready = threading.Event()
    if role == "attached":
        ready.set()
    with _cond:
        _tables[k] = {"fds": dups, "padded": padded, "num_bytes": num_bytes, "ready": ready, "ptrs": set(),
                      "loaded": set(), "role": role}
        _cond.notify_all()


# ---------------------------------------------------------------------------------------------------------------------
# the replacement of engram_host_table.share_host_table (the original's structure, rank 0's source changed)
# ---------------------------------------------------------------------------------------------------------------------
def _make_share_host_table(eht):
    import shutil
    import socket
    import tempfile

    from vllm.distributed.device_communicators.shm_broadcast import SHM_PATH
    from vllm.models.deepseek_v41.common.engram import describe_error, gather_errors

    orig = eht.share_host_table

    def share_host_table(num_bytes, group):
        k = _state["next_k"]
        _state["next_k"] += 1
        _state["last"] = None
        handles, fds = [], []
        table = error = server = directory = None
        views = None
        role = how = None
        rank0 = group.rank_in_group == 0
        if rank0 and eht.envs.VLLM_ROCM_ENGRAM_HIP_VMM and eht.host_memory_supported():
            try:
                try:
                    handles, fds, padded_bytes, views, role, how = _obtain(eht, k, num_bytes)
                except Exception as e:  # noqa: BLE001
                    _log(f"table {k}: FALLBACK to a per-leg table ({e!r})")
                    if _state["server"]:
                        _mark_failed(k, f"creator fell back to a per-leg table: {e!r}")
                    handles, fds, padded_bytes = eht._create_table(num_bytes)
                    role, how = "own", f"NUMA {eht._gpu_numa_node()}"
                directory = tempfile.mkdtemp(prefix="vllm_engram_", dir=SHM_PATH)
                server = socket.socket(socket.AF_UNIX)
                server.settimeout(eht.SOCKET_TIMEOUT_S)
                server.bind(path := os.path.join(directory, "fds"))
                server.listen(group.world_size)
                table = eht.ExportedHostTable(padded_bytes, path)
            except Exception as exc:  # noqa: BLE001
                error = describe_error(exc)
        elif rank0:
            # HIP VMM off or unsupported: nothing to share across legs; vLLM's own path decides.
            _state["next_k"] -= 1
            return orig(num_bytes, group)
        table, error = group.broadcast_object((table, error))
        try:
            if table is not None:
                if server is not None:
                    for _ in range(group.world_size - 1):
                        connection, _ = server.accept()
                        with connection:
                            for fd in fds:
                                socket.send_fds(connection, [b"\0"], [fd])
                else:
                    count = len(eht._chunk_ranges(table.padded_bytes))
                    fds = eht._receive_fds(table.socket_path, count)
                if views is None:
                    views = eht._map_table(table, num_bytes, fds, handles)
        except Exception as exc:  # noqa: BLE001
            error = describe_error(exc)
        finally:
            if rank0 and role in ("created", "attached") and table is not None and error is None:
                try:
                    _register(k, fds, table.padded_bytes, num_bytes, role)
                except Exception as e:  # noqa: BLE001
                    _log(f"table {k}: keeping the FDs failed ({e!r}); it will not be served")
            if rank0 and _state["server"] and k not in _tables:
                # The creator (or an attacher that took over) fell back for table k: its socket is already up and the
                # other legs wait on it -- tell them now instead of letting them wait VPD_ENGRAM_XLEG_WAIT_S.
                _mark_failed(k, f"role {role or 'none'}, {'vLLM falls back to /dev/shm: ' + str(error) if error else 'per-leg table'}")
            eht._close(fds)
            eht._release(handles)
            if server is not None:
                server.close()
            if directory is not None:
                shutil.rmtree(directory, ignore_errors=True)
        if table is not None and not (error := gather_errors(group, error)):
            if rank0:
                _state["last"] = (k, role)
                _log(f"table {k}: {role} {_gib(table.padded_bytes)} ({how})"
                     + (", serving once its weights are loaded" if role == "created" else ""))
            return views
        if error and rank0:
            eht.logger.warning(
                "Engram host table cannot use HIP VMM host memory (%s); falling back to /dev/shm.", error)
            _log(f"table {k}: vLLM falls back to /dev/shm ({error})")
        return None

    share_host_table._engram_xleg = True
    return share_host_table


# ---------------------------------------------------------------------------------------------------------------------
# DPSharedEngramStorage: remember which table it holds; attachers verify instead of writing; creators mark ready
# ---------------------------------------------------------------------------------------------------------------------
def _verify(param, loaded_weight):
    import torch

    if loaded_weight.element_size() == 1:
        loaded_weight = loaded_weight.view(torch.uint8)
    part_rows = param.shape[0]
    shard = loaded_weight.narrow(0, param.engram_vocab_start, part_rows)
    if tuple(shard.shape) != tuple(param.shape):
        raise RuntimeError(f"engram shard {tuple(shard.shape)} does not fit param {tuple(param.shape)}")
    rows = torch.tensor(_verify_rows(part_rows), dtype=torch.long)
    want = shard.index_select(0, rows.to(shard.device)).cpu().contiguous()
    have = param.data.view(torch.uint8).index_select(0, rows).contiguous()
    if not torch.equal(want, have):
        bad = (want != have).flatten(1).any(1).nonzero().flatten().tolist()
        raise RuntimeError(f"[engram_xleg] the shared Engram table differs from this leg's checkpoint at rows "
                           f"{[rows[i].item() for i in bad[:8]]} (of {len(rows)} compared)")


def _patch_common(m):
    import torch

    cls = m.DPSharedEngramStorage
    if getattr(cls, "_engram_xleg", False):
        return
    cls._engram_xleg = True
    orig_init = cls.__init__
    orig_load = cls.load_weight

    def __init__(self, *args, **kwargs):
        _state["last"] = None
        orig_init(self, *args, **kwargs)
        self._xleg = _state["last"]
        _state["last"] = None
        if self._xleg is not None:
            k, _ = self._xleg
            with _cond:
                if k in _tables:
                    _tables[k]["ptrs"] = {self.weight.data_ptr(), self.weight_scale_inv.data_ptr()}

    def load_weight(self, param, loaded_weight):
        x = getattr(self, "_xleg", None)
        if x is None:
            return orig_load(self, param, loaded_weight)
        k, role = x
        if role == "attached":
            if self.group.rank_in_group == 0:
                _verify(param, loaded_weight)
            torch.distributed.barrier(group=self.group.cpu_group)
            entry = _tables.get(k)
            if entry is not None:
                entry["loaded"].add(param.data_ptr())
                if entry["ptrs"] and entry["loaded"] >= entry["ptrs"]:
                    _log(f"table {k}: attached copy matches this leg's checkpoint ({len(_verify_rows(param.shape[0]))} rows x 2 params)")
            return None
        out = orig_load(self, param, loaded_weight)
        entry = _tables.get(k)
        if entry is not None and self.group.rank_in_group == 0:
            entry["loaded"].add(param.data_ptr())
            if entry["ptrs"] and entry["loaded"] >= entry["ptrs"] and not entry["ready"].is_set():
                entry["ready"].set()
                _log(f"table {k}: weights loaded; ready to serve")
        return out

    cls.__init__ = __init__
    cls.load_weight = load_weight
    _log(f"patched {_COMMON}.DPSharedEngramStorage (verify-or-load, ready signal)")


def _patch_host_table(m):
    if getattr(m.share_host_table, "_engram_xleg", False):
        return
    m.share_host_table = _make_share_host_table(m)
    _log(f"patched {_HOST_TABLE}.share_host_table (dir {_DIR}, leg {_LEG or '?'}, numa {_NUMA}, wait {_WAIT_S:.0f} s)")


def _patch(fullname, module):
    global _cond
    if _cond is None:
        import threading

        _cond = threading.Condition()
    if fullname == _HOST_TABLE:
        _patch_host_table(module)
    elif fullname == _COMMON:
        _patch_common(module)


def install_now():
    """For tests: patch already-imported modules (and import them)."""
    import importlib

    for name in _TARGETS:
        _patch(name, importlib.import_module(name))


if _ON:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in _TARGETS:
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            else:
                return None
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                try:
                    _patch(fullname, module)
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[engram_xleg] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())

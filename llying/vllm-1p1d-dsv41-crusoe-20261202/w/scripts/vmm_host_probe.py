"""HIP VMM host-memory probe for umbp_gtt_diag.sbatch (T4): one process that does what an engine's Engram host table does.

  vmm_host_probe.py TAG [--alloc GIB] [--serve SOCK] [--import SOCK] --stop FILE
    --alloc GIB   hipMemCreate GIB GiB of host memory in 2 GiB chunks (hipMemLocationTypeHostNuma, the node of HIP device
                  0's PCI bus, as vLLM's engram_host_table / instr/umbp_vmm_pool.c ask), map it at one device range and
                  hipMemSetAccess it for every visible device;
    --serve SOCK  then hand every chunk's dmabuf FD to each client of the unix socket SOCK (header json + SCM_RIGHTS, as
                  instr/engram_xleg.py does for the cross-leg Engram table);
    --import SOCK connect to SOCK (waits up to 300 s for it), receive the FDs, hipMemImportFromShareableHandle each,
                  map them and hipMemSetAccess for every visible device (an attaching leg / DP peer);
    then holds everything until FILE exists. Every step prints one line "<TAG> <STEP> ok|FAIL ..." (stdout, flushed).
"""
import ctypes
import json
import os
import socket
import sys
import threading
import time

C = ctypes
tag = sys.argv[1]
args = sys.argv[2:]
opt = {args[i]: args[i + 1] for i in range(0, len(args) - 1, 2)}
CHUNK = 2 << 30


def say(step, ok, msg):
    print(f"{time.strftime('%H:%M:%S')} {tag} {step} {'ok' if ok else 'FAIL'} {msg}", flush=True)


hip = C.CDLL("libamdhip64.so", mode=C.RTLD_GLOBAL)


class Loc(C.Structure):
    _fields_ = [("type", C.c_int), ("id", C.c_int)]


class Prop(C.Structure):  # hipMemAllocationProp (instr/umbp_vmm_pool.c HipAllocationProp)
    _fields_ = [("type", C.c_int), ("htype", C.c_int), ("loc", Loc), ("win32", C.c_void_p), ("flags", C.c_uint)]


class Acc(C.Structure):  # hipMemAccessDesc
    _fields_ = [("loc", Loc), ("flags", C.c_int)]


VP, SZ = C.c_void_p, C.c_size_t
hip.hipMemCreate.argtypes = [C.POINTER(VP), SZ, C.POINTER(Prop), C.c_ulonglong]
hip.hipMemExportToShareableHandle.argtypes = [C.POINTER(C.c_int), VP, C.c_int, C.c_ulonglong]
hip.hipMemImportFromShareableHandle.argtypes = [C.POINTER(VP), VP, C.c_int]
hip.hipMemAddressReserve.argtypes = [C.POINTER(VP), SZ, SZ, VP, C.c_ulonglong]
hip.hipMemMap.argtypes = [VP, SZ, SZ, VP, C.c_ulonglong]
hip.hipMemSetAccess.argtypes = [VP, SZ, C.POINTER(Acc), SZ]
hip.hipMemGetAllocationGranularity.argtypes = [C.POINTER(SZ), C.POINTER(Prop), C.c_int]

n = C.c_int()
rc = hip.hipGetDeviceCount(C.byref(n))
buses = []
for d in range(n.value if rc == 0 else 0):
    b = C.create_string_buffer(64)
    hip.hipDeviceGetPCIBusId(b, 64, d)
    buses.append(b.value.decode().lower())
try:
    node = int(open(f"/sys/bus/pci/devices/{buses[0]}/numa_node").read()) if buses else 0
except OSError:
    node = 0
node = max(node, 0)
say("devices", rc == 0 and n.value > 0, f"{n.value} HIP devices {','.join(buses)}; host NUMA node {node}")
if rc or n.value <= 0:
    sys.exit(1)


def map_all(handles, sizes, step):
    """Reserve one range, map every handle, give every visible device access. Returns the base or exits."""
    total = sum(sizes)
    base = VP()
    e = hip.hipMemAddressReserve(C.byref(base), total, 2 << 20, None, 0)
    if e:
        say(step, False, f"hipMemAddressReserve error {e}")
        sys.exit(1)
    off = 0
    for i, (h, s) in enumerate(zip(handles, sizes)):
        e = hip.hipMemMap(VP(base.value + off), s, 0, h, 0)
        if e:
            say(step, False, f"hipMemMap of chunk {i} error {e}")
            sys.exit(1)
        off += s
    for d in range(n.value):
        acc = Acc(Loc(1, d), 3)
        e = hip.hipMemSetAccess(base, total, C.byref(acc), 1)
        if e:
            say(step, False, f"hipMemSetAccess for device {d} error {e}")
            sys.exit(1)
    return base.value


handles, sizes = [], []
if "--alloc" in opt:
    gib = int(opt["--alloc"])
    prop = Prop(1, 1, Loc(3, node), None, 0)
    gran = SZ()
    hip.hipMemGetAllocationGranularity(C.byref(gran), C.byref(prop), 1)
    total = (gib << 30) + gran.value - 1
    total -= total % max(gran.value, 1)
    t0 = time.time()
    left = total
    while left > 0:
        s = min(CHUNK, left)
        h = VP()
        e = hip.hipMemCreate(C.byref(h), s, C.byref(prop), 0)
        if e:
            say("alloc", False, f"hipMemCreate of chunk {len(handles)}/{(total + CHUNK - 1) // CHUNK} on node {node} "
                f"error {e} after {(total - left) >> 30} GiB, {time.time() - t0:.1f} s")
            sys.exit(1)
        handles.append(h)
        sizes.append(s)
        left -= s
    map_all(handles, sizes, "alloc")
    say("alloc", True, f"{total >> 30} GiB in {len(handles)} chunks on node {node}, mapped on {n.value} devices in "
        f"{time.time() - t0:.1f} s")

if "--serve" in opt and handles:
    fds = []
    for i, h in enumerate(handles):
        fd = C.c_int(-1)
        e = hip.hipMemExportToShareableHandle(C.byref(fd), h, 1, 0)
        if e or fd.value < 0:
            say("serve", False, f"hipMemExportToShareableHandle of chunk {i} error {e}")
            sys.exit(1)
        fds.append(fd.value)
    path = opt["--serve"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.unlink(path)
    srv = socket.socket(socket.AF_UNIX)
    srv.bind(path + ".tmp")
    os.chmod(path + ".tmp", 0o777)
    srv.listen(8)
    os.rename(path + ".tmp", path)

    def loop():
        while True:
            conn, _ = srv.accept()
            with conn:
                conn.sendall(json.dumps({"sizes": sizes, "pid": os.getpid(), "buses": buses}).encode().ljust(65536))
                for i in range(0, len(fds), 32):
                    socket.send_fds(conn, [b"\0"], fds[i:i + 32])
                conn.recv(1)  # the client closes after taking the FDs
            say("serve", True, f"served {len(fds)} FDs")

    threading.Thread(target=loop, daemon=True).start()
    say("serve", True, f"{len(fds)} chunk FDs on {path}")

if "--import" in opt:
    path = opt["--import"]
    t0 = time.time()
    while not os.path.exists(path) and time.time() - t0 < 300:
        time.sleep(1)
    s = socket.socket(socket.AF_UNIX)
    try:
        s.connect(path)
        hdr = b""
        while len(hdr) < 65536:
            got = s.recv(65536 - len(hdr))
            if not got:
                raise ConnectionError("server closed during the header")
            hdr += got
        hdr = json.loads(hdr.rstrip(b" ").decode())
        rfds = []
        while len(rfds) < len(hdr["sizes"]):
            _, got, _, _ = socket.recv_fds(s, 1, 32)
            if not got:
                raise ConnectionError(f"server closed after {len(rfds)} FDs")
            rfds += got
        s.close()
    except (OSError, ValueError) as ex:
        say("import", False, f"socket {path}: {ex}")
        sys.exit(1)
    ih = []
    for i, fd in enumerate(rfds):
        h = VP()
        e = hip.hipMemImportFromShareableHandle(C.byref(h), VP(fd), 1)
        if e:
            say("import", False, f"hipMemImportFromShareableHandle of chunk {i} error {e}")
            sys.exit(1)
        ih.append(h)
    map_all(ih, hdr["sizes"], "import")
    say("import", True, f"{sum(hdr['sizes']) >> 30} GiB ({len(rfds)} FDs) from pid {hdr['pid']} (its GPUs "
        f"{','.join(hdr['buses'])}) mapped on {n.value} devices ({','.join(buses)}) in {time.time() - t0:.1f} s")

say("hold", True, f"until {opt['--stop']}")
while not os.path.exists(opt["--stop"]):
    time.sleep(1)

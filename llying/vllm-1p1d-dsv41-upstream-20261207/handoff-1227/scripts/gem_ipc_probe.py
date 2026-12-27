"""GEM-KV IPC across containers, for umbp_gtt_diag.sbatch's preflight (an isolated UMBP server mapping an engine's KV).

  gem_ipc_probe.py export DEV FILE   (engine side: LD_PRELOAD=libhip_gem_alloc.so, MC_DISABLE_HIP=1
                                      MOONCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0, an RDMA NIC for the pin)
      hip_gem_alloc 64 MiB on HIP device DEV, fill with 0x5a, write <bus id 64 B><hipIpcMemHandle 64 B> to FILE, then
      hold until FILE.done exists (300 s at most).
  gem_ipc_probe.py import DEV FILE   (server side: LD_PRELOAD=libhip_gem_alloc.so, the exporter's pid namespace)
      hipIpcOpenMemHandle on HIP device DEV (the index the engine reported), check the bus id and the data, touch FILE.done.
Prints one "<mode> ... RESULT ok|FAIL" line.
"""
import ctypes as C
import os
import sys
import time

mode, dev, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
hip = C.CDLL("libamdhip64.so", mode=C.RTLD_GLOBAL)
pre = C.CDLL(None)  # global scope: LD_PRELOAD'ed libhip_gem_alloc.so's hipIpc* come first


class H(C.Structure):
    _fields_ = [("b", C.c_ubyte * 64)]


def die(msg):
    print(f"{mode}: {msg} RESULT FAIL", flush=True)
    if mode == "import":
        open(path + ".done", "w").close()
    sys.exit(1)


cnt = C.c_int()
hip.hipGetDeviceCount(C.byref(cnt))
if hip.hipSetDevice(dev):
    die(f"hipSetDevice({dev}) failed ({cnt.value} devices)")
b = C.create_string_buffer(64)
hip.hipDeviceGetPCIBusId(b, 64, dev)
bus = b.value.decode().lower()
N = 64 << 20
if mode == "export":
    gem = C.CDLL("/usr/local/lib/libhip_gem_alloc.so")
    gem.hip_gem_alloc.restype = C.c_void_p
    gem.hip_gem_alloc.argtypes = [C.c_ssize_t, C.c_int, C.c_void_p]
    p = gem.hip_gem_alloc(N, dev, None)
    if not p:
        die("hip_gem_alloc failed")
    hip.hipMemset.argtypes = [C.c_void_p, C.c_int, C.c_size_t]
    if hip.hipMemset(p, 0x5A, N) or hip.hipDeviceSynchronize():
        die("hipMemset failed")
    h = H()
    pre.hipIpcGetMemHandle.argtypes = [C.POINTER(H), C.c_void_p]
    rc = pre.hipIpcGetMemHandle(C.byref(h), p)
    if rc:
        die(f"hipIpcGetMemHandle error {rc}")
    with open(path + ".tmp", "wb") as f:
        f.write(bus.encode().ljust(64, b"\0") + bytes(h.b))
    os.rename(path + ".tmp", path)
    print(f"export: pid {os.getpid()} HIP device {dev} of {cnt.value} = {bus}, 64 MiB GEM buffer, handle in {path} "
          "RESULT ok", flush=True)
    t = time.time()
    while not os.path.exists(path + ".done") and time.time() - t < 300:
        time.sleep(1)
else:
    t = time.time()
    while not os.path.exists(path) and time.time() - t < 120:
        time.sleep(1)
    if not os.path.exists(path):
        die("no handle file")
    data = open(path, "rb").read()
    ebus = data[:64].rstrip(b"\0").decode()
    h = H.from_buffer_copy(data[64:128])
    ptr = C.c_void_p()
    pre.hipIpcOpenMemHandle.argtypes = [C.POINTER(C.c_void_p), H, C.c_uint]
    rc = pre.hipIpcOpenMemHandle(C.byref(ptr), h, 1)
    if rc:
        die(f"hipIpcOpenMemHandle error {rc} on HIP device {dev} = {bus} (exporter's GPU {ebus})")
    buf = (C.c_ubyte * 4096)()
    hip.hipMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
    rc = hip.hipMemcpy(buf, ptr, 4096, 2)
    good = rc == 0 and all(x == 0x5A for x in buf)
    open(path + ".done", "w").close()
    print(f"import: HIP device {dev} of {cnt.value} = {bus} (exporter's {ebus}) opened, data "
          f"{'ok' if good else f'WRONG (memcpy rc {rc})'} RESULT {'ok' if good and bus == ebus else 'FAIL'}", flush=True)

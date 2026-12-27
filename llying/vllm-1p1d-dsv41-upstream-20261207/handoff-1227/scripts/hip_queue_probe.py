# hip_queue_probe.py (12-15 01:02): small single-GPU probe of how this image's HIP runtime maps streams to HW queues,
# for the #72394 overlap question. Turns the runtime log on through hipExtSetLoggingParams / hipExtEnableLogging
# (level 5: AQL packets with queue id and pipe, queue acquire / release, shader names), then:
#   1. a vLLM-style compute stream (torch.cuda.Stream()) and 8 more pool streams, one tiny kernel each;
#   2. a high-priority pool stream (priority -1): is it counted under "high" or folded into "normal"?
#   3. a stream from hipExtStreamCreateWithCUMask with all CUs: does it get its own queue?
#   4. logging off, one more kernel: no runtime lines may follow "LOGGING OFF".
# Runtime lines go to stderr; this script's markers go to stderr too, flushed, so the order is kept.
import ctypes
import sys

import torch


def mark(s):
    print("PROBE " + s, file=sys.stderr, flush=True)


torch.cuda.init()
torch.ones(1, device="cuda")
torch.cuda.synchronize()
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

rt = CudaRTLibrary()
lib = rt.lib
lib.hipExtSetLoggingParams.argtypes = [ctypes.c_size_t] * 3
lib.hipExtSetLoggingParams.restype = ctypes.c_int
lib.hipExtEnableLogging.restype = ctypes.c_int
lib.hipExtDisableLogging.restype = ctypes.c_int
mark("torch %s hip %s device %s" % (torch.__version__, torch.version.hip, torch.cuda.get_device_name()))
mark("set params rc %d" % lib.hipExtSetLoggingParams(5, 0, 0x8 | 0x10 | 0x200000))
mark("enable rc %d" % lib.hipExtEnableLogging())

mark("STEP 1: compute stream + 8 pool streams")
streams = []
for i in range(9):
    s = torch.cuda.Stream()
    streams.append(s)
    with torch.cuda.stream(s):
        torch.ones(1024, device="cuda").add_(1)
    mark("stream %d handle 0x%x submitted" % (i, s.cuda_stream))
torch.cuda.synchronize()

mark("STEP 2: high-priority pool stream")
hs = torch.cuda.Stream(priority=-1)
with torch.cuda.stream(hs):
    torch.ones(1024, device="cuda").add_(1)
mark("high stream handle 0x%x priority %d submitted" % (hs.cuda_stream, hs.priority))
torch.cuda.synchronize()

mark("STEP 3: CU-masked stream with all CUs")
n = torch.cuda.get_device_properties(0).multi_processor_count
count = (n + 31) // 32
mask = (ctypes.c_uint32 * count)(*([0xFFFFFFFF] * count))
lib.hipExtStreamCreateWithCUMask.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32,
                                             ctypes.POINTER(ctypes.c_uint32)]
h = ctypes.c_void_p()
rc = lib.hipExtStreamCreateWithCUMask(ctypes.byref(h), count, mask)
cs = torch.cuda.ExternalStream(h.value)
with torch.cuda.stream(cs):
    torch.ones(1024, device="cuda").add_(1)
mark("cumask stream rc %d handle 0x%x (%d CUs) submitted" % (rc, h.value, n))
torch.cuda.synchronize()

mark("STEP 4: re-submit on stream 0 and the CU-masked stream after idle")
for s in (streams[0], cs):
    with torch.cuda.stream(s):
        torch.ones(1024, device="cuda").add_(1)
torch.cuda.synchronize()

mark("disable rc %d" % lib.hipExtDisableLogging())
mark("LOGGING OFF")
with torch.cuda.stream(streams[1]):
    torch.ones(1024, device="cuda").add_(1)
torch.cuda.synchronize()
mark("done")

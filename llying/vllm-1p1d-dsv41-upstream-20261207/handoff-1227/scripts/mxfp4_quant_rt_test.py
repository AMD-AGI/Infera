"""instr/mxfp4_quant_rt.py vs aiter's dynamic_mxfp4_quant: bit-exact outputs, and per-call time over many distinct M."""
import sys, time
sys.path.insert(0, "/instr")
import torch
from aiter.utility.fp4_utils import dynamic_mxfp4_quant as ref
from mxfp4_quant_rt import dynamic_mxfp4_quant as rt
torch.manual_seed(0)
for M in (1, 7, 31, 129, 1000, 5461, 9383, 16384):
    x = (torch.randn(M, 5120, device="cuda") * torch.rand(M, 1, device="cuda") * 4).to(torch.bfloat16)
    q0, s0 = ref(x); q1, s1 = rt(x)
    assert torch.equal(q0.view(torch.uint8), q1.view(torch.uint8)) and torch.equal(s0.view(torch.uint8), s1.view(torch.uint8)), M
print("bit-exact for all M")
for name, f in (("rt", rt), ("aiter", ref)):
    ms = []
    for M in range(10001, 10061):
        x = torch.randn(M, 5120, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize(); t = time.perf_counter(); f(x); torch.cuda.synchronize(); ms.append((time.perf_counter() - t) * 1e3)
    print(f"{name}: 60 distinct M, per call mean {sum(ms)/len(ms):.2f} ms, max {max(ms):.1f} ms, last10 mean {sum(ms[-10:])/10:.2f} ms")

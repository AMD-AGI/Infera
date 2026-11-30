import os, sys
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/scripts")
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
os.environ["WORLD_SIZE"] = "1"
import torch
import p_fp4_passthrough_test as T
from aiter.ops.quant import per_1x32_mx_quant_hip
dev = torch.device("cuda", 0)
gen = torch.Generator(device=dev).manual_seed(7)
moe, *_ = T.build_experts(dev)
M = 2048
x = T.acts(M, gen, dev); ids, w = T.routing(M, gen, dev)
qh, sh = per_1x32_mx_quant_hip(x, quant_dtype=T.FP4, shuffle=False)
print("hip q", qh.shape, qh.dtype, qh.stride(), "s", sh.shape, sh.dtype, sh.stride())
ref = moe(x, None, w, ids)
o1 = moe(qh.view(T.FP4)[:, :T.H//2].contiguous(), sh[:M, :T.H//32].contiguous(), w, ids)
o1b = moe(qh.view(T.FP4), sh, w, ids)
print("hip-prequant sliced == bf16 path:", torch.equal(o1, ref), T.rel(o1, ref), " unsliced:", torch.equal(o1b, ref), T.rel(o1b, ref))
qt, st = T.dynamic_mxfp4_quant(x)
xt = T.mxfp4_to_bf16(qt, st)
oc = moe(xt, None, w, ids)
qr, sr = per_1x32_mx_quant_hip(xt, quant_dtype=T.FP4, shuffle=False)
qr8, qt8 = T.u8(qr)[:, :T.H//2], T.u8(qt)
dif = (qr8 != qt8)
print("A diff bytes", dif.sum().item(), "examples", [(hex(a), hex(b)) for a, b in zip(qr8[dif][:8].tolist(), qt8[dif][:8].tolist())])
op = moe(qt.view(T.FP4), st.view(T.E8M0), w, ids)
o2 = moe(qr.view(T.FP4), sr, w, ids)
print("pass(triton) vs cur:", T.rel(op, oc), " pass(hip requant) vs cur:", torch.equal(o2, oc))
# scale-only swap tests
sr2 = T.u8(sr)[:M, :T.H//32].contiguous()
o3 = moe(qt.view(T.FP4), sr2.view(T.E8M0), w, ids)
o4 = moe(qr.view(T.FP4)[:, :T.H//2].contiguous(), T.u8(st).view(T.E8M0), w, ids)
print("triton codes + hip scales vs cur:", torch.equal(o3, oc), T.rel(o3, oc), " hip codes + triton scales:", torch.equal(o4, oc), T.rel(o4, oc))
st8 = T.u8(st); 
print("scale bytes differ:", (st8 != sr2).sum().item(), "examples", [(a, b) for a, b in zip(st8[st8 != sr2][:8].tolist(), sr2[st8 != sr2][:8].tolist())])

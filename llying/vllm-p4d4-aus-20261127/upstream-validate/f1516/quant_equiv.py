# Does AITER's fused MoE see the same MXFP4 activations whether it quantizes the BF16 input itself or receives
# input pre-quantized with per_1x32 (vllm#71277)? Compares, for each M, the stage-1 activations and sorted scales of
# AITER's BF16 path (fused_dynamic_mxfp4_quant_moe_sort) with the pre-quantized path (per_1x32 quant, then
# mxfp4_moe_sort_fwd), on the image's own AITER. Shapes: GLM-5.2 (hidden 6144, 256 routed experts, topk 8 + 1 fused
# shared expert).
import json
import sys

import torch
import aiter
from aiter import QuantType, dtypes, get_hip_quant
from aiter.fused_moe import fused_dynamic_mxfp4_quant_moe_sort, moe_sorting, mxfp4_moe_sort_fwd

torch.manual_seed(0)
H, E, TOPK = 6144, 257, 9
quant = get_hip_quant(QuantType.per_1x32)
out = []
print("aiter", getattr(aiter, "__version__", "?"), flush=True)


_empty = torch.empty


def _filled_empty(*args, **kwargs):
    # Every buffer the two paths allocate starts with the same bytes, so bytes neither kernel writes (padding of the
    # sorted scale tensor) compare equal and only differences the kernels produce remain.
    t = _empty(*args, **kwargs)
    if t.is_cuda and t.numel():
        t.view(torch.uint8).fill_(0x55) if t.element_size() == 1 else t.view(torch.uint8).view(-1).fill_(0x55)
    return t


torch.empty = _filled_empty


def poison():
    pass


for M in [129, 160, 200, 227, 228, 256, 300, 512, 1024, 2048]:
    for block_m in [32, 64, 128]:
        x = (torch.randn(M, H, device="cuda") * 3).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(E - 1, device="cuda")[: TOPK - 1] for _ in range(M)]).to(torch.int32)
        ids = torch.cat([ids, torch.full((M, 1), E - 1, dtype=torch.int32, device="cuda")], 1)
        w = torch.rand(M, TOPK, device="cuda", dtype=torch.float32)
        sorted_ids, sorted_w, sorted_eids, num_valid, _ = moe_sorting(ids, w, E, H, torch.bfloat16, block_m)
        torch.cuda.synchronize()
        poison()
        a_bf16, s_bf16 = fused_dynamic_mxfp4_quant_moe_sort(
            x, sorted_ids=sorted_ids, num_valid_ids=num_valid, token_num=M, topk=TOPK, block_size=block_m
        )
        torch.cuda.synchronize()
        poison()
        a_pre, s_tok = quant(x, shuffle=False)
        s_pre = mxfp4_moe_sort_fwd(s_tok[:M].contiguous(), sorted_ids=sorted_ids, num_valid_ids=num_valid, token_num=M, cols=H)
        torch.cuda.synchronize()
        a_eq = torch.equal(a_bf16.view(torch.uint8), a_pre.view(torch.uint8))
        a_diff = int((a_bf16.view(torch.uint8) != a_pre.view(torch.uint8)).sum())
        n = min(s_bf16.numel(), s_pre.numel())
        sb, sp = s_bf16.view(torch.uint8).flatten()[:n], s_pre.view(torch.uint8).flatten()[:n]
        r = dict(M=M, block_m=block_m, fused_path=bool(M <= 8 * 256 / TOPK), act_equal=a_eq, act_bytes_diff=a_diff,
                 scale_shapes=[list(s_bf16.shape), list(s_pre.shape)], scale_bytes_diff=int((sb != sp).sum()),
                 # bytes the pre-quantized path wrote (the split path writes every byte the GEMM reads) and that differ
                 scale_written_diff=int(((sb != sp) & (sp != 0x55)).sum()), scale_written=int((sp != 0x55).sum()))
        print(json.dumps(r), flush=True)
        out.append(r)
json.dump(out, open(sys.argv[1], "w"), indent=1)

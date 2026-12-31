"""KF2 checks of kf2-epperm-ep4-r1 (1106 image, one GPU emulating the 4 EP ranks of TP4/EP4).
1. The image's srt/rocm_muse_spark/model.py sha256 equals the overlay base.
2. Overlay helpers with SGLANG_MAINTAINER_KF2_EP_PERM=perm_ep4.json: table loads (60 permutations), the per-expert loader
   mapping (_kf2_physical) and the stacked loader mapping (_kf2_logical_of_local) place the same logical expert in each
   (rank, slot).
3. Per-(token, slot) equality, eager and CUDA-graph replay: for a permuted layer, identity placement (rank r holds
   logical experts r*64..r*64+63, ids logical) vs permuted placement (rank r holds logical inv[r*64 + j], ids =
   perm[ids] via the overlay's index_select) - every (token, slot) row comes from its owner rank with the 1106 compact
   A4 kernel; rows must be bitwise equal.
4. Finalized + summed over ranks (the all-reduce input sum in FP32): max |diff| identity vs permuted (expected
   tolerance-level: which rank sums which slots changes).
"""
import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["SGLANG_MAINTAINER_KF2_EP_PERM"] = os.path.join(HERE, "perm_ep4.json")
import torch  # noqa: E402
import sglang.srt.rocm_muse_spark.model as img_model  # noqa: E402
from sglang.kernels.ops.moe.mxfp4_compact_a4_moe import compact_a4_experts  # noqa: E402
from sglang.srt.rocm_muse_spark.mxfp4_moe import _finalize_per_slot  # noqa: E402

BASE = "4db441d29bbb985805db4a5d67e377c481f8cdb2b8a151e9d7e28493be224ed1"
sha = hashlib.sha256(open(img_model.__file__, "rb").read()).hexdigest()
print("image model.py", img_model.__file__, sha[:16], "== base:", sha == BASE, flush=True)
spec = importlib.util.spec_from_file_location("ov_model", os.path.join(HERE, "model.py"))
ov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ov)
ok = sha == BASE

table = ov._kf2_ep_perm_table()
print("perm layers", len(table), "keys", min(table), "..", max(table), flush=True)
ok &= len(table) == 60 and min(table) == 1 and max(table) == 60
E, NR, LOC = 256, 4, 64
for layer in (1, 23, 43, 60):
    name_stack = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
    for r in range(NR):
        logical = ov._kf2_logical_of_local(name_stack, r * LOC, LOC)
        # per-expert path: expert e goes to physical _kf2_physical(name, e); rank r keeps physical r*64..r*64+63
        per_expert = {}
        for e in range(E):
            ph = ov._kf2_physical(f"model.language_model.layers.{layer}.mlp.experts.{e}.gate_proj.weight", e)
            if r * LOC <= ph < (r + 1) * LOC:
                per_expert[ph - r * LOC] = e
        same = [per_expert[j] for j in range(LOC)] == logical
        ok &= same
    print(f"loader mapping layer {layer}: stacked == per-expert on all ranks: {same}", flush=True)

dev = "cuda"
H, I = 4096, 4096
g = torch.Generator(device="cpu").manual_seed(3)
W13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
W2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
S13 = torch.randint(118, 128, (E, 2 * I, H // 32), dtype=torch.uint8, generator=g)
S2 = torch.randint(118, 128, (E, H, I // 32), dtype=torch.uint8, generator=g)
gamma = (torch.rand(H, generator=g) + 0.5).to(torch.bfloat16).to(dev)
for layer in (23, 43):
    perm = torch.tensor(table[layer], dtype=torch.int32)
    inv = torch.empty_like(perm)
    inv[perm.long()] = torch.arange(E, dtype=torch.int32)
    ident = [tuple(t[r * LOC:(r + 1) * LOC].to(dev) for t in (W13, W2, S13, S2)) for r in range(NR)]
    permd = [tuple(t[inv[r * LOC:(r + 1) * LOC].long()].to(dev) for t in (W13, W2, S13, S2)) for r in range(NR)]
    perm_ids = perm.to(dev)
    for m in (112, 208):
        ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(m)]).to(torch.int32).to(dev)
        scores = torch.rand(m, 8, generator=g).to(dev)
        x = (torch.randn(m, H, generator=g) * 0.5).to(torch.bfloat16).to(dev)

        def run(ids_logical):
            pids = torch.index_select(perm_ids, 0, ids_logical.reshape(-1)).view(ids_logical.shape).to(ids_logical.dtype)
            ya = [compact_a4_experts(x, ids_logical, *ident[r], local_start=r * LOC, shuffled=True) for r in range(NR)]
            yb = [compact_a4_experts(x, pids, *permd[r], local_start=r * LOC, shuffled=True) for r in range(NR)]
            fa = [_finalize_per_slot(ya[r], gamma, scores, ids_logical, r * LOC, LOC, 1e-6, 1.0) for r in range(NR)]
            fb = [_finalize_per_slot(yb[r], gamma, scores, pids, r * LOC, LOC, 1e-6, 1.0) for r in range(NR)]
            return pids, ya, yb, fa, fb

        def check(tag, ids_logical, pids, ya, yb, fa, fb):
            global ok
            flat_l, flat_p = ids_logical.reshape(-1).long(), pids.reshape(-1).long()
            ra = torch.stack([ya[int(flat_l[i]) // LOC][i] for i in range(flat_l.numel())])
            rb = torch.stack([yb[int(flat_p[i]) // LOC][i] for i in range(flat_p.numel())])
            eq = torch.equal(ra.view(torch.int16), rb.view(torch.int16))
            sa = torch.stack([f.float() for f in fa]).sum(0)
            sb = torch.stack([f.float() for f in fb]).sum(0)
            d = (sa - sb).abs().max().item() / max(sa.abs().max().item(), 1e-30)
            ok &= eq
            print(f"{tag} layer {layer} m={m}: per-(token,slot) bitwise {eq}; rank-sum rel max diff {d:.2e}", flush=True)

        check("eager", ids, *run(ids))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = run(ids)
        ids.copy_(torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(m)]).to(torch.int32).to(dev))
        graph.replay()
        torch.cuda.synchronize()
        check("graph", ids, *outs)
    del ident, permd
    torch.cuda.empty_cache()
print("ALL_OK" if ok else "FAIL", flush=True)
json.dump({"ok": bool(ok)}, open(os.path.join(sys.argv[1] if len(sys.argv) > 1 else HERE, "epperm_ep4_check.json"), "w"))

"""CPU check: the reference's key / query-scale decode against the row-group module's own packers."""
import ast
import sys

import torch

sys.path.insert(0, "AKLR")
from aklr.plugins.sglang.layers.dsv4_indexer_source import reference as ref  # noqa: E402

src = open("kernel_src/rowgroup.py").read()
tree = ast.parse(src)
ns = {"torch": torch, "STEP_KEYS": 64, "MFMA_M": 16}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("pack_kv_cache", "pack_q_scales"):
        exec(compile(ast.Module([node], []), "rowgroup", "exec"), ns)

g = torch.Generator().manual_seed(0)
pages64 = 3
n = pages64 * 64
kv_fp4 = torch.randint(0, 256, (n, 64), generator=g, dtype=torch.uint8)
kv_e8m0 = torch.randint(120, 135, (n, 4), generator=g, dtype=torch.uint8)
kv, ks = ns["pack_kv_cache"](kv_fp4, kv_e8m0, page_size=8)
pool = kv.reshape(pages64, 4096)
scales = ks.reshape(pages64, 256)
direct = ref._e2m1(kv_fp4).view(n, 4, 32) * ref._exp2(kv_e8m0)[..., None]
decoded = ref._keys(pool, scales, torch.arange(pages64))
print("keys equal:", torch.equal(decoded, direct.view(n, 128)))

rows, heads = 5, 32
q_e8m0 = torch.randint(120, 135, (rows, heads, 4), generator=g, dtype=torch.uint8)
packed = ns["pack_q_scales"](q_e8m0.view(rows, 1, heads, 4))  # [rows, 1, 1, 4, 16, 4]
q_fp4 = torch.randint(0, 256, (rows, heads, 64), generator=g, dtype=torch.uint8)
q = ref._queries(q_fp4, packed.reshape(rows, 1, 4, 16, 4))
want = ref._e2m1(q_fp4).view(rows, heads, 4, 32) * ref._exp2(q_e8m0)[..., None]
print("queries equal:", torch.equal(q, want.view(rows, heads, 128)))
# sglang's writer: chunk c of head h at [t, 0, c, h % 16, h // 16]
sg = torch.zeros(rows, 1, 4, 16, 4, dtype=torch.uint8)
for h in range(heads):
    sg[:, 0, :, h % 16, h // 16] = q_e8m0[:, h, :]
print("sglang q_scale layout equals pack_q_scales:", torch.equal(sg, packed.reshape(rows, 1, 4, 16, 4)))

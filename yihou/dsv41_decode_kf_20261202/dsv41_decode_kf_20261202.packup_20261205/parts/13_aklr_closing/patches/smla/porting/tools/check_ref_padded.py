"""CPU: the Reference gives the same output on a page-padded pool (Deepseekv4KvPages.encode, pages 256 / 128) as
on the dense pool with the same bytes."""
import torch

from aklr.core.contract.semantics import Deepseekv4KvPages
from aklr.plugins.sglang.layers.sparse_mla.reference import Dsv4SparseDecodeReference

g = torch.Generator().manual_seed(0)
def dense(pages, ps):
    t = torch.randint(0, 256, (pages, ps, 1, 584), dtype=torch.uint8, generator=g)
    flat = t.view(pages, -1)
    payload = flat[:, : ps * 576].view(pages, ps, 576)
    payload[..., :448] &= 0x77  # finite fp8 codes
    payload[..., 448:].view(torch.bfloat16).copy_(torch.randn(pages, ps, 64, generator=g))
    flat[:, ps * 576:] = torch.randint(120, 130, flat[:, ps * 576:].shape, dtype=torch.uint8, generator=g)
    return t
kv, ex = dense(3, 256), dense(5, 128)
pkv, pex = Deepseekv4KvPages().encode(kv), Deepseekv4KvPages().encode(ex)
print(pkv.stride(), pex.stride())
assert pkv.stride() == (149760, 584, 584, 1) and pex.stride() == (74880, 584, 584, 1)
n = 6
args = dict(q=torch.randn(n, 64, 512, generator=g).bfloat16(),
            indices=torch.randint(-1, 3 * 256, (n, 128), generator=g, dtype=torch.int32),
            extra_indices=torch.randint(-1, 5 * 128, (n, 512), generator=g, dtype=torch.int32),
            attn_sink=torch.randn(64, generator=g), sm_scale=512**-0.5)
r = Dsv4SparseDecodeReference()
a = r.reference(kv_cache=kv, extra_kv_cache=ex, **args)["output"]
b = r.reference(kv_cache=pkv, extra_kv_cache=pex, **args)["output"]
print("finite", a.float().isfinite().all().item(), "max|diff|", (a.float() - b.float()).abs().max().item())
assert torch.equal(a, b)
print("PASS")

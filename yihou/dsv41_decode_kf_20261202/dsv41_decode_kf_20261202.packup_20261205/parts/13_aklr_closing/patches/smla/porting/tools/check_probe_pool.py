"""CPU check: a call shaped and strided exactly as the GPU probe of D (sglang 0.5.23, TP4 DPA4) saw it goes
through dsv4_decode_route's op guard and keys to a committed dsv4_sparse_decode schema Point."""
import sys

import torch

from aklr.core.contract.fastkey import FastKeyFnGenerator
from aklr.core.contract.fastkey._codec import FastKeyCodec
from aklr.core.contract.registry import ContractRegistry
from aklr.plugins.sglang.layers.sparse_mla import api, dsv4_decode_route as route
from aklr.plugins.sglang.layers.sparse_mla.contract import DSV4_SPARSE_DECODE

ALIGN, SLOT = 576, 584


def pool(pages, page_size):
    pitch = -(-page_size * SLOT // ALIGN) * ALIGN
    raw = torch.empty(pages, pitch, dtype=torch.uint8)  # untouched: no RSS
    return raw[:, : page_size * SLOT].view(pages, page_size, 1, SLOT).view(torch.float8_e4m3fn)


k_cache = pool(1165, 256)
extra = pool(349693, 128)
assert tuple(k_cache.shape) == (1165, 256, 1, 584) and k_cache.stride() == (149760, 584, 584, 1), k_cache.stride()
assert tuple(extra.shape) == (349693, 128, 1, 584) and extra.stride() == (74880, 584, 584, 1), extra.stride()
assert k_cache.dtype == extra.dtype == torch.float8_e4m3fn

codec = FastKeyCodec.from_contract(DSV4_SPARSE_DECODE)
fast_key = FastKeyFnGenerator(codec, torch.device("cpu")).generate()
schemas, errors = ContractRegistry.default().read_schemas("aklr.plugins.sglang.layers.sparse_mla")
assert not errors, errors
served = {}
for path, schema in schemas:
    if schema.contract_id != DSV4_SPARSE_DECODE.contract_id:
        continue
    for w in schema.workloads:
        served[codec.match_key(codec.to_fast_key(schema.point(w.axes)))] = (schema.name, w.axes["n_tokens"])
print(f"{len(served)} served keys from {sorted({v[0] for v in served.values()})}")

calls = []
api.dsv4_sparse_decode = lambda **call: calls.append(call) or torch.empty(0)
route.__dict__["dsv4_sparse_decode"] = api.dsv4_sparse_decode  # route imports it at call time from api

ok = True
for n in (6, 12, 120, 168, 240, 1008):
    for inv in (True, False):
        q = torch.zeros(n, 1, 64, 512, dtype=torch.bfloat16)
        idx = torch.zeros(n, 1, 128, dtype=torch.int32)
        eidx = torch.zeros(n, 1, 512, dtype=torch.int32)
        sink = torch.zeros(64, dtype=torch.float32)
        rope = (torch.zeros(65536, 64, dtype=torch.float32), torch.zeros(n, dtype=torch.int64)) if inv else None
        calls.clear()
        out = route._sparse_decode_op(q, k_cache, idx, sink, 512**-0.5, extra, eidx, rope)
        if not calls:
            print(f"n={n} inv_rope={inv}: guard missed -> {out}")
            ok = False
            continue
        call = dict(calls[0])
        call.setdefault("freqs", None)
        call.setdefault("positions", None)
        call.setdefault("output", None)
        key = fast_key(call)
        hit = served.get(codec.match_key(key)) if key is not None else None
        expect = n <= 240
        print(f"n={n} inv_rope={inv}: kv {call['kv_cache'].dtype} stride {call['kv_cache'].stride()} "
              f"extra stride {call['extra_kv_cache'].stride()} key={'none' if key is None else 'ok'} -> {hit}")
        if key is None or (hit is not None) != expect or (hit and ("inv_rope" in hit[0]) != inv):
            ok = False
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

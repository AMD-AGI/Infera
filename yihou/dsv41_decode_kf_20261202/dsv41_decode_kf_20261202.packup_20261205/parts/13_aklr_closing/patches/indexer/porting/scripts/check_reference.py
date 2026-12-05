"""CPU check: the reference at a small Point against a per-key loop, and its check on itself and on
perturbed outputs."""
import sys

import torch

sys.path.insert(0, "AKLR")
from aklr.plugins.sglang.layers.dsv4_indexer_source import reference as ref  # noqa: E402

g = torch.Generator().manual_seed(1)
R, seqs, H, cols, n_pages, topk, kb = 6, 3, 16, 260, 300, 16, 4
rows = R * seqs
call = dict(
    q_fp4=torch.randint(0, 256, (rows, H, 64), generator=g, dtype=torch.uint8),
    q_scale=torch.randint(120, 135, (rows, 1, 4, 16, 4), generator=g, dtype=torch.uint8),
    weights=torch.randn(rows, H, generator=g).bfloat16(),
    k_payload=torch.randint(0, 256, (n_pages, 4096), generator=g, dtype=torch.uint8),
    k_scale=torch.randint(120, 135, (n_pages, 256), generator=g, dtype=torch.uint8),
    page_table=torch.stack([torch.randperm(n_pages, generator=g)[:cols] for _ in range(rows)]).int(),
    seq_lens=torch.tensor([40, 7, 9, 3000, 3, 200, 1, 1, 1, 1, 1, 13, 5, 5, 5, 5, 5, 5000], dtype=torch.int32),
    rows_per_seq=R,
    page_indices=torch.empty(rows, topk, dtype=torch.int32),
    raw_indices=torch.empty(rows, topk, dtype=torch.int32),
    candidate_ids=torch.empty(rows, kb, dtype=torch.int32),
    candidate_lens=torch.empty(rows, dtype=torch.int32),
)
r = ref.Dsv4IndexerSourceVerifyReference()
exp = r.reference(**call)
print("row lens:", exp["row_lens"].tolist())
# per-key loop for row 5 (seq 0 last) and row 17
q = ref._queries(call["q_fp4"], call["q_scale"])
for row in (5, 17, 12):
    first = (row // R) * R
    L = int(exp["row_lens"][row])
    worst = 0.0
    for t in list(range(0, L, max(1, L // 37))) + [L - 1]:
        page = int(call["page_table"][first, t // 64])
        k = ref._keys(call["k_payload"], call["k_scale"], torch.tensor([page]))[t % 64]
        v = sum(float(call["weights"][row, h].float()) * max(0.0, float((q[row, h].double() * k.double()).sum()))
                for h in range(H))
        worst = max(worst, abs(v - float(exp["logits"][row, t])) / (abs(v) + 1e-30))
    print(f"row {row} len {L}: worst rel diff vs float64 loop {worst:.2e}")
outs = {k: exp[k] for k in ("page_indices", "raw_indices", "candidate_ids", "candidate_lens")}
print("self check:", r.check(outs, exp, None))
# reorder a row: still passes
o2 = dict(outs); o2["raw_indices"] = outs["raw_indices"].clone()
v = o2["raw_indices"][5]; n = int((v >= 0).sum()); o2["raw_indices"][5, :n] = v[:n].flip(0)
o2["page_indices"] = outs["page_indices"].clone(); p = o2["page_indices"][5]; o2["page_indices"][5, :n] = p[:n].flip(0)
print("reordered:", r.check(o2, exp, None))
# swap a selected key of a full row for the worst key: fails
o3 = dict(outs); o3["raw_indices"] = outs["raw_indices"].clone()
row = 17; L = int(exp["row_lens"][row]); worst_key = int(exp["logits"][row, :L].argmin())
o3["raw_indices"][row, 0] = worst_key
print("wrong key:", r.check(o3, exp, None))
o4 = dict(outs); o4["candidate_ids"] = outs["candidate_ids"].clone()
newest = (L + 7) // 8 - 1; o4["candidate_ids"][row] = torch.where(o4["candidate_ids"][row] == newest, 0, o4["candidate_ids"][row])
print("newest dropped:", r.check(o4, exp, None))
print("cand lens:", exp["candidate_lens"].tolist())

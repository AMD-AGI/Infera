# Pointer: kernel sources of the MoE campaign
| artifact | shipped as | identity |
|---|---|---|
| pristine kernel (production entry, reduced; KF campaign base commit a88280ad) | [`../task/moe_mxfp4_kernel.py`](../task/moe_mxfp4_kernel.py), the campaign's `KERNEL_FILE`, verbatim (100 lines) | sha256 4f61d5d9..., 5,169 B |
| the four workset routing blobs `data/moe_mxfp4_routed_topk9_e257_h6144_i512_bs{8,10,12,14}_verify.safetensors` (`topk_ids`, `topk_weights`; `driver.py` loads them in every mode) | not shipped; handoff:workset-glm52-decode `items/codes/gen_workset.py` with its default arguments (`--seed 20261015`) writes byte-identical copies to `<out>/blob/workloads/moe/moe_mxfp4_routed_topk9_e257_h6144_i512/` (checked 2026-12-30) | sha256 59bcf4c5... (bs8, 13,976 B), c18d3550... (bs10, 17,432 B), f08a38ff... (bs12, 20,896 B), fbebfc59... (bs14, 24,352 B) |
| best kernel, iter 14 (campaign commit 9cd51e60, 1.104899x; the overlay's `kf_moe.py` in the serving-image A/B and the e2e) | not shipped; its design notes: [`iter14_excerpts.md`](iter14_excerpts.md). items/command step 6 and the e2e overlay are reading only | sha256 8df42081..., 66,476 B, 1,227 lines |
| other inputs of the campaign | task files: [`../task/`](../task/); `graph_harness.py`: handoff:kf-campaign-indexer `items/code/task/` | |
| not shipped | kept iterations 2, 6 and 8 (bfe29fde, ef07a75c, 5536f6c9); per-iteration KF records (forge.patch, benchmark.json, publication.json, validation.txt); rejected iterations 17 and 18 (correct, not faster) | campaign ed2b3055ef40443b81e64d144e1cf0fc |

What the shipped pristine kernel is enough for: on its own, reading the production call it reduces and its
`prepare_weights` step; `driver.py` cannot run without the routing blobs (correctness, `--bench-mode` and
`--profile-run` all load them). With the regenerated blobs, the task files above are every task-directory input of
items/command steps 2 and 3 (pristine validation, campaign start), with `driver.py` desensitized in its cache path
only; this was not rerun during publication.

Provenance: both kernels are derived from Infera 7b1c28bf8, an unmerged kernel-catalog commit; the payload manifest
records their source paths and digests. GitHub code search (2026-12-30) for `glm52_moe_sort_fill`, `_g1_body_preq`
and `GLM52_MOE_G1` finds no match outside this Wiki.

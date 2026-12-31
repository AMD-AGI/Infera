# u16 engine image and arm configuration

The u16 runs used `infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1`: the
[shared DeepSeek-V4.1 vLLM image recipe](../../../../dsv41-original-pd-queue-sweep/content/items/code/README.md) on a
vLLM-main base instead of the 9c1d45c2 nightly, with the u16 overlay mounted over it. Derived from Infera 3e836a927fe5
and, for the arm and the overlay, 0462ce11e5.

| File | What it is | Enough for |
| --- | --- | --- |
| [Dockerfile.vllm-main.dsv41](Dockerfile.vllm-main.dsv41) | vLLM base: ROCm nightly c0e35334 with its vLLM replaced by vLLM 899943466 plus the PR commits of the list below | rebuild of the vLLM base |
| [vllm-prs.txt](vllm-prs.txt) | the public vLLM PR commits cherry-picked onto 899943466 | the source list, with the fork-branch line replaced by #72394's commit e2af0ab6, whose diff equals the fork branch's two commits (compared through the GitHub API), and the #69230 line by the diff below |
| [vllm-pr69230-net.diff](vllm-pr69230-net.diff) | #69230's merge of main 2425179f8f as its net change against the main it merged: the GitHub compare 25a9c567e1...2425179f8f, verbatim (4 files, +138/-8). The source cherry-picked the merge (`-m 2`); since 2026-12-30 it is no longer on #69230's head | the four files the source build got: on vLLM 899943466's files the diff gives the three-way merge result (checked); no other listed commit touches them |
| [u16-infera.diff](u16-infera.diff) | Infera delta over the shared recipe: no transparent huge pages for the vLLM processes (`INFERA_VLLM_THP_DISABLE=1`), router accept backlog 4096 | the u16 image's Infera source |
| [build_image_u16.sh](build_image_u16.sh) | assembles the shared context, adds the files above, builds the base and the image with the recorded pins | a functional rebuild, not run for the Wiki |
| [u16-arm-config.sh](u16-arm-config.sh) | the u16 arm resolved from its three-file chain | the exact args, environment and mount targets of the u16 legs; sourcing it gives the same values as the source chain (checked) |
| [build_overlay_u16.sh](build_overlay_u16.sh) | writes the overlay the arm mounts, in a container of the image: the steps below, then a check of the twelve files' digests | an exact rebuild of the mounted files (the steps checked, the script not run for the Wiki) |

Pull the ROCm nightly base by the digest in the Dockerfile: on 2026-12-30 the digest still resolved on Docker Hub, while
the nightly tag no longer exists.

## The u16 overlay

The arm mounts ten vLLM files over the image's vLLM: the image's PR stack plus three source commits, applied in this
order.

1. [u16-overlay-vllm-fused-q-rope.diff](u16-overlay-vllm-fused-q-rope.diff), the fused Q RoPE (4 files, +76/-6). Its
   source commit 3a1ed17873 is not in vllm-project/vllm.
2. The FP8 combine follow-up: the `fp8_combine.py` and `pynccl.py` of vllm-project/vllm
   `6e4f92e5717dd71a2fa8cdbf17f361145023d7c6` (#72385), registered in [SOURCE.json](../../../SOURCE.json) and not
   shipped.
3. [u16-overlay-vllm-decode-moe-combine-overlap.diff](u16-overlay-vllm-decode-moe-combine-overlap.diff), the decode MoE
   combine overlap (7 files, +564/-26): the source's port of vLLM #74895's commit bb36068041 to the image. Its added and
   removed lines equal bb36068041's, except a moved comment block in `_aiter_ops.py` and one docstring line of
   `fp8_combine.py`, which keep the image's text. The port's unit test differs in its weight-preparation fixture and is
   not shipped.

The two aiter files of the fused Q RoPE are aiter v0.1.30.post2's `sparse_mla.py` with
[u16-overlay-aiter-sparse-mla.diff](u16-overlay-aiter-sparse-mla.diff) (ROCm/aiter #7997 rebased onto v0.1.30.post2,
+121/-2) and `sparse_mla_fp8.py` of ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (#7997 head), registered and
not shipped.

Checked on 2026-12-30: the vLLM PR commits of the list, replayed from the GitHub API onto 899943466's files, give the
source overlay's ten image files byte for byte. On these, step 1, the two files of step 2 and step 3 give the ten
mounted files, and the aiter steps give the two mounted aiter files. The source's own copies of the follow-up's two
files equal 6e4f92e571's.

Not shipped, and needed for an exact rerun (declared with source digests in [result.json](../../result.json)): the decode
routed-MoE table a4map4096to2048s (its replaced rows:
[decode-fmoe-a4map4096to2048s-rows.csv](../../../../dsv41-k39-f05-serving/content/items/code/decode-fmoe-a4map4096to2048s-rows.csv))
and the deployment kit that sources the arm.

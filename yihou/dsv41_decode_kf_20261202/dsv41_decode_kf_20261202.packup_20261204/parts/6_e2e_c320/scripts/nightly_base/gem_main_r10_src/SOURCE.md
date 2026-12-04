# Source of the GEM allocator dir `$N/ws/gem_main_r10` (F5)

NFS dir (binary + overlay; NFS is the only copy of the built .so):
`/shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/gem_main_r10/` = `libhip_gem_alloc.so` + `overlay/new/{conn.py,utils.py}` + README.md
(README copied as `../gem_main_r10_README.md`).

Hashes (sha256, read 2026-12-04 on the crusoe login node, read-only):
| file | NFS sha256 | source in this dir | source sha256 |
|---|---|---|---|
| libhip_gem_alloc.so (27,632 B) | 6caaba890050ebe222a5ba3bfd8242960fe0dcf3127d10fc726a4b523ec1ef03 | hip_gem_alloc/hip_gem_alloc.c (build: hip_gem_alloc/BUILD_CMD.txt) | .c = 2c8bafadec0105b4d1c4688fbd51746e5bb811211b8d7346f1c3f38f5fb3f7be (rebuild not byte-compared) |
| overlay/new/conn.py | 47f20a1dcf1be374136e4381fece0ffd5ba4c29e321cf9ce86bacc24042fb8ef | mooncake_merged/conn.py | identical |
| overlay/new/utils.py | e971c76ec5edce7ecdaa948b86cb4d5a88c92ee5f012172c76ee824e754d8da1 | mooncake_merged/utils.py | identical |

Copied from the 12-01 packup (absolute, external):
- `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261201/patches/hip_gem_alloc/`
  (same .c also at `.../overlays_nightly/g2_gem_main_ws/hip_gem_alloc.c`, same sha256)
- `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261201/overlays_nightly/g2_gem_main/merged/{conn.py,utils.py}`
  and its README.md (3-way merge description; base/main/ours inputs stay in the 12-01 packup).
Rebuild path: compile the .c inside the image with BUILD_CMD.txt; place the .so and `overlay/new/` as in the NFS layout.

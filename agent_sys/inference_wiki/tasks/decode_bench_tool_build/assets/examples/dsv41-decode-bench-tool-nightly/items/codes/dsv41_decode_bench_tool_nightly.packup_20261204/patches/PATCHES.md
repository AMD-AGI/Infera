# patches (part 1 measure)

| file | what | why | how applied | context |
|---|---|---|---|---|
| `tool3_port_5d521f0d2a.diff` | `diff -ruN` original `maintainer/inproc_bench_20261125/sglang_inproc/tool3_spec_step` (infera 02a3ff5f8) -> `measure/tool3_nt` | tool3 targeted sglang 6be0d75ae (v0.5.23 11-11 image); engine construction, CLI and SWA allocator changed in 5d521f0d2a | already applied in `scripts/tool3_nt`; to re-create: `cp -a` original, then inside the copy `patch -p3 < tool3_port_5d521f0d2a.diff` (headers are relative to `maintainer/`; use -p3 for tool2, -p2 for common) | PORTING.md items 1-7, 11-13, 15-17; each change marked `5d521f0d2a` in code |
| `tool2_port_5d521f0d2a.diff` | same for `tool2_perop` -> `measure/tool2_nt` | same | already applied in `scripts/tool2_nt` | PORTING items 1-6, 16, 18 |
| `common_port.diff` | `common/lib.sh`: no AITER_JIT_DIR override | `/cache/aiter_jit` forced a full aiter JIT rebuild; serving uses the image's prebuilt modules | applied in `scripts/common` | PORTING 14 |
| `engram_gtt_overlay/engram.py` | Engram GTT overlay e2 rebased on 5d521f0d2a | stability fix used by every engine of the baseline stack (go_cluster_a_nightly E2=1) | bind-mounted ro over `/sgl-workspace/sglang/python/sglang/srt/layers/engram.py` (EXTRA_MOUNTS / PD_VOLS) | sha256 d0eb927674b9f4e49431cc443ebe171f0bfb060d77385152ccc1424591a9e8c3; also in the SGLang-PD packup overlays_nightly/ |
| calib `.pth` hook | `scripts/calibprof/hook_pth/` | SGLang 1.0 ranks lose docker -e env (notes 7) | mounted into `/opt/venv/lib/python3.12/site-packages/zz_calib_boot.pth` + `/calib/hook_pth` | v200c2 |
Diffs include the item-12 test change and the ${OWNER_TAG}-dsv41-* container-name guard (item 13).

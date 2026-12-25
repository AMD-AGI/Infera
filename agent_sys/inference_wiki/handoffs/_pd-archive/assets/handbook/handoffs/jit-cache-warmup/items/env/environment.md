# Environment (placeholder form)

| Item | Value |
|---|---|
| Hardware | 8 x AMD MI355X per node; observations from many nodes of the same class (<node-A>, <node-B>, ...), same-node P4D4 (prefill GPUs 0-3, decode GPUs 4-7 on one node), cross-node P4D4 (<prefill-node> -> <decode-node>), P8D8 |
| Image | `${IMAGE}` = SGLang v0.5.19-based ROCm image (sglang 0.5.19.dev20260917+ga9fb1c3238) in 2026-09; SGLang v0.5.21-based image (sglang 0.5.21.dev20261008+g11b1fb21de, Mooncake PR #4340) from 2026-10-09; a v0.5.22-dev read-only overlay for the DCP kit (2026-10-21). Images were distributed as a tar and `docker load`ed per node |
| JIT components | aiter JIT (`AITER_JIT_DIR`, modules built as `.so` under `<dir>/build`, file-baton lock `build/lock_module_<name>`), Triton JIT (`.hsaco`; default `TRITON_CACHE_DIR` unset -> `/root/.cache/sglang/triton` inside the container), flydsl GEMM compile |
| Model | GLM-5.2-MXFP4 at `${MODEL_DIR}` on shared NFS (read-only mount); also a synthetic 8-routed-expert GLM-5.2 (expert8 study) |
| Decode | EAGLE MTP (5/1/6 then 3/1/4), CUDA graphs on (max bs 96-256 depending on round) |
| Writable roots | `${NODE_RW}` = node-local disk in some rounds, the shared NFS workspace in others (some nodes mount the shared NFS read-only); caches at `${NODE_RW}/cache/<node-key>/{aiter/<role>/<image-id>, triton/<role>, hf/<role>, xdg/<role>}`; `TMPDIR` on container tmpfs `${NODE_RW}/tmp/<node-key>/<role>` (8 GB) |
| Harness | default PD bench harness (`engine.sh`, `READY_TIMEOUT=3600`, PD bootstrap/waiting timeout 1,800 s) plus our wrappers (per-node `EXPECTED_IMAGE_ID`, per-role cache roots, `warmup_pyspy` watcher, run guard) |
| Tools | py-spy (inside the container), rocgdb, `AMD_LOG_LEVEL=4` (HIP log), `docker exec ... ps` |
| Dates | 2026-09-18 .. 2026-10-24 (UTC) |

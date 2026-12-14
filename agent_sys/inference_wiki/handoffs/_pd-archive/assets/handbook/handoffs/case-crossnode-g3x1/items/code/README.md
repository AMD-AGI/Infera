# Patches carried by the g3x1 end point (both opened upstream 2026-10-21)

| file | what | why | how it was applied |
|---|---|---|---|
| `0001-pr45483-idlefix.patch` (sglang PR #45483, closed as duplicate of #45156) | `EagerRunner._execute_idle` also calls `init_forward_metadata` on the active forward-context attention backend when it differs from `model_runner.attn_backend`; + CPU unit test | EAGLE v2 idle draft steps (DP padding) ran under the per-step decode backend, which kept a previous batch's metadata; the DSA indexer's k-only top-k then read past a 2048-wide row -> decode "Memory access fault" 23-100 min into load with `index_share_for_mtp_iteration=true` | image-version copy of `eager_runner.py` bind-mounted read-only over the image file on both legs; the patch here is the port to upstream main (93088901) |
| `0002-pr45484-offloader-is-shuffled.patch` (sglang PR #45484) | `_CpuParamOffloader.create_device_tensor` copies the `is_shuffled` attribute to the device tensor; + CPU unit test | `.to("cuda")` returns a fresh tensor without Python attributes, so offloaded MoE layers lose the preshuffled-weight tag that aiter fused_moe / mxfp4 paths read | patched `offloader.py` bind-mounted read-only on the prefill leg only (OffloaderV2 is prefill-only here) |

Applies to a new model when: (0001) DP-attention + EAGLE v2 + any layer that reads the forward-context attention backend
during idle batches (sparse-attention indexers in particular); (0002) OffloaderV2 with CPU offload of weights whose
kernels select a layout by a tensor attribute. Check upstream main first; both may be merged or superseded.

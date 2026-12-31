# Engine image `infera-vllm:v0340-0c5e5e89`: rebuild recipe

The GLM-5.2 vLLM v0.34 Handoffs name this image in their launchers, `engine-config.env` records and AgentX results. It
was built at an Infera development commit (0c5e5e89) that is not on main. The files here rebuild it from Infera main,
the v0.3.4 release and files the Wiki already ships. That is enough for a functional rebuild of the image. It does not
rebuild the runtime of the recorded arms, which mounted an unidentified Infera tree and rebuilt binaries over the image
(last section).

## Inputs

| Image input | Rebuild source | Identity with the original input |
| --- | --- | --- |
| Dockerfile | [Dockerfile.vllm-v0340](Dockerfile.vllm-v0340) | Changed: the sources of three COPY lines, four header lines and the site name |
| vLLM base | `vllm/vllm-openai-rocm:v0.34.0@sha256:3cb773d2...` (full digest in the Dockerfile) | As the original pins it; the public Docker Hub tag `v0.34.0` resolved to this digest on 2026-12-30 |
| Mooncake patches | Infera v0.3.4 `deploy/docker/patches/mooncake_v0314/` (three files) | Same Git blobs; main 62b540553 has the same |
| Mooncake build script | Infera v0.3.4 `deploy/docker/scripts/build_mooncake_vllm.sh` | Same from `set -euo pipefail` on; header comments and file mode differ |
| GEM KV allocator | [003-hip_gem_alloc.c](../../../../glm52-gem-pointer-rail-identity/content/items/artifacts/003-hip_gem_alloc.c) | Its SOURCE.json `source_sha256` (4d61f1dd...) is the image's file; one comment line (184) is aliased |
| `infera/`, `rust/`, `pyproject.toml`, `README.md` | Infera main a6a0ba275 (merge of #240, contained in v0.3.4) | Same trees, except that a6a0ba275 lacks `infera/engine/vllm/gem_mooncake.py` |
| `infera/engine/vllm/gem_mooncake.py` | Infera v0.3.4 | Same code; the module docstring and one line wrap differ |

Two of the three Mooncake patches come from public upstream PRs, both merged later
([kvcache-ai/Mooncake#4540](https://github.com/kvcache-ai/Mooncake/pull/4540) on 2026-11-19,
[#4541](https://github.com/kvcache-ai/Mooncake/pull/4541) on 2026-11-26). `mooncake-pr4541-ib-timeout.diff` adds
and removes the same lines as #4541, rebased onto v0.3.14; `mooncake-pr4540-dest-nic.diff` has the lines of #4540
except the PR's tests and one three-line comment. `mooncake-zz-v0314-gpu-prefix-include.diff` adds the include that
#4540 needs on v0.3.14.

## Build

Run in a new workspace. `HANDOFF_DIR` is this Handoff's directory.

```bash
git clone https://github.com/AMD-AGI/Infera.git infera-v0340 && cd infera-v0340
git checkout --detach a6a0ba275f0c0e3c6103d2bdcd9ccf80dd0f6ae5
git checkout v0.3.4 -- deploy/docker/patches/mooncake_v0314 deploy/docker/scripts/build_mooncake_vllm.sh \
    infera/engine/vllm/gem_mooncake.py
mkdir wiki-inputs
cp "$HANDOFF_DIR/content/items/code/Dockerfile.vllm-v0340" wiki-inputs/
cp "$HANDOFF_DIR/../glm52-gem-pointer-rail-identity/content/items/artifacts/003-hip_gem_alloc.c" wiki-inputs/hip_gem_alloc.c
docker build -f wiki-inputs/Dockerfile.vllm-v0340 -t infera-vllm:v0340-rebuild .
```

Give the result a new tag: the recorded tag names the original build. The Dockerfile checks the rebuilt Mooncake
`engine.so` symbols, the `infera` import and `infera-router --help` during the build. This recipe was not built for
the Wiki; the identities above are file comparisons.

## What ran on top of the image

- Infera tree. Line 1 of each retained `engine-config.env` that names this image (46 files) sets `INFERA_SRC`, and
  `pd1_up.sh` mounts that tree over `/opt/infera/infera` in the prefill, decode and router containers (lines 26-27,
  80, 84 and 101 of [004-pd1_up.sh](../../../../glm-vllm-router-nofile-limit/content/items/artifacts/004-pd1_up.sh)).
  No commit of it is recorded. The image's tree has none of the switches those records set
  (`INFERA_VLLM_MOONCAKE_SERIAL`, `INFERA_VLLM_DP_ENGINE_LB`, `INFERA_LOG_PREFILL_USAGE`), and neither has Infera
  v0.3.4, whose Rust router posts serial vLLM Mooncake legs with `--vllm-mooncake-serial`.
- Router binary. `pd1_up.sh` mounts `ROUTER_MOUNT_EXTRA` into the router container (lines 94-97 and 101 of the same
  file). s10 used it to put a rebuilt Rust router over `/usr/local/bin/infera-router`
  ([012-README.md](../../../../glm-vllm-router-tokenization-rca/content/items/artifacts/012-README.md), line 36), J3
  ran `bin/infera-router-vllmserial-u24`
  ([005-pr-checks.txt](../../../../glm-vllm-exact-size-host-pinning/content/items/artifacts/005-pr-checks.txt),
  line 3), and `p4d4_run.sh`, the run template of the scored a-series arms (derived from Infera 2c533079), mounts
  `bin/infera-router-vllmserial` or its `-usage` build. None of these binaries is shipped.
- GEM allocator. From b1 on, prefill GEM arms mounted a VMM-import build over `/opt/infera-gem/libhip_gem_alloc.so`
  ([018-b1_p4d4.sh](../artifacts/018-b1_p4d4.sh), lines 2, 13 and 22; the a-series run template does the same when
  `P_GEM=1`). b1 records the source change as
  [005-hip_gem_alloc-vmm-import.diff](../artifacts/005-hip_gem_alloc-vmm-import.diff); applied to the image's file it
  gives the VMM-import allocator. Infera v0.3.4 `deploy/docker/gem/hip_gem_alloc.c` has the same code with other
  header comments, and its `HIP_GEM_IMPORT=external` selects the image's import. Both launchers keep the image's
  allocator in the decode.
- vLLM modules. Launchers mount overlay files over vLLM modules; each Handoff documents its own.

Derived from Infera 0c5e5e89 (`contributor/vllm-image-v0340-20261117/`). Original Infera source, Copyright © 2026
Advanced Micro Devices, Inc.; MIT terms are retained in the Wiki NOTICE.

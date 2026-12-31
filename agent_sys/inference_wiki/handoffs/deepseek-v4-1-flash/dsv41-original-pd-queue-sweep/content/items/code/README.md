# DeepSeek-V4.1 vLLM engine image recipe

Rebuilds the engine image of the DeepSeek-V4.1 Flash vLLM 1P1D serving runs, recorded as
`infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2`. The tags `infera-vllm-dsv41:993d105d4a87-nightly-9c1d45c2` and
`infera-vllm-dsv41:c33de6336e4b-nightly-9c1d45c2` name the same content: their Infera `deploy/docker`, `infera` and
`rust` trees are identical. Derived from Infera 054985cc1e03 (`deploy/docker/Dockerfile.vllm.dsv41` and the kit's
`build_image.sh`). The [u16 image](../../../../dsv41-vllm-u16-recipe/content/items/code/README.md) builds on this recipe.

Enough for a functional rebuild: the same public base, the same vLLM file change, allocator and Infera runtime source as
the recorded image, without its test code. The recipe was not built or run for the Wiki.

| Layer | Taken from | Shipped here |
| --- | --- | --- |
| Base: vLLM 0.34.0rc1.dev897 ROCm nightly with its aiter 0.1.29, Mooncake and MORI (UMBP) | public `vllm/vllm-openai-rocm:nightly-9c1d45c21836370104d4eb51d3b46eda20719c47@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32`, the digest as recorded; pull by digest: on 2026-12-30 it still resolved on Docker Hub, while the nightly tag no longer exists | the pin in [Dockerfile.vllm.dsv41](Dockerfile.vllm.dsv41) |
| vLLM Mooncake connector: hand over the KV of a prefill that finishes STOPPED, raise libzmq MAX_SOCKETS, accept ROCm's padded KV backing as block-major | three anchor scripts in the source | [one diff](vllm-9c1d45c2-mooncake-connector.diff); on vLLM 9c1d45c2's file it gives the same bytes as the scripts (checked). vLLM #63998, #72215 and #71195 carry the same fixes in another form |
| GEM KV allocator | Infera release v0.3.4 `deploy/docker/gem/hip_gem_alloc.c` | [diff](hip_gem_alloc.diff): HIP IPC handles for GEM buffers, which the UMBP standalone server maps when the prefill KV cache lives in GEM BOs |
| Infera engine wrapper and router | Infera main 962845a65 (2026-11-18, contained in v0.3.4); `args.py`, `gem_mooncake.py` and `server/__main__.py` from v0.3.4 | [runtime diff](infera-dsv41-runtime.diff) |
| Build | the source Dockerfile and build script | [Dockerfile.vllm.dsv41](Dockerfile.vllm.dsv41), [pip_install_missing.py](pip_install_missing.py), [build_image.sh](build_image.sh) |

The runtime diff carries what the recorded runs used:

- `args.py`: `INFERA_VLLM_DP_ENGINE_LB=1` registers a DP engine as one worker, so vLLM picks the DP rank. Every retained
  decode command sets it. The same change was proposed as Infera PR #250, closed unmerged; it is also shipped on its own
  as [infera-250-dp-engine-lb.args.py.diff](../../../../../glm-5-2/glm-vllm-engine-dp-rank-selection/content/items/code/infera-250-dp-engine-lb.args.py.diff).
- `gem_mooncake.py`: `"canonical_kv": true`, set in every retained KV transfer config, lets the DeepSeek-V4.1 ROCm
  backend keep aiter sparse MLA and the fp8_e4m3 KV cache with Mooncake.
- `disagg.rs`: serial vLLM Mooncake legs (`INFERA_VLLM_MOONCAKE_SERIAL=1`, set by the kit's router
  launch; the "serial dispatch" of the sweep). The same switch in the Python router backend
  (`infera/router/disagg_protocols/vllm_mooncake.py`) is left out: the kit starts the Rust router (`--router-backend rust`).
- `block_hasher.rs`, `lib.rs`, `encoding_dsv41.rs`: the DeepSeek-V4.1 chat rendering that kv-aware routing hashes (the
  "kv-aware fix").
- `proxy.rs`: idle upstream connections are dropped after `INFERA_UPSTREAM_POOL_IDLE_S` (default 4 s), before the
  engines' keep-alive closes them.
- `Cargo.lock`: hyper 1.12.0 against the chunked-terminator stall; all five sweep points ran with it.

Release v0.3.4 already holds the vLLM 0.34 argument parsing, the open-file limit raise at start-up and the GEM Mooncake
connector itself, so they are taken from there. Left out: test code (a 469-line golden fixture and the encoder,
serial-path, proxy and test-fixture changes; `cargo build --release`, the image's only Rust step, does not compile tests,
and `cargo test` does not build on this context) and the source's 88-line image self-check script. The Rust toolchain
image `rust:1-bookworm` is a moving tag, as in the source.

Build on a node with docker:
`INFERA=<Infera clone with main commit 962845a65 and tag v0.3.4> CTX=<new directory> bash build_image.sh [TAG]`.
The script assembles the build context from those two revisions and the files here (`CONTEXT_ONLY=1` stops there),
labels the image `0.3.4.dev69 (054985cc1e03)` like the recorded build, and tags it
`infera-vllm-dsv41:rebuild-054985cc1e03-nightly-9c1d45c2` unless a tag is given; pass the recorded tag for retained
launchers that name it.

The 0007cd8087f1 image of the [indexer and sparse MLA A/B3](../../../../dsv41-vllm-indexer-sparse-mla-ab3/README.md)
had the same `deploy/docker` inputs and this runtime diff without its serial-leg, V4.1-rendering and hyper parts; the
in-process measurements use only the base image's vLLM and aiter.

## Deployment

[launch_1p1d.sh](launch_1p1d.sh) starts one recorded run's deployment on one node as the source kit did: the engine
container, etcd, the UMBP standalone server, both legs from the run's retained `prefill.cmd` and `decode.cmd` (the
commands the kit's `leg.sh` wrote and ran), then the Infera router. Ports and the UMBP pool size come from those files
and the run's `runtime.env`. Unlike the source kit, it binds etcd to loopback and rewrites the commands' etcd endpoint
to it, and it makes `LOG_DIR` and `UMBP_DIR` sticky (1777) rather than plainly world-writable; give it fresh
directories under a parent only you can enter, and point the cluster B commands' `ABRT_BT_DIR` (where
[abrt_bt.c](abrt_bt.c) writes its backtraces) at a private directory. It is derived from Infera 054985cc1e03 `examples/vllm_1p1d_dsv41_flash` (`common.sh`,
`engine/up.sh`, `engine/leg.sh`), with the optional hooks that kit has at Infera 8b65e8825 for the later runs. The
decode command is the one that served the scored window: runs gated on accuracy first served decode with real
verification, then restarted it with this command. Enough to start what the recorded runs started, on the rebuilt image
and with the inputs each Handoff lists; the source pipelines' smoke, accuracy and AgentX steps are not part of it (the
Handoffs keep the AgentX command). Checked with docker stubbed, not on GPUs: for the C512 point it issues the same
container, etcd, UMBP, leg and router commands as the source kit run with that point's values, apart from the kit's
diagnostics and probe mount; for all 18 retained runs listed below, its leg commands equal the retained lines and its
Mooncake topology files equal the recorded ones.

C512 point ([013-prefill.cmd](../artifacts/013-prefill.cmd), [011-decode.cmd](../artifacts/011-decode.cmd),
[009-runtime.env](../artifacts/009-runtime.env)), from this directory:

```bash
P_CMD=../artifacts/013-prefill.cmd D_CMD=../artifacts/011-decode.cmd RUNTIME_ENV=../artifacts/009-runtime.env \
  NODE_IP=<data-plane address> IMAGE=<tag> MODEL_MOUNT=<weights dir> TOKENIZER=<model dir> WIKI_PATH_002=<model dir> \
  LOG_DIR=<log dir> UMBP_DIR=<new dir> UMBP_GPUS= ROUTER_RUST_LOG=info,infera_router::render_probe=debug \
  bash launch_1p1d.sh
```

`docker rm -f dsv41_pd dsv41_pd-etcd` stops it. None of the source's scripts for these runs changes the kv-aware
weights (20/2) or the serial dispatch, and all set `ROUTER_RUST_LOG=info,infera_router::render_probe=debug`; beyond
the retained files the runs set:

- This sweep (cluster B, 2026-11-21 to 11-23; the kit is the same at 054985cc1e03, 993d105d4a87 and c33de6336e4b):
  session affinity `prefill` (each run's start-up log); `UMBP_GPUS=`, as that kit gave the UMBP server no GPU list; no
  preload and no extra mount.
- [R9/R9b](../../../../dsv41-router-backlog-r9b/README.md) and [R10b](../../../../dsv41-uva-vmm-r14/README.md) (cluster
  A, 2026-11-24): session affinity `prefill` (start-up logs); `CTR_MOUNT_EXTRA` with the step-recorder pair, as
  [041-pipeline9.sh](../../../../dsv41-router-backlog-r9b/content/items/artifacts/041-pipeline9.sh) mounts it. R9b and
  R10b ran that script, which also preloads into the router the listen-backlog shim built from
  [001-listen_backlog.c](../../../../dsv41-router-backlog-r9b/content/items/artifacts/001-listen_backlog.c)
  (`ROUTER_PRELOAD`); R9 ran its predecessor, which has no shim.
- [MTP k4/k5](../../../../dsv41-mtp-k4-k5-controlled/README.md),
  [e01/e02](../../../../dsv41-profiling-intercept-disabled-e01/README.md),
  [e05/e06b](../../../../dsv41-decode-workspace-e06b/README.md), [k39 f05](../../../../dsv41-k39-f05-serving/README.md)
  and [Engram h02-h04](../../../../dsv41-engram-cross-leg-capacity/README.md) (cluster B, 2026-11-30 to 12-07): session
  affinity `off` in the source's run commands for h02-h04 and for e06b's configuration; not retained for the others,
  whose arms build on a base arm that asks for `off`. Every run directory held the listen-backlog shim
  (`ROUTER_PRELOAD`) and the UMBP HIP VMM pool shim built from
  [012-umbp_vmm_pool.c](../../../../dsv41-host-process-thp-suppression/content/items/artifacts/012-umbp_vmm_pool.c)
  (`UMBP_PRELOAD_EXTRA`, with the pipeline's default `UMBP_ENV_EXTRA=UMBP_VMM_NUMA=interleave`). `CTR_MOUNT_EXTRA`
  takes the module pairs each Handoff lists plus the pipeline's default THP-off pair
  ([001-thp_off.pth](../../../../dsv41-host-process-thp-suppression/content/items/artifacts/001-thp_off.pth),
  [002-thp_off.py](../../../../dsv41-host-process-thp-suppression/content/items/artifacts/002-thp_off.py)). Their decode
  commands also preload the source's crash-backtrace shim through a path alias: build [abrt_bt.c](abrt_bt.c) with
  `gcc -O2 -shared -fPIC -o abrt_bt.so abrt_bt.c` and bind that alias to the result (it only adds a native backtrace
  on SIGABRT/SIGSEGV/SIGBUS), or drop its `ABRT_BT_DIR` entry and the `LD_PRELOAD` entry that names the alias.


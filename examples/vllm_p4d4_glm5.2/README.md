# GLM-5.2-MXFP4 — vLLM P4D4 (TP1·PP4 prefill, DP4 decode) on one MI355X node

Runnable kit for **GLM-5.2-MXFP4** served the infera way with **vLLM**,
PD-disaggregated inside one 8×MI355X (gfx950) node: a **TP1 × PP4 prefill** on
GPUs 0-3 with a **1.9 TB CPU KV tier**, a **DP4 decode** on GPUs 4-7, both with
MTP, KV moved by **Mooncake RDMA loopback** (both ends of a transfer on the same ionic NIC,
never HIP IPC), and the infera router in front (**kv-aware**, **session affinity
on prefill picks**, **decode DP rank chosen by the router**). Tuned for the
InferenceX AgentX agentic-coding replay.

One file is site-specific. Fill it in, then:

```bash
$EDITOR env.sh                 # the only file you edit
bash engine/check_node.sh      # driver / peer memory -> GEM, NICs, host memory
bash engine/up.sh              # etcd -> prefill + decode -> router
bash engine/smoke.sh           # PD registration, completion/chat/stream, 66k-token prefix reuse
bash engine/eval.sh            # GSM8K (1,319 questions) and the MTP AL gate, as InferenceX runs them
bash engine/down.sh            # save logs, remove containers
```

**Not an InferenceX submission.** InferenceX maps each model to its first-class
engines (`inferencex-e2e/docs/MODELS.md`, "Engine submission policy"); GLM-5.2
is assigned to SGLang, and vLLM is not among its additional engines. This
image also carries unmerged patches, which InferenceX does not accept without
upstream maintainer approval. The kit measures with InferenceX's own client,
eval and scoring, as an internal reference for vLLM PD on MI355X.

## Image

Build from the repo root; `deploy/docker/Dockerfile.vllm.glm52` is pinned to
the vLLM ROCm nightly of main `de7cf7f8` (2026-11-27) and adds the GLM-5.2
patch series (`deploy/docker/patches/vllm_glm52/series.txt`: each patch is an
upstream or fork PR's diff, unchanged; status in
`deploy/docker/patch.upstream.status.md`), Mooncake v0.3.14 rebuilt with
Mooncake#4540 / #4541, and the amdgpu GEM KV allocator:

```bash
docker build -f deploy/docker/Dockerfile.vllm.glm52 -t <infera-vllm-glm52-image> .
```

## Contents

| path | what |
|---|---|
| [`env.sh`](env.sh) | **the only file you edit** — node IP, weights, image, scratch dir, RDMA NICs, GEM, MTP / acceptance, router weight, ports |
| [`engine/worker.sh`](engine/worker.sh) | starts ONE engine container (`prefill` or `decode`); carries the tuned recipe |
| [`engine/up.sh`](engine/up.sh) | waits for free VRAM → etcd → prefill and decode → router, waiting on each health endpoint and on the router listing both |
| [`engine/smoke.sh`](engine/smoke.sh), [`engine/smoke.py`](engine/smoke.py) | correctness checks through the router; need real MTP acceptance |
| [`engine/eval.sh`](engine/eval.sh) | InferenceX `infx.bench eval` (GSM8K, full test set, floor 0.90) and `infx.bench al-gate` |
| [`engine/agentx/agentx.sh`](engine/agentx/agentx.sh) | one InferenceX AgentX point (`infx.bench agentic`), InferenceX pinned at `d490919c`, counted over all 8 GPUs |
| [`engine/check_node.sh`](engine/check_node.sh) | read-only: amdgpu version and peer memory (→ `GEM`), NICs with GID 1 and PCI paths, host memory |
| [`engine/down.sh`](engine/down.sh) | save logs + inspect, remove the kit's containers by name |
| [`engine/common.sh`](engine/common.sh) | sourced helpers: placeholder check, run directory, health wait, InferenceX checkout, golden AL table |
| [`engine/dense_fp8_qcfg.json`](engine/dense_fp8_qcfg.json) | online FP8 targets: dense projections of layers 0-77 (the MTP layer 78 untouched) |

`up.sh` creates `$WORK_DIR/runs/<RUN_ID>/` with `engine-config.env` (the
settings started); the other scripts read those settings back, so an override
given to `up.sh` alone still applies to them, and write `smoke/`, `eval/`,
`agentx/` and `logs/` there.

## Topology

```
one node
├─ etcd, infera router :28300  ◀── clients
├─ prefill  GPUs 0-3  TP1×PP4, MTP 4, CPU KV tier 1.9 TB (LRU)
│      ║  KV: Mooncake RDMA loopback, same-named NIC on both ends
└─ decode   GPUs 4-7  DP4×TP1 (MoE over the DP group), MTP 4, no offload
```

## KV registration (`GEM`)

Mooncake registers both engines' KV caches with the NICs. How depends on the
amdgpu driver; `engine/check_node.sh` prints what the node has:

| driver | registration | `GEM` |
|---|---|---|
| amdgpu 6.19 (with or without peer memory) | dma-buf and peer memory both charge the pinned VRAM twice in the KFD limit | `1`: KV in GEM buffer objects (`infera.engine.vllm.gem_mooncake`), registered through dma-buf |
| amdgpu 6.16 with a peer-memory client | peer memory charges once | `0`: plain `hipMalloc` KV registered through peer memory (`MOONCAKE_DISABLE_HIP_DMABUF=1`) |
| amdgpu 6.16 without peer memory | dma-buf charges twice | `1` |

With the wrong choice the decode reports "out of memory" well below its
`--gpu-memory-utilization`, or registration fails at start-up. Both settings
gave the same throughput where both work (within 1%).

## The recipe

| | prefill | decode |
|---|---|---|
| parallelism | TP1 × PP4, layers 20 / 20 / 20 / 18 (the last stage also holds the LM head and the NextN layer) | DP4 × TP1; MoE over the DP group (all-gather / reduce-scatter) |
| memory | `--gpu-memory-utilization 0.88` | `0.95` |
| scheduling | chunk 4096, long-prefill threshold 2048, cache-aware admission (window 128, threshold 0), max 64 sequences | chunk 2048, max 64 sequences, `--stream-interval 30` |
| KV | FP8, block 64, prefix cache, CPU tier `CPU_KV_BYTES` (vLLM `OffloadingConnector`, LRU) | FP8, block 64, prefix cache, no offload |
| MTP | 4 draft tokens, so the transfer carries draft-layer KV | 4 draft tokens; `SIM_ACCEPT_LEN` forces InferenceX's golden acceptance for scoring |
| numerics | MXFP4 indexer K cache and online FP8 per-channel dense projections on target layers 0-77; draft layer 78 at shipped precision | same |
| decode kernels | | MXFP4 quantize before the MoE all-gather, one packed all-gather per layer, exact Triton DSA decode top-k (`VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH{,_PACK}`, `VLLM_ROCM_USE_TRITON_INDEXER_DECODE_TOPK`) |
| router | Rust backend, `kv-aware` (prefill / decode overlap weights 20 / 2), `--session-affinity prefill`, `--pd-prefill-guard-release completion`, `--decode-input-demand on --decode-request-weight W`, serial Mooncake legs (`--vllm-mooncake-serial`) | |

## Validation status

Image built from this kit's branch (`deploy/docker/Dockerfile.vllm.glm52`, 156 s on a warm node) on one
8×MI355X node (amdgpu 6.16.13 with peer memory, so `GEM=0`), 2026-11-30, following the steps above:

| item | result |
|---|---|
| `pytest -m "not slow and not integration"` (Python 3.10, as CI) | 3,100 passed, 176 skipped |
| Rust router: `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test` | clean; 371 + 46 + 14 + 4 passed |
| image: patch series, imports, the changed unit tests inside it | 11 / 11 patches applied (`/opt/vllm-patches/applied.txt`), 124 passed |
| correctness (`smoke.sh`, real MTP acceptance) | 6/6 pass (66k-token prefix: 1.9 s repeated) |
| GSM8K (`eval.sh`, 1,319 questions, concurrency 152, real acceptance) | 0.9704 strict / 0.9704 flexible (floor 0.90) |
| AL gate (`eval.sh`, MTP 4) | 3.240 against golden 3.33 (ratio 0.973, pass) |
| AgentX C152, `SIM_ACCEPT_LEN=3.33`, `DECODE_REQUEST_WEIGHT=125000`, 3600 s | **70,432 tok/s/GPU**, 16,394 requests (4.52/s), 0 failed; interactivity p50 / p90 69.6 / 59.9, E2E normalized p90 11.2; TTFT p50 / p90 4.9 / 17.8 s; ITL p50 / p90 14.4 / 16.7 ms |

## Reference numbers

AgentX agentic-coding replay, InferenceX `d490919c`, 10 warm-up requests per
lane, 3600 s measured, forced MTP acceptance 3.33 (MTP 4), every point on a
freshly started deployment, single runs on AUS MI355X nodes (amdgpu 6.16 and
6.19). Throughput is per GPU over all 8 GPUs and counts cache-hit input
tokens. Interactivity is the conventional per-request output rate; InferenceX's
dashboard ranks by **E2E normalized interactivity** (E2E latency over output
tokens, so TTFT counts too), given in its own column. Same engine and router
settings as this kit; the patch series then also carried the inactive
llying-001/vllm#7.

| point | W | tok/s/GPU | requests (per s) | interactivity p50 / p90 | E2E normalized p90 | TTFT p50 / p90 | ITL p50 / p90 |
|---|---|---|---|---|---|---|---|
| C152 | 125,000 | 70,432 (this image; earlier 70,989 / 68,577) | 16,394 (4.52) | 69.6 / 59.9 | 11.2 | 4.9 / 17.8 s | 14.4 / 16.7 ms |
| C128 | 125,000 | 65,496 | 15,392 (4.24) | 74.2 / 61.4 | 24.8 | 1.7 / 6.5 s | 13.5 / 16.3 ms |
| C96 | 1,000,000 | 56,611 | 13,086 (3.61) | 79.5 / 74.6 | 37.6 | 1.3 / 3.2 s | 12.6 / 13.4 ms |
| C64 | 125,000 | 43,508 | 9,444 (2.60) | 87.8 / 81.9 | 43.3 | 1.0 / 2.5 s | 11.4 / 12.2 ms |
| C48 | 1,000,000 | 31,673 | 6,043 (1.67) | 99.1 / 90.8 | 48.5 | 1.0 / 2.3 s | 10.1 / 11.0 ms |
| C32 | 125,000 | 22,500 | 4,042 (1.12) | 110.1 / 97.5 | 53.1 | 1.0 / 2.1 s | 9.1 / 10.3 ms |
| C16 | 125,000 | 10,581 | 2,235 (0.62) | 122.5 / 111.8 | 59.2 | 0.8 / 1.7 s | 8.2 / 8.9 ms |

![Pareto: tokens/s/GPU against interactivity p90 (conventional, and E2E normalized), this kit against Infera + SGLang PD (PR #210, PR #235) and InferenceX GLM-5.2 frontiers](pareto-p90.png)

The figure uses the C152 run of the "Validation status" table and the points above (the better `W` at
C96 / C48), against Infera + SGLang PD (the PR #210 baseline, and PR #235's one-node 4+4 in the left panel from its
table) and the InferenceX site's FP4 frontiers
(data up to 2026-11-25). Up to interactivity p90 ~100 (conventional) this kit is 1.5-3x the MI355X
single-node SGLang line and above the MI355X ATOM PD line. Against PR #235 (SGLang 4+4 on one node, draft MoE
in FP8) it is level at p90 ~82 (C64), higher below that (C96 and up, which #235 does not reach), and lower above
it (at p90 ~98, 22,500 against 32,819); under the E2E normalized metric its C152 / C128
points move left (TTFT p90 17.8 s / 6.5 s), and from C32 down the MI355X SGLang line is level or higher.

Accuracy of this configuration at C152 (real acceptance): GSM8K 0.9682 and
0.9719 on two runs; AL gate 3.254 against golden 3.33 (ratio 0.977, pass).
C152 is the throughput peak: some decode rank has its KV over 95% full 74-78% of the time,
and at C168 throughput drops 11% as the prefill saturates.

One point:

```bash
SIM_ACCEPT_LEN=3.33 DECODE_REQUEST_WEIGHT=125000 bash engine/up.sh
CONC=152 bash engine/agentx/agentx.sh
bash engine/down.sh
```

## Decode DP rank choice

The decode registers one router target per DP rank, and the router pins each
request to a rank (`X-Data-Parallel-Rank`), picking the rank with the least
`booked input tokens + W × held requests` (`--decode-request-weight W`). A DP
step waits for the busiest rank, whose cost grows with its request count as
well as its tokens:

- **Saturated decode (C128 and up): `W=125000`** (about one average input). At
  C152 it matches vLLM's own DP balancer (70,989 / 68,577 against 70,412 mean
  of four runs); `W=0` was 0.7% lower (the ranks' generated tokens drifted
  apart, busiest / mean 1.039).
- **Unsaturated decode (C96 and below): `W=1000000`** (close to request count
  only). Ranks are better balanced (busiest / mean running requests, p90: C96
  1.33 → 1.20, C48 1.54 → 1.43), interactivity p90 +2.8% / +1.3%, throughput
  unchanged. At C48, W = 0 / 125,000 / 1,000,000 gave interactivity p90
  87.7 / 89.6 / 90.8.

## Notes

**1. Forced MTP acceptance produces wrong text.** `SIM_ACCEPT_LEN` makes the
decode accept drafts at a fixed rate whether they are right or not. Use it only
for AgentX; run `smoke.sh` and `eval.sh` on a deployment started without it.
It must be InferenceX's golden value for `MTP_N` (4 → 3.33, 5 → 3.61,
6 → 3.78). MTP 5 and 6 at C32 gave +0.8% / +0.5% throughput and +1.5%
interactivity p90 over MTP 4, within run-to-run spread, so the kit keeps 4.

**2. Restart for every point.** InferenceX restarts the server for every
concurrency and does not allow flushing caches instead; the CPU KV tier, the
router's state and the KV pools would carry over. `down.sh`, then `up.sh`.

**3. Cold start takes 10-15 minutes** (weights ~8 minutes on each engine, then
graph capture). Triton / AITER JIT caches persist in the named volume
`<CTR>-cache-<image-id>`; remove it with `docker volume rm` when done with an
image.

**4. VRAM is released late.** `docker rm` returns before the driver frees the
engines' memory; `up.sh` waits up to 15 minutes until no GPU holds more than
4 GiB.

**5. RDMA even inside the node.** `MC_DISABLE_HIP=1` keeps Mooncake off HIP
IPC between the two engines. GPU buffers are not pinned to a NIC; with
`MC_RDMA_WRITE_PREFER_DEST_NIC=1` (Mooncake#4540) both ends of a write use the
same-named NIC, which is what hosts where ionic_k reaches only ionic_k need.
Pinning each GPU to its nearest NIC (Mooncake topology entries `hip:<i>`; note
that Mooncake's HIP build names GPU locations `hip:`, not `cuda:`) leaves
prefill and decode GPUs on NICs that cannot reach each other: at C152, KV
transfers failed (182 failed receives) and throughput fell to 27,731 tok/s/GPU.
Host buffers use the NICs of their socket (`RDMA_DEVICES`, GPU order;
`check_node.sh` prints the PCI paths). The host's libionic is mounted into every
container so the provider matches the host kernel ABI.

**6. The MTP draft layer stays FP8.** vllm-project/vllm#61985 turns on the
MXFP4 indexer cache for the draft layer too; llying-001/vllm#12 keeps it FP8,
as InferenceX requires the draft at its shipped precision.

**7. Decode TP is not part of the recipe.** A TP4 decode (custom all-reduce on)
hit "HW Exception ... GPU Hang" during a 3600 s run at C32 and left
the node unresponsive; it was not pursued further.

**8. Host memory.** The CPU KV tier pins `CPU_KV_BYTES` (1.9 TB) of host memory
on top of the engines; lower it on hosts with less than ~3 TB.

## What this kit exposes on the network

| port | service |
|---|---|
| 28300 | router (OpenAI API, `/metrics`, `/v1/workers`) |
| 27201 | prefill engine HTTP |
| 27301 | decode engine HTTP |
| 28398 | Mooncake bootstrap |
| 29620 | decode DP coordination (vLLM takes further ports above it) |
| 24701 / 24702 | etcd client / peer (peer on 127.0.0.1) |

All bind on the host network without authentication. `--trust-remote-code` runs
the checkpoint's Python; serve only weights you trust.

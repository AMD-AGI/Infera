# DeepSeek-V4.1-Flash (MXFP4) — vLLM 1P1D on MI355X, served the infera way

One **prefill** and one **decode** vLLM engine, each DP2 × TP1, KV moved between
them by **Mooncake over RDMA**, fronted by the **infera router**, with
**DSpark** speculative decoding and a **UMBP** host-DRAM KV tier on the prefill.
The engine is **vLLM main plus upstream PRs** (`vllm-prs.txt`), built the same
way every time and never patched at run time. The recipe is tuned for
InferenceX's **AgentX** benchmark at concurrency 1152 on four GPUs.

```bash
bash build_image.sh                               # engine image from this checkout
IMAGE=<tag> bash preflight_rdma.sh                # which wrapper, which NICs
bash cluster/cluster.crusoe.sh up                 # (or cluster.gem.sh / cluster.peermem.sh)
bash cluster/cluster.crusoe.sh smoke              # every feature, with evidence
bash cluster/cluster.crusoe.sh accuracy           # correctness gate
bash cluster/cluster.crusoe.sh golden             # decode -> InferenceX scoring mode
bash cluster/cluster.crusoe.sh agentx 1152        # formal AgentX point
bash cluster/cluster.crusoe.sh down
```

## Contents

| path | what |
|---|---|
| [`cluster/`](cluster/README.md) | **the only files you edit**: one wrapper per site / RDMA registration mode |
| `build_image.sh` | the engine image: a vLLM ROCm nightly whose vLLM is rebuilt from `VLLM_COMMIT` plus `vllm-prs.txt` (`deploy/docker/Dockerfile.vllm-main.dsv41`), then the infera layer (`deploy/docker/Dockerfile.vllm.dsv41`) |
| `vllm-prs.txt` | every vLLM change the engine runs, as upstream PR commits |
| `preflight_rdma.sh` | per node: amdgpu version, peer memory, active NICs and GIDs, RDMA visible in the image → wrapper to use |
| `common.sh` | container, etcd, UMBP server, router, health polling, leg teardown |
| `engine/leg.sh` | one leg; **the recipe lives here**, no site values |
| `engine/dmoe_table.py` | both legs' aiter fused-MoE table (see Recipe) |
| `engine/up.sh` / `down.sh` | bring-up (containers → etcd → UMBP → both legs → router) / teardown |
| `engine/smoke.sh` | service check plus a signal per feature that goes red when the feature is silently absent |
| `engine/accuracy.sh`, `engine/probes/` | GSM8K (200) and needle retrieval at 16k / 64k / 128k, with a verdict |
| `engine/golden.sh` | restart decode with synthetic acceptance (golden AL) or real verification |
| `engine/agentx.sh` | one InferenceX AgentX point through InferenceX's own client |
| [`PATCHES.md`](PATCHES.md) | the kit's infera changes, and the vLLM fixes it depends on |

## Topology

```
node (or two nodes)
├─ etcd + infera router            kv-aware (no session affinity), serial Mooncake dispatch
├─ UMBP standalone server          host-DRAM KV store in HIP VMM host memory, shared by both prefill ranks
├─ prefill  DP2 x TP1  GPUs 0,1    ══ Mooncake over RDMA ══▶  decode  DP2 x TP1  GPUs 4,5
│   prefix cache + UMBP                                        no prefix cache, DSpark
```

Legs on one node take GPUs on different sockets: each leg's Engram tables live
in host memory, and each GPU uses the NIC on its own PCIe switch.

## Prerequisites

- 8× MI355X (gfx950) per node; RoCE NICs (validated on crusoe: 8× Pensando ionic 400G).
- DeepSeek-V4.1-Flash weights on every node (~476 GB), host DRAM for the UMBP
  tier (`UMBP_GB`; 800 GB on crusoe).
- Docker with GPU and RDMA access, the user able to run `docker` on the nodes.
- For AgentX: a SemiAnalysisAI/InferenceX checkout and a Hugging Face cache that
  holds (or can download) `semianalysisai/cc-traces-weka-062126`.

## Image

`bash build_image.sh` starts from the vLLM
ROCm nightly `nightly-22b45754a` (2026-12-25) and keeps its ROCm, torch, aiter
0.1.32, Mooncake and MORI (UMBP). It replaces the nightly's vLLM with a git checkout of
`vllm-project/vllm` at `22b45754a` (the same commit), cherry-picks the commits
in `vllm-prs.txt` (a commit that is not on its PR's head or fork branch, or does
not apply, fails the build), and lists them in `/opt/vllm/VLLM_BUILD_INFO`. Not
all of the PRs apply to that commit as they are, so the list takes them from one
fork branch that carries each PR as one commit with its conflicts resolved. The infera
layer adds the GEM KV allocator, the UMBP pool shim, infera from this tree and
the Rust router, then runs a self-check — again with GPUs after the build.
Copy the image to other nodes with `docker save | docker load`.

The vLLM PRs. "Measured" is an A/B on two GPUs (one engine, same GPUs, image /
image + PR / image) unless it says full P/D run.

| PR | what | switch | measured |
|---|---|---|---|
| [#63998](https://github.com/vllm-project/vllm/pull/63998) | Mooncake sends the KV of a prefill that finishes `STOPPED` | always | needed for P/D to run |
| [#69230](https://github.com/vllm-project/vllm/pull/69230) | Model Runner V2: profile the spec-decode verify step's logits | always | decode no longer OOMs after start-up |
| [#72384](https://github.com/vllm-project/vllm/pull/72384) | UVA buffers in HIP VMM host memory instead of KFD userptr | `VLLM_ROCM_UVA_HIP_VMM=1` | throughput unchanged (a stability change; no eviction counts at the PR level) |
| [#72388](https://github.com/vllm-project/vllm/pull/72388) (on [#71277](https://github.com/vllm-project/vllm/pull/71277)) | MoE dispatch as an MXFP4 all-gather, with DeepSeek-V4.1's a4w4 token window | `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1` | prefill +16.9%, decode at c512 +4.5%; GSM8K unchanged |
| [#72389](https://github.com/vllm-project/vllm/pull/72389) | the DSpark draft MoE keeps its shipped activation precision | with `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` | no throughput change; acceptance unchanged |
| [#72385](https://github.com/vllm-project/vllm/pull/72385) | MoE combine as an FP8 exchange (AG/RS backend; lossy) | `VLLM_MOE_AG_RS_FP8_COMBINE=1` | prefill +5.3%, decode at c512 +1.2%; GSM8K unchanged |
| [#74895](https://github.com/vllm-project/vllm/pull/74895) | decode: FP8 combine overlapped with GEMM2 in column blocks | `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2` | decode at the recipe's batch size +2.3%; slower at small batches |
| [#72394](https://github.com/vllm-project/vllm/pull/72394) (with [#70331](https://github.com/vllm-project/vllm/pull/70331)) | prefill MoE: all-gather → experts → reduce-scatter split into overlapped slices | `VLLM_ROCM_MOE_SPLIT_AG_RS=1` (+ `_CHUNKS`, `_MIN_TOKENS`, `_SHARED_EXPERTS`) | full P/D run without it: −3.0%, TTFT about 2× (different nodes) |
| [#72397](https://github.com/vllm-project/vllm/pull/72397) (with [#72396](https://github.com/vllm-project/vllm/pull/72396), on [#73258](https://github.com/vllm-project/vllm/pull/73258)) | shortest-prefill-first admission that sees UMBP prefix hits ahead of admission | `--scheduling-policy shortest_prefill_first`, UMBP `lookup_prefetch_limit` | full P/D runs: previous version of the PRs +3.6%, TTFT p50 / p90 7.1 / 17.8 → 3.1 / 7.8 s (different nodes); this version +1.9%, 11.1 / 24.2 → 5.0 / 30.0 s (same node) |

The older `VLLM_SOURCE=nightly` image (the plain `nightly-9c1d45c2` with the
kit's own vLLM patches, `PATCHES.md` #6, #7, #9) is no longer built here; its
build path is kept in a separate draft pull request,
"[backup] DSv4.1 vLLM 1P1D: VLLM_SOURCE=nightly build path".

## Recipe

`engine/leg.sh` starts from InferenceX's top MI355X vLLM point for
DeepSeek-V4.1-Flash (`dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml`,
`override_dp2_umbp_c384`: one DP2 engine on two GPUs), shared by both legs:
DP2 × TP1 with the MoE tensor-parallel across the ranks (no EP),
`--kv-cache-dtype fp8_e4m3`, `--block-size 128`, DSpark with probabilistic
drafting, the MXFP4 sparse-logits indexer, `--moe-backend aiter`, Engram in
host memory, no `--monokernel`, `--max-model-len 1048576`, and the c384 AITER /
breakable-graph / Rust-frontend environment. `RECIPE=c384` runs that point
alone; `RECIPE=agentx` (the default) adds:

| setting | prefill | decode | why |
|---|---|---|---|
| DSpark draft length | 2 | 2 (golden AL 2.43 for scoring) | 5 in the c384 point |
| `--gpu-memory-utilization` | 0.93 | 0.945 | |
| graphs | none (eager) | `FULL_DECODE_ONLY` up to 2304 tokens | |
| `--max-num-batched-tokens` | 32768, long prompts chunked at 8192 | 4096 | |
| `--max-num-seqs` | default | 512 | |
| `--prefill-schedule-interval` | unset | 2 | on decode it times the admission of requests whose KV landed |
| scheduling | shortest-prefill-first, UMBP hits looked up for the next 8 waiting | — | #72396 / #72397 |
| MoE dispatch / combine | MXFP4 all-gather, FP8 combine from 1024 tokens, split AG/RS in 3 slices from 4096 tokens with the shared experts in the windows | MXFP4 all-gather, FP8 combine overlapped with GEMM2 in 2 column blocks | #72388, #72385, #72394, #74895 |
| experts | a4w4 (`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`), draft MoE excluded | same | #72389 |
| host memory | Engram and UVA buffers in HIP VMM host memory | same | no KFD userptr under the engine |
| aiter MoE table | aiter's without its `_unsorted` rows | same, and buckets 4096 / 512 on the rows of 2048 / 256 | the `_unsorted` kernels fault; faster decode steps at those token counts |
| amd-kernels serving transient | 4 GiB floor (`--kernel-config`) | same | the model declares 20 GiB ([#71249](https://github.com/vllm-project/vllm/pull/71249)); the difference is KV cache |

`engine/dmoe_table.py` writes each leg's MoE table at start from the image's own
aiter table. aiter 0.1.32 tunes the 1-4 token buckets of the a4w4 shapes to
`_unsorted` kernels ([ROCm/aiter#9360](https://github.com/ROCm/aiter/pull/9360)),
and the engine then dies with `HSA_STATUS_ERROR_MEMORY_FAULT`: the decode while it
captures the draft's graphs, the prefill on a prompt whose last chunk is that short.
Those rows take the next larger bucket's kernels. `DMOE_MAP=` drops only the
decode's two extra buckets.

What P/D itself changes against the aggregated point:

| setting | prefill | decode | why |
|---|---|---|---|
| KV transfer | Mooncake producer | Mooncake consumer | RDMA, `MC_DISABLE_HIP=1` even on one node |
| `canonical_kv` | on | on | keeps the AITER sparse MLA kernel `fp8_e4m3` needs (PATCHES #8) |
| UMBP | standalone server, pool in HIP VMM host memory | — | prefix reuse lives on the prefill |
| prefix cache | on | **off** | every turn's KV arrives from prefill |
| DSpark verification | real (block) | block for correctness, golden for scoring | InferenceX's AgentX contract |
| routing | kv-aware per DP rank | the router picks the DP rank by in-flight input tokens plus 125,000 per held request (`--decode-input-demand on --decode-request-weight`) | a DP decode step waits for its busiest rank |
| dispatch | | serial: decode leg posted after the prefill reply | `--vllm-mooncake-serial` |
| router's chat render (kv-aware) | thinking mode (`--kv-default-thinking`) | | vLLM's `deepseek_v41` renderer defaults to thinking: a `Reasoning Effort: 75` line opens the system prompt, `<think>` closes the prompt |

On amdgpu ≥ 6.19 (or without a peer-memory module) both legs allocate the KV
cache from GEM BOs (`cluster.gem.sh`, `cluster.crusoe.sh`, PATCHES #5); the UMBP
server maps the prefill's through the GEM allocator's HIP IPC (PATCHES #10).

**UMBP pool.** UMBP registers its pool for GPU access as ordinary pages, which
KFD tracks as userptr: any page migration under it (compaction) evicts the
server's GPU queues until the whole pool is revalidated, and prefill finds UMBP
unavailable meanwhile. `UMBP_POOL=vmm` (default) preloads
`libumbp_vmm_pool.so` (`deploy/docker/native/umbp_vmm_pool.c`), which backs the
pool with HIP VMM host memory spread over the NUMA nodes; `UMBP_POOL=register`
keeps UMBP's own pool.

## Verify

`smoke` reads, from the processes and logs themselves: one prefill + one decode
in the router; a correct non-streaming and streaming answer; RDMA bytes on the
NICs during a 16k-token request; no decode pull timing out; each leg running DP2
with `fp8_e4m3`; the KV cache in GEM BOs (or not) as configured; UMBP wired;
DSpark acceptance; the router's tokenizer and KV-event feed.

`accuracy` gates every bring-up before an AgentX run (a single failed root
request aborts a formal run): GSM8K ≥ 0.95 over 200, needles 32/32 at 16k, 64k
and 128k tokens, no errors or garbled output, no decode pull timeouts. It
refuses to run while decode is on golden acceptance, which commits draft tokens
unverified and would score near zero.

## Results (crusoe MI355X, amdgpu 6.16.13, AgentX c1152)

Three scored rounds of about 105 minutes, each on a node that had already run a discarded
warm-up round:

| round | node | total tok/s/GPU | output tok/s/GPU | interactivity p50 / p90 (tok/s/user) | TTFT p50 / p90 | steady window (1200-2400 s), tok/s/GPU | GSM8K |
|---|---|---|---|---|---|---|---|
| 1 | A | 825,708 | 6,161 | 36.1 / 33.9 | 4.78 / 23.67 s | 890,837 | 0.965 |
| 2 | A | 862,384 | 6,407 | 35.5 / 33.9 | 3.54 / 12.36 s | 911,645 | 0.980 |
| 3 | B | 805,664 | 6,010 | 35.4 / 33.0 | 4.99 / 30.02 s | 852,567 | 0.965 |

Mean **831,252 tok/s/GPU**, range 805,664-862,384 (7%). No request failed in the measured
phases, the needles are 96 / 96 in every round, and the server's prefix-cache hit rate is 0.981.
The decode's step time is the same in all three (66-67 ms at 1,024-1,151 tokens); the rounds
rank as the prefill's full steps do (488 / 471 / 500 ms). Why those differ is not known.

Shortest-prefill-first with the UMBP lookahead (#72396 / #72397) against FCFS without it, node B,
one round each, "on" first:

| | off | on |
|---|---|---|
| total tok/s/GPU | 790,587 | 805,664 (+1.9%) |
| TTFT p50 / p90 | 11.07 / 24.16 s | 4.99 / 30.02 s |

The throughput difference is within the spread between rounds; the median TTFT more than halves
and the p90 is worse.

## Notes & gotchas

1. **A green `/health` proves little.** Hung requests, a refusal at start-up,
   500s on every pull and an aborted benchmark have each presented as a
   deployment that serves. Run `smoke` and `accuracy` on every bring-up.
2. **The AgentX warmup is a prefill flood.** Every replay lane opens with a cold
   ~128k-token prompt; prefill GPU prefix hits read ~0% until the prefill has
   cleared them (UMBP serves the hits). This is capacity, not a broken cache.
3. **Serial dispatch is required beyond the decode's KV capacity.** Concurrently
   dispatched decode legs reserve full-prompt KV and start their pull timeout
   while their prefill is still queued.
4. **kv-aware must render exactly what the engine renders.** One token off at
   the start and no block ever hits, with every health signal green. Check
   `cache_hits` on the router's prefill picks for a second turn sent under a new
   session id. The router's DeepSeek-V4.1 encoder defaults to non-thinking (the
   SGLang default); against vLLM it needs `--kv-default-thinking`
   (`KV_DEFAULT_THINKING=1`, the kit's default), without which that check found 0
   hits in 16 picks. Its render probe asks vLLM workers too.
5. **Do not edit a script a running bring-up is executing.** Bash reads scripts
   as it goes; an edit mid-run corrupts the rest of it.
6. **The first run on a freshly allocated node is slow** (~5% in our runs).
   Compare rounds after a warm-up, on the same node.
7. **A node can be slow without showing it.** One node ran the decode's steps
   13-17% slower than another with the same two images, both GPU pairs and two starts
   each, while its RDMA bandwidth and GEMM rates were normal; the first AgentX round
   of one image scored 19% lower there. Compare the decode's step time with a known
   node before blaming a change.
8. **Leave the HIP queue settings alone.** The prefill overlaps the MoE collectives
   and the shared experts with the routed experts on streams of their own, and gains
   only while HIP puts those streams on different hardware queues. With HIP's
   defaults, 1 of 22 starts of the prefill alone landed in a slow state (a full 32k
   step of fresh 16k prompts at 491 ms instead of about 407 ms); restart the leg if
   its full steps stay that slow. `DEBUG_HIP_DYNAMIC_QUEUES=0` (9 of 9 starts),
   `GPU_MAX_HW_QUEUES=8` (4 of 4) and a high-priority auxiliary stream (2 of 2) were
   slow at every start.

## Validation status

| what | status |
|---|---|
| image build + self-check (incl. GPU) | validated |
| bring-up, smoke, accuracy gate (crusoe: GEM legs, standalone UMBP over GEM IPC, serial dispatch) | validated: every bring-up of this image passed (GSM8K 0.960-0.980, needles 96 / 96) |
| AgentX formal c1152 | three scored rounds, see Results |
| router DeepSeek-V4.1 encoder (main's, Infera #271) with vLLM workers | validated: the two-turn probe finds the prefix on every second turn (8 of 16 picks) |
| UMBP embedded mode | not validated on this image |
| `cluster.gem.sh` (AUS), `cluster.peermem.sh` | not validated on this image |
| two-node deployment | not validated |

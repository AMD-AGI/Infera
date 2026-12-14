# Engine version migration: relax, then step back

## Purpose

This node is a **method** for moving a working PD-disaggregated serving recipe onto a new inference-engine version
(here SGLang v0.5.19 -> v0.5.21, later v0.5.22) without losing weeks to a tangle of simultaneous failures.
It applies to any model, any engine bump and any bottleneck: the problem it solves is "the new base does not even
complete one benchmark run, and several unrelated faults are stacked on top of each other".

Transferability: **[agnostic method]** (the procedure, the gates and the lessons); the individual faults are
**[specific]** to SGLang v0.5.21 / ROCm 7.2 / Mooncake on MI355X and are listed so you know what class of thing to
expect, not because they will recur verbatim.

What happened on GLM-5.2. The proven v0.5.19 same-node 1P1D P4D4 recipe, moved to a v0.5.21 base at its full target
config, failed **five rounds in a row** on 2026-10-09 (c44a-c44e = the five phase-1 rounds at concurrency 44):
a prefill scheduler wedge on a blocking ZMQ PUSH for KV metrics, a Triton/LLVM compiler abort in a prefill
absorb-BMM kernel, a decode GPU memory access fault (MAF), a prefill MAF, and finally a lost round because the node
hold expired. Phase 2 (2026-10-10) switched to the method below: define an **E1 relaxed** config (every suspect knob
on its safe side) and an **E2 target** config, get E1 to pass, then restore the target **one hypothesis group at a
time**; test each hypothesis in a **no-model micro-repro** with control / trigger / fix arms written down in advance;
carry **always-on diagnostics** (census, eager-collective counter, PID census, live-config audit) in every run so each
expensive run splits several hypotheses; **re-audit every runtime patch** inherited from the old harness; deliver
modified engine code as **read-only mounts / overlays on a pinned base image**. 27 debug rounds (R001-R027) later the
full target passed (e2c, 164,194 tok/s total = 20,524 tok/s/GPU at C44). The relaxed E1 run (e1c) matched the
v0.5.19 reference at C40 (168,389 vs 168,260 tok/s, +0.1 %).

Takeaway for a new model: budget an engine bump as its own campaign. Expect a long tail of infrastructure bugs that
have nothing to do with model performance. Find *any* passing config first. Step back to the target in groups whose
failures are separable. Name every fault with a micro-repro before you fix it. Turn every fault signature you have
ever seen into an automatic gate. And treat the upgrade as a multi-variable change when you compare throughput:
the upgrade itself was never isolated here (first scored run vs first scored run, single runs: +0.1 % for the relaxed config at C40, -6.6 % for the
target-config run at C40 that also changed transport and index_share).

## Tree position

- Parent handoff: `ops` (Operations: bring-up, images, nodes, hygiene).
- Ancestors: `ops` -> `root`.
- Child handoffs: none. Sub-items covered inline: none in the tree; this handoff covers inline (section
  "Sub-items"): S1 the E1/E2 config pair, S2 the five phase-1 failures and their fixes, S3 no-model micro-repros,
  S4 always-on diagnostics and hard-stop gates, S5 re-cutting the image and the runtime mounts, S6 read-only overlays
  on a pinned image, S7 the v0.5.22 port notes (second-hand), S8 judging the upgrade's throughput.
- Cross-links (edges from tree.final.json):
  - `skill -> iterative-debug-loop` (the debug-loop skill drove this campaign: written target, one change per pass,
    differential reference).
  - `uses -> debug-loop` (the general debug-loop method; this node is its largest worked example).
- Related nodes (not edges; read them for the details this handoff only summarizes): `same-node-colocation` and
  `samenode-pid-collision` (the PID / port / IPC collisions found during this migration), `hicache-host-pool`
  (the >256 GiB chunked host registration MAF), `index-share-maf` / `index-share-for-mtp` (the decode MAF),
  `runtime-patch-delivery`, `image-provenance`, `cluster-preemption`, `vram-teardown`, `warm-stack-protocol`.

## How to run

The procedure, as it was run (commands with placeholders in `items/command`). Treat it as guidance: the gates and
checks below are a minimum bar that saves GPU hours, not a checklist to polish; adapt the order and skip what does not
apply to your bump. The warnings about faults, correctness and shared machines are the parts to keep.

0. **Analyse before the first full run** (a full round cost ~1 h 50 min here). Read the upstream changelog / release
   notes between the two versions and `gh search prs` / `issues` for the subsystems your recipe touches (see
   `## Open directions` for the GLM-5.2 examples and code paths). Diff the new CLI and the old run's *live*
   `server_args` against the new launch. If this already explains an expected fault, write it as a hypothesis for
   step 6; if it shows nothing your recipe depends on changed, you may try the target directly with diagnostics on
   and fall back to E1 / E2 only on failure (inference; GLM-5.2 always used the pair after phase 1).
1. **Pin the new base and re-cut your patches.** Build `${IMAGE}` from the upstream base image digest. For every
   local patch: re-derive it against the new tree, drop what landed upstream, keep a status table (baked / upstream /
   not needed). Assert inside the image what you think you built: patch markers grep, and the sha256 of the loaded
   native libraries (e.g. Mooncake `engine*.so`). Diff the CLI of the new version for renamed or split flags.
2. **Re-audit inherited runtime mounts one by one.** Classify each bind-mounted file from the old harness as
   obsolete (would downgrade new sources) or still-needed fix. On GLM-5.2 the v0.5.21 harness correctly dropped four
   mounts and wrongly dropped the fifth, which was the fix for the very first wedge (c44a).
3. **Write two configs before the expensive runs:**
   - `E1 relaxed`: every suspect moved to its safe side, each relaxation mapped to one hypothesis
     (GLM-5.2: `--hicache-ratio 1.5` and no `--hicache-size` (~154 GB/rank, one host registration) for H1;
     `index_share_for_mtp_iteration=false` for H2; fused DSA indexer off on both legs
     (`--no-enable-dsa-fused-indexer` + `SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER=1`) for H3; decode
     `--mem-fraction-static 0.85` for H8; concurrency 40).
   - `E2 target`: the target (GLM-5.2: `--hicache-size 450` + `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` on the
     prefill, index_share false, fused indexer at the v0.5.21 default ON, decode mem 0.95, concurrency 44).
   - Keep everything else common (here: triton DSA backends, `SGLANG_OPT_USE_TOPK_V2=false`, EAGLE 5/1/6 with
     `SGLANG_SIMULATE_ACC_LEN=3.61`, decode `--disable-custom-all-reduce`, EP1, TP4 / DP4 DP attention, KV fp8_e4m3).
   - A convenient form: each config as `: "${KNOB:=value}"` defaults on top of one base file, so an override still
     wins; render both launch commands and diff them to confirm they differ only by the intended knobs.
4. **Run E1 until it passes a full benchmark.** Pass = the benchmark's own verdict ("AgentX passed"), the full
   3600 s window, 0 MAF on every rank, request errors under threshold.
5. **Step back toward E2 in groups whose failure would be separable**, e.g. `{host pool 450 + chunk 512}`,
   `{decode mem 0.95, C44}`, `{fused indexer ON}`. If a group fails, the leg and the faulting kernel pick the next
   split. Record which deltas are confounded when you move several at once.
6. **For each fault, write the hypotheses, then a no-model micro-repro** (minutes, one GPU or CPU only) with three
   arms whose outcomes you predict beforehand: control (passes), trigger (reproduces the production signature),
   fix (passes). Deploy a fix only after the repro discriminates (R003 below: a prepared fix was withheld
   until the repro sweep showed which call actually triggered the abort).
7. **Carry diagnostics in every run** and stop the round on a known fault signature (MAF, crash, wrong config
   reaching the process) before the expensive benchmark starts (S4 below); keep the census lean, a few greps
   catch most of it.
8. **Compare throughput only after the target passes,** with a protocol (fresh vs warm stack, same concurrency,
   same transport, same model overrides) and with the upgrade marked as a multi-variable change (S8).

Decision rule: a migration is done when the target config passes the full benchmark with 0 faults and the census /
audit gates are clean; then the throughput comparison against the old version is a separate, controlled experiment.
Keep a relaxation in the shipped config only if the corresponding hypothesis was confirmed (e.g. index_share stayed
false on v0.5.21 because it was never re-tested there).

## Result

All rounds GLM-5.2-MXFP4, same-node 1P1D P4D4 (prefill GPU0-3, decode GPU4-7 of one 8x MI355X node), TP4 / DP4
DP attention on both legs, KV over XGMI via HIP IPC (Mooncake, no NIC), EAGLE 5/1/6 with simulated acceptance 3.61,
AgentX full mode (3600 s, warm-up 10 per lane). Every number is a single run (no replicates in phase 1-2).
Evidence class: experiment unless marked.

### Phase 1 (2026-10-09): full target config on v0.5.21, five failures

| round | symptom | root cause (how established) | fix |
|---|---|---|---|
| c44a | prefill answers one `/health`, then "no response from detokenizer"; GPUs 0 %, no MAF / Traceback / OOM | `py-spy dump` of the prefill scheduler: main thread blocked in `zmq send` <- `emit_kv_metrics` (`kv_events_publisher.py:90`); the metrics PUSH socket connects to an IPC endpoint nothing binds (code read, `ipc_channels.py:76-77`). CPU unit test: stock file blocked > 10 s, patched file returned | non-blocking send, drop on `zmq.Again`, warn once (`items/code/kv-metrics-noblock.patch`); upstream sglang PR #46820 (ready for review) |
| c44b | warm-up stalls at 293/488; prefill DP3 `Fatal Python error: Aborted`, LLVM `Sequence.h:275 iota_range ... Assertion 'Begin <= End'` | triton `make_amdgcn` <- aiter `batched_gemm_a8w8_..._prequant` <- sglang `rocm_absorb_q_bmm`; v0.5.21 passes a hand-built `_absorb_bmm_config` for M <= 256. Repro sweep: M=256 with the hand config -> rc 134, the same assertion; aiter default config OK at every tested M | `_absorb_bmm_config` returns None (= v0.5.19 call) (`items/code/absorb-bmm-default-config.patch`) |
| c44c | decode MAF 6 min into profiling ("Reason: Unknown") | `index_share_for_mtp_iteration=true`; decode logged ~5,900 eager NCCL collectives per rank in 6 min (~17.8k per rank in the census) vs 0 with it false; mechanism hypothesis (code read by a research workflow): eager DP-padded draft rows not padded in `dsa_topk_indices`. Not proven causal on v0.5.21 | `{"index_share_for_mtp_iteration": false}`; see `index-share-maf` for the later real fix |
| c44d | prefill MAF 12 min into profiling | H1: HiCache host pool > 256 GiB is registered in two `hipHostRegister` chunks while the JIT kernels translate only the base pointer (code read `pool_host/common.py`, `runtime.cuh:62-76`); boundary 6,118,144 tokens/rank of 10,016,064. Confirmed by micro-repro E0 (below) | prefill `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` (one registration) |
| c44e | identical rerun ended at warm-up (sent 488 / completed 487, 0 MAF) | the node hold job's script was `sleep 86400`; raising the job's time limit did not extend it | hold scripts `exec sleep infinity` (see `cluster-preemption`) |

### Phase 2 (2026-10-10): relax, then step back (debug rounds R007-R027)

| step | what | outcome | evidence |
|---|---|---|---|
| E0 (micro-repro, no model, 1 GPU) | 24 GiB pool in 4 chunks: `dev(base)+off` read in chunk 1/2 -> "Memory access fault ... Reason: Unknown" (production text); per-chunk translation OK; single registration OK. At production size (420 GiB): default chunk 256 -> fault at boundary+4096, rc 134; `CHUNK_GB=512` -> one registration OK (50.9 s), reads at 0 / 200 / 300 / 419.999 GiB correct | H1 confirmed | experiment |
| debug-agent smoke | ROCm debug agent names the faulting kernel (`kernel_code_entry`) on a deliberate OOB store, eager and graph replay; lean mode overhead 0.95-1.02x, full mode 4.3x | lean agent ON in E rounds (later turned off in passing rounds) | experiment |
| v0.5.19 sanity on a second node | decode RCCL init failed 4/4 (`hipIpcGetMemHandle failed: invalid argument`) with the prefill up; decode-solo passed | same-node PID collision (ROCr `@hsa<pid>` socket); fixes: legacy IPC on both legs (pass) or `--pid host` (pass) | experiment; details in `samenode-pid-collision` |
| e2b (node A) | decode `scheduler_input_port ... not available` deterministically | fixed ports inside the ephemeral range 32768-60999 collided with the first leg's ephemeral sockets -> all fixed ports < 30000 | experiment + `ss -ltn` |
| e2b2 / e1a | v0.5.21 + legacy IPC: KV import `hipIpcOpenMemHandle ... 201 invalid device context` | CLR same-PID guard on import (code read `hip_memory.cpp:3357/3381`, PID-1/PID-1 two-container test -> 201 in both IPC modes); `--pid host` is denied by the cluster's docker authorization plugin -> decode PID offset 30000 | experiment + code read |
| te_pair (Mooncake pair test) | an interior (non-allocation-base) registered region is written (ptr - base) bytes low, silently | known upstream: Mooncake PR #4340; image rebuilt with it; in the passing rounds a REGBASE log showed `interior=0`, so this config does not trigger it | experiment |
| **e1c** | E1 relaxed, C40 | **PASS**: 4174 ok / 2 err; 168,389 tok/s (21,049/GPU); TTFT p50 2.85 / p90 11.6 / p95 17.6 s; ITL p50 13.2 ms; GPU hit 0.944 | experiment |
| **e2b4** | E1 + {hicache-size 450 + CHUNK_GB=512, decode mem 0.95, C44} (fused indexer still off) | **PASS**: 4138 ok / 1 err; 162,774 tok/s (20,347/GPU); TTFT p50 5.41 / p95 30.5 s; ITL p50 14.0 ms; host pool crossed the H1 boundary (~61 %) and reached ~100 % with MAF 0 | experiment |
| **e2c** | E2 target (= e2b4 + fused DSA indexer ON) | **PASS**: 4179 ok / 2 err; 164,194 tok/s (20,524/GPU); TTFT p50 4.63 / p90 19.95 / p95 28.65 s; ITL p50 14.7 / p95 21.6 ms; both legs MAF / Traceback / KV-fail / 201 = 0 | experiment |

### Throughput comparisons (read with S8)

| label | value | reference | delta | conc. | date | status | note |
|---|---|---|---|---|---|---|---|
| e1c vs v0.5.19 reference | 168,389 tok/s (21,049/GPU) | 168,260 (21,032/GPU), v0.5.19, index_share ON, other node | +0.1 % | C40 | 2026-10-10 | kept | both first scored runs on their stack (e1c's earlier bench attempt died after 55 s on a client path bug, before load); relaxed config; not like-for-like |
| e2b4 vs e1c | 162,774 | 168,389 | -3.3 % | C44 vs C40 | 2026-10-10 | kept | three variables changed (pool, decode mem, concurrency); not attributed |
| e2c vs e2b4 (fused indexer ON vs OFF) | 164,194 | 162,774 | +0.9 % | C44 | 2026-10-10 | kept | single samples, not significant; fused ON cut decode KV 2,773,376 -> 2,762,176 tokens/rank |
| e2g A1 (target recipe, fresh stack) vs v0.5.19 reference | 19,640 /chip | 21,032 /chip (fresh) | -6.6 % | C40 | 2026-10-11 | info | bundled with HiCache 450, decode mem 0.95, index_share false and same-node HIP IPC transport |
| e2g A2 (same stack, second run after cache flush) | 22,114 /chip | 21,032 | +5.1 % | C40 | 2026-10-11 | info | warm-stack protocol; 4 warm runs mean 21,853 (spread -0.8 ... +1.2 %); A1 and A2 are the same stack, so the A1 -> A2 gap is run order (fresh vs warm), see `warm-stack-protocol` |
| v0.5.22 vs v0.5.21 image, aggregated TP4 + DP4 attention (teammate) | 32,809 /GPU | 31,605 /GPU | +3.8 % | C48 | 2026-10-19 | info | second-hand; same node, different days (an earlier v0.5.21 run vs the PR's example kit) |

Noise band: not measured for the phase-2 rounds (one run per config). For the warm protocol the four warm runs
spread -0.8 ... +1.2 % around 21,853. The campaign's later noise floor is in `noise-replicates`.

## Environment

Placeholder form; details in `items/env/environment.md`.
- One node, 8 x AMD Instinct MI355X (gfx950), 2 x AMD EPYC 9575F, 2.7 TiB RAM, Ubuntu 24.04, amdgpu 6.14.14.
  Prefill = GPU0-3, decode = GPU4-7, router + etcd on the same host. KV over XGMI via HIP IPC (Mooncake with an RDMA
  device filter that matches nothing -> "Found 0 HCAs").
- `${IMAGE}` = SGLang v0.5.21-based ROCm image + local patches: base `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261008`
  (sglang `0.5.21.dev20261008+g11b1fb21de`, tree `9f5d8712`), aiter `0.1.23.dev183` (`e7d2453f`), torch
  `2.9.1+rocm7.2.0`, triton 3.7.0, ROCm 7.2.0, Mooncake `faae8dd4` + PR #4340 (head `e8062249`) port.
- Old reference: an SGLang v0.5.19-based ROCm image + local patches (same recipe family).
- v0.5.22 work: base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018` (PD example kit) /
  `...-20261020` (our DCP overlay work, sglang overlay from upstream `fda84f80b7` + PR #44322 + local commits).
- Bench client: AgentX via InferenceX `918524ff`, dataset `semianalysisai/cc-traces-weka-062126`.

## Watch out

- **A wedge with idle GPUs and no error is a scheduler-loop block.** `py-spy dump` the scheduler main thread first;
  any telemetry send inside the scheduler loop must be best-effort / non-blocking.
- **Dropping inherited mounts on a version bump**: classify each one; one of five dropped mounts was a live fix.
- **A knob named in a recipe is not a knob applied.** The v0.5.19 recipe named `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`
  in a generic `EXTRA_ENV` that the engine launcher never read; the "proven" run's docker command had 0 matches.
  Diff the new launch against the proven run's *live* command / `server_args`, not its README.
- **"The old version was fine" can be luck.** H1 was latent in v0.5.19 (same code; the old runs never filled the
  pool past chunk 0); the PID collisions passed on v0.5.19 by PID-layout luck.
- **Prepared fixes are not evidence.** The first R003 hypothesis was weakened (the logged batch had M=2174, outside
  the hand config); only the repro sweep found M=256 as the trigger.
- **Wrong turns logged in this campaign:** legacy IPC on one leg only (mode must match on both legs); suspecting the
  ROCm debug agent for the 201 (excluded: 201 with the agent off); suspecting the v0.5.21 HIP runtime (refuted:
  HIP/ROCr libraries byte-identical across the images); "warm-up slower because fused indexer off" (weakened by
  per-batch data).
- **Renamed / split CLI flags become ambiguous prefixes.** v0.5.22 split `--cuda-graph-max-bs` into `-decode` /
  `-prefill`; argparse prefix matching made the old spelling an error (worker exit code 2) in the project's e2e test.
  Grep all recipes and run the project's e2e tests, not only your benchmark.
- **Validators compare fields that move.** v0.5.21 resolves `--dp-size N --enable-dp-attention` to `attn_dp_size=N,
  dp_size=1`; the harness topology check refused the run until it compared `attn_dp_size`.
- **Simulated acceptance** (`SGLANG_SIMULATE_ACC_LEN=3.61`) was on in every throughput round: garbled smoke text is
  expected and none of these passes certifies correctness (`sim-acceptance-waiver`).
- **Upgrade throughput deltas are confounded**: single runs, different nodes and concurrencies, transport changed
  (HIP IPC vs the reference's configured RDMA, not verified from the reference logs), index_share changed, fresh vs
  warm stack. Mechanism of the first-run penalty: not established.
- **Hold / allocation**: a hold job whose script ends releases the node regardless of its time limit; a full 3600 s
  round takes ~1 h 50 min on a warm node, including 10-30 min of VRAM drain after a 450 GB HiCache round.
- Open: index_share=true never re-tested on v0.5.21 in this migration; no replicates of e2c; no real-acceptance run
  in this migration; upstream ROCm issue for the CLR same-PID guard drafted, not posted.

## Open directions

GLM-5.2 numbers here are priors, not rules.
- Not tried / not isolated: the upgrade's own throughput effect (only confounded single runs: +0.1 % relaxed, -6.6 %
  fresh target); e2b4 moved pool, decode mem and concurrency together (-3.3 %, unattributed); no replicate of e2c;
  index_share=true never re-tested on v0.5.21; which absorb-BMM config field aborts LLVM (waves_per_eu 4 "likely");
  whether same-node HIP IPC vs the reference's RDMA cost throughput (not verified from the reference logs); no
  real-acceptance run in the migration; the CLR same-PID ROCm issue is drafted, not posted.
- Could flip elsewhere (inference): a model without DSA/MTP has no fused-indexer or index_share suspects; a host pool
  under 256 GiB per rank never crosses the H1 boundary; cross-node legs avoid the same-node PID / port / IPC faults;
  a small bump with no new faults may not repay the E1/E2 overhead (step 0 decides).
- If the migration stalls (E1 itself does not pass, or faults keep stacking): stay on the pinned old image and carry
  only the needed new code as a read-only overlay (`runtime-patch-delivery`, `image-provenance`), change the
  deployment shape to drop the colliding resources (`shape-same-vs-cross-node`, `same-node-colocation`), and drive
  the faults with `debug-loop`; judge throughput afterwards with `warm-stack-protocol` / `noise-replicates`.
- Cheap analysis before a GPU run on a new model / version:
  - Code (LSP / serena): `kv_events_publisher.py` `emit_kv_metrics` and `ipc_channels.py` (any blocking send in the
    scheduler loop); `rocm_absorb_q_bmm` / `_absorb_bmm_config` (hand-tuned kernel configs new in this version);
    `pool_host/common.py` `alloc_mmap` / `_cuda_host_register` (chunked host registration); the CLI parser for split
    flags (Infera `_rename_cuda_graph_max_bs`); `patch_deepseek_v2_pp_embed_dim` if PP > 2.
  - Upstream: diff the changelog; search for the GLM-5.2 cases (sglang PR #46820 non-blocking KV-metrics send,
    Mooncake PR #4340 interior registration, index_share PR #45483, Infera PR #210 v0.5.22 port) and for your own
    local patches (four had landed upstream: #32196, #41395, #41756, #37152).
  - Logs: the old run's live docker command / `server_args` vs the new rendered one; census greps; eager-NCCL count.
  - Decision: a micro-repro reproducing the production signature is decisive for a fix; a clean patch-status table
    plus an unchanged live-config diff makes the relaxed E1 round optional (inference).

## Mechanism (evidenced)

- Blocking metrics PUSH (c44a): code read + py-spy + CPU unit test (failing first): a blocking `send` on a ZMQ PUSH
  socket whose peer never binds blocks once the send queue fills (SNDHWM 4 in the test), stalling the scheduler.
- Absorb-BMM abort (c44b): repro sweep; the hand config at M=256 (BLOCK_M 64, BLOCK_N 128, num_warps 4,
  num_stages 2, waves_per_eu 4) aborts LLVM; which field triggers it was not isolated (waves_per_eu 4 is the only
  tested value > 2, "likely", not proven).
- Chunked host registration (c44d): code read + E0 micro-repro (fault exactly at the chunk boundary, fix verified at
  420 GiB). Later chunk device aliases lie *below* earlier ones (host VA != device VA), so base+offset is unmapped.
- index_share decode MAF (c44c): association (eager-collective counter) + v0.5.19 history (ON faulted 5/5, OFF 13 h
  33 min clean); mechanism on v0.5.21 not established in this campaign.

## Sub-items

### S1. The E1 relaxed / E2 target pair

Design rule: each relaxation maps to exactly one hypothesis, so a passing E1 removes several suspects at once and a
failing step back localizes one group.

| hypothesis | E1 relaxed | E2 target | group it was restored in |
|---|---|---|---|
| H1 host pool registration | `--hicache-ratio 1.5`, no `--hicache-size` (~153.81 GB/rank, one registration) | `--hicache-size 450` + `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` | e2b4 |
| H2 index_share | false | false (not restored) | never |
| H3 fused DSA indexer | off (`--no-enable-dsa-fused-indexer` + `SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER=1`) | default ON | e2c |
| H8 decode headroom | `--mem-fraction-static 0.85` | 0.95 | e2b4 |
| load | C40 | C44 | e2b4 |

Path actually taken: e1c pass -> e2b4 pass -> e2c pass (3 benchmark runs). The launcher emits both ratio and size;
size wins when > 0. The census verifies that the intended side of each knob reached the process (S4).

### S2. The five phase-1 failures

See the phase-1 table in Result. Class lessons: two were new-version regressions in code paths that were unchanged
in the old version's call (blocking send already existed in v0.5.19, but v0.5.19 runs had the non-blocking mount;
the absorb-BMM hand config was new in v0.5.21); two were latent bugs that the new target config exercised for the
first time (H1 pool size, index_share under sustained load); one was pure operations (hold expiry).

### S3. No-model micro-repros with predicted arms

| repro | control | trigger | fix | result |
|---|---|---|---|---|
| KV-metrics PUSH (CPU container, 100 sends, unbound PUSH, SNDHWM 4) | - | stock file: BLOCKED > 10 s | patched file: returned + one warning | as predicted |
| absorb-BMM (GLM-5.2 dims H 64, K 192, N 512; M in 1..256 and 2174; one process per case, cold triton cache) | aiter default config: OK at all M | hand config M=256: rc 134, production assertion | config None | as predicted at the second attempt (first attempt blocked by a driver teardown) |
| H1 chunked host registration (sglang's own `alloc_mmap` + `_cuda_host_register`, tiny triton read kernel, one child process per case so a GPU fault cannot kill the run) | single registration: all OK | chunked: `dev(base)+off` in chunk >= 1 -> MAF | `CHUNK_GB=512` at 420 GiB: OK | as predicted |
| PID-guard pair (two containers, exporter / importer PIDs) | `--pid host`: rc 0 | PID 1 == PID 1: 201 (both IPC modes) | decode PID offset 30000: rc 0, data OK | as predicted |
| IPC socket squat (`\0hsa<pid>` pre-bound) | rc 0 | pre-bind: "invalid argument" | legacy IPC: rc 0 | as predicted |
| Mooncake te_pair (8 per-layer regions + 1 interior region) | per-layer regions correct | interior region written (ptr - base) bytes low | Mooncake PR #4340: interior correct | as predicted |

Rule: write the predicted outcome of each arm in the ledger *before* running; a repro whose arms do not discriminate
does not justify a fix.

### S4. Always-on diagnostics and hard-stop gates

Every E-round carried, and the pipeline hard-stopped on:
- census of server logs (via `strings`): `Memory access fault`, `kernel_code_entry`, OOM, non-health-check
  Traceback (health-check `TimeoutError` during bring-up is benign and counted separately) -> stop;
- scheduler rank PIDs of the two legs disjoint (else stop before smoke): e1c prefill [968 1112 1258 1413] vs decode
  [30968 31107 31254 31407];
- not gated but read by eye: 4 x `Found 0 HCAs` and HIP transport x4 per leg, `fused idx ON` count (E1 0 / E2 4),
  host pool lines (`450.00 GB` x4 in E2), `CHUNK_GB` env present only in E2, REGBASE `interior=0`;
- decode eager-fallback counter: `NCCL INFO` lines after the last CUDA-graph capture and after "fired up"; want 0
  (c44c with index_share true ~17.8k per rank);
- live-config audit: `server_args` and container env vs the config (`AUDIT PASS`), exit 1 on any mismatch;
- smoke through the router (garbled text expected under simulated acceptance; it proves the KV moved);
- watchdog every 10 min; lean ROCm debug agent when a MAF needs a kernel name (it was off in the passing rounds).

Lesson: encode every past failure signature as an automatic check so a regression is caught at bring-up, not after an
hour of benchmarking.

### S5. Re-cutting the image and the runtime mounts

- Image recipe (v0.5.21): base pinned by tag and digest; GLM-5.2 DSA patches re-cut (`dsa_page_table_rows.diff`,
  NextN fused-shared-experts arch fix, prefill non-final-chunk wait-event); dropped the patches already upstream
  (sglang #32196, #41395, #41756, #37152); Mooncake built from `faae8dd4` with a hand-rebased port of PR #4340
  (`git apply --check` + source/artifact assertions in the build script); router conflict markers from a rebase
  resolved (PD DP-rank affinity ported onto the new `pick_targets` API).
- Verify scripts run inside the built image and print `fail=0`: patch markers present, loaded Mooncake
  `engine*.so` sha256 as expected (both legs must run the same Mooncake build: PR #4340 changes the IPC handle
  payload from 64 B to 72 B for offset handles).
- The v0.5.21 base's Mooncake had no `MOONCAKE_DISABLE_HIP_DMABUF` / `MC_DISABLE_HIP` and a new `MC_USE_HIP_IPC`:
  re-check transport env names on every base bump.
- Runtime mounts on both legs (read-only bind mounts of whole files, each with a diff against the image's file):
  KV-metrics non-blocking send, absorb-BMM default config, and a diagnostic-only REGBASE log in Mooncake `conn.py`.

### S6. Read-only overlays on a pinned image (v0.5.22 phase)

For the v0.5.22 DCP work the modified SGLang was delivered as a `git archive` of the branch's `python/` directory,
mounted read-only over the image's `.../sglang/python/sglang` on **both** legs, on a pinned upstream base image (+
Mooncake #4340). The branch = upstream `fda84f80b7` + PR #44322 merge + local commits; each run records the overlay
sha. Gotcha: `cd /tmp` before `import sglang`, otherwise a source tree in the working directory can shadow the
overlay. Never mount single files on top of a whole-branch overlay (silent revert; see `runtime-patch-delivery`).

### S7. v0.5.22 port notes (second-hand)

From Infera PR #210 (PD example, v0.5.18 -> v0.5.22 base) and the reference campaign's e2e notes:
- `--cuda-graph-max-bs` split into `--cuda-graph-max-bs-decode` / `--cuda-graph-max-bs-prefill`; the old spelling is
  an ambiguous argparse prefix -> worker exit 2. Infera's `args.py` shim `_rename_cuda_graph_max_bs` rewrites it to
  `-decode` when the running SGLang lacks the exact flag; v0.5.22 also accepts `--cuda-graph-bs-decode <list>`.
- `patch_deepseek_v2_pp_embed_dim`: the model sized a GEMM-output allocator from `embed_tokens`, a missing layer on
  middle pipeline stages, so `--pp-size > 2` failed to load; uses `config.hidden_size`.
- The Responses shim sets `supports_inline_system = False` (read by v0.5.22).
- Mooncake build needs yalantinglibs from its pinned submodule (the v0.5.22 base no longer ships it).
- A patch status file records, for every local patch, baked / already upstream / not needed, each re-verified in a
  throwaway container of the base.
- (Own patch inventory, not the PR:) the KV-metrics non-blocking (S01) and absorb-BMM default-config (S02)
  workarounds are baked into the later v0.5.22-based image used by the best stack, so no runtime mount is needed there.
- Known issues listed there: custom all-reduce garbling (~30 % of GSM8K answers at concurrency 64 under DP attention
  + decode graphs -> `--disable-custom-all-reduce`), `MC_MAX_MR_SIZE=1 GiB` for ionic, an open prefill MAF, PP4
  single long cold prompt slower (66k tokens 37.5 s vs 14.2 s), slow VRAM release 10-65 min with HiCache.

### S8. Judging the upgrade's throughput

The upgrade was never isolated. What exists: relaxed v0.5.21 = v0.5.19 reference at C40 (+0.1 %, fresh vs fresh,
different index_share and node); the v0.5.21 target recipe's first run was -6.6 % vs the v0.5.19 fresh reference and
its warm second run +5.1 % (same stack, only the run order differs: fresh 19,640 vs warm 21,681-22,114 /chip here;
campaign-wide fresh runs were ~8-13 % slower, see `warm-stack-protocol`; mechanism of the first-run penalty not
established). To measure an
upgrade on a new model: same node, same concurrency, same transport, same model overrides, same protocol (both fresh
or both warm), >= 2 replicates per side, and judge by qps / ISL / TTFT / TPOT and stage histograms, not the score
alone.

## Sources

- Pack-up "same-node v0.5.21 AgentX C44 target pass" (2026-10-10): README, notes (A1-A7, B, C, D), REPRODUCE §0-4,
  environment, results/SUMMARY, patches/README, analysis/working_process R001-R027, spec/PLAN v2, harness RUNBOOK v2
  §5-6, configs E1-relaxed / E2-target, pipeline script, runtime-mount diffs, diag repro scripts.
- Pack-up "same-node v0.5.21 AgentX C40 22,114 warm-stack" (2026-10-12): README (result table, warm-stack protocol),
  analysis/PLAN v2, environment, harness RUNBOOK §0.
- Handoff "1P1D P4D4 tuning 21.0k -> 25.5k" (2026-10-22): §3 measured path, §4 evidence.
- Patch inventory (2026-10-27): INDEX S01/S02, PR_STATUS (sglang #46820).
- DCP-on-PD pack-up (2026-10-22): REPRODUCE §0.4, RUN_BEST_DCP §4-5, environment "sglang source actually run".
- Second-hand notes: mixed v0.5.22 correctness README ("e2e upgrade regression", example performance alignment);
  Infera PR #210 body (Changes, Validation, Known issues).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/absorb-bmm-default-config.patch` (unreleased historical overlay, diff or raw log).
- `items/code/kv-metrics-noblock.patch` (unreleased historical overlay, diff or raw log).

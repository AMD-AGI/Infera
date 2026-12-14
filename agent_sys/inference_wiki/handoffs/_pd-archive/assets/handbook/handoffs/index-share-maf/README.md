# Case: index_share decode memory access fault

## Purpose

This is a correctness/stability case study. With GLM-5.2's model-config switch
`index_share_for_mtp_iteration=true` (reuse the DSA indexer top-k across EAGLE MTP draft steps; it is the model
default in `config.json`), the PD **decode** worker died non-deterministically, 6-100 min into sustained AgentX load (most faults at 23-71 min),
with

```
Memory access fault by GPU node-N (Agent handle: ...) on address 0x....00000. Reason: Unknown.
Fatal Python error: Aborted
```

and nothing else: no kernel name, no `HSA_STATUS`, no `hipError`. The surviving DP ranks die ~10 min later on the
NCCL/RCCL collective watchdog, followed by Mooncake retry errors; those are consequences, not causes.

The fault was first worked around (switch off, months of runs with it off), then root-caused on 2026-10-20 with a
fault-localization ladder (knob bisect across nodes -> ROCm debug agent names the kernel and pc -> SGPR map from the
code-object disassembly -> call-site guards armed before CUDA-graph capture with synchronous checks on eager calls ->
batch/metadata dump). Root cause (code read + experiment): a PD decode batch without a DSA seed forces every DP rank
into **eager** drafting; on an **IDLE (DP-padding) rank** the eager draft step ran under a forward context whose
attention backend had not been re-initialized for that batch, so the DSA indexer consumed the `forward_metadata` of an
earlier real batch (stale per-batch max lengths 3,804..470,995 in the guard records, e.g. 19,238 in dbge4a and
104,740 in dbge5a) and ranked 2048-wide dummy logits with them; the
`coop_topk_kernel` (no row-bound check) read past the score buffer -> MAF when the next page was unmapped, a silent
over-read otherwise. Fix: an additive 2-import + 4-line change in `EagerRunner._execute_idle` (also init the active
forward-context backend). With the fix: 0 MAF in A1+A2 on three nodes (C56, A1+A2 = 2 x 3600 s of bench each; ~170 min wall on idxf1a).

Transferability: **[arch:DSA+MTP, method agnostic]**. The specific bug needs DP attention + EAGLE v2 drafting +
a sparse-attention indexer whose k-only path trusts metadata lengths (SGLang v0.5.21-era code). The pattern is
general: **idle / DP-padding ranks still run model code, and any per-step backend they read must be re-initialized
for the backend actually in the forward context**; forced eager fallbacks (a graph-incompatible batch min-reduced
over DP) are where such stale-state paths get exercised.

Takeaway for a new model: (1) resolve every model-config default to its runtime effect (index_share was ON by
default and hid for hours as "same config"); (2) a speculative-decode + sparse-attention + DP-attention stack needs a
>1.5 h soak at load before you trust it, counted as faults per hour per variant; (3) if a feature faults, bisect the
knob across nodes, then name the kernel with the ROCm debug agent rather than trusting the async host stack; (4) fix
the idle path instead of shipping the feature off if the feature matters, and record that the kernel itself still
has no bound check.

## Tree position

- Parent handoff: `correctness` (Correctness under performance tuning). Ancestors: `correctness` -> `root`.
- Child handoffs: none.
- Sub-items covered inline (no inline sub-nodes in the tree; these are the atoms of this case): the v0.5.19 fault
  record and the off-workaround; the rejected negative-length hypothesis; the upstream-status check; the v0.5.21
  one-variable decision (c44c -> c44d); the 2026-10-20 knob bisect; kernel naming and SGPR map; guard blind spots;
  the root-cause chain; the fix and its validation; the upstream PR disposition (see "Sub-items").
- Cross-links (edges from tree.final.json):
  - `unblocks -> index-share-for-mtp` (the throughput knob; it could be re-enabled only after this fix).
  - `method -> gpu-fault-localization` (the generic localization ladder; this case is its worked example).
- Incoming: `index-share-for-mtp` has `unblocked-by -> index-share-maf`; `case-crossnode-g3x1` has
  `exercised -> index-share-maf` (the cross-node baseline ran index_share true + this fix).
- Related (not edges): `idle-padding-rank-faults` (the repeated idle-rank fault pattern), `unresolved-faults`.

## How to run

A soak is costly (GPU hours per variant), so start with the cheap analysis in `## Open directions` (read the idle
draft path, search the upstream PRs, count eager fallbacks); it may show the fix is already present or the path is
not exercised. Then apply the feature on both legs, soak it at full bench length, and if the decode faults, run the
localization ladder below and validate the fix with the fix as the only change. `items/command` has the launch flags,
the bisect chain, the read-out greps (fault, debug agent, guards, eager counters), the fix application and the pass
rule (subcommands `print|fault|agent|disasm|guards|fix|validate|health|bisect`). Treat the steps and the pass rule as
the minimum bar that worked for GLM-5.2, not a checklist to polish; adapt them to the model.

### Knobs

| knob | where | meaning |
|---|---|---|
| `--json-model-override-args '{"index_share_for_mtp_iteration": true}'` (or `false`) | both legs (keep equal on prefill and decode) | the feature under test; GLM-5.2 `config.json` default is `true`, so an empty override `{}` = ON |
| fix: `EagerRunner._execute_idle` also calls `init_forward_metadata` on `get_attn_backend()` when it is a different object than `model_runner.attn_backend` | decode image, `python/sglang/srt/model_executor/runner/eager_runner.py` | `items/code/idlefix-eager-runner.patch` (vs upstream main 93088901). Upstream: equivalent earlier PR sgl-project/sglang #45156 (open as of 2026-10-27); our #45483 closed as its duplicate |
| `HSA_TOOLS_LIB=/opt/rocm/lib/librocm-debug-agent.so.2 HSA_ENABLE_DEBUG=1 ROCM_DEBUG_AGENT_OPTIONS=--disable-linux-signals` | decode env only, diagnosis rounds | ROCm debug agent "lean": at the fault prints each stopped wave (`pc=... <kernel> (stopped, reason: MEMORY_VIOLATION)`), SGPR/VGPR dump, disassembly. Overhead ~1.00x in an earlier microbenchmark validation (matmul, tiny launches, graph replay; 4.3x with `--precise-memory --all`); multi-GPU RCCL / IPC / Mooncake interaction not tested there |
| call-site top-k guard (kit-local, env `TOPK_GUARD` = off / count / mask in this handoff's naming) | decode, mounted over the `sgl_kernel` top-k wrapper | counts rows with `row_start + length > score width` or `length < 0`; v2+ checks **eager** calls synchronously before launch and logs the Python stack; v3 dumps the ForwardBatch + attention metadata and `mask` clamps. See `items/code/topk-call-site-guard.md` |
| seed guard (kit-local, `count`) | decode EAGLE PD seed path | counted `pd_seedless_batches`, `draft_eager`, `draft_iters`, `bad_entries` (out-of-pool seeds) |
| `--disable-custom-all-reduce` | decode | used only as a bisect variable (g4n4); it did not remove the fault |

### Procedure (what we did, in order; reuse it for any rare GPU fault)

0. **Analyse before soaking** (see `## Open directions`): read the idle eager-draft path and the forward-context
   backend it uses, check whether the upstream idle-metadata fix (#45156 or a successor) is already in the image, and
   count eager draft fallbacks in an existing decode log. Name the hypotheses the soak is meant to separate.
1. **Reproduce and rate it.** Run the full AgentX bench (A1 fresh + A2 scored, 3600 s each) with the feature ON;
   grep `Memory access fault` in the decode log; record minutes-into-load per fault. A single clean run proves little
   (one clean ~80 min C40 run on v0.5.19 was a lucky survivor; e2d ran 60 min clean at C40 on v0.5.21).
2. **One-knob bisect across nodes** (`items/command` section B): each round changes one suspect versus the faulting
   config and runs on a different node where possible: chunk size, node, decode custom AR, index_share. A dryrun +
   token-diff of the launch command is a cheap way to confirm only the intended change went in.
3. **Map the device.** The KFD node id in the message is not the HIP device index (on these 8-GPU nodes
   KFD node = HIP index + 2). Read the kernel log (`dmesg`, needs a container with `--cap-add SYSLOG`) for the fault
   class: here UTCL2 client TCP (shader), PERMISSION fault, 2 MiB-aligned pages.
4. **Name the kernel** with the ROCm debug agent on the decode only. Do not trust the host stack at the abort: HIP
   errors are asynchronous (c44c's host stack pointed at `fused_dsa_draft_extend_metadata`, which was not the faulting
   kernel).
5. **Map registers to arguments.** Disassemble the kernel's code object; map SGPRs to the kernel-argument struct
   (here `CoopParams`: input / out / row_starts / lengths pointers, row, `lengths[row]`, `max(len,0)`, row base), and
   compute fault page - input base. Here: row 0, len 60,314 / 99,462, fault at input + 47,616 B / 45,056 B => the
   score buffer ended < ~46 KB after its start while the kernel scanned 60k-99k floats. A paged-path score row is
   1,048,704 floats (4 MiB), so the fault could only come from a narrow (2048-wide) score buffer, i.e. the k-only path.
6. **Guard at the choke point, armed before capture, synchronous on eager.** A guard that is allocated lazily after
   CUDA-graph capture, or that reports through a periodic logger, is blind to the call that kills the process (four
   guard versions saw nothing). The working guard: counters allocated at `Indexer.__init__`, eager calls checked
   synchronously before the kernel launch with the Python stack, then a `mask` mode that clamps and dumps the batch.
7. **Read the batch dump** (every dumped batch `ForwardMode.IDLE`, bs 1-5, `seq_lens` all 1; e.g. dbge5a bs 2,
   `seq_lens [1,1]`, attention metadata `cache_seqlens [104740]`) and walk the
   code from the dump to the stale state (root-cause chain below).
8. **Fix the root cause, not the kernel input only;** validate with the fix as the only change vs the faulting config:
   full A1+A2 with 0 MAF, then replicate on two more nodes.

Decision rule used: pass = full A1+A2 at C56 with 0 decode MAF, index_share true, fix the only change; replicate on
>= 2 more nodes. Performance is judged separately (`index-share-for-mtp`).

## Result

GLM-5.2 MXFP4, MI355X, PD 1P1D. "MAF" = decode `Memory access fault` count from a grep of the decode log. Scores are
tok/s/chip (`request_metrics.throughput.per_gpu.total_tput_tps`); correctness waived by simulated acceptance
(`SGLANG_SIMULATE_ACC_LEN=3.61`) in every scored round. Run labels: g4n* = 2026-10-20 bisect rounds,
dbge* = debug rounds, idxf1* = fix validation rounds, c44*/e2* = 2026-10-09/10 v0.5.21 bring-up rounds.

### v0.5.19 (2026-09-18..19), cross-node P4D4 TP4/DP4 DPA and a parallel session of ours on P8D8 TP8/DP8 (same image and cluster), tilelang DSA

| run(s) | index_share | custom AR | outcome | evidence |
|---|---|---|---|---|
| ours x5 (TP4) | on | varies | 4 faults at 32 / 39 / 54 / 71 min of sustained load | experiment |
| parallel session of ours (P8D8 TP8/DP8, same image and cluster) | on | on | fault at 1 h 26 min after ready (~40 min into C80 load) | experiment |
| ours t2e (TP4) | off | on | 4 h 36 min, 0 faults | experiment |
| ours t2f (TP4) | off | off | 3 h 39 min (running at write-up), 0 faults | experiment |
| parallel session of ours (P8D8 TP8/DP8, same image and cluster) | off | on | 3 h 19 min (running), 0 faults | experiment |
| total | | | **5 faults ON vs 0 faults in ~11.5 accumulated h OFF**; P8D8 sweep of record later 13 h 33 min clean OFF | correlational |

Cost of switching it off then: ~0.3 % (19,513 vs 19,575 tok/s/chip, TP8 C80, parallel session of ours (P8D8 TP8/DP8, same image and cluster), inside noise; experiment, n = 1).

### v0.5.21 bring-up (2026-10-09/10), same-node P4D4 TP4/DP4 DPA, KV over HIP IPC

| run | change | outcome |
|---|---|---|
| c44c | index_share true | decode MAF 6 min into profiling (KFD node-9 = HIP 7 = decode DP3); ~5,900 eager NCCL collectives per decode rank in those 6 min |
| c44d / c44e / e1c / e2b4 / e2c | index_share false (only change for c44d) | 0 decode MAF; 0 eager collectives in c44d/c44e. Kept false ("R004", not proven causal, one fault sample) |
| e2d | index_share true, C40, + debug agent + seed guard count | 60 min clean, 0 MAF; 21,383 vs 21,696 (false, R030) = -1.4 % single runs (both in an unexplained fast time window; a later exact replicate of the 21,696 config gave 19,640, R048); seed `bad_entries` 0 in ~1.24 M rows; draft eager ~4.4 % of draft iterations |

### 2026-10-20 bisect, diagnosis and fix (same-node P4D4, v0.5.21 image, C56, OffloaderV2 G4K1 prefill, GTT HiCache 260 GB/rank, decode custom AR on)

| round | node | change vs g4n1 | index_share | fix | outcome |
|---|---|---|---|---|---|
| g4n2 | node-B | chunk 65536 | true | no | MAF ~30 min into A1 |
| g4n2b | node-B | = g4n2 | true | no | MAF ~36 min into A1 |
| g4n1 | node-A | (new-rule baseline) | true | no | A1 21,671; MAF ~43 min into A2 |
| g4n4 | node-B | decode custom AR off | true | no | MAF ~30 min into A1 |
| g4n3 | node-A | index_share false | false | no | A1+A2 clean; A1 20,331, A2 22,045 |
| g4n3b | node-B | = g4n3 | false | no | A1+A2 clean; A1 19,933, A2 21,044 |
| dbge1a / dbge1b | A / B | + debug agent + seed guard count | true | no | MAF (A1 +23 min / ~70 min); both: `coop_topk_kernel<2048,12,4096,1024>` pc +700; seed bad_entries 0 |
| dbge2a-2e, dbge3a/3b | A / B | indexer guards v1-v4, call-site guard v1 | true | no | stopped: guards blind (lazy allocation after capture / async logger) |
| dbge4a | node-A | indexer guard v5 + call-site guard v2 (sync eager check) | true | no | 1 BAD k-only call (len 19,238 in a 2048-wide row) -> MAF 1 s later, same pc |
| dbge4b | node-B | = dbge4a | true | no | 4 BAD without MAF, then 2 BAD + MAF 1 s after operator stop |
| dbge5a / dbge5b | A / B | call-site guard v3 mask (clamp + dump) | true | no | 12 / 24 BAD clamped, 0 MAF; dumps = IDLE batches with stale metadata |
| dbge6a | node-A | dbge5a guards in count mode + **fix** | true | yes | full A1, 0 BAD, 0 MAF; A1 21,189 (with agent + guards, not comparable) |
| **idxf1a** | node-A | g4n1 + **fix only** | true | yes | **A1+A2 0 MAF**; A1 20,530, **A2 21,814** |
| **idxf1b** | node-C | = idxf1a | true | yes | A1+A2 0 MAF; A1 21,243, **A2 21,538** |
| **idxf1c** | node-D | = idxf1a | true | yes | A1+A2 0 MAF; A1 21,291, **A2 20,516** |

Summary: 8 faulting rounds without the fix (g4n2, g4n2b, g4n1, g4n4, dbge1a, dbge1b, dbge4a, dbge4b); 4 fixed rounds
with 0 MAF (dbge6a A1; idxf1a/b/c A1+A2). Fixed baseline at C56 A2, n = 3 on 3 nodes: 21,814 / 21,538 / 20,516, mean
**21,289**, range -3.6..+2.5 %. idx true + fix vs idx false on the same node: 21,814 vs 22,045 (-1.0 %, n = 1 each) —
not a performance claim. A later TPOT analysis found idx false (g4n3) on the same per-step-cost curve as idx true
(no measurable per-step gain at that granularity, same-node C56). The fix then became part of every later baseline
(cross-node g3x1 and the llr stacks ran index_share true); the throughput value of the knob is in
`index-share-for-mtp` (on the reproduced 4+4 kit: llr3 +0.9 %, TPOT -3.4 %, one run, image provenance of the fix in
that kit not recorded in the sources read).

Evidence class: fault counts and the fixed rounds = experiment; root-cause chain = code read tied to experiment
(debug agent, guard record with stack, batch dump); v0.5.19 TP8 rows = parallel-session experiment (not re-read here). Fault-free windows are finite
(~170 min of bench per idxf1 round): a fault that stops may only have become rarer.

## Mechanism (evidenced)

Root-cause chain (file:line in the image tree = sglang `9f5d8712` + image-local diff; same idle path present at
upstream main `16eb87c06f`, `_execute_idle` body unchanged at `93088901`, code read):

1. index_share and the PD seed: a PD decode batch without a DSA seed sets `EagleDraftInput.cuda_graph_compatible =
   False` (`speculative/eagle_worker_v2.py:1033`, `:1228`). That bit is min-reduced over DP
   (`managers/scheduler_components/dp_attn.py:54-70`), so **every DP rank drafts eagerly**. With index_share off it is
   never False. In our PD every newly admitted request is seedless (prefill without EAGLE at that time), so this
   happens routinely (dbge6a DP0: 1,360 seedless batches, 3,653 eager drafts / 83,297 draft iterations).
2. An IDLE DP rank drafts eagerly: `draft()` skips `draft_attn_backend.init_forward_metadata` for idle
   (`eagle_worker_v2.py:651-659`); `_draft_forward_idle` (`:869`) runs each step under
   `ForwardContext(attn_backend=draft_attn_backend.attn_backends[i])`.
3. `EagerRunner._execute_idle` (`model_executor/runner/eager_runner.py:452-463`) re-initializes
   `model_runner.attn_backend`, which for the draft runner is the **draft-extend** backend, not `attn_backends[i]`.
4. The DSA indexer reads `get_attn_backend()` (`forward_context.py:66`) = `attn_backends[i]` with the
   `forward_metadata` of an earlier real batch. `_should_skip_logits_computation` (`dsa_indexer.py:825`) sees IDLE with
   `seq_lens_cpu` max 1 <= 2048 -> `_forward_cuda_k_only` (`:1745`) ranks `index_topk`(2048)-wide dummy logits with the
   stale lengths -> `sgl::dsa_topk::coop_topk_kernel<2048,12,4096,1024>` scans past the row.

Rejected on the way (keep for a new model): (a) "DP-padded negative length read as uint32" — the site lives only in
the top-k v2 kernel gated by `SGLANG_OPT_USE_TOPK_V2` (false on ROCm per #30506), already clamped (#30378): check the
gate before adopting a mechanism; (b) "the decode reads past the seed" (out-of-pool seed) — the triton decode consumer
-1-pads and asserts, and the seed guard counted 0 bad entries; (c) chunk size, node, custom AR — bisected away. On v0.5.19, "custom all-reduce is the cause" and "the image layer is the cause" were each
asserted after a single surviving config difference and refuted by the next run: a single surviving difference is a
candidate, not a cause.

Not established: why the indexer guard v4 counters stayed frozen in serving; whether other runners/paths read a
forward-context backend that is not re-initialized (only `_execute_idle` was changed and audited); the cost of the
extra `init_forward_metadata` per idle draft step. The kernel still has no `row_start + length <= width` check; the fix
removes the bad input, not the missing check.

## Sub-items

- **Upstream status check (v0.5.19, 2026-09-19).** Per-file `git log a9fb1c3238..origin/main` over the five DSA hazard
  files = 0 commits (blob-identical to main `5d703de9e4`), so "upgrade the image" would have inherited nothing.
  Candidate fix #38575 faulted identically for the reporter of issue #39517; #36714 (PD DSA seed remap enabled for HIP)
  was accuracy-validated on gfx942 only, gfx950 for speed only. Issues #39517 and #37648 were open; #39517 is a
  different signature (names a kernel and `HSA_STATUS_ERROR_MEMORY_FAULT`; ours named neither). Lesson: diff the
  hazard files against upstream and check on which hardware the enabling PR was validated.
- **The v0.5.21 decision (R004).** One sample (c44c) + v0.5.19 history -> index_share false as a one-variable change;
  correct as a workaround, explicitly "not proven causal". The eager-collective count (~5,900 per rank in 6 min vs 0)
  is a cheap health metric: count eager fallbacks after "server fired up".
- **Workaround vs fix.** The ON-vs-OFF throughput delta was ~0.3 % (parallel session of ours, P8D8 TP8/DP8, v0.5.19, experiment), -1.4 % for ON (e2d, v0.5.21) and
  +0.9 % for ON (llr3, later 4+4 kit), all single runs inside noise; the off-switch was
  carried for a month; the 2026-10-20 brief explicitly made a config workaround NOT the deliverable because
  index_share matters for decode ITL.
- **Guard blind spots** (from the debug notes): v1 logged eager calls only (serving calls are graph replays); v2
  allocated its device counter lazily at the first eager call, after the serving graphs were captured; v3 instrumented
  only the paged path; v4 counters frozen (not explained); call-site v1 lost the faulting call because its logger
  flushes every 60 s. Rule: exist before graph capture, report synchronously on eager calls.
- **Upstream PR disposition.** Our additive fix was filed as sgl-project/sglang #45483 (2026-10-21); on 2026-10-27 an
  earlier, broader equivalent (#45156, initializes idle metadata on the backend actually used) was found; #45483 was
  closed as duplicate and the AMD evidence posted on #45156 (open, awaiting CI then). The port to main `93088901` was
  compile-checked only, never run.
- **Correction recorded by the debug notes.** "dbge4b: 4 BAD, no MAF" in the first report was wrong: the run also
  faulted 1 s after the operator stop. "A BAD call does not always fault" still holds (the 12:13 calls).

## Environment

See `items/env/environment.md`. Short form: 8 x MI355X (gfx950) per node; PD 1P1D P4D4, prefill GPUs 0-3 / decode
GPUs 4-7 on one node (2026-10-20 rounds) or cross-node (v0.5.19); TP4/DP4 with DP attention on both legs; EAGLE
5/1/6 on decode, simulated acceptance 3.61; `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches; sglang
`9f5d8712`, 2 commits after `11b1fb21de`, plus an image-local diff); triton DSA backends; Mooncake KV transfer;
AgentX C56 3600 s A1 fresh + A2 scored. v0.5.19 rounds: sglang `0.5.19.dev20260917+ga9fb1c3238`, tilelang DSA,
`--dsa-topk-backend sgl-kernel`, `SGLANG_OPT_USE_TOPK_V2=false`, `SGLANG_DSA_FUSE_TOPK` default True.

## Watch out

- Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`) was on in every scored round: these runs say nothing about
  output correctness. "0 MAF" is a stability statement only.
- Fault-free windows are finite: idxf1a/b/c = A1+A2 each (~170 min of bench on idxf1a); a fault that stops may only be
  rarer. Quote faults per hour per variant.
- Single runs everywhere for the scores; closed-loop mix differs run to run (ISL 136-138k across idxf1 rounds).
- The async host stack at the abort does not name the faulting kernel; the KFD node id is not the HIP index.
- The model default silently enables index_share (`{}` override = ON). Resolve config values to runtime effect.
- The feature must match on both legs; the kit sets it on both.
- Under DCP decode the idle-rank path is different (a separate DP2xDCP2 idle-rank indexer fault was fixed elsewhere);
  do not assume this fix covers it.
- More in `items/watchout`.

## Open directions

GLM-5.2 results here are priors, not rules.

- Not isolated: why indexer guard v4 counters froze; whether other runners/paths read a forward-context backend that
  is not re-initialized (only `_execute_idle` was changed and audited); the cost of the extra idle
  `init_forward_metadata`. The kernel still lacks a `row_start + length <= width` check (a bound check was not tried).
- Not covered: the DCP decode idle path (a separate DP2xDCP2 idle-rank fault was fixed elsewhere); the upstream #45156
  form was never run by us (our port to main `93088901` was compile-checked only); fault-free windows are ~170 min per
  round, so "fixed" may mean "rarer".
- Could flip (inference): no DP attention (no IDLE padding ranks), drafting that stays graph-compatible (no seedless
  batches), a k-only indexer path that bounds lengths, or an engine where the idle path re-inits the active backend.
  Seedless batches came from a prefill without EAGLE at that time; `prefill-mtp-seed` may remove most of them
  (inference, not measured here).
- If the lever stalls: the throughput value of index_share was inside noise in every pair (+0.9 % / -1.4 % / ~0.3 %,
  single runs, `index-share-for-mtp`); a structural change of the decode layout (`decode-dpa-vs-dcp`,
  `case-dcp-decode-leg`) or `mtp-depth` is the larger lever. Off is a valid stability fallback.
- Cheap analysis before a GPU run on a new model: read `EagerRunner._execute_idle`, `speculative/eagle_worker_v2.py`
  `draft` / `_draft_forward_idle`, `forward_context.get_attn_backend`, the DP min-reduce in
  `scheduler_components/dp_attn.py`, the DSA indexer `_should_skip_logits_computation` /
  `_forward_cuda_k_only` (LSP/serena); search sglang PRs/issues for idle metadata (#45156, #45483, #39517, #37648,
  #38575, #36714, #30378, #30506); in an existing decode log count eager draft fallbacks / eager collectives after
  startup (c44c ~5,900 per rank in 6 min vs 0 with the knob off). If the image already inits the active backend on
  idle, or there are zero eager idle drafts, the soak is unnecessary as a fault hunt; if eager idle drafts occur and
  the idle path does not re-init that backend, a >1.5 h soak with the call-site guard in count mode is decisive.

## Sources

- pack-up v0521-idxshare-maf-fix (2026-10-21): README (symptom, root-cause chain, evidence table), notes (bisect,
  kernel naming, SGPR map, guard blind spots, correction, open points), REPRODUCE (diagnosis toolchain), environment,
  patches README, results (maf lines, debug-agent excerpts, guard dumps, seed-guard counters).
- v0.5.19 analysis "DSA top-k indexer bug analysis" (2026-09-19) §1, §2, §3, §7, §8, wrong turns.
- pack-up p8d8 agentx sweep (2026-09-20) notes (13 h 33 min clean with IndexShare off).
- pack-ups v0521 same-node c44 (2026-10-10) and v0521 1p1d c44 (2026-10-12), working process R004, R029, R031.
- tuning ledger (poll) 2026-10-20 / 2026-10-21 entries (bisect, replicates, TPOT analysis).
- patch inventory (2026-10-27) INDEX §S05 and PR_STATUS (S05 row, change log).
- handoff "tune.p4p4" (baseline table row 6).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/idlefix-eager-runner.patch` (unreleased historical overlay, diff or raw log).

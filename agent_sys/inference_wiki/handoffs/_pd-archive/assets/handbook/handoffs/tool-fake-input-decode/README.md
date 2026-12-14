# Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client)

## Purpose

A decode-only benchmark that runs the **production SGLang HTTP decode server** (scheduler, tokenizer, CUDA
graphs, EAGLE/MTP, attention, MoE, all-reduce, PD decode admission path) with no prefill server at all:

```
python3 -m sglang.launch_server ... --disaggregation-mode decode --disaggregation-transfer-backend fake
python3 -m sglang.benchmark.serving ... --fake-prefill      # client injects the fake bootstrap fields
```

A request carrying the sentinel `bootstrap_host = FAKE_BOOTSTRAP_HOST` (constant in
`srt/disaggregation/utils.py`; never connected to) plus a `bootstrap_room` is admitted by the decode scheduler as
if prefill had finished. The fake receiver (`srt/disaggregation/fake/conn.py:95-134`) only advances handshake
states; prompt KV pages are allocated in full but never written (zero-initialised buffers, not re-zeroed when a
page is reused); the handoff's output token, speculative hidden state, draft probabilities and index metadata are
zeros or `None` (`disaggregation/utils.py:350-403`). Code read at SGLang `402df1e1`, recorded in the 02 kit.

With `SGLANG_SIMULATE_ACC_LEN=3.61` (simulated MTP acceptance) this gives decode throughput and TPOT of the full
serving stack at an **exactly controlled ISL / OSL / concurrency**, without paying for prefill or KV transfer.
It is the outermost of the three decode tools (contrast: the per-operator micro-bench and the in-process
whole-step bench drive `TpModelWorker` / `EAGLEWorkerV2` directly with no HTTP server, no scheduler, no PD path).

Transferability: [agnostic] for the mechanism (any model SGLang can serve as a PD decode leg);
[arch:DSA|MTP] for the three fake-only patches and the DP-attention + MTP fix, which a new model will replace
with its own "the fake handoff left field X empty" fixes.

Takeaway for a new model: bring the decode leg up in fake mode early. It isolates decode capacity and step time
from prefill/transfer noise and makes concurrency sweeps cheap, but it costs a few fake-only patches, needs raw-
data gating, and cannot speak to output quality, real-PD memory layout, or anything upstream of decode.

## Interface

Files in `items/codes/` (desensitized; see `items/codes/POINTER.md` for origins and diffs vs the originals):

| File | Role | Key inputs |
|---|---|---|
| `launch_fake_decode.sh` | start the server container with the fake-only patches bind-mounted read-only | `WS ROUND MODE(mix/decode/sim) IMAGE MODEL_DIR TP EP DPA CONC CGBS MEM PORT SKIP_WARMUP CUSTOM_AR DPGRAPH_FIX DPA_MTP_FIX CLIENT_ROOM_FIX` |
| `preflight_fake.py` | unforced concurrent `/generate` health/capacity check: exact prompt/output lengths, `num_retractions`, `/metrics` polled every 0.25 s | `--isl --conc --osl --port --room-per-request` |
| `bench_fake_decode.sh` | `sglang.benchmark.serving --fake-prefill` inside the server container, detached, exact lengths via `--tokenize-prompt --random-range-ratio 1` and a local synthetic prompt file | `ISL OSL N CONC WARMUP DATASET FAKE_DP_SIZE` |
| `gate_round.py` | 10 checks of the headline against raw `benchmark.jsonl` + `server-final.log` | round dir |
| `patches/*.patch`, `patches/*.excerpt.py.txt` | 3 fake-only server fixes, DPA+MTP draft-graph veto fix, client per-request room fix | see `patches/README.md` |
| `agentx_replay_forwarding.excerpt.sh` | variable AgentX trace (AIPerf Chat API) against the fake server | `ROUND CONC DURATION` |

The launcher bind-mounts FULL patched module files from `${WS}/source/` (`dsa_utils_fake_fix.py`,
`kv_cache_configurator_fake_fix.py`, `eagle_disaggregation_fake_fix.py`, and optionally
`eagle_worker_v2_dpgraph_fix.py`, `serving_fake_room_fix.py`). Produce them by copying the module out of the pinned
image and applying the `.patch` / excerpt hunks; the handoff ships only the diffs.

Procedure that produced every GLM-5.2 number (one change per round):

1. **GPU idle gate** through the host docker daemon (`rocm-smi --showmemuse` in a probe container; refuse if any GPU
   > 2 % VRAM). A scheduler-exec namespace showed no render nodes, so its view is not evidence.
2. **Optional real-context smoke** with the same image in `MODE=mix` (no PD flags): three questions answered
   Jupiter / Paris / The Louvre. Text from the fake server is never graded.
3. **Unforced bring-up** (`MODE=decode`, no SIMULATE env) + `preflight_fake.py --isl <ISL> --conc <C> --osl 32`.
4. **Restart in `MODE=sim`** (the acceptance env is read at import: `spec_utils.py:179-182`), then
   `bench_fake_decode.sh` with `--warmup-requests 16` and 128 measured requests (256 at C=256).
5. **Collect evidence**: `docker logs > server-final.log` (decode-log-interval 10 gives `#running-req`,
   `#retracted-req`, `cuda graph: True/False`, kernel decline lines), client `benchmark.jsonl`; run `gate_round.py`.
   Report OUTPUT throughput only.
6. Variants: TP4/EP4 = same launcher with `TP=4 EP=4`, GPUs 0-3, `MEM=0.85`, `CONC=CGBS=<C>`; DP attention =
   `DPA=1 SKIP_WARMUP=1 CUSTOM_AR=0 DPGRAPH_FIX=1 DPA_MTP_FIX=seedoff CLIENT_ROOM_FIX=1` and client `FAKE_DP_SIZE=<dp>`.

Server flags used for GLM-5.2 (02, TP8/EP1): `--tp 8 --ep-size 1 --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend
flydsl --dsa-decode-backend flydsl --chunked-prefill-size 32768 --mem-fraction-static 0.96 --max-running-requests 16
--cuda-graph-max-bs 16 --speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1
--speculative-num-draft-tokens 6 --dsa-topk-backend aiter --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope
--watchdog-timeout 1800 --enable-metrics --decode-log-interval 10 --disaggregation-mode decode
--disaggregation-transfer-backend fake`; env `SGLANG_OPT_USE_TOPK_V2=false AITER_USE_FLYDSL_MOE_SORTING=1
SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1`, sim adds `SGLANG_SIMULATE_ACC_LEN=3.61 SGLANG_SIMULATE_ACC_METHOD=match-expected
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`.

Incompatible with fake (code read, `arg_groups/pd_disaggregation_hook.py:37-84`, `server_args.py:8199-8203`): DCP > 1
is rejected; fake forces radix cache off, and HiCache with radix off is rejected, so HiCache must be off.

## Boundary

| Measures | Does NOT measure |
|---|---|
| decode output tok/s and TPOT/ITL of the full serving stack at fixed ISL/OSL/C | prefill compute, KV transfer, TTFT (TTFT = fake admission/handoff; input tok/s is not prefill work) |
| real KV capacity per request (full prompt KV is allocated: `decode.py:1036-1098`, prefix_len 0 + reserved decode slots) | output quality or acceptance on real context (fake KV; simulated acceptance commits unverified drafts) |
| kernel selection actually taken at each batch shape (decline lines in the log) | per-kernel time attribution (never profiled under fake D; done with tools 2/3) |
| scheduler behaviour: batch occupancy, retractions, CUDA-graph use, DP-rank balance | real-PD memory layout when patch #2 is on (index-K elided), IndexShare-on path when `seedoff` is on |
| variable-trace scheduling (AgentX replay) at c1 | prefix reuse / HiCache (forced off), DCP decode (rejected) |

Equivalence evidence against the real server: **limited**. What exists: (a) the server binary, flags and kernels are
the production decode recipe (same image, same flags except the PD transfer backend); (b) a real-context mix-mode
smoke on the same image answered correctly; (c) the 02 kit compared fake-D c16 with recorded real mix runs only
descriptively (below), explicitly "not a measured benefit of removing prefill". No same-shape A/B of fake decode
vs a real-PD decode leg was run. Treat fake numbers as decode-capacity / step-time evidence, and re-check any
lever on the real PD stack.

## Experiments on GLM-5.2

All runs: SGLang `402df1e1`, AITER `2c71811b`, MI355X, FP8 KV, EAGLE 5 steps / topk 1 / 6 draft tokens, sim 3.61
unless noted. One short run per point (no replicates); noise band not measured.

| Run (date) | Topology | Workload | Output tok/s | tok/s/GPU | TPOT P50 / P90 ms | accept | Gate / occupancy |
|---|---|---|---:|---:|---|---:|---|
| 02 r09 (09-09) | TP8/EP1, 8 GPU, mem 0.96 | ISL 289652 / OSL 774, c16, 128 req, 100.123 s | 989.501 | 123.688 | 15.198 / 16.284 | 3.60137 | batch 16 in 173/176 log samples, retracted 0 |
| 03 c16 (09-10) | TP4/EP4, 4 GPU, mem 0.85 | ISL 10000 / OSL 500, c16, 128 req, 35.49 s | 1803.145482 | 450.786370 | 8.775409 / 8.911237 | 3.597335 | 114 log samples all at 16, retracted 0 |
| 03 c32 (09-10) | TP4/EP4, 4 GPU, mem 0.85 | same, c32, 24.91 s | 2569.097920 | 642.274480 | 11.632978 / 13.871815 | 3.618010 | 56 samples at 32 + 1 at 16, retracted 0 |
| DPA-off (09-15) | TP8/EP8, no DPA | ISL 10000 / OSL 500, C=32, 64 req | 2118.80 | - | 13.38 (P50) | 3.60 | 64/64, 0 errors |
| r21 (09-15) | TP8/EP8 DPA8, `seedoff`, CGBS 8, mem 0.85 | ISL 10000 / OSL 500, C=64, 128 req, 18.71 s | 3420.72 | - | 17.41 / 18.95 | 3.66 | gate 10/10, all 8 ranks peak 8, 232 batches all on graph |
| r22 control (09-15) | same, fix off | single `/generate` | hang | - | - | - | no response in 180 s, 0 tracebacks; idle ranks 100 % util at about 330 W |
| r23 (09-15) | TP8/EP8 DPA8, `seedoff` | ISL 70000 / OSL 10000, C=64, 128 req, 311.41 s | 4110.28 | - | 15.52 median | 3.62 | gate 10/10, 4432 batches on graph, mean conc 63.96 |
| r24, r25 (09-15) | same | ISL 70000 / OSL 10000, C=256 | void | - | - | - | only 160 requests: 160-entry prompt file capped `--num-prompts` |
| r26 (09-15) | TP8/EP8 DPA8, `seedoff` | ISL 70000 / OSL 10000, C=256, 256 req, 297.10 s | 8616.55 | - | 29.45 median | 3.61 | gate 10/10, sum of rank peaks 256, retracted 0 |
| AgentX trace r04 (09-10) | TP4/EP4/DP1, unforced acceptance | real variable trace, c1, 600 s + 30 s drain | 13.541239 per node | 3.385310 | 58.251378 (per-req P50) | unforced | 12 complete, 0 errors, 1 cancelled |

Notes per experiment:
- **02 (long context, c16)**: ISL/OSL 289652/774 were the local c1 AgentX medians. 16 x 289652-token contexts did not
  fit until patch #2 (pool 4034496 -> 4661568 tokens at mem 0.96). Descriptive comparison with recorded real 4-GPU
  TP4/EP4 mix runs: mix c8 / c10 / c14 = 89.84 / 108.78 / 138.32 tok/s/GPU vs fake-D 123.69 (+37.68 % / +13.71 % /
  -10.58 %); topology, GPU count, concurrency, lengths and cache all differ.
- **03 (TP4/EP4, 10k/500)**: c32 vs c16 output +42.48 %, P50 TPOT +32.56 %, P90 TPOT +55.67 %. At c32 the graph
  capture logs `FlyDSL sparse MLA decode declined: seq 192, need 1..96` (32 x 6 verify rows), so c16 and c32 do not
  run the same attention kernel for the verify shape. EP4 MoE shapes lacked some tuned rows (heuristic fallback).
- **TP8/EP8 DPA C256 70k/10k**: C=256 at ISL 70000 requires DP attention: per-rank pool with DPA 3433856 tokens vs
  need 32 x 80064 = 2562048; without DPA 3961728 vs 256 x 80064 = 20496384 (5.2x over, ceiling about 49 requests)
  (pools measured in an earlier session of the same workspace at mem 0.85; the r23/r26 rounds logged 3566144 per
  rank, C=256 need = 71.8 %). C=64 -> C=256: 2.10x throughput for 1.90x TPOT; two operating points, not a scaling
  curve. The source report says C=256 runs a different attention kernel because it logs `FlyDSL sparse MLA decode
  declined: q shape (30, 64, 576), need (seq, 8 or 16, 576)`. Re-reading the raw round logs (2026-11-02) refutes
  that reason: the decline is on the head count (64 heads per rank, since DP attention leaves attention-TP = 1), not
  on rows, and r21 / r23 (C=64) log the same decline for every captured shape (1..48 rows, 120 lines each; r26: 1..96
  rows, 280 lines). So all DPA rounds ran the non-FlyDSL fallback for sparse-MLA decode at every shape; which kernel
  that is was not identified. r23 TPOT (15.52 ms) is lower than r21 at ISL 10000 (17.41 ms);
  the run is longer and steadier (mean concurrency 63.96 vs 60.51). The source attributes part of it to DSA decode
  cost being decoupled from context length past the top-k threshold; that part is not isolated by an experiment.
- **AgentX variable-trace follow-up**: real pinned AgentX dataset/loader/session scheduler sends variable contexts
  (ISL 316328-338119) and per-turn budgets (OSL 15-3477) to the fake server's Chat API. Implementation validation
  only, unforced acceptance; not comparable to fixed-length sim numbers. Simulated 3.61 and c > 1 were not run.

How the tool was built (02, nine rounds, one change each): r01 real-mix smoke; r02 crash (no first draft
distribution) -> r03 proposal fix; r04 index-K elision (capacity valid, runtime fault); r05 serialized kernel launches
(c1 long and c16 short pass, c16 long faults, FlyDSL frame surfaced); r06 bounds checks after the page transform ->
fault is in the transform, not FlyDSL; r07 bounds checks before the transform -> physical vs logical slot domain;
r08 domain fix (16 long requests pass); r09 formal sim run. Diagnostic launchers were kept apart from the measurement
launcher. DPA bring-up (09-15): r01-r06 wedged (built-in PD warmup, then first traffic); `--skip-server-warmup` and
`--disable-overlap-schedule` let startup complete but traffic still wedged; py-spy stacks sat in/next to EAGLE verify;
`--disable-custom-all-reduce` (r08 onward) did not fix it; r20 veto all-reduce -> first HTTP 200 then the indexer trim
abort; r21 `seedoff` + client rooms -> pass; r22 same-node control without the fix -> hang.

## Watch out

- **Fake KV is not semantics.** Never grade text; TTFT and input tok/s are not prefill metrics. Simulated acceptance
  3.61 = expected tokens per verify including the bonus (3 w.p. 0.39, 4 w.p. 0.61, shared across the batch;
  `spec_utils.py:358-438`), not a 36.1 % rate; read at import, restart to change.
- **Capacity is real.** The full prompt KV is allocated per request (MLA latent replicated per TP rank without DPA).
  Check `#running-req` and retractions: client concurrency != server batch.
- **Client "Peak concurrent requests"** counts requests touching an integer-second bucket (`serving.py:1192-1200`);
  it exceeded `--max-concurrency` (32 at c16; 110 at C=64). Use latency-integrated `concurrency` and server logs.
- **`errors` in `benchmark.jsonl` is a list** of per-request strings, not a count.
- **Dataset size silently caps `--num-prompts`** (160-entry file -> 160 requests at C=256, first blamed on an
  allocation expiring; wrong). Repeat entries to >= N + warmup.
- **Constant `bootstrap_room=0` collapses all requests onto one DP rank** (`bootstrap_room % dp_size`) -> wedge.
  The server's own fake room counter runs after DP dispatch; set rooms and `routed_dp_rank` client-side.
- **DPA + MTP hang** from a rank-local draft-graph veto applied after DP consensus (`eagle_worker_v2.py:515-521`).
  It fires only when `dsa_topk_indices is None`, which fake + index-K elision guarantee. Signature: no traceback,
  idle ranks 100 % util at about a quarter of the power cap (spin-wait). The earlier custom all-reduce attribution
  (from a comment in a teammate's launcher) was wrong. `seedoff` numbers are "IndexShare off"; cost unmeasured.
- **Kernel gates make points non-comparable**: the FlyDSL sparse-MLA decode gate needs seq 1..96 rows AND 8 or 16
  heads per rank (`dsa_backend.py:330-366` at `402df1e1`). c16 x 6 = 96 rows is the row limit (TP4 c32 declines at
  192 rows); under DP attention every shape declines on heads (64 per rank), so DPA vs non-DPA rounds also differ in
  the attention kernel. Grep `declined` (and `no tuned ... config` for MoE) in the server log after graph capture
  for every round before calling a sweep a curve or attributing a delta to a topology.
- **DPA arg semantics**: `--max-running-requests` is global (divided by dp size; unset with speculative it resets to
  48); `--cuda-graph-max-bs` is per DP rank; decode mode overrides `--chunked-prefill-size` 32768 -> 4096.
- **Token counts**: retokenized output text (96129) != authoritative completion tokens (99072); use token IDs/counts.
- **Ops**: container PID 1 alive != scheduler healthy (read the earliest worker trace); cold JIT can exceed 30 min;
  a C=256 / OSL 10000 round needs about 6 min startup + 6 min benchmark (allow >= ~40 min of allocation); run the
  client detached and tee to the workspace because exec sessions die with allocation rotation; py-spy needs
  `docker exec --privileged`.
- **AgentX replay**: the pinned scenario injects `ignore_eos=true`; IPC socket path too long -> short `/ax-tmp`
  mount; the raw AIPerf aggregate mislabels `disagg=false`, sums the 4-rank pool (11440640 vs 2860160 per rank),
  drops the cancelled request and uses a 549.579 s span instead of the 630.001 s phase wall.
- **Patch #2 changes the memory layout vs real PD**, so fake capacity does not prove real-PD fit.

## Open directions

- **Real transport with patch #2 removed** (e.g. a TCP Mooncake run keeping index-K): settles the inference that a
  real-PD decode leg keeping index-K does not hit the DPA+MTP veto (the reference stack ships index-K, so its seed is
  always present), and gives an IndexShare-on number. Highest value item from the DPA workspace.
- **Cost of `seedoff`** (subsequent-step IndexShare reuse lost) is unmeasured; recovering it needs the `allreduce`
  treatment plus an indexer row-trim fix for the `real > padded` direction on idle ranks.
- **No fake-vs-real A/B** at the same shape exists; one such pair would calibrate every fake number.
- **Variance**: one short run per point; no replicate or long soak. AgentX trace with sim 3.61 and c > 1 not run.
- **Sparse-MLA decode kernel under DP attention**: every DPA round declined FlyDSL on 64 heads per rank; the fallback
  kernel and its share of the 15-29 ms TPOT were not identified. A torch-profiler pass on one DPA round (or a read of
  the fallback branch after `dsa_backend.py:330-366`) would say whether a 64-head FlyDSL variant is worth building.
- **Kernel attribution under fake D** never profiled; an rocprof/torch-profiler pass on this server would tie the
  tool to the operator worksets (see the profiling handoffs).
- **For a new model, cheap analysis before the first GPU run**: (1) read `srt/disaggregation/utils.py` (what the fake
  handoff fills) and every consumer of those fields in the model's speculative/attention path (LSP/serena: references
  to `dsa_topk_indices`, `draft_probs`, `topk_p`, hidden-state relay) to predict the fake-only fixes; (2) read
  `pd_disaggregation_hook.py` for rejected combinations (DCP, radix/HiCache); (3) compute per-rank KV need
  (C x (ISL + OSL + reserve) vs pool) to decide DPA before launching; (4) read each attention/MoE backend's shape
  gate (rows AND heads per rank, which DP attention changes) to know which concurrencies / topologies cross a
  kernel boundary; (5) search upstream before patching, e.g.
  `gh search prs --repo sgl-project/sglang "fake transfer backend"`, `gh search issues --repo sgl-project/sglang
  "fake-prefill"`, `gh search issues --repo sgl-project/sglang "dp attention eagle hang"`. If the analysis shows the
  model's fake handoff leaves nothing the decode path consumes, the bring-up should need no patches.
- **Structural alternatives** if fake bring-up stalls: the in-process whole-step bench (no scheduler) for step time,
  or a real 1P1D with a tiny prefill load; the per-operator micro-bench for kernel work.

## Related

- handoff:decode-bench-tools-overview — how the three decode tools compare and when to use which.
- handoff:tool-inprocess-step-bench, handoff:tool-perop-microbench — the inner tools (no HTTP/scheduler/PD path).
- handoff:kernel-profiling-overview — profiling (not done with this tool on GLM-5.2).
- handoff:sweep-tp8-ep8-vs-ep1, handoff:sweep-tp4-ep4-dpa — sweeps run with the inner tools.
- pdx:tools, pdx:sim-acceptance-waiver, pdx:measurement-discipline, pdx:decode-kv-capacity,
  pdx:decode-max-running-graph-bs, pdx:index-share-for-mtp, pdx:decode-step-anatomy, pdx:decode-dpa-vs-dcp.

## Sources

- rocm-llm-bench experiments branch (commit 311fcb2): `experiments/README.md`, 02-fake-d-long-c16 {README, REPRODUCE,
  notes, patches/README, source/RESEARCH, scripts/original/launch_fake_measure.sh, bench_sourcepath.sh, preflight.py},
  03-fake-d-tp4ep4-10k500 {README, results/REPORT, reference/launcher-adaptation.diff, scripts/original/bench.sh},
  tasks/glm52-fake-input-agentx-variable-trace.md.
- TP8/EP8 DPA C256 70k/10k workspace (2026-09-15): results REPORT and FINDINGS, scripts launch/bench/gate,
  source eagle_worker_v2 dpgraph fix and serving fake room fix; raw `server-final.log` of rounds r21 / r23 / r26
  re-read on 2026-11-02 for the FlyDSL decline lines (first-hand).
- AgentX fake-D workspace (2026-09-10): README, working_process, scripts/replay.sh, results/summary.json.
- Research notes/atoms group T2-tool1-fakedecode (2026-11-02).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/codes/patches/fake_index_elision.patch` (unreleased historical overlay, diff or raw log).
- `items/codes/patches/fake_proposal.patch` (unreleased historical overlay, diff or raw log).
- `items/codes/patches/fake_topk_domain.patch` (unreleased historical overlay, diff or raw log).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/codes/patches/client_fake_room.excerpt.py.txt`](items/codes/patches/client_fake_room.excerpt.py.txt)
- [`items/codes/patches/dpa_mtp_draft_graph_veto.excerpt.py.txt`](items/codes/patches/dpa_mtp_draft_graph_veto.excerpt.py.txt)

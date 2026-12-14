# Decode bench / profiling tools: which of the three tool families answers which question (overview)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:decode-bench` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `decode-bench-tools-overview` from the original `decode_bench_tool_build` task package (draft, historical).

Parent handoff of handoff:tool-fake-input-decode (tool 1), handoff:tool-perop-microbench (tool 2) and
handoff:tool-inprocess-step-bench (tool 3). This page is the decision guide and the side-by-side comparison; the
mechanics, code, commands, numbers and traps of each tool live in its own handoff and are not repeated here.

## Purpose

Three families of decode tools were built or studied for GLM-5.2 (MoE + DSA sparse attention + MLA latent KV +
EAGLE/MTP, MI355X). They sit at three depths of the same SGLang stack and answer three different questions:

| depth | tool | question it answers | handoff |
|---|---|---|---|
| outermost: whole serving stack, no prefill | **tool 1, fake-input decode server** (`--disaggregation-transfer-backend fake` + client `--fake-prefill`) | "what decode throughput / TPOT does the real decode server deliver at an exactly controlled ISL / OSL / concurrency, and does the batch fit?" | handoff:tool-fake-input-decode |
| innermost: one module at a time | **tool 2, per-operator micro-bench** (a teammate's, AKLR (formerly SIKL) repo; second-hand, code-read only) | "where inside a layer does the decode step go, per operator, with weights read cold, and which operator shapes should a kernel author get?" | handoff:tool-perop-microbench |
| middle: whole engine step, no scheduler | **tool 3, in-process whole-step bench** (ours; `TpModelWorker` + `EAGLEWorkerV2`, synthetic KV, simulated acceptance) | "what does one full speculative decode iteration (draft -> target verify -> draft extend) cost at batch C and context L on this topology, and which kernels make it up?" | handoff:tool-inprocess-step-bench |

Tools 1 and 3 measure decode only; tool 2 adds a per-chunk prefill micro-bench (`profile_prefill.py`, second-hand).
None of the three measures KV transfer, TTFT or output correctness; the live PD server and its profiling
(handoff:profile-e2e-live-server) remain the only ground truth for those, and the final judge of any lever.

Transferability: the split by question and the selection rules are [agnostic]; the porting cost of each tool is
[arch:MoE|DSA|MLA|MTP] (each tool carries model-specific code: tool 1 three fake-only DSA/MTP patches, tool 2 one
`model_bench.py` per model, tool 3 KV-layout and EAGLE assumptions); all GLM-5.2 numbers quoted here are [specific].

Takeaway for a new model: pick the tool by the question, not by habit. Use the outermost tool that can answer the
question and the innermost tool that can attribute it; calibrate every inner tool against an outer one at three or
more batch sizes before trusting its deltas; and grep the requested-vs-executed kernel backend in every run of every
tool, because a shape gate can silently change the kernel between two points of one sweep.

## Interface

This overview ships no tool code of its own. `items/codes/POINTER.md` points to the code of each tool (inside its
handoff); `items/command` is a side-by-side sketch of one data point with each tool plus the cross-tool checks
(placeholders, not runnable as-is).

### Comparison table

Values are taken from the three child handoffs (which cite their sources); "2nd" marks the teammate's records for
tool 2, which we never ran.

| aspect | tool 1: fake-input decode server | tool 2: per-op micro-bench (2nd) | tool 3: in-process whole-step bench |
|---|---|---|---|
| driver | production HTTP decode server + `sglang.benchmark.serving --fake-prefill` client | `one_batch.load_model` -> `ModelRunner`, own synthetic `ScheduleBatch`, one process per TP rank | `TpModelWorker` + `EAGLEWorkerV2` built in the scheduler's order, own ranks via `torch.multiprocessing.spawn`, one fixed `ScheduleBatch` |
| unit measured | whole serving loop: output tok/s, client TPOT / ITL per request | each `nn.Module` standalone in its own CUDA graph, one representative layer per layer kind x layer count ("roll-up"); full forward as cross-check | complete speculative iterations under the engine's own CUDA graphs; TPOT = elapsed x 1000 x C / useful tokens |
| real | scheduler, admission, retraction, CUDA graphs, EAGLE/MTP, kernels, collectives, DP dispatch; KV capacity (full prompt KV allocated per request) | weights (real by default since the teammate's #9), kernels, collectives, module inputs recorded from one real forward | weights (non-dummy asserted), MoE routing, kernels and backend selection, draft / verify / draft-extend, graph capture and replay |
| synthetic | KV contents (allocated, never written); handoff output token / hidden state / draft probs / index metadata zero or `None`; acceptance simulated (`SGLANG_SIMULATE_ACC_LEN=3.61`) | KV bytes random `< 0x7C`; DSA index keys random; MoE routing replaced by a seeded uniform draw; input ids random; MTP acceptance simulated (GLM-5.2 port only) | prefix KV random finite FP8; DSA index keys random, scales uniform [0.5, 2.0]; acceptance one broadcast scalar per iteration; fixed batch, no arrivals; one-token bootstrap instead of prefill |
| MTP / speculative | yes, the server's own | GLM-5.2 port only, draft model as one row; Kimi-K3 / DeepSeek-V4 ports refuse `--speculative-algorithm` | yes, EAGLE 5 / 6 / topk 1 hard-coded |
| topologies | TP, EP, DP attention (with the DPA+MTP fix); DCP > 1 rejected; radix forced off, so HiCache must be off | TP, DP attention, EP via mori; Kimi-K3 port checked at TP8+DCP8 (2nd) | single node TP / EP / DP attention; asserts PP = CP = DCP = MoE-DP = 1 and `moe-a2a none` |
| fidelity evidence vs a real server | limited: same server binary and flags as the decode recipe it was derived from (SGLang `402df1e1`, not the later PD stack); no same-shape fake-vs-real-PD A/B exists | bench step vs server median ITL at the same shape: +5.2 % (ISL 100k) and +6.6 % (ISL 1M), TP8+DP8 CONC 16 (2nd); internal ratio roll-up / full forward 0.933-0.968 on six decode reports, 0.691 on one prefill report | vs tool 1 (reverse validation, TP4/EP4 DPA-off, ISL 70000 / OSL 10000): C16 / C20 / C24 within 1 % (+0.49 / -0.71 / -0.95 %), C4 / C8 +23.74 / +22.53 % (cause open); throughput -6.9 / -7.4 % at C20 / C24 (effective concurrency below C); DPA-on comparison never completed |
| determinism / gate | `gate_round.py`: 10 checks of the headline vs raw `benchmark.jsonl` + `server-final.log` | lockstep op lists across ranks; `ratio`; Coverage and Not-replayable sections | realized accept and iteration count are pure functions of (accept, OSL, seed): 3.6134393063583814 with 2768 iterations at OSL 10000 / 3.61; graph-execution counters == iterations |
| cost per point | one server bring-up per (topology, C) (the recipes set `--cuda-graph-max-bs` = C); a C=256 / OSL 10000 round about 6 min startup + 6 min benchmark, allow >= ~40 min of allocation; cold JIT can exceed 30 min | one model load per point (DeepSeek-V4 port: several CONC values in one load); an MTP invocation runs the bench twice (hooks need graphs off, the step needs them on); wall time per point not recorded in the sources read | README: ~6 min per point; measured TP4 C4 `load_pool_capture` 823.9 s cold vs 62.2 s warm, decode 62.46 s |
| profiler visibility | never profiled per kernel on GLM-5.2; server log gives kernel decline / engage lines, `#running-req`, retractions, `cuda graph: True/False`; py-spy for hangs | per-op CUDA-graph timing by construction; `--trace` = one eager step's kernels (gaps not real); Kineto `kernel_breakdown` calibrated to graph ms (wired in DeepSeek-V4 / Kimi-K3, not in the glm52 decode script as of 33689332) | torch.profiler window graph ON and OFF, SGLang `DeviceTimer` per runner (graph-safe), capture-time kernel inventory; a model-free probe showed per-kernel attribution survives hipGraph replay at default ROCm 7.2 settings |
| shape export for kernel work | none | `AKLR_EXPORT=1` -> definitions / Points per op (Python dispatch counts, not time weights) | none in the base tool; the 2026-10-08 port added opt-in shape capture + an eager window, which fed the decode workset (handoff:workset-glm52-decode) |
| what changes per new model | the fake-only fixes for whatever the fake handoff leaves empty that the decode path consumes | one `<model>/model_bench.py` (layer kinds, op tree, ambient state, fake state, memory) + copied `profile_*.py` | `server_cli` defaults, KV fill + layout check, worker construction order, DP / graph-gate field names, graph-counter targets, draft bootstrap fields |
| who ran it on GLM-5.2 | us (2026-09-09 .. 09-15) | the teammate only (2026-08-26 .. 10-30) | us (2026-09-09 .. 10-08) |
| pinned engine on GLM-5.2 | SGLang `402df1e1`, AITER `2c71811b` | teammate stacks: sglang 0.5.18.dev (2026-09-03 reports); AKLR CI on the upstream SGLang ROCm v0.5.22 image | SGLang `402df1e1`, AITER `2c71811b`; ported to `a9fb1c3238` (v0.5.19-based) on 2026-10-08 |

### Decision guide: question -> tool

| you want to know | first choice | why not the others | then |
|---|---|---|---|
| decode capacity: does C requests x (ISL + OSL) fit, retractions, DP-rank balance | tool 1 | tools 2/3 size KV by their own reservation rules and have no admission / retraction | compute per-rank KV need before launching (pdx:decode-kv-capacity) |
| decode throughput / TPOT of the serving stack at a fixed ISL / OSL / C | tool 1 | tool 3 has no scheduler, admission or rolling arrivals; tool 1's TPOT was 22-24 % above tool 3's at C4/C8 (tool 3 18-19 % below; cause open), and tool 1's aggregate throughput was 6.9-7.4 % below tool 3's at C20/C24 (effective concurrency 18.50 / 22.03) | confirm any lever on the real PD stack |
| step-time curve over C, ISL, ISL mix, EP on/off, many points cheaply | tool 3 | tool 1 pays a bring-up per point; tool 2 has no real routing and (outside GLM-5.2) no MTP | gate every point on the determinism constants; shuffle sweep order |
| which kernels make up a decode step, graph mode as deployed | tool 3 with `--profile` (graph ON + graph-OFF twin) | tool 1 never profiled; tool 2's per-op replay removes inter-op overlap | handoff:kernel-profiling-overview, handoff:profile-ep8-c256-decode |
| per-operator cost inside a layer, cold weights, shapes for a kernel author | tool 2 (or tool 3's port with shape capture + the workset pipeline) | tools 1/3 time whole steps | weight shapes by a live batch distribution (handoff:workset-glm52-decode) |
| does an upstream / local kernel PR move the step | tool 3 (ABBA pairs) | tool 1 too slow per pair; tool 2 op-level only | handoff:profile-pr51-50-54-c256 |
| prefill chunk cost | tool 2 `profile_prefill.py` (2nd) | tools 1/3 have no prefill | live prefill profiling |
| TTFT, KV transfer, HiCache, prefix reuse, DCP decode, PP, multi-node | live PD server | tool 1 rejects DCP and forces radix / HiCache off; tool 3 asserts them away; tool 2 has no transfer | handoff:profile-e2e-live-server |
| output quality / correctness | none of the three (simulated acceptance and synthetic KV) | — | real-acceptance runs on the live stack (pdx:sim-acceptance-waiver) |

### Choosing for a new model (conditions -> preference)

| property of the new model / deployment | consequence for tool choice |
|---|---|
| speculative decoding (MTP / EAGLE) | whole-iteration cost needs draft + verify + draft-extend: tools 1 and 3. Multiplying plain-decode throughput by the acceptance length was rejected in the tool-3 design; on GLM-5.2 C256 EP8 draft + draft-extend were ~10 % of DeviceTimer GPU time (one point). Tool 2 models MTP only in its GLM-5.2 port |
| value-dependent ops (sparse top-k, learned routing) | real weights are required in every tool (dummy weights moved the tool-2 indexer share 24.1 % -> 9.5 % at ISL 100k, 2nd). With EP and real expert imbalance prefer tools 1/3 (real routing); tool 2's seeded uniform routing restores bytes, not the distribution |
| hybrid / linear attention, position-dependent layer cost | tool 2 needs per-depth timing (the Kimi-K3 port times the layer row per residual depth); tool 3 needs its KV fill extended to every state pool |
| heavy kernel fusion across modules | tool 2 rows vanish into `<rest>` (listed under Coverage); whole-step tools 1/3 are unaffected |
| DCP / PP / multi-node decode leg | tool 3 and tool 1 do not cover it today; tool 2's Kimi-K3 port ran TP8+DCP8 (2nd); otherwise live server only |
| model not yet servable as a PD decode leg | tool 2 or tool 3 first (no PD path needed); tool 1 needs the decode-mode recipe |
| new SGLang version | expect API drift in tools 2/3 (renamed graph-replay gate, moved simulate-acceptance hooks); tool 1 drifts least (upstream server flags) but its fake-only fixes must be re-derived |

Sequence that the GLM-5.2 record supports (an inference from what was done, not a measured optimum): model intake
(pdx:model-intake) -> cheap code analysis per tool (see each child's Open directions) -> tool 1 bring-up for capacity
and a short C sweep with a backend-engagement grep -> tool 3 port, calibrated against tool 1 at >= 3 batch sizes ->
tool 3 sweeps and profiles -> per-op shapes (tool 2 export or the tool-3 workset pipeline) for kernel work -> every
kept lever confirmed on the live PD stack.

## Boundary

| this overview covers | it does not cover (see) |
|---|---|
| question -> tool mapping, comparison table, cross-tool calibration evidence, selection rules for a new model | each tool's code, commands, flags, patches, bring-up history and traps (the three child handoffs) |
| the three decode tool families named by the user | a fourth teammate tool (not needed, not investigated); live-server profiling methods (handoff:profile-e2e-live-server) |
| decode only | prefill benches other than tool 2's `profile_prefill.py` (second-hand); KV transfer |
| performance tools | correctness: simulated acceptance and synthetic KV are perf-only in all three |

### Cross-tool calibration evidence (what links one tool to another)

| link | evidence | status | source handoff |
|---|---|---|---|
| tool 3 <-> tool 1 | reverse validation TP4/EP4 DPA-off ISL 70000 / OSL 10000 sim 3.61: mean TPOT server vs internal C4 7.6103 vs 6.1505 ms, C8 9.8014 vs 7.9991, C16 10.3368 vs 10.2861, C20 11.5842 vs 11.6671, C24 12.5123 vs 12.6322 | mean TPOT within 1 % at C16-C24; C4/C8 gap open; output throughput still -0.73 / -6.93 / -7.40 % (server vs internal) at C16 / C20 / C24, where the 128 rolling requests gave an effective client concurrency of only 18.50 / 22.03 (tail / occupancy, not a controlled decomposition); C20 / C24 verify rows (120 / 144) declined FlyDSL sparse MLA on both sides; C20 server start overlapped an unrelated workload (KV capacity 3,246,912 vs 2,860,160 tokens in the other runs); single run per point, nodes differed (between-node noise up to ~1.0 %) | handoff:tool-inprocess-step-bench (source: the reverse-validation DPA-off report, 2026-09-10) |
| tool 3 <-> tool 1, DPA on | server stalled at warmup | never completed | handoff:tool-inprocess-step-bench |
| tool 1 <-> real PD decode leg | none at the same shape; only a descriptive comparison with recorded real mix runs (different topology, GPU count, lengths) | open | handoff:tool-fake-input-decode |
| tool 2 <-> real server | median ITL +5.2 % / +6.6 % above bench step (two GLM-5.2 points, 2nd); with dummy weights the bench step was +13 % / +143 % off the same ITLs | teammate's check, not repeated | handoff:tool-perop-microbench |
| tool 2 <-> tool 3 | never compared at the same shape | open | — |

So tool 3's mean TPOT agrees with tool 1 on one configuration (TP4/EP4, DPA off, C16-C24, one run per point), not
in throughput and not at low C; tool 1 is not calibrated to a real PD decode leg; any
tool-3 or tool-1 delta is decode-step evidence that still needs the live stack.

## Watch out

- **Simulated acceptance is perf-only.** `SGLANG_SIMULATE_ACC_LEN=3.61` is the expected bonus-inclusive accepted tokens
  per verify (3 or 4 per iteration on GLM-5.2), read at import; tools 1 and 3 commit unverified drafts. Never present
  any of these numbers as correctness (pdx:sim-acceptance-waiver).
- **Requested backend != executed backend, in every tool.** On GLM-5.2 the FlyDSL sparse-MLA decode gate needs 1..96
  rows and 8 or 16 heads per rank: TP4 C20 / C24 / C32 (120 / 144 / 192 verify rows) and every DP-attention round
  (64 heads per rank) took the fallback, so the tool-3 vs tool-1 calibration itself crosses the gate between C16 and C20. Grep `declined` / `engaged` (and missing tuned-config lines for MoE / GEMM) after graph capture in every run
  before calling a sweep a curve or comparing tools.
- **Three TPOT definitions.** Tool 1 reports client TPOT `(latency - TTFT) / (OSL - 1)` and ITL; tool 3 reports a
  full-loop amortized internal TPOT (`tok/s = C x 1000 / TPOT`); tool 2 reports one step's time, to be compared with the
  server's **median** ITL. State which one every number is.
- **Client concurrency != server batch.** Tool 1's "Peak concurrent requests" counts integer-second buckets and
  exceeded `--max-concurrency`; read `#running-req` from the server log. Tool 3 needs `--max-running-requests <C>` or
  speculative decoding silently caps it at 48.
- **Graph visibility differs by tool and by setting.** Offline tool 3 saw target-verify kernels inside hipGraph replay
  at default ROCm 7.2 settings, but draft-decode graph kernels were invisible in its 10-08 port; on the live PD server
  the verify graph showed 0 kernel records until a teammate set `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (1,937 kernels per
  step, second-hand). Count kernels per graph launch before reading shares.
- **A profiled run is not a performance number** (tool 3 marks `is_performance_measurement:false`; a live profiled
  run scored -6.6 %).
- **Single runs and noise.** Most points in all three tools are single runs; tool 3 measured ~0.2 % within a node and
  up to ~1.0 % between nodes, plus an unexplained 4.75 % gap between byte-identical C64 runs on one node. Measure a
  same-node repeat pair before trusting deltas below ~1 %.
- **Different engines.** The tools were pinned to different SGLang trees (tools 1/3: `402df1e1`; tool 3 port:
  `a9fb1c3238`; tool 2: the teammate's stacks); none was run on the later v0.5.22-based overlay stack. Cross-tool
  comparisons are only valid on one tree and one image.

## Open directions

- **No fake-vs-real A/B.** One same-shape pair (fake decode vs a real PD decode leg) would calibrate every tool-1
  number and, through the tool-3 reverse validation, every tool-3 number. Highest-value missing measurement.
- **Tool 3 low-C gap (+22-24 % at C4/C8)** is unexplained; a per-iteration server trace at C4 against tool 3's
  `steps` JSONL would localize it before more sweeps at low concurrency.
- **Tool 2 vs tool 3 never compared.** A shared shape (e.g. TP8 DP8, ISL 70000, C16) run in both would show how much
  of tool 2's per-op roll-up survives real routing and graph-level overlap; the cheap version is to compare tool 2's
  published hotspot shares with a tool-3 profile at a similar shape before any GPU run.
- **Complementary shape + weight sources.** Tool 2's AKLR export gives the shape set (dispatch counts, not time);
  tool 3's profile gives time weights; combining them was proposed (X-critic) but not done.
- **Coverage holes common to all three**: DCP decode, PP, multi-node, deepep a2a, HiCache. If a new model's best
  decode leg uses one of these, extending tool 3's CPU-tested topology module is the cheapest start (read the
  `pp_size / nnodes / attn_cp_size / dcp_size / moe_dp_size` assert in tool 3's `main()` and the target tree's DCP KV
  pool class first); otherwise profile the live server.
- **Flip conditions for the guide**: if the new model has no speculative decoding, tool 2's whole-step `--full-step N`
  may cover most of tool 3's role; if its hot path is one fused kernel per layer, per-op timing adds little and a
  kernel profile is the shorter path; if the scheduler dominates (small models, very high C), only tool 1 or the live
  server can see it.
- **Cheap analysis before building any of the three** (each child lists its own): read the target tree's
  `scheduler.py` worker construction, the speculative worker's `forward_batch_generation`, the simulate-acceptance hook
  (`spec_utils.py` at `402df1e1`, `eagle_utils.py` in the v0.5.22-based tree), the KV pool classes in `memory_pool.py`,
  `pd_disaggregation_hook.py` (fake-mode rejections) and each backend's shape gate (rows and heads per rank) via
  LSP/serena; search upstream first, e.g. `gh search prs --repo sgl-project/sglang "fake transfer backend"`,
  `gh search prs --repo sgl-project/sglang "SGLANG_SIMULATE_ACC_LEN"`,
  `gh search issues --repo sgl-project/sglang "dp attention eagle hang"`. If the analysis shows a tool cannot reach the
  deployment's topology, skip building it and pick the next tool in the guide.

## Related

- handoff:tool-fake-input-decode — tool 1, fake-input decode through the real server
- handoff:tool-perop-microbench — tool 2, the teammate's per-operator micro-bench (second-hand)
- handoff:tool-inprocess-step-bench — tool 3, in-process whole-step bench
- handoff:kernel-profiling-overview, handoff:profile-ep8-c256-decode, handoff:profile-e2e-live-server,
  handoff:profile-pr51-50-54-c256, handoff:profile-decode-side-prefill-shapes — profiling made with or around the tools
- handoff:sweep-tp8-ep8-vs-ep1, handoff:sweep-tp4-ep4-dpa, handoff:sweep-heterogeneous-isl-batch — sweeps made with tool 3
- handoff:workset-glm52-decode — operator workset extracted from tool-3 profiles
- pdx:tools, pdx:model-intake, pdx:decode-step-anatomy, pdx:sim-acceptance-waiver, pdx:measurement-discipline,
  pdx:decode-kv-capacity, pdx:spec-decoding, pdx:kernels

## Sources

- The three child handoffs of this knowledge base (tool-fake-input-decode, tool-perop-microbench,
  tool-inprocess-step-bench), which cite the original kits, repositories, workspaces and pack-ups.
- Research notes T1 (tool 2), T2 (tool 1), T3 (tool 3), T4 (profiling instances, graph-visibility probe), T8 (live
  profiling traps), X-critic §0-§2 and §4 (tool selection matrix, porting checklist), this knowledge base, 2026-11-02.
- Tool 3 README (bench-script repository, `bce29162`): "a data point costs ~6 minutes instead of a full server bring-up".

# Porting DCP to a new DSA/MLA model under PD (checklist)

## Purpose

What this is: a method / checklist for turning on decode context parallelism (DCP: the latent KV of every request is
striped by token slot over the W ranks of the decode TP group, each rank attends only its owned top-k slots, and partial
outputs are merged with their log-sum-exp, LSE) on the **decode leg** of a PD-disaggregated deployment, for a model with
MLA latent KV (and, as for GLM-5.2, DSA sparse attention + an MTP/NextN draft). It is distilled from the GLM-5.2
bring-up of a DCP1 prefill -> DCP4 decode on MI355X with SGLang + Mooncake (2026-10-21/22).

Transferability: **[layout:DCP]; port specifics [arch:DSA]** (the per-buffer layout reasoning and the test ladder are model-agnostic for any
MLA-style latent KV; the specific guard, file names and the draft layout rule are SGLang/ROCm/DSA specific).

Starting point on GLM-5.2 (state of SGLang in Oct 2026, verify for your version):
- Upstream SGLang rejected DSA DCP + PD outright (`"DSA DCP does not support PD disaggregation."`) and documented DSA DCP
  as CUDA SM100/SM103 + trtllm only (code read of main + #43735).
- On ROCm, main with `--dcp-size > 1` either **crashed** (unset DSA backends defaulted to `trtllm` on every platform ->
  decode graph capture fails with `'RotaryEmbedding' object has no attribute 'cos_sin_cache'`; tilelang fails with
  `not enough values to unpack`) or, with triton forced, **garbled fluently**: the math prompt answered `"Comments"`
  instead of `29` and passkey recall was garbled, because the triton sparse-MLA kernel returned no LSE and the HIP FP8
  latent-KV write ignored the DCP sharding (second-hand: reviewer and author reports on sglang PR #44322). A public
  sweep on an older image died in graph capture with `UnboundLocalError ... 'lse'`.
- SGLang PR #44322 (triton sparse-MLA DCP for ROCm; merged upstream 2026-10-28, after these runs) fixed the mixed
  (non-PD) path. The crash/garble rows above describe main before that merge. PD needed 4 more local commits (the
  relayout and guard changes; upstream drafts #46824 and #46826, open as of 2026-10-29); the final local branch was
  31 commits on top of main fda84f80b7 + #44322.

Takeaway for a new model: **DCP is a decode-phase feature** (it shrinks per-rank latent KV and per-rank sparse-KV reads;
in prefill it saves no GEMM/MoE/attention FLOPs and adds collectives), so apply it only to the decode leg. Enabling it
under PD is small (on GLM-5.2: a launch-guard relaxation + a relayout fix for the MTP draft KV), *if* you first write
down, for every per-token state the model keeps, whether it is sharded or replicated on each leg, and test the
relayout of each with fail-first CPU tests and long-context recall (passkey) before any perf work. Whether DCP then
beats DP-attention on the decode is a separate question (parent handoff: on GLM-5.2 it did not).

## Tree position

- Parent handoff: `decode-dpa-vs-dcp` — Decode layout: DP-attention (DPA4) vs decode context parallel (DCP4).
- Ancestors: `decode` (Decode leg) -> `root`.
- Child handoffs: none.
- Sub-items covered inline (no separate nodes): the 10-point porting checklist; per-buffer layout table; token relayout
  formula; sharded-draft relayout; launch-guard scope; flags that must not be passed; layout validity
  (`attn_tp % dcp == 0`, unenforced); risk register; CPU + GPU test ladder; bring-up order; startup log lines; per-leg
  env; transfer volume; grafting the DCP branch onto an existing tuned stack; effort estimate vs actual.
- Cross-links: `related -> dcp-pack-fix` (the cross-node transfer fix for the DCP fan-out, needed for usable perf),
  `related -> model-intake` (where a new model's per-token state inventory starts).
- Incoming: `model-intake` points here (`pointer -> dcp-on-pd-enablement`).
- Siblings under the parent (read next if you go DCP): handoff `dcp-step-levers`; `dcp-memory-overheads` and
  `dp2-dcp2-hybrid` are not separate handoffs, they are covered inline in the parent handoff `decode-dpa-vs-dcp`.

## How to run

Knobs (SGLang branch state of 2026-10-21/22; names may differ upstream later):

| Leg | Knob | Value on GLM-5.2 | Note |
|---|---|---|---|
| decode | `--dcp-size` | 4 (= TP size, DP1) | requires `attn_tp_size % dcp_size == 0` |
| decode | `--tp-size --ep-size` | 4 / 4, **no** `--enable-dp-attention` | DPA4 would give attn_tp 1, invalid with DCP4 |
| decode | `--dsa-prefill-backend --dsa-decode-backend` | `triton triton` | on ROCm only triton has a DCP path (#44322) |
| decode | `--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6` | EAGLE chain | DSA DCP enforces topk 1 |
| decode | `--kv-cache-dtype fp8_e4m3`, page 64 (DSA) | | allocator page widens to 64 x W = 256 |
| decode | `--disaggregation-mode decode --disaggregation-transfer-backend mooncake` | | NIXL / Mori raise on a sharded draft |
| prefill | `--dcp-size` | 1 (unchanged prefill) | DCP on a PD prefill stays rejected |
| router | PD DP-rank affinity | off (`INFERA_PD_DP_RANK_AFFINITY=false`) | decode has a single DP rank |
| prefill | `--mem-fraction-static` | 0.85 as ran (pdBe-r1/r4 audit) | pack buffers come after KV sizing; fallback per the design: -0.03 or chunk 16384 |
| both | `SGLANG_OPT_USE_TOPK_V2` | `false` on both legs as audited (pdBe-r1, pdBeperf-r4); the runbook planned decode `true` | not read on the decode once the split-indexer knobs are on |
| both | sglang tree | the same DCP-PD source on both legs | the relayout code runs on the prefill side |

Procedure (suggested order; on a correctness failure, keep both legs' logs and diagnose before moving on, since later
steps assume earlier ones hold). Enabling DCP on PD costs days of engineering plus GPU time, so it starts with desk work:
0. **Cheap analysis first** (see "Open directions" for the code paths, PRs and metrics): check whether your SGLang
   version already supports the combination, write the per-buffer table, and estimate whether DCP can beat your current
   decode layout on this model. Run GPU experiments only when they can decide between named hypotheses.
1. **Read which phase the feature saves work in** (code read). For DSA DCP: decode/verify only. Keep the prefill as is.
2. **Inventory every per-token state** of the new model and write the per-buffer table (layers, bytes/token, page
   geometry, sharded or replicated) for *both* legs; see "Sub-items: per-buffer layout" below. Include the MTP/NextN
   draft KV, any indexer keys, seeds and hidden states.
3. **Check what the engine already provides** for cross-layout transfer (on SGLang main: DCP1 -> DCP-N token relayout
   for MLA pools, dest-contiguous pack buffers, logical-capacity admission, a generic page path for the DSA index-K);
   write code only for the gaps.
4. **Write CPU fail-first unit tests** (T1-T3 below) for every layout that differs between legs, then the change.
5. **Relax the launch guard narrowly** (only the combination you validated; keep explicit errors for the rest).
6. **GPU ladder** (`items/command`): eager decode, sim-off, low concurrency: math prompt + one 32K prompt; passkey
   8K/34K/96K, each sent several times so different prefill DP ranks serve it; then CUDA graph on; then 40-concurrent
   sim-off + GSM8K + real acceptance; only then perf (simulated acceptance) and the full AgentX protocol.
7. Before each benchmark, grep the positive and negative startup log lines (below); it is the cheapest proof that the
   intended path is live.

The checklist and ladder are a guide to save tokens and GPU hours, not a gate to polish: adapt the steps to your model,
skip what your engine already proves, and do not spend effort on cosmetic trivia. The correctness gates (exact answer,
passkey recall, sim-off concurrency) are the parts worth keeping strict.

Measurement to read: correctness gates (exact answer `29`; passkey 3/3 at each length; garble count at 40 concurrent);
real accept length vs a mixed (non-PD) DCP server (a value near 1 means the draft KV or seed is mis-sent); then
tok/s/chip vs the non-DCP PD decode at equal conditions.

Decision rule: DCP-on-PD is *enabled* when all gates pass; it is *kept* only if it beats the DPA/TP decode at the same
prefill, concurrency and acceptance setting (parent handoff). Do not trust perf numbers from a stack that passed only
5-request gates (see Watch out).

## Result

What happened on GLM-5.2 (MI355X, GLM-5.2-MXFP4, 1P1D P4D4 on one node, Mooncake over XGMI; prefill = the known-good
TP4 + DPA4 leg without EAGLE ("mode N"); decode = TP4/EP4 + DCP4 + EAGLE 5/1/6). Run labels: `pdBe-r1` = first
eager correctness gate, `pdBe-r5g` = graph-mode gate on the final branch head, `pdBeperf-rN` = perf rounds.

| Run / item | Reference | Value | Delta | Conc. | Shape | Date | Status | Evidence |
|---|---|---|---|---|---|---|---|---|
| Upstream main, ROCm, `--dcp-size 4`, no backend flags | — | crash in decode graph capture (`cos_sin_cache`) | — | — | mixed TP4 | 2026-10-20 | info | second-hand (PR #44322 review) |
| Upstream main, ROCm, triton forced | no DCP: `29`, passkey 3/3 | `"Comments"`, passkey garbled | — | 1 | mixed TP4/EP4 | 2026-10 | info | second-hand (PR #44322 body) |
| CPU unit tests (T1-T3 + DPA fan-out) | fail-first on old code (T1, T2) | 27 passed, 18 subtests | — | — | CPU | 2026-10-21 | fixed | experiment |
| pdBe-r1: eager decode, sim off, real draft | expected `29`, passkey 3/3 | math `29` x2; passkey 8K/34K/96K PASS | — | 5 requests | PD DPA4 -> DCP4 | 2026-10-21 | fixed | experiment |
| pdBe-r1 prefill log | predicted 4 x 351.0 MB (mode N, chunk 8192) | `PD DCP pack buffers allocated: 4 x 351.0 MB` per DP rank; decode KV 9,764,096 tokens | — | — | same | 2026-10-21 | info | experiment |
| pdBe-r5g: CUDA graph, sim off (branch head 93034eba91) | same gate | PASS, real accept length 2.85 (mode N; not compared against a mixed server, T4c not run) | — | 5 requests | same | 2026-10-22 | fixed | experiment |
| 40-concurrent sim-off check, full GSM8K, real-acceptance comparison (T4b-T4d, T4f) on this DCP4 PD decode | — | **not done** | — | 40 | same | — | open | — |
| Related layout: DP2 x DCP2 PD decode, graph, sim off, 40 concurrent | eager 0/40 | garbled 3/200, 13/240, 27/320 (unbisected) | — | 40 | PD DPA4 -> DP2xDCP2 | 2026-10-22 | open | experiment |
| First scored perf: pdBeperf-r4 A2 (AgentX C40, sim 3.61) | non-DCP PD baseline e2g A2 (DPA4 decode, earlier pack-up) 22,114 tok/s/chip (TPOT 12.1 ms) | 18,321 tok/s/chip (TPOT 19.7 ms) | -17.2 % | 40 | same | 2026-10-21 | rejected (perf belongs to the parent) | experiment, single run; not a one-variable A/B (r4 also had ROCm debug agent on, index_share false, max-running 64) |
| Effort | design estimate 60-120 lines in 3-4 files, no kernel change | 4 PD-enablement commits; branch 31 commits | — | — | — | 2026-10-22 | info | experiment |

Noise band / replicates: the correctness gates are pass/fail with 5 requests each, one round each (no replicate). The
perf row is a single A2 run; closed-loop AgentX mixes on this campaign varied by > 3 % between runs, so treat
differences under ~3 % as noise. Perf conclusions about DCP vs DPA are in the parent handoff `decode-dpa-vs-dcp`.

## Environment

Placeholder environment; see `items/env/environment.md`.
- Hardware: 8 x AMD Instinct MI355X (gfx950) on `<node-A>`; prefill GPUs 0-3, decode GPUs 4-7 (same-node PD, Mooncake
  over XGMI via HIP IPC; RDMA NICs present but filtered out). Prefill as ran: TP4 + DPA4, mem 0.85, chunk 8192,
  HiCache on (48 GB host pool in pdBe-r1, 450 in perf rounds), no EAGLE. ROCm debug agent was ON in pdBe-r1 .. r4. Later cross-node use: `<prefill-node>` -> `<decode-node>`.
- `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches): built on the upstream SGLang ROCm v0.5.22 image
  (rocm720, mi35x, 2026-10-20 build) + the earlier local image recipe + Mooncake rebuilt with Mooncake PR #4340. In-image: sglang 0.5.22.dev20261020 (contains #43735), aiter 0.1.25.dev178, triton 3.7.0 (ROCm 7.2.0),
  torch 2.9.1+rocm7.2.0, ROCm 7.2.0.
- SGLang source mounted over the image's `python/sglang` on **both** legs: main `fda84f80b7` + PR #44322 (merge
  `4792dc0e52`) + 31 local commits (head `93034eba91`; the gate pdBe-r1 ran at `ae529c96bf`). The overlay shadows any
  patched sglang inside the image, so 9 image-recipe patches had to be re-cut as commits on the branch.
- Model: `${MODEL_DIR}` = GLM-5.2-MXFP4 (64 heads, 78 layers, kv_lora_rank 512, rope 64, index_topk 2048, indexer
  21 `full` + 57 `shared` layers, 1 NextN draft layer), fp8_e4m3 KV, DSA page 64.

## Watch out

- **Upstream rejects, ROCm main garbles silently.** A garbled DCP decode still produces fluent text whose first tokens
  are right. Gate with exact-answer prompts and long-context recall (passkey at several lengths), never with "it
  answers".
- **5-request gates are not concurrency correctness.** The DCP4 PD decode passed only 5-request sim-off gates; the
  40-concurrent sim-off check, full GSM8K and real-acceptance comparison were never run on it. The sibling layout
  DP2 x DCP2 garbled under 40-concurrent graph mode (3/200 .. 27/320) while eager was clean 0/40.
- **Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`) is timing-only**; it hides a mis-sent draft KV. Use a real
  accept length vs a mixed DCP server as the PD wiring check (near 1 = broken draft path).
- **`attn_tp % dcp == 0` is documented but not enforced by any launch guard.** DCP groups are contiguous slices of the
  TP group, so DP4 x DCP4 (attn_tp 1) would put one DCP group across four DP replicas with different batches. Runtime
  behaviour unverified: do not run it.
- **Flags not to pass on the DCP decode** (branch state 10-21): `--enable-hierarchical-cache`,
  `--disaggregation-decode-enable-radix-cache`, `--disaggregation-decode-host-receive-threshold < 1`,
  `--disaggregation-decode-allocation-policy prefill_complete`, `--enable-dp-attention`. Several of these were levers on
  the non-DCP baseline: list what a new mode disables before planning.
- **Mode N (prefill without EAGLE)**: the sharded-draft code path is not exercised (0 draft entries); the decode draft
  reads stale/zero prompt KV and the first draft step runs eager (no seed). Target output stays exact, draft quality on
  long prompts drops. Mode S (prefill with the decode's EAGLE flags) exercises the relayout. Under DCP the MTP seed is
  not remapped to local slots (code read; correctness under DCP not verified).
- **Pack buffers are allocated after KV sizing** on the first decode registration (4 queues x chunk x per-token bytes:
  1.4 GB/GPU at chunk 8192, ~6 GB/GPU at 32768): lower prefill mem fraction or chunk, and grep the log line.
- **Replicated state costs x W** in memory and on the wire (index-K replicated on every DCP rank; ~57 KB/token to a
  DCP4 decode vs ~48.4 KB DPA -> DPA, all leaving one prefill GPU with a DP-attention prefill). Arithmetic, not measured.
- **Prefix alignment**: the token plan needs `decode_prefix_len % (page x W) == 0`; with decode radix off it is 0.
- **Image/branch skew**: grafting the DCP branch onto another tuned stack needs a mixed smoke first (compiled parts may
  mismatch), plus the stack's own patches (cross-node Mooncake rail/timeout/MR-chunking patches, a PP non-first-stage
  crash fix in `deepseek_v2.py`, PP non-final-chunk wait event). Combinations never run anywhere were PP prefill ->
  DCP decode, prefill MTP + DCP decode, cross-node fan-out, DCP decode + custom all-reduce (second-hand plan).
- **The AgentX result JSON records `decode_dcp_size: 1` even for DCP4 runs**: verify DCP from the server args.
- ROCm debug agent ON aborted a prefill scheduler in 2/2 perf runs on amdgpu 6.16 nodes (cause not established); keep it
  off for perf.
- **The sharded-draft relayout was never exercised on GPU**: all gates ran mode N. Before trusting real acceptance with
  a prefill that runs MTP, run the mode-S gate (passkey + real accept length vs a mixed DCP server).

## Open directions

GLM-5.2 results here are priors, not rules.
- **Not tried / not isolated on GLM-5.2**: mode-S GPU gate (sharded-draft relayout, CPU T1/T2 only); T4b-T4d, T4f and the
  40-concurrent sim-off check on the DCP4 PD decode; the MTP-seed A/B (`SGLANG_DSA_DCP_PD_DROP_MTP_SEED`, R2; the seed is
  not remapped to local slots); TP4 vs DPA prefill as the DCP feeder (balanced 1:1 vs one-GPU fan-out, unmeasured);
  DP2 x DCP2 graph-mode garble (unbisected); index-K sharding (prepared, not built; `dcp-memory-overheads` in the parent);
  CUDA path (kept rejected); DCP decode with decode radix or HiCache (#40263, #45205; forbidden on the 10-21 branch).
  The only perf row (pdBeperf-r4, -17.2 %) was not a one-variable A/B.
- **When the verdict could flip (inference)**: a model whose replicated per-token state (index-K, draft) is small next
  to the latent KV, or with index-K sharded, so DCP's /W capacity is not eaten (GLM-5.2: +15-30 % estimate became -6 %);
  very long contexts, where split-indexer levers were largest (`dcp-step-levers`); a PD setup with decode prefix reuse,
  where the mixed-mode capacity win (3.1x KV -> 93 % hit) could apply; an engine version where #46824/#46826 landed.
- **If this lever stalls**: stay on DPA (`decode-dpa-vs-dcp`), or change shape instead: P:D ratio / instance count and
  DEP decode (`shape-pd-ratio-instances`, untested on our stack), PP prefill (`prefill-pp4-tp1`), decode prefix reuse
  (`context-resend-decode-radix`), async CPU KV tier (`async-cpu-tier`). Re-diagnose the binding stage first
  (`bottleneck-history`).
- **Cheap analysis before a GPU run** (open with LSP/serena on the engine source): the guard `_dsa_dcp_overrides`
  (arg_groups/model_overrides/deepseek_v2.py) and `pd_disaggregation_hook.py`; `requires_dcp_relayout`,
  `prepare_dcp_token_item_lens`, `build_dcp_token_transfer_plan` (disaggregation common/conn.py), `send_kvcache_dcp`
  (mooncake/conn.py), `dcp_pack.py`; draft sharding in `model_config.py` / `kv_cache_configurator.py`; LSE return in
  `triton_sparse_mla_decode.py`. Search upstream (`gh search prs/issues "DCP" "DSA" repo:sgl-project/sglang`): #43735,
  #44322, #46824, #46826, #45205, #39731, #40263, pack PRs #35762/#40376/#40284/#40500. Read: the startup log lines
  (below), real accept length vs a mixed DCP server, and the parent's matched-load decode step (DCP 55.5 vs DPA 41.9 ms
  at N=24). Inference: if the per-buffer table shows replicated state cancelling the capacity gain and decode reuse is
  off, the perf experiment is likely unnecessary; if upstream already merged the guard and relayout, enablement work
  shrinks to the correctness gates; a mode-S real accept length near 1 is decisive for a broken draft path.

## Mechanism (evidenced)

All by code read of the local branch (main fda84f80b7 + #44322) unless marked.
- Decode DCP layout: widened slot `s` lives on rank `s % W` at row `s // W`; the allocator page widens to `P*W`
  (64 x 4 = 256). Every rank still computes latent KV and index-K for all tokens; only the latent *write* is filtered.
- Per decode/verify layer: Q all-gather over DCP (or replicated q-proj when active), indexer over the full replicated
  index-K (not reduced by DCP), attention over owned top-k slots, a2a merge of partial outputs + LSE. Saved: latent KV
  memory (/W) and sparse KV reads; unchanged: attention FLOPs, indexer scoring, GEMM/MoE; added: Q gather, merge
  collective, top-k remap, index-K memory x W.
- The PD failure without the fix: on ROCm the DSA draft KV is sharded like the target (#44322), but the DCP1 -> DCP-N
  relayout assumed a replicated draft (draft geometry checked at page scale `P*W`) and raised
  `ValueError("PD DCP draft head slicing is unsupported for pure MLA ...")` in Mooncake (inferred from code, never run).
  The fix is validated by CPU tests T1/T2 only: every GPU gate ran mode N (prefill without EAGLE, 0 draft entries),
  which does not reach the sharded-draft path. Mode S (prefill with EAGLE) was never run on GPU in this bring-up.

- MTP and graphs under DSA DCP (code read): EAGLE only as a chain (`--speculative-eagle-topk 1` enforced); decode,
  verify and draft CUDA graphs are allowed (no hook disables them); prefill graph is off. On HIP the draft runs under
  DCP, sharded like the target (Q gather + a2a every draft step); on CUDA the draft is replicated with dcp 1.

## Sub-items

### 1. The porting checklist (synthesis; each item backed by a code read or a failure in the sources)
1. The sparse/MLA decode kernel must return the **LSE** so per-rank partial outputs can be merged (missing LSE = garble).
2. The latent-KV write must be DCP-sharded (`slot % W == rank`, row `slot // W`); any fused rope + cache-write kernel
   must be gated off or made DCP-aware (#44322 disabled the ROCm fused rope + cache write under DCP).
3. Decide and document every auxiliary state (index-K, draft/MTP KV, seeds, hidden states) as **sharded or replicated**,
   then check that the PD relayout handles exactly that layout.
4. Relax launch guards narrowly (only the shape validated).
5. Size the pool honestly: replicated state x W; a sharded draft counted once (the branch still multiplied draft KV by
   W, about 4 % of slots lost per a teammate's code read, second-hand; see `dcp-memory-overheads` in the parent handoff).
6. Q projection: check that q-replication actually activates for the weight dtype (log `prepared full-head Q weights for
   78 MLA layers`; `0 layers` = inactive; see `dcp-step-levers`).
7. A DP1 DCP decode holds all requests in one batch: CUDA-graph max bs and max-running must cover the total running
   count (set them equal to avoid eager full-width DSA buffers).
8. Router DP-rank affinity off (decode has one DP rank).
9. PD transfer: each prefill rank fans out to all W decode ranks; pack buffers are allocated lazily after KV sizing.
10. Gate with sim-off long-context recall (passkey 8K/34K/96K) + a math prompt: eager first, then graph, then
    40-concurrent.

### 2. Per-buffer layout (GLM-5.2, P = 64, W = 4)

| Buffer | Prefill (DCP1) | Decode (TP4 + DCP4, ROCm) | Transfer |
|---|---|---|---|
| Target latent KV, 78 layers, fp8 576 B/token | full, page 64 | striped: rank r holds slots `s % 4 == r` at row `s // 4` | token relayout + pack: each decode rank gets ~1/4 of tokens |
| Draft (NextN) latent KV, 1 layer | full, page 64 | ROCm: striped like the target; CUDA: replicated over widened slots, page 256 | **new**: on ROCm treated as a target entry (same rows, same pack) |
| Target index-K, 21 `full` layers (57 `shared` elided), 132 B/token, 8448 B per 64-slot row | page 64 | **replicated**, rows addressed by widened slot // 64 | generic DSA state page path; every decode rank receives the full index-K |
| Draft index-K | page 64 | ROCm: same geometry as target; CUDA: rows of 64 x W slots | ROCm: page path; CUDA: mismatched, kept rejected |
| DSA kpool tail | n/a (index_kpool 1; kpool > 1 rejected under DCP) | n/a | none |
| Aux: tokens, hidden states, EAGLE top-k, DSA top-k seed | per request | per request (seed not remapped to local slots under DCP) | aux path |

### 3. Token relayout formula
Target position `p` -> decode rank `p % W`, row `page[p / W / P] * P + (p / W) % P`. Draft rows (when replicated): identity
over the virtual page `P*W`. Requires `decode_prefix_len % (P*W) == 0` (0 with decode radix off). Index-K pairing works
because one 256-slot decode page holds 256 consecutive positions = four 64-slot index pages on both sides (proved by T3).

### 4. Sharded-draft relayout (local commit `a6bdc7894d`, `items/code/sharded-draft-relayout.patch`)
- Design: derive "sharded vs replicated" from the decode's published draft item lengths (sharded if dst bytes/page ==
  src at page scale P, i.e. P x 576; replicated if == src x W at page scale P x W; anything else raises).
- As implemented (code read of the patch): the prefill applies the decode's draft-sharding rule from the shared model
  config (`dsa_draft_shards_under_dcp`, both peers serve the same model on the same platform), then validates it
  against the decode's published draft item lengths in `prepare_dcp_token_item_lens(..., draft_sharded=...)`, which
  raises "PD DCP source/destination KV geometry differs" on a mismatch. On send, a sharded draft sets `num_draft = 0`
  so the draft rides the target plan rows and the same pack (one gather). NIXL/Mori raise `NotImplementedError` on a
  sharded draft. Upstream draft: sglang #46824 (CPU 40 passed + 53 subtests).
- Evidence: CPU T1/T2 (fail-first). Not exercised on GPU: pdBe-r1 / pdBe-r5g ran mode N, which sends no draft entries
  (the pack-up lists pdBe-r1 as this commit's GPU evidence; the runbook's code read says mode N skips the path).

### 5. Guard scope (local commit `228263d116`, `items/code/pd-guard-rocm-dcp-decode.patch`)
Allows `disaggregation_mode == "decode"` on HIP only. Kept rejected, each with a reason: DSA DCP on a prefill server
(unneeded, unvalidated), CUDA (replicated draft index-K rows of 64 x W slots do not match the prefill page), decode
HiCache. New error text: "DSA DCP with PD disaggregation is supported only as a DCP1 prefill feeding a ROCm DCP decode."
Upstream draft: sglang #46826 (depends on #44322, merged 2026-10-28, and #46824). Status open.

### 6. Layout validity
| Layout | attn_tp | Valid? |
|---|---|---|
| DP4 / DCP1 (non-DCP baseline) | 1 | yes |
| DP1 / DCP4 (used) | 4 | yes; pdBe-r1 passed |
| DP2 / DCP2 | 2 | structurally consistent; ran, but garbled in PD graph mode (sibling `dp2-dcp2-hybrid`) |
| DP4 / DCP4 | 1 | **no** (`attn_tp % dcp != 0`), and **no guard rejects it** |

### 7. Risk register written before the first GPU run (evidence status -> decisive check)
R1 index-K page pairing wrong (inferred -> T3 + passkey); R2 PD MTP seed mishandled (inferred -> real accept length,
`SGLANG_DSA_DCP_PD_DROP_MTP_SEED=1` A/B); R3 pack buffers OOM the prefill (arithmetic -> lower mem 0.03 or chunk 16384,
watch the log); R4 Mooncake HIP IPC cannot register the staging buffer (unknown -> one 32K smoke, grep registration
errors; fallback per-token RDMA is correct but slow); R5 DCP excludes DP attention so decode is TP4, not DPA4 (code ->
perf phase); R6 DPA prefill fan-out under-reports `required_dst_info_num` (code read says 4 -> e2e DPA arm); R7 image vs
branch skew (fact -> run both legs from the branch on the v0.5.22 base). Outcome: pdBe-r1 passed math + passkey through
the DPA prefill (the e2e checks for R1 and R6, at 5 requests) and logged the predicted pack-buffer size (R3 sizing);
R2 was not tested (mode N sends no seed).

### 8. Test ladder
CPU (fail-first where code changes): **T1** draft geometry resolution (sharded P x 576 -> sharded; replicated P x W x 576
-> replicated; else raise). **T2** sharded-draft plan with numpy buffers (fill rows with position ids, apply each rank's
blocks, assert rank r row s//4 holds p; chunked sends; partial last page). **T3** index-K pairing (random page-granular
prefill slots vs random 256-slot widened decode pages; prefix 0 and 256; lengths 1/63/64/65/255/257/10,000; elided
layers). Plus a DPA-prefill fan-out test (one attn-TP1 prefill rank feeds 4 DCP decode ranks).
GPU: **T4a** math `29` + passkey 8K/34K/96K 3/3; **T4b** GSM8K sgl-eval 200 (within 2 points of mixed DCP4);
**T4c** real accept length, 4 prompts x 400 tokens greedy (within 0.3 of mixed); **T4d** teacher-forced logprob agreement
vs a mixed-vs-mixed control; **T4e** DPA prefill arm; **T4f** stress (128K prompt, 32 concurrent 32K, prefill-side prefix
hit). Done: CPU tests, T4a eager + graph. Not recorded as done: T4b, T4c, T4d, T4f.

### 9. Bring-up order and eager caveat
(1) eager decode, sim off: math + one 32K random prompt, `max_new_tokens 16`; (2) passkey 8K/34K/96K, repeated so the
router spreads them over prefill DP ranks; (3) repeat with decode CUDA graph (capture ~30 min cold; cold decode JIT
~11 min was observed); (4) GSM8K vs mixed DCP4 and the non-DCP PD; (5) perf smoke with simulated acceptance at C16,
then the full protocol; (6) stress; (7) mode S only for acceptance debugging. Eager caveat: when `seq_lens_cpu` is
absent, a recipe patch builds the DSA page table at full `req_to_token` width (repeated per draft token for verify), so
eager steps at large batch cost memory and time; keep eager at low concurrency (this full-width allocation later caused
runtime OOMs in DCP decodes, per a teammate's note; see `dcp-memory-overheads` in the parent handoff).

### 10. Startup log lines
Positive: decode `dcp_size=4`; DSA backends `triton`; `max_total_num_tokens` ~9.2M at mem 0.85 (mixed DCP4 showed
9,267,456; pdBe-r1 decode KV 9,764,096); draft pool not replicated (~2.4 GB per rank); with `KEEP_KV_B_BF16`:
`prepared full-head Q weights for 78 MLA layers`; prefill: `PD DCP pack buffers allocated: 4 x 351.0 MB` (mode N, chunk
8192; mode S would be 79 entries = 355.5 MB). Must be absent: `draft head slicing`, `geometry differs`,
`item length mismatch`, `Rejecting state transfers`, `falling back to per-token RDMA`. Keep `MC_LOG_LEVEL=INFO`.
Informational: a one-time `gfx950 fused DSA indexer declined this call: row count is outside [1, 48]` shows the verify
step uses the standard indexer path.

### 11. Inert knob
`SGLANG_DSA_DCP_OWNED_PREFILL_RATIO` (default 3.0) has no effect on a PD DCP decode: it is consulted only for an extend
without speculation, and a PD decode's first batch is prebuilt with no forward. It matters only for mixed serving or a
DCP prefill.

### 12. Transfer volume per token (derived from config, not measured)
Latent (78 + 1 draft) x 576 B = 45.5 KB; index-K (21 + draft) x 132 B ~= 2.9 KB.
| Prefill -> decode | Bytes/token summed over decode ranks |
|---|---|
| TP4 -> TP4 (non-DCP, MLA replicated) | ~194 KB |
| TP4+DPA -> TP4+DPA | ~48.4 KB |
| TP4 -> TP4+DCP4 (1:1) | ~57 KB (45.5 striped + 4 x 2.9 replicated), ~14 KB per rank pair |
| TP4+DPA -> TP4+DCP4 | ~57 KB, all from one prefill GPU fanned out to 4 |
The design recommended a TP4 prefill (balanced 1:1); the DPA prefill (known-good) was used. Which is faster is unmeasured.

### 13. Code map and effort
The branch diff vs main is 53 files, +2844/-160 (file list and hunk headers only were read): kernels (triton sparse-MLA
decode with LSE), KV write (fp8, DCP-sharded), pool sizing, DSA backend/indexer (incl. split decode indexer), PD transfer
(common/mooncake/nixl/mori conn, decode/prefill, eagle_disaggregation), model and config guards. New env, all default
off/neutral: `SGLANG_DSA_DCP_PD_DROP_MTP_SEED`, `SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER`, `SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON`,
`SGLANG_DSA_DCP_KEEP_KV_B_BF16`, `SGLANG_LOG_DECODE_SEQ_LENS`. Enabling PD took 4 commits (relayout, guard, seed A/B env,
fan-out test); the rest was recipe re-cuts (9), split indexer (6), q-rep bf16, DP2 fixes, a cancel-hang fix, an
offloader fix, diagnostics. Lesson: enablement is small; making it fast and stable on a production stack is most of the work.

### 14. Grafting onto an existing tuned stack (second-hand, a teammate's plan)
Mount the DCP overlay on the stack's own image (keeps its cross-node Mooncake patches: dest-local rail, ACK timeout,
1 GiB MR chunking) and smoke a mixed DCP4 server first; port the PP non-first-stage fix (`config.hidden_size` instead
of `embed_tokens.embedding_dim`) and the PP non-final-chunk wait event; validate never-run combinations (PP4 prefill ->
DCP4 decode, prefill MTP + DCP decode where real accept should stay near the mixed value, cross-node fan-out, PP +
HiCache, DCP decode + custom all-reduce) with sim-off correctness before perf. Decode start config: TP4 DCP4 EP4 no DPA,
mem 0.85-0.88, graph bs >= 96, router affinity off; `--decode-input-demand` no longer applies. The teammate's first +15-30 %
capacity estimate was corrected to -6 % (index-K replication; teammate's later measurement).

## Sources

- DCP4-PD pack-up (2026-10-22): design `pd_dcp_dsa.md` §0-7, runbook `t4_runbook.md`, `perf_layouts.md` §1,
  `perf_knobs.md` K3, answers `dcp_q1_q2.md`, research `r_sglang-amd-dcp.md` §3-4, `r_inferencex-glm52-dcp.md` §4,
  `patches/README.md`, `results/RESULT.md` §0-6, `working_process.md` Phase 2-3, `RUN_BEST_DCP.md`, `environment.md`.
- Patch inventory (2026-10-27): INDEX D10-D31, D10 review body, PR_STATUS.
- Teammate notes: DCP4-PD analysis (2026-10-22) §5-6; DCP4 improvement plan (2026-10-23) §4.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/pd-guard-rocm-dcp-decode.patch` (unreleased historical overlay, diff or raw log).
- `items/code/sharded-draft-relayout.patch` (unreleased historical overlay, diff or raw log).

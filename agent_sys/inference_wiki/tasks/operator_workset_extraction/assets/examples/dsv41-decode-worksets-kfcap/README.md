# DSv4.1-Flash decode operator worksets (5 ops, real-routing / real-indexer capture kfcap_v3121), SGLang 1.0 nightly PD D engine, MI355X

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:workset-extraction` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `evidence:historical`

**Source** Infera Knowledge handoff `dsv41-decode-worksets-kfcap` (release proposal, pending source review). This public extract preserves selected artifacts of the recorded run.

The extract retains case contracts and weighted/live shape evidence for five operators, the production timing anchors and final remeasurement records. The original real-routing tensor and approximately 56 GB of real index captures are external. Preserve those dependencies when comparing exact outputs. The public tables support review of workload coverage and the selection decision.

## Purpose

Five KernelForge-ready operator worksets for the decode (D) engine of the SGLang PD-disaggregated
DeepSeek-V4.1-Flash deployment on 8x MI355X (gfx950): routed MoE experts (`dsv41_moe_experts_decode`),
sparse MLA decode attention (`dsv41_sparse_mla_decode`), mHC sublayer boundary chain (`dsv41_mhc_boundary_decode`),
dense MXFP8 GEMMs (`dsv41_mxfp8_gemm_decode`) and the DSA indexer chains (`dsv41_indexer_decode`). They match image
`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (digest
`sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`, sglang 5d521f0d2a, aiter 581579ab), D
layout TP4 / attention-DP4 / EP4, DSPARK block 5 (verify rows T = 6 x graph bucket, draft 5 x bucket), simulated
accept 3.51, at medium concurrency (D running requests per rank < 40, bins S = 1-20, M = 21-40). Built 2026-12-02/03
by `make_ws.py` (generator) from code reads of the image sources, the tool2 per-op shape export and a real-text
capture `kfcap_v3121` (a data directory name only; cluster-1 node-A, 2026-12-03 05:40-07:00Z) that recorded MoE routing and 63 DSA indexer chains
from an in-process `sglang.Engine` with the D flags on AgentX trace text. Takeaway: in the calibrated e2e D profile
(c320, bs ~37/rank, run v200c2) the five covered families are 63.3% of decode-step GPU time, one basis throughout:
VERIFY+DRAFT kernel time 36.14 ms per step (HOT_OPS calib column; MoE 32.3%, dense FP8 GEMM 13.3%, sparse MLA 8.0%,
mHC 6.4%, indexer 3.2% [my arithmetic]); collectives (20.1%) are not a kernel workset. Real routing changed the MoE picture: the incumbent touches 5-44 local experts per call
(uniform: 27-96) and runs at 49-61% of 8 TB/s instead of 71-79%. These worksets fed three Forge rounds 2026-12-03/04
(sealed re-measure, cumulative vs the production incumbent, bin S / M, round 1 -> 2 -> 3: mHC 1.580/1.487 -> 1.784/1.756
-> **2.043/2.031x (the first and only op at the 2x target)**, sparse MLA 1.423/1.490 -> 1.448/1.534 -> 1.522/1.652x,
indexer 1.146/1.201 -> 1.224/1.316 -> 1.341/1.407x, GEMM 1.052/1.090 -> 1.145/1.166 -> 1.169/1.182x, MoE 1.065/1.076 ->
1.156/1.140 -> 1.152/1.147x); the worksets were also mapped onto AKLR contracts, with only part of the round-3 kernels
ported (mHC kw2, GEMM split-K rows and the indexer round-3 top-k are not in the AKLR PRs, so AKLR does not carry the
mHC 2x; section "Forge coverage over time and AKLR mapping"). The full kit is infera commit
`626535bab27ca4731e172acaeef88d2de9610e21` (branch `dev/yihou/dsv41`), path
`yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204` (part 3 = this workset + Forge round 1).
Transferability tags: [arch:DSA indexer], [arch:MoE A8W4 MXFP8xMXFP4, EP], [arch:mHC], [arch:sparse MLA fp8 trailer KV],
[arch:MTP/DSPARK verify rows]; the method (capture real routing / real indexer state, cold-rotated graph timing,
gate = incumbent worst SNR - 3 dB, anchor vs in-model per-call time) is [agnostic].

## Interface

Layout (`items/codes/dsv41_decode_worksets.packup_20261204/`):

- `scripts/kit/build/make_ws.py` - generator. CLI: `make_ws.py build OUT_DIR [--img-src DIR]` (writes `ws_<op>/`
  protected worksets + `engine_<op>/` editable kernel sources copied from aiter 581579ab / sglang 5d521f0d2a),
  `make_ws.py seal WS_DIR --gate DB [--anchor JSON]` (writes `scripts/gate.json`, refreshes protected sha256 list),
  `make_ws.py refresh WS_DIR` (re-derives `tests/cases.json` after data is staged: MoE `data/routing.pt`, indexer
  `data/idx/`), `make_ws.py verify WS_DIR` (re-hash protected files; exit 1 on drift). It resolves three source trees
  relative to itself (see REPRODUCE.md sec. 1.0): `<dir>/prep/aiter_src`, `<dir>/research/sgl5d5/python`,
  `<dir>/forge/img_src`.
- `scripts/kit/build/ops/op_<op>.py` - PROTECTED case builder + reference per op (`build(c, n)`, `reference(c, inp)`,
  `GATE_CEILING_DB`); `entries/<op>_decode.py` = editable production entry; `entries/baseline_*.py` = incumbent;
  `common/wsk.py` = shared driver (cold-rotated CUDA-graph timing, gates, per-bin verdict); `briefs/` = Forge briefs.
- `scripts/kit/stage/ws_dsv41_<op>/` - the staged worksets as built 2026-12-03 04:25Z (`workset.yaml`,
  `run_correctness.sh`, `run_performance.sh`, `operators/<op>/{forge_program.md, invocation_spec.json, run_forge.sh,
  scripts/, tests/cases.json}`). Pre-seal copies: `gate.sealed` is null and the indexer `cases.json` is empty until
  `refresh` runs with the capture data staged. The sealed copies that Forge rounds 1-3 consumed are NOT in this
  handoff (they exist only inside the NFS archive
  `${NFS_ROOT}/dsv41_decode_kf/forge_status_campaigns/final_20261203/forge_results.tgz`, not re-checked at pack
  time); re-create them with `refresh` + `seal` and the gates listed below.
- `scripts/kit/capture/` - kfcap capture: `kfcap_engine.py` (in-process Engine on AgentX text), `sitecustomize.py`
  (hooks recording MoE routing at `aiter.fused_moe.fused_moe` and indexer chains), `route_convert.py` (-> `routing.pt`,
  drops calls within 120 calls of any > 960-row call = prefill chunk tails), `chain_compact.py` (cuts page pools to the
  referenced pages), `dsv41_nt_d.env` (D-engine env names/values, no secrets).
- `scripts/kit/anchor/inmodel_us.json` - in-model per-call anchor (tool2 per-op graph replay, cold weights, us/call).

Per definition (axes; dtypes; production kernel; cases x weights = calls/step; sealed gate):

| op | shapes / axes | production kernel (image) | cases (bins) | weight/step | gate (dB) |
|---|---|---|---|---|---|
| MoE experts | hidden bf16 [R,5120], R = 4 x 6 x bucket; w1 fp4x2 [96,4608,2560], w2 [96,5120,1152], e8m0 scales; topk ids/weights [R,6]; 96 local of 384 | aiter `fused_moe` A8W4: opus sorting, fused_mx_quant_moe_sort, FlyDSL `mfma_moe1_silu_mul_afp8_wfp4`, `gemm2_a4w4_port` | 21 buckets (14 S + 7 M), captured routing | 40 | 30 (guard = gate, atomic stage 2) |
| sparse MLA | q bf16 [T,1,64,512]; fp8 trailer KV [pages,256,1,584]; SWA idx [T,1,128] + compressed [T,1,512] int32; T = 6 x bucket | aiter `pa_decode_sparse` (gluon `_sparse_mla`) + sglang split reduce | 21 | 38 (layers 2-39) | 25 |
| mHC boundary | x [M,5120] bf16, residual [M,4,5120], post/comb/pre_prev; hc_fn [24,20480]; 8 outputs incl. MXFP8 | sglang `_hc_boundary_partial` + `_rmsnorm_sinkhorn` | 21 | 79 | 28.402 |
| dense MXFP8 GEMM | xq e4m3 [M,K] + ue8m0 [M,K/32]; w e4m3 [N,K] + ue8m0 32x32; out bf16; (N,K): wqkv_a 1792x5120, wq_b 32768x1280, wo_b 5120x8192, gate_up 4608x5120, down 5120x2304 | aiter Triton `_gemm_afp8wfp8` (group32 table) | 105 (5 GEMMs x 21) | 40 each | 45 |
| DSA indexer | captured chains page8 / plain / source x L 4k..307k x rows 6..240 | FlyDSL `pa_mqa_logits_fp4(_rowgroup)` + JIT HIP topk v2 (k 512), `select_candidate_blocks_hip`, `topk_within_candidate_blocks_page8` | 27 (re-measure set) | 4 | 20 (= worst-row top-k recall 0.99) |

Blobs that cannot be random: MoE routing (`results/kfcap/routing.pt`, 391,589 B, sha256
`1c6a1330c91cb3df63eda99698416af7abad11490769604c5518e25ca1c4d47d`; uniform routing overstates touched experts 2-6x
and moves the incumbent from 49-61% to 71-79% of peak) and the indexer chains (index-K pools, block tables, seq lens
and the engine's top-k outputs at real L; random indices hid a selector overflow on a prior model). The 63 chains
are NOT in this handoff: `${NFS_ROOT}/dsv41_decode_kf/kfcap_v3121/idx/` on cluster-1 NFS, 63 files,
56,449,264,394 B (dir 56,452,183,921 B with routing + logs, 71 files); per-file sha256 (52 files) or size+mtime (11
files > 2 GB) in `results/kfcap/kfcap_v3121_sha256.txt` and `results/kfcap/kfcap_idx_size_mtime.txt`; capture log
`${NFS_ROOT}/dsv41_decode_kf/kfcap_v3121/logs/kfcap.log` 1,161,405 B sha256
`2c0e4d51145a6b06f8f82ee21a0771e580a922844a226e456c9a7a2e193daf9c`. Weights, activations, KV values and GEMM operands
are seeded synthetic with live shapes/dtypes/layouts (MoE weights via aiter per_1x32 quant + shuffle_weight_a16w4).

What a KF task needs per op: editable kernel files are listed in each `workset.yaml` `editable:` (e.g. MoE:
`aiter/fused_moe.py`, `aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage*.py`, `mxfp4_gemm2.py`); scored cases =
`tests/cases.json` (bins S/M, weight = calls/step, equal weight per graph bucket); per-call anchors =
`anchor/inmodel_us.json`; verdict per bin = sum w t_base / sum w t_cand, >= 2.0 TARGET, [1.5, 2.0) E2E-CANDIDATE,
< 1.5 PACK-ONLY. Only the sealed independent re-measure is a claim (Forge's own score is a search score).

## Boundary

Covered: verify-phase decode calls of the five families at every graph bucket of bins S and M (rows 6-240), the D
layout above, image 5d521f0d2a/581579ab. Not covered: draft-phase calls (DRAFT is 7-8% of step GPU time), the
stats-only mHC boundary of the first layer, sparse MLA SWA-only layers 0-1, wo_a batched GEMM, lm_head / hipBLASLt
bf16, router / act-quant / elementwise glue, and collectives (~20% of the step, cross-rank wait included - a
deployment lever, not a kernel). Distribution: the bin split S/M is from the live v200mp D log (2026-12-02 14:13-14:33Z,
1269 step lines at running 1-20, 2455 at 21-40); the per-bucket probability inside a bin is NOT measured - the
workset weights every graph bucket equally ("no occupancy weighting yet", `workset.yaml`), so this is ASSUMED.
Routing and indexer state are captured on AgentX text under greedy decoding with DSPARK accept 5.97-6.00, not
serving sampling; whether routing differs in serving was not investigated. References vs production: GEMM, sparse
MLA, mHC and MoE references are independent fp32 torch; the indexer reference is the engine's own recorded outputs
(not independent) and its timing is unanchored (`PASS-UNANCHORED`). GEMM and mHC anchors FAILED (workset 16-22%
faster than tool2/calib for wqkv_a / gate_up / down; mHC ratio 0.82-0.88 vs tool2 but 1.00 vs the calibrated e2e
kernel) and were overridden by the leader; the cause is not measured. Per-op workset speedups do not transfer 1:1
to the step: overlay of the round-1/2 commits gave -3.1% to -7.7% offline step and an ESTIMATED -10.4% e2e step.

## How to run

`items/command` is the ordered sequence; `REPRODUCE.md` in the codes tree has the full detail. Summary: (1) stage
aiter 581579ab, sglang 5d521f0d2a `python/` and the image sources beside `forge/kit`; (2) `WSK_DEVICE=cpu python3 -P
tests/test_kit_cpu.py` (tests are in the full kit at commit 626535bab, part 3 `scripts/kit/tests/`); (3)
`make_ws.py build`; (4) stage `routing.pt` and the 63 NFS chains as `data/routing.pt` / `data/idx/`, then
`make_ws.py refresh`; (5) on a GPU node in the image: anchor (`run_performance.sh` twice vs `inmodel_us.json`), then
`make_ws.py seal --gate <min(ceiling, incumbent worst SNR - 3)>`; (6) `make_ws.py verify` after every Forge loop. To
re-capture instead of reusing kfcap_v3121: `NODE_ROLE=capture bash launch_all.sh <sched_job>` with
`KFCAP_WAVES=8192:160,131072:96,307200:24` (~1.5 h of a 4-GPU node).

## Result

Live distribution (v200mp D log, bins only): running 1-20: n 1269, step p50 23.63 ms, running mean 11.9, ctx/req
mean 162.8k; running 21-40: n 2455, step p50 34.63 ms, running mean 31.8, ctx/req mean 197.2k; all: running mean
25.6. Per-family share (HOT_OPS, calibrated e2e bs37 V+D, ms of 36.14): MoE 11.69, collectives 7.28, dense FP8 GEMM
4.80, sparse MLA 2.90, mHC 2.31, indexer 1.16, elementwise 1.58, hipBLASLt bf16 1.34, wo_a 1.07, other 2.05.
Coverage of the five definitions [my arithmetic]: 22.86 / 36.14 = 63% (an upper bound: the GEMM family also holds
wkv and draft GEMMs not in the workset).

Reference vs production (final sealed re-measure, round 1 HEADs, worst case SNR of the candidate vs the reference):

| op | reference | gate dB | worst SNR at HEAD | correctness |
|---|---|---|---|---|
| MoE | MXFP8(x) -> aiter torch_moe_stage1/2 on logical weights (fp32) | 30 | 39.59 (incumbent 36.45) | True |
| sparse MLA | fp32 gather + softmax with sink over 640 dequant keys | 25 | 51.17 | True |
| mHC | fp32 torch of hc_post / collapse / sinkhorn / RMSNorm + fp8 dequant | 28.402 (= incumbent 31.402 - 3) | 31.40 | True |
| GEMM | fp32 dequantized matmul | 45 | 55.47 | True |
| indexer | engine's recorded outputs (not independent) | 20 (recall 0.99) | 200 (identical sets) | True |

Per-op speedup by round (round 1 / round 2 / round 3 final, bin S / M), listed in order of the round-3 bin S speedup
(not weighted by share): mHC 1.58/1.49 -> 1.78/1.76 -> 2.04/2.03x; sparse MLA 1.42/1.49 -> 1.45/1.53 -> 1.52/1.65x;
indexer 1.15/1.20 -> 1.22/1.32 -> 1.34/1.41x; GEMM 1.05/1.09 -> 1.15/1.17 -> 1.17/1.18x; MoE 1.07/1.08 -> 1.16/1.14 ->
1.15/1.15x. Against the 2x per-op target: met by mHC
only (round 3, both bins). Raw (round 1, shipped): `results/remeasure_final/`, `results/round1_final_remeasure.csv`;
rounds 2-3: infera commits listed in the next section (not shipped here).

## Forge coverage over time and AKLR mapping

Sources (infera branch `dev/yihou/dsv41`, commit `cd9439778`, under `yihou/dsv41_decode_kf_20261202/`):
`dsv41_decode_kf_20261202.packup_20261204/parts/{3_forge_r1,4_forge_r2,5_overlay5_ab,6_e2e_c320}`,
`dsv41_decode_kf_20261202.packup_20261205/parts/12_forge_overlay_e2e_0523/README.md` (e2e on the AKLR image),
`.../parts/13_aklr_closing/{README.md,research/COVERAGE_ANALYSIS.md,research/aklr_submit/aklr_process.md}` (AKLR) and
`.../parts/14_forge_r3_final/README.md` (round 3); and commit `44084a898`,
`dsv41_decode_kf_20261202.packup_20261206/parts/16_r3_tool3_openai/` (round-3 offline step A/B, `README.md` section 2a and
`results/results_oai/t3ab_r3o/ab_table_r3o.md`). All e2e rows below are single runs (no replicate, no CI).

Workset rows per round. All three rounds scored the same workset definitions and gates [inferred: round 3 started from
the round-2 kit, staged the same capture kfcap_v3121, and its anchor gates 28.402 / 45 / 25 / 30 / 20 dB in the round-3
STATUS.md equal the table above; no sha256 or seal-id comparison of the sealed worksets across rounds was made]: verify
rows of graph buckets B 1-40 (rows 6-240; 21 buckets per op, GEMM 5 shapes x 21 = 105, indexer 27 chains). No round scored draft rows
(5 x bucket) or buckets B44+ (rows >= 264). What changed over time is which rows the in-model integration engaged:

| round (date) | per-op result, bin S / M | rows engaged in-model | offline step (tool3, L128k, vs production on the same node) | e2e c320 (D only) |
|---|---|---|---|---|
| r1 (12-03) | see Result; best mHC 1.58/1.49x | sparse MLA not engaged at 192 rows (B32) | cluster-1 node-B, 1.0 image, 3 ops (round-1 commits of mHC, smla, GEMM; smla not its final head): -3.1 .. -3.3% | - |
| r2 (12-03) | mHC 1.78/1.76x, smla 1.45/1.53x | smla plan covers rows <= 120 (B <= 20) | 3 ops (round-2 commits of mHC, smla, GEMM): cluster-1 node-B, -4.6 .. -4.9%; 6 ops (all five r2 heads + router top-k): cluster-1 node-D, -5.2 .. -7.7% | cluster-1 node-D, 1.0 nightly image, all five r2 heads (incl. MoE) + router top-k: D step -9.1% (running 1-20, 23.46 -> 21.32 ms) / -11.1% (21-40, 34.93 -> 31.06 ms), interactivity p50 100.73 -> 115.27 (+14.4%); D step medians ESTIMATED from D `Decode batch` lines (running x accept / gen_tput), not a kernel timer, and the running mix differs between arms (mean running per rank: overlay 23.8 vs native 25.4) |
| r3 (12-04) | mHC 2.04/2.03x (2x), smla 1.52/1.65x | smla tuned at every verify row for B <= 40 (scaled-MFMA Q.K at rows 180-240); untuned B44..B168 buckets (rows 264-1008) | cluster-2 node-G, 1.0 image, 6 ops (all five r3 heads + router top-k): -8.5% (B8, 1 rep), -7.0% (B32, 2 reps), -7.2% (B40, 1 rep); commit `44084a898` part 16 | cluster-1 node-F, AKLR 0.5.23 image, mHC + smla + GEMM + indexer r3 heads + router top-k (no MoE), no AKLR: TPOT p50 9.94 -> 8.05 ms, interactivity p50 84.30 -> 97.96 (+16.2%), tok/s/GPU 189,254 -> 198,910 |

The offline-step column compares runs on different nodes (node-B, node-D, node-G) and different heads; read it across
rounds for orientation only, as the round-3 source does for its own r2-vs-r3 table ("different node / heads"). The two
e2e cells differ in node, image (1.0 nightly vs 0.5.23), op set (r2 includes MoE, r3 does not) and metric (r2 shows D
step bins, r3 shows TPOT); they are not a controlled comparison. The interactivity p50 values are also not comparable
across the two cells: the native arms have the same TPOT p50 (9.93 vs 9.94 ms) but interactivity p50 100.73 vs 84.30;
the cause was not investigated.

The 6-op rows include the router top-k kernel (aiter main), which is not one of these five worksets. B > 40 in serving:
over the six c320 arms on the 0.5.23 image, D decode step lines at running 41-64 are 1.47% (the Forge 5-op overlay arm without AKLR, 67
of 4,567) to 3.39% (native, 134 of 3,954) [my arithmetic from the per-arm line counts in part 12]. In each arm the line
total equals the sum of the 1-20, 21-40 and 41-64 bins (the script also has bins 65-128 and above and prints only
non-empty ones), so in these windows running 41-64 is all of running > 40. A separate figure, 1.42% of that arm's decode lines
at B > 40 (mission note quoted in the part 12 smla note), differs from 1.47%; how it was counted is not recorded. The
overlay's per-bucket hit counters count eager calls plus graph-capture forwards, not replays (part 12 caveat 4); whether
any B44+ call ran eagerly in serving was not measured.

AKLR mapping (contract per op; AKLR dispatch serves exact Points only, except `any_size` axes; a Point not listed
falls back as `no_workload`). A workset graph bucket maps 1:1 to a Point row (verify rows = 6 x bucket), but the
scenario axes (in the schema name) must equal what the target server passes, so generate Points from an
`AKLR_EXPORT=1` run of the D engine on the target image (it lists graph-capture sizes, not replay counts) instead of
copying the workset. AKLR's entry bar per kernel file: >= 1 workload correct and >= 1.05x over its `baseline.py`;
rows below are demoted (`not_qualified` / `not_faster`). A new route, or a route that handles more cases, must also show
>= 2% end-to-end, ops off (`AKLR_DISABLE=<contract ids>`) vs on (part 13 section 5, citing AKLR
`docs/acceptance_criteria.md`); that e2e bar was set aside by the user for this phase and was not run. Served counts = distinct Points x 4 DP ranks, AKLR "on" arm,
0.5.23 image, PR heads of 2026-12-05:

| workset | AKLR contract (PR) | mapping detail | served on D |
|---|---|---|---|
| mHC | `deepseek_v4_hc_boundary_norm_mxfp8` (#510) | rows 6-240 (21); round-3 kernel PARTLY ported: round 3's `kw2` kernel is not ported (it writes pre / post / comb into its own scratch tail; in AKLR these are caller tensors), so kw2 M values run `kw` and M 144 runs the canonical K2; the PR states the 2.04/2.03x is Forge's kernel and the ported kernel was not measured against it; rows 84/144/180 compiled without FMA contraction (numeric mismatch) | 84 served (21 Points), 0 inaccurate, 120 no_workload (30 Points, rows 264-1536); validate 21/21, speedup vs AKLR baseline min/median/max 1.81/2.02/2.21 (a different baseline than the Forge incumbent) |
| GEMM | `mxfp8_linear` (#511) | round-3 kernels without Forge's split-K rows (wo_b 6-30 and 72-120/240, gate_up 72-108 need a persistent counter buffer the AKLR kernel ABI does not keep); workloads 73 -> 118, incl. 47 DSpark draft rows (5 x batch) that the workset does not have; rows < 1.05x dropped | 0: AKLR main #515 turns on aiter's MXFP8 weight preshuffle by default and the route declines preshuffled weights |
| sparse MLA | `dsv4_sparse_decode` (#512) | round-3 kernel 5385992; three 0.5.23 porting fixes before the first dispatch: accept the fp8-viewed uint8 KV pools, schemas at `extra_page_size` 128 (the D compressed-pool shape from a GPU probe), Baseline takes `kv_cache_layout` | 40 served (10 Points: rows 48-168); not_qualified 32 (8 Points: rows 6-42 and 60); inaccurate 12 (3 Points: rows 180/192/240); no_workload 236 = 59 Points, of which 30 are the captured verify rows 264-1536 and 29 are not identified in the sources (not checked whether they are draft rows or other scenarios) |
| indexer | `dsv4_indexer_{plain,source,reindex}_verify` (#514) | the round-3 indexer changes (all in the top-k selection, SGLang top-k v2 HIP sources) have no AKLR counterpart (the AKLR op calls aiter's `top_k_per_row_decode`); plain/source schemas were first generated at `table_columns` 16388 from the formula `rowgroup_table_columns(1048576, ratio 1, 64)`; the 0.5.23 D server ran at that same default context (its log records `context_len=1048576`) and still passed 16452 to both schemas; in the workset (1.0 nightly capture, a different image) only the 21 source-indexer chains have ws-table width 16452, the 21 plain chains have 8260 and the 21 page8 chains have no ws table, so the formula or its inputs did not match the engine (why the engine uses 16452 was not established); `table_columns` is a scenario axis, so nothing matched until the schemas were regenerated at 16452 | 68 / 68 / 68 (before the fix 0 / 0 / 68) |
| MoE | `fused_moe` (#513) | r3 kernel (stage 2 BN 512 at 528 rows only) | 8 served, 76 not_qualified; validate 2/21 rows pass the 1.05x bar |

e2e on the same image (single runs): native 189,254 tok/s/GPU, TPOT p50 9.94 ms; AKLR main 191,489 / 9.10; AKLR with
the five PRs 193,783 / 8.71; the Forge overlay without AKLR 198,910 / 8.05. The AKLR arms also carry #515 and AKLR's
DSpark step glue, so "AKLR on vs native" is not a per-kernel comparison; the share of each kernel route is not
measured.

## Environment

Path and name variables (defined once here; values are site-specific and not shipped): `${WORK}` an empty work dir
you own; `${MODEL_DIR}` the DeepSeek-V4.1-Flash weights; `${IMAGE}` the image above; `${OWNER_TAG}` (default `yihou`)
the owner prefix the command guards and container / dir names use; `${OWNER_DIR}` your own work dir on the dev host;
`${INFERA_REPO}` an infera checkout at commit 626535bab; `${NFS_ROOT}` the producer's dir on the GPU cluster NFS;
`${SHARED_NFS}` that cluster's shared NFS root (shared model copies); `${NODE_SCRATCH}` node-local scratch on a GPU
node; `${PERF_APPS_DIR}` the producer's dir on a second cluster; `${FORGE_ENV_FILE}` the Forge gateway env file
(mode 600); `${IMG_SGLANG_PY}` the in-image path of sglang's `python/` dir (see Watch out). Hosts, jobs, pool requests
and clusters are neutral labels (node-A..node-G, JOB-1..JOB-7, `<pool-req-1..4>`, cluster-1 / cluster-2; node-F = the cluster-1 node of the round-3
e2e, node-G = the cluster-2 node of the round-3 offline step A/B, both used only in the Forge section); the mapping
is not shipped.

Built on the dev host (CPU) 2026-12-02/03; GPU work on cluster-1 MI355X nodes (8x gfx950): capture node-A (scheduler job
JOB-3), anchors/campaigns node-B (job JOB-4). Image digest above; torch 2.11.0+rocm10.0.0, triton 3.8.0, flydsl 0.4.2
(image), ROCm 10.0.0 (TheRock wheels), python 3.12.3. Forge = Hyperloom 7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd, KB =
AKLR 3e4ed985088574601e07766562d7a7a8d1180691 `harness/skills/kernel-optimization-book`. Model
`${SHARED_NFS}/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` (~476 GB, shared). Capture text: AgentX
`semianalysisai/cc-traces-weka-062126` revision 23f152f6, HF offline cache on cluster-1 NFS. Kit KIT_VERSION
2026-12-03T15:07:14Z from infera 02a3ff5f8. Secrets: Forge gateway env file `${FORGE_ENV_FILE}` (names only:
`ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_CUSTOM_HEADERS`, `ANTHROPIC_MODEL`, `CLAUDE_MODEL`), only for
Forge campaigns, not for building or timing the worksets. Gap: host driver / firmware versions not captured.

## Watch out

- GAP (status): the shipped worksets are the pre-seal staged copies (`gate.sealed` null, indexer `cases.json` empty);
  the sealed copies are not shipped (see Interface). `summary.json` status is therefore `open`, not `kept`: a consumer
  must `refresh` (with the capture data) and `seal` before a campaign. The round-1/2/3 numbers in Result come from the
  sealed copies on the GPU nodes (round 1: FINAL.log, `results/remeasure_final/`; rounds 2-3: the infera commits in the
  Forge section), not from these files.
- GAP (`items/command` is not turnkey): the in-image path of sglang's `python/` dir was not recorded; the script now
  stops with exit 2 after step 1 unless `IMG_SGLANG_PY` is set (no default is asserted). The indexer `refresh` needs
  the 63 captured chains (56.4 GB, only on the GPU cluster NFS, not shipped); without them the indexer workset has no
  cases.
- GAP (anchors): the GEMM and mHC anchors FAILED (workset 16-22% faster than the in-model per-call time for wqkv_a /
  gate_up / down; mHC 0.82-0.88 vs tool2) and were overridden by the leader without a measured cause. GEMM and mHC
  workset timings are not shown to match in-model time; treat their speedups as workset-local.
- GAP (kit pieces): `tests/test_kit_cpu.py`, `tests/test_capture_cpu.py`, `tests/test_node_cpu.sh`, `launch_all.sh`,
  `status.sh` and `node/` are not in this handoff; they exist only in infera commit 626535bab under
  `yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204/parts/3_forge_r1/scripts/kit/` (checked with
  `git ls-tree`).
- Share basis: every share in this README and `summary.json` is over VERIFY+DRAFT 36.14 ms (calibrated e2e bs37).
  VERIFY-only shares (e.g. MoE 33.9%, sparse MLA 8.4%, mHC 6.2%, used by an earlier version of this handoff) are a
  different basis and must not be mixed with the 63.3% coverage.
- Desensitization (this version): host names, scheduler job ids, pool request ids, people, personal fork URLs and
  cluster names were replaced by neutral labels and user paths by the variables in Environment. Not rewritable,
  declared instead: `results/kfcap/routing.pt` (binary pickle, sha256-pinned) embeds a node-scratch path that contains
  the producer's user name; repo-relative pointers keep the real directory names (`yihou/...`) and branch
  `dev/yihou/dsv41` of commit 626535bab; the capture env var names `YIHOU_KFCAP_*` are kept as the interface. The
  personal rocprofiler-sdk fork used for the calibrated profile is withheld (`environment.md`); ask the requester. No
  git bundles or patches are shipped in this handoff. Comment-only edits changed three protected files in the staged
  copies (indexer and MoE `scripts/wsk.py`, MoE `scripts/op_moe.py`); their sha256 in `workset.yaml` were updated, so
  they differ from the hashes in commit 626535bab.

- AKLR Points are exact, so their scenario axes must equal what the serving D engine passes: the indexer schemas were
  computed at `table_columns` 16388 from a formula at the default context length 1,048,576, but the 0.5.23 D server,
  running at that same default context, passed 16452 (the cause of the mismatch was not established); the sparse MLA
  schemas needed `extra_page_size` 128 taken from a GPU probe of the D compressed pool. Do not derive Points from a
  formula, defaults or the workset; export them (`AKLR_EXPORT=1`) from the target D engine with its serving flags.

- Capture runs 1-2 recorded no routing: aiter wraps `fused_moe` with functools (`@drop_presort_on_error`), so the
  hook must patch the wrapped callable; eager row counts change every step (do not wait for a fixed count); indexer
  chains duplicated over the 4 DP ranks reached 967 GB. All fixed in `capture/sitecustomize.py`.
- 512-row MoE calls in the first routing were prefill chunk tails; `route_convert.py` drops calls within 120 calls of
  any > 960-row call.
- Rolled cold MoE weight copies lost aiter's `is_shuffled` attribute and silently ran another kernel; keep the
  attribute on every copy and check kernel names with `--profile-run`.
- MoE stage 2 is atomic (eager vs eager 41-68 dB): the graph guard equals the gate (`GUARD_EQUALS_GATE`).
- Forge's prepass rewrote the protected MoE driver: run `make_ws.py verify` and claim only from a sealed copy.
- Forge's default `--snr-threshold` is 30 dB; pass the sealed gate and check `campaign_config.json`.
- `${VAR:-default}` refilled an intentionally empty OPS and started 5 campaigns on the capture node; use a sentinel.

## Open directions

Per-bucket occupancy weights from the live D log (histogram of per-rank running at graph-bucket granularity) were
never applied; the GEMM/mHC anchor gap (16-22% faster in the workset) is unexplained; routing under serving sampling
vs greedy capture is unchecked; an independent indexer reference does not exist; a GEMM workset with bf16 activation
inputs is needed for activation-quant fusion.

## Related

Sibling handoffs in this batch: `dsv41-decode-kf-campaign` (the Forge rounds that consumed these worksets),
`dsv41-calibprof-c320-decode` (the calibrated profile behind the shares), `dsv41-decode-bench-tool-nightly`
(tool2/tool3), `dsv41-gemm-retune-nightly`. Task package `operator_workset_extraction`; prior model example
`workset-glm52-decode`.

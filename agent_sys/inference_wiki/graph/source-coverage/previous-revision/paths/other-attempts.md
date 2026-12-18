# Cross-layout optimization attempts

**Tags** `kind:path` `goal:max-tput` `scope:di` `scope:aggregated` `method:bottleneck-localization`

Each row records a changed candidate, an explicit operating-point comparison, or a measured ablation. A candidate that changes several knobs stays one bundle. Repeats, repeated summaries and batches in a sweep stay with their original comparison. Separate tests of a mechanism count when the test answers a different question, such as a C56 cache screen after a C40 paired trial. The [GLM-5.2 historical catalog](attempts.md) has its own source and counting boundary.

| Evidence group | Comparisons | Unit |
| --- | ---: | --- |
| [Muse SGLang TP4](#muse-sglang-tp4) | 18 | Runtime, cache, expert placement, collectives, pacing and load |
| [Muse SGLang TP8](#muse-sglang-tp8) | 10 | Selected phase and runtime comparisons in the promoted summaries |
| [Muse vLLM](#muse-vllm) | 8 | Host KV, batch cap, metadata, replay and host stalls |
| [DeepSeek-V4.1 Forge](#deepseek-v41-forge) | 35 | 15 per-op candidates, 13 in-process arms, seven serving arms |
| [DeepSeek-V4.1 GEMM table retune](#deepseek-v41-gemm-table-retune) | 7 | Six GEMM families and one table bundle |
| [DeepSeek-V4.1 prefill router](#deepseek-v41-prefill-router) | 8 | Routing configurations in a proposed release |
| **Total** | **86** | Named comparisons in the cited evidence |

A matched pair can still be one run per arm. A directional comparison has a stated uncontrolled factor. An operating point may change the request mix. A microbenchmark is scoped to its shapes and incumbent. Serving comparisons retain the source-reported AgentX total tok/s/GPU and their original run boundaries. The row names any other metric used. During iteration, [use curl and a needle](../../../../workflows/reference/validation.md), then apply the milestone or final gate to selected improvements.

## Muse SGLang TP4

**Tags** `kind:path` `goal:max-tput` `model:muse-spark-open` `engine:sglang` `scope:aggregated` `parallel:tp4` `parallel:ep4` `stage:p` `stage:d` `stage:kv` `bottleneck:cache-reuse` `bottleneck:load-balance` `bottleneck:runtime` `bottleneck:communication` `method:sweep`

| ID | Candidate and comparator | Observed result and decision boundary | Evidence |
| --- | --- | --- | --- |
| T4-01 | Disable scratch asynchronous reclaim vs default | Same node/GPUs, 48,011.1 → 47,995.1 (−0.03%, one clean run per arm). Default controls also aborted. Keep as a local stability measure and verify a complete window. | [Scratch recovery](../../../../handoffs/_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/README.md#result) |
| T4-02 | FOOWW on vs off, C40 | Three sequential same-node pairs: +5.4%, +5.8%, +6.3%. Prefilled tokens fell 18.3% in the measured pair. Track per-turn unmatched tails and live SWA windows. | [FOOWW phase 3](../../../../handoffs/_pd-archive/assets/handbook/handoffs/muse-fooww-prefix-reuse/README.md#result) |
| T4-03 | Static EP4 permutation vs FOOWW baseline, C40 | 50,485.2 → 51,003.4 (+1.0%, one pair), later −0.14% in a same-node repeat. Peer wait fell inside the engine. The serving gain remained unconfirmed. | [Placement follow-up](../../../../handoffs/_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/README.md#feed-back) |
| T4-04 | Static permutation vs baseline, C56 | +1.44% in a two-vs-two test. The measured envelope is workload-specific. | [Placement follow-up](../../../../handoffs/_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/README.md#feed-back) |
| T4-05 | Static permutation vs baseline, C58 | +0.46% in one pair. The public-image configuration omitted the permutation. | [Placement follow-up](../../../../handoffs/_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/README.md#feed-back) |
| T4-06 | Online expert placement port | −4.2%, with a separate hang. Reject the recorded port. Before a new port, verify routing and reduction semantics. | [Placement follow-up](../../../../handoffs/_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/README.md#feed-back) |
| T4-07 | Tuned BF16 GEMM CSVs vs base tables | 50,581.5 → 50,570.4. Most VERIFY calls take FP8 or row-major paths. Neutral and dropped. Count actual tile lookups before a serving run. | [TP4 ledger][tp4-ledger] |
| T4-08 | C48 vs C40, FOOWW off | 47,995.1 → 48,266.5 (+0.6%). Tokens/request changed from 152k to 140k. The trial did not become the baseline. | [TP4 ledger][tp4-ledger] |
| T4-09 | C56 vs C40, FOOWW off | 47,995.10 → 45,528.00 (−5.14%, one per arm). TTFT p95 reached 10.45 s in the source ledger. | [C58 operating point][tp4-c58] |
| T4-10 | Stream interval 50 vs 20 | Two pairs gave 0.0% and +0.15%, with ITL improving ~9% and TTFT adding 0.2–0.3 s. Neutral for throughput. | [TP4 ledger][tp4-ledger] |
| T4-11 | Prefill/decode interval 48 vs 24 | 50,454.8 → 48,649.6 (−3.6%), TTFT p95 3.01 → 5.90 s. An NFS quota failure voided the second pair. | [TP4 ledger][tp4-ledger] |
| T4-12 | Ulysses prefill entirely off vs on, C40 | 50,485.2 → 49,224.6 (−2.5%). Reject at this 1106 point. T4-16 changes only pipeline overlap. | [TP4 ledger][tp4-ledger] |
| T4-13 | aiter reduce-scatter vs incumbent at 134 MB | 757.6 → 685.0 µs. The source estimated ~0.2% serving upside and parked it. Check exposed critical-path time before a serving trial. | [TP4 ledger][tp4-ledger] |
| T4-14 | FOOWW on vs off at C56 | 34,316.60 → 51,685.60 (+50.61%), same-node 900 s screen, two warmups per lane. | [C58 operating point][tp4-c58] |
| T4-15 | C58 vs C56, FOOWW and static permutation held | 56,669.80 → 57,571.80 (+1.59%), same node, C56 one run and C58 two. Match workload delivery to bracket the knee. | [C58 operating point][tp4-c58] |
| T4-16 | At C58, chunk 18,432, Ulysses pipeline off vs on | 31,457.88 → 57,346.01 (+82.29%), same node/chunk, one each. Scored gaps of at least 5 s fell from 188 to zero. | [Pipeline][tp4-pipeline] |
| T4-17 | C60 SPF vs C58 predecessor, FOOWW on | 56,200.10 → 42,541.80 (−24.30%). Both load and policy changed. Retest at fixed policy before assigning cause. | [C58 operating point][tp4-c58] |
| T4-18 | Submitted public C58 vs published C40 | 48,417.84 → 57,685.76 (+19.14%) and p90 interactivity 37.04 → 23.44. Separate public sweeps with changed load, FOOWW and scratch reclaim. | [Public sweep](../../../../handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/content/README.md#result) |

With pipeline off at the base chunk, an identical-config case with shorter input lengths scored 47,793.43 vs 57,807.79 with zero ≥5 s gaps. The [pipeline handoff][tp4-pipeline] uses it to distinguish workload-mix changes from pipeline stalls. The older [TP4 ledger][tp4-ledger] also records bounds or estimates for K1, D1–D3, LDS reuse, prefill GEMM and proposed precision changes. It gives no comparable result per candidate for those lines.

## Muse SGLang TP8

**Tags** `kind:path` `goal:max-tput` `model:muse-spark-open` `engine:sglang` `scope:aggregated` `parallel:tp8` `parallel:ep8` `stage:p` `stage:d` `stage:kv` `bottleneck:capacity` `bottleneck:runtime` `method:sweep`

Use the [earlier phase table][tp8-phases] and [1106 decision ledger][tp4-ledger] as the promoted control boundaries. The original PR4377/local B01 pair (32,849.79/32,983.48) repeated the initial recipe and anchors the reference.

| ID | Candidate and comparator | Observed result and decision boundary | Evidence |
| --- | --- | --- | --- |
| T8-01 | A21 at C96 vs initial C64 | ~36.7k (+11.9%) with memory fraction .85, prefill/decode interval 0, Ulysses off and compact A4 max rows 1,024. Bundle with changed load. | [Phase 1][tp8-phases] |
| T8-02 | FOOWW on vs off at C96, 1020 | Same-node ABBA, two warmups/lane: 29,218.8 → 33,678.1 (+15.3%). The short screen corroborates the same candidate. | [FOOWW](../../../../handoffs/_pd-archive/assets/handbook/handoffs/muse-fooww-prefix-reuse/README.md#result) |
| T8-03 | Host SWA 125 GB | +8.9% in a 600 s screen. Match warmups and tier budget before comparing with T8-04. | [FOOWW related trials][fooww] |
| T8-04 | Host full 165 GB and SWA 40 GB | −11% in a 3,600 s run. The summary does not expose a controlled matrix across tier splits. | [FOOWW related trials][fooww] |
| T8-05 | HSA_ENABLE_SDMA=1 vs SDMA-off control, 1020 | Same-node interleaved 42,342–42,507 vs 33,065/33,493 (+27.5%). Record effective runtime flags and preserve the warmup regime. | [Phase 2][tp8-phases] |
| T8-06 | C112, extattn MAX_SPLIT=1 and JRP r1c bundle | Best 45,331.2, replicated mean 44,483. Effects of load and kernel changes remain coupled. | [Phase 2][tp8-phases] |
| T8-07 | Ulysses prefill on vs off, 1020 | −13.5% with Ulysses on. The direction differed in TP4 1106. Fix image, shape and mode before transferring. | [Decision ledger][tp4-ledger] |
| T8-08 | EP8 permutation plus GEMM config, 1020 C96 | 38,724 → 39,155 (+1.1%, one run). The permutation effect remains coupled with the GEMM change. | [Placement history](../../../../handoffs/_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/README.md#result) |
| T8-09 | C96 vs C112, 1106 | −1.9% vs C112. The ledger records ~45k and ~40k performance modes. | [Decision ledger][tp4-ledger] |
| T8-10 | C128 vs C112, 1106 | −9.7% vs C112. Repeat each point with equivalent arrival populations. | [Decision ledger][tp4-ledger] |

The summary records 40,515.9/45,223.2 for swafly and 44,291.0/44,136.5 for JRP r2 without an attributable comparator. It also names PP/DCP, A21 repeats, and kernel/JIT composition. The [Muse evidence index](../../../../handoffs/_pd-archive/assets/handbook/references/muse-evidence-index.md#sglang) routes the original lines of investigation. The raw TP8 handoffs remain held. These rows use the promoted phase summaries.

## Muse vLLM

**Tags** `kind:path` `goal:max-tput` `model:muse-spark-open` `engine:vllm` `scope:aggregated` `parallel:tp4` `stage:p` `stage:kv` `bottleneck:cache-reuse` `bottleneck:capacity` `bottleneck:cpu` `method:ab-testing`

| ID | Candidate and comparator | Observed result and decision boundary | Evidence |
| --- | --- | --- | --- |
| V-01 | 1 TiB CPU KV host tier vs device-only, C58 | 7,901.00 → 45,529.00 (+476.24%, one each, opposite GPU halves). Repeat on one half to size the gain. | [vLLM case](../../../../handoffs/muse-spark-open/pdx-case-muse-agentx-vllm/content/README.md#result) |
| V-02 | 8,192 batched-token cap r24 vs r7 | 45,637.38 → 47,469.35 (+4.01%, four vs two). r7 spans nodes and diagnostic variants. The source notes an earlier 32k cap regressed. | [Exact prefill][v-exact] |
| V-03 | Exact exthost metadata r28 vs r24, C58 | 47,469.35 → 51,516.70 (+8.53%, two controls, one candidate on same GPU half). Exactness is scoped to the exercised all-SWA builder path. | [Exact prefill][v-exact] |
| V-04 | Exthost metadata vs C40 screen control | 40,804.20 → 42,484.05 (+4.12%, one vs two). Short screens on different GPU halves. | [Exact prefill][v-exact] |
| V-05 | Approximate replay-on-SWA-cut vs r28 | 49,707.91 → 54,003.67 (+8.64%, AB/BA, same GPU half, C58, 1 TiB). Six short probes retained top-1 with KL up to .025. Phase milestone. | [SWA replay][v-replay] |
| V-06 | Exact hostonly vs exact control | 49,698.49 → 46,570.29 (−6.29%, two each). One hostonly candidate had a recompute storm. Inconclusive pending replication. | [SWA replay][v-replay] |
| V-07 | Split LRU hd3 vs instrumented host-tier control | 49,496.07 → 50,868.73 (+2.77%, same node, one vs two). Removed 54 compactions accounting for 110.6 s. Match instrumentation and time exposed idle. | [Host stalls][v-stalls] |
| V-08 | Bundled gen2 GC threshold and chunk untracking | 51,025.59 → 49,853.75 (−2.30%, same session, one each). Split the changes if GC dominates a new trace. | [Host stalls][v-stalls] |

A same-config recompute-storm repeat scored 40,162.93 and 51,391.70. The cross-node phase comparison between 51,516.70 exact and 54,003.67 approximate also repeats V-03/V-05. Keep host-tier capacity, touched KV, recompute and scheduler idle in the same window. [Host repeats][v-stalls] · [Case milestones](../../../../handoffs/muse-spark-open/pdx-case-muse-agentx-vllm/content/README.md#result)

## DeepSeek-V4.1 Forge

**Tags** `kind:path` `goal:max-tput` `model:deepseek-v4-1-flash` `engine:sglang` `scope:di` `parallel:ep4` `stage:d` `bottleneck:kernel` `method:gemm` `method:attention` `method:kernel-forge` `method:in-process` `method:ab-testing`

Start from the [graph-on profile](../../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md), [production workset capture](../../../../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/README.md) and [Forge results][forge-result]. The four-rank, 20-VERIFY-step profile is diagnostic. Preserve phase and batch mix in the in-process trial.

### Sealed per-op comparisons

Each of the five operation families has three distinct sealed candidate heads. S/M ratios are cumulative vs the same-node production incumbent. Round 3 changed nodes. All reported sealed-set correctness checks passed. Only round-3 mHC reached the 2× goal on weighted bins, with worst S/M cases 1.871×/1.977×. [Heads and minimum cases][forge-result]

| Candidate family | Round 1 ID and S/M | Round 2 ID and S/M | Round 3 ID and S/M |
| --- | --- | --- | --- |
| mHC boundary | F-01 · 1.580/1.487× | F-02 · 1.784/1.756× | F-03 · 2.043/2.031× |
| Sparse MLA | F-04 · 1.423/1.490× | F-05 · 1.448/1.534× | F-06 · 1.522/1.652× |
| DSA indexer | F-07 · 1.146/1.201× | F-08 · 1.224/1.316× | F-09 · 1.341/1.407× |
| Dense MXFP8 GEMM | F-10 · 1.052/1.090× | F-11 · 1.145/1.166× | F-12 · 1.169/1.182× |
| Routed MoE A8W4 | F-13 · 1.065/1.076× | F-14 · 1.156/1.140× | F-15 · 1.152/1.147× |

### In-process decode step

Tool3 used graph replay at L=131,072, OSL 256, simulated accept length 3.51 and B/rank 8/32/40. Each direct arm used a same-node incumbent. The round-2 six-op A/B changed nodes from earlier trials, and round 3 changed clusters. [Overlay and ablation results][forge-result]

| ID | Candidate and comparator | Measured result |
| --- | --- | --- |
| F-16 | Round-1 three-op overlay vs native | B8/B32/B40 step −3.25/−3.19/−3.08%. |
| F-17 | Round-2 three-op overlay vs native | −4.94/−4.56/−4.71%. It uses the mHC bin-best head. |
| F-18 | aiter-main drop-in vs native | −0.4% to −0.9%. Router top-k fell from 316.8 to 203.4 µs/step. |
| F-19 | Round-2 six-op overlay vs native | −7.68/−5.69/−5.19%. B32 33.373 → 31.475 ms. |
| F-20 | Remove mHC from F-19 | +0.734 ms at B32. |
| F-21 | Remove sparse MLA from F-19 | +0.708 ms at B32. |
| F-22 | Remove GEMM from F-19 | +0.561 ms at B32. |
| F-23 | Remove indexer from F-19 | +0.222 ms at B32. |
| F-24 | Remove MoE from F-19 | +0.189 ms at B32. |
| F-25 | Remove top-k from F-19 | +0.124 ms at B32. |
| F-26 | Round-3 six-op overlay vs native | −8.48/−7.01/−7.20%. B32 two runs per arm, B8/B40 one. |
| F-27 | Remove indexer from F-26 | +0.174 ms on a 31.320 ms B32 step, three per arm. |
| F-28 | Remove top-k from F-26 | +0.145 ms at the same B32 point, three per arm. |

The round-2 ablations each had one removal run. Their effects sum to 2.538 ms against a measured bundle gain of 1.898 ms. Test the intended bundle. Record per-rank activation, covered shapes and fallbacks before using the result.

### Serving comparisons

AgentX C320, 2P1D, with one scored run per arm. Each group used its own node and image. [Serving trajectory](../../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md#progress-over-time-updated-2026-12-06) · [AKLR integration][forge-aklr]

| ID | Candidate and comparator | Observed result and decision boundary |
| --- | --- | --- |
| F-29 | Nightly round-2 six-op D overlay vs native | 188,194.2 → 192,909.4 (+2.5%), ITL p50 9.93 → 8.68 ms. Estimated D step median −10.4% overall and −0.4% at running 41–64, mostly outside coverage. |
| F-30 | 0.5.23 AKLR old heads on vs off | 188,346 → 191,585, TPOT p50 9.74 → 9.20 ms. Before #515 and the later six-arm test. |
| F-31 | 0.5.23 AKLR off vs native, later matrix | 189,254 → 192,914, TPOT p50 9.94 → 9.00 ms. Separate stack arm with the tested registrations disabled. |
| F-32 | 0.5.23 AKLR on vs off, later matrix | 192,914 → 193,783 (+0.45%), TPOT p50 9.00 → 8.71 ms. All five PRs were enabled as a bundle. |
| F-33 | 0.5.23 AKLR main vs native, later matrix | 189,254 → 191,489, TPOT p50 9.94 → 9.10 ms. |
| F-34 | Forge three-op port vs native on 0.5.23 | 189,254 → 198,194, TPOT p50 9.94 → 8.03 ms. |
| F-35 | Forge five-op port vs native on 0.5.23 | 189,254 → 198,910, TPOT p50 9.94 → 8.05 ms, interactivity 84.30 → 97.96 (+16.2%). This image could not run the MoE candidate. |

The group missed its mission of four 2× ops and +50% interactivity. AKLR integration records mHC FMA contraction restrictions on three rows (#510), MXFP8 workload expansion (#511), sparse MLA cache layout/schema port (#512), MoE EP4 compile check (#513), and indexer table width correction (#514). Validation workloads vary by op. The serving A/B enabled the PRs as a bundle. [AKLR integration and gates][forge-aklr]

## DeepSeek-V4.1 GEMM table retune

**Tags** `kind:path` `goal:max-tput` `model:deepseek-v4-1-flash` `engine:sglang` `scope:di` `stage:d` `bottleneck:kernel` `method:gemm` `method:in-process`

The six family arms compare tuned tiles against the shipped lookup or its real default. Check shape and workload share before estimating service gain. The original [retune report](../../../../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/README.md#result) records the full shape table and repeat measurements.

| ID | Candidate vs shipped | Isolated result or adoption decision |
| --- | --- | --- |
| G-01 | Tune 1,280 × 5,120 against DEFAULT | 1.46–2.34×. Role mapping is disputed. The operation accounts for under 0.1% of the step. |
| G-02 | Tune 1,792 × 5,120 | 0.99–1.02×. |
| G-03 | Tune 32,768 × 1,280 | 0.94–1.07×. |
| G-04 | Tune shared gate/up 4,608 × 5,120 | 1.00–1.09×. |
| G-05 | Tune shared down 5,120 × 2,304 | 1.00–1.03×, 1.15× at M96. |
| G-06 | Tune 5,120 × 8,192 | 0.99–1.08×, 1.11× at M144/M156. |
| G-07 | Install tuned W32X32 JSON family vs shipped, tool3 | B/rank 8/16/32/40 step −0.05/−0.35/−0.47/+1.03%, two each on one node. B16/B32 effects were below 0.5% with no significance test. Both B40 candidate runs were slower. The package rejected adoption before serving A/B. |

Later Forge GEMM heads and step overlays already appear above. AKLR #511 changed its qualification workload sets. Its r6 C320 report had zero GEMM points served when preshuffle changed invocation preconditions. Include eligibility, invocation and fallback in the acceptance gate. [GEMM and AKLR follow-up](../../../../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/README.md#gemm-progress-dated)

## DeepSeek-V4.1 prefill router

**Tags** `kind:path` `goal:max-tput` `model:deepseek-v4-1-flash` `engine:sglang` `scope:di` `stage:p` `stage:kv` `bottleneck:load-balance` `bottleneck:cache-reuse` `method:routing` `release:proposed`

This proposed-release handoff describes DeepSeek-V4.1-Flash 2P1D at C768, HiCache 1.5. The old cache-aware gateway with its default 2^26 tree (r57) scored 202,045.1, 0.914 hit fraction, 1.0% host-tier share and P queues 113/116. Capture per-P queues, affinity, cache load-backs, D running and waiting-for-KV, and TTFT/ITL. A collapsed arm stopped when one P went idle. [Policy trials](../../../../handoffs/deepseek-v4-1-flash/pdx-router-prefill-affinity/content/README.md#router-policies-tried-cache_aware-vs-sticky-old-gateway-and-new-sgl-router) · [Result](../../../../handoffs/deepseek-v4-1-flash/pdx-router-prefill-affinity/content/README.md#result)

| ID | Candidate and comparator | Observed result and decision |
| --- | --- | --- |
| R-01 | Old gateway: per-conversation consistent hashing vs default cache-aware | 329,793.7 (+63.2%), 8.3% host tier, P queues 24/17. ITL p50 rose from 10.7 to 17.6 ms as D admitted more requests. |
| R-02 | Old gateway: cache-aware tree 2^30 vs 2^26 | 339,481.3 (+68.0%), 8.6% host tier, P queues 10.9/12.3. |
| R-03 | New Rust router with engine KV-event cache-aware policy | P1 idle after ~6 min in nt1e. New implementation and KV publication changed as a bundle. |
| R-04 | Add worker queue limit 64 to R-03 | nt1f balanced at 296,127 (7.6% host share). nt2r collapsed. |
| R-05 | Add cache-affinity minimum match ratio 0.3 in that branch | nt2s collapsed, nt1s balanced. Timing and arrival order remain factors. |
| R-06 | Add pending-prefix followers 16 and TTL 30,000 ms in that branch | Both tested runs collapsed. The hypothesis about a shared cold prefix remains open. |
| R-07 | Sticky binding with power-of-two fallback | First warmup wave split ~10:1. P1 idle after ~4.5 min. Inspect new keys separately from bound keys. |
| R-08 | Sticky binding with round-robin fallback | Early queues 371/363 → 141/140. Native v187n3 scored 324,644.0. Repeat on the intended image with the same service envelope. |

Other-cluster sticky n33n1w (321,960) and v187n2 (332,472 with vLLM-aligned kernels) are directional context for R-08. Offline reuse-distance replay estimating the steady miss rate of a larger tree is diagnostic. [Router caveats](../../../../handoffs/deepseek-v4-1-flash/pdx-router-prefill-affinity/content/README.md#watch-out)

[tp4-ledger]: ../../handoffs/_pd-archive/assets/handbook/handoffs/case-muse-agentx-colocated/README.md#decision-ledger-on-the-1106-tp4-stack
[tp4-c58]: ../../handoffs/pdx-muse-tp4-c58-operating-point/content/README.md#result
[tp4-pipeline]: ../../handoffs/pdx-muse-tp4-prefill-pipeline/content/README.md#result
[tp8-phases]: ../../handoffs/_pd-archive/assets/handbook/handoffs/case-muse-agentx-colocated/README.md#earlier-phases-tp8-on-the-1020-image-context-only
[fooww]: ../../handoffs/_pd-archive/assets/handbook/handoffs/muse-fooww-prefix-reuse/README.md
[v-exact]: ../../handoffs/pdx-muse-vllm-exact-prefill/content/README.md#result
[v-replay]: ../../handoffs/pdx-muse-vllm-swa-replay/content/README.md#result
[v-stalls]: ../../handoffs/pdx-muse-vllm-host-tier-stalls/content/README.md#result
[forge-result]: ../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md#result
[forge-aklr]: ../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md#aklr-integration-2026-12-02---2026-12-05

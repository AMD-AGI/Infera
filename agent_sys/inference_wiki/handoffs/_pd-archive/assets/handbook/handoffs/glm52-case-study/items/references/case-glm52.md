# Case study: GLM-5.2 PD-AgentX, 20.7k -> 48.2k tok/s/chip (2026-09-18 .. 2026-10-28)

Current campaign procedure: [Hyperloom Forge and external AKLR KB](../../../../../forge-migration.md).
Use `agent-sys-kernel-forge` for new runs; historical tables retain original revisions.

A worked example of the whole tuning flow on one model. Use it as a **differential reference and a checklist of
lever families**, not as transferable numbers. Parent node: `handoff:glm52-case-study`; phases: `handoff:case-v0519-start`, `handoff:case-v0521-samenode`, `handoff:case-crossnode-g3x1`,
`handoff:case-dcp-decode-leg`, `handoff:case-llrepro-48k`; composition: `handoff:case-best-stack-llr37`; the
teammate's parallel work: `handoff:case-teammate-campaigns`. Tree nodes without a handoff are cited as `node:<id>`.

## Read this first: what the numbers are and are not

| fact | consequence |
|---|---|
| Every throughput number below (except the one row marked "real") used **simulated MTP acceptance**: `SGLANG_SIMULATE_ACC_LEN=3.61` at EAGLE K5 (5/1/6), `2.99` at K3 (3/1/4). The engine forces the accept count; output text is garbage by construction. | They are timing-only. None is a correctness result. The K5 -> K3 gain (+4.8 %) partly rests on the chosen simulated values. |
| Real acceptance measured on a single tuning server (greedy, small samples): K5 2.81 / K3 2.61 on AgentX-style synthetic prompts, K5 3.92 / K3 3.24 on real coding prompts. | The simulated 2.99 / 3.61 are a modeling choice, not a measurement of this stack. |
| **The 48.2k stack (llr37) garbles under real acceptance** (a teammate's probes and bisect, second-hand): probe 10/200 garbled, long-context needle 13/64 at 16k, 2/16 at 86k on the llr35 stack. Causes named: prefill `SGLANG_PP_COMM_OVERLAP=1` and `--pp-async-batch-depth 1` (a PP chunk-KV race), decode custom all-reduce suspected for short prompts. | Do not publish or chain its numbers as a correct baseline. A teammate's PP chunk-wait patch ("v3") made the full stack pass the teammate's gates at 48,360 (C104, other node pair) - second-hand, not re-run by us. See `handoff:best-stack-garble`. |
| The very first number (20,711, C40) was also taken with decode custom all-reduce ON, the setting shown the same day to corrupt EAGLE on that shape (`handoff:custom-ar-garble`). | The whole 20.7k -> 48.2k climb is a simulated-acceptance climb from start to end. |
| Score = AgentX total tok/s per GPU over all P+D GPUs (input incl. cache hits + output). For llr37 run 1 (48,713): input 48,310.3 + output 403.0. | ~99 % of the score is replayed (mostly cached) input. Always read qps, mean ISL, TTFT, TPOT next to it (`node:score-anatomy`). |
| Noise: C80 about +-0.9 %, C104 +-1 % (3 runs), same-node C40 warm +-1 %; node-to-node and closed-loop mix drift > 3 %. Most rows are n = 1. | Differences < ~1-3 % are not results. |

## 1. The timeline at a glance

| phase | dates | shape (P -> D) | engine | start -> end (tok/s/chip, conc) | binding stage at the end | handoff |
|---|---|---|---|---|---|---|
| 1 bring-up | 09-18..09-23 | cross-node 1P1D P4D4, TP4/DP4-attention both legs; later same-node P4D4 | SGLang v0.5.19-based | **20,711** C40 (start point) -> 21,032 C40 same-node | past C40: KV GPU usage 1.0, cache hit and throughput collapse, ITL falling (packs read it as KV-capacity / queueing saturation) | `handoff:case-v0519-start` |
| 2 same-node capacity | 10-09..10-19 | same-node P4D4 (KV over HIP IPC) | v0.5.21-based | 22,114 C40 (warm) -> **23,771** C48 | prefill device KV / prefill queue + KV send [inference, capacity probe] | `handoff:case-v0521-samenode` |
| 3 cross-node | 10-19..10-22 | cross-node P4D4, rail i <-> rail i RDMA | v0.5.21-based | band 21,289 C56 (same-node) -> **25,524** C56 | prefill queue (transfer back to ~1.1 s p50) [measured trend, limit not established] | `handoff:case-crossnode-g3x1` |
| 4 DCP decode leg | 10-21..10-23 | P4 TP4/DPA4 or PP4xTP1 -> D DCP4 vs DPA4 | v0.5.22-dev + DCP overlay | 19,691 (DCP4) -> 25,197 (DCP4) / 26,321 (DPA4) -> 31,128 (PP4 + DCP4, C72) -> **34,288** (PP4 + DPA4, C80) | layout verdict DPA4 > DCP4 on the same stack; the remaining gap to the teammate's kit sat in decode pre-allocation wait (count-based DP-rank picks), closed by router R2 (36,543, single run) | `handoff:case-dcp-decode-leg` |
| 5 reproduce + stack | 10-23..10-28 | "4+4": PP4xTP1 prefill + TP4/DPA4 EAGLE decode, cross-node | v0.5.22-based | 37,392 C80 (kit reproduced) -> **48,204** mean of 3, C104 (llr37) | decode compute + decode KV (GPU 100 %, KV 0.92, prealloc-wait 0.58) and prefill queue both near saturation [inference] | `handoff:case-llrepro-48k`, `handoff:case-best-stack-llr37` |
| parallel | 09-21..10-28 | teammate: P8D8, P8D4, 3P1D, 2P1D, aggregated, 4+4 | v0.5.19 .. v0.5.22 | the teammate's 4+4 kit 37,310 C80 (the base of phase 5) | - | `handoff:case-teammate-campaigns` (second-hand) |

Run-id glossary (internal labels, not hosts): `C40` = phase-1 start run; `t2f` = phase-1 P4D4 sweep arm; `e2g`,
`q1`, `pf90`, `ofg4b` = phase-2 stacks (warm-protocol baseline, capacity recipe, prefill mem 0.90, OffloaderV2 G4);
`idxf1a/b/c` = phase-3 same-node baseline band; `g4x1`, `g3x1` = phase-3 cross-node runs with OffloaderV2 group 4 / 3;
`dcpxN` = phase-4 cross-node DCP4 runs; `dpax1` = DPA4 control; `ppdcN` / `ppda1` = PP4 prefill + DCP4 / DPA4;
`llrN` = the N-th run of the phase-5 reproduction campaign (`r`, `r2` = replicates); `llr37` = the best stack run.

The headline ratio 20,711 -> 48,204 (x2.33) crosses shapes (8 -> 8 GPUs, but P4D4 TP4/DPA -> PP4 + DPA4), engines
(v0.5.19 -> v0.5.22), concurrency (C40 -> C104), MTP depth and simulated acceptance (3.61 -> 2.99), and node pairs.
Treat it as a campaign summary, not as an attributable gain.

## 2. Phase by phase

### Phase 1 (09-18..09-23): bring-up on v0.5.19 — `handoff:case-v0519-start`

Shape: 1P1D P4D4 cross-node, TP4/DP4 + DP attention on both legs, EAGLE 5/1/6, fp8_e4m3 KV, DSA tilelang -> triton,
prefill HiCache ratio 1.5 write_through. All numbers single runs.

| anchor | conc | tok/s/chip | note | evidence |
|---|---|---|---|---|
| C32 validated config | 32 | 12,448 | HiCache off, BS 64 | experiment |
| **C40 = campaign start** | 40 | **20,711** | full config minus 2 unported items; custom AR ON; simulated | experiment |
| T1 first real-acceptance run | 40 | 12,157 (**real**, accept mean 2.59) | different config, fast mode, 40.95 % output-token deficit; **never chain with 20,711** | experiment |
| t2f (custom AR off, IndexShare off) | 40 | 19,799 | sweep: C56 14,676 / C72 8,764 / C96 3,028 (collapse) | experiment |
| P8D8 (16 GPUs) | 80 / 112 / 144 | 19,513 / 19,014 / 12,555 | cliff past C112 | experiment |
| same-node P4D4, triton DSA + index_share + HiCache | 40 | 21,032 (+6.2 % vs t2f) | three variables bundled | experiment |

What moved the binding stage: nothing yet; this phase made the system work. (1) KV transfer failed on half the GPUs
until each GPU was pinned to its own NIC on both ends and the router paired prefill DP i with decode DP i
(`handoff:rail-pinning`). (2) Decode custom all-reduce corrupted EAGLE (R03-R07 bisect, `handoff:custom-ar-garble`).
(3) An IndexShare DSA-indexer fault was worked around (`index_share_for_mtp_iteration=false`). (4) Sweeps collapsed
past the knee with KV usage 1.0 and ITL *improving* (`handoff:concurrency-sweep`).

Lessons: transfer preflight per GPU/rail before any measurement; a real-acceptance coherence probe on every new shape;
price every correctness workaround with a single-variable A/B; sweep from below the knee.

### Phase 2 (10-09..10-19): v0.5.21 same-node capacity push — `handoff:case-v0521-samenode`

Shape: same-node P4D4 (prefill GPU 0-3, decode GPU 4-7 of one node, KV over HIP IPC/XGMI), TP4/DP4 DPA both legs,
triton DSA, EAGLE 5/1/6.

| date | run | change | conc | score | delta | status |
|---|---|---|---|---|---|---|
| 10-10 | e1c | v0.5.21 relaxed config passes (fresh) | 40 | 21,049 | +0.1 % vs 21,032 | info |
| 10-11 | e2g A2 | target config, **warm-stack protocol** (A1 fresh was 19,640) | 40 | 22,114 | +5.1 % vs 21,032 | kept |
| 10-12 | q1 A3 | decode max running 96 + prefill mem 0.88 | 48 | 22,306 | +0.9 % | kept |
| 10-13 | x8p | synthetic: prefill with 8 experts, prefill KV +50.8 % (probe) | 48 | 25,905 | +16.1 % | info (capacity probe) |
| 10-14 | pf90 | prefill mem 0.88 -> 0.90 | 48 | 23,127 | +3.7 % | kept |
| 10-15 | **ofg4b** | + OffloaderV2 G4K1 on prefill (prefill KV +15.6 %) | 48 | **23,771** | +2.8 % (other node) | kept (phase best) |

What moved the binding stage: the warm-stack protocol itself made "22k" (first run on a fresh stack ~10 % slower;
`handoff:warm-stack-protocol`). At C40 the decode looked step-bound (busy 93-96 %); after q1 at C44-C52, Little's law
on 5 s `/metrics` showed prefill queue + KV-send residence growing (2.0 / 3.6 / 5.2 s and 4.5 / 6.5 / 8.2 s) while
decode running residence stayed ~12-13 s flat, and the synthetic expert-truncation probe ordered score by prefill KV
per DP rank (`handoff:capacity-probe-truncation`). Both readings are inference (n = 1 per arm, different nodes). The
phase then bought prefill KV with memory levers (`node:prefill-mem-fraction`, `handoff:offloaderv2`).
Rejected here: runshare in-flight KV cap, `prefill_complete` late allocation, HiCache `write_through_selective`
(see section 5).

### Phase 3 (10-19..10-22): transfer instrumentation, IndexShare fix, cross-node — `handoff:case-crossnode-g3x1`

| run | placement / change | conc | score (A1 / A2) | transfer_kv p50 | status |
|---|---|---|---|---|---|
| g4xb5 vs g4xm4 | same-node, sender shard `dest` vs hashed `mix` | 56 | 21,262 vs 22,854 (+7.5 %) | 9.98 vs 2.16 s (avg) | `mix` not adopted (user decision) |
| idxf1a/b/c | new standing rule (GTT HiCache 260 GB, index_share true + idle fix, decode custom AR on, tok/detok 4/4), 3 nodes | 56 | band mean **21,289** (-3.6 / +2.5 %) | 6.2-7.5 s | reference band |
| g4c1 | same-node, C52 | 52 | 23,048 / 23,367 | 4.27 s | best same-node, n = 1 |
| g4x1 / g4x2 | **cross-node RDMA, rail i <-> i**, OffloaderV2 G4 | 56 | 24,976 / 24,362 ; 24,398 / 24,896 | ~1.1 s | kept |
| **g3x1** | + OffloaderV2 G3 (prefill KV +5.2 %) | 56 | **25,524 / 25,376** | 1.06 / 1.09 s | kept (best, one bring-up) |
| g3x1 A3 / A4 | C60 / C64 | 60 / 64 | 23,905 / 22,860 | 1.23 / 1.29 s | below C56 |

What moved the binding stage: instrumentation showed one sender worker per prefill DP rank and same-node HIP copies
at 2.62 GiB/s per call vs cross-node RDMA 20.1 GiB/s (`handoff:sender-queue-shard`, `handoff:same-node-hip-ipc`).
Moving the identical config to two nodes cut transfer_kv p50 ~7.5 -> ~1.1 s and TTFT p50 ~15 -> ~4.5 s, +14-20 %
over the same-node band (ISL mean 4-7 % lower cross-node, not normalised) (`handoff:shape-same-vs-cross-node`).
Above C56 cross-node, prefill queue avg grew 7.3-9.3 s (C56) -> 11.6-13.7 s (C60) -> 14.4-16.1 s (C64) while transfer stayed ~1.2-1.3 s; which of these
limits throughput was not established. Correctness work: the IndexShare decode memory fault was root-caused to an
eager IDLE DP-padding draft step and fixed (filed as sglang PR #45483, later closed as a duplicate of the broader
open #45156; `handoff:index-share-maf`); the OffloaderV2 `is_shuffled` fix was filed as sglang PR #45484. At least eight knobs of g3x1 were carried, never isolated
(decode max running 96 + mem 0.95, custom AR, tok/detok 4/4, index_share, GTT HiCache 260, ...).

### Phase 4 (10-21..10-23): DCP4 decode leg, verdict DPA4 — `handoff:case-dcp-decode-leg`

Decode DCP4 = TP4 EP4 DP1 + `--dcp-size 4` (no DP attention); DPA4 = TP4/DP4 + DP attention. Cross-node, C56 unless
noted, single runs.

| run | prefill | decode | change | conc | score | KV xfer p50 | status |
|---|---|---|---|---|---|---|---|
| g3x1 | TP4/DPA4, v0.5.21 | DPA4 | reference | 56 | 25,524 | 1.00 s | reference |
| dcpx6 | same, DCP overlay image | **DCP4**, mem 0.85 | decode leg only | 56 | 19,691 (-22.9 %) | 21.29 s | baseline |
| dcpx7b | + hashed transfer-queue shard | DCP4 | fix 1 | 56 | 21,302 (+8.2 %) | 11.29 s | kept |
| dcpx8c | + prefill carries EAGLE flags + stats | DCP4 | correctness of draft input | 56 | 19,997 | 12.29 s | kept |
| dcpx10 | + DCP pack fix (cached metadata + priority stream) | DCP4 | fix 2 | 56 | 24,753 (+23.8 %) | 0.93 s | kept |
| dcpx11 | same | DCP4, graph 128 -> 96, 35 -> 13 sizes | graph trim | 56 | **25,197** | 0.88 s | DCP best on TP4 prefill |
| dpax1 | = dcpx10 stack | **DPA4** | DPA4 arm (also decode mem 0.95 vs 0.85, max-running 96, graph 64, DP-rank affinity on) | 56 | **26,321** (DCP -4.3 %) | 0.83 s | verdict |
| ppdc1 | **PP4xTP1**, chunk 8192, SPF, write_back, no offload (7 changes) | DCP4 + empty_cache patch, mem 0.88 | prefill shape | 56 | 27,426 | 0.55 s | kept |
| ppdc2 | same | same | C72 | 72 | **31,128** (DCP best) | 1.40 s | kept |
| ppdc4 | same | same | C80 | 80 | 31,076 | 1.74 s | info |
| **ppda1** | = ppdc4 prefill | **DPA4** | decode leg switched to DPA4 (also mem 0.95 vs 0.88, max-running 96, graph 64, no empty_cache patch) | 80 | **34,288** (DCP -9.4 %) | 1.66 s | verdict |

What moved the binding stage: DCP made every prefill rank send to all four decode ranks; the transfer collapsed
(sender queue picked by a constant, then a 77.6 ms queued GPU pack per send); two prefill-side fixes brought transfer
back (`handoff:sender-queue-shard`, `handoff:dcp-pack-fix`). Then the TP4/DPA4 prefill bound (prefill queue p90
13.7-15.9 s); PP4xTP1 prefill cut it to 0.06-0.26 s (`handoff:prefill-pp4-tp1`). On both prefills the DPA4 decode
beat DCP4 on the same stack, so phase 5 used PP4 + DPA4 (`handoff:decode-dpa-vs-dcp`). DCP memory: decode GMU > 0.85
needed an all-rank `empty_cache` patch (`handoff:allocator-empty-cache`); at 0.85 DCP held 8.87 M KV tokens vs 12.2 M
for DPA4 at 0.95. Porting checklist for DCP on a new MLA/DSA model: `handoff:dcp-on-pd-enablement`.

Gap to the teammate before phase 5: ppda1 34,288 vs the teammate's 4+4 kit 37,310 had equal TPOT, prefill and transfer; the
extra TTFT was decode pre-allocation wait from count-based DP-rank picks; router R2 (`--decode-input-demand`) took
our stack to 36,543 (ppda3) (`handoff:gap-analysis-vs-reference`, `handoff:router-r2-decode-demand`).

### Phase 5 (10-23..10-28): reproduce the 4+4 kit, stack one variable at a time — `handoff:case-llrepro-48k`

Shape for every run: one PP4xTP1 prefill on 4 GPUs of `<prefill-node>` -> one TP4/DPA4 EAGLE decode on 4 GPUs of
`<decode-node>`, Mooncake RDMA over 8 rails (`handoff:shape-4plus4-pp4-dpa4`).

| stage | runs | what moved | score path | binding stage read after it |
|---|---|---|---|---|
| reproduce | llr1 | teammate kit on our nodes | 37,392 vs the teammate's 37,310 (+0.2 %; qps 2.557 vs 2.553, ISL 116.0k vs 115.9k) | - |
| decode step | llr3, llr5, llr6, llr7 | index_share +0.9 %; **KF decode kernel overlay +8.0 %** (step p50 70.1 -> 55.3 ms); custom AR +0.4 %; `SGLANG_OPT_USE_TOPK_V2=false` +1.8 % | 37,743 -> 41,679 (C80) | decode GPUs 99-100 % busy, step p50 50.5 ms; upstream queues grew (prefill pending tokens 148k -> 367k, llr3 -> llr7; the pack-up README's 289k is the llr5 reading) |
| prefill PP serialization | llr11, llr13, llr14, llr21 | `--pp-async-batch-depth 1` +2.5 % (PP0 1.74 -> 1.99 batch/s); stream-interval 30, CLIP 8 (noise); `SGLANG_PP_COMM_OVERLAP=1` +1.7 % | 42,506 -> mean 43,399 (C80) | PP stages 71-76 % busy with 88-101 ms gaps (CPU handshake = inference) |
| concurrency | llr23, llr24 | C80 -> C88 -> C96 | 44,233 -> 44,432 | C96: decode GPUs 100 %, VRAM 286-288 / 288 GiB, decode KV 0.90, prealloc-wait 0.59; prefill GPUs 61-81 % -> decode-bound |
| shrink step, grow pool | llr27, llr29, llr32, llr33, llr35 | **MTP K5 -> K3 +4.8 %**; draft MoE FP8 +1.0 %; aiter BF16 GEMM csv +0.9 %; decode mem 0.93 -> 0.95 +1.1 %; csv #2 neutral | 46,565 -> 47,897 (C96, mean of 2) | step p50 55.3 -> 42.3 ms (K3 -10.7, FP8 -1.3, GEMM -1.2 ms) |
| concurrency again | llr37 x3 | C96 -> C104 | **48,713 / 48,103 / 47,795, mean 48,204** | decode KV 0.92, prealloc-wait 0.58, prefill PP0 queue non-empty 89 % -> both legs near saturation [inference]; C108 -2.2 % (vs the 2-run mean 48,408; -1.8 % vs the 3-run mean 48,204), C112 -6.3 % (vs the 48,713 single run; -5.3 % vs the mean) |
| garble reckoning | llr44-llr48 | overlap off (+ custom AR off) | overlap off 41,457 at C104 (-14.4 % vs the 2-run mean 48,408); + custom AR off 42,186 at C104, replicate 37,919 (17 transfer timeouts); best "garble-free" point 44,245 at C88 (single run; correctness never checked; pp-async 1 still on) | prefill-bound (PP0 1.5-1.7 vs 1.93 batch/s) |

Net: llr1 37,392 -> 48,204 = +28.9 %; vs the teammate's kit 37,310: +29.2 % (mean of 3), +30.6 % (best single 48,713). Largest single steps:
kernel overlay +8.0 %, K3 +4.8 %, pp-async +2.5 %. Steps < ~1 % (llr6, llr10, llr13, llr14, llr35) are not
individually established.

### Parallel (09-21..10-28): the teammate's campaigns — `handoff:case-teammate-campaigns` (all second-hand)

Most of the kit that phase 5 started from came from these campaigns. Single runs on different shapes, nodes and
engines; each delta holds only for its own shape and operating point.

| lever | shape, conc | before -> after | delta |
|---|---|---|---|
| Mooncake cross-rank fix (dest-local rail + dest-pinned HCA + `MC_IB_TIMEOUT=18`) | P8D8 C80 | 51 -> 0 transfer failures | +5.6 % (node tok/s) |
| router R1 prefill guard release at completion | P8D8 C80 | 20,166 -> 21,264 | +5.44 % |
| router R2 decode input demand | P8D4 C80 | 21,081 -> 23,051 | +9.3 % (node changed; -1.01 % at P8D8 with decode KV slack) |
| prefill session affinity | 3P1D C144 | 19,308 -> 21,639 | +12.1 % |
| decode `--tokenizer-worker-num 4` | 3P1D C144 | 22,238 -> 25,269 | +13.6 % |
| prefill HiCache write_back | 2P1D C176 | 25,695 -> 30,659 | +19.3 % |
| prefill shortest-prefill-first | 2P1D C176 | 30,659 -> 35,377 | +15.4 % |
| 4+4 shape (PP4 prefill + DPA4 decode, prefill MTP) | 4+4 C80, 8 GPUs vs 2P1D C176, 16 GPUs | 35,637 -> 37,310 per GPU | +4.7 % (three changes together) |

Three of the teammate's findings were correctness root causes (prefill without the draft layer, graph-captured
custom all-reduce, the PP chunk-KV race and its "v3" patch). Lesson: a lever's value depends on what binds (R2).

## 3. The best stack: llr37 (48,204 mean of 3, C104) — `handoff:case-best-stack-llr37`

### Per leg

| leg | piece | value | source of the piece | own measured effect |
|---|---|---|---|---|
| prefill | layout | PP4 x TP1, `SGLANG_PP_LAYER_PARTITION=20,20,20,18`, overlap schedule off, EP1 | kit | shape (phase 4: prefill queue p90 13.7-15.9 -> 0.06-0.26 s) |
| prefill | chunk | `--chunked-prefill-size 8192 --max-prefill-tokens 8192` | kit | 4096 rejected (-1.9 %; void at decode mem 0.93), 16384 -2.2 % |
| prefill | memory | `--mem-fraction-static 0.88` | kit | 0.91 planned, not run |
| prefill | scheduling | `--schedule-policy shortest-prefill-first` | kit (teammate +15.4 %, 2nd-hand) | not isolated by us |
| prefill | HiCache | 250 GB/rank, ratio 1.5, write_back, io kernel, page_first; `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` | kit (teammate write_back +19.3 %, 2nd-hand) | not isolated by us |
| prefill | PP pipelining | `--pp-async-batch-depth 1`; `SGLANG_PP_COMM_OVERLAP=1` | llr11 / llr21 | +2.5 % / +1.7 % — **both correctness hazards** (chunk-KV race) |
| prefill | engine file | patched `deepseek_v2.py` (middle PP stages read `config.hidden_size`) | kit | required for PP; not upstream |
| both | MTP | EAGLE 3/1/4 on both legs (prefill must carry the flags to ship draft KV) | llr27 | +4.8 % (simulated 2.99) |
| both | index share | `{"index_share_for_mtp_iteration":true}` | llr3 | +0.9 %, TPOT -3.4 % |
| both | attention / KV | fp8_e4m3 KV, triton DSA prefill + decode | kit | - |
| both | kit flags | `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` | kit | not isolated; with custom AR they gave garbage on a single server |
| decode | layout | TP4 / DP4 + DP attention, EP1 | kit | DPA4 beat DCP4 (phase 4) |
| decode | memory | `--mem-fraction-static 0.95` | llr33 | +1.1 % (KV 2.92 M -> 3.04 M tokens/rank) |
| decode | graphs / running | max running 256, graph max bs 256, effective per-rank bound 64; 27 captured sizes | kit | 11 sizes -8.9 %; cap 80 neutral |
| decode | front end | `--tokenizer-worker-num 4`, `--stream-interval 30`, `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | kit / llr13 / llr14 | inside noise |
| decode | custom all-reduce | ON | llr6 | +0.4 % — correctness hazard |
| decode | kernels | KF overlay (sparse MLA, indexer logits, MoE) + `SGLANG_OPT_USE_TOPK_V2=false` | llr5 / llr7 | +8.0 % / +1.8 % |
| decode | draft quantization | `SGLANG_GLM_NEXTN_MOE_PTPC=1` (draft experts online FP8) | llr29 | +1.0 % |
| decode | GEMM | two aiter BF16 tuned csvs (75 + 49 shapes) | llr32 / llr35 | +0.9 % / neutral (0 untuned left) |
| decode | measurement waiver | `SGLANG_SIMULATE_ACC_LEN=2.99` (match-expected, real-draft-token) | - | not correctness |
| transfer | Mooncake | all 8 NICs, GID index 1, `MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_ENABLE_DEST_LOCAL_RAIL=1 MC_IB_TIMEOUT=18 MC_MAX_MR_SIZE=1073741824`, timeouts 1800 s | kit (teammate cross-rank fix, `handoff:cross-rank-fix`) | - |
| router | policy | kv-aware (prefill/decode overlap weights 20 / 2), session affinity on the prefill pick, R1 guard release at completion, R2 decode input demand on | kit (teammate R1 +5.44 %, R2 +9.3 %, affinity +12.1 %, 2nd-hand) | R2 closed our 34,288 -> 36,543 gap |
| load | AgentX | C104, 3600 s, 10 warm-up per lane | llr37 | peak; C108 -1.8 %, C112 -5.3 % vs the 48,204 mean |

### Operating point of llr37 (own counters; run 1 (48,713) unless stated)

| quantity | value |
|---|---|
| qps / TTFT p50 / p90 / mean TPOT | 3.209 / 5.97 s / 14.98 s / 15.03 ms |
| decode running per DP rank mean / p90 | 11.4-12.6 / 18-20 |
| decode KV usage mean / max; prealloc-wait fraction | 0.92 / 1.00; 0.56-0.58 |
| decode step p50 / p90 | 42.6-42.8 / 51.8-52.3 ms |
| decode KV pool per rank | 3,043,840 tokens |
| prefill PP0 | 1.93 batch/s, 15,309 new tok/s, 391,450 cached tok/s, hit 0.962; queue non-empty 89 % of samples |
| KV transfer timeouts (1800 s) | 3 / 4 / 2 per run (overlap on) |

### Publication status (teammate's InferenceX compliance review, second-hand)

Not allowed as is: KF overlay via import hook, FP8 draft MoE, mounted GEMM csvs, replaced engine file.
Questionable: index_share true. Allowed: K3, decode mem 0.95, stream-interval 30, CLIP 8, pp-async 1 (with the
chunk-wait fix), HiCache 250 GB/rank.

## 4. What moved the binding stage, in one table

| order | binding stage found | how it was located | lever that moved it | measured effect |
|---|---|---|---|---|
| 1 | KV transfer did not work across rails | per-GPU Mooncake preflight | same-rail NIC pinning + router DP-rank affinity | made runs possible |
| 2 | first-run penalty (fresh stack) | A1 vs A2 on one stack | warm-stack protocol (measurement, not a lever) | ~10 % between A1 and A2 |
| 3 | prefill KV capacity / prefill queue + KV send | Little's law per stage + synthetic capacity probe | prefill mem 0.90, OffloaderV2 G4 / G3 | +3.7 %, +2.8 % (n = 1) |
| 4 | KV transfer (same-node HIP IPC slow, one sender worker) | per-call transfer log, stage histograms | cross-node RDMA rail i <-> i | +14-20 % vs same-node band |
| 5 | transfer under DCP fan-out | boundary timers, py-spy | hashed queue shard, DCP pack fix | +8.2 %, +23.8 % (DCP only) |
| 6 | TP4/DPA4 prefill queue | prefill queue p90 | PP4xTP1 prefill (bundled with 6 other changes) | 25,197 -> 27,426 (confounded) |
| 7 | decode pre-allocation wait from DP-rank picks | stage split vs reproduced kit | router R2 decode input demand | 34,288 -> 36,543 |
| 8 | decode step (verify path GPU-bound) | torch trace, rocm-smi | KF kernels, TOPK_V2=false, K3, FP8 draft, GEMM retune | +8.0 %, +1.8 %, +4.8 %, +1.0 %, +0.9 % |
| 9 | prefill PP gaps | PP stage busy % + inter-step gaps | pp-async depth 1, PP comm overlap | +2.5 %, +1.7 % (both garble hazards) |
| 10 | decode KV capacity at C96 | KV usage 0.90, prealloc-wait 0.59 | decode mem 0.95 (after K3 freed graph memory) | +1.1 % |
| 11 | both legs near saturation at C104 | counters on both legs | (open: see section 6) | - |

## 5. Rejected / neutral ledger — `node:case-rejected-ledger`

Priors for a new model, not verdicts: most are single runs on one stack and operating point. "Rejected" = worse beyond
the spread; "neutral" = inside the spread; "void" = crashed / invalid.

| phase | item | result | reference | status | where |
|---|---|---|---|---|---|
| 1 | `SGLANG_DSA_FUSE_TOPK=0` (fault workaround) | TPOT 23.16 vs 7.94 ms (2.92x), upstream PR #36714 table | fused | rejected | `handoff:case-v0519-start` |
| 2 | runshare v1 (decode in-flight KV cap, FIFO break) | 21,271 (-3.8 %) C40 | e2g 22,114 | rejected | `node:runshare-inflight-cap` |
| 2 | runshare v2 (skip + anti-starvation) | -2.2 % C56, -0.3 % C64 | same node, no patch | rejected | `node:runshare-inflight-cap` |
| 2 | `prefill_complete` late decode allocation | A2 +4.4 %, A1 -5.6 % (signs disagree), both > 10 % below q1; C64 10,480 | policy `early` | rejected | `handoff:prefill-complete-policy` |
| 2 | HiCache `write_through_selective` | 21,226 (-4.8 %) | q1 22,306 | rejected | `handoff:case-v0521-samenode` |
| 2 | HiCache 360 vs 450 GB/rank (C44) | 21,342 (-2.0 %, qps -1.7 % at equal ISL) | X1 21,773 (450 GB, same node) | rejected (keep 450) | `handoff:hicache` |
| 2 | decode tokenizer workers 4 (same-node) | A1 +1.7 %, A2 -2.3 % | pf90 | neutral (kept as a rule) | `handoff:case-v0521-samenode` |
| 3 | sender shard hashed (`mix`) | +7.5 % same-node | `dest` | not adopted (analysis harder; user decision) | `handoff:sender-queue-shard` |
| 3 | OffloaderV2 prefetch step 2 | 21,247 / 21,342 (A1 / A2, inside band) | band 21,289 | neutral | `handoff:offloaderv2` |
| 3 | prefill chunk 65536 | A2 crashed (HSA out of resources) | - | void | `handoff:case-crossnode-g3x1` |
| 4 | DCP4 decode vs DPA4 (TP4 prefill / PP4 prefill) | -4.3 % / -9.4 % | dpax1 / ppda1 | rejected layout | `handoff:case-dcp-decode-leg` |
| 4 | transfer queue by `bootstrap_room % 4` | no change (= prefill DP rank) | dcpx6 | rejected | `handoff:sender-queue-shard` |
| 4 | DCP decode mem 0.87 | -2.2 % (KV not binding) | dcpx11 | neutral | `handoff:case-dcp-decode-leg` |
| 4 | OffloaderV2 on a PP4 prefill (same-node; second-hand, another session's kit, S3 = S2 + OffloaderV2 G4K1) | 21,025 (-19.0 %) | S2 25,941 | rejected | `handoff:case-dcp-decode-leg` |
| 5 | decode mem 0.95 at C80 (K5) | 35,997 (-3.7 %) but qps +2.4 %, TTFT p90 -36 %, ISL -6 % | llr1 | ambiguous (mix drift); later kept at K3 | `handoff:decode-mem-fraction` |
| 5 | decode detokenizer workers 4 | 37,601 (-0.4 %) | llr3 | rejected | `node:case-rejected-ledger` |
| 5 | decode graph capture list of 11 sizes | 37,990 (-8.9 %), step 50.5 -> 60.1 ms (padding) | llr7 | rejected | `handoff:decode-max-running-graph-bs` |
| 5 | decode radix cache + router session affinity | 40,814 (-4.0 %), DP-rank imbalance | llr11 | rejected | `handoff:context-resend-decode-radix` |
| 5 | `--pp-async-batch-depth 2` | -1.5 % | llr14 | rejected | `handoff:case-llrepro-48k` |
| 5 | prefill HiCache io direct | prefill PP0 0.21 batch/s, stopped | llr14 | rejected | `node:case-rejected-ledger` |
| 5 | prefill chunk 4096 | void at decode mem 0.93; 42,225 at 0.92 | ~42.5k | rejected | `node:case-rejected-ledger` |
| 5 | prefill `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` | AssertionError with prefill MTP | - | failed | `handoff:case-llrepro-48k` |
| 5 | MLA bmm per-M configs (from Infera PR #209 table) | +0.9 % (inside spread) | llr24 | neutral, not carried | `handoff:case-llrepro-48k` |
| 5 | decode per-rank graph cap 64 -> 80 | void at K5 (HSA OOR); -0.3 % at K3 | llr27 | neutral | `handoff:decode-max-running-graph-bs` |
| 5 | MXFP4 draft instead of FP8 | -0.3 % | llr32 | neutral (FP8 kept) | `handoff:case-best-stack-llr37` |
| 5 | decode mem 0.96 at C96 | +0.04 % | llr35 | neutral (open at C104, llr51) | `handoff:decode-mem-fraction` |
| 5 | prefill chunk 16384 | 46,862 (-2.2 %), PP0 1.93 -> 1.34 batch/s | C96 mean 47,897 | rejected | `handoff:case-best-stack-llr37` |
| 5 | C108 / C112 | -1.8 % / -5.3 % (prealloc-wait 0.73 / 0.90) | llr37 C104 mean 48,204 (-2.2 % vs the 2-run mean 48,408; -6.3 % vs the 48,713 single run) | rejected (peak C104) | `handoff:concurrency-sweep` |
| 5 | decode `--enable-dp-lm-head` | 46,898 (-3.1 %) | C104 mean 48,408 | rejected | `handoff:case-best-stack-llr37` |
| 5 | decode dp-attention local control broadcast | -0.8 % | 48,408 | neutral | `handoff:case-best-stack-llr37` |
| 5 | KF fused decode indexer (live, bit-identical) | -1.5 %, step 42.4 -> 43.1 ms | 48,408 | not kept | `handoff:kf-decode-overlay` |
| 5 | `ROCM_QUICK_REDUCE_QUANTIZATION=INT4` | -0.4 % (activation not logged) | 48,204 | neutral | `handoff:case-best-stack-llr37` |
| 5 | DP controller blocking poll (instead of busy-poll) | -1.7 %, step unchanged | 48,204 | neutral | `handoff:case-best-stack-llr37` |
| 5 | `TOPK_FORCE_PATH=one`; `MC_NUM_QP_PER_EP=1` | no-op (code path never called); stability only (links ~8 % busy) | - | not applicable | `node:case-rejected-ledger` |

Carried but never isolated (first A/B candidates when porting): decode max running 96 + mem 0.95 (phase 2-3 bundle),
decode custom AR, tokenizer workers 4, index_share on the v0.5.21 stack, GTT HiCache 260 GB, the v0.5.19 -> v0.5.21
upgrade; in llr37 the kit's SPF, HiCache size / write_back, chunk, layer partition, router weights and the
fused-qk-norm-rope / allreduce-fusion flags.

## 6. Open items at machine release (10-28) — `node:case-open-items`

| item | why it is open | planned measurement |
|---|---|---|
| llr51: decode mem 0.96 at C104 = 48,806 (+1.2 %) | single run; qps flat 3.208, ISL +1.5 % | replicate (llr51r); keep if >= +1 % again |
| llr53: prefill mem 0.88 -> 0.91 | stopped at start | one run vs llr37 |
| prefill BF16 GEMM retune | 3,523 untuned shapes in 6 (N, K) classes at PP4xTP1, chunk 8192 | bucketed retune |
| C4: DPA gather/reduce inside the verify graph (aiter IPC vs RCCL) | trace never saw inside the verify graph | trace inside the graph |
| P26: HiCache L2 load timing per PP stage | ATOM attributes ~50 % of PP stage time to sync loads on its stack (second-hand) | measure before porting async loads |
| updated KF fused-indexer build | the live build was -1.5 % e2e (op 1.36-1.40x) | re-run once in the overlay |
| P17: decode re-tokenization | +0.5 % on ATOM (second-hand); needs a router/protocol change | not run |
| E1 eviction headroom 512K tokens | teammate +2.8 % on llr37 + v3 (second-hand); HiCache 500 + E1 +4.6 % but over the DRAM budget | not in our stack |
| E2 no-write-fence HiCache patch, E4 no early cached-prefix send | prepared / queued by the teammate; no result | needs the capped-pool correctness gate first |
| Triton sparse MLA > 2 GiB slow path | +38 % per layer on the prefill (teammate microbench, second-hand) | per-2 GiB segment launches or another kernel |
| 1800-s KV transfer timeouts | 2-4 per run with overlap on, 1-21 with it off; cause not measured | per-request trace of a stalled slot |
| garble root cause and correct twin | teammate's v3 chunk-wait patch fixes it (second-hand) | re-run llr37 + v3 with a real-acceptance gate on our nodes |
| P:D > 1, DEP decode, decode prefix reuse, async CPU tier | never tried on our stack | shape experiments (`handoff:shape-pd-ratio-instances`) |

## 7. External references and how they were ranked — `node:case-external-references`

All second-hand or official-source; none was re-measured on our stack except where an `llrN` run is named.

| reference | shape / hardware | numbers | features noted | evidence |
|---|---|---|---|---|
| ATOM GLM-5.2 PD, InferenceX PR #4045 | MI355X, one node, 4P4D: PP4xTP1 (20/20/20/18) prefill + TP4/DCP4 decode | c56 31,067 / c72 38,487 / c96 42,884 tok/s/GPU (PR body) | decode mem 0.94, graph to 256, non-expert online FP8, INT4 quick reduce, Mooncake Store CPU tier 2 x 768 GiB | official source, unofficial run |
| Infera PR #209 (ATOM/aiter decode patches + recipe write-up) | same shape, K3 (AL 2.99) | 48.2k tok/s/GPU at C112 (counts cached input; output 406 tok/s/GPU) | async Mooncake Store CPU tier (C96/C112 30.7k/23.3k -> 46.2k/48.2k vs sync loading); decode KV 160K -> 198.5K blocks moved the decode prefix-hit cliff C85 -> C100; decode patches step 42.77 -> ~40 ms at B40; API GC fix +1.9 %; token-id reuse +0.5 % | second-hand; author's attribution, no same-machine ablation |
| GB300 SGLang + Dynamo, InferenceX #4300 | GB300 NVFP4; PP4xTP1 prefill workers + DEP8 / DEP16 decode | 1P1D DEP8 c56 28,406.5 (12 GPUs); 3P1D DEP8 c216 55,487.9, c264 63,647.2 (20 GPUs, P:D 12:8); 4P1D DEP16 c256 44,452.7 (32 GPUs) | EAGLE 5/1/6 AL 3.61, HiCache write_back, router decode active-request weight 8192, stream-interval 30, CLIP 8, capped decode batch; c216 -> c264 changes 5 settings at once | official source; different hardware, precision, GPU count |
| SGLang cookbook, GLM-5.2 MI355X MXFP4 | TP4/EP4 single instance | - | triton DSA for TP4 (tilelang for TP8); "mtp-314" validated AgentX recipe = EAGLE 3/1/4 paired with simulated AL 2.99; no DCP option ever | official source |
| GLM-5.3-Flash cookbook | GB300 | DCP4 ~10 % below non-DCP (short random workload) | DCP option removed | second-hand |
| Upstream DCP landscape (10-21) | - | SGLang DSA DCP merged for CUDA only (#43735); AMD open PRs #44322, #45205, #42618 (sharded index-K) | ATOM shards index-K, sends owner-only | second-hand (`node:dcp-upstream-landscape`) |
| MI355X aggregated references | single instance | InferenceX SGLang agg TP4 EP4 (v0.5.20) 18,327 at c16; ATOM agg TP4 DCP4 34,195 at c48 | - | official source |

How they were ranked (`node:idea-ranking-ledger`): the ATOM / Dynamo review produced 28 candidates (P1-P28). On
10-24 they were ranked by probability x size against our own llr7 counters (decode KV usage mean 0.81-0.83 and
>= 0.95 for 25-28 % of time, verify <= 42 ms of a 51 ms step, prefill PP stages 71-76 % busy with 88-101 ms gaps,
RDMA at ~8 % of line rate), not by their published gains. Order and outcome:

| rank | idea (source) | outcome on our stack |
|---|---|---|
| A1 | decode graph capture set (Dynamo) | llr9c -8.9 % (rejected) |
| A2 | decode mem up (ATOM pool) | llr8 void (HSA out of resources at K5); later +1.1 % at K3 (llr33) |
| C | prefill PP async batch depth, then PP comm overlap, skip-pure-chunked | **+2.5 %, +1.7 %**; skip-pure-chunked failed |
| B | decode radix + session affinity (ATOM decode prefix reuse) | -4.0 % (rejected) |
| D / E | stream-interval 30, CLIP 8 (Dynamo) | inside noise, kept |
| F | verify-graph kernel breakdown | trace done at llr7; interior of the graph not recorded (open as C4) |
| G | INT4 quick reduce (ATOM), MTP K3 (ATOM / cookbook) | INT4 -0.4 % neutral; **K3 +4.8 %** |
| - | MLA bmm per-M configs (Infera PR #209) | +0.9 %, inside noise, not carried |
| - | DCP4 decode (ATOM shape) | lost to DPA4 on our stack (phase 4) |

Read: two of the clear wins (pp-async, PP comm overlap) later turned out to need a correctness fix; K3 is the only
large imported win and it rests on simulated acceptance. The shape-level differences (P:D > 1, DEP decode, async CPU
tier, larger decode pool) were never tested on our stack.

## 8. What to copy to a new model

1. Phase-1 hygiene first: per-rail transfer preflight, real-acceptance gate per shape, sweep from below the knee.
2. Fix the measurement protocol (warm vs fresh, replicate count, spread) before reading any delta.
3. Obtain and reproduce the strongest external kit verbatim; gap-analyze stage by stage (here the gap was routing).
4. Test placement and shape early (PP prefill, DPA vs DCP on the same stack); shape steps were the large ones.
   Measure the transfer stage in both placements early: on MI355X/ROCm the same-node HIP-IPC path ran ~7x slower
   under load (cause open), so cross-node won +14-20 %; on other hardware re-measure, do not assume.
5. Then decode-step levers on the verify path (kernels, MTP depth, draft precision, untuned GEMM shapes), then memory,
   re-sweeping concurrency after each (C80 -> C88 -> C96 -> C104 here).
6. Gate correctness again after any kept step that touches scheduling depth, communication overlap or
   synchronization, with prompts longer than one prefill chunk — the 48.2k stack carried an undetected race for three
   days.
7. Keep one ledger row per item (run id, reference, value, status, isolated vs carried) and a compliance tag per item.

## Sources

Handoffs: `handoff:case-v0519-start`, `handoff:case-v0521-samenode`, `handoff:case-crossnode-g3x1`,
`handoff:case-dcp-decode-leg`, `handoff:case-llrepro-48k`, `handoff:case-best-stack-llr37`,
`handoff:case-teammate-campaigns`. Atoms (research/atoms): G15-progress-timeline, G18-trajectory-week-1019-1027,
G09-measured-path-21k-25k, G12-progression-37k-to-44k, G18-rejected-items, G15-c104-tail-rejections,
G14-ledger-not-applicable, G09-not-isolated-knobs, G13-detok-4, G13-graph-11-sizes, G13-hicache-direct,
G13-chunk-4096, G18-next-plan-1028, G13-next-plan, G13-c4-dpa-gather, G13-p26-hicache-async-load,
G13-p17-retokenization, G18-kf-fused-indexer, X4-no-write-fence-e2, X4-early-send-memcpy, G17-sparse-mla-2gb,
G13-transfer-timeouts, G11-atom-pr209-decode-patches, G17-atom-pr209, G17-atom-pd-features, G11-ix-gb300-dynamo-50k,
G17-gb300-recipe-features, X2-dynamo-pp4-prefill-4300, X2-cookbook-glm52-mi355x-recipes, X2-glm53flash-dcp-removed,
G10-upstream-dcp-landscape, G11-priority-ranking-plan, G12-external-ideas-ranking.

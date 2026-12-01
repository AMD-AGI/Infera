# Lens g: agent_sys knowledge base + skills -> prior work for DSv4.1-Flash SGLang PD (MI355X, AgentX)

Written 2026-11-27. Evidence tags: [FH] = read by me at the pointer given; [2H] = second-hand (a teammate result
recorded in a handoff, or an inference). Every GLM-5.2 number below is a prior from another model, not a prediction
for DSv4.1. All KB throughput numbers use simulated MTP acceptance (timing only).

## 0. Method and coverage

- Tool: `astk.py remote search <terms> --limit 15` for the 10 term sets of the brief. Sync failed ("knowledge is not
  on main"), so the search ran on the local clone `/home/yihou/.cache/infera-agent-sys/knowledge` at commit `beda409`
  (2026-11-25). [FH] Items published after that are not covered.
- 127 items searched; ~80 distinct hits across the 10 queries. [FH] The query "mori mooncake kv transfer" returned
  0 hits; "prefill a4w4 moe" returned 0 hits.
- Read: skills `~/.claude/skills/pd-agentx-tuning/SKILL.md` (393 lines), `references/levers-catalog.md` §0-3,
  all 113 `handoffs/*/items/result/summary.json` headlines, full or Purpose/Watch-out sections of 14 handoff READMEs;
  `~/.claude/skills/llm-pd-bottleneck-finder/SKILL.md` + `sglang/SKILL.md`; KB task `pd_agentx_tuning`
  (`main.yaml`, META); KB handoff `kbk-tool-perop-microbench`.
- Cross-checked several KB claims against the SGLang source of our image (partial copy
  `yihou/dsv41_vllm_pd_20261119/source/sglang_6be0d75/python/sglang/srt/`, 19 files) and our PD-A launch scripts.

## 1. What the KB contains (inventory)

| Item class | Tier / date | Model / engine / HW | Same as ours? |
|---|---|---|---|
| Task `pd_agentx_tuning` + 87 `pdx-*` handoffs (the pd-agentx-tuning handbook) | draft, unsealed; 2026-10-29 (task 2026-11-02) | GLM-5.2 MXFP4, SGLang v0.5.19/0.5.21/0.5.22-based ROCm images, MI355X, Mooncake RDMA | Engine + HW + workload same; model, KV backend (Mooncake vs our MoRI), spec algo (EAGLE vs DSPARK) differ |
| 5 kernel-level task packages + 26 `kbk-*` examples (bench tools, profiling, workset, KF, GEMM retune) | draft, 2026-11-02 | GLM-5.2 (DSv4/Kimi-K3 appear only inside `kbk-tool-perop-microbench`) | Method transfers; numbers do not |
| `calibprof_server_profile` task + `muse-calibprof-tp4-c40-v180p1` | draft, 2026-11-13 | Muse Spark, colocated TP4, MI355X | Method only |
| Muse Spark colocated case (`case-muse-agentx-colocated`, `muse-fooww-prefix-reuse`, ...) | only in the local skill copy, not found in the KB clone | Muse Spark (hybrid SWA), SGLang colocated, MI355X | Not PD; SWA mechanism is relevant (DSv4.1 has SWA layers) |
| `release/handoffs/glm52-dpa-kernel-e2e` | release, 2026-10-28 | GLM-5.2 DPA kernel overlay e2e | Method only |
| DSv4 / DSv4.1 / Kimi PD handoffs | none found [FH: searches "deepseek-v4 dsv41 flash sglang", "kimi sglang pd" return only GLM items] | - | - |

DSv4 mentions in the KB [FH]: (a) `llm-pd-bottleneck-finder/sglang/SKILL.md` worked example "DSv4-Pro, MI355X, 8k/1k"
(not AgentX); (b) `kbk-tool-perop-microbench` README: a teammate's AKLR `deepseekv4` per-op decode bench port
(lines 192-208: refuses `--speculative-algorithm`; mori dispatch cap 256; aiter `ck_moe_stage1` fails at M < 16 for
several Pro/Flash layouts); export stats 2026-09-29 "DeepSeek-V4.1 Flash 25 defs, 0 solutions" (line 179);
(c) `pdx-capacity-probe-truncation` README:227 (PD bootstrap checks one DSV4.1 layout).

## 2. Anchor numbers from the KB (GLM-5.2 SGLang PD, MI355X)

| What | Value | Evidence |
|---|---|---|
| Campaign start -> best | 20,711 (C40, 2026-09-18) -> 48,204 tok/s/chip (C104, mean of 3, 2026-10-28) | [FH] SKILL.md:14-15; `handoffs/case-best-stack-llr37/items/result/summary.json` |
| Best-stack replicate spread | 48,713 / 48,103 / 47,795 (+-1 %) | [FH] `handoffs/measurement-discipline/.../summary.json` |
| Best stack correctness | garbles under real acceptance; correctness-safe setting (PP comm overlap off) 41,457 (-14.4 %) | [FH] SKILL.md:23-29; `handoffs/best-stack-garble/.../summary.json` |
| Cross-node vs same-node legs | +14.4 / +16.9 % (C56; confounded by node pair, NUMA, ISL) | [FH] `handoffs/shape-same-vs-cross-node/.../summary.json` |
| Same-node transfer_kv p50 vs cross-node | 6.18-7.53 s vs 1.09-1.11 s (C56), Mooncake HIP-IPC path | [FH] `handoffs/same-node-hip-ipc/README.md` Purpose |
| PP4xTP1 prefill vs imbalanced TP4/DPA4 prefill | +8.8 % (7-item bundle); prefill queue p90 13.7-15.9 s -> 0.14 s | [FH] `handoffs/prefill-pp4-tp1/.../summary.json`; levers-catalog.md:166 |
| Router R2 (decode pick by in-flight token demand) | +6.6 % (34,288 -> 36,543, C80, single run) | [FH] `handoffs/router-r2-decode-demand/.../summary.json` |
| Sender transfer-queue hashed shard | +8.2 % (DCP decode); +7.5 % same-node (TPOT 13.3 -> 15.0 ms, not adopted) | [FH] `handoffs/sender-queue-shard/README.md` Purpose |
| Decode radix (prefix reuse) | -4.0 % (llr12 vs llr11, single run, DP-rank imbalance); transfer MB p50 864 -> 45 | [FH] `handoffs/context-resend-decode-radix/README.md` Purpose |
| Whole-context KV re-send per turn | 7.3-8.1 GB per request at every concurrency (GLM-5.2) | [FH] same README |
| HiCache write_back vs write_through | +19.3 % (teammate, prefill-bound 2P1D, drift confounded) | [2H] `handoffs/hicache/README.md` takeaway 3 |
| SPF prefill scheduling | +15.4 % (teammate 2P1D C176) | [2H] levers-catalog.md:179 |
| 1P1D vs 2P1D at C64 | 23,241 vs 18,202 (+27.7 %, per GPU over 12 vs 16 GPUs) | [2H] `handoffs/shape-pd-ratio-instances/README.md` R1 |
| Single PP4 prefill instance ceiling | ~3.0 req/s (teammate) / 3.21 req/s (our tuned stack) | [FH/2H] same README, R2 + R6 |
| Fresh-stack first run vs warm second run (same-node) | 19,640 vs 22,114 (+12.6 %); 7.6-12.6 % per pair | [FH] `handoffs/warm-stack-protocol/README.md` Purpose |
| Window length effect | 1800 s window reads ~6 % lower than 3600 s | [FH] same README, Watch out |
| Prefill without the decode's spec flags | fresh decode draft scatter 15-170x slower; fix +2.3 % cold (teammate) | [2H] `handoffs/prefill-mtp-seed/README.md` Purpose |
| FOOWW (`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`) on a hybrid-SWA model | +5.4 / +5.8 / +6.3 % in 3 same-node pairs; prefilled new tokens -18 % (colocated Muse Spark) | [FH] `handoffs/muse-fooww-prefix-reuse/README.md` Purpose |
| Same-node 2-container RCCL/IPC failure fix | `DECODE_PID_OFFSET=30000` (fork 30,000 subshells before exec) where `--pid host` is denied; 3/3 first-try, 0 KV fail | [FH] `handoffs/samenode-pid-collision/README.md` Purpose + Result rows 19-21 |
| SGLang PD bottleneck worked example (DSv4-Pro 8k/1k) | 1P1D: prefill `#queue-req` max 81, `#inflight-req` 3.5, decode running 39 % of cap -> prefill-bound; 2P1D moved it to decode (throughput ~1.8x) | [FH] `llm-pd-bottleneck-finder/sglang/SKILL.md` "Worked example"; [2H] for the run itself |

## 3. Items that transfer to DSv4.1 SGLang PD (ranked by how directly they bear on PD-A)

Our PD-A [FH: `yihou/dsv41_vllm_pd_20261119/scripts/sgl/s3_pd_a_p4d4.sh`, `s3_pd_lib.sh`]: same node, P TP4 DPA4 EP4
GPUs 0-3 + D TP4 DPA4 EP4 GPUs 4-7, MoRI over ionic_0..3, router `cache_aware`/`round_robin --dp-aware`, P SPF + chunk
65536, no HiCache, no decode radix, DSPARK block 5 on both roles, `--tokenizer-worker-num 2`, `--pid host`;
FAST 1200 s screen 136,868 tok/s/GPU over 8 GPUs [FH: `resume.e2e.md`:25].

### 3.1 Measurement protocol (applies before any lever is judged)

1. **Diagnose the binding stage from queue states, not from GPU busy.** Five-state rule: prefill `#queue-req`,
   prefill `#inflight-req` (transfer cross-check), decode `#prealloc-req`, decode `#transfer-req`, decode
   `#running-req` vs the DP-adjusted cap [FH `llm-pd-bottleneck-finder/SKILL.md`, `sglang/SKILL.md`; script
   `sglang/scripts/extract_pd_stats.py`]. Our "P-bound" reading of PD-A (P GPUs ~100 %, P queue ~2/rank, D running
   ~17.5/rank) has not been put through this rule. The skill's strongest evidence is "the bottleneck moves when you
   rebalance P:D" (step 3 of the workflow).
2. **Window and run-order effects are as large as levers**: 1800 s vs 3600 s ~6 %; fresh vs warm 7.6-12.6 % on the
   GLM same-node stack [FH `warm-stack-protocol`]. PD-A's 136,868 is a 1200 s screen; its relation to a 3600 s score
   is not measured on DSv4.1. Compare only equal windows and equal run positions; InferenceX scores the fresh state.
3. **Verify the live config**: several GLM "proven" knobs were no-ops (env read nowhere, presence-only getenv)
   [FH SKILL.md:241]. Read `server_args` from the log and per-rank "active" lines.
4. **Compare step time at matched load** (bin by busiest DP rank running count) [FH SKILL.md:242].
5. **Noise band**: same-pair replicates +-0.8-1.6 % (GLM); treat < ~1-2 % as unresolved [FH SKILL.md:238].

### 3.2 Shape and placement

| Lever | GLM evidence | DSv4.1 relevance / what our image says | Caveat |
|---|---|---|---|
| P:D ratio / instance count as an explicit search dimension | 1P vs 2P crossover moves with per-instance prefill capacity; per-instance prefill load scales with sessions per instance (predict 1P saturation from a 2P sweep) [2H `shape-pd-ratio-instances`] | Our vLLM best is 2:2 on 4 GPUs (P DP2 + D DP2) [FH `resume.e2e.md`:23]; PD-A is 4:4 on 8. If PD-A is prefill-bound (unverified), the KB method says measure one prefill instance's req/s ceiling, then size D to it. Decode running 17.5/rank of the cap suggests decode headroom [FH resume] | All ratio numbers single runs, second-hand; per-GPU denominators differ by shape |
| Cross-node vs same-node legs | +14-20 % cross-node on Mooncake HIP-IPC [FH] | Our PD-A uses MoRI over RDMA NICs on one host, not HIP IPC. KB: same-host RDMA between two DIFFERENT ionic devices never completed in perftest; same-device loopback ~40 GB/s [FH `same-node-hip-ipc` Watch out]. This matches our observation that ionic_0..7 gave ~9 % "transport retry counter exceeded" while a shared ionic_0..3 list (rank i -> same device both legs) worked [FH `resume.e2e.md`:34] | The match is my reading [2H]; the KB numbers are Mooncake, not MoRI. Cross-node DSv4.1 PD not measured |
| PP4xTP1 prefill instead of TP4/DPA4 | removed DPA-rank-imbalance queueing (p90 13.7-15.9 s -> 0.14 s) [FH] | Only an A/B candidate if prefill queue binds with DPA-rank imbalance. Whether this image supports PP for DSv4.1 is not checked. DSv4.1 alternative in this image: prefill CP (`--enable-prefill-cp`, interleave) is explicitly allowed for DSpark PD [FH `arg_groups/deepseek_v4_hook.py`:444-464] | PP vs plain TP never measured; PP comm overlap / async depth exposed a chunk-KV race (garble) |
| DEP decode (EP + mori a2a), P:D > 1 | never run on GLM; GB300 12:8 DEP8 is the highest published GLM point [FH `shape-pd-ratio-instances` R5] | PD-A already runs EP4 + DPA4 on both legs | - |

### 3.3 KV transfer

| Lever | GLM evidence | DSv4.1 / our image | Caveat |
|---|---|---|---|
| Sender transfer-queue sharding (one active worker per DP) | +8.2 % (DCP decode), +7.5 % same-node [FH] | MoRI in our image shards by `shard_idx = bootstrap_room % self._num_shards` [FH `disaggregation/mori/conn.py`:827, shards from `SGLANG_MORI_TRANSFER_SHARDS`:409]. The KB trap: with `follow_bootstrap_room` the DP rank is `room % dp_size`, so `room % N` is constant per DP when N divides by dp_size [FH `sender-queue-shard` Watch out]. Our engines use `follow_bootstrap_room` but the router dispatches an explicit dp_rank (`FORCE_QUERY_PREFILL_DP_RANK=1`) [FH `s3_pd_lib.sh`:67-80], so whether room % 4 equals the DP rank in PD-A is unknown. Mooncake in this image still uses the port-sum key [FH `mooncake/conn.py`:3410] | Default of `SGLANG_MORI_TRANSFER_SHARDS` not read (environ.py not in the copy). Measurement: py-spy count of active `mori-xfer-dp*-s*` threads per prefill rank under load |
| Rail pinning / same NIC per rank pair | failures 51 -> 0 (+5.6 %, 2H) | Already applied in PD-A (shared ionic_0..3) [FH resume] | 1 retry-exceeded error in 20 min remained [FH resume:34] |
| Transfer verdict from `#inflight-req`, not bandwidth | GLM RDMA ~8 % of line rate at 41.7k [FH `kv-transfer` summary] | Applies as-is | - |

### 3.4 Prefill cache and scheduling

| Lever | GLM evidence | DSv4.1 / our image | Caveat |
|---|---|---|---|
| FOOWW for hybrid-SWA prefix reuse | +5.4..+6.3 % colocated Muse; fewer prefilled tokens [FH] | DSv4.1 has SWA layers (`swa_full_tokens_ratio`, SWA bounded replay in `deepseek_v4_hook.py`) [FH]. IX AMD DSv4 disagg recipe sets `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS: "1"` and `SGLANG_ENABLE_UNIFIED_RADIX_TREE: "1"` [FH `notes/ix/dsv4_sgl_disagg/disagg-umbp-dspark.yaml`:94-95]; IX PR #4346 lists FOOWW as "set automatically for DeepSeek-V4, DSpark or Dynamo" on a CUDA image [FH `notes/ix/changelog_dsv4.yaml`:3223]. Our `s3_pd_lib.sh` ENVS do not set either [FH lines 72-80] | Effective value in our ROCm image unknown. Measurement: read the env's resolved value in the PD-A prefill log; prefilled new tokens/h with and without |
| Prefill HiCache (host tier), write_back | +19.3 % prefill-bound (2H, confounded); size gains saturate; budget all pinned pools vs InferenceX DRAM budget 1,499 GB per 4-GPU server [FH `hicache` takeaways 1-3] | #5034 CI ran with `enable_hierarchical_cache: False` [FH `notes/ix/pr5034/server_args_tp4dpa_ep4_c256.txt`]; PD-A has none. Only meaningful if prefill prefix capacity binds (GPU hit falls with load) | write_back on ROCm had a JIT-gate difference per pool in v0.5.22 [FH hicache Watch out]; re-check in this image |
| SPF | +15.4 % (2H) | Already on in PD-A prefill [FH `s3_pd_a_p4d4.sh`:13] | starvation tails (TTFT max 685-1,182 s) |
| Prefill must carry the decode's spec flags | silent cold-draft penalty otherwise [2H] | PD-A passes DSPARK on both roles via PD_COMMON [FH `s3_pd_lib.sh`:96-99] | Prefill `--max-running-requests` must be explicit with EAGLE (code read on GLM image); PD-A sets 256 [FH] |
| Prefill device KV / mem fraction | score ordered with prefill KV per rank when prefill KV binds [FH levers-catalog §3.3] | PD-A prefill mem 0.85 [FH] | Regime-specific |

### 3.5 Decode

| Lever | GLM evidence | DSv4.1 / our image | Caveat |
|---|---|---|---|
| Decode radix (prefix reuse) to stop whole-context re-send | -4.0 % on GLM DPA4 (rank imbalance from stickiness); +3.0 % / flat for a teammate (2H) | In our image the flag is allowed with DSPARK (`speculative_hook.py`:170-180; help text `fields/disagg.py`:88-91) and logs "EXPERIMENTAL: Decode radix cache with DP attention. Requires prefix-aware DP rank routing" (`pd_disaggregation_hook.py`:109-113) [FH]. Default False -> PD-A re-sends whole context every turn | Needs session-sticky + balanced decode DP routing; DSA/SWA aux state on reused prefixes not checked |
| Router R2 (decode pick by token demand) | +6.6 % when decode KV binds with count-based picks [FH] | PD-A router uses `--decode-policy round_robin` [FH `s3_pd_lib.sh`:151]. R2 is an Infera router feature (Infera PR #188), not sglang-router [FH R2 README] | Only pays when a decode rank is KV-full while others have room |
| Decode tokenizer/detokenizer workers | +13.6 % when decode frontend CPU 100 % (2H) | PD-A 2 tokenizer workers [FH] | neutral when not CPU-bound |
| Decode mem fraction + all-rank empty_cache | +1.1 % / +6.7 % (GLM) | applies when decode KV binds | runtime-headroom crashes (`HSA_STATUS_ERROR_OUT_OF_RESOURCES`) |
| DCP decode, DCP pack fix, DCP step levers | +23.8 % etc. on GLM | **Not applicable**: DSv4.1 DSpark PD requires DCP=1 on decode in this image [FH `deepseek_v4_hook.py`:450-464] | - |
| Kernel work (KF overlay, GEMM retune) | +8.0 / +18.9 % (GLM DPA4 decode), GEMM +0.9 % | Only after step 5 says compute binds. AKLR has a `deepseekv4` per-op port (2H) | Op speedup did not transfer by itself on GLM (1.36x fused indexer -> -1.5 % e2e) |

### 3.6 Bring-up / ops traps that hit our setup

- **Same-node 2-container RCCL/IPC failure.** Our PD-A needs `--pid host` (`hipIpcGetMemHandle invalid argument`
  otherwise) [FH `resume.e2e.md`:33]; the suspended task records that crusoe docker-authz denies `--pid=host`
  [FH `context_backup_20261127-0400.md`]. The KB has the root cause (ROCr `@hsa<pid>` abstract socket in the shared
  net namespace; CLR same-PID guard 201 at import) and a validated workaround where `--pid host` is denied:
  `DECODE_PID_OFFSET=30000` plus a rank-PID census gate [FH `samenode-pid-collision` README, Result rows 19-21,
  `items/code/decode-pid-offset.patch`, `items/code/pidcensus.sh`]. Legacy IPC is not a fix (moves failure to
  first KV transfer, error 201).
- **Port strides** for two DP-attention instances on one node: 256 stride; DP4 takes 11 ports from `--port + 233`
  [FH `shape-pd-ratio-instances` Watch out].
- **Decode silently runs without a prefix cache** - read `server_info`, not the launch line [FH context-resend README].
- **`MC_MAX_MR_SIZE=1073741824`** for large decode buffers with ionic (Mooncake only) [FH]; PD-A sets it for the
  mooncake path [FH `s3_pd_lib.sh`:85].

## 4. What does not transfer

- All absolute GLM-5.2 numbers, concurrency peaks (C40..C104) and stage order (`bottleneck-history`): model, KV cell,
  spec algorithm and KV backend differ.
- DCP-family levers (DSv4.1 DSpark PD requires decode DCP=1 in this image [FH]).
- GLM kernel overlays (sparse MLA / DSA indexer / MXFP4 MoE for GLM shapes).
- Mooncake-specific env/patch details (HIP transport priorities, `MC_*` names) for our MoRI path.
- "Prefill a4w4 MoE": no KB item (0 hits) [FH]. The a4w4 prefill lever exists only in the vLLM llying stack.

## 5. Open questions (with the measurement that would answer each)

1. Is PD-A prefill-bound? -> run `extract_pd_stats.py` on PD-A's P/D logs: P `#queue-req`, P `#inflight-req`,
   D `#prealloc-req`, D `#running-req` vs the DP-adjusted cap; then a P:D change to see the bottleneck move.
2. Does MoRI sharding collapse to one active worker per prefill DP in PD-A? -> py-spy dump of a prefill scheduler
   under load, count active `mori-xfer-dp*-s*` threads; read `SGLANG_MORI_TRANSFER_SHARDS` default from the image's
   `environ.py`.
3. Is FOOWW effective in our ROCm image by default for DSv4.1? -> resolved env in the prefill log; prefilled new
   tokens/h (Muse `prefill_stats.py` method) with/without.
4. How much transfer volume does whole-context re-send cost on DSv4.1? -> per-request KV bytes from the MoRI
   transfer log at PD-A load; then decode radix + sticky routing A/B (DPA rank-imbalance check per rank).
5. How does a 1200 s FAST screen relate to the 3600 s official score on this stack? -> same config both windows.
6. Fresh vs warm (A1/A2) delta on DSv4.1 PD with DSPARK on both roles? -> one A1/flush/A2 pair.
7. Does the `DECODE_PID_OFFSET` workaround bring up PD-A on crusoe where `--pid host` is denied? -> bring-up with
   the census gate (no GPU work done here).
8. Cross-node DSv4.1 PD (MoRI rail i <-> i) vs same-node: not measured; KB numbers are Mooncake HIP-IPC only.

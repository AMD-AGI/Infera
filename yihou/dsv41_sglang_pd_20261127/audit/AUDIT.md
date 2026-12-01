# AUDIT: old-era decisions in the SGLang PD launch (DSv4.1-Flash, MI355X, AgentX) — 2026-11-27

Merged from `audit/{transfer,topology,memory,sched,compute}.md`. Read-only; no GPU job.
Tags: [FH] read at the pointer (by an auditor or re-read by me today, marked "re-read"); [2H] claim / arithmetic.
Paths: `L` = `yihou/dsv41_vllm_pd_20261119/scripts/sgl/`, `S` = `yihou/dsv41_sglang_pd_20261127/debug/sglang_6be0d75/python/sglang/srt/`,
`LY` = `yihou/dsv41_sglang_pd_20261127/debug/llying_fb00ff0/raw_pd1p1d-c704-r4-hipvmm-1124T2201_{prefill,decode}.cmd`.

State that frames everything: no SGLang PD run at c>=512 has completed. s3h/s3h2 (MoRI c512) and s3k (Mooncake c768)
ended `point rc=1` right after smoke; s3k p0 logged `Prefill bootstrap failed` at 15:05:49Z; cause not read
[FH re-read `coordination/watchdog.md:40-41`, `team-polls.md` #33-34]. The only scored PD point is s3g c256 MoRI 144,161
[FH `results/s3g-v3215/README.md`]. So every TEST below is gated on one clean c768 Mooncake reference (TEST 0).

## Contradictions resolved against primary evidence

| topic | auditors | primary evidence | resolution |
|---|---|---|---|
| FOOWW env | memory: missing -> test; compute: on by default | `S/environ.py:787` `EnvBool(True)`; readers `unified_radix_cache.py`, `unified_cache/components/swa.py`; only `muse_spark_hook.py` forces False [FH re-read] | already on -> KEEP |
| llying `MC_DISABLE_HIP=1` | topology: 2H; transfer: FH | `LY prefill.cmd` contains `MC_DISABLE_HIP=1`, `MC_HIP_KFD_PIN_FIX=0`, `MC_RDMA_NOTIFY_ENABLED=0`, `MC_GID_INDEX=1`, `MC_MAX_MR_SIZE=1073741824`, `MC_IB_TIMEOUT=18`, `MOONCAKE_DISABLE_HIP_DMABUF=0`, `MC_CUSTOM_TOPO_JSON=...` [FH re-read] | FH; our env set differs from llying's only by NOTIFY, KFD_PIN_FIX, TOPO_JSON |
| `sgl_node_go2.sh` MoRI | transfer/memory: fix_now | `L/sgl_node_go2.sh:28` `PD_XFER=mori`, P extra empty (P 0.85/12288) [FH re-read]; `L/sgl_node_go3.sh:28-30` already Mooncake + current EXTRA [FH re-read] | go3 is the live launcher; go2 = retire (header note), not edit |
| fix_now in sched/topology = none vs transfer/memory fix_now | — | the fix_now items are env/comment/default hygiene, no perf claim | keep the split: FIX NOW = cheap alignment, perf levers = TEST |
| bounded replay "rejected on ROCm PD" (old lib comment) | compute: explicit flag passes | `S/arg_groups/deepseek_v4_hook.py:494-500`: explicit flag only checks the `incompatible` list; the ROCm-PD exclusion (`:508`) is in the auto path only; our shape (attn_dp == tp, a2a none on HIP, prefill graph disabled) passes [FH re-read] | allowed; untested for correctness on ROCm PD -> TEST 2 |
| prefill delayer "colocated-only" (lib comment `L/s3_pd_lib.sh:95`) | sched: wrong | `S/managers/scheduler.py:1536-1552` ignores it only on decode; prefill constructs it; `S/disaggregation/prefill.py:772` calls `get_new_batch_prefill` [FH re-read] | comment wrong -> fix comment; lever = TEST 7 |

## (1) FIX NOW — apply before the next run (no perf claim; alignment / hygiene)

1. Mooncake env, both roles (`L/s3_pd_lib.sh:85`, the mooncake branch of `pd_envs`):
   `ENVS+=(MC_GID_INDEX=1 MC_MAX_MR_SIZE=1073741824 MC_IB_TIMEOUT=18 MC_RDMA_NOTIFY_ENABLED=0 MC_HIP_KFD_PIN_FIX=0)`.
   - `MC_RDMA_NOTIFY_ENABLED=0`: llying sets it [FH LY]; InferenceX #5138: native notify adds a QP + two 16 MiB MRs per
     endpoint and exhausted ionic firmware tables (`Failed to modify QP to RTS`, `CREATE_MR ... BAD_ATTR`), `=0` fixed it
     [FH `debug/ix_pr_5138.json` via transfer T3]; SGLang's Mooncake conn uses ZMQ, not TE notify [FH transfer T3].
   - `MC_HIP_KFD_PIN_FIX=0`: the default-1 anchor needs the amdgpu peer-memory client [FH Mooncake doc via transfer T7];
     crusoe has none [FH `debug/pd_decode_209.md`]; llying sets 0 [FH LY].
   - Throughput effect of both: unknown. measure: Mooncake init lines (KFD-pin probe result, QP/MR counts) in p0/d0 logs;
     `strings` of the 1111 image `engine.so` for both names (auditor checked only the 1119 image).
2. Per-role defaults in `L/s3_pd_a_p4d4.sh` (and `s3_pd_onectr.sh`): move `--mem-fraction-static` out of `$DPA`;
   P default `0.55 --swa-prefix-tails 2048`, D default `0.55 --swa-prefix-tails 0` (EXTRA still overrides). Current
   defaults 0.85 / tails 12288 on both roles are the crash configs (s3a2/s3f/s3m) and D tails 12288 wastes ~110 GiB/rank
   with radix off [FH memory §2, `pd_decode_209.md`]. No change for go3 runs (EXTRA already sets these).
3. Retire `L/sgl_node_go2.sh`: add a header line "superseded by sgl_node_go3.sh (MoRI, P 0.85) — do not use" [FH above].
4. Stale comments in `L/s3_pd_lib.sh`: `:13-14` (DISABLE_HIP reason = 201 was the PID-collision guard, now handled by
   the PID offset [FH KB `samenode-pid-collision`]); `:15` says `PD_MOUNT_HOST_IONIC` default 0, code `:25` is 1 [FH re-read];
   `:64` PD_VIS hypothesis text; `:95` delayer listed as colocated-only (wrong, see table).
5. Before the c768 point: run the KB rank-PID census gate (`items/code/pidcensus.sh`) after bring-up [FH transfer T12],
   and capture `nstat -az TcpExtListenOverflows TcpExtListenDrops` + router 502 count around the warm-up switch [sched §15].

## (2) TEST — ranked by expected impact at c768 (each A/B = same node, FAST vs FAST, one variable)

0. Prerequisite, not an A/B: clean c768 P4D4 Mooncake reference with FIX NOW applied. Read out: `Prefill bootstrap failed`
   root cause if it recurs (first error lines p0/d0, `num_transfer_failed_reqs_total`), queue split per role
   (P waiting / P inflight / D prealloc / D transfer), per-rank running + token_usage spread, P cache hit vs 0.971,
   D frontend/scheduler CPU, TTFT max. This decides which of 1-5 binds.
1. Mooncake KFD double-count fix -> mem-fraction back up (the user's "fix Mooncake" route). Cost of 0.55: P ~28.6M vs
   ~78M tokens/rank at 0.85 [2H memory §1]; c768 P working set ~24M/rank, c1024 ~32.5M > pool [2H memory §13].
   - 1a (cheap, config-only): HIP-IPC transport, no NIC registration: `MC_TE_FILTERS=<non-existent dev>`, drop
     `MC_DISABLE_HIP`, then P 0.85 / D 0.75. A = RDMA loopback 0.55. Gate: census "Found 0 HCAs" + "HIP transport
     installed", no 201, hipMemGetInfo free after first transfer [FH KB `same-node-hip-ipc` S1 via transfer T5]. Risk: GLM
     same-node HIP path ran 2.6 GiB/s under load [FH KB]; DSv4.1 moves ~220 MB/request [FH BASELINE:61].
   - 1b (build): `SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM` = sglang#50938 overlay + Mooncake#5584(+#5587) build, both open,
     llying's port of his vLLM GEM allocator (GMU 0.95 on these nodes) [FH PR bodies via memory §1, transfer T6]. A = 0.55.
   - Read-out: KV tokens/rank, P hit rate, P waiting, score.
2. Decoder SWA bounded replay: `PD_BOUNDED_REPLAY=1` (both roles). Used by llying vLLM P, colocated #5034, GB300 P+D [FH via
   compute §1]; "nearly halving prefill computation" [2H]. Gate: smoke output identical to colocated, GSM8K quick check.
   Read-out: P uncached tok/s per GPU, P queue.
3. Prefill session affinity: router `--prefill-policy manual --assignment-mode min_load` (client already sends
   X-SMG-Routing-Key from the correlation id [FH `L/s3_pd_lib.sh:188`]); decode unchanged. KB: largest router lever,
   +12.1 % 3P1D [2H]. Check `--assignment-mode` does not alter the decode policy [sched §2]. Read-out: P hit rate, per-P-rank spread.
4. P instance shape: 2x (TP2 DPA2 EP1) on GPUs 0-1 / 2-3 vs 1x TP4 DPA4 EP4. #5034 c128 colocated: TP2 EP1 231k > TP2 EP2
   207k > TP4 EP4 160k per GPU [FH `debug/ix_pr_5034.json` via topology D1]; GB300 uses DEP2 P workers. Needs a 3rd container
   + 2nd PID offset (60000; check `pid_max`) + pd_init port list. Only if TEST 0 shows P compute binding.
5. P HiCache host tier: `--enable-hierarchical-cache --hicache-write-policy write_back --hicache-io-backend direct
   --hicache-mem-layout page_first_direct --hicache-size <GB/rank>`. GB300 + llying (0.568 of 0.980 hit from host) use one
   [2H memory §6]. Gate: node MemTotal / GTT minus Engram ~2x94 GiB; ROCm DSv4 HiCache-in-PD path never run by us. Lower if 1 lands.
6. a4w4 prefill MoE (P-only overlay `fp8_activations=False` for the prefill role; `S/models/deepseek_v4.py:3270-3272`).
   llying +5.0 % (single run) [FH numbers via compute §2]. Gate: kernel names in a P trace, GSM8K.
7. Prefill delayer on P: `--enable-prefill-delayer --prefill-delayer-token-usage-low-watermark 0.85` (#5034 values). P is
   DPA4 with a shared ~0.92 s inter-batch gap [2H BASELINE]. Effect in PD never measured.
8. Engram P layout `per_rank` (anon THP) vs `shared`: every rank logs "0 % huge pages ... expect ~10x slower lookups"
   [FH compute §3]. Gate: crusoe `free -g`, `/sys/kernel/mm/transparent_hugepage/enabled`, ~193 GB host/rank, KFD limit.
9. Measure-gated, cheap (run only if TEST 0 shows the symptom): D `--stream-interval 32` (D loop CPU high); decode
   `--decode-policy power_of_two` + `SGLANG_ROUTER_P2C_LOAD_METRIC=least_requests` (D-rank spread); tokenizer workers 4
   (frontend >90 % CPU); router `--pool-max-idle-per-host 2048` / backlog (ListenOverflows); sender queue shard (py-spy
   shows <4 busy workers).
10. Low: `SGLANG_DSV4_KV_LAYOUT=v41` (890 vs 1632.5 B/token; HIP swapab fast path gated on V4 bytes; `v41_new` raises on HIP)
    [2H memory §14]; P chunk 32768/rank; EPLB (expert histogram first); P EP1 at TP4; multi-NIC ionic_0..3 +
    `MC_ENABLE_DEST_DEVICE_AFFINITY=1` (only if ionic_2 counters >~50 % of ~40 GB/s); GPU/NUMA interleave; DENSE_MXSCALE.

## (3) DISCUSS — needs a user decision

1. Density / footprint. c768 on 8 GPUs = 96 sessions/GPU; llying 176/GPU (c704 on 4 GPUs), GB300 185-220/GPU [FH topology
   §1]. Options: (a) keep c768/8 GPUs (user rule); (b) llying analog P2D2 (TP2 DPA2 each) on 4 GPUs at c704-c768,
   denominator 4 — needs TP2 PD decode, never run since the 209 root cause (KFD) [FH `pd_decode_209.md`]; (c) c1024 on 8.
2. Which Mooncake memory fix to build first: 1a (config only, HIP IPC, perf risk) vs 1b (build open PRs, llying-proven on
   vLLM). Both stay inside Mooncake; MoRI not needed: no source shows MoRI faster, and MoRI has its own errors (remote access
   error multi-NIC, WR flushed on DP1) [FH transfer T1].
3. `MC_CUSTOM_TOPO_JSON`: llying passes per-role JSON; content unread (in llying's dir). Ask llying for the two files?
4. Infera Rust router (llying: per-DP-rank prefix from KV events, session affinity, guard release) vs sglang-router;
   TEST 3 gets affinity with no new component first [sched §16].
5. Colocated SGLang control at c768 on the same node as a reference curve (colocated 249k vs PD 144k) [topology D5].
6. Cross-node PD (needs 2 nodes; KB GLM +14-17 % confounded) [topology D7].
7. One-container mode (`s3_pd_onectr.sh`, as llying) vs two containers + PID offset: never ran clean [FH].
8. FAST 1200 s for screening; 3600 s required for any claimed number (KB: 1800 s reads ~6 % low) [2H].

## (4) KEEP — one line each

- Transfer backend Mooncake (`PD_XFER=mooncake`) — user rule; no evidence MoRI is faster.
- Single NIC `ionic_2`, RDMA loopback, `MC_DISABLE_HIP=1` — llying's exact choice (25 ms mean transfer at 463k) [FH]; HIP arm = TEST 1a.
- `MC_GID_INDEX=1`, `MC_MAX_MR_SIZE=1G` (ionic max_mr 2 GiB) — same as llying [FH LY].
- `MC_IB_TIMEOUT=18` — likely no-op (not in 1119 strings), harmless; measure: 1111 strings.
- `MOONCAKE_DISABLE_HIP_DMABUF` unset/0 — crusoe has no peer-mem, dma-buf needed (llying 0) [FH LY].
- Host ionic provider bind-mount (`PD_MOUNT_HOST_IONIC=1`) — s3g RDMA worked with it.
- `--ipc host` + private PID ns + `PD_PID_OFFSET_d0=30000`, `PD_PIDHOST=0` on crusoe — verified fix of the PID collision.
- `PD_STAGGER=0` — stagger reason was the PID collision; s3g passed without it.
- Bootstrap/waiting timeouts 3600 — warmup cover, not a perf lever.
- sglang-router, `--dp-aware`, prefill `cache_aware` as A arm, decode `round_robin` as A arm, ports 6100/6200.
- Engine `follow_bootstrap_room` + `SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1` — fixes s3a7/s3a8, transport-independent.
- Router timeouts / no retries / no breaker / no health check; router `--ulimit nofile=1048576`.
- P `--schedule-policy shortest-prefill-first` — watch TTFT max at c768; hrrn if tail explodes.
- No `--prefill-decode-interval` (n/a in PD); decode polling interval 1 (GB300 went back to 1).
- P `--swa-prefix-tails 2048` (= GB300); D tails 0 (radix off) — keep values, make them defaults (FIX NOW 2).
- Decode radix cache off — V4.1 unified layout rejected; KB GLM -4 %.
- `--chunked-prefill-size 65536` (16384/rank); P MR 256 (64/rank = GB300); D MR = CONC; D graph bs CONC/4; P graph bs 128 (inert).
- `--disaggregation-decode-extra-slots` unset (0).
- DPA on both roles; PP rejected for DSv4.1 in this image [FH hook]; prefill CP only if a trace shows need.
- D shape TP4 DPA4 EP4 for the reference.
- DSpark block 5 + `SGLANG_SIMULATE_ACC_LEN=3.51` — benchmark contract.
- FOOWW — already on by image default.
- `--fp8-gemm-backend aiter` and the #5034 SGLANG_* env block; `--enforce-shared-experts-fusion` (no-op under EP4);
  `SGLANG_SHARED_EXPERT_TP1=1`, `SGLANG_DP_SHARED_EXPERT_LOCAL=1`; `SGLANG_OPT_HIP_FLYDSL_MXFP8=1` (no reader, no-op).
- `--cuda-graph-backend-prefill disabled` — required while bounded replay is tested on HIP.
- c768 as the tuning point, FAST for screens; c256 baseline only.

# Audit: KV transfer and networking decisions in the SGLang PD launch (2026-11-27)

Scope: group "KV transfer & networking" of the old-era decision audit. Read-only. No GPU job. One `docker run --rm
--network none` (no devices) on a16-19 to read `strings` of the Mooncake `.so` in the local image
`lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261119`. This is NOT the run image (`...-20261111`), so binary facts
below are [FH for 1119] and [2H for 1111] until checked in 1111.
Labels: [FH] read by me at the pointer; [2H] second-hand or my arithmetic. "measure:" = what would settle it.

Launch read: `scripts/sgl/s3_pd_lib.sh`, `s3_pd_a_p4d4.sh`, `s3_pd_onectr.sh`, `sgl_node_go2.sh` (all under
`yihou/dsv41_vllm_pd_20261119/`). Current knobs: `PD_PIDHOST=0 PD_PID_OFFSET_d0=30000 PD_STAGGER=0 PD_MODE=fast
PD_XFER=mooncake PD_IB=ionic_2` (MC_DISABLE_HIP=1 default), P/D `--mem-fraction-static 0.55`, c768.

## Summary table

| # | decision | current | verdict |
|---|---|---|---|
| T1 | transfer backend | Mooncake (`PD_XFER=mooncake`) | keep |
| T2 | new-node script still launches MoRI | `sgl_node_go2.sh`: `PD_XFER=mori` | fix_now |
| T3 | `MC_RDMA_NOTIFY_ENABLED` | unset (Mooncake default 1 = on) | fix_now (=0) |
| T4 | NIC: single `ionic_2` for all 8 ranks, RDMA loopback | `--disaggregation-ib-device ionic_2` | keep (baseline); multi-NIC = test later |
| T5 | `MC_DISABLE_HIP=1` (force same-host RDMA, no HIP IPC) | set | keep as baseline; HIP-IPC arm = test |
| T6 | KFD double count of NIC-pinned VRAM: workaround | mem-fraction 0.55 both roles | test (AMD_GEM / custom pool) |
| T7 | `MC_HIP_KFD_PIN_FIX` | unset (default 1, probe) | test (llying sets 0) |
| T8 | `MC_GID_INDEX=1` | set | keep |
| T9 | `MC_MAX_MR_SIZE=1073741824` | set | keep |
| T10 | `MC_IB_TIMEOUT=18` | set | keep (likely no-op; verify) |
| T11 | host ionic provider bind-mount | `PD_MOUNT_HOST_IONIC=1` (code default) | keep; fix stale header comment |
| T12 | `--ipc host` + per-container PID ns + `PD_PID_OFFSET_d0=30000` | as is | keep; add rank-PID census gate |
| T13 | sender transfer-queue shard (Mooncake port-sum % 4) | stock | test (measure first) |
| T14 | `MC_CUSTOM_TOPO_JSON` (llying sets per role) | missing | discuss (content unknown) |
| T15 | `MC_ENABLE_DEST_DEVICE_AFFINITY` (GB300 sets 1) | missing | test, only with multi-NIC (T4) |
| T16 | `SGLANG_DISAGGREGATION_{BOOTSTRAP,WAITING}_TIMEOUT=3600` | 3600 | keep |
| T17 | stale comments that encode the old PID-collision misreading | `PD_VIS`, `PD_MC_DISABLE_HIP` header text | fix_now (comments only) |

## Details

### T1. Backend: Mooncake vs MoRI -> keep Mooncake
- Origin: MoRI was chosen 11-24/25 after Mooncake failed. The Mooncake failures on v3-070 (s3m 0.85, s3m2 0.80) were
  `CUDA error: out of memory` at `scheduler.py:2103` right after "RdmaTransport: registered 68 buffers", i.e. the KFD
  double count of dma-buf-registered VRAM, the same mechanism that killed MoRI decode with HIP 209
  [FH `debug/pd_decode_209.md` verdict items 1-5]. The 2-container RCCL failure was a PID collision [FH KB
  `samenode-pid-collision`]. Neither is a Mooncake defect; both apply to MoRI too.
- MoRI's own record on crusoe/openai: multi-NIC `ionic_0..3` "CQE error ... remote access error" (s3a-v3066) [FH
  `debug/dp_rank_nic_pairing.md` §2.3]; 351-376 "Work Request Flushed Error" on DP1 (openai PD-A) [FH
  `research/BASELINE.md:63`]; s3g scored 144,161 with D `num_decode_transfer_queue_reqs` mean 34.2 -> ~3.8 s per
  request waiting for KV [FH gauges, 2H Little] (`results/s3g-v3215/README.md`).
- Mooncake reference: llying vLLM PD on crusoe, Mooncake single NIC ionic_2 loopback, transfer mean/p90 25/58 ms at
  c640 463,531 [FH `debug/llying_EXPERIMENT.zh-CN.md:51`]; 27 ms mean in BASELINE [FH `BASELINE.md:62`]. KB, GB300
  Dynamo-SGLang (#4997/#4673) and llying #5138 all use Mooncake [FH `research/ix_sglang_dsv41.md:106-126`].
- No evidence that MoRI is faster. The user rule applies -> Mooncake. Note: s3k (Mooncake c768) failed with "Prefill
  bootstrap failed" at 15:05:49Z [FH `coordination/watchdog.md`]; cause not read here. measure: first error lines
  in s3k p0/d0 server.log, plus `num_transfer_failed_reqs_total`.

### T2. `sgl_node_go2.sh` hard-codes MoRI -> fix_now
- `sgl_node_go2.sh:28` runs `PD_XFER=mori`, and its header (line 4) says "MoRI single NIC ionic_2" [FH]. Any new-node
  bring-up through it violates the user's Mooncake rule. Change to `PD_XFER=mooncake` (+ T3 env). One-line edit.

### T3. `MC_RDMA_NOTIFY_ENABLED=0` -> fix_now
- llying R14 sets it on both legs [FH `debug/llying_fb00ff0/raw_pd1p1d-c704-r4-hipvmm-1124T2201_{prefill,decode}.cmd`].
- llying InferenceX #5138: with Mooncake's native notifications on (default), "every endpoint adds a QP and two 16 MiB
  registered buffers"; the decode's ionic NICs ran out of firmware table entries (`Failed to modify QP to RTS`,
  `CREATE_MR ... BAD_ATTR`); `=0` fixed it [FH `debug/ix_pr_5138.json` body].
- Mooncake PR #5723 (open): the channel registers 32 MiB host memory per endpoint, slows connection setup, and runs a
  polling thread [FH `gh pr view 5723`].
- SGLang 6be0d75 Mooncake conn does not use TE notifications (control plane is ZMQ; `grep -i notif` finds only ZMQ
  abort notifications) [FH `debug/sglang_6be0d75/.../disaggregation/mooncake/conn.py`].
- The variable is read by the 1119 image's `engine.so` [FH strings]. With single-NIC loopback, P's and D's
  endpoints sit on the same NIC (`ionic_2`), and a GB300-style multi-P shape multiplies endpoints, which is exactly the
  #5138 failure condition [2H].
- Effect on throughput: unknown. measure: none needed to adopt; check the 1111 image reads it (`strings`).

### T4. Single NIC `ionic_2` -> keep as baseline
- Origin: llying's crusoe choice; reason: rails are isolated (`ionic_i` reaches only `ionic_i`), any P rank may send
  to any D rank, and the PyPI Mooncake could not pick a NIC by destination [FH `llying_EXPERIMENT.zh-CN.md:28`].
  Same holds for our router: decode rank = router round_robin, independent of the prefill rank [FH
  `dp_rank_nic_pairing.md` §1.1-1.4].
- Capacity: same-device loopback ~40 GB/s (host-memory perftest) [FH KB `same-node-hip-ipc` Watch out]. Bytes per
  request 220 MB (whole prompt, decode radix off) [FH `BASELINE.md:61`]. At the 503k target over 8 GPUs and ISL ~127k,
  qps ~31 -> ~7 GB/s, ~17 % of loopback [2H arithmetic]. llying's 25 ms mean at 463k says the single NIC was not his
  limit [FH].
- Alternative (config-only, Mooncake): shared list `ionic_0,ionic_1,ionic_2,ionic_3` on both legs +
  `MC_ENABLE_DEST_DEVICE_AFFINITY=1` (initiator uses the same-named NIC on the peer -> same-device loopback on each
  rail) [FH KB kv-transfer `dcp-fanout-rails`; variable present in 1119 strings]. `MC_ENABLE_DEST_LOCAL_RAIL` (KB best
  stack) is NOT in the 1119 strings [FH]. Never mix devices across legs: same-host RDMA between two different ionic
  devices never completed [FH KB].
- measure: per-NIC byte counters at 1 s during a scored window (`llying_repro/w/scripts/ionic_counters.sh`); only
  above ~50 % of 40 GB/s is multi-NIC worth an A/B.

### T5. `MC_DISABLE_HIP=1` -> keep as baseline; HIP-IPC transport arm = test
- Origin: "vLLM on crusoe: intermittent hipIpcOpenMemHandle 201 with HIP allowed; llying ran MC_DISABLE_HIP=1" [FH
  `s3_pd_lib.sh:14-15`]. KB: error 201 at `hipIpcOpenMemHandle` is the CLR same-PID guard of the PID collision
  [FH KB `samenode-pid-collision` Purpose item 2]. So the original reason is the PID collision, now handled by the PID
  offset (T12). llying himself runs P and D in one container (one PID namespace) with DISABLE_HIP=1 [FH cmd files].
- KB says "never set MC_DISABLE_HIP same-node" because cross-device same-host RDMA hangs [FH]; our single shared
  device is the case that works (~40 GB/s), so the rule's reason does not apply [2H].
- Why the HIP arm is worth one A/B: with `MC_TE_FILTERS=<non-existent device>` Mooncake installs 0 HCAs and only
  tcp + hip, so no GPU memory is registered with the NIC [FH KB `same-node-hip-ipc` S1, `mooncake-ionic-limits`]. That
  removes the dma-buf registration that causes the KFD double count (T6) and could allow mem-fraction back to ~0.85
  [2H; KB adopted this recipe exactly on "no peer-mem, ionic without ODP" nodes, FH]. Risk: on GLM the same-node HIP
  path ran 2.6 GiB/s per call under load, transfer_kv p50 6-7.5 s vs 1.1 s cross-node, cause open [FH KB]; DSv4.1
  moves ~220 MB/request vs GLM 4.8-5.4 GB [FH], i.e. ~22x fewer bytes [2H]. Correctness needs Mooncake #4340 on
  both legs if any interior registration occurs [FH KB S3]; whether 1111's Mooncake has #4340: unknown.
- measure: (a) Mooncake census at bring-up ("Found 0 HCAs" x4, "HIP transport installed" x4, no 201); (b)
  hipMemGetInfo free after first transfer vs after init (`SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000`); (c) c768
  score + `num_decode_transfer_queue_reqs` vs the RDMA-loopback baseline.

### T6. KFD double count workaround (mem-fraction 0.55) -> test the real fix
- Current: P and D `--mem-fraction-static 0.55` (+ D tails 0, P tails 2048) so free VRAM survives the double count
  [FH `pd_decode_209.md` Q3.1; s3g config]. Slope 2.78 GiB per 0.01 of f [FH logs] -> 0.55 vs 0.85 costs ~83 GiB of
  pool per rank [2H].
- llying runs GMU 0.95 because his KV is in GEM memory ("6.16.13 counts dma-buf-registered VRAM twice and this
  cluster has no peer memory") [FH `llying_EXPERIMENT.zh-CN.md:27`, BASELINE R14 row]. GB300 recipe sets
  `SGLANG_MOONCAKE_CUSTOM_MEM_POOL=True` [FH `ix_sglang_dsv41.md:192`].
- Mooncake routes: sglang#50938 (`SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM`) + Mooncake#5584 HipGemAllocator, both
  open [FH `gh` 11-27; `pd_decode_209.md` Q3.4]. 6be0d75 supports only NVLINK/BAREX/INTRA_NODE_NVLINK pool types [FH
  `disaggregation/mooncake/utils.py:27`]. Needs a Mooncake build from the PR branch + an sglang overlay.
- Cheaper alternative: T5 HIP arm (no NIC registration at all).
- Belongs to the user's "fix Mooncake" route. measure: free VRAM after first transfer at 0.85 with GEM pool; KV
  tokens per rank vs 0.55; c768 score.

### T7. `MC_HIP_KFD_PIN_FIX` -> test
- 1119 Mooncake reads it [FH strings]; Mooncake doc: default `1` probes the driver and holds one page-sized
  `ibv_reg_mr` anchor per allocation, which "needs the amdgpu peer-memory client"; on failure anchors switch off and
  the double charge returns; costs an extra MR on the first NIC [FH `gh search code` docs/.../transfer-engine/index.md;
  merged PR #4657]. crusoe has no peer-memory module [FH `pd_decode_209.md` item 2]. llying sets `0` [FH cmd].
- So on crusoe it most likely does nothing useful and adds MRs on ionic_2 [2H]. measure: P/D log lines of the
  KFD-pin probe at Mooncake init; then set `0` with T3 if the probe reports no anchor.

### T8-T10. `MC_GID_INDEX=1`, `MC_MAX_MR_SIZE=1G`, `MC_IB_TIMEOUT=18`
- GID 1: same in llying and the KB kit [FH]. Keep.
- MR size 1 GiB: ionic max_mr_size 2 GiB, 1 GiB-aligned split buffers failed `Invalid argument` [FH KB
  `mooncake-ionic-limits`]; llying sets it [FH]. Keep.
- IB timeout 18: no string containing `IB_TIMEOUT` in the 1119 `engine.so` [FH strings]; KB warns the stock v0.5.22
  engine also lacked it [FH]. Likely a no-op [2H for 1111]. Harmless; keep. measure: `strings` in 1111.

### T11. Host ionic provider bind-mount -> keep; fix comment
- Code default `PD_MOUNT_HOST_IONIC=1` (`s3_pd_lib.sh:24`) while the header says "default 0" (`:16`) [FH]. s3g ran with
  the mount and RDMA worked [FH README]. The 1119 image ships its own `libionic-rdmav34.so` + `ionic.driver` and glibc
  2.39 [FH docker]; llying did not mount because his image had glibc 2.35 and its own driver worked [FH
  `llying_EXPERIMENT.zh-CN.md:29`]. The claim "image provider rejects the host kernel ABI" is not verified [2H].
  measure (optional): `ibv_devices` + smoke with mount=0 in 1111.

### T12. `--ipc host`, private PID ns, `PD_PID_OFFSET_d0=30000` -> keep; add census gate
- crusoe denies `--pid host`; offset 30000 verified on v3-070 (s2p-...-g47pid passed RCCL init beside a container
  with PIDs 434-437) [FH `s3_pd_lib.sh:110-113`]; KB fix kept the same value 3/3 [FH KB]. `--ipc host` is required for
  RCCL p2p / HIP IPC [FH KB].
- Missing vs KB: the rank-PID census gate before the smoke (`items/code/pidcensus.sh`) [FH KB How to run]. A
  GB300-style multi-P shape needs a distinct offset per extra container (KB S8, second-hand there).
- Alternative: one container (`s3_pd_onectr.sh`), as llying does; no run completed yet [FH `BASELINE.md:163`].
- Side note: `--shm-size` has no effect with `--ipc host` [2H docker semantics].

### T13. Sender transfer-queue shard -> test after a measurement
- Mooncake prefill: `SGLANG_DISAGGREGATION_QUEUE_SIZE` 4 queues; shard = sum of destination session ports % 4 [FH
  `mooncake/conn.py:3405-3410`, `environ.py:813`]; thread pool default `min(max(4, cpu/2//8), 12)` split over the
  queues [FH conn.py:335-352].
- KB: when a prefill rank's destination set is constant, one worker per DP does all sends; hashed room gave +8.2 %
  (DCP) / +7.5 % same-node (TPOT rose, not adopted) [FH KB `sender-queue-shard`]; upstream draft sglang#42163.
- In PD-A each request goes to one D rank picked by round_robin, so the key varies with the D rank's port; whether
  the 4 D-rank ports collide mod 4 is unknown [2H]. llying uses 10 sender workers [FH cmd].
- measure: `py-spy dump` of a P scheduler under c768 load, count busy transfer workers; D ports from the bootstrap
  log. Patch (hashed room) only if fewer than 4 are active.

### T14. `MC_CUSTOM_TOPO_JSON` -> discuss
- llying passes a per-role topology JSON (`mc-topo-prefill.json` / `mc-topo-decode.json`) [FH cmd]; content not read
  (in llying's crusoe dir). With one listed NIC it may only silence Mooncake's GPU->NIC preference [2H]. measure: read
  the two JSON files (needs llying's permission or a copy).

### T15. `MC_ENABLE_DEST_DEVICE_AFFINITY=1` -> test, only with T4 multi-NIC
- GB300 recipe sets it [FH `ix_sglang_dsv41.md:195`]; read by 1119 `engine.so` [FH]. Inert with a single NIC [2H].

### T16. Bootstrap / waiting timeouts 3600 -> keep
- KB kit used 1800 and warns not to raise WAITING_TIMEOUT to hide prefill queueing [FH KB kv-transfer Watch out].
  3600 here covers the long warmup; not a perf lever. Count `KVPoll` timeouts per run as the KB asks.

### T17. Stale comments -> fix_now (text only)
- `s3_pd_lib.sh:95-97` (`PD_VIS` "Hypothesis, being tested") and `:14-15` (`PD_MC_DISABLE_HIP` reason) predate the
  PID-collision root cause; they will mislead the next reader into keeping DISABLE_HIP / ROCR-vs-HIP for the wrong
  reason [FH text; root cause FH KB].

## Missing vs KB / llying / GB300, not adopted, for the record
- `MOONCAKE_DISABLE_HIP_DMABUF`: llying `0` on crusoe (no peer mem, dma-buf needed); #5138 `1` on AUS (peer mem)
  [FH]. Leave unset/0 on crusoe.
- `MC_NUM_QP_PER_EP=1` (ATOM kit, hang with 2 QPs) [FH KB, second-hand there]: not needed unless hangs appear.
- MoRI-only env in `pd_envs` (`MORI_*`, `SGLANG_MORI_*`): inert under `PD_XFER=mooncake` [FH code path].

# Audit: topology and parallelism decisions in the SGLang PD launch (DSv4.1-Flash, MI355X, AgentX)

Written 2026-11-27, read-only audit (no GPU job, no container, no commit). Group: topology & parallelism.
Tags: [FH] = read by me at the pointer; [2H] = second-hand / arithmetic / inference. "measure:" = open, with the
measurement that settles it.

Launch audited [FH]: `dsv41_vllm_pd_20261119/scripts/sgl/s3_pd_lib.sh`, `s3_pd_a_p4d4.sh`, `sgl_node_go2.sh`,
`s3_pd_onectr.sh`, run knobs `PD_PIDHOST=0 PD_PID_OFFSET_d0=30000 PD_STAGGER=0 PD_MODE=fast PD_XFER=mooncake PD_IB=ionic_2`,
P extra `--mem-fraction-static 0.55 --swa-prefix-tails 2048`, D extra `--mem-fraction-static 0.55 --swa-prefix-tails 0`, c768.

## 0. Summary

- **No clean c>=512 SGLang PD run exists.** s3h/s3h2 (MoRI c512) and s3k (Mooncake c768) aborted in warmup with a
  router->P 502 [FH `s3_pd_lib.sh` router comment; `coordination/team-polls.md` poll #33; `coordination/watchdog.md` 14:58Z].
  The only scored PD point is s3g c256 144,161 (MoRI) [FH `results/s3g-v3215/README.md`]. Every topology A/B below
  therefore needs a clean c768 reference on the current P4D4 first; that is the first action, not a topology change.
- **The shape decisions were all made on 11-24..27 under constraints that have since moved**: TP2 PD decode "dies at
  the first request" (Triton HIP 209) is now attributed to KFD double-counting of NIC-pinned VRAM, with a sizing
  workaround (D mem 0.55, tails 0) that works on TP4 [FH `debug/pd_decode_209.md` Verdict + Q3; s3g ran with it].
  So the reason P6D2 / P2D2 were parked no longer holds by evidence, but TP2 decode with the workaround is **not
  yet run** (measure: TP2 PD decode bring-up with D mem 0.55 / tails 0).
- **fix_now: none in this group.** Nothing here is both clearly wrong and cheap with strong evidence.
- **test (ranked)**: (1) P instance shape 2x(TP2 DPA2 EP1) instead of 1x(TP4 DPA4 EP4); (2) P:D ratio / footprint,
  incl. llying's exact density analog (P2D2 on 4 GPUs at c704-c768); (3) P MoE EP1 vs EP4; (4) decode DP-rank
  balancing (router RR pin vs engine `total_requests`); (5) decode MoE a2a/EPLB; (6) GPU/NUMA placement.
- **discuss**: PD vs colocated (colocated SGLang 249k and vLLM DEP8 515k exist on this hardware); sessions per GPU at
  c768 on 8 GPUs (96/GPU vs llying 176/GPU, GB300 185-220/GPU); cross-node PD (needs 2 nodes).
- **keep**: two containers + PID offset 30000, STAGGER=0, one sglang-router container + its port layout,
  `--dp-aware` + `follow_bootstrap_room` + `FORCE_QUERY_PREFILL_DP_RANK=1`, DP attention on both roles
  (PP is rejected for DSv4.1 in this image, so the KB's best GLM prefill shape PP4xTP1 is not available).

## 1. Reference shapes (what the others run)

| | P | D | P:D GPUs | conc / sessions per GPU | score tok/s/GPU |
|---|---|---|---|---|---|
| ours s3g [FH results/s3g-v3215/README.md] | 1x TP4 DPA4 EP4 (GPUs 0-3) | 1x TP4 DPA4 EP4 (4-7) | 4:4 | c256 / 32 | 144,161 (FAST 1200 s) |
| ours now (planned) | same | same | 4:4 | c768 / 96 | none yet (warmup aborts) |
| llying R14 [FH research/llying_latest.md §2] | 1x DP2xTP1, MoE TP2 (no EP) | 1x DP2xTP1 | 2:2 (4 GPUs) | c704 / 176 | 503,150 (3600 s) |
| GB300 Dynamo-SGLang [FH research/ix_sglang_dsv41.md §1,§4] | 9x or 7x DEP2 (TP2 DP2 EP2) | 1x DEP16, EPLB 16 redundant | 18:16 / 14:16 | c7480 / 220, c5540 / 185 | 1,071,944 / 992,956 |
| SGLang colocated #5034 [FH ix §2] | TP4 DPA4 EP4 colocated | - | 4 GPUs | c256 / 64 | 249,096 (CI) |
| vLLM colocated #5195 (unpublished, rejected for merge) [FH ix §0.3] | DEP8 colocated | - | 8 GPUs | c1024 / 128 | 515,633 (CI) |

Per-P-GPU client input rate [2H arithmetic]: ours c256 144,161 x 8 / 4 = ~288k tok/s; llying ~998.7k [2H llying_latest §3];
GB300 ~2.0M [FH ix §3 derived].

## 2. Decision-by-decision

### D1. Single P instance, TP4 DPA4 EP4 on 4 GPUs
- Current: one prefill server `--tensor-parallel-size 4 --data-parallel-size 4 --expert-parallel-size 4 --enable-dp-attention`
  on GPUs 0-3 [FH s3_pd_a_p4d4.sh:11-13].
- Origin: "#5034 x2 split" - copied from the colocated #5034 TP4 DPA4 EP4 c256 config on 11-24 [FH s3_pd_a_p4d4.sh:1-4,
  s3_pd_lib.sh:3].
- Evidence for change:
  - GB300 SGLang PD uses many DEP2 prefill workers [FH ix §4 :63-140].
  - On MI355X colocated at c128 (CI sweep 44231353783, PR #5034 table): TP2 DPA (EP1) 231,002 > TP2 DPA EP2 207,331 >
    TP4 DPA EP4 159,880 tok/s/GPU [FH debug/ix_pr_5034.json body]. Narrower instances are higher per GPU at that load;
    colocated, not PD, so the transfer to a PD prefill role is [2H].
  - All 4 P ranks of PD-A showed the same ~0.92 s inter-batch gap (DP-attention sync) [FH via BASELINE §3a, RD §4].
  - KB: one prefill instance beats two **until it saturates** (+27.7 % per GPU at C64, GLM, teammate) [2H KB
    shape-pd-ratio-instances]; so the direction depends on whether P saturates at c768 (unknown).
  - TP2 DPA in PD previously only failed on the decode side (209); a TP2 *prefill* (P1 of P6D2) came up [FH resume.e2e.md:36-37].
- Alternative: 2 prefill servers TP2 DPA2 (EP1, per the c128 data) on GPUs 0-1 and 2-3, D unchanged; router with two
  `--prefill URL BOOT` entries (the P6D2 script already shows the port/bootstrap layout, s3_pd_b_p6d2.sh:17-19).
- Verdict: **test** (rank 1 in this group), after a clean c768 P4D4 reference. Needs a 3rd container + a 2nd PID offset
  (e.g. 60000; measure: `/proc/sys/kernel/pid_max` on the node) and pd_init's port check list extended (28996/26791 are not in it).
- Read-out: P uncached tok/s per P GPU, P `num_queue_reqs` per rank, D running.

### D2. P MoE expert parallel EP4 (a2a `none`)
- Current: P `--expert-parallel-size 4`, moe-a2a-backend default `none` [FH s3_pd_a_p4d4.sh:11; BASELINE §2 "a2a none"].
- Origin: inherited from #5034 c256 [FH].
- Evidence for change: llying's P uses MoE TP (no EP); his EP2 + MegaMoE arm made the P full step +35 % (vLLM) [FH
  llying_latest.md §2 "no gain"]; #5034 c128 TP2 EP1 > TP2 EP2 (above) [FH]. No TP4 EP1 vs EP4 datum for DSv4.1 exists.
- Alternative: P EP1 (MoE TP4), or EP1 inside the TP2 instances of D1.
- Verdict: **test** (fold into D1 as the EP setting of the TP2 instances; a TP4 EP1 vs EP4 P-only A/B is second priority).

### D3. Decode TP4 DPA4 EP4 on 4 GPUs (decode DP/EP width)
- Current: D TP4 DPA4 EP4, MR = conc (768 -> 192/rank), graph bs 192 [FH s3_pd_a_p4d4.sh:10,21-22].
- Origin: symmetric copy of the P shape (11-24).
- Evidence: at c256 D ran 74.7 requests summed over 4 ranks (~19/rank) with gen 8.9k tok/s [FH s3g README]; llying's D
  runs ~204/rank on DP2 [FH llying_latest §3]; GB300 runs 192/rank on DEP16 [FH ix §4]. Nothing shows D width binding.
  D KV capacity at mem 0.55 / tails 0 was predicted ~41.7M full tokens/rank [2H pd_decode_209.md Q3]; measure: D
  `token_usage` and per-rank running at c768.
- Alternative: narrower D (TP2 DPA2) to free GPUs for P (see D4), or wider D only across nodes.
- Verdict: **keep** for the c768 reference; revisit with D4.

### D4. P:D GPU ratio 4:4 and total footprint 8 GPUs
- Current: 4:4 on one 8-GPU node, score denominator hard-coded 8 and KIT_EP=4 in `pd_point` [FH s3_pd_lib.sh:173-180,
  s3_pd_a_p4d4.sh:26].
- Origin: 11-24 plan; P6D2 (`s3_pd_b_p6d2.sh`: P TP4 + P TP2 + D TP2) parked because TP2 PD decode died with HIP 209
  [FH resume.e2e.md:36-37].
- Evidence for change:
  - The HIP 209 mechanism (KFD double count of NIC-pinned VRAM, sglang#51758 / mori#721) applies to any decode width;
    the D mem 0.55 / tails 0 workaround brought TP4 decode through a scored run [FH pd_decode_209.md; s3g README]. Whether it
    unblocks TP2 decode is not run.
  - c256 queue split: D transfer queue 34.2 and P inflight 16.1 vs P waiting 10.0 (sums over 4 ranks) [FH s3g README] -
    the transfer stages, not P compute, held most requests at c256 with MoRI. With Mooncake at c768 the split is unknown.
  - llying's target is 1:1 (2:2) on **4 GPUs** at c704 = 176 sessions/GPU [FH llying_latest §2]; GB300 P:D 18:16 / 14:16 [FH].
- Alternatives: (a) P6D2 (needs TP2 decode); (b) llying's density analog: P2D2 = P TP2 DPA2 + D TP2 DPA2 on 4 GPUs,
  c704-c768, denominator 4 (two such stacks fill a node); (c) keep 4:4.
- Verdict: **test**, ordered after the clean c768 reference and only after the queue split names the stage
  (llm-pd-bottleneck-finder: "the bottleneck moves when you rebalance P:D"). (b) is the most direct comparison to the
  target; it needs `pd_point` to take the GPU count as a parameter (currently 8).

### D5. PD vs colocated
- Current: PD.
- Origin: the task is "SGLang PD" (mission.md task 2).
- Evidence: colocated SGLang #5034 249,096 CI / 244,870-250,044 ours [FH ix §2, team-polls #15]; PD best 144,161 [FH];
  vLLM colocated DEP8 c1024 515,633 above the PD target (CI, rejected for merge) [FH ix §0.3]; AMD SGLang PRs claim ~400k
  colocated DEP2 + HiCache, scope unstated [2H BASELINE §1]. KB GLM: aggregated 32,228 vs PD 37,310 (uncontrolled) [2H].
- Alternative: a colocated SGLang control at c768 on the same node, as a reference curve.
- Verdict: **discuss** (user's call: the task fixes PD; the colocated numbers only say PD is currently 1.7x below colocated SGLang).

### D6. Sessions per GPU (concurrency vs footprint)
- Current: c768 on 8 GPUs = 96 sessions/GPU (user rule: tune at c768; c512/c1024 ok).
- Evidence: llying 176/GPU; GB300 185-220/GPU, sized "so prefill always has queued work" [FH ix §4 #4673 quote (author text)].
  At c256 only part of the lanes were in flight (PD-A on openai: 112 of 256) [FH via BASELINE §2].
- Alternative: hold c768 but shrink the footprint (D4 b, 4 GPUs -> 192/GPU), or c1024 on 8 GPUs (128/GPU).
- Verdict: **discuss** - the c768 rule and the 8-GPU footprint together fix density at about half of llying's.

### D7. Same node (8 GPUs, P->D over one ionic NIC loopback) vs cross-node
- Current: P and D on one node; Mooncake with MC_DISABLE_HIP=1 on ionic_2 for all ranks [FH s3_pd_lib.sh:13-15,82-85].
- Evidence: KB GLM: same-node -> cross-node +14.4 / +16.9 % (confounded, Mooncake HIP-IPC path) [FH KB deployment-shape];
  KB: same-host RDMA between two *different* ionic devices never completes, same-device loopback ~40 GB/s [FH KB
  same-node-hip-ipc README:229-231]; KB says "never force same-host KV onto RDMA with MC_DISABLE_HIP=1" (about the
  different-device case) [FH same README:231]. llying ran same-node, single NIC ionic_2, Mooncake [FH llying_latest §2;
  MC_DISABLE_HIP=1 on his side is 2H from the lib comment, not found in the kit copy].
- Alternative: P on node A, D on node B with rail i <-> i.
- Verdict: **discuss** (needs 2 nodes; pool constraints). Transfer-path details belong to the transfer group.

### D8. Two engine containers + PID offset 30000 on D
- Current: `PD_PIDHOST=0`, `PD_PID_OFFSET_d0=30000` [FH s3_pd_lib.sh:106-114].
- Origin: crusoe denies `--pid=host`; second RCCL container died in ncclCommInitRank with colliding PIDs; fix verified on
  v3-070 (s2p ranks PID 30436-9) [FH lib comment :106-109; KB samenode-pid-collision]. s3g ran with it [FH].
- Alternative: one container (`s3_pd_onectr.sh`); s3o (one container, MoRI) failed smoke with RDMA remote access error
  [FH team-polls :41]; never ran clean.
- Verdict: **keep**. For 3+ engines (D1/D4) add one offset per extra container. `PD_PIDHOST` default is still 1 in the
  lib (correct on openai, denied on crusoe) - keep, the wrapper sets it.

### D9. Stagger off (P and D load concurrently)
- Current: `PD_STAGGER=0` [FH sgl_node_go2.sh:30; s3_pd_a_p4d4.sh:16].
- Origin: STAGGER=1 was added after s3a-p4d4-c512 "P died in ncclCommInitRank when both inited at once" [FH
  s3_pd_a_p4d4.sh:14-15]; later root-caused to PID collision (D8). s3g ran with STAGGER=0 and passed [FH].
- Cost note: concurrent loading slowed weight load (g47 load_weight 1101 s while g03 also loaded) [FH watchdog 08:07Z];
  effect on bring-up time only, not on score.
- Verdict: **keep**.

### D10. Router: one sglang-router container, port 8000, `--dp-aware`, prefill `cache_aware`, decode `round_robin`
- Current [FH s3_pd_lib.sh:146-160]; engines `--load-balance-method follow_bootstrap_room` +
  `SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1` [FH s3_pd_a_p4d4.sh:4-6, s3_pd_lib.sh:64-67].
- Origin: s3a7 (router warning + 502 without follow_bootstrap_room) and s3a8 (follow_bootstrap_room conflict without
  FORCE_QUERY) [FH comments]. Ports: P 6100 / D 6200, derived ZMQ block at port+233 (6 fixed + DP ranks) [FH
  sglang server_args.py:805,907-935] - no overlap for 100-port strides.
- Evidence for change:
  - Decode: router picks decode DP rank round-robin, independently of prefill, load/KV-blind [FH debug/dp_rank_nic_pairing.md §1.1];
    GB300 uses decode round-robin + engine `load-balance-method total_requests` ("keeps per-rank running within 2-7")
    [FH ix §4, author text]. Effect at c768 unknown.
  - c>=512 warmups aborted with router->P 502 (s3h, s3h2, s3k); nofile raised in the lib, cause not confirmed [FH lib :154-156].
    llying needed a listen backlog 4096 at the warm-up switch [FH llying_latest §2]. measure: router.log/EMFILE, `ss -ltn`
    backlog drops, router CPU% at c768.
- Alternative: keep layout; A/B decode balancing (router not pinning D rank, engine `total_requests`); Infera Rust
  router (kv-aware + session affinity) is a router-group item.
- Verdict: layout **keep**; decode balancing **test**; the c>=512 502 is a blocker to resolve before any topology test.

### D11. Prefill parallelism family: DPA vs PP vs prefill CP
- Current: DP attention.
- Evidence: KB's best GLM prefill was PP4xTP1 (+8.8 %) [FH KB]; this image rejects PP for DeepSeek-V4.1
  ("DeepSeek-V4.1 does not support pipeline parallelism yet") [FH debug/sglang_6be0d75 arg_groups/deepseek_v4_hook.py:428-436].
  Prefill CP is allowed for DSpark PD only with `--enable-prefill-cp --cp-strategy interleave` [FH same file :442-464];
  no measurement on any stack for DSv4.1.
- Verdict: **keep** DPA; PP unavailable; CP only if a P trace shows long-uncached-prompt attention dominating (measure: P trace).

### D12. Decode MoE a2a backend / EPLB (GB300 uses EPLB with redundant experts)
- Current: a2a `none`, no EPLB.
- Evidence: GB300 DEP16 decode `enable-eplb`, 16 redundant experts [FH ix §4]; this image lists `mori` among DSpark DP a2a
  backends [FH model_override_base.py:63]; decoder bounded replay requires a2a `none` on ROCm with DPA [FH deepseek_v4_hook.py:478-490].
  Whether EPLB runs for DSv4.1 on ROCm 6be0d75 is not checked (measure: code read of EPLB guards + bring-up).
- Verdict: **test** (low priority; EP4 on one node gives EPLB little room [2H]).

### D13. GPU / NUMA placement P 0-3, D 4-7
- Current: contiguous halves [FH].
- Evidence: KB: interleaved layout (P 0,1,4,5 / D 2,3,6,7) never run [FH KB same-node-hip-ipc :267-268]; no NUMA/NIC
  affinity data for ionic_2 vs GPUs 4-7 on crusoe in our notes. measure: `rocm-smi --showtopo`, NIC NUMA node.
- Verdict: **test** (low priority).

## 3. First actions implied (no GPU run done here)

1. Clean c768 P4D4 Mooncake reference (resolve the warmup 502 first) with the queue split per role.
2. Then D1 (2x TP2 DPA2 EP1 prefill) at c768.
3. TP2 PD decode bring-up with D mem 0.55 / tails 0 -> unblocks D4 (P6D2 and the 4-GPU P2D2 density analog).
4. User decisions: D5, D6, D7.

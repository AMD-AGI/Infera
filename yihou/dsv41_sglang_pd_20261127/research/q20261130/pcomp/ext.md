# pcomp/ext.md - external evidence on late decode allocation (`prefill_complete`) for DSv4.1 SGLang PD

Date 2026-11-30. Scope: upstream sglang (PRs, issues, origin/main), agent_sys KB, vLLM PD D-side allocation.
Tags: [FH] first-hand (code/PR text read now), [2H] second-hand (KB/teammate reports), [inference].
SG = /home/yihou/dev/git.16-19/sglang (6be0d75ae = our image, 2026-11-11; origin/main fetched = f300e5fa79, 2026-11-30).

## 0. Headline

1. The DPA rejection we hit is a known validator bug, fixed upstream by PR #50520 (merged 2026-11-16, 5 days after
   6be0d75ae): `if cfg.tp_size != cfg.attn_dp_size:` replaces `attn_dp_size = cfg.dp_size if cfg.enable_dp_attention else 1`.
   One-line, validator-only change; PR text: "every attention-DP launch with tp_size > 1 fails ... even though attention TP
   is 1"; verified only by "launching a DEP prefill/decode deployment" (no perf numbers). [FH `git show b40c565be9`,
   `gh pr view 50520`]. GLM-5.2 campaign hit the same bug and used the same one-line overlay on both legs [2H KB
   `pdx-prefill-complete-policy`, sub-item "Validation bug"].
2. **A second blocker exists for DSv4.1 after the validator fix**: the KV manager raises
   `ValueError("prefill_complete currently supports full-attention and DSA KV pools only")` if any registered PD state type
   is not `StateType.DSA` [FH SG 6be0d75ae `disaggregation/common/conn.py`:450-458; identical on origin/main :479-487].
   The DeepSeek-V4 pool always registers `StateType.SWA` (plus `SWA_RING` under unified_kv, `DSV4_REQUEST_STATE`, and
   `DSA_TAIL` when compressed) [FH SG 6be0d75ae `mem_cache/static_kv_storage.py`:1017-1055 - the branch is taken for
   `isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)`; `DeepSeekV4TokenToKVPool.get_state_buf_infos` exists at
   `mem_cache/deepseek_v4_memory_pool.py`:1671]. So DSv4.1 with `prefill_complete` is expected to fail at KV-manager init
   on both legs even with the #50520 patch [inference from FH code; not run - a 1-node startup with the validator overlay
   would confirm in minutes]. Upstream docs list "non-DSA auxiliary state pools" as unsupported [FH origin/main
   `docs/docs/advanced_features/pd_disaggregation.mdx`:68-71]; PR #40703 text says the same [FH].
3. No upstream PR / issue touches the SWA / DSv4 restriction: `gh search prs|issues` for "prefill_complete SWA",
   "prefill_complete DeepSeek-V4", "full-attention and DSA KV pools only", "decode allocation sliding window" all empty [FH].
   Lifting it means engineering the deferred path for SWA / SWA_RING / DSV4_REQUEST_STATE / DSA_TAIL payloads (whole-request
   state send at completion), not a flag [inference].
4. vLLM PD (the llying reference) does **not** allocate D KV early: with the Mooncake connector the vllm-router runs prefill
   first (max_tokens=1), awaits its response, then sends the request to decode; D allocates blocks only when its scheduler
   admits that request, then pulls KV from P. P keeps the blocks after prefill until D pulls (lease). This is
   prefill_complete-like semantics by construction (section 4) [FH source; version caveat below].

## 1. Upstream history of `_validate_prefill_complete` (6be0d75ae..origin/main, 1467 commits)

`git log -L` over the function [FH]:

| commit | date | PR | change |
|---|---|---|---|
| b40c565be9 | 2026-11-15 | #50520 merged | read `cfg.attn_dp_size` (fixes our DPA rejection) |
| de631c3be6 | 2026-11-28 | #45337 merged | prefill PP allowed (decode PP still rejected); attention-TP check becomes `tp_size == attn_dp_size * attn_cp_size`; `Success` sent from the transfer worker (TTFT -1..2 prefill forwards); optimistic prefill kept under PP only for prefill_complete |

origin/main validator (pd_disaggregation_hook.py:217-266) still requires: Mooncake, attn CP = DCP = 1, decode PP = 1,
no decoupled spec, no role switch, no encoder disagg, no HiSparse, decode host-receive threshold must stay 1.0 (= host receive off), no decode radix / decode HiCache, prefill HiCache only L2 `write_back` without storage backend, no
`SGLANG_DISAGG_STAGING_BUFFER`, no `SGLANG_RUST_SERVER` [FH]. Note: on 6be0d75ae `disaggregation_decode_host_receive_threshold` defaults to 1.0 and 1 means host receive disabled
[FH `arg_groups/fields/disagg.py`:170-173]; the KB table's "must stay 0.0" reflects the older v0.5.21 semantics [2H]. Default is fine.

Our P2D2 vs the 6be0d75ae + #50520 validator: Mooncake yes; PP/CP/DCP = 1 yes; TP2 == attn_dp 2 yes; DSpark is not
"decoupled spec" [inference: decoupled_spec_role default "null"; check server-info]; P HiCache must change
write_through -> write_back (forced co-variable); D has no HiCache. The KV-pool state-type check (item 0.2) is the
remaining hard stop.

Runtime paths that matter for us (6be0d75ae) [FH]:
- `pd_disaggregation_hook.py`:50-56 resolves prefill `optimistic_prefill_attempts` 0 -> 1 under prefill_complete;
  `serving_hook.py`:520-559 zeroes optimistic prefill for PP>1 or HiCache other than L2 write_back/write_through and then
  raises "prefill_complete requires optimistic prefill" - L2 write_back passes.
- `disaggregation/prefill.py`:578-587 `can_prefill_before_bootstrap`: excludes a request when the cache is write-through
  and `swa_branching_seqlen > cache_protected_len` (SWA clause; with write_back not applicable [inference]).
- Decode peer check `common/conn.py`:2700-2703: peer attn TP/CP/PP must be 1 (attn TP = 1 under TP2 DPA2) [FH].

## 2. Open upstream PRs in the same area (none merged into our image)

| PR | state | what | measured |
|---|---|---|---|
| #48205 | open (depends on #45337) | `just_in_time` policy: deferred reservation but handshake started mid-prefill so D destination arrives ~when P finishes | GLM-5.2 NVFP4 random weights, GB300, 8 GPUs, Mooncake/NVLink, MTP simulated, 37-40k-token prompts, OSL 128, 0.25/0.5/0.8 req/s, 2 runs/arm: TTFT matches `early` within noise for PP4 prefill; DEP4 prefill saves 0.24-0.36 s vs prefill_complete. D KV held before KV arrives at 0.8 req/s: early 79-81k (PP4) / 145k (DEP4) tokens vs prefill_complete 21.5k / 9k vs just_in_time 23.7k / 6.3k. ITL / throughput unchanged at those low rates [FH PR body] |
| #53880 | open, no GPU run | prefill_complete with decode DCP (fan-in per room); drops attn TP1 / DCP rejection | none [FH] |
| #52871 | open | prefill_complete for NIXL | none [FH] |
| #51394, #52056, #47100, #48811, #40731 | open | lifecycle / room / abort fixes around deferred and early allocation | - |

Merged hardening after 6be0d75ae relevant to deferred allocation [FH titles]: #52654 (keep drained Success when abort lands
late), #52976/#53037 (status lock atomicity), #51882 (parked optimistic prefill yields KV when a bootstrapped request is
blocked on KV - explicitly "does not apply under prefill_complete, where nothing parks" per its body), #51892.
#43442 / #43719 (Oct) are already in 6be0d75ae [inference from dates; not grep-verified].

Roadmap #43699 [FH]: prefill_complete listed done (#40703); open item "pre-allocate decode destination slots in CPU memory
by default for long-context decode, HBM allocated at admission" - no in-tree backend sets `supports_host_destination` yet.

## 3. Measured results others got

| who | model / shape | conditions | result | ev |
|---|---|---|---|---|
| upstream #40703 author | GLM-5.2-NVFP4, MTP3, 2P1D TP4/DP4/EP4 (DPA on), 12 Rubin GPUs, FP8 KV, Mooncake | D KV deliberately capped at 163,840 tok/rank; 64x131k + 192x4k ISL, OSL 256, C64; ABBA 2 runs/arm; numbers predate final rebases | output tok/s +26.81 %, TTFT p95 -48.9 %, TPOT +2.1 %, ITL p99 +92.8 % (worse). Qwen3-8B ~1 % (noise) | [FH PR body] |
| upstream #45337 | GLM-5.2, PP4 prefill, 0.8 req/s | `Success` from transfer worker | TTFT gap vs early 0.82-0.87 s -> 0.12-0.15 s; D reserved KV 21.5k vs 80k (early) | [FH PR body] |
| us (GLM-5.2 campaign, MI355X, v0.5.21-era) | 1P1D P4D4 same node, TP4/DPA4, EAGLE 5/1/6, C48 | P HiCache write_back forced (control also write_back); validator overlay | fresh -5.6 %, warm +4.4 % vs early (1 replicate each; sign flip); D token usage mean 0.47 -> 0.33, D running flat 3.9/3.5; C64 run 10,480 (-42.5 %, unattributed, first smoke hung 300 s) | [2H KB pdx-prefill-complete-policy] |
| teammate (GLM-5.2, other MI355X cluster) | 2P1D, write_back + shortest-prefill-first, C192 | first run after restart | -4.0 % (32,339 vs 33,698); D waiting-for-transfer 7.61 -> 2.23/rank; D running 9.5 -> 10.75 (+13 %); D KV>90 % time 61.9 -> 10.0 %; D alloc wait 2.46 -> 0.12 s; per-request transfer (6.7 GB) 2.62 -> 4.69 s; TTFT 18.0 -> 17.2 s; later est. ~+1 % warm (model, cold cause re-attributed to P launched without MTP args) | [2H KB] |
| teammate 3P1D | GLM-5.2 `--dp-size 8` | - | same validator rejection | [2H KB] |

No DSv4 / SWA-model result exists anywhere we searched [FH searches above; KB search returned only GLM-5.2 items].

## 4. vLLM PD: D KV allocation is after prefill (Mooncake connector)

Sources: vLLM `source/vllm` @7a62ca0 (2026-11-19) and vllm-router `source/vllm-router` @3920aad (0.1.17) under
`yihou/dsv41_vllm_pd_20261119/source/`. Our PD render `configs/renders/e7-pd-mooncake-1p1d-dp2.txt` uses
`MooncakeConnector` (P kv_producer / D kv_consumer, rdma) and `vllm-router --vllm-pd-disaggregation --kv-connector mooncake`
with `ROUTER_VERSION=0.1.14` [FH].

- Router [FH `src/routers/http/vllm_pd_router.rs`]: `try_build_concurrent_requests` returns `concurrent = false` for
  `KvConnector::Mooncake` (:2888-2897), so Mooncake takes `process_vllm_two_stage_request` (:2200): "Stage 1: Prepare
  prefill request with max_tokens=1 and kv_transfer_params" (:2317), awaits and parses the prefill response (:2427), then
  "Stage 2 - Decode" (:2495-2531) with `do_remote_prefill: true, transfer_id, remote_bootstrap_addr` (:723-735).
  Concurrent dispatch exists only for NIXL push mode and MoRI-IO WRITE (:59-66, :2888-2892).
- D scheduler [FH `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`]:
  `get_num_new_matched_tokens` returns (remote prompt token count, async=True) for `do_remote_prefill` (:1178-1217);
  `update_state_after_alloc` records the allocated block ids to pull (:1219-1262). So blocks are allocated when the D
  scheduler admits the request, which is after the router got P's response, i.e. after P finished; while D is short of
  blocks the request waits unallocated in D's waiting queue [inference from the vLLM v1 scheduler contract; scheduler not
  re-read here].
- P side keeps the finished request's blocks until D pulls, with lease heartbeats (`kv_lease_duration`, :1158-1170,
  :1290-1305) [FH].
- Caveat: source is router 0.1.17; llying ran 0.1.14 - the Mooncake sequential path is assumed unchanged [inference].
  vLLM NIXL in READ (pull) mode is likewise sequential (decode params come from the prefill response, :696, :722) [FH comment].

Implication [inference]: under the AgentX 300k-700k prompts, vLLM's D never holds KV for requests still queued/computing
on P; our SGLang `early` D does (141-174 transfer-queue reqs/rank, token usage 1.00 with 1-6 running). This is a structural
difference in the parity gap, not a tunable we currently have on 6be0d75ae for DSv4.1.

## 5. Pitfalls collected

- Flag on BOTH legs; a one-leg setting starts fine and fails every request with "policy mismatch" [2H KB; FH conn.py:2692-2698].
- Forces P HiCache write_back (separate variable; needs its own `early + write_back` control) [FH validator; 2H KB].
- KV residency moves to P (parked finished requests hold P device KV); P metadata buffers = max_running x 2 cap
  bootstrap-admitted + parked + in-transfer per P DP rank [2H KB]. On P2D2 the P pool is 35.96M/rank (q9) - with
  300k-700k prompts a handful of parked requests would hold a large share [inference].
- Whole-request KV in one transfer after compute; TTFT absorbs it (teammate 2.6 -> 4.7 s) [2H]; #45337 / #48205 reduce
  the handshake part, not the transfer [FH PR bodies].
- Timeouts change meaning: WAITING_TIMEOUT (decode) covers prefill queue + compute; BOOTSTRAP_TIMEOUT (prefill) starts at
  prefill completion; defaults 300 s are too short for minutes-long agentic prefill queues [2H KB; FH docs :64-68].
- ITL p99 worse upstream (+92.8 %) [FH].
- DSv4: state-type check (item 0.2); also untested with DSpark spec state transfer under the deferred path [inference].

## 6. Options, ranked by what the evidence supports [inference]

1. On 6be0d75ae: prefill_complete for DSv4.1 needs #50520 (trivial) AND SWA/DSV4 state support in the deferred path
   (non-trivial, no upstream work found). Cheapest proof step: start one P and one D with the validator overlay and
   prefill_complete, read the KV-manager ValueError (or not). No throughput run until that passes.
2. Router-level sequencing (vLLM-style): send to D only after P finished (two-stage), keeping `early` inside SGLang. Not
   evaluated; whether sglang-router has such a mode was not checked here.
3. Bound D's early reservations directly (e.g. a cap on transfer-queue KV / prealloc requests per D rank); the KB
   "runshare" cap on GLM was -3.8 / -2.2 / -0.3 % [2H], but that was a different regime (D not saturated by not-yet-
   computed requests).

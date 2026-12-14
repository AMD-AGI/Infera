# Late decode allocation: --disaggregation-decode-allocation-policy prefill_complete (rejected)

## Purpose

What this node is: SGLang's opt-in "late" decode KV allocation policy (upstream sglang PR #40703,
`--disaggregation-decode-allocation-policy prefill_complete`). Under the default policy `early`, the decode leg reserves
a request's destination KV as soon as the request is handshaked, so that KV stays pinned on decode through the prefill
queue wait, the prefill compute and the KV transfer. Under `prefill_complete`, decode only sends a BOOTSTRAP message and
reserves nothing until the prefill has finished computing the request; the prefill parks the finished request (still
holding its device KV) until decode allocates, then sends the whole KV in one transfer.

Bottleneck it targets: decode KV capacity eaten by requests that are not decoding yet (prealloc / waiting-for-transfer
requests on decode), i.e. a decode leg that is KV-capacity bound while its running batch is small. It does nothing for a
prefill-compute-bound or transfer-bound stack, and it moves KV residency to the prefill side.

Transferability: **[agnostic SGLang PD]** (any model served with SGLang PD + Mooncake). The constraints are SGLang
version-specific (validator rules, supported KV pool types, PP / DCP exclusions); the trade-off (released decode KV vs
losing the chunked-prefill / KV-transfer overlap) is model-agnostic.

Takeaway for a new model: before writing a custom decode-admission patch, check whether the engine already has a policy
like this one, then read its validator. On GLM-5.2 the policy (a) had to be set on both legs, (b) forced a second
variable (prefill HiCache `write_back`), (c) was rejected at startup for our TP4 + attention-DP4 shape by a validation bug
(one-line fix), and (d) once running, gave no consistent gain: same-node A/B vs `early` flipped sign between a fresh and a
warm run (-5.6 % / +4.4 %, one replicate each), both arms sat >10 % below the reference stack, and the C64 run scored
10,480. A teammate on a 2P1D stack measured the designed effect (decode waiting-for-transfer requests 7.6 -> 2.2 per
rank, running +13 %) but -4.0 % throughput in a single first-after-restart run (server TTFT 17.2 vs 18.0 s). The
teammate attributes the loss partly to the whole-request transfer (2.6 -> 4.7 s) and partly to a cold decode, and
estimates ~+1 % vs early C192 after correcting for the cold start (second-hand, not isolated). Only consider it when decode KV is the hard cap and KV transfer is much faster than prefill compute; the
upstream +26.8 % claim was measured with decode KV deliberately capped on a mixed 131K/4K workload.

## Tree position

- Parent handoff: `decode-admission-policy` - Decode admission / allocation policy (runshare cap, prefill_complete) -
  rejected.
- Ancestors: `decode` - Decode leg; `root` - PD-disaggregated AgentX throughput tuning knowledge tree.
- Child handoffs: none (leaf handoff).
- Sub-items covered inline: none in the tree; this README covers the node's facets as sections (semantics, requirements,
  validation bug, memory, timeouts, observability, upstream claim, teammate result).
- Cross-links (edges from tree.final.json):
  - `requires -> hicache-write-policy` (the validator only accepts prefill HiCache L2 `write_back` without a storage
    backend; a `write_through` recipe must change a second variable).
  - `related -> transfer-timeouts` (the policy changes what `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` /
    `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` measure; see "Timeouts" below).
- Sibling under the same parent (not an edge): the runshare decode in-flight KV cap (custom admission patch), also rejected.

## How to run

Knobs (`items/command` shows them with placeholders). The "must" entries below are validator / correctness facts of
the v0.5.21-era build; re-read the validator on your build rather than trusting this table:

| knob | leg | value | note |
|---|---|---|---|
| `--disaggregation-decode-allocation-policy prefill_complete` | **both** prefill and decode | default `early` | a leg mismatch starts fine, then every request fails with `policy mismatch` |
| `--hicache-write-policy write_back` | prefill | forced | validator rejects any prefill HiCache other than L2 `write_back` with no storage backend |
| `optimistic_prefill_attempts` | prefill | set to 1 by SGLang itself | do not set; confirm in server-info |
| `--disaggregation-decode-host-receive-threshold` | decode | must stay `0.0` (default) | validator rejects > 0 |
| decode radix cache / decode HiCache | decode | must stay off | validator |
| `SGLANG_DISAGG_STAGING_BUFFER`, `SGLANG_RUST_SERVER` | env | must be unset | validator |
| transfer backend | both | Mooncake only | validator |
| parallelism | both | attention TP 1 per rank (attention DP allowed); no PP > 1, no attention CP / DCP | validator + runtime peer check |
| KV pool state types | both | full attention or DSA only | `common/conn.py:375-379`; compressed index-K (DSA_TAIL), SWA / mamba pools are rejected |
| `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` (decode), `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` (prefill) | env | default 300 s each; we used 1800 | meaning changes under this policy, see below |
| validation fix (v0.5.21-era images) | both | runtime file overlay of `srt/arg_groups/pd_disaggregation_hook.py` | only if you use TP > 1 with attention DP; `items/code/` |

Suggested procedure (a guide, not a checklist to polish; steps that do not apply to your stack can be skipped):
0. Analysis first (cheap, no GPU): on the current `early` stack decide whether decode KV held by not-yet-decoding
   requests is what caps the running batch, and estimate the whole-KV transfer cost the policy adds to TTFT (see
   "Open directions"). If decode KV is not binding, the experiment is likely unnecessary; spend the GPU hours elsewhere.
1. Check the engine version has the policy (sglang PR #40703, merged 2026-10-03; it is NOT in the `v0.5.21` tag, it was
   in our `0.5.21.dev20261008+g11b1fb21de` build) and grep the validator `_validate_prefill_complete` in
   `srt/arg_groups/pd_disaggregation_hook.py` against your shape: backend, attention TP, PP / CP / DCP, KV pool types,
   prefill HiCache policy. Write down every forced co-change.
2. Record the effective defaults your harness does not pass (we found none of `allocation_policy`,
   `host_receive_threshold`, `num_reserved_decode_tokens` in our harness, so every earlier run was `early`, 0.0, 512).
3. Build the control first: the reference stack with the forced co-changes only (here `early` + prefill `write_back`
   + same HiCache size + same decode mem fraction), same node.
4. Treatment = control + the policy flag on both legs (+ the validation overlay if needed). Dryrun both and token-diff:
   ideally the only difference is the policy flag (and the overlay mount) on each leg.
5. Bring up, then verify in the live server-info of **both** legs: `disaggregation_decode_allocation_policy=prefill_complete`,
   prefill `optimistic_prefill_attempts=1`, `hicache_write_policy=write_back` (a one-leg setting fails every request,
   so this check matters). Smoke test.
6. Run fresh (A1) and warm (A2) benches per arm; plan for more than one replicate per arm if the expected effect is
   within a few percent (our single replicates flipped sign).
7. Read, next to the score: decode `#prealloc-req`, `#transfer-req`, `pre-allocated usage`, `token usage`,
   `#running-req`; prefill `#inflight-req`, `#optimistic-req`, `#queue-req`; TTFT and the KV-transfer time per request.

Decision rule: keep only if the score gain is outside the replicate noise band on both fresh and warm runs AND the decode
running batch actually grows (freed decode KV converted into running requests) without the TTFT increase from the
serialized whole-KV transfer eating it. If decode token usage was not near its cap under `early`, expect no gain.

## Result

Score = AgentX closed-loop total tok/s per GPU over all P+D GPUs (`request_metrics.throughput.per_gpu.total_tput_tps`),
3600 s, simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`, correctness waived). Same-node 1P1D P4D4 (prefill GPU0-3,
decode GPU4-7, TP4 / attention-DP4 each), EAGLE 5/1/6, prefill mem 0.88, decode max_running 96. Run labels: pc48b =
prefill_complete at C48, pc48e = its `early` control, pc64 = pc48b config at C64, q1 = the then-best same-node reference.
A1 = fresh stack, first bench; A2 = second bench on the warm stack (the scored one in that campaign).

| run | policy | prefill HiCache | decode mem | node | conc | tok/s/chip | reference | delta | TTFT mean / p95 s | TPOT ms | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pc48 | prefill_complete | 370 GB write_back | 0.96 | node-A | 48 | died at prefill startup (`ValueError`, validation bug) | - | - | - | - | 2026-10-13 | void | experiment |
| pc48b A1 (fresh) | prefill_complete | 370 GB write_back | 0.96 | node-A | 48 | 18,225 | pc48e A1 19,313 | -5.6 % | 17.42 / 68.59 | 15.3 | 2026-10-13 | neutral | experiment |
| pc48b A2 (warm) | prefill_complete | 370 GB write_back | 0.96 | node-A | 48 | 20,002 | pc48e A2 19,158 | +4.4 % | 16.57 / 52.70 | 12.2 | 2026-10-13 | neutral | experiment |
| pc48e A1 (control) | early | 370 GB write_back | 0.96 | node-A | 48 | 19,313 | - | - | 15.18 / 52.97 | 14.9 | 2026-10-13 | info | experiment |
| pc48e A2 (control) | early | 370 GB write_back | 0.96 | node-A | 48 | 19,158 | - | - | 17.79 / 60.45 | 12.2 | 2026-10-13 | info | experiment |
| pc48b A2 vs q1 | prefill_complete | (4 variables differ) | | | 48 | 20,002 | q1 A3 22,306 | -10.3 % | | | 2026-10-13 | rejected | experiment |
| pc48e A2 vs q1 | early | (3 variables differ) | | | 48 | 19,158 | q1 A3 22,306 | -14.1 % | | | 2026-10-13 | info | experiment |
| q1 A3 (reference) | early | 450 GB write_through | 0.95 | node-B | 48 | 22,306 | - | - | 11.97 / 38.19 | 12.1 | 2026-10-12 | info | experiment |
| pc64 A1 (fresh) | prefill_complete | 370 GB write_back | 0.96 | node-C | 64 | 10,480 | pc48b A1 C48 18,225 | -42.5 % | 82.77 / 262.94 | 13.9 | 2026-10-14 | rejected | experiment |
| teammate a1-pcwb | prefill_complete + write_back + shortest-prefill-first | write_back | - | other cluster, 2P1D | 192 | 32,339 tok/s/GPU | early SPF C192 33,698 | -4.0 % | server TTFT 17.2 (vs 18.0) | - | 2026-10-20 | rejected | second-hand |
| teammate, cold-start corrected | same | | | | 192 | ~34,100 (model estimate) | early SPF C192 / C176 | ~+1 % / ~-4 % | | | 2026-10-20 | rejected | second-hand + inference |

Extra numbers from pc48 (results.csv): qps pc48b A1/A2 1.040 / 1.112, pc48e 1.107 / 1.097, q1 1.220; mean ISL
pc48b 139,272 / 142,959, pc48e 138,615 / 138,769, q1 145,303; GPU / CPU prefix-cache hit pc48b A2 0.811 / 0.101,
pc48e A2 0.796 / 0.107; ok / error requests pc48b A2 4027 / 3, pc48e A2 3980 / 2. pc64 A1: qps 0.664, GPU / CPU hit
0.493 / 0.341, 2409 ok / 2 err; its first smoke request hung 300 s (`Decode handshake failed ... Aborted by AbortReq`),
a manual retry passed in 1 s, cause not established; the A2 run was aborted when the path was abandoned (2026-10-14).

Noise band and replicates: one replicate per arm. The A1/A2 signs disagree. Earlier same-recipe replicates on another
node: warm-protocol spread +-1 %, fresh (A1) spread 19,335-20,371 (about 5 %). pc48b improved A1 -> A2 by +9.7 %, pc48e
changed -0.8 % (not explained). So +-4-6 % is inside what single fresh runs can move; the policy effect is not measured in
either direction. The -10..-14 % vs q1 is not attributed: write_back (forced), HiCache 370 vs 450 GB, decode mem 0.96 vs
0.95, node, and run position (q1 A3 was the 3rd run on its stack) all changed together.

Scheduler-log means over the bench windows (A1 / A2, all 4 DP ranks pooled; maxima in parentheses):

| field | pc48b prefill_complete | pc48e early |
|---|---|---|
| decode `#prealloc-req` | 2.53 / 2.58 (22 / 20) | 0 / 0 |
| decode `#transfer-req` | 1.56 / 1.67 (13 / 15) | 3.81 / 4.06 (20 / 23) |
| decode `pre-allocated usage` | 0.085 / 0.093 (0.83 / 0.69) | 0.218 / 0.232 (0.84 / 0.92) |
| decode `token usage` | 0.333 / 0.321 (0.91 / 0.89) | 0.474 / 0.457 (0.99 / 0.97) |
| decode `#running-req` | 3.89 / 3.51 (16 / 19) | 4.03 / 3.53 (19 / 16) |
| decode `#retracted-req` | 0 | 0 |
| prefill `#queue-req` | 3.10 / 3.41 (20 / 19) | 3.12 / 3.41 (18 / 23) |
| prefill `#inflight-req` | 1.46 / 1.63 (15 / 16) | 1.35 / 1.25 (15 / 12) |
| prefill `#optimistic-req` | 1.22 / 1.24 (9 / 8) | 0 / 0 |
| prefill `#bootstrap-req` | 0 / 0 | 0.07 / 0.11 (7 / 11) |
| prefill `token usage` | 0.145 / 0.155 (1 / 1) | 0.139 / 0.142 (1 / 1) |

Reading: the policy did what it is designed to do on decode (lower decode KV occupancy, fewer transfer-queue requests),
but decode `#running-req` did not rise at C48: decode KV was not the binding resource there. Whether that headroom turns
into throughput at higher concurrency was not measured on our stack (pc64 collapsed instead, cause not attributed).

Teammate detail (second-hand, 2P1D write_back + shortest-prefill-first stack, C192, first run after a full restart):

| metric | early SPF C176 | early SPF C192 | prefill_complete C192 |
|---|---|---|---|
| tok/s/GPU | 35,377 | 33,698 | 32,339 |
| decode per rank running / KV / time KV>90 % / waiting-for-transfer | 9.79 / 0.74 / 27.5 % / 5.21 | 9.50 / 0.81 / 61.9 % / 7.61 | 10.75 / 0.63 / 10.0 % / 2.23 |
| decode KV-allocation wait | 0.21 s | 2.46 s | 0.12 s |
| KV transfer per request (about 6.7 GB) | 2.26 s | 2.62 s | 4.69 s |
| server TTFT mean | 10.7 s | 18.0 s | 17.2 s |
| decode step @8 / @12 / @14 running (ms) | 38.7 / 66.4 / 69.1 | 39.3 / 66.0 / 69.3 | 48.0 / 73.9 / 76.7 |

The teammate attributes part of the deficit to a cold decode after the restart (decode step 11-22 % slower at equal load;
their fitted step-time model gives actual/model 1.123 for this run) and estimates ~34,100 tok/s/GPU when warm, about +1 %
vs early C192 and about -4 % vs early C176 [second-hand model estimate, not a measurement].
The teammate later traced this "cold decode" slowdown (second-hand, profile + code read, 2026-10-21) to their prefill
being launched without the EAGLE/MTP args: no draft-layer KV / DSA index-K was transferred, so the decode draft layer read
uninitialized KV (zeros on a fresh process made the draft indexer top-k scatter 15-170x slower per call; later residue
made it fast but wrong). Giving the prefill the same speculative args removed the cold/warm gap in their next run. So the
~34,100 correction rests on a cold factor whose cause was later re-attributed; prefill_complete was not re-run on the
fixed stack. Whether our own pc48/pc64 prefill carried the MTP args was not checked for this node.

Upstream claim (official source, PR #40703 description; author says the numbers predate the final rebases):
GLM-5.2-NVFP4, MTP3, 2P1D TP4/DP4/EP4 on 12 Rubin GPUs, FP8 KV, Mooncake, decode KV deliberately capped at 163,840
tokens/rank, 64 x 131K + 192 x 4K inputs, OSL 256, C64: output tok/s +26.8 %, TTFT p95 -48.9 %, mean TPOT +2.1 %, ITL p99
+92.8 % (worse). Qwen3-8B about 1 % (noise). Upstream docs: "not a general throughput improvement; compare both policies
for your workload".

## Mechanism (evidenced)

Code read of the v0.5.21-era image (`srt/disaggregation/{prefill.py,decode.py,common/conn.py,mooncake/conn.py}`), with
an adversarial verify pass:

- `early`: decode `init` sets WaitingForInput at once; `pop_preallocated` reserves decode KV and sends destination
  indices; the request moves to the transfer queue. KV is sent chunk by chunk while chunked prefill proceeds, so only the
  last chunk's transfer is on the critical path.
- `prefill_complete` lifecycle:
  1. Decode `init` sends a `BOOTSTRAP` ZMQ message (room, decode ip, rank_port) to each prefill bootstrap target; the
     request waits in the decode prealloc queue with `waiting_for_input=False`: no KV, no req_to_token slot, no metadata
     buffer.
  2. Prefill admits Bootstrapping requests on the optimistic path regardless of the optimistic-attempt cap (still gated on
     not retracted, the SWA / write-through clause and a free metadata buffer), and computes all chunks without yielding.
  3. On the last chunk `mark_prefill_complete` sends exactly one WaitingForInput status (or via `register()` if decode's
     BOOTSTRAP arrives later), then parks the request in `disagg_prefill_inflight_queue` **holding its device KV**.
  4. Decode now allocates (same admission formula as early), sends metadata; prefill sends the **whole KV in one
     `send_kv_chunk(last_chunk=True)`** - no overlap with chunked prefill.
  5. Rebootstrap recompute is submitted at `_init_receiver` (before allocation) instead of after `send_metadata`.
- Correction caught by the verify pass: the "hold Transferring until worker cleanup removes the staging entry" in
  `mooncake/conn.py` `poll` belongs to `MooncakeKVSender`, i.e. the **prefill** side. It delays prefill seeing Success,
  hence `release_kv_cache` and the metadata-buffer release: prefill KV is held a little longer still (magnitude not
  measured).
- Memory: decode `num_tokens_pre_allocated` counts only the transfer queue; admission formula unchanged
  (`max(alloc + reserved, prefill_len + min(max_new, CLIP) - retractable)`); decode metadata buffers =
  `req_to_token_pool.size x 2`. Prefill metadata buffers = `max_running_requests x 2` (128 at prefill max_running 64) -
  the hard cap on bootstrap-admitted + parked + in-transfer requests per prefill DP rank; when exhausted
  `pop_bootstrapped` stops admitting. Under `write_back` the finished KV is checkpointed into the radix tree at unpark.
  Host HiCache size is not referenced by the policy code.
- Net effect (inference consistent with both measurements, not a separate experiment): late allocation trades decode KV
  held during prefill queue + compute for prefill KV held after compute plus a serialized whole-KV transfer. It helps
  only when decode KV is the hard cap; it can hurt when prefill KV (prefix reuse) is scarce or transfer is slow relative
  to compute.

## Sub-items

### Validation bug: TP > 1 with attention DP rejected (fixed locally, upstream PR open)
- Symptom (pc48): prefill exits at startup with `ValueError: --disaggregation-decode-allocation-policy prefill_complete
  does not yet support attention tensor parallelism greater than one`. The decode leg runs the same validation.
- Cause (code read + run): `handle_deprecated_dp_attention` runs earlier in the argument-resolution pipeline and rewrites
  `--dp-size 4 --enable-dp-attention` into `attn_dp_size=4, dp_size=1, enable_dp_attention=False`;
  `_validate_prefill_complete` then computes `attn_dp_size = cfg.dp_size if cfg.enable_dp_attention else 1` = 1 != tp 4.
  Attention TP is actually 1. Same failure seen by a teammate on a 3P1D stack with `--dp-size 8` (attn_dp_size 8).
- Fix: one line, use `cfg.attn_dp_size` when > 1 (`items/code/0001-pcomplete-attndp-validation.patch`), applied as a
  read-only file overlay on **both** legs without an image rebuild. Result pc48b: validation passed, both legs report the
  policy in server-info.
- Our pre-run research had marked this check "passes, 4 == 4 [inferred]"; it was wrong because it read the expression
  without the earlier rewrite. The run found it.
- The new spelling `--attn-dp-size 4` is expected to fail the same way [inferred from code, not run].
- Upstream: same line still on sglang main at `536d0653` (2026-10-14). Covered by an external open PR #45337 (as of
  2026-10-27); our startup failure/success evidence was posted there; no separate PR filed.

### Requirements and forced co-changes
Both legs; prefill HiCache L2 `write_back` with no storage backend (validator lines 231-238 in our image); Mooncake;
host-receive threshold 0.0; no decode radix cache / HiCache; staging buffer and Rust server off; decoupled speculation
rejected but EAGLE/MTP allowed; full-attention / DSA pools only. Later SGLang overlays (v0.5.22 + DCP) reject the policy
with PP > 1 on prefill or DCP on decode (teammate code read of `pd_disaggregation_hook.py` and `common/conn.py`, and the
PP roadmap issue #43885) - so it cannot be combined with the PP4 prefill / DCP4 decode shapes used later.
GLM-5.2's pool was `[DSA]` only (no `index_kpool*` keys in its config.json; inferred from config + code, a startup log would
confirm).

### Timeouts under prefill_complete
- `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` (decode, default 300 s) covers phase 1 (BOOTSTRAP sent -> prefill complete,
  i.e. prefill queueing + compute; expiry `Timed out waiting for prefill completion`) and phase 2 (readiness ->
  allocation + transfer; `timed out after Xs in KVPoll.WaitingForInput`).
- `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` (prefill, default 300 s) is measured from `_prefill_complete_time`; decode
  must allocate and send metadata within it (`timed out ... in KVPoll.Bootstrapping`).
- WAITING + BOOTSTRAP = TTL of the prefill DeferredBootstrap table. `SGLANG_DISAGGREGATION_ZMQ_SEND_TIMEOUT` defaults to
  1 s under the deferred path (early uses a hard-coded 30 s).
- Our harness set both timeouts from one variable (1800 s). With minutes of prefill queueing on long-context agentic
  traffic, 300 s defaults are too short under this policy.

### Observability (how to tell it is active)
- Startup / server-info: `disaggregation_decode_allocation_policy=prefill_complete` on both legs; prefill
  `optimistic_prefill_attempts=1`.
- Decode log: `#prealloc-req` > 0 (now includes requests still in prefill), `#transfer-req` and `pre-allocated usage`
  cover only post-prefill requests. Prefill log: `#optimistic-req` > 0, `#inflight-req` includes parked requests,
  `#bootstrap-req` ~ 0.
- Must not appear: `exhausted optimistic prefill attempts falling back to bootstrap queue`.
- Failure strings: `policy mismatch`, `requires peer attention TP1/CP1/PP1`, `Timed out waiting for prefill completion`,
  `timed out ... in KVPoll.Bootstrapping|WaitingForInput`, `Duplicate decode bootstrap room`,
  `Duplicate or cancelled bootstrap room`. None of `policy mismatch` appeared in pc48b / pc48e.

## Environment

See `items/env/environment.md`. Same-node runs on one 8-GPU MI355X `<tuning-node>` per round (node-A for pc48*, node-B
for q1, node-C for pc64), prefill GPU0-3 and decode GPU4-7, KV via Mooncake on the same node (which Mooncake transport carried it was not re-examined for these
runs). `${IMAGE}` = SGLang
v0.5.21-based ROCm image + local patches; sglang `0.5.21.dev20261008+g11b1fb21de` (contains PR #40703; lacks #43442,
#43407, #43719). Model GLM-5.2-MXFP4 (`${MODEL_DIR}`). Teammate result: a 2P1D stack on a different MI355X cluster,
same v0.5.21 base [second-hand].

## Watch out

- Simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`) in every run: these are throughput numbers, not correctness.
- Single replicate per arm; the sign flips between fresh and warm runs; do not quote +4.4 % as a gain.
- The policy forces prefill `write_back`; budget the forced variable with its own control (`early` + `write_back`),
  otherwise the A/B is not attributable. Our planned run also changed HiCache 450 -> 370 GB and decode mem 0.95 -> 0.96.
- Set the flag on both legs; a one-leg setting starts fine and fails every request.
- TP > 1 + attention DP needs the validation fix on v0.5.21-era builds (both legs).
- Same both-leg mount in two role-only mount lists tripped our own harness audit (false `AUDIT FAIL`); verify
  server-info by hand.
- KV residency moves to the prefill: watch prefill KV and metadata buffers (`max_running x 2`), especially if prefix
  reuse on prefill is what keeps your hit rate up.
- Whole-request KV goes in one transfer after compute: TTFT absorbs the full transfer time (teammate: 2.6 -> 4.7 s for
  ~6.7 GB requests).
- Decode restart warm-up drift (teammate: first runs after a decode restart 9-16 % slower per step) confounds any A/B
  that restarts the stack; compare against a control with the same restart history. The teammate later traced that
  drift to prefill launched without the MTP/EAGLE args (draft-layer KV never transferred, decode draft read
  uninitialized KV) [second-hand]: give the prefill the same speculative args as the decode before any restart A/B.
- pc64's first smoke request hung 300 s; cause not established.
- Not compatible with PP > 1 prefill or DCP decode in later SGLang overlays; not tried with compressed index-K pools.
- Open: does it help at the concurrency where decode KV binds (C52-C56 on that stack, decode token usage max 0.98 at
  C52)? Never measured. Upstream #43442 / #43719 (parked optimistic prefill reclaim; not in our image) effect unknown.

## Open directions

The GLM-5.2 "rejected" verdict is a prior from one-replicate runs, not a rule. Not tried or not isolated here:
- The policy at the concurrency where decode KV binds (C52-C56 same-node; C96+ on the final stack) was never run.
- pc64's -42.5 % collapse and its 300 s hung smoke request are unattributed; the -10..-14 % vs q1 mixes 4 variables.
- The teammate's ~0 result was not re-run after their cold-decode cause (prefill without MTP args) was fixed; whether
  our pc48/pc64 prefill carried the MTP args was not checked.
- Upstream #43442 / #43719 (parked optimistic prefill reclaim) were not in our image; not tested with PP / DCP (rejected
  by later overlays) or compressed index-K pools.
Conditions that could flip the conclusion [inference from the mechanism + upstream claim]: decode KV is the hard cap
while the running batch is small (upstream capped decode KV on a 131K/4K mix); per-request KV transfer is short relative
to prefill compute (smaller KV per token, faster link); prefill device KV is not scarce (parked requests hold it).
If this lever stalls, step back to structure: `decode-kv-capacity` / `decode-mem-fraction` (raise decode KV directly),
`shape-pd-ratio-instances` (P:D, DEP decode; untested here), `context-resend-decode-radix` (decode prefix reuse),
`router-r2-decode-demand` (decode demand balance), `decode-dpa-vs-dcp`; sibling `runshare-inflight-cap` was also rejected.
Cheap analysis before a GPU run on a new model:
- Read (LSP/serena) `_validate_prefill_complete` and `handle_deprecated_dp_attention` (`srt/arg_groups/pd_disaggregation_hook.py`),
  the state-type check in `common/conn.py`, decode `pop_preallocated` / `_required_admission_tokens`, prefill
  `mark_prefill_complete` / `pop_bootstrapped`, and `MooncakeKVSender.poll` / `send_kv_chunk` in `mooncake/conn.py`.
- Search upstream (`gh search prs|issues`): PR #40703, #43442, #43719, #45337; issues #43699, #43885; the docs section
  "Decode allocation policy".
- Read on the `early` stack: decode `token usage`, `pre-allocated usage`, `#prealloc-req` / `#transfer-req` vs
  `#running-req`, time with KV > 90 %, decode KV-allocation wait, and KV transfer time per request vs TTFT.
- Unnecessary if decode token usage is far from its cap or running requests do not grow when prealloc KV drops (our C48:
  mean 0.47, running flat). Decisive only if prealloc/transfer KV is a large share at the cap AND the saved allocation
  wait exceeds the added whole-KV transfer (teammate: wait 2.46 -> 0.12 s, transfer 2.6 -> 4.7 s, net ~0).

## Sources

- pack-up v0521-prefill-complete (2026-10-14): README headline, notes sections 1-9, results.csv, patches README and
  upstream-PR candidate note, research notes pc_synth / pc_semantics / pc_upstream / pc_mounts, scheduler log stats.
- pack-up v0521-prefill-mem-hicache-policy (2026-10-14): README findings (pc64), incidents note.
- pack-up v0521-cap-c44c48 (2026-10-13): research R1 (decode admission code) and R5 (upstream PD decode memory).
- v0.5.21 conclusions document, section "What did not help"; patch inventory (2026-10-27) entry S07 and PR status.
- debug ledger (poll / working-process) entries 2026-10-13 to 2026-10-14 and 2026-10-25.
- teammate notes: 2P1D v0.5.21 result document sections 2.10-2.14; 3P1D v0.5.21 status log; DCP4 improvement README section C.
- upstream: sglang PR #40703, docs `pd_disaggregation.mdx` "Decode allocation policy", issues #43699 and #43885, PR #45337.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/0001-pcomplete-attndp-validation.patch` (unreleased historical overlay, diff or raw log).

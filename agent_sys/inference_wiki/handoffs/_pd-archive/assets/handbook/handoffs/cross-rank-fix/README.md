# Cross-rank transfer failures: dest-local rail, dest-pinned HCA, MC_IB_TIMEOUT=18

## Purpose

This node covers one reliability lever on the KV-transfer path. It is the precondition for every PD shape in which a prefill
rank sends KV to a decode rank with a *different* index ("cross-rank").

The problem. A KV-aware router picks the prefill DP rank and the decode DP rank independently. Examples: P8/D8 with DP
attention on both legs, a PP4 x TP1 prefill feeding a DPA4 decode, or a DCP4 decode where every prefill rank fans out to all
four decode ranks. When the ranks differ, Mooncake sends over RDMA from the prefill rank's NIC to a NIC on the decode node,
and that NIC has to write into a GPU that is not necessarily its own. On the rail-isolated RoCE fabric used here (8 NICs per
node, NIC k reaches only NIC k on the peer), this produced `transport retry counter exceeded` (CQE error 12), Mooncake send
failures, and client-visible request failures: 56 of 2608 profiled requests (2.147 %) at C80 / 1200 s, every one of them
cross-rank and cross-NUMA.

The root cause comes from a teammate's RCA (experiment-backed, second-hand for us). Under PCIe DMA-write back-pressure the
receiving NIC drops RoCE frames it has already accepted from the wire, and PFC does not prevent it. Mooncake's HCA choice
caused that back-pressure in two ways:
- condition A: the receiving NIC writes GPU memory on the other socket;
- condition B: several NICs write into the same decode GPU, so their combined line rate exceeds that GPU's PCIe x16 link
  (about 51 GB/s measured).

The drops cause go-back-N retransmissions and ACK timeouts. After 7 retries the QP fails with CQE12. SGLang then blacklists
the whole decode session, which turns one failure into a cascade.

The fix is three user-space Mooncake patches, no root needed:
1. destination-local rail: a WRITE goes out on the HCA that the receiver chose for the destination buffer;
2. destination-pinned HCA: one HCA per GPU when PCI distances tie;
3. configurable RC ACK timeout, set to `MC_IB_TIMEOUT=18` (about 1.07 s).

Result on the same contract: transfer failures 51 -> 0, throughput +5.6 % (single run per version). About 20 residual ACK
timeouts per 1200 s remain unexplained (open).

Transferability: **[agnostic]** for the method (how to localise transfer failures and what to fix) and for the rule "each
destination GPU is written by exactly one NIC on its own socket". **[specific]** for the ionic NIC behaviour, the flat VM
PCI topology and the Mooncake `faae8dd4` code paths.

Takeaway for a new model: if your PD shape decouples prefill and decode ranks (any P != D DP pairing, PP prefill, DCP
decode, P:D rank-count mismatch), make cross-rank transfer lossless *before* you evaluate any router policy or layout that
depends on it.
- Check: per-NUMA-class failure counts, receiver `nic_rx_loss`, sender `tx_rdma_ack_timeout`.
- Apply: run a Mooncake build that has `MC_ENABLE_DEST_LOCAL_RAIL` and `MC_IB_TIMEOUT`, set both on both legs together with
  `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, and let every rank see the shared NIC list.
- Do not hide stalls by lengthening the RC timeout.

## Tree position

- Parent handoff: `kv-transfer`, "KV transfer (Mooncake over RDMA / HIP IPC)".
- Child handoffs: none (this is a leaf).
- Sub-items covered inline: none are declared in the tree. The evidence groups are written as the subsections of
  `## Sub-items`: reproduction and NUMA correlation, single-variable mechanism matrices, root-cause chain, the three
  patches, MC_IB_TIMEOUT choice, session-blacklist cascade, residual ACK timeouts, earlier router-affinity workaround, and
  slice-retry log lines.
- Cross-links (edges in tree.final.json):
  - `enables -> prefill-pp4-tp1`: one PP4 x TP1 prefill instance sends to all DPA4 decode ranks, so its transfers are
    cross-rank by construction.
  - `enables -> decode-dpa-vs-dcp`: under DCP4 decode each prefill rank sends to all 4 decode ranks.
  - `enables -> dcp-fanout-rails`: the fan-out rail setup relies on the dest-local and pinned-HCA Mooncake build.

## How to run

`items/command` has the concrete commands. The steps below are guidance, not a gate: the minimum bar is "no transfer
failures, no in-NIC loss, throughput not worse"; polishing counters beyond that is a waste of budget. The safety and
correctness warnings (switches silently absent, timeout length, cascade counting) do matter.

0. **Analyse before spending GPU hours** (a P8D8 C80 / 1200 s contract costs a node pair for well over an hour). Run the
   cheap checks in `## Open directions` first: read the Mooncake HCA-selection path, check whether your topology already
   gives one NIC per destination GPU, and classify any existing failures by router pick class. Run the e2e A/B only when
   it can discriminate between named hypotheses (condition A vs B vs "already fine").
1. **Check the Mooncake build.** The variables only exist with the patches. Upstream Mooncake `faae8dd4` has no such
   switches, and our v0.5.22 base image did not have them either (found with a strings check).

   ```
   strings <site-packages>/mooncake/engine.so | grep -E 'MC_ENABLE_DEST_LOCAL_RAIL|MC_IB_TIMEOUT'
   ```

   If the strings are missing, rebuild Mooncake with the patches.
   - The patches are in `items/code/`, in order: dest-local-rail, ib-timeout, dest-pinned-hca. They apply on Mooncake
     `faae8dd4`.
   - Infera main carries them as `deploy/docker/patches/mooncake_cpp/rdma_dest_local_rail.diff` (dest-local rail and pinned
     HCA folded together) plus `rdma_ack_timeout.diff`, applied by `build_mooncake_sglang.sh` (Infera PR #187).
   - The upstream Mooncake PRs are #4540 and #4541, recorded as DRAFT in Infera's patch status page.
   - Use the same image ID on both legs.
2. **Set the runtime knobs on both legs (prefill and decode).**
   - `MC_ENABLE_DEST_DEVICE_AFFINITY=1`. It is required: without it, `MC_ENABLE_DEST_LOCAL_RAIL` logs a warning and is
     ignored.
   - `MC_ENABLE_DEST_LOCAL_RAIL=1`
   - `MC_IB_TIMEOUT=18`. This is the RC ACK timeout exponent: 4.096 us x 2^18, about 1.07 s. The NCCL default is the same,
     and Mooncake's hard-coded value was 14, about 67 ms.
   - Every rank registers the **shared NIC list** that covers the decode GPUs it may target. Use
     `--disaggregation-ib-device ionic_0,...,ionic_N` and `MC_TE_FILTERS` with the same list (the whitelist is ANDed with
     the device list). A per-GPU single-NIC map makes i != j unreachable on a rail-isolated fabric.
   - Keep `MC_DISABLE_HIP_TRANSPORT=1` for the cross-node RDMA path.
3. **Turn router rank affinity off.** Set `INFERA_PD_DP_RANK_AFFINITY=false` (harness: `PD_DP_RANK_AFFINITY=0`) so the
   shapes that need cross-rank pairing can run.
4. **Measure** on a fixed contract (same node pair, same image apart from the patch; C80 / 1200 s in the RCA). The list
   below is what the RCA read; pick the items that answer your question rather than collecting all of them:
   - client errors, matched to server `transfer failed` lines within 5 s;
   - `CQE error 12` and `transport retry counter exceeded` in the Mooncake logs;
   - `session ... is not alive` and session-failed counts. Count first failures and cascades separately.
   - Per-HCA hardware counters before and after the run, on both nodes:
     - sender `tx_rdma_ack_timeout` and `req_tx_retry_excd_err`;
     - receiver `nic_rx_loss`, computed as `ethtool -S` `frames_rx_unicast` minus sysfs `rx_rdma_ucast_pkts`;
     - `resp_rx_outouf_seq`, `resp_rx_dup_request`, and PFC `frames_tx_pripause`.
   - The router's P/D picks, classified as same-rank, cross-rank/same-NUMA, or cross-rank/cross-NUMA, with a failure rate
     per class.
5. **Reading the result.** The fix is doing its job when transfer failures, CQE12, retry-exhausted and session-failed
   counts are 0, receiver `nic_rx_loss` is 0, and throughput is no worse than the reference. A small number of ACK timeouts
   with no loss and no errors is the known residual (see Watch out). Raising `MC_IB_TIMEOUT` to close it is
   counter-productive (24 caused failures, 20 gave no gain).
6. **If failures persist**, the single-variable matrices (`items/command` sections C and D) are cheaper and more
   discriminating than more inference runs:
   - host-memory `ib_write_bw` with only the receiver buffer NUMA changed;
   - GPU-memory 8-pair concurrent waves for each HCA policy;
   - fan-in 4 into one GPU.
   These separate condition A from condition B.

## Result

Contract for the teammate's RCA runs:
- shape: P8D8, DP attention on both legs, C80, warmup 1 per lane, 1200 s;
- HiCache off on both legs; shared 8-HCA list; `PD_DP_RANK_AFFINITY=0`;
- SGLang 0.5.19-based image, Mooncake `faae8dd4`;
- before/after compared only on the same node pair, `<prefill-node-2> -> <decode-node>`.

"Throughput" is the benchmark's tok/s as reported for the whole P8D8 deployment, not normalised per chip. That reading is
an inference from the magnitude: about 16k per GPU over 16 GPUs.

All runs below are second-hand for us (a teammate's experiments), with experiment-class evidence. There is one run per
version and no replicate, so the noise band is unknown. +5.6 % is a single-pair difference.

| run | image / change | profiled req | client errors | transfer failures | throughput tok/s | TTFT mean / p50 s | ITL mean / p95 ms | sender ACK timeout | status |
|---|---|---|---|---|---|---|---|---|---|
| repro-02 (base) | base image, no patch | 2478 | 54 | 51 | 256,452 | 10.62 / 4.88 | 12.02 / 21.16 | - | reference |
| fix-01 (v1) | patch 1 only (dest-local rail) | 2592 | 2 (warm-up empty replies, not transfer) | 0 | 268,402 | 9.77 / 5.00 | 12.19 / 20.75 | 1245 | superseded (condition B still drops) |
| fix-02 (v3, final) | patches 1+2+3, `MC_IB_TIMEOUT=18` | 2608 | 0 | 0 | 270,759 (+5.6 %) | 10.09 / 4.79 | 12.58 / 20.21 | 20 | **kept** |
| fix-03 (v4) | v3 with `MC_IB_TIMEOUT=20` (4.3 s) | 2556 | 0 | 0 | 264,555 | 9.74 / 4.52 | 12.68 / 20.45 | 18 | rejected (no gain) |
| fix-04 (v3, second pair) | v3 on `<prefill-node-1> -> <decode-node>` | 2608 | 0 | 0 | n/a in source | - | - | - | confirms fix |
| fix-05 | v3 with `MC_IB_TIMEOUT=24` (69 s) | 1387 | run judged failed | 3 (+1 session failed) | - | - | - | - | rejected |
| fix-06 (v3, roles swapped) | `<decode-node> -> <prefill-node-1>` | 2579 | 0 | 0 | 266,477 | - | - | - | confirms fix; 21/22 gates |

Reading the table:
- v3 vs base: transfer failures 51 -> 0, throughput +5.6 %, TTFT mean -5 %.
- ITL mean is about 5 % higher (12.02 -> 12.58 ms) while ITL p95 is lower (21.16 -> 20.21 ms). The mechanism for the ITL
  change is not established.
- Gates: 21 of 22 certification gates passed for both v3 and v4. The only failure is `tx_rdma_ack_timeout` (20 and 18).
- Load balance: the 8 decode ranks took 347-348 requests each (v3).
- 64-pair byte-verify matrix: all pass, with all counters 0.

Use in our stack (first-hand for us, but "enabling" only: we have no throughput A/B of the patches on our shapes):

| where | knobs | observed | evidence |
|---|---|---|---|
| earlier baseline (C32/C40, 1P1D, before the fix) | per-GPU NIC map + router `PD_DP_RANK_AFFINITY=1` | 0 affinity-503s; avoided the problem but forbade any P != D pairing | config read |
| DCP4-decode rounds dcpx3-dcpx11 (dcpx = cross-node DCP4 decode experiment series) | rebuilt Mooncake on the v0.5.22 image; both legs register 4 NICs; `MC_ENABLE_DEST_LOCAL_RAIL=1 MC_IB_TIMEOUT=18`; affinity off | dcpx6: no transfer failures and no per-token fallback | experiment (log read) |
| PP4-prefill + DPA4-decode runs ppda* | the same Mooncake knobs on our rebuilt Mooncake (strings-checked, as in the dcpx rows); shared 4-NIC list (`ionic_0..3`) on both legs; `INFERA_PD_DP_RANK_AFFINITY=false` | ran on this transfer config | config read (dry-run audit) |
| llr* (llr = the reproduction-of-teammate-kit series that became the best stack; llr37 = best stack, 48,204 tok/s/chip mean of 3) | the teammate kit's transfer env: shared 8-NIC list on both legs + `MC_ENABLE_DEST_DEVICE_AFFINITY=1` + `MC_ENABLE_DEST_LOCAL_RAIL=1` + `MC_IB_TIMEOUT=18`; affinity off | the 37k-48k progression ran on this config. The kit image is built with the two RDMA diffs per its build recipe, but no `strings` check of its `engine.so` was recorded, so whether it honours `MC_IB_TIMEOUT` / `MC_ENABLE_DEST_LOCAL_RAIL` is unverified | config read (kit worker env) |
| Infera PR #187 extraction | two diffs rebuilt via `build_mooncake_sglang.sh`, P8D8 C80 1200 s, two node pairs | switches unset: 41 cross-rank failures reproduce; switches on: 3 runs with 0 failures "at the original fix's throughput" | second-hand (PR description and patch status page) |

## Environment

- Hardware: MI355X nodes, 8 GPUs and 8 RoCE NICs (AMD ionic driver, `ionic_0..7`) per node, two sockets / NUMA nodes.
  GPUs 0-3 and NICs `ionic_0..3` are on NUMA 0, GPUs 4-7 and `ionic_4..7` on NUMA 1. Rail-isolated fabric: `ionic_k` on one
  node reaches only `ionic_k` on the peer. The nodes are VMs with a **flat PCI topology**: GPUs and NICs hang directly under
  each socket's root, so PCIe-switch locality is hidden.
- Nodes: `<prefill-node-1>`, `<prefill-node-2>`, `<decode-node>`, all with the same topology. The RCA used
  `<prefill-node-1> -> <decode-node>` (reproduction), `<prefill-node-2> -> <decode-node>` (base / fix comparison) and
  `<decode-node> -> <prefill-node-1>` (roles swapped).
- Software for the RCA: SGLang `0.5.19.dev20260917+ga9fb1c3238`, Torch `2.9.1+rocm7.2.0`, AITER `0.1.21.dev48`, Mooncake
  `faae8dd4` (with dma-buf registration and upstream cross-host locality routing). `${IMAGE}` = SGLang v0.5.19-based ROCm
  image + local patches; the fix image only rebuilds Mooncake `engine.so` on top of it.
- Our stack: `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches, Mooncake `faae8dd4` + PR #4340 port + these
  patches.
- See `items/env/environment.md`.

## Watch out

- **Second-hand.** The RCA and its numbers are a teammate's experiments. Our own stack only shows the enabling effect (no
  failures, shapes run); we never re-ran the +5.6 % A/B. All results are one run per version.
- **`MC_ENABLE_DEST_LOCAL_RAIL` is ignored without `MC_ENABLE_DEST_DEVICE_AFFINITY=1`** (warning only). On a build without
  the patch both env vars are silently unknown. Check `engine.so` strings and the Mooncake config dump (`enable_dest_local_rail
  = true`, `ib_timeout = 18`) in the logs.
- **Patch 1 alone is not enough.** v1 removed condition A but still dropped 7.36M frames inside the NIC at C80, from
  multi-NIC fan-in (condition B). You need the pinned HCA too.
- **Do not lengthen the RC timeout.** 20 (4.3 s) did not reduce the residual timeouts (18 vs 20). 24 (69 s) caused 3
  transfer failures because one stall ran into Mooncake's 30 s sync-transfer timeout. A longer timeout also delays real
  failure detection: 7 x 4.3 s is about 30 s, against about 7.5 s at 1.07 s.
- **Count first failures and cascades separately.** One CQE12 makes SGLang put the decode session into `failed_sessions`.
  Later requests fail with `session ... is not alive` until the decode re-registers or the failed-session probe succeeds:
  18 first failures became 38 cascades. Enable `SGLANG_ENABLE_FAILED_SESSION_PROBE=1`; the interval we ran was 30 s. This
  only shortens the cascade and is not the fix.
- **Isolated pair tests pass while production fails.** 192/192 sequential pairs and 1:1 concurrent waves were clean.
  Production failed because of the cross-NUMA receive and the fan-in that only multi-rank concurrency creates. Test under
  concurrency and fan-in.
- **Mitigations that are not fixes.** `MC_MAX_WR=16` and `MC_NUM_QP_PER_EP=1` only reduce ACK timeouts (to 3,714 and
  2,741 from 15,580 at `MC_MAX_WR=64`). Changing the traffic class / DSCP / ECN or PCIe relaxed ordering changed nothing.
- **Cost.** Each decode GPU now receives through one NIC: about 41 GB/s when the sender reads same-socket, about 33 GB/s
  cross-socket. On the measured workload the mean KV send rate (about 62 Gb/s for a whole prefill node) is far below that
  cap. A model with much larger per-request KV, or a faster decode, should check it.
- **Open.** About 20 ACK timeouts per 1200 s at C80 remain in a few time windows, with no loss, no PFC and no errors. They
  occur with either node as receiver and do not depend on the timeout length. A vendor or IT investigation is needed (NIC
  internal counters / firmware). The teammate's platform asks (root needed, outcome unknown): PFC xoff/headroom on the
  lossless priority, xGMI / IOMMU / ATS settings for cross-socket P2P DMA, exposing the real PCIe topology to the VMs,
  and ECN marking on the RoCE priority. Keep this as an explicit open gate.
- **Simulated acceptance is not correctness.** The teammate's contract ran with simulated MTP acceptance. The fix is about
  delivery (64-pair byte-verify passed), not model output quality.
- **VM-specific.** On bare metal with PCIe switches, Mooncake's PCI-distance HCA choice may already pick one NIC per GPU;
  whether the trigger conditions occur there was not tested. Check the topology Mooncake resolves before assuming you need
  this.
- See `items/watchout` for the full list.

## Open directions

- **Not tried / not isolated** (GLM-5.2 results are priors, not rules). No throughput A/B of the patches on our own shapes (enabling only); the best-stack kit's
  `engine.so` was never strings-checked; one run per version, noise band unknown; the residual ~20 ACK timeouts and the
  ITL-mean +5 % are unexplained; the platform asks (PFC headroom, xGMI/IOMMU/ATS, real PCIe topology in VMs, ECN) have no
  outcome; bare metal with PCIe switches untested; the 5 s probe interval of PR #173 not measured on our version.
- **Could flip (inference).** A host whose resolved topology already gives one NIC per GPU, or a NIC that does not drop
  accepted frames under PCIe back-pressure, may not need patches 1 and 3. A model with much larger KV per request or a
  faster decode may hit the one-NIC-per-GPU ingress cap (~41 / ~33 GB/s), which the GLM-5.2 rate (~62 Gb/s per prefill
  node) never approached.
- **If this lever stalls**, keep ranks aligned instead of fixing the fabric: router DP-rank affinity
  (`router-dp-rank-affinity`) with a symmetric shape (`shape-baseline-1p1d-dpa`); this rules out `prefill-pp4-tp1` and
  DCP fan-out (`dcp-fanout-rails`), and DPA4 decode beat DCP4 here anyway (`decode-dpa-vs-dcp`). Cutting resent bytes
  (`context-resend-decode-radix`) or re-sizing P:D (`shape-pd-ratio-instances`) are other structural options.
- **Cheap analysis before a GPU run.** Read (LSP/serena on the Mooncake source) `RdmaTransport::submitTransferTask`,
  `RdmaTransport::selectDevice`, `Topology::resolve`, `loadGlobalConfig` / `dumpGlobalConfig` and
  `RdmaEndPoint::doSetupConnection` (RC timeout), and SGLang `MooncakeKVManager` (`failed_sessions`). Search upstream:
  Mooncake PRs #4540 / #4541 (draft), the #4340 port, Infera PR #187 / #173, commits 99fa040 / 850d555, and issues for
  "transport retry counter exceeded". Read: client errors matched to `transfer failed` within 5 s, CQE12 counts, the
  router's pick classes (same-rank / cross-rank same-NUMA / cross-NUMA), receiver `nic_rx_loss`, sender
  `tx_rdma_ack_timeout`, and the Mooncake config dump.
- **What decides it (inference).** Zero failures and zero `nic_rx_loss` with affinity off at the target concurrency makes
  the rebuild unnecessary. Failures concentrated in the cross-NUMA class point to condition A; same-NUMA failures with
  several NICs into one GPU point to condition B; the host-memory / fan-in matrices then decide before any e2e run.

## Mechanism (evidenced)

- **Condition A, single-variable.** In host-memory `ib_write_bw`, 8 rails, only the receiver buffer moved cross-NUMA:
  bandwidth halved and the receiving NIC dropped 13.2M-22.7M frames per rail despite 6.60M PFC pauses. A single rail
  cross-NUMA ran at line rate cleanly. Sender-side cross-NUMA reads mainly slowed the sender (e1/e2: no receiver sequence errors; see the table in
  Sub-item 3).
- **Same mechanism in GPU memory.** With Mooncake GPU buffers, policy auto, all 8 pairs cross-NUMA: 289.8M receiver drops
  and 22,813 sender ACK timeouts in 60 s. The same-NUMA wave was essentially clean (2 drops, 0 ACK timeouts).
- **Condition B, single-variable.** Fan-in 4 (4 sources into one GPU) through 4 NICs dropped 280.4M frames with all writes
  on the local socket; through that GPU's own NIC only, 0.
- **Total bandwidth is not the variable.** During v1 at C80 the decode node's mean ingress was about 16 GB/s and it still
  dropped. A same-NUMA 1:1 permutation at 270 GB/s was clean. What decides it is the number of NICs writing into each GPU
  and whether they are socket-local.
- **Why configuration alone could not fix it** (code read by the teammate):
  - the local HCA is chosen only from the local buffer's location;
  - the peer-affinity knobs only filter the peer candidates;
  - `MC_CUSTOM_TOPO_JSON` is a static per-node GPU<->HCA map and cannot pick the rail by destination;
  - the RC ACK timeout was a hard-coded constant (`kTimeout = 14`).

## Sub-items

### 1. Reproduction and NUMA correlation

On `<prefill-node-1> -> <decode-node>`, P8D8 C80 1200 s, affinity off, shared 8-HCA:
- 2608 profiled requests, 56 `InvalidInferenceResultError` (2.147 %). Each matched a decode transfer failure within 5 s
  (maximum gap 2351 ms).
- Mooncake: 36 CQE error 12, 36 `transport retry counter exceeded`, 13 session failed.
- Sender counters: `tx_rdma_ack_timeout` +1547 and `req_tx_retry_excd_err` +172, on all 8 HCAs. No increase on the decode
  node.
- The 36 CQEs covered all 8 HCAs and all 8 decode ranks, so no single bad device. Local and peer NIC names were identical in
  every CQE.
- Router picks: 2788 in total, 1350 cross-NUMA and 1438 same-NUMA. Failures: **56/1350 (4.148 %) cross-NUMA vs 0/1438
  same-NUMA**, spread over 15 rank pairs.
- Base on `<prefill-node-2> -> <decode-node>`: 51 failures, 49/1359 cross-NUMA and 2/1342 same-NUMA. Both same-NUMA
  failures were P0 -> D3, together with an `ionic_0 -> ionic_0` CQE12 into GPU 3; this is condition B in production.
- Lesson: correlate client errors with server transfer failures and with the router's rank picks, classified by NUMA. The
  class pattern localises the bug.

### 2. Fabric bandwidth and isolated-pair matrices

Sequential matrix, 1 GiB buffer, 32 x 32 MiB chunks, 3 s per pair, 192/192 byte-verify pass, all hard counters 0. Average
bandwidth per HCA policy:

| HCA policy | same-NUMA GB/s | cross-NUMA GB/s |
|---|---|---|
| source-local | 39.17 | 36.79 |
| destination-local | 34.50 | 28.45 |
| auto (shared 8-HCA + destination affinity) | 47.22 | 45.03 |

8-pair concurrent waves, source-local: 36.97 GB/s same-NUMA and 23.81 GB/s cross-NUMA on average (minimum 12.00).

Synthetic saturation is much higher than the production KV rate: 1070-2200 Gb/s in the matrix vs 62 Gb/s mean (260 Gb/s
peak) per prefill node in production.

### 3. Single-variable mechanism matrices

Host memory, `ib_write_bw` 8 QP/HCA, 1 MiB, 20 s. Sender CPU and memory stay NUMA-local to the HCA.

| case | rails | receiver buffer | sender buffer | Gb/s per rail | receiver nic_rx_loss per rail | receiver PFC pause_tx | sender ACK timeout |
|---|---|---|---|---|---|---|---|
| a1/a2 | 8 | local | local | 385.8-389.7 | <=5k (noise) | 0 | 0 |
| b1 | 8 | cross-NUMA | local | 197-221 | 13.2M-22.7M | 6.60M | 21063 |
| c1 | ionic_0 only | cross-NUMA | local | 389.7 | 192 | 0 | 0 |
| d1 | 4 rails of NUMA0 | cross-NUMA | local | 208-220 | 18.3M-21.8M | 3.24M | 10128 |
| e1 | 8 | local | cross-NUMA | 121-312 | 0-64k | 0 | 15 |
| e2 | 4 rails of NUMA0 | local | cross-NUMA | 245-377 | 0 | 0 | 0 |

Excluded as causes (same b1 shape):
- GRH traffic class default / 0 / 104 / 106 gave identical drops, and the ECN mark count stayed 0.
- `--disable_pcie_relaxed` gave the same drops.
- The receiver MAC received every frame the sender sent, so the loss is inside the NIC, not in the switch.

### 4. The three Mooncake patches (`items/code/`)

| # | patch | size | what it does |
|---|---|---|---|
| 1 | dest-local rail | 3 files +36/-2 | new `MC_ENABLE_DEST_LOCAL_RAIL`: for WRITE requests, use as local-HCA hint the HCA the peer chose for the target buffer; requires `MC_ENABLE_DEST_DEVICE_AFFINITY` |
| 2 | ib-timeout | 3 files +22/-2 | new `MC_IB_TIMEOUT` (1-31) replaces the hard-coded RC ACK timeout exponent 14 |
| 3 | dest-pinned HCA | 3 files +33/-3 | when GPUs tie on the same preferred HCA set, `Topology::resolve` assigns one HCA per GPU in GPU order; a GPU destination always uses its pinned HCA |

The combined behaviour: every WRITE to decode GPU j uses `ionic_j` on both hosts. GPU 0-3 map to `ionic_0-3` and GPU 4-7 to
`ionic_4-7`, which matches the hardware GPU_n <-> ionic_n map. The cross-socket hop moves to the sender's DMA read, where
queueing does not drop packets.

Fallback to the original logic covers: READ requests, host-memory buffers, no peer hint, no same-named local HCA. Turning
the switch off restores the original behaviour; in A/B, switch 0 reproduced the base image exactly.

v1 A/B (8-pair concurrent saturation, 60 s), offset 4 (all 8 pairs cross-NUMA):

| switch | receiver drops | receiver PFC pause_tx | sender ACK timeout |
|---|---|---|---|
| 0 | 287,269,617 | 104,646,606 | 22,578 |
| 1 | 8 | 0 | 7,161 |

The 7,161 timeouts at switch 1 were false: every frame was accepted and the retransmissions equalled receiver
`dup_request`. A cross-socket sender DMA read stalled for longer than 67 ms, which is what motivated patch 2.

Fan-in 4 into one GPU, 60 s:

| image / policy | offset | GB/s per D GPU | receiver drops | sender ACK timeout |
|---|---|---|---|---|
| v2 auto (4 NICs of dest NUMA) | 0 (same NUMA) | 51 | 280,401,207 | 34,509 |
| v2 auto | 4 (cross NUMA) | 55 | 100,465,714 | 16,774 |
| v3 auto (pinned) | 0 | 41 | 0 | 0 |
| v3 auto (pinned) | 4 | 33 | 0 | 0 |

Fan-in 8 through one NIC on v3 (about 36 GB/s per NIC) was also 0.

### 5. MC_IB_TIMEOUT choice

| value | RC ACK timeout | C80 result | decision |
|---|---|---|---|
| 14 (Mooncake default) | 67 ms | v1: 1245 ACK timeouts (false, sender read stalls) | replaced |
| 18 | 1.07 s (NCCL default) | v3: 20 ACK timeouts, 0 failures | **kept** |
| 20 | 4.3 s | v4: 18 ACK timeouts, 0 failures, 264,555 tok/s | rejected, no gain |
| 24 | 69 s | 1387 requests, 3 transfer failures, run failed | rejected |

The re-check on the second pair showed that each residual timeout is a real QP stall, and the stall lasts as long as the
timeout. A short timeout is therefore correct.

### 6. Session-blacklist cascade (SGLang Mooncake backend)

- `MooncakeKVManager` adds a decode rank's session to `failed_sessions` after one send failure.
- An earlier Infera commit (850d555) added a periodic failed-session probe: `SGLANG_ENABLE_FAILED_SESSION_PROBE=1`,
  `SGLANG_FAILED_SESSION_PROBE_INTERVAL_S=30` in our runs. A later PR (#173) defaults the interval to 5 s; its effect is
  version-dependent.
- The teammate deliberately did not treat app-level retry as a fix. With first failures at 0, no cascade appears.

### 7. Earlier workaround: router DP-rank affinity

- In the v0.5.18/19 era, symmetric P8/D8 DPA showed 48 real failures in 600 s, all cross-rank (P7 -> D0 31 times).
  Second-hand, from the harness issue notes.
- Infera commit 99fa040 restricted decode to the prefill's effective DP rank (`INFERA_PD_DP_RANK_AFFINITY=true`).
- Our early 1P1D baseline used a per-GPU NIC map with affinity = 1. That avoids the failure, but it rules out PP prefill,
  DCP decode and any P:D DP mismatch. The Mooncake fix replaced it.

### 8. "Process failed for slice ... retry counter exceeded"

- Mooncake writes KV in 64 KB slices. This log line means the NIC's RC retries ran out for one slice, and Mooncake
  resubmits it (max_retry_cnt 9).
- In a later 3P1D run it was usually absorbed: 2 slice failures and 0 request failures at C160. One burst at C176 caused about
  10 request-level failures (second-hand, teammate's 3P1D notes).
- Track it in the failure census. Separate in-window entries from end-of-window cancellations: an `Aborted by AbortReq`
  transfer line at profiling end is a client cancellation, not a transfer failure.

## Sources

- Teammate's cross-rank Mooncake RCA report (2026-09-21 .. 10-08), sections 1-4, with its fix diffs, image build notes and
  RCA configs.
- Teammate's ACK-timeout follow-up note (2026-10-08), covering the second node pair, the 69 s timeout and the role swap.
- Teammate's PR-173 applicability analysis (2026-09-22) and 3P1D v0.5.21 result notes §4.10 (2026-10-14).
- Benchmark-harness issue notes §3.1 (v0.5.18/19 cross-rank failures, Infera commits 99fa040 / 850d555).
- Teammate-history analysis in the teammate-DCP reproduction pack-up (2026-10-22), item A1 (PR #187, enabling only).
- Pack-up dcpx-xnode-dcp4decode (2026-10-22): notes §3 Rails, harness config `DCPX_RAIL=destlocal`.
- Pack-up llrepro-pp4-dpa4 (2026-10-24) dry-run audit, and the best-stack kit worker env (llrepro-c104-tail, 2026-10-28).
- Patch inventory (2026-10-27): config findings and public-reproduce table.
- Infera main: commit for PR #187, `deploy/docker/patch.upstream.status.md` (Mooncake C++ section) and
  `manual/features/pd_disaggregation.md` (env table).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/01-mooncake-dest-local-rail.patch` (unreleased historical overlay, diff or raw log).
- `items/code/02-mooncake-ib-timeout.patch` (unreleased historical overlay, diff or raw log).
- `items/code/03-mooncake-dest-pinned-hca.patch` (unreleased historical overlay, diff or raw log).

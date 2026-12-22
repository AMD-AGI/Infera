# Validated receiver and rail mapping for cross-rank RDMA

Successfully completed transport validation with fixed rank mapping.

This node covers one reliability lever on the KV-transfer path. It is the precondition for every PD shape in which a prefill rank sends KV to a decode rank with a *different* index ("cross-rank").

The problem. A KV-aware router picks the prefill DP rank and the decode DP rank independently. Examples: P8/D8 with DP attention on both legs, a PP4 x TP1 prefill feeding a DPA4 decode, or a DCP4 decode where every prefill rank fans out to all four decode ranks. When the ranks differ, Mooncake sends over RDMA from the prefill rank's NIC to a NIC on the decode node, and that NIC has to write into a GPU that is not necessarily its own. On the rail-isolated RoCE fabric used here (8 NICs per node, NIC k reaches only NIC k on the peer), this produced `transport retry counter exceeded` (CQE error 12), Mooncake send failures, and client-visible request failures: 56 of 2608 profiled requests (2.147 %) at C80 / 1200 s, every one of them cross-rank and cross-NUMA.

The root cause comes from a teammate's RCA (experiment-backed, second-hand for us). Under PCIe DMA-write back-pressure the receiving NIC drops RoCE frames it has already accepted from the wire, and PFC does not prevent it. Mooncake's HCA choice caused that back-pressure in two ways: - condition A: the receiving NIC writes GPU memory on the other socket; - condition B: several NICs write into the same decode GPU, so their combined line rate exceeds that GPU's PCIe x16 link (about 51 GB/s measured).

## Source and conditions

Original recorded handoff: `cross-rank-fix`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

- [Qualified source experience mooncake-destination-affinity-kv-transfer-02](../../../../../../graph/routes/mooncake-destination-affinity.json). Source locator: line:244 (kv-transfer-02). Second-hand P8D8 C80/1200 s: the complete destination-local and pinned-HCA repair reduced transfer failures from 51 to 0, with 20 residual ACK timeouts and 21/22 gates recorded. Scope: the cross-rank transfer repair; throughput and native output qualification require their own applicable evidence.

## Procedure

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
   with no loss and no errors is the known residual (see Watch out 7). Raising `MC_IB_TIMEOUT` to close it is
   counter-productive (24 caused failures, 20 gave no gain).
6. **If failures persist**, the single-variable matrices (`items/command` sections C and D) are cheaper and more
   discriminating than more inference runs:
   - host-memory `ib_write_bw` with only the receiver buffer NUMA changed;
   - GPU-memory 8-pair concurrent waves for each HCA policy;
   - fan-in 4 into one GPU.
   These separate condition A from condition B.

## Applicability

Validated second-hand on GLM-5.2 P8D8 (DP attention on both legs) at C80 over 1200 s: MI355X VMs with a flat PCI topology and eight ionic RoCE NICs per node on a rail-isolated fabric, an SGLang v0.5.19-based ROCm image with Mooncake `faae8dd4` plus the three patches, HiCache off, router rank affinity off and simulated MTP acceptance, one run per version. It qualifies transfer reliability only (transfer failures 51 -> 0); throughput and output quality need their own evidence, and our later stacks used the fix only as an enabler, without a throughput A/B. It applies to PD shapes that pair prefill and decode ranks of different indices (P8/D8 DP attention without rank affinity, a PP prefill, a DCP decode) on a fabric where each NIC reaches only its own rail.

## Watch out

1. Confirm the patched switches are live. `MC_ENABLE_DEST_LOCAL_RAIL` and `MC_IB_TIMEOUT` exist only in a patched Mooncake (the v0.5.22 base image lacked them), and `MC_ENABLE_DEST_LOCAL_RAIL` is ignored with a warning unless `MC_ENABLE_DEST_DEVICE_AFFINITY=1`; check the `engine.so` strings and the logged config dump (`enable_dest_local_rail = true`, `ib_timeout = 18`).
2. Register the shared NIC list on every rank. `--disaggregation-ib-device` and `MC_TE_FILTERS` must both list every rail because the filter is ANDed with the device list; a per-GPU single-NIC map makes cross-rank pairs unreachable on a rail-isolated fabric.
3. Apply all three patches. The destination-local rail patch alone removed the cross-socket receive (condition A), but the NICs still dropped frames when several of them wrote into one GPU (condition B); the destination-pinned HCA patch is required.
4. Do not tune around the loss. A longer `MC_IB_TIMEOUT` delays real failure detection (7 x the timeout), gave no gain at 20 and caused transfer failures at 24; `MC_MAX_WR=16` and `MC_NUM_QP_PER_EP=1` only reduced ACK timeouts, and traffic class, DSCP, ECN and PCIe relaxed-ordering changes had no effect.
5. Count first failures and cascades separately. After one send failure SGLang's Mooncake backend blacklists the whole decode session, so later requests fail with `session ... is not alive`; `SGLANG_ENABLE_FAILED_SESSION_PROBE=1` only shortens that cascade.
6. Test under multi-rank concurrency and fan-in. Sequential pair tests and 1:1 concurrent permutations passed while production failed, because the failures need cross-NUMA receives and several NICs writing into one GPU, not more total bandwidth.
7. Keep the residual as an open gate and read the logs carefully. About 20 `tx_rdma_ack_timeout` per 1200 s at C80 remain with no loss, no PFC and no errors, independent of the timeout length; end-of-window "Aborted by AbortReq" lines are client cancellations, and "Process failed for slice ... retry counter exceeded" is usually absorbed by Mooncake's resubmit.
8. Inspect the topology Mooncake resolves before assuming you need this fix. The trigger came from VMs whose flat PCI topology tied Mooncake's HCA choice across the four NICs of a NUMA node (bare metal with PCIe switches was not tested), and one NIC per decode GPU caps ingress at about 41 GB/s from a same-socket sender (33 GB/s cross-socket), so re-check models with much larger KV per request.

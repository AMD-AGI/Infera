# Same-rail NIC pinning on rail-isolated fabrics

## Purpose

What this node is: the configuration that makes PD KV transfer work at all on an RDMA fabric whose rails are
physically isolated (NIC_k on one node reaches only NIC_k on the other node). It is a bring-up / correctness lever
for the KV-transfer path, not a throughput lever: without it some GPU pairs are unreachable (transfers fail), with
it every pair works. It applies before any throughput tuning, to any PD deployment whose prefill and decode legs
talk over a multi-rail RDMA fabric.

Transferability: **[agnostic for rail-isolated RDMA]**. The structure (independent HCA choice at the two ends +
isolated rails = unreachable pairs; pin GPU -> NIC on both ends; align request routing with rails; verify per GPU)
transfers to any model and any engine using Mooncake (or any transfer engine with per-end NIC auto-discovery).
The concrete NIC names (`ionic_*`), the GPU<->NIC table, the IPv6-only GID detail and the rail-id hextet are
specific to the fabric GLM-5.2 was tuned on.

Takeaway for a new model: before launching the engine on a new cluster, (1) measure the NIC reachability matrix
(which local NIC reaches which remote NIC), (2) if rails are isolated, never leave HCA choice to auto-discovery:
pass a per-GPU JSON map to `--disaggregation-ib-device` on BOTH legs (keys = container-local visible GPU index),
set `MC_TE_FILTERS` to the plain NIC list explicitly, set the GID index explicitly, (3) make the router send
prefill DP rank i to decode DP rank i (or use the Mooncake cross-rank fix), and (4) verify with a byte-checked
GPU-memory transfer on every GPU in both directions and with the engine's own startup log. On GLM-5.2 this turned
"GPUs 4-7 transfer_failed in both directions" into "16/16 verified on each of the four probed rails (ionic_2/3/4/5)", and the pinned deployments ran
with 0 cross-rail failures. Pinning is the stock-Mooncake answer; it constrains the layout to symmetric
rank-i -> rank-i shapes. The final 48.2k stack does not use it: it uses a shared NIC list plus patched Mooncake
(see `cross-rank-fix`), which also allows asymmetric shapes (PP prefill, DCP decode).

## Tree position

- Parent handoff: `kv-transfer` — KV transfer (Mooncake over RDMA / HIP IPC).
- Ancestors: `kv-transfer` -> `root` (PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none (leaf).
- Sub-items covered inline (see `## Sub-items`): per-GPU JSON device map and its local-index keys;
  `MC_TE_FILTERS` (ANDed with the device list; the JSON-default trap); `MC_GID_INDEX=1` on IPv6-only rails;
  rail id from the GID, not the NIC index; reading `Found N HCAs`; same-node split caveat;
  teammate evidence that single-NIC-per-rank breaks when DP-rank affinity is off.
- Edges (from tree.final.json):
  - `requires -> router-dp-rank-affinity` (prefill DP rank i must hand off to decode DP rank i, otherwise a
    pinned rank i sends to a decode rank j on another rail).
  - `verified-by -> rdma-preflight-tools` (pinned-NIC probe, byte-verified per-GPU transfers in both directions,
    full cross-rank matrix, rail id from the GID).
- Related siblings (not formal edges, named for navigation): `cross-rank-fix` (what replaced pinning in the final
  stack), `dcp-fanout-rails` (fan-out shapes where one prefill rank feeds all decode ranks), `mooncake-ionic-limits`,
  `same-node-hip-ipc` (same-node KV goes over HIP IPC, which makes the NIC map inert).

## How to run

Knobs (exact names as used on GLM-5.2; see `items/command` for the full sequence):

| knob | value on GLM-5.2 (cross-node P4D4, GPUs 0-3) | what it does |
|---|---|---|
| `--disaggregation-ib-device` (harness var `RDMA_DEVICE`) | `{"0":"ionic_0","1":"ionic_1","2":"ionic_2","3":"ionic_3"}` | per-GPU JSON map: each rank registers exactly one NIC. Keys are the container-local visible GPU index. |
| `MC_TE_FILTERS` | `ionic_0,ionic_1,ionic_2,ionic_3` | Mooncake transfer-engine NIC whitelist; ANDed with the device list (as stated and enforced by the DCP harness config; Mooncake source not cited); must be a plain comma list. |
| `MC_GID_INDEX` | `1` | GID index 0 is IPv6 link-local on these rails and cannot route. |
| `PD_DP_RANK_AFFINITY` (router env `INFERA_PD_DP_RANK_AFFINITY=true`) | `1` | router sends prefill DP rank i -> decode DP rank i; returns 503 instead of crossing ranks. |
| `MC_ENABLE_DEST_DEVICE_AFFINITY` | `1` | Mooncake: use the local HCA name as the hint when choosing the destination device (teammate code read; harness default, set on both legs). Enabled by the variable's presence: `=0` still turns it on (teammate code read) - unset it to disable. |
| host RDMA provider | host `libionic.so` bind-mounted into the engine containers | without it the container's libibverbs finds 0 HCAs. |

Procedure (a guide, not a checklist to complete for its own sake; the checks below are a minimum bar for a
working transfer path, and polishing trivia beyond them is wasted effort):

0. Analyse first (cheap, no engine run): decide from the reachability matrix, the GID types and the planned
   deployment shape whether pinning applies at all, or whether the shape needs the cross-rank path instead
   (see `## Open directions`). Skip the rest if the fabric routes across rails or the layout is asymmetric.
1. Map the fabric on every node: GPU -> PCI domain / NUMA, NIC -> PCI domain / NUMA, NIC port state, and the
   GID at the index you will use. Derive the rail id from the GID (on GLM-5.2's fabric: the 2nd hextet of GID
   index 1) rather than from the NIC name order, which did not match it. Exclude any NIC with no netdev or an
   all-zero GID.
2. Measure reachability: pin both ends to one NIC k and run a byte-verified GPU-memory WRITE for every GPU in both
   directions; repeat per rail. Also run one round with the stock shared list to see what auto-discovery does.
   If off-diagonal NIC pairs fail (`IBV_WC_RETRY_EXC_ERR`), the rails are isolated and this node applies.
3. Choose GPUs whose NICs are healthy and NUMA-local on both legs, ideally the same NIC indices on both nodes so
   rank i on each leg lands on the same rail.
4. Write the per-GPU JSON map keyed by the container-local index (under `HIP_VISIBLE_DEVICES=2,3,4,5`, key `"0"`
   is physical GPU 2). Set `MC_TE_FILTERS` to the plain list of the same NICs. Set `MC_GID_INDEX`.
5. Turn on router DP-rank affinity and confirm from the router's startup config line / container env that it is
   really on (one bench branch passed zero `-e` flags to the router container, so the feature silently stayed off).
6. Launch; before benchmarking, a quick grep of each worker log for `RDMA device:` (one distinct NIC per rank, rail
   ids identical across the two nodes) and `Found 1 HCAs` / rdma installs per leg catches a mis-pinned rank early.
7. Counting rail faults (`transport retry counter exceeded` + `wqe is not posted`) and router affinity 503s per
   benchmark point is a cheap way to see whether a throughput number was affected by transfer failures.

Measurement to read: per-GPU verified transfers (want all GPUs x both directions), cross-rail / cross-rank Mooncake
failures per run (want 0), router affinity 503s (want 0).

Decision rule: keep pinning while the deployment is symmetric (prefill DP rank i <-> decode DP rank i) and Mooncake
is stock. Switch to a shared NIC list + the Mooncake cross-rank fix (`cross-rank-fix`) as soon as the layout is
asymmetric (PP prefill with one DP rank, DCP decode with DP1, P8D4, ...) or affinity must be off; single-NIC-per-rank
plus affinity off fails on an isolated fabric (teammate evidence below).

## Result

Evidence class per row. "fixed" = functional fix (reachability), not a throughput delta. There is no throughput
A/B of pinning: the unpinned configuration could not transfer KV on GPUs 4-7, so it has no throughput number.
No noise band applies to the reachability results (deterministic pass/fail; each probe run once per rail per
direction). Throughput rows are single runs and are listed only to show that the pinned deployments ran clean.

| # | date | shape / concurrency | config | reference | value | delta | status | evidence |
|---|---|---|---|---|---|---|---|---|
| 0 | before 2026-09-18 (team issue log) | symmetric P8D8 DPA, router picks prefill and decode ranks independently (no affinity), stock list | stock Mooncake | - | 600 s diagnostic: 48 real transfer failures, all cross-rank (0 same-rank), 31 of them P7 -> D0; `tx_rdma_ack_timeout` / `transport retry counter exceeded`; after the first failure the whole Mooncake session was blacklisted and later requests failed early | - | motivates this node | second-hand (team issue document) |
| 1 | 2026-09-18 | preflight, <prefill-node> <-> <decode-node>, 8 GPUs, both directions | stock shared list `ionic_0..7`, auto NIC choice | - | GPUs 0-3 verified at 45.03-45.89 GB/s; GPUs 4-7 `transfer_failed` both directions (8/16 pass) | - | baseline (broken) | experiment |
| 2 | 2026-09-18 | same, both ends pinned to `ionic_4` | `INFERA_PREFLIGHT_RDMA_DEVICE=ionic_4`, `MC_GID_INDEX=1` | row 1 | 16/16 verified; GPUs 4-5 (NUMA-local to ionic_4) 41.08-41.13 GB/s, GPUs 0-3 29.06-30.04, GPUs 6-7 30.94-31.30 | 8/16 -> 16/16 | fixed | experiment |
| 3 | 2026-09-18 | same, pinned to `ionic_2`, `ionic_3`, `ionic_5` | per-rail probe | row 1 | 16/16 verified on each rail; NUMA-local GPUs 38.23-38.86 GB/s (ionic_2/3) and 40.83-41.07 (ionic_5); others 27.46-31.14 | - | fixed | experiment |
| 4 | 2026-09-18 | 1P1D P4D4 (GPUs 2-5), C32, 1200 s, v0.5.19 | per-GPU JSON map `ionic_2..5` + affinity | - | 12,448.1 tok/s/chip; 0 affinity 503s; 0 cross-rail Mooncake failures | n/a | kept | experiment (single run) |
| 5 | 2026-09-18 | same, C40, 3600 s | same | - | 20,711.1 tok/s/chip; 0 affinity 503s; 0 cross-rail failures; 3 `InvalidInferenceResultError` (not rail) | n/a | kept | experiment (single run) |
| 6 | 2026-09-19/20 | 1P1D P8D8, five points C80-C256, one deployment, 13 h 33 m | 8-entry JSON map + `MC_TE_FILTERS=ionic_0..7` + `MC_GID_INDEX=1` + dest-device affinity + DP-rank affinity | - | rail faults 0/0 on every point (C80 19,513 tok/s/chip) | n/a | kept | experiment |
| 7 | 2026-10-21 | cross-node 1P1D P4D4 GPUs 0-3, v0.5.21 | map `ionic_0..3` on both legs, `MC_TE_FILTERS=ionic_0..3`, affinity 1 | - | census 4 x `Found 1 HCAs`, 4 rdma installs per leg; probe both ends on ionic_k: local-NUMA GPUs 38.3-38.6 GB/s, cross-NUMA 27.5-29.6, CPU-DRAM rdma 8.3-11.8, tcp 0.09; deployment reached 25,524 tok/s/chip at C56 (g3x1 = the 10-21 best cross-node config) | n/a | kept | experiment |
| 8 | 2026-10-09 (teammate) | 1P1D on <cluster> VMs, DP-rank affinity OFF | one NIC per rank `{"k":"ionic_k"}` | - | prefill DP3 -> decode DP4 transfer: `cqe with error 12`, `KVTransferError` on both ends (HTTP 500) | - | rejected for affinity-off shapes | second-hand experiment |
| 9 | 2026-10-10 (teammate) | same | shared `ionic_0..7` per rank + Mooncake dest-local-rail patch; broken NIC excluded from the decode list | row 8 | 0 transfer errors in a P8D4 run (8,881 completed, 0 errors) | - | kept (by the teammate) | second-hand experiment |
| 10 | 2026-10-27/28 | final 48.2k stack (llr37 = the best-stack run, PP4 prefill + DPA4 decode, C104) | shared `ionic_0..7` + `MC_TE_FILTERS` same + `MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_ENABLE_DEST_LOCAL_RAIL=1 MC_IB_TIMEOUT=18` | - | pinning not used; see `cross-rank-fix` | - | superseded | code-read (kit worker script) |

More facts from the same period:
- The CPU-DRAM RDMA path over the same NICs passed in the unpinned round (rails were never broken) (experiment).
  The statement that every off-diagonal NIC pairing dies with `IBV_WC_RETRY_EXC_ERR` is the pack-up's account; the
  per-pair probe output was not re-read for this handoff (unverified here).
- On a second bare-metal cluster a teammate ran one NIC per rank with no working affinity switch; the C80 run
  progressed while the router made cross-rank picks. The teammate read that as positive evidence of feasibility but
  explicitly did not verify per-transfer success or the actual HCA path; host routes there were also rail-separated.
  Whether that fabric routes across rails is open (second-hand). Do not assume isolation from the NIC model alone:
  measure it.

## Environment

- Nodes: 2 x <node> with 8 x MI355X each; 8 RoCE NICs per node (`ionic_0..7`, AMD Pensando `ionic` driver),
  400 Gb/s each, MTU 9000, RoCE active_mtu 4096; one extra management NIC (`mlx5_0`) that is not a rail.
- Rails: IPv6-only (ULA prefix; no IPv4 on the RDMA NICs). GID index 0 = link-local, index 1 = routable.
- Topology (both nodes identical): GPUs 0-3 + `ionic_0..3` on NUMA 0 / one PCI domain; GPUs 4-7 + `ionic_4..7`
  on NUMA 1. GPU_n <-> ionic_n is NUMA-local for every n. Rail id per NIC index (GID index 1, 2nd hextet):
  ionic_0 `0800`, ionic_1 `0700`, ionic_2 `0500`, ionic_3 `0600`, ionic_4 `0400`, ionic_5 `0300`, ionic_6 `0100`,
  ionic_7 `0200`, identical across nodes. One node had a dead NIC (no netdev, all-zero GID index 1) that had to be
  excluded.
- Software: ${IMAGE} (SGLang v0.5.19.dev20260917-based ROCm 7.2 image + local patches) for rows 1-6;
  ${IMAGE} (SGLang v0.5.21-based ROCm image + local patches, Mooncake with PR #4340) for row 7; teammate rows used
  Mooncake `faae8dd4` + the teammate's dest-local-rail / pinned-HCA / IB-timeout patches.
- Host RDMA provider `libionic.so` bind-mounted from the host into every engine container.
- Router: Infera router with the DP-rank affinity change (Infera commit `99fa0406`, router half + bench wiring).

## Watch out

- **Unreachable, not slow.** On an isolated fabric a NIC mismatch makes the transfer fail outright. A clean
  "GPUs 4-7 fail, 0-3 pass, both directions" pattern looked like dead hardware and was reported as such until the
  cheap contradiction was checked: CPU-DRAM RDMA over the same NICs passed. Look for that contradiction before
  blaming hardware.
- **JSON keys are container-local indices.** Under `HIP_VISIBLE_DEVICES=4,5,6,7`, keys `"0".."3"` must point at
  `ionic_4..7`. Confirmed empirically (key `"2"` landed on `ionic_4` under visible devices 2,3,4,5).
- **`MC_TE_FILTERS` derived from the device variable.** The bench config defaulted `MC_TE_FILTERS=$RDMA_DEVICE`;
  once `RDMA_DEVICE` became a JSON map that default handed the transfer engine a JSON blob. Set it explicitly.
  The filter is ANDed with the device list: when a leg registers four NICs, the filter must list all four.
  A filter that matches nothing gives `Found 0 HCAs` (RDMA transport not installed).
- **Shell trap:** a `}` inside `${VAR:=...}` ends the parameter expansion and silently truncates the JSON (value
  missing its last character). Assign with an explicit `if [[ -z ... ]]` test.
- **`Found 1 HCAs` per rank is correct** with a per-rank map; it was carried as a suspected fault for several
  rounds. `Found 0 HCAs` appeared only in bare probe containers without the host RDMA provider mount.
- **GID index.** On IPv6-only rails leave nothing to the default: index 0 is link-local; preflight's default
  variant warns "auto-selected GID is link-local, not routable". A helper that resolves NICs through IPv4-mapped
  GIDs silently no-ops on such rails (code read; that helper was also only called from another engine's path).
- **Rail id is not NIC order.** Derive it from the GID; verify from the engine's own `RDMA device:` lines that the
  two legs agree.
- **Affinity is half of the fix and can be silently off.** Pinning without router DP-rank affinity still lets
  prefill rank i send to decode rank j. One branch's router container received no `-e` flags, so the feature was
  dead code until the wiring patch. Under asymmetric layouts affinity must be OFF (it would pin every request to
  decode rank 0 with a one-rank PP prefill, or 503 ranks 1-3 with a DP1 DCP decode), and then single-NIC pinning
  breaks: use the cross-rank fix.
- **A non-zero rail-fault count is not automatically a fabric event.** In the P8D8 sweep a `transport retry
  counter exceeded` appeared 2 s after the peer decode rank aborted on a GPU memory fault. Check the peer's abort
  log / `rocm-smi` before reading it as a fabric event.
- **Same-node split:** prefill rank i (`ionic_0+i`) and decode rank i (`ionic_4+i`) are on different rails; that
  is inherent, and same-node KV went over HIP IPC anyway, which made the map inert.
- **Throughput rows are not a pinning A/B** and rows 4-5 ran with decode custom all-reduce ON under simulated
  acceptance (`SIMULATE_ACC_LEN=3.61`), a configuration later shown to garble real decoding; simulated acceptance
  is not correctness. Only the fabric facts carry over.
- **Preflight coverage:** the stock preflight loop passes the same GPU id to both ends, so it covers only the 8
  diagonal GPU pairs (16 directed items), not the 56 off-diagonal pairs a cross-rank layout needs (teammate code
  read). See `rdma-preflight-tools`.
- **`MC_ENABLE_DEST_DEVICE_AFFINITY` is presence-tested.** Mooncake reads it with a getenv existence check, so
  `MC_ENABLE_DEST_DEVICE_AFFINITY=0` still enables it; unset it to turn it off. Enabling it together with
  `MC_ENABLE_HCA_PEER_AFFINITY` errors and disables both (teammate code read of Mooncake `config.cpp`; second-hand).
- Open: per-NIC firmware/driver version was not captured; whether `MC_ENABLE_DEST_DEVICE_AFFINITY=1` changes
  anything when both ends are already single-NIC-pinned was not measured.

## Open directions

GLM-5.2 results here are priors about one fabric, not rules. Not tried or not isolated:
- Why GPUs 0-3 got matching NICs under auto-discovery and 4-7 did not was never established; no Mooncake source
  line for HCA selection was cited. The per-pair off-diagonal probe output was not re-read for this handoff.
- No throughput A/B of pinning exists (unpinned could not transfer); whether pinning costs anything vs the shared
  list + `cross-rank-fix` on a symmetric shape is unmeasured. Dest-device affinity on top of single-NIC pinning,
  per-NIC firmware/driver versions, and whether the second teammate cluster routes across rails are all open.
When the conclusion could flip (inference): a fabric that routes across rails makes pinning unnecessary; IPv4-mapped
GIDs change the GID-index detail; same-node PD uses HIP IPC (`same-node-hip-ipc`), where the map is inert; any
asymmetric shape (PP prefill, DCP decode, P8D4) or affinity-off router breaks single-NIC pinning.
Structural alternative if this lever stalls or constrains the layout: shared NIC list + patched Mooncake
(`cross-rank-fix`, used by the final 48.2k stack), fan-out registration for DCP/PP (`dcp-fanout-rails`), and
revisiting `router-dp-rank-affinity`; these unlock P:D ratios and decode layouts that pinning forbids.
Cheap analysis before any GPU run on a new model/cluster:
- Read (LSP/serena) sglang `parse_ib_device_config()` and `get_ib_devices_for_gpu()` in the Mooncake transfer-engine
  wrapper; in Mooncake, `config.cpp` (env parsing of `MC_ENABLE_DEST_DEVICE_AFFINITY`), `worker_pool.cpp` /
  `rdma_transport.cpp` (destination-device choice), `topology.cpp` (`Found N HCAs`), `isHipReachableTarget`.
- Search upstream Mooncake issues/PRs for rail / destination-device affinity / `IBV_WC_RETRY_EXC_ERR` (GLM-5.2
  examples: Mooncake PR #4340 in the v0.5.21 image, teammate patches on `faae8dd4`, Infera router commit `99fa0406`).
- Read: sysfs GID types and rail ids, a per-GPU preflight + full cross-rank matrix (`rdma-preflight-tools`), a
  CPU-DRAM RDMA probe, then the engine's `RDMA device:` lines.
- Decisive outcomes: all off-diagonal NIC pairs pass -> rails not isolated, skip pinning; off-diagonal fail and the
  shape is asymmetric -> go straight to `cross-rank-fix`; only then is a pinned launch worth GPU time.

## Mechanism (evidenced)

- SGLang `parse_ib_device_config()` accepts three forms for `--disaggregation-ib-device`: a shared list, a per-GPU
  JSON map, or a path to a JSON file (code read). With a shared list, the explanation recorded in the pack-up is that
  Mooncake auto-discovery gives each GPU an HCA from its NUMA-local pool and the two ends choose independently. That
  explanation is supported by the row-1/row-2 experiment (unpinned fails on GPUs 4-7, pinned passes on the same
  NICs) and was hypothesised earlier in a fleet survey; no Mooncake source line for the selection was cited
  (inference from experiment, not a code read). Why exactly GPUs 0-3 landed on matching NICs and 4-7 did not was
  not established.
- With the per-GPU map, each rank's transfer engine is initialised with one NIC as its device filter
  (`get_ib_devices_for_gpu(ib_device, gpu_id)` in sglang's Mooncake transfer engine wrapper; teammate code read).
- Mooncake's `enable_dest_device_affinity` passes the local HCA name as the hint for choosing the destination's
  advertised device, falling back to the wildcard topology on failure (teammate code read of `worker_pool.cpp` /
  `rdma_transport.cpp`). Whether the hardware path is good for a non-local GPU through that HCA needs measurement.
- Mooncake routes a cross-host target to RDMA on its own (`isHipReachableTarget`), so `MC_DISABLE_HIP` stays unset
  cross-node (code read).

## Sub-items

### Per-GPU JSON device map (keys = local visible index)
`RDMA_DEVICE='{"0":"ionic_2","1":"ionic_3","2":"ionic_4","3":"ionic_5"}'` for `HIP_VISIBLE_DEVICES=2,3,4,5`;
`{"0":"ionic_0",...,"3":"ionic_3"}` for GPUs 0-3; an 8-entry map for P8D8. No code change needed. Every DP rank
process then logs `Found 1 HCAs`.

### MC_TE_FILTERS
Plain comma list of the same NICs; ANDed with the device list. When the device set changes (e.g. a DCP decode that
registers all four NICs per rank), audit the filter too; the DCP harness hard-fails unless the filter lists all four.

### MC_GID_INDEX=1 on IPv6-only rails
Index 0 is `fe80::` link-local. Check the GID type on a new fabric (IPv4-mapped vs IPv6 vs link-local) and set it.

### Rail id from the GID
`/sys/class/infiniband/<dev>/ports/1/gids/<idx>`; on this fabric the 2nd hextet is the rail id and is constant per
NIC index across nodes. A teammate found a second cluster where the NIC index -> netdev index map is not +1
(0..7 -> 1,2,4,3,5,6,8,7): never assume.

### Rank affinity and when pinning stops being enough
Pinned single NIC per rank + affinity off -> cross-rank pairs (i != j) are unreachable (`cqe with error 12`,
second-hand). Use a shared list + destination-local-rail Mooncake patch (`cross-rank-fix`), as the final stack did.

## Sources

- pack-up 1p1d-samerail-c32-c40 (2026-09-18): notes §1, results/README (preflight), environment (RDMA fabric, GPU NIC
  rail map), REPRODUCE (verify before benchmarking, preflight), scripts config + pin probe, patches README.
- pack-up agentx-t2sweep-simacc (2026-09-20): environment (Fabric), base config.
- pack-up p8d8.agentx-sweep (2026-09-20): environment §4, rdma map, sweep results (rails column), notes §4.
- pack-up samenode-p4d4.agentx-c40 (2026-09-22): notes (gotchas), hip IPC limits addendum, hardware prep §5,
  mooncake same-host analysis §9.
- pack-up v0521-baseline-xnode-g3g4 (2026-10-22): notes §4, harness xnode config; handoff tune.p4p4 §6 Traps.
- pack-up ppdc-pp4-dcp4 (2026-10-23): dcpx harness config, ppdc2 census.
- pack-up llrepro-c104-tail (2026-10-28): worker script, site env (final stack rail settings).
- team issue document for the PD bench (section 3.1, cross-rank Mooncake failure and session blacklist).
- teammate notes: b4-align on <cluster> (README, STATUS), cross-rank research for a 1p1d C80 pack-up.

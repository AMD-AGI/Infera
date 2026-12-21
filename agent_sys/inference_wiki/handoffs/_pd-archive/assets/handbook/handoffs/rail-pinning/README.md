# Same-rail NIC pinning on rail-isolated fabrics

Verified traffic/rail identity and transport gate.

What this node is: the configuration that makes PD KV transfer work at all on an RDMA fabric whose rails are physically isolated (NIC_k on one node reaches only NIC_k on the other node). It is a bring-up / correctness lever for the KV-transfer path, not a throughput lever: without it some GPU pairs are unreachable (transfers fail), with it every pair works. It applies before any throughput tuning, to any PD deployment whose prefill and decode legs talk over a multi-rail RDMA fabric.

Transferability: **[agnostic for rail-isolated RDMA]**. The structure (independent HCA choice at the two ends + isolated rails = unreachable pairs; pin GPU -> NIC on both ends; align request routing with rails; verify per GPU) transfers to any model and any engine using Mooncake (or any transfer engine with per-end NIC auto-discovery). The concrete NIC names (`ionic_*`), the GPU<->NIC table, the IPv6-only GID detail and the rail-id hextet are specific to the fabric GLM-5.2 was tuned on.

Takeaway for a new model: before launching the engine on a new cluster, (1) measure the NIC reachability matrix (which local NIC reaches which remote NIC), (2) if rails are isolated, never leave HCA choice to auto-discovery: pass a per-GPU JSON map to `--disaggregation-ib-device` on BOTH legs (keys = container-local visible GPU index), set `MC_TE_FILTERS` to the plain NIC list explicitly, set the GID index explicitly, (3) make the router send prefill DP rank i to decode DP rank i (or use the Mooncake cross-rank fix), and (4) verify with a byte-checked GPU-memory transfer on every GPU in both directions and with the engine's own startup log. On GLM-5.2 this turned "GPUs 4-7 transfer_failed in both directions" into "16/16 verified on each of the four probed rails (ionic_2/3/4/5)", and the pinned deployments ran with 0 cross-rail failures. Pinning is the stock-Mooncake answer; it constrains the layout to symmetric rank-i -> rank-i shapes.

## Source and conditions

Original recorded handoff: `rail-pinning`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| preflight pin ionic_4 | 16/16 verified; NUMA-local 41.08-41.13 GB/s, others 29.06-31.30 | run1 |
| preflight pin ionic_2/3/5 | 16/16 verified each | run1 |

## Procedure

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

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.

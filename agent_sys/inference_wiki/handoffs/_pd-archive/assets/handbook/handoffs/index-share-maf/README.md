# Verified idle-rank index-share metadata repair

Successful memory-access-fault correction on the recorded gate.

This is a correctness/stability case study. With GLM-5.2's model-config switch `index_share_for_mtp_iteration=true` (reuse the DSA indexer top-k across EAGLE MTP draft steps; it is the model default in `config.json`), the PD **decode** worker died non-deterministically, 6-100 min into sustained AgentX load (most faults at 23-71 min), with

``` Memory access fault by GPU node-N (Agent handle: ...) on address 0x....00000. Reason: Unknown. Fatal Python error: Aborted ```

and nothing else: no kernel name, no `HSA_STATUS`, no `hipError`. The surviving DP ranks die ~10 min later on the NCCL/RCCL collective watchdog, followed by Mooncake retry errors; those are consequences, not causes.

The fault was first worked around (switch off, months of runs with it off), then root-caused on 2026-10-20 with a fault-localization ladder (knob bisect across nodes -> ROCm debug agent names the kernel and pc -> SGPR map from the code-object disassembly -> call-site guards armed before CUDA-graph capture with synchronous checks on eager calls -> batch/metadata dump). Root cause (code read + experiment): a PD decode batch without a DSA seed forces every DP rank into **eager** drafting; on an **IDLE (DP-padding) rank** the eager draft step ran under a forward context whose attention backend had not been re-initialized for that batch, so the DSA indexer consumed the `forward_metadata` of an earlier real batch (stale per-batch max lengths 3,804..470,995 in the guard records, e.g. 19,238 in dbge4a and 104,740 in dbge5a) and ranked 2048-wide dummy logits with them; the `coop_topk_kernel` (no row-bound check) read past the score buffer -> MAF when the next page was unmapped, a silent over-read otherwise. Fix: an additive 2-import + 4-line change in `EagerRunner._execute_idle` (also init the active forward-context backend). With the fix: 0 MAF in A1+A2 on three nodes (C56, A1+A2 = 2 x 3600 s of bench each; ~170 min wall on idxf1a).

## Source and conditions

Original recorded handoff: `index-share-maf`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| idxf1a, idxf1b, idxf1c | Zero faults through A1+A2 on three nodes with index sharing enabled and the IDLE fix | idxf1a: g4n1 (MAF ~43 min into A2); idxf1b, idxf1c: idxf1a |
| v0519-off-total | 0 faults in ~11.5 accumulated h (later 13 h 33 min clean in the P8D8 sweep) | 5 faults ON (incl. parallel-session TP8 at 1 h 26 min) |

## Procedure

A soak is costly (GPU hours per variant), so start with the cheap analysis in `## Open directions` (read the idle
draft path, search the upstream PRs, count eager fallbacks); it may show the fix is already present or the path is
not exercised. Then apply the feature on both legs, soak it at full bench length, and if the decode faults, run the
localization ladder below and validate the fix with the fix as the only change. `items/command` has the launch flags,
the bisect chain, the read-out greps (fault, debug agent, guards, eager counters), the fix application and the pass
rule (subcommands `print|fault|agent|disasm|guards|fix|validate|health|bisect`). Treat the steps and the pass rule as
the minimum bar that worked for GLM-5.2, not a checklist to polish; adapt them to the model.

### Knobs

| knob | where | meaning |
|---|---|---|
| `--json-model-override-args '{"index_share_for_mtp_iteration": true}'` (or `false`) | both legs (keep equal on prefill and decode) | the feature under test; GLM-5.2 `config.json` default is `true`, so an empty override `{}` = ON |
| fix: `EagerRunner._execute_idle` also calls `init_forward_metadata` on `get_attn_backend()` when it is a different object than `model_runner.attn_backend` | decode image, `python/sglang/srt/model_executor/runner/eager_runner.py` | `items/code/idlefix-eager-runner.patch` (vs upstream main 93088901). Upstream: equivalent earlier PR sgl-project/sglang #45156 (open as of 2026-10-27); our #45483 closed as its duplicate |
| `HSA_TOOLS_LIB=/opt/rocm/lib/librocm-debug-agent.so.2 HSA_ENABLE_DEBUG=1 ROCM_DEBUG_AGENT_OPTIONS=--disable-linux-signals` | decode env only, diagnosis rounds | ROCm debug agent "lean": at the fault prints each stopped wave (`pc=... <kernel> (stopped, reason: MEMORY_VIOLATION)`), SGPR/VGPR dump, disassembly. Overhead ~1.00x in an earlier microbenchmark validation (matmul, tiny launches, graph replay; 4.3x with `--precise-memory --all`); multi-GPU RCCL / IPC / Mooncake interaction not tested there |
| call-site top-k guard (kit-local, env `TOPK_GUARD` = off / count / mask in this handoff's naming) | decode, mounted over the `sgl_kernel` top-k wrapper | counts rows with `row_start + length > score width` or `length < 0`; v2+ checks **eager** calls synchronously before launch and logs the Python stack; v3 dumps the ForwardBatch + attention metadata and `mask` clamps. See `items/code/topk-call-site-guard.md` |
| seed guard (kit-local, `count`) | decode EAGLE PD seed path | counted `pd_seedless_batches`, `draft_eager`, `draft_iters`, `bad_entries` (out-of-pool seeds) |
| `--disable-custom-all-reduce` | decode | used only as a bisect variable (g4n4); it did not remove the fault |

### Procedure (what we did, in order; reuse it for any rare GPU fault)

0. **Analyse before soaking** (see `## Open directions`): read the idle eager-draft path and the forward-context
   backend it uses, check whether the upstream idle-metadata fix (#45156 or a successor) is already in the image, and
   count eager draft fallbacks in an existing decode log. Name the hypotheses the soak is meant to separate.
1. **Reproduce and rate it.** Run the full AgentX bench (A1 fresh + A2 scored, 3600 s each) with the feature ON;
   grep `Memory access fault` in the decode log; record minutes-into-load per fault. A single clean run proves little
   (one clean ~80 min C40 run on v0.5.19 was a lucky survivor; e2d ran 60 min clean at C40 on v0.5.21).
2. **One-knob bisect across nodes** (`items/command` section B): each round changes one suspect versus the faulting
   config and runs on a different node where possible: chunk size, node, decode custom AR, index_share. A dryrun +
   token-diff of the launch command is a cheap way to confirm only the intended change went in.
3. **Map the device.** The KFD node id in the message is not the HIP device index (on these 8-GPU nodes
   KFD node = HIP index + 2). Read the kernel log (`dmesg`, needs a container with `--cap-add SYSLOG`) for the fault
   class: here UTCL2 client TCP (shader), PERMISSION fault, 2 MiB-aligned pages.
4. **Name the kernel** with the ROCm debug agent on the decode only. Do not trust the host stack at the abort: HIP
   errors are asynchronous (c44c's host stack pointed at `fused_dsa_draft_extend_metadata`, which was not the faulting
   kernel).
5. **Map registers to arguments.** Disassemble the kernel's code object; map SGPRs to the kernel-argument struct
   (here `CoopParams`: input / out / row_starts / lengths pointers, row, `lengths[row]`, `max(len,0)`, row base), and
   compute fault page - input base. Here: row 0, len 60,314 / 99,462, fault at input + 47,616 B / 45,056 B => the
   score buffer ended < ~46 KB after its start while the kernel scanned 60k-99k floats. A paged-path score row is
   1,048,704 floats (4 MiB), so the fault could only come from a narrow (2048-wide) score buffer, i.e. the k-only path.
6. **Guard at the choke point, armed before capture, synchronous on eager.** A guard that is allocated lazily after
   CUDA-graph capture, or that reports through a periodic logger, is blind to the call that kills the process (four
   guard versions saw nothing). The working guard: counters allocated at `Indexer.__init__`, eager calls checked
   synchronously before the kernel launch with the Python stack, then a `mask` mode that clamps and dumps the batch.
7. **Read the batch dump** (every dumped batch `ForwardMode.IDLE`, bs 1-5, `seq_lens` all 1; e.g. dbge5a bs 2,
   `seq_lens [1,1]`, attention metadata `cache_seqlens [104740]`) and walk the
   code from the dump to the stale state (root-cause chain below).
8. **Fix the root cause, not the kernel input only;** validate with the fix as the only change vs the faulting config:
   full A1+A2 with 0 MAF, then replicate on two more nodes.

Decision rule used: pass = full A1+A2 at C56 with 0 decode MAF, index_share true, fix the only change; replicate on
>= 2 more nodes. Performance is judged separately (`index-share-for-mtp`).

## Applicability

Validated on GLM-5.2-MXFP4 with `index_share_for_mtp_iteration=true` (the model default) on PD with DP attention on both legs (TP4/DP4, decode EAGLE 5/1/6 under simulated acceptance 3.61, triton DSA backends, Mooncake KV transfer) from an SGLang v0.5.21-based ROCm image on 8 x MI355X nodes; the fault also appeared on v0.5.19 cross-node rounds with tilelang DSA. The repair was qualified same-node 1P1D P4D4 at C56 with the IDLE fix as the only change: A1 + A2 (3600 s each) without a decode fault on three nodes. The fault needs IDLE (DP-padding) ranks drafting eagerly from seedless PD batches; the DCP decode idle path and the upstream #45156 form were not run, and the claim is stability, not output correctness or throughput.

## Watch out

1. "0 MAF" is a stability statement only: every scored round ran simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`), so these runs say nothing about output correctness.
2. A clean run is not proof. A clean ~80 min C40 run on v0.5.19 was a lucky survivor and a 60 min run on v0.5.21 with the feature on was also clean; the fix rests on one A1 + A2 window per node (~170 min wall on idxf1a) on three nodes, so quote faults per hour per variant and soak longer than 1.5 h at load.
3. The model default enables the feature: GLM-5.2 `config.json` sets `index_share_for_mtp_iteration` true, so an empty override `{}` is ON (reporting the literal config value hid the switch for hours). Resolve config values to their runtime effect and keep the setting equal on both legs.
4. Read the first error on the right device. HIP faults are asynchronous, so the host stack at the abort is not the faulting kernel (use the ROCm debug agent), the KFD node id in `Memory access fault by GPU node-N` is not the HIP index (KFD = HIP + 2 here), and the other DP ranks die ~10 min later on the collective watchdog, followed by Mooncake retry errors.
5. A matching log line is not a matching mechanism. Upstream #39517 names a kernel and an `HSA_STATUS` where this fault named neither, a plausible negative-length-as-uint32 site sat in a kernel disabled on ROCm, and an image upgrade fixes nothing when the hazard files are byte-identical to upstream main; check the gate and the file diff before adopting a mechanism.
6. Arm guards before CUDA-graph capture and check eager calls synchronously: four guard versions that allocated lazily or reported through a periodic logger missed the call that killed the process.
7. The fix covers one path. Under a DCP decode the idle path differs (a separate DP2 x DCP2 idle-rank indexer fault needed its own fix), and the top-k kernel still has no row-bound check, so any other producer of stale lengths would over-read again.
8. Switching the feature off is a valid stability fallback but outlived its reason here (about a month), and the throughput value of index sharing stayed inside noise in single runs; this case supports a stability claim, not a performance claim.

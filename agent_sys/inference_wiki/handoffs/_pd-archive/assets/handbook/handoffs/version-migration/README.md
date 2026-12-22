# Engine version migration: relax, then step back

Successful version qualification procedure, within the recorded gate.

This node is a **method** for moving a working PD-disaggregated serving recipe onto a new inference-engine version (here SGLang v0.5.19 -> v0.5.21, later v0.5.22) without losing weeks to a tangle of simultaneous failures. It applies to any model, any engine bump and any bottleneck: the problem it solves is "the new base does not even complete one benchmark run, and several unrelated faults are stacked on top of each other".

Transferability: **[agnostic method]** (the procedure, the gates and the lessons); the individual faults are **[specific]** to SGLang v0.5.21 / ROCm 7.2 / Mooncake on MI355X and are listed so you know what class of thing to expect, not because they will recur verbatim.

What happened on GLM-5.2. Phase 2 (2026-10-10) switched to the method below: define an **E1 relaxed** config (every suspect knob on its safe side) and an **E2 target** config, get E1 to pass, then restore the target **one hypothesis group at a time**; test each hypothesis in a **no-model micro-repro** with control / trigger / fix arms written down in advance; carry **always-on diagnostics** (census, eager-collective counter, PID census, live-config audit) in every run so each expensive run splits several hypotheses; **re-audit every runtime patch** inherited from the old harness; deliver modified engine code as **read-only mounts / overlays on a pinned base image**. 27 debug rounds (R001-R027) later the full target passed (e2c, 164,194 tok/s total = 20,524 tok/s/GPU at C44). The relaxed E1 run (e1c) matched the v0.5.19 reference at C40 (168,389 vs 168,260 tok/s, +0.1 %).

## Source and conditions

Original recorded handoff: `version-migration`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| e1c (E1 relaxed, C40) | 168,389 tok/s total (21,049/GPU) | v0.5.19 reference 168,260 (21,032/GPU), index_share ON, other node |
| e2b4 (target minus fused indexer, C44) | 162,774 tok/s total (20,347/GPU) | e1c 168,389 |
| e2c (E2 target, C44) | 164,194 tok/s total (20,524/GPU) | e2b4 162,774 |

## Procedure

The procedure, as it was run (commands with placeholders in `items/command`). Treat it as guidance: the gates and
checks below are a minimum bar that saves GPU hours, not a checklist to polish; adapt the order and skip what does not
apply to your bump. The warnings about faults, correctness and shared machines are the parts to keep.

0. **Analyse before the first full run** (a full round cost ~1 h 50 min here). Read the upstream changelog / release
   notes between the two versions and `gh search prs` / `issues` for the subsystems your recipe touches (see
   `## Open directions` for the GLM-5.2 examples and code paths). Diff the new CLI and the old run's *live*
   `server_args` against the new launch. If this already explains an expected fault, write it as a hypothesis for
   step 6; if it shows nothing your recipe depends on changed, you may try the target directly with diagnostics on
   and fall back to E1 / E2 only on failure (inference; GLM-5.2 always used the pair after phase 1).
1. **Pin the new base and re-cut your patches.** Build `${IMAGE}` from the upstream base image digest. For every
   local patch: re-derive it against the new tree, drop what landed upstream, keep a status table (baked / upstream /
   not needed). Assert inside the image what you think you built: patch markers grep, and the sha256 of the loaded
   native libraries (e.g. Mooncake `engine*.so`). Diff the CLI of the new version for renamed or split flags.
2. **Re-audit inherited runtime mounts one by one.** Classify each bind-mounted file from the old harness as
   obsolete (would downgrade new sources) or still-needed fix. On GLM-5.2 the v0.5.21 harness correctly dropped four
   mounts and wrongly dropped the fifth, which was the fix for the very first wedge (c44a).
3. **Write two configs before the expensive runs:**
   - `E1 relaxed`: every suspect moved to its safe side, each relaxation mapped to one hypothesis
     (GLM-5.2: `--hicache-ratio 1.5` and no `--hicache-size` (~154 GB/rank, one host registration) for H1;
     `index_share_for_mtp_iteration=false` for H2; fused DSA indexer off on both legs
     (`--no-enable-dsa-fused-indexer` + `SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER=1`) for H3; decode
     `--mem-fraction-static 0.85` for H8; concurrency 40).
   - `E2 target`: the target (GLM-5.2: `--hicache-size 450` + `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` on the
     prefill, index_share false, fused indexer at the v0.5.21 default ON, decode mem 0.95, concurrency 44).
   - Keep everything else common (here: triton DSA backends, `SGLANG_OPT_USE_TOPK_V2=false`, EAGLE 5/1/6 with
     `SGLANG_SIMULATE_ACC_LEN=3.61`, decode `--disable-custom-all-reduce`, EP1, TP4 / DP4 DP attention, KV fp8_e4m3).
   - A convenient form: each config as `: "${KNOB:=value}"` defaults on top of one base file, so an override still
     wins; render both launch commands and diff them to confirm they differ only by the intended knobs.
4. **Run E1 until it passes a full benchmark.** Pass = the benchmark's own verdict ("AgentX passed"), the full
   3600 s window, 0 MAF on every rank, request errors under threshold.
5. **Step back toward E2 in groups whose failure would be separable**, e.g. `{host pool 450 + chunk 512}`,
   `{decode mem 0.95, C44}`, `{fused indexer ON}`. If a group fails, the leg and the faulting kernel pick the next
   split. Record which deltas are confounded when you move several at once.
6. **For each fault, write the hypotheses, then a no-model micro-repro** (minutes, one GPU or CPU only) with three
   arms whose outcomes you predict beforehand: control (passes), trigger (reproduces the production signature),
   fix (passes). Deploy a fix only after the repro discriminates (R003 below: a prepared fix was withheld
   until the repro sweep showed which call actually triggered the abort).
7. **Carry diagnostics in every run** and stop the round on a known fault signature (MAF, crash, wrong config
   reaching the process) before the expensive benchmark starts (S4 below); keep the census lean, a few greps
   catch most of it.
8. **Compare throughput only after the target passes,** with a protocol (fresh vs warm stack, same concurrency,
   same transport, same model overrides) and with the upgrade marked as a multi-variable change (S8).

Decision rule: a migration is done when the target config passes the full benchmark with 0 faults and the census /
audit gates are clean; then the throughput comparison against the old version is a separate, controlled experiment.
Keep a relaxation in the shipped config only if the corresponding hypothesis was confirmed (e.g. index_share stayed
false on v0.5.21 because it was never re-tested there).

## Applicability

Validated once: a GLM-5.2-MXFP4 PD recipe on one 8x MI355X node (same-node 1P1D P4D4, TP4/DP4 DP attention on both legs, Mooncake over HIP IPC, prefill HiCache, EAGLE 5/1/6 with simulated acceptance 3.61) moved from an SGLang v0.5.19-based to the v0.5.21-based ROCm image (ROCm 7.2). The recorded gate is stability: the E2 target passed the full 3600 s AgentX window at C44 with zero MAF and Traceback lines in a single run (e2c). It certifies neither output correctness nor an upgrade throughput delta. The listed faults are specific to that bump; the relax-then-step-back method applies to any engine bump.

## Watch out

1. A hang with idle GPUs and no MAF, Traceback or OOM is a blocked scheduler loop: `py-spy dump` the scheduler main thread first. On SGLang v0.5.21 it was a blocking ZMQ PUSH for KV metrics with no receiver (non-blocking send in `items/code/kv-metrics-noblock.patch`).
2. Classify inherited runtime mounts one by one when porting a harness: four of five dropped mounts were obsolete, and the fifth was the fix for the first failure.
3. A knob named in a recipe may never have been applied: the old launcher ignored a generic `EXTRA_ENV`, so the "proven" run never set `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB`. Diff the new launch against the proven run's live docker command and `server_args`, not its README.
4. The old version can look fine by luck: its runs never filled the host pool past 256 GiB, and its PID layout happened not to collide.
5. A prepared fix is not evidence: deploy it only after a micro-repro with predicted control, trigger and fix arms discriminates (the first absorb-BMM hypothesis was weakened before the sweep found M=256). A MAF with "Reason: Unknown" is asynchronous, so the logged host stack is not the faulting kernel; use a lean ROCm debug-agent run to name it.
6. Renamed or split CLI flags become ambiguous argparse prefixes (v0.5.22 split `--cuda-graph-max-bs`, and the old spelling exited with code 2), and validators compare fields whose meaning moved (v0.5.21 reports `dp_size=1`, `attn_dp_size=4` under DP attention). Grep all recipes and run the project's e2e tests after a bump.
7. Same-node legs share the host network namespace: keep fixed ports below the ephemeral range, keep PIDs disjoint across containers (a PID offset when `--pid host` is not allowed) and match the IPC mode on both legs. Transport env names changed between base images (`MC_USE_HIP_IPC` added; `MOONCAKE_DISABLE_HIP_DMABUF` and `MC_DISABLE_HIP` gone), so re-check transport selection after every bump.
8. A pass certifies stability only. Simulated acceptance was on in every throughput round, and the upgrade throughput deltas are confounded single runs (nodes, concurrency, transport, `index_share`, fresh versus warm stacks); `index_share=true` was not re-tested on v0.5.21, and the target pass has no replicate.

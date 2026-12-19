# Image provenance: in-image commits, not tags

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/image-provenance/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the pitfall (and the verification method that answers it) that the engine container you benchmark is not identified by its tag, and not reliably by its image ID either. Over the GLM-5.2 PD-AgentX campaign (2026-09-18 .. 2026-10-28) six distinct identity failures showed up:

Applies to: every model and every deployment shape; it matters most in PD disaggregation because two legs on two nodes must run the same engine build, and in campaigns that patch the engine (overlays, thin layers, runtime mounts).

Transferability: [agnostic] (container practice). The concrete IDs, commit numbers and file names are GLM-5.2 / SGLang-ROCm specific; the method transfers unchanged.

Takeaway for a new model: identify every run by what is INSIDE the container, not by the tag: the engine version string with its `+g<commit>`, the actual source HEAD plus `git status`/diff of the installed tree, the aiter and Mooncake commits, the sha256 of the loaded native libraries (transfer engine `.so`, HIP/ROCr runtime), the RootFS layer DiffID list, and the list of runtime mounts. Pin the expected image ID per node and let the launcher stop on a mismatch; key compile caches so a re-ID cannot silently empty them; verify patches the way they run (GPU-attached import, or fresh bytecode compiled from the installed source plus a `__pycache__` freshness check), never by grepping source. Before blaming "the image" for a regression, hash the suspected component in both images.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/image-provenance/items/env/environment.md)

## Results

- **tag drift (c29bd17/b02ab81 -> 402df1e/2c71811)** — ITL p50 43.00/46.09/46.51 ms (C32/C48/C64); C96 12.36 ms (reference: 9.9-11.8 ms known-good).
- **thin layer per node** — IDs fd7220a5 vs 972d8fd9 (reference: per-node runtime checks).
- **import check inside docker build** — No HIP GPUs are available (reference: post-build GPU-attached docker run).
- **overlay2 vs containerd store** — IDs fd7220a5 vs 291f148a; DiffID list sha 82048ee5...870887cd on both (72 layers) (reference: content identity).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/image-provenance/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/image-provenance/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/image-provenance/README.md)

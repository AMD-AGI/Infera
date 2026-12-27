# Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas

Completed diagnostic/reproduction procedure and selected observed outputs.

An example `kernel_profile`: one day (2026-09-15) of decode-only profiling of GLM-5.2-MXFP4 with the in-process (scheduler-free) decode bench, used to judge three candidate kernel PRs on the team's GLM-5.2 SGLang fork at one operating point (TP8, EP1, DP-attention dp8, C=256, ISL 70000, OSL 10000, simulated acceptance 3.61, EAGLE 5 steps / 6 draft tokens / topk 1, fp8 KV, CUDA graphs ON).

| PR (team SGLang fork) | what it changes | verdict here | number |
|---|---|---|---|
| #51 | NextN (MTP draft) fused MoE -> per-channel FP8 (`SGLANG_GLM_NEXTN_MOE_PTPC=1`) | works | -0.96 % TPOT, 95 % CI [0.49 %, 1.43 %], n=3 per arm, ABBA |
| #50 | gfx950 Triton sparse-MLA backend (`--dsa-decode-backend triton`) | cannot reach the work | ceiling 0.31 % of device-kernel time; measured 0.39-0.46 % = noise |
| #54 | AITER ASM MLA decode (`--dsa-decode-backend aiter`) | cannot start | aborts on all 8 ranks at 172 s during decode CUDA-graph capture |

What a new-model engineer takes from it (transferability [agnostic] for the method, [arch:DSA/MLA+DPA] for the shape facts):

1. **Prove which backend actually ran** before reading any number. A flag accepted is not a kernel executed. Here one shape (64 q heads per rank under DP attention) produced three failure modes: silent fallback, logged fallback, hard abort. The published "FlyDSL" baseline had in fact run TileLang all along (0 engagements, 16 declines). 2. **Compute the reachable ceiling from a profile** before interpreting a small end-to-end delta: an effect larger than the share of device time the change can touch is not an effect. 3. **Interleave arms (ABBA) and use repeats** when the effect is the size of within-run drift. 4. A profiled run is not a performance measurement; a graph-ON torch trace cannot see the draft-decode graph.

## Source and conditions

Original recorded handoff: `profile-pr51-50-54-c256`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| PR #51 PTPC=1 vs 0 (ABBA n=3/arm) | 25.5004 | 25.7468 |

## Procedure

Tool: the in-process decode bench (see handoff:tool-inprocess-step-bench), `bench/profile_decode.py`
plus its opt-in profiling module (torch.profiler window + SGLang `DeviceTimer` per runner). Command
template: `items/command`. Backend gate script: `items/code/assert_decode_backend.sh`.

Procedure as executed (re-order freely for a new model; the ordering below is what made the numbers
trustworthy):

| step | what | why / decision |
|---|---|---|
| 0 | Cheap analysis first: read each PR's dispatch gate (here `dsa_backend.py` `forward_decode` / `forward_extend`, `_triton_sparse_mla_prefill_ok`, the FlyDSL shape gate, AITER `get_heuristic_kernel_mla` table) and compute the per-rank shapes your topology produces (`attn_tp_size = tp // attn_dp // attn_cp`; heads per rank; tokens per verify = local_bs x draft tokens). | The 64-head / T=192 shape decided all three PRs. The pre-run code read predicted #50's extend-gate decline; the pre-run #54 feasibility read concluded it "should start" with AITER PR #20, and the kernel-table diagnosis below came only after the abort. A gate read catches what it reads: read the kernel-table lookup too, not only the Python dispatch. |
| 1 | Node control: rerun the published baseline image on the new node (`p0`). Gate on harness-identity outputs: `realized_accept_length == 3.6134393063583814`, `verify_iterations == 2768`, peak memory byte-identical. | Separates node effect (+0.30 %, single run, below resolution) from PR effects. Judge later deltas against this point. |
| 2 | One point per PR arm, bench only (no profiler), same flags except the variable. Pass **both** `--dsa-decode-backend` and `--dsa-prefill-backend`. The harness supplied defaults not on the command line (resolved `server_cli` of p0: `--dsa-decode-backend flydsl --dsa-prefill-backend flydsl --dsa-topk-backend aiter --cuda-graph-bs-decode 32 --cuda-graph-max-bs-decode 32 --random-seed 1234`); only p3/p4 (triton) and b1 (aiter) passed the backend flags explicitly. Diff the resolved server args between arms, not the command lines. | One flag alone sends prefill to a CUDA backend branch on ROCm. |
| 3 | Run the backend gate on every point's runtime log (`assert_decode_backend.sh <run-dir> <backend>`). Exit states: 0 PROVEN, 3 PROVEN OTHER, 4 NOT REQUESTED, 5 NO EVIDENCE, 2 usage. | "No evidence" is a different answer from "proven other"; do not profile a point that is not PROVEN for the backend you want to measure. For a backend without a log line (here `aiter`), gate on the kernel histogram count instead (see Result, "round-2 gate"). |
| 4 | Profile one point per backend with graph ON: `--max-steps 0 --profile --profile-start-step 1384 --profile-num-steps 10 --profile-ranks 0` (mid-run, half of 2768 iterations). Redirect output, do not `tee`. | Ranking from `top_by_self_device_time_device_kernels_only` (device kernels only). |
| 5 | Ceiling: attribute the touched kernel's calls to phases (graph-OFF trace, because graph ON hides draft decode) and divide the reachable phase time by device-kernel total. | If measured delta > ceiling, report noise. |
| 6 | For the contrast that survives (here #51), ABBA repeats n=3 per arm with a fixed 120 s gap; Welch CI; take the wider interval. Capture `rocm-smi --showpids --showmeminfo vram` before/after each run. | Within-run drift (+0.47 to +0.66 % first vs last quartile) is as large as the effect. |
| 7 | Prove activation on both arms from log lines (present in arm B, zero in arm A). | Makes the delta a measurement of the PR, not of an unknown. |

Decision rules used: keep a PR only if (a) its kernel is proven to run, (b) the delta exceeds its
ceiling-consistent bound and the noise floor, (c) the CI excludes zero over interleaved repeats.

## Applicability

1. Record both DSA backend flags and verify which kernel actually ran. A silent fallback invalidates a backend comparison.
2. Read the actual image and SGLang revision from the runtime. Compare unprofiled runs for latency and use device-only rows for kernel attribution.

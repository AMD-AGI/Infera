# Part 26 (interim): rid 18 round 1 — why the broken-MX_QK overlay is faster, and the real AKLR gap (2026-12-10)

Crusoe `crsuse2-m2m-v3-155` (job 401895).

Image: `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca...`.

Workload: c320 AgentX, 2P1D (D TP4/DPA4/EP4), simulated accept 3.51.

Kit: `../25_smla_audit_phase0_rid18/scripts/kit_force_v3b` (NFS `gap_20261210d`).

## Round 1 runs

The four arms ran back to back and interleaved, each with 3 calibprof windows and the SGLang MoE expert recorder (mode stat).

| arm | tag | run window | TPOT p50 | D step bin 21-40 median |
|---|---|---|---|---|
| on (AKLR main 648f7597 + our PRs, measured_rid6) | gn18 | 02:29-03:26Z | 10.30 | 35.39 |
| ovl2 (overlay idx2, broken MX_QK) | k218 | 03:31-04:20Z | 9.15 | 31.55 |
| ovl4 (overlay idx4, fixed MX_QK) | k418 | 04:24-05:15Z | 10.01 | 34.46 |
| ovl3 (overlay idx3, MX off) | k318 | ~05:15-06:05Z | 10.01 | 34.33 |

The MoE recorder (mode stat) adds ~4.8 ms/step to every arm. On rid 15 without it, gn15 was 30.63 ms. Absolute values are therefore inflated; the arms are comparable with each other.

## Findings (first-hand; round 2 is the replicate)

### 1. The broken kernel's speed is a MoE routing collapse, not smla

Per-op attribution: `results/analysis/gap_r18r1.md`, from `gap_attrib.py --match graphmax`.

| pair | KPI gap | window wall gap |
|---|---|---|
| ovl4 vs ovl2 | 2.93 ms | 1.78 ms |

Of the 1.78 ms wall gap:
- moe: +1.69 ms
- smla: +0.003 ms
- everything else: < 0.1 ms each

Expert routing (`results/analysis/moe_r18r1.md`, `eff_experts_r18r1.txt`):

| arm | effective experts / layer (exp entropy) | top-10% experts' token share | L1 routing distance to on |
|---|---|---|---|
| on | 87.3 | 0.713 | 0 |
| ovl4 | 83.1 | 0.727 | 0.108 |
| ovl3 | 86.7 | 0.714 | 0.073 |
| ovl2 | **52.6** | **0.846** | **0.813** |

### 2. The fix is lossless

ovl3 vs ovl4: KPI -0.15 ms (fixed slightly faster), kernel-sum 0.03 ms.

### 3. Real AKLR-on vs fixed overlay gap

| pair | KPI gap | window wall gap |
|---|---|---|
| on vs ovl4 | 0.94 ms | 0.53 ms |

Kernel differences (on minus ovl4):

| component | diff | note |
|---|---|---|
| smla | +1.07 ms | AKLR coverage: page-256 variant no_workload; rows <= 60 not_qualified; 180/192/240 inaccurate (fixed in #512) |
| other | +0.22 ms | |
| router_topk | +0.10 ms | |
| moe | +0.16 ms | |
| indexer | -0.41 ms | AKLR faster |
| gemm | -0.41 ms | native preshuffled aiter faster than overlay GEMM |

Dispatch evidence comes from the gn15 D trace; see the lead's audit in part 25.

### 4. Text samples are not a quality signal under simulated accept

Every arm's text is garbled, because draft tokens are force-accepted; see `results/text_samples/`.

## AKLR PRs rebased onto AMD-AGI/AKLR main a50c68485 (workflow wf_04d20294-101), 2026-12-10

Pushed with --force-with-lease over ssh.

| PR | new head |
|---|---|
| #510 mHC | 171ed19e7 |
| #511 GEMM | 721f845af |
| #512 smla, with MX_QK fix | 109aabc52 (2 docstring/switch conflicts vs #551 resolved) |
| #513 MoE | c16771dce |
| #514 indexer | ba7f49093 |

- All five are MERGEABLE.
- CPU pytest, ruff and pre-commit pass.
- By code read, no schema revalidate is needed. No GPU validate was run.

The b2 GEMM opt-out patches, which apply cleanly on #511, are in `scripts/b2_*.patch`. They are not added to the PR. The author of 4db3492a must be fixed (yihou@local.invalid) before any use.

## Status

Round 2 (gn18b / k218b / k418b / k318b) is running and should end around ~09:45Z. It will be added as part 27.

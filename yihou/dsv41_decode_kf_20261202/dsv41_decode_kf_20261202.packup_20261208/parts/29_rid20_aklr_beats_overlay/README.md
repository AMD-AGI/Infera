# Part 29: rid 20 — updated AKLR beats the accuracy-correct Forge overlay (crusoe v3-130, 2026-12-10)

**Goal:** bring the decode KF speedup into AKLR. The bar is the accuracy-correct direct overlay, Forge overlay6_0523_idx4 with the MX_QK fix.

**Setup:**
- Node: crsuse2-m2m-v3-130, job 405891.
- Image: `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca...`.
- Workload: c320 AgentX, 2P1D, D TP4/DPA4/EP4, simulated accept 3.51.
- MoE recorder: off.
- Kit: kit_force_v3b (part 25), 1 round, 3 calibprof windows per arm.

## Result (same node, back to back)

| arm | tag | ran | TPOT p50 ms | D step bin 1-20 | D step bin 21-40 |
|---|---|---|---|---|---|
| onfix: AKLR main a50c68485 + #510 #511 #513 #514 + #512 525a59b55 (page-256 + one-launch smla), measured dir below | gm20 | 16:37-17:25Z | **8.39** | **20.93** | **29.08** |
| ovl4: Forge overlay idx4 (version-a kernels, MX_QK fixed) | k420 | ~17:30-18:00Z | 8.54 | 21.35 | 29.73 |
| on (old AKLR 648f7597, reference) | gn20 | ~18:30-19:05Z | 8.68 | 20.87 | 30.27 |

KPI gaps bin 21-40 (gap.r20.md, window excluded): onfix-ovl4 -0.67 ms, onfix-on -1.20 ms, ovl4-on -0.53 ms. GAP_PASS_DONE; node released by the lead 19:10Z.

AKLR onfix is 1.8% faster in TPOT than the accuracy-correct overlay. The old AKLR-on was 8.87 vs overlay 8.65 in rid 19, on v3-155.

Compared with native 0.5.23 (nax10, 9.94, v3-158, 12-05, a different node) it is ~15.6% faster. That comparison is cross-node and only indicative.

## AKLR #512 update (fork dsv41-decode-smla 525a59b55, fast-forward from 109aabc52)

The diffs are in `patches/`:
- `0001`: page-256 compressed-pool schemas.
- `0002`: one launch per call for the row pointers and counters.

Committed schemas are unmeasured. AKLR's audit (`_validator.py:95-118`, ops_tutorial.md:218) flags measured fields written by hand. The measured values are in the commit messages and the PR description.

The deploy-side measured dir used by gm20 is in `results/measured/` (AKLR_MEASURED_DIR layout, 14 files). The 4 smla schemas were measured on v3-155 (part 27); the other 10 come from measured_rid6.

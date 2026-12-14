# items/code — what each file is, why it matters, how to use it

| file | what | why | how |
|---|---|---|---|
| `task/program.md` | KF program for the MoE task: objective, shapes, production call path with file:line, kernel breakdown, pristine baseline vs anchors, oracle adaptations, modification rules, env notes | the agent's only description of the problem; the quality of this file bounded what KF could find | adapt section by section for a new MoE; keep "what is NOT taken and why" and the oracle evidence |
| `task/driver.py` | protected measurement oracle (correctness / `--bench-mode` / `--profile-run`), fp32 reference with production-exact MXFP4 rounding, graph timing over 4 rotating weight sets | defines what "faster" and "correct" mean for KF | change E/H/I/TOPK, CASES (P weights from the live batch histogram), SCORED, data blob names |
| `task/campaign.env` | `KERNEL_FILE`, `FELLOW`, `SNR`, `TARGET_FUNCTIONS` | fixed per campaign (the SNR threshold is immutable once started) | pick the fellow of the production backend family |
| `task/VALIDATION.md` | first-hand pristine validation record (SNR per case, two bench runs, profile run, probe scripts) | proves pristine == production before launch | reproduce this record for any new task |
| `steering/apply_directive.sh` | writes a directive into a stopped campaign's `run_state.json` (+ stall counter 3) | forces a supervisor review with operator context | `KF_WORK=... apply_directive.sh moe_mxfp4 roofline_directive.md`, then resume |
| `steering/directive_1_structural.py` | the 2026-10-21 edit: suppressed directions + structural hypotheses | moved the campaign off config tuning (1.059x -> 1.097x at the next iteration; attribution plausible) | template for "stalled in tuning" |
| `steering/roofline_directive.md` | the 2026-10-22 "roofline first" request | produced the bound that told everyone when to stop | template for "is there anything left?" |
| `integration/overlay_moe_excerpt.py` | the overlay's MoE gate + call + one-shot CHECK + fallback | integration without editing sglang; engagement proof per M | see handoff:kf-overlay-integration for the import hook |
| `candidate/iter14_excerpts.md` | the best kernel's own design notes (6 changes with measurements) | shows which structural changes paid on a bytes-bound MoE | read before planning a new MoE campaign |
| `candidate/POINTER.md` | where the full kernel versions, patches and per-iteration artifacts are | the 64 KB patch and 66 KB kernel are not copied | Infera kernel-registry GLM-5.2 catalog paths and hashes |

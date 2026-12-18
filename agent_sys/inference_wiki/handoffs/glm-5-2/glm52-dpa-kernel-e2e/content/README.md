# GLM-5.2 DPA: three archived kernels in an end-to-end run

This informal handoff records a successful **historical integration and performance
experiment** from 2026-10-23. Sparse MLA, DSA indexer and MXFP4 MoE replacements ran
in the decode leg of a one-node, eight-MI355X SGLang deployment. Four AgentX runs
completed and returned a passing harness status. Their request errors are
retained below; the configured failed-request threshold was 0.10. The candidate's
mean TPOT was lower in both repeated comparisons. **Candidate A1 is the successful
zero-request-error example:** 5,569 profiled requests completed with zero recorded
errors. The accompanying baseline and repeated runs remain part of the evidence:

| Same-node repetition | Baseline TPOT | Candidate TPOT | Baseline errors | Candidate errors |
|---|---:|---:|---:|---:|
| A1 | 15.31 ms | 11.33 ms | 4 | 0 |
| A2 | 14.69 ms | 11.34 ms | 7 | 3 |

The improvement belongs to the three-kernel bundle. TTFT p50 increased from
7.19/6.85 s to 8.53/8.20 s. The request-error category is
`InvalidInferenceResultError`; its cause and its effect on the comparison were
not established here. This example does not establish the contribution of an
individual kernel or zero-error reliability.

**Boundary:** acceptance was simulated at 3.61. Completed requests, smoke checks,
and kernel warm-up comparisons do not establish model-output quality or real
speculative-decoding correctness. Packaging these records is not a new GPU run.
The distributed overlay is a sanitized derivative and has not been GPU-validated
under its new names. Validate it in the target stack before claiming a new success.

## Start here

From this `content/` directory, inspect the retained evidence without GPUs:

```bash
python3 items/scripts/check_example.py
```

Then follow [the reuse procedure](items/REPRODUCE.md). It shows where to insert the
overlay into an existing pinned decode launch, what must stay fixed in the A/B,
what proves the hooks actually ran, and how to roll back.

| Item | Purpose |
|---|---|
| `items/overlay/` | Historical three-kernel source, with neutral package, environment and log names |
| `items/scripts/with_overlay.sh` | Execute an existing decode command in baseline or candidate mode |
| `items/evidence/` | Sanitized AgentX results, service completion, deployment audit and activation records |
| `items/environment.json` | Recorded stack/configuration and explicit reproduction gaps |
| `items/provenance.json` | Original source digests and separately computed distributed-file digests |
| `items/NOTICE.md`, `items/licenses/` | Source attribution and preserved licenses |

This is an **unsealed** informal handoff. No agent_sys task definition, validator
seal or full-reproduction guarantee is implied. The proposed `release/` location
becomes reviewed knowledge only if its pull request is merged.

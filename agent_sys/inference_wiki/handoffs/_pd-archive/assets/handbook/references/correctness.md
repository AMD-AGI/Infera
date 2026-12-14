# Correctness during performance tuning

## Before measuring

1. Set the required output contract. Matched discrete output, a numerical tolerance, real speculative acceptance, quality evaluation and benchmark acceptance are different claims.
2. Pin main and draft checkpoint, tokenizer and template, sampling mode and seed, serving revision, graph mode and cache state. Attribute failures and exclusions.
3. Establish a healthy reference with deterministic prompts across cold and warm cache states, short and long inputs including chunk boundaries, and the deployed graph/draft paths.
4. For a speculative path capture real acceptance distribution and representative generations. If timing uses forced acceptance, record the policy and amount. Use a separate real-acceptance run for output evidence.

## During a change

- Hold the reference and vary one thing. Verify effective path on every rank and test a suitable fallback arm.
- Compare exact metadata or relocation changes with bitwise/reference output checks on their scope. Record the representation, probe count and affected modalities or window boundaries. A short numerical test supports only the exercised modes.
- For approximate replay, quantization or reordering, report scope and chosen error measures, with explicit permission and a separate quality test where required. Similar KL, tolerance or greedy top-1 on short probes can coexist with changed long outputs.
- For corrupted output or a fault, reproduce on a healthy control. Bisect graph/eager, real/simulated acceptance, cache/transfer, runtime defaults and individual overlays. Where ordering changes, test rank and stream ownership across chunk boundaries.

## Pre-publication checklist

| Check | Verify |
|---|---|
| 1. Identity | Effective image, model/draft and accelerator layout |
| 2. Contract | Exact scoring mode, units and accelerator denominator |
| 3. Evidence | Valid full-window controls/repeats and excluded rows |
| 4. Failure behavior | Errors, retries and node or lease failures |
| 5. Scope | Explored prompt, batch, topology and cache ranges |
| 6. Exactness | Actual replay path and the baseline used for numeric/output comparison |
| 7. Approximation | Permission, switch default and quality evidence |
| 8. Publication | Reviewer-specific policy and reproducible recipe on its required image |
| 9. Real acceptance | Measure valid replies and acceptance on the deployed best stack or mark the gate unmeasured |

[Workload and comparison protocol](measurement.md) · [Evidence contract](evidence-contract.md)

Detailed GLM-5.2 version with commands, values and incidents: [correctness.md](../handoffs/glm52-case-study/items/references/correctness.md).

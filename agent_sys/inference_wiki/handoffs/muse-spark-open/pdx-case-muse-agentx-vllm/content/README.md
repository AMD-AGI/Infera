# Muse vLLM CPU host tier at C58

## Purpose

Two independent same-session pairs, host tier on one half and no host tier on the other. Control and candidate use r28-regime configuration apart from host tier; source diagnostic timings collected alongside scores.

## Tree position

Original Muse source packup evidence, scoped to the accepted relative comparison.

## Propose reason

The same experiment constraints are required for a meaningful comparison.

## How to run

Run `sh items/command` to validate the saved native AgentX experiment-evidence summary and compare the means on CPU. For a live reproduction, use the saved raw run configurations, environment and applicable output checks.

## Result

Control mean 8,726.57 vs candidate mean 50,171.96 AgentX tok/s/GPU (+474.93%). Measurement scope: vLLM preview on MI355X TP4 C58, 1 TiB host tier vs no CPU tier, official 3600 s, simulated acceptance AL4.05.

Independent base probe rc_probe6 passed on both GPU halves; long and short contexts bit-exact 3/3 each against the chunk-grid-matched reference, with branch counters verified. Both source serving sessions report accepted validation under the same benchmark.

## Environment

[Environment](items/env/environment.md).

## Watch out

The accepted historical benchmark used simulated acceptance and common adapter invalid-response events in both arms; it is a scoped relative comparison. The independent correctness evidence covers the changed operation. Qualify a new production serving result under the actual mission quality contract.

## Feed back

Preserve matched controls, workload and correctness scope.

## Sources

[Selected raw result files and source inventory](../SOURCE.json).

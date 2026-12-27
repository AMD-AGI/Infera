# Muse TP4 C56 static EP4 matched comparison

## Purpose

Two official runs per arm on the same node, C56 and common cache configuration. Both permuted runs exceeded both controls.

## Tree position

Original Muse source packup evidence, scoped to the accepted relative comparison.

## Propose reason

The same experiment constraints are required for a meaningful comparison.

## How to run

Run `sh items/command` to validate the saved native AgentX experiment-evidence summary and compare the means on CPU. For a live reproduction, use the saved raw run configurations, environment and applicable output checks.

## Result

Control mean 56,093.58 vs candidate mean 56,898.62 AgentX tok/s/GPU (+1.44%). Measurement scope: SGLang 1106, MI355X TP4/EP4 C56, official 3600 s with ten warmups per lane, simulated acceptance AL4.05.

Independent EP4 overlay test: ALL_OK; 4 emulated ranks, local per-token/slot outputs bitwise in eager and graph; finalized BF16 relative max error 0.0031–0.0040.

## Environment

[Environment](items/env/environment.md).

## Watch out

The accepted historical benchmark used simulated acceptance and common adapter invalid-response events in both arms; it is a scoped relative comparison. The independent correctness evidence covers the changed operation. Qualify a new production serving result under the actual mission quality contract.

## Feed back

Preserve matched controls, workload and correctness scope.

## Sources

[Selected raw result files and source inventory](../SOURCE.json).

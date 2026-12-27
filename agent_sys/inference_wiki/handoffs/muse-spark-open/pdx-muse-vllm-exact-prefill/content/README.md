# Muse vLLM exact host metadata optimizations

## Purpose

Original r28 exact exthost comparison vs two r24 controls in the 1 TiB host regime. Combined exthost implementation was bit-exact in its source checks.

## Tree position

Original Muse source packup evidence, scoped to the accepted relative comparison.

## Propose reason

The same experiment constraints are required for a meaningful comparison.

## How to run

Run `sh items/command` to validate the saved native AgentX experiment-evidence summary and compare the means on CPU. For a live reproduction, use the saved raw run configurations, environment and applicable output checks.

## Result

Control mean 47,469.35 vs candidate mean 51,516.70 AgentX tok/s/GPU (+8.53%). Measurement scope: vLLM preview on MI355X TP4 C58, 1 TiB CPU host tier, official 3600 s, simulated acceptance AL4.05.

Source confirms exthost bit-exact in its exercised all-SWA path. Original accepted validation true; the 647–651 common simulated adapter invalid events are recorded in raw results.

The source also records two exact C40 screens: 42,378.6 and 42,589.5 vs 40,804.2 tok/s/GPU (+4.12% mean), corroborating the C58 comparison. Two later accepted exact r28-regime observations are retained as context; they supply no separate causal gain.

## Environment

[Environment](items/env/environment.md).

## Watch out

The accepted historical benchmark used simulated acceptance and common adapter invalid-response events in both arms; it is a scoped relative comparison. The independent correctness evidence covers the changed operation. Qualify a new production serving result under the actual mission quality contract.

## Feed back

Preserve matched controls, workload and correctness scope.

## Sources

[Selected raw result files and source inventory](../SOURCE.json).

# Recorded environment

2026-12-14–17 source, MI355X P2/D2 GPUs DP2 TP1, AgentX C1152 ~105 minutes; image `infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1`, vLLM main 899943466 plus PR stack, fused Q RoPE, corrected FP8 combine and decode MoE overlap. [Image recipe and resolved arm configuration](../code/README.md), derived from Infera 3e836a927; exact registry image digest not recorded in selected source. Scored workload uses connector-injected synthetic DSpark golden acceptance (K2, 2.43); separate real-input smoke and accuracy gates.

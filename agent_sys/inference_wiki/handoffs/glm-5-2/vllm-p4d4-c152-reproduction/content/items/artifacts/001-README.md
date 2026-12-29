1: # Stage C: vLLM nightly de7cf7f8 + 12 upstream / fork PRs (C1), node-001, 11-27
2: 
3: Image `infera-vllm:nightly-de7cf7f8-C1` (`docker/Dockerfile.nightly` + `patches/series-C1.txt`, each patch is the verbatim diff of the corresponding PR),
4: kit variant `C1` (`kit/variants/C1.env`), C152, draft 4 (synthetic acceptance 3.33), 3600 s, client InferenceX main d490919c (agentx-harness 1.0.14).
5: 
6: | | C1 (node-001) | a49 replay (node-002, v0.34 + overlay, client 918524ff) |
7: |---|---|---|
8: | tok/s/GPU | **70,672** | 69,682 |
9: | req/s | 4.52 | 4.47 |
10: | Interactivity p50 / p90 | 70.1 / 59.6 | 71.5 / 59.4 |
11: | ITL p50 / p90 (ms) | 14.3 / 16.8 | 14.0 / 16.8 |
12: | TTFT p50 / p90 / mean (s) | 4.78 / 17.5 / 8.36 | 5.18 / 17.4 / 8.40 |
13: | Failed requests | 17 / 18,105 (InvalidInferenceResultError) | 11 |
14: | GSM8K (InferenceX, C152, real acceptance) | 0.9682 | 0.9689 |
15: | AL gate (golden 3.33) | 3.254 (0.977, pass) | — |
16: 
17: Both the nodes and the client versions differ, so this pair only shows that C1 is at the same level as the best cluster A configuration; for a same-node comparison see C1's scoring on node-002 (queued).
18: 
19: ## Repeats (11-28)
20: 
21: | Node | GEM | tok/s/GPU | Interactivity p50 / p90 | ITL p50 / p90 (ms) | TTFT mean (s) | Busiest / mean running count p50 / p90 | Time with a rank's KV > 95% |
22: |---|---|---|---|---|---|---|---|
23: | node-001 (11-27) | 1 | 70,672 | 70.1 / 59.6 | 14.3 / 16.8 | 8.36 | — | — |
24: | node-002 | 1 | 70,209 | 70.2 / 60.1 | 14.2 / 16.6 | 8.36 | 1.18 / 1.36 | 73% |
25: | node-003 (amdgpu 6.16.13) | 0 (peer memory) | 70,647 | 69.7 / 59.3 | 14.3 / 16.9 | 7.97 | 1.19 / 1.38 | 78% |
26: 
27: The maximum difference across the three nodes is 0.7% (mean about 70,500): node differences and the GEM / non-GEM difference are all within 1%.

Variants used for stages B-F and the Pareto sweep (11-27 to 11-30). C0 / C1 / D / E / none had vLLM pick the decode DP
rank (AMD-AGI/Infera#250 + llying-001/vllm#7, both closed 11-30 and reverted on this branch), so they no longer run
as written; F-B0 / F-B1 had the router pick it on the C1 image. Kept so the results directories stay traceable.
The current recipe is `../C2.env` (= F-B0 on an image without #7) and `../mix-tp4.env`.

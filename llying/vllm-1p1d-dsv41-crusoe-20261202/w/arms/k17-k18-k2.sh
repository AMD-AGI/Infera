# k17 (12-03, crusoe) = k18 (k11 + k15) + DSpark draft length 3 -> 2 with the golden AL for k=2 (InferenceX golden_al_distribution
# deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml, thinking_on: 2 -> 2.43). k4 -> k3 (A/140 vs A/110) cut the decode
# time per output token 2.9% (decode-only fit 22.1 + 0.226 -> 21.9 + 0.186 ms x reqs). If the per-request slope keeps scaling with
# tokens (3 -> 2 per request, slope ~0.140), at ~290 requests: 21.9 + 40.6 = 62.5 ms / 2.43 = 25.7 ms per token vs 25.9 (k=3):
# only ~-1%, while the fixed part weighs more -> expected near neutral; screen to measure the slope. Indexer workspace rows
# min(4096, 512 x 3) = 1536 -> a little more decode KV. Gate: GATE=1 + decode num_speculative_tokens 2 / synthetic 2.43.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k18-k11-dmns512.sh
export SPEC_K=2 GOLDEN_AL=2.43

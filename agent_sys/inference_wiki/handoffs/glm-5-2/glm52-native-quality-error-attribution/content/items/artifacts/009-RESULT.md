48: | Configuration | 1,319 questions correct (scoring script) | by numeric equality | hit cap | bad start / garbled |
49: |---|---|---|---|---|
50: | Stock sglang, MXFP4, KV bf16 (`ref-mxfp4-stock`) | 0.973 | 35 wrong | 12 | 0 / 0 |
51: | Stock sglang, **official FP8 weights**, KV bf16 (`ref-fp8-stock`) | 0.967 | 44 wrong | 18 | 0 / 0 |
52: | Stock sglang, MXFP4, **KV fp8_e4m3** (`ref-mxfp4-fp8kv`) | 0.965 | 46 wrong | 20 | 0 / 0 |
53: | Stock sglang, MXFP4, KV bf16, **identical rerun** (`ref-mxfp4-stock-r2`) | 0.966 | 45 wrong | 13 | 0 / 1 (mislabeled: question 213 has the correct answer and coherent reasoning) |
54: | **Ours**: E10 + fix, PD 4+4 production configuration (`arm-B-prod`) | 0.966 | 44 wrong | 16 | 0 / 0 |
55: | **Ours**: E11 + fix, PD 4+4 production configuration (`arm-C-prod`) | 0.969 | | 17 | 0 / 0 |
56: 
57: - **27 questions are wrong in all 4 configurations** (questions 119, 306, 368, 403, 454, 505, etc.), including the stock configuration with official FP8 weights: this is a problem of the model (or of the question labels).
58: - Pairwise "you wrong, I right / I wrong, you right": ours vs the official-FP8 stock 12 / 12, vs the MXFP4 + FP8 KV stock 12 / 10, both symmetric; of the 6 questions wrong only on ours, 5 hit the cap,
59:   while every configuration has about 6 questions that "only it gets wrong". MXFP4 + KV bf16 had the fewest errors in the first pass (vs the other three groups 6 / 15, 4 / 15, 6 / 15); **an identical rerun of the same configuration gives 0.966, 45 wrong,
60:   with 5 / 15 discordant answers versus the first pass**, as large as the asymmetry between it and the other configurations: the first pass was just a favorable draw. Only 74 / 1,319 outputs are verbatim identical between the two passes — at temperature 0,
61:   when the batch composition differs, the kernel reduction order differs with it, and borderline questions flip. **Two runs of the same stock configuration already span 0.966–0.973, and all configurations (0.965–0.973) fall within this range**.
62: - Long-prefix GSM8K (16k padding, 64 questions): stock MXFP4 62/64 (missing the same two questions as our 62–63/64, lemon tree and Meredith), **stock + official FP8 weights 64/64** (lemon tree answered 13,
63:   Meredith answered 104): the tendency on these two questions comes from the MXFP4-quantized weights, not from our stack.

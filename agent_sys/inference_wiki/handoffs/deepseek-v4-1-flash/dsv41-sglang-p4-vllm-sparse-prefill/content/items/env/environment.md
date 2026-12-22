# Recorded environment

2026-11-30, MI355X, SGLang 6be0d75ae; vLLM source 7a62ca066 as reference, AITER 0.1.29 vendored kernel, Triton 3.8.0; fixed prefill ISL 16384/rank, TP2 DPA2 EP1 A4W4. The later GSM8K-200 ran through the router on a P2D2 serving stack whose engines all ran with `SGLANG_SIMULATE_ACC_LEN=3.51`, `SGLANG_SIMULATE_ACC_METHOD=match-expected` and `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`; it is a simulated-acceptance probe, not a native-acceptance gate.

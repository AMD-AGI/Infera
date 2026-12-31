20: | 10 | fork#16 | Ours | Stacked on #15: packs the 4 all-gathers per MoE layer into 1 | Unchanged (bitwise identical) | v0.34 +0.7% (median step 39.0 → 38.0 ms) | +564 | **6 (new kernel, review closely)** | Open after #15 is merged |
21: | 11 | fork#17 | Ours | Exact Triton top-k for DSA indexer decode | Selected values unchanged (which one is picked on ties may differ) | v0.34 +1.4% (per call 105–186 → about 70 µs); exact row by row on 7.16M rows of production data | +709 / −9 | **7 (new kernel, largest, review closely)** | Open an upstream PR; first add a single-item A/B on nightly |
22: 
23: Not in the image: fork#7 (KV weight for vLLM-internal DP balancing) was closed on 11-30; the decode DP rank is chosen by Infera routing.
24: 
25: ### Shared validation (all 11 patches together; C1 series = this table + #7, which does not take effect)
26: 
27: - Unit tests (C1 image, 1 × MI355X): 77 pass in the three new test files of #15–#17; `test_naive_dp_ep_dbo.py` 10, `test_rocm_paged_mxfp4_indexer.py` 55,
28:   `test_rocm_aiter_mla_sparse_metadata_sync.py` 83 pass (the same files also all pass on the original nightly).
29: - End to end: GLM-5.2-MXFP4 P4D4 (prefill TP1 × PP4, decode DP4, MTP 4), InferenceX AgentX C152, 3600 s, four runs 70,672 / 70,209 / 70,647 / 70,122 tok/s/GPU,
30:   maximum difference 0.8%, flat versus the best configuration of v0.34 + overlay on cluster A (71,061).
31: - Accuracy (InferenceX eval, real acceptance, C152): full GSM8K 0.9682 / 0.9719 (threshold 0.90); AL gate 3.254 / golden 3.33 (0.977, pass).
32: - Image of the 11-30 Infera PR (#7 removed): all 11 patches apply, and the related unit tests in the image pass; for the end-to-end re-verification see that PR.
33: 
34: **Gap (to be filled before going upstream)**: the single-item gains of #15 / #16 / #17 were measured on the v0.34 overlay version; on nightly only the combined effect was measured, with no per-item A/B;
35: upstream reviewers will most likely ask for single-item data (one on / off pair per PR, same node, same image; one C152 run each is enough).

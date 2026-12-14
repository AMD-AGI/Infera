# Recorded environment

Evidence window in UTC: 2026-11-22 through 2026-11-23.

- Model: Muse Spark Open 816B-A42B MXFP4.
- Shape: vLLM, one aggregated TP4/EP4 instance on 4 MI355X GPUs.
- Image: `vllm/vllm-openai-rocm@sha256:f049ae6061c2fbc180f441146daceea2ba1b980149eb8e887998412bd227b04e`.
- Trace: `semianalysisai/cc-traces-weka-062126`.
- vLLM 7c3a9302f plus ROCm preview to 2ce439e, AITER 0.1.29, DSpark ffc3eb50, synthetic acceptance 4.05. Use the run manifest image identity because the client image label was stale.
- Source kit: `historical-archive/environment.md-7e90218a5143` in the original experiment archive.

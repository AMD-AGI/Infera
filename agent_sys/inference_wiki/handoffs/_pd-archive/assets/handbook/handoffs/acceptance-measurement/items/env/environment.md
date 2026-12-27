# Environment (placeholder form)

## Hardware
- 8-GPU AMD Instinct MI355X (gfx950, 288 GiB HBM per GPU) servers, one RDMA NIC per GPU.
- PD runs: prefill leg on `<prefill-node>`, decode leg on `<decode-node>` (or both legs on one `<tuning-node>`,
  prefill GPU0-3 / decode GPU4-7), KV over Mooncake (RDMA cross-node, HIP IPC same-node).
- Offline real-acceptance measurement (K5 vs K3): ONE 4-GPU colocated server on a separate `<tuning-node>`, no PD.

## Model and speculative decoding
- GLM-5.2 MXFP4 (MoE + DSA sparse attention + one NextN MTP layer used as the EAGLE draft), fp8_e4m3 KV cache.
- EAGLE topk 1. K5 = `--speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6`
  ("EAGLE 5/1/6"); K3 = 3/1/4. Draft in bf16 for the offline measurement; the throughput stack later used an FP8 draft.

## Deployments whose acceptance is quoted here
| label (first use) | shape | software | acceptance mode |
|---|---|---|---|
| realacc C40 = first real-acceptance AgentX run (2026-09-18) | 1P1D P4D4 cross-node, TP4/DP4 DPA both legs, decode `--disable-custom-all-reduce`, `index_share_for_mtp_iteration=false`, HiCache off, max-running 64, mem 0.85, tilelang DSA | SGLang 0.5.19.dev20260917+ga9fb1c3238 based `${IMAGE}` + DSA patch set + NextN shared-experts-fusion fix | real |
| R03-R07 = garbled-decode root-cause rounds (2026-09-18) | same P4D4 shape, 16- or 8-request temperature-0 probes | same v0.5.19 base | real |
| P8D8 probe (2026-09-18) | 1P1D P8D8 cross-node, TP8/DP8 DPA, custom AR on, index_share default (true), prefill HiCache on | same v0.5.19 base | real |
| same-node P4D4 C40 (2026-09-22) | prefill GPU0-3 / decode GPU4-7, TP4/DP4 DPA both legs, EAGLE 5/1/6, mem 0.85 | same v0.5.19 base | simulated 3.61 |
| ofs0 = a v0.5.21 OffloaderV2 tuning round (2026-10-14) | P4D4 DPA4 decode, EAGLE 5/1/6 | SGLang 0.5.21.dev20261008+g11b1fb21de based `${IMAGE}` | simulated 3.61 |
| ppda1 / ppda2 = PP4 prefill + DPA4 decode at C80 (2026-10-23); ppda2 adds a kernel team's decode kernels | PP4xTP1 prefill, TP4/DP4 DPA decode (mem 0.95, max-running 96, graph 64) | SGLang v0.5.22-based `${IMAGE}` + local patches | simulated 3.61 |
| offline K5/K3 (2026-10-26) | single TP4/DP4 DPA server, triton DSA, bf16 draft, `--disable-custom-all-reduce`, no fused qk-norm-rope / aiter AR fusion, index_share true, mem 0.85, graph max bs 64, max-running 256, chunk 32768 | SGLang v0.5.22-based `${IMAGE}` + local patches | real |
| teammate's PP4 / DCP4 correctness runs (2026-10-21/22, second-hand) | TP4/DPA or PP4 prefill with MTP args (with/without HiCache) -> TP4 or TP8 DPA decode, or TP4 DCP4 decode; GSM8K 1,319 questions at 64-way | SGLang v0.5.21 / v0.5.22-based images | real |
| llr runs = the 4+4 tuning series (llr24 K5 / llr27 K3, 2026-10-26) | PP4xTP1 prefill -> TP4/DP4 DPA decode | SGLang v0.5.22-based `${IMAGE}` + a kernel team's decode overlay | simulated 3.61 (K5) / 2.99 (K3) |

## Client / workload
- AgentX = InferenceX agentic-coding trace replay (trace set cc-traces-weka-062126) through AIPerf. The trace holds
  no text: AIPerf synthesizes prompt content from a Shakespeare filler corpus keyed by hash ids, and sends
  `max_tokens = recorded output length` with `ignore_eos`.
- Offline acceptance request sets: 40 AgentX-like synthetic requests (2k-100k token prompts, max_tokens <= 1024,
  ignore_eos) and 16 real coding requests (real source files + coding task, max_tokens 1024, EOS allowed).

## Metrics read
- `/metrics`: `sglang:spec_accept_length` (gauge; "accepted drafts + bonus token per forward"),
  `sglang:spec_accept_rate` (gauge; "accepted drafts / proposed drafts"), `sglang:spec_verify_calls_total`,
  `sglang:num_running_reqs`, per `dp_rank` label.
- decode log: `Decode batch, #running-req: N, ... accept len: X, accept rate: Y, ...`.
- per request (offline): `sglext.spec_tokens_details.spec_verify_ct` and `spec_correct_drafts_histogram`
  returned when the request carries `return_spec_tokens_details: true`.

## Not recorded here
ROCm / driver versions are those baked into each `${IMAGE}`; they were not varied by this method.

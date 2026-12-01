# Q7: MTP (speculative decoding) config and simulated acceptance length, vLLM reference vs SGLang

Date 2026-11-30. All evidence first-hand (files read via spur_remote.sh on the crusoe login node, or local source).
Paths: L = /shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544,
R = /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s12-v3037r20-base-c768f, SGL = debug/sgl6be/python/sglang (image source 6be0d75),
V = yihou/dsv41_vllm_pd_20261119/source/vllm.

## Answer
Matched. Same drafter family (DSpark), 5 draft tokens per step (verify window 6), one draft step, simulated mean
acceptance length target 3.51 on decode, same two-point {3,4} distribution. Achieved decode acceptance length:
vLLM 3.501 (token-weighted, steady state); SGLang 3.508 (server.log mean) / 3.547 (gauge mean of non-zero samples).
Difference <= +0.2% by server.log, <= +1.3% by gauges. Not a throughput-relevant gap.

## Side-by-side

| item | vLLM ref (decode) | SGLang s12-v3037r20-base-c768f (decode) |
|---|---|---|
| method | `"method":"dspark"` (L/decode.cmd) | `--speculative-algorithm DSPARK` (R/d0/cmd.txt) |
| draft tokens | `"num_speculative_tokens":5` | `--speculative-dspark-block-size 5`; gamma+1=6 verify window (SGL/srt/arg_groups/speculative_hook.py:833-858); gauge spec_num_draft_tokens=6 |
| steps | single dspark block (no step knob) | gauge spec_num_steps=1 |
| topk | n/a | no --speculative-eagle-topk passed |
| simulated acceptance | `"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51` | env `SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` (R/s3_pd_lib.sh:99-100, passed as docker -e at :170) |
| draft sampling | `"draft_sample_method":"probabilistic"` | SGLANG_SIMULATE_ACC_GREEDY not set (default False, SGL/srt/environ.py:549) |
| adaptive verification | `"enable_adaptive_verification":false` | not set |
| achieved accept len | 3.501 | 3.508 (log) / 3.547 (gauge) |
| achieved accept rate | 50.2% (log) | 0.51 (log), gauge 0.5095 |

Prefill side: vLLM prefill.cmd uses `"rejection_sample_method":"block"` (no synthetic) with the same dspark/5;
SGLang p0 uses the same DSPARK/5 flags and the same envs. Prefill gauges spec_* are all 0 on port 6100 (prefill does not
run decode steps). Not relevant to decode acceptance.

## Distribution equivalence (code)
- vLLM: V/vllm/config/speculative.py:692-700 `_acceptance_length_to_rates` -> for 3.51, n=5: rates [1,1,0.51,0,0]
  (minimum-variance: accepted length is 3 or 4, P(4)=0.51). Applied at :2016-2023 when method is synthetic.
  Log confirms: "Per-position acceptance rate: 1.000, 1.000, 0.509, 0.000, 0.000" (L/decode.log, 11-24 18:07:55).
- SGLang: SGL/srt/speculative/spec_utils.py:566-583 "match-expected": lower=3, upper=4, P(upper)=0.51. Same distribution.
- SGLang accept length metric = accepted tokens / forward count, including the bonus token
  (SGL/srt/managers/scheduler_components/metrics_reporter.py:966); accept rate = correct drafts / (fwd * (num_draft_tokens-1)).
  vLLM "Mean acceptance length" = 1 + accepted/num_drafts (checked: 1+5*Accepted/Drafted reproduces the logged 3.51).
  Both include the bonus token -> directly comparable.

## Achieved numbers (how computed)
- vLLM: L/decode.log has 569 "SpecDecoding metrics" lines; 361 with Drafted > 50k (steady load, 11-24 17:08:05..18:08:05).
  Token-weighted 1+5*sum(Accepted)/sum(Drafted) = 3.5007; per-line min/max 3.48/3.51.
  Example line: `Mean acceptance length: 3.51, ... Accepted: 98358 tokens, Drafted: 196025 tokens, ... Per-position acceptance rate: 1.000, 1.000, 0.509, 0.000, 0.000, Avg Draft acceptance rate: 50.2%`
- SGLang: measurement window from R/point-*.log: client start 2026-11-29T23:52:35Z, exit 2026-11-30T00:50:35Z.
  - R/d0/server.log: 3526 "Decode batch ... accept len" lines in window; mean 3.5083, running-req-weighted 3.5085.
    Example: `Decode batch, #running-req: 1, ... accept len: 3.55, accept rate: 0.51`.
  - R/gauges.txt port 6200, in window: spec_accept_length 2700 samples, mean 3.3897 incl. zeros, 3.5473 over 2580
    non-zero samples (max 3.751); spec_accept_rate non-zero mean 0.5095; spec_num_draft_tokens 6; spec_num_steps 1.
  - Why the gauge non-zero mean (3.547) sits above the log mean (3.508): not established (gauge is a per-rank snapshot of
    the last logging interval; sampling vs interval weighting not checked).

## Caveats
- SGLang env values are read from the kit copy archived in the run dir (R/s3_pd_lib.sh), not from `docker inspect` of the
  live container (cmd.txt holds only the launch command; envs are passed via `-e` at s3_pd_lib.sh:170). The achieved
  3.51 acceptance length is consistent with the env being active.
- SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token (SGLang) vs vLLM synthetic with probabilistic draft sampling: both keep
  real draft compute and only force the accept count; whether the emitted token identities differ in a way that affects
  downstream cost (e.g. output length / stop behaviour) is not established.
- SGLang c768 on P4D4 vs vLLM c640 on 1P1D DP2+DP2 differ in shape; this file only compares MTP settings.

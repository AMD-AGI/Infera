# PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed)

Successful correction of stale MTP launch settings.

What it is: a pitfall of prefill/decode (PD) disaggregation with speculative decoding (EAGLE / NextN MTP). In SGLang PD the prefill and decode are separate servers. If only the decode is started with `--speculative-algorithm EAGLE ...`, the prefill has no NextN (draft) layer and no draft KV pool, so the KV transfer carries no draft-layer KV, no draft DSA index-K and no draft seed (top-k / hidden state / DSA top-k seed). Nothing errors. The decode's draft layer then reads whatever its pool rows held for the prompt positions (zeros in a fresh process, stale rows of earlier requests later), and the first draft step of every new request has no seed and runs eager. The fix is to give the prefill the same EAGLE flags as the decode ("prefill MTP", called "mode S" in the DCP design notes; without it = "mode N").

When it applies: any PD deployment where the decode runs a draft model that consumes per-token state the prefill is supposed to produce (MTP/NextN, EAGLE heads, DSA indexer keys of the draft layer). It shows up as (a) a decode that is slow when fresh and gets "faster" as it runs ("cold/warm drift"), (b) a low real acceptance length, (c) eager draft steps that the server log does not report. It is invisible to throughput benchmarks that force the acceptance length (`SGLANG_SIMULATE_ACC_LEN`), except through its timing effects.

## Source and conditions

Original recorded handoff: `prefill-mtp-seed`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| a5-pmtp vs a4-spf (teammate, fresh decode, prefill MTP on vs off) | 34582 | 33,793 |

## Procedure

Knobs (SGLang server args; exact values used on GLM-5.2):

| Where | Knob | Value on GLM-5.2 |
|---|---|---|
| prefill | `--speculative-algorithm EAGLE` | same as decode |
| prefill | `--speculative-num-steps` / `--speculative-eagle-topk` / `--speculative-num-draft-tokens` | 5 / 1 / 6 (K5 stacks); 3 / 1 / 4 (K3 stacks, llr27 and later; set on both legs) |
| prefill | `--max-running-requests` | set it explicitly (code read: with EAGLE the prefill is otherwise capped at 48); ours 64 |
| prefill (PP4 x TP1) | `SGLANG_PP_LAYER_PARTITION` | `20,20,20,18`: the last stage also holds the LM head and the NextN layer |
| decode | `SGLANG_SIMULATE_ACC_LEN` (+ `_METHOD=match-expected`, `_TOKEN_MODE=real-draft-token`) | perf runs only; 3.61 (K5) / 2.99 (K3). Never use for correctness. |
| decode, DCP only (diagnostic) | `SGLANG_DSA_DCP_PD_DROP_MTP_SEED=1` | A/B switch that drops the prefill's top-k seed (local, not filed, never run in a scored round) |
| our harness | `DCPX_PMTP=1` (exports `PREFILL_MTP=1`) | appends the decode's spec flags to `PREFILL_EXTRA_ARGS` |

Procedure (guidance, not a checklist to complete line by line; `items/command` has the commands). The minimum bar is
steps 1-4 plus one fresh-decode measurement; polishing the rest for its own sake is a waste of tokens and GPU hours.

1. Analyze first (cheap, no GPU run): read `speculative_algorithm` from both servers (`/get_server_info`). If the decode
   has EAGLE and the prefill has `None`, you are in mode N. On a new model or engine version, also do the code read and
   upstream search listed in `## Open directions` before spending GPU hours; it usually decides whether a throughput
   A/B is needed at all (this change is a correctness setting).
2. Copy every speculative flag of the decode to the prefill (algorithm, steps, top-k, draft tokens, draft model path and
   any draft-precision env such as a draft-MoE quantization switch). Set the prefill `--max-running-requests`.
   For a PP prefill, give the last stage fewer layers (it now hosts the NextN layer).
3. Update your harness: an audit that expects the prefill to have no speculative algorithm will trip on the change
   (ours did twice: the live-config audit and the AgentX env check).
4. Check the transfer carries the draft: the prefill log memory/pool lines (one more layer; on GLM-5.2 the DCP pack
   buffer went from 4 x 351.0 MB to 4 x 355.5 MB at chunk 8192 = 79 instead of 78 entries x 576 B/token). No
   "item length mismatch" / "state component count mismatch" / "Rejecting state transfers" lines.
5. Measure on a FRESH decode (first round after restart), because mode N only hurts while the pool is clean:
   decode step time at matched busiest-rank load (@6, @8 running), the draft-path top-k kernel time per call from a
   short profile, and round 1 vs round 2 drift. Optionally count eager draft steps (they are not in the log).
6. If the code read leaves the draft/seed path in doubt, measure real acceptance once (no `SGLANG_SIMULATE_ACC_LEN`, temperature 0, long prompts, mode N vs mode S on the
   same decode). The design notes predict a lower accept length for mode N on long prompts; no paired A/B exists in
   our data (see Result), so treat it as the check to run, not a known outcome.
7. Decision rule: keep prefill MTP whenever the decode runs MTP. It is the configuration of the InferenceX multi-node
   recipes and the only one where the draft sees the prompt. Do not "fix" the cold effect by pre-warming the pool,
   initializing the pool to non-zero values, or making the top-k kernel tolerate ties: those keep the draft reading
   wrong data. Recover the prefill cost elsewhere (prefill mem fraction, prefill kernels, prefill balance).

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.

# PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:mtp` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What it is: a pitfall of prefill/decode (PD) disaggregation with speculative decoding (EAGLE / NextN MTP). In SGLang PD the prefill and decode are separate servers. If only the decode is started with `--speculative-algorithm EAGLE ...`, the prefill has no NextN (draft) layer and no draft KV pool, so the KV transfer carries no draft-layer KV, no draft DSA index-K and no draft seed (top-k / hidden state / DSA top-k seed). Nothing errors. The decode's draft layer then reads whatever its pool rows held for the prompt positions (zeros in a fresh process, stale rows of earlier requests later), and the first draft step of every new request has no seed and runs eager. The fix is to give the prefill the same EAGLE flags as the decode ("prefill MTP", called "mode S" in the DCP design notes; without it = "mode N").

When it applies: any PD deployment where the decode runs a draft model that consumes per-token state the prefill is supposed to produce (MTP/NextN, EAGLE heads, DSA indexer keys of the draft layer). It shows up as (a) a decode that is slow when fresh and gets "faster" as it runs ("cold/warm drift"), (b) a low real acceptance length, (c) eager draft steps that the server log does not report. It is invisible to throughput benchmarks that force the acceptance length (`SGLANG_SIMULATE_ACC_LEN`), except through its timing effects.

Successful correction of stale MTP launch settings.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/items/env/environment.md)

## Results

- **a5-pmtp vs a4-spf (teammate, fresh decode, prefill MTP on vs off)** — 34582 (reference: 33,793).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/items/command)

## Limitations

Successful correction of stale MTP launch settings.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/README.md)

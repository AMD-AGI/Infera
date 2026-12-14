# Decode radix under MTP: opt-in patches (a teammate's, 2026-09-24)

These patches are needed only on SGLang bases whose PD argument hook rejects
`--disaggregation-decode-enable-radix-cache` together with any speculative algorithm. That covers the v0.5.19 base
`a9fb1c3238` and v0.5.21 `11b1fb21de` (code read). Patch 01 was written against `a9fb1c3238`; a clean apply on
v0.5.21 was not checked. It does not apply as-is to sglang main after #40263 (teammate's upstream-status note).
- On the v0.5.22-based image (SGLang `e9b22a0818`) the check accepts EAGLE natively (code read). Infera PR #210 notes
  the opt-in patch is a no-op there.
- On stock bases the rejection came with sglang #19746, with no stated rationale. Upstream sglang #40857 (merged to
  main 2026-10-14) allows EAGLE/EAGLE3 and fixes the SWA double-ownership bug; on bases after that merge this patch is
  not needed for EAGLE/EAGLE3.

## 01-sglang-decode-radix-allow-eagle.patch (SGLang `arg_groups/pd_disaggregation_hook.py`)

- **What.** `_decode_radix_spec_allowed()` returns True only when all three hold:
  - `SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1`;
  - the upper-cased algorithm is in (EAGLE, NEXTN);
  - `speculative_eagle_topk == 1`.

  Otherwise the original ValueError stands. On allow it logs an EXPERIMENTAL warning.
- **Why topk 1.** With a chain draft the accepted tokens are a prefix of the draft slots, so the committed KV that the
  radix tree inserts is contiguous.
- **Why NEXTN is listed.** The PD hook sees the raw CLI value before NEXTN->EAGLE normalization.
- **Caveat.** There is no SWA guard. With the env set, hybrid-SWA models would be allowed and would hit the bug that
  #40857 fixes.

## 02-infera-decode-radix-spec-opt-in.patch (Infera `infera/engine/sglang/args.py` + tests)

- **What.** With KV events on the decode and the mooncake backend, Infera already appends the radix flag to the decode
  leg. Under speculative decoding it used to skip the flag silently: the decode got a chunk cache and routing ran on
  the prefill view. The patch appends the flag under spec decoding only when the same env is 1.
- A model-level rejection (e.g. Mamba/SSM) still wins.

## Harness change (patch 03, not copied: it carries the teammate's local paths)

- `DECODE_KV_AWARE=1` adds `--enable-kv-events --kv-events on --kv-events-bind tcp://0.0.0.0:<port> --kv-snapshot-port
  <port>` to the decode leg.
- With `DECODE_MTP=1` it also passes `-e SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1` to the decode container.
- The old harness hard-coded `--no-enable-kv-events --kv-events off` on the decode.

## How to apply

1. Apply 01 to the SGLang tree in the image, and 02 to the Infera tree.
2. Set the env on the decode container only.
3. Verify in the decode log that three EXPERIMENTAL lines appear (spec + radix, DP attention, decode radix enabled) and
   that "KV cache is forced as chunk cache" no longer appears.
4. Verify that `server_info` shows `disaggregation_decode_enable_radix_cache=true` and `disable_radix_cache=false`.
5. Run a real-acceptance gate: the multi-turn prefix probe plus GSM8K with fixed few-shot. The teammate's results were
   0.9682 (random few-shot) and 0.9757 (fixed few-shot, 95.1 % of requests reused a decode prefix).

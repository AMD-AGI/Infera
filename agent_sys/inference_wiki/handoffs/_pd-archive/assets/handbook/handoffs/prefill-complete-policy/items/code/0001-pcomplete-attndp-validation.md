# 0001 - prefill_complete validation reads the effective attention-DP width

What: in `_validate_prefill_complete` (`srt/arg_groups/pd_disaggregation_hook.py`, line 213 in the
`0.5.21.dev20261008+g11b1fb21de` build), compute the attention-DP width from `cfg.attn_dp_size` when it is > 1, falling
back to the old `cfg.dp_size if cfg.enable_dp_attention else 1`.

Why: `handle_deprecated_dp_attention` (`parallel_hook.py:36-57`) runs earlier in the resolution pipeline and turns
`--dp-size 4 --enable-dp-attention` into `attn_dp_size=4, dp_size=1, enable_dp_attention=False`. The old expression then
yields 1, `tp_size (4) != 1`, and startup fails with "does not yet support attention tensor parallelism greater than one"
although attention TP is 1. Every TP>1 attention-DP deployment using the deprecated spelling hits it (seen with DP4 and DP8).
The new spelling `--attn-dp-size N` is expected to fail the same way [inferred from code, not run].

How applied: runtime read-only bind mount of the patched file over the image file on BOTH legs (the validation runs on
both roles); no image rebuild. Round pc48 (stock) died at startup; pc48b (patched) came up with the policy live on both
legs. Runtime peer checks in `common/conn.py` (decode marks a request Failed if the peer has attention TP != 1) read the
resolved fields; no request failed for that reason in pc48b.

Upstream form (proposed, simpler): `attn_dp_size = cfg.attn_dp_size` (authoritative after the rewrite for both spellings).
Status: the same line was still on sglang main at `536d0653` (2026-10-14); an external open PR #45337 carries the fix and
argument-resolution tests (as of 2026-10-27); our startup evidence was posted there.

Note: the fix only makes the policy start; the policy itself was not a throughput win on GLM-5.2 (see README).

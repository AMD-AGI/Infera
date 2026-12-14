# pp-hidden-size.patch — read the hidden size from config on non-first PP stages

What: `python/sglang/srt/models/deepseek_v2.py` (DeepseekV2Model constructor; GLM-5.2 runs on this class), two hunks
that replace `self.embed_tokens.embedding_dim` with `config.hidden_size`. They sit in the aiter gfx95 MoE
buffer-sizing branch (`_use_aiter_gfx95 and config.n_routed_experts == 256 and ... == 7168`).

Why: on a pipeline stage that does not own the embedding, `embed_tokens` is a `PPMissingLayer` and has no
`embedding_dim`. Evaluating the condition raised AttributeError at model construction on non-first stages, so a PP4
prefill could not start. The embedding dimension is the hidden size, so the change keeps the semantics. A teammate's
note says GLM-5.2's hidden size is 6144, so the branch body is not entered and the fix only removes the attribute
access (not re-verified here).

How: base = sglang overlay commit 93034eba91 (v0.5.22 dev); the commit is ab7a898b77. Two delivery options were used:
- apply to the image's sglang tree (`patch -p1` from the sglang repo root), or
- build a patched copy of the image's own `deepseek_v2.py` and bind-mount it read-only over
  `/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v2.py` in the **prefill** container only (the teammate kit
  does this). Build the copy from the exact image you run: on another build the hunks applied at a +3 line offset.

Upstream status (patch inventory, 2026-10-27): sglang main still had the same attribute reads
(`deepseek_v2.py:3013,3048` at that time). An earlier upstream PR with the same change (#34465) was closed unmerged.
Our PR was not filed (attribution hold: the teammate kit had the identical change first).

For a new model: grep the model file for attributes of first-stage-only modules (`embed_tokens`) and last-stage-only
modules (`lm_head`, `norm`) that are read on every stage, especially in kernel- or hardware-gated branches. Read such
sizes from the config.

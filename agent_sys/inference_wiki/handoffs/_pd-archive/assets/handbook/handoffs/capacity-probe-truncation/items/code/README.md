# Code: synthetic expert truncation patches (non-faithful by design)

Both patches are unified diffs against the SGLang sources of `${IMAGE}` (SGLang v0.5.21-based ROCm image; the
expert8 patch was written on v0.5.19 and applied cleanly to v0.5.21 with hunk offsets deepseek_v2 +92, loader +17,
topk +189). Module names, the config marker key and the log tag were renamed from the originals for
desensitization (`synthetic_expert8`, `synthetic_keep_experts`, `SYNTHETIC_EXPERT8`, `SYNTHETIC_EXPERTN`); the logic
is unchanged. They were applied as read-only bind mounts on ONE leg's container; the image was not rebuilt.

## 01-expert8-synthetic.patch (runs x8p, x8pc, x8d2; also the 2026-09 8-expert runs)
- What: keep routed experts 0..7 of every MoE layer (target and NextN/MTP draft), slice router `gate.weight` and
  `e_score_correction_bias` to 8 rows, route every token to all 8 (`route_all_eight`: sigmoid weights, optional
  renormalize, ids 0..7; `topk.py` bypass applies `routed_scaling_factor`).
- Files: new `models/synthetic_expert8.py`; `models/deepseek_v2.py` (hook in `DeepseekV2MoE.__init__` after `TopK`);
  `model_loader/loader.py` (filtered safetensors iterator, names filtered before `get_tensor`); `layers/moe/topk.py`.
- Why: free MoE weight HBM on one leg so that leg's KV pool grows, keeping attention/KV geometry (and therefore PD KV
  transfer layout) identical to the real model.
- How: overlay `config.json` (`config.expert8.overlay.md`) mounted over `${MODEL_DIR}/config.json` on that leg; flags
  `--ep-size 4 --disable-shared-experts-fusion --max-total-tokens <cap>` on that leg. The patch asserts
  `n_routed_experts == num_experts_per_tok == 8`, `n_group == topk_group == 1`, sigmoid scoring, and refuses fused
  shared experts and hash routing. Without the config marker it is inert.
- Note: an older target-only variant drops the MTP layer and raises on the draft (cannot run with MTP); this file is
  the nextn-capable variant.
- Verify: one log line per MoE layer `SYNTHETIC_EXPERT8 role=target|draft layer=... routed=8 topk=8 ep=4 local=2`
  (GLM-5.2: 304 on a prefill leg, 312 on a decode leg incl. 8 `role=draft`), and the loader summary
  `loaded=... skipped=... retained_bytes=...`.

## 02-expertn-truncation.patch (run x128p)
- What: keep experts 0..N-1 (N = 128 here), slice gate + correction bias to N rows; routing is the model's own
  sigmoid top-8 over N (no custom routing). New module + one loader hunk after
  `use_safetensors = resolved_source.use_safetensors`.
- How: overlay `config.json` with `n_routed_experts: 128`, `synthetic_keep_experts: 128`; EP unchanged (1);
  `--disable-shared-experts-fusion` (SGLang fuses shared experts only for 256/384 routed experts). The hook refuses the
  draft model, so prefill-only. No KV cap.
- Verify: `SYNTHETIC_EXPERTN keep=128 checkpoint loaded=... skipped=...`.
- Caveat: both x128p benches had 180 `InvalidInferenceResultError` (empty content); not investigated.

## For a new model
Find the real MoE class the model uses (trace inheritance; GLM-5.2's class is a thin `DeepseekV2ForCausalLM`
subclass), filter in the weight iterator (never materialize discarded tensors), slice every router tensor whose first
dimension is the expert count, and keep every attention / KV / indexer tensor untouched.

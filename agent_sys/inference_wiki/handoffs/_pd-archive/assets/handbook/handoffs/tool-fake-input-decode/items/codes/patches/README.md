# Patches used by the fake-input decode tool (GLM-5.2, SGLang 402df1e1)
All patches target SGLang commit `402df1e1e453e1e85ec0f5ac4052d36598cc691a` (a teammate's GLM-5.2 dev fork).
They were applied as READ-ONLY full-file bind mounts over the pinned image (`-v fixed.py:/sglang/python/...:ro`),
never baked into the image and never committed upstream. The three `fake_*.patch` files are guarded on
`disaggregation_mode == "decode" and disaggregation_transfer_backend == "fake"` (or narrower), so a real PD
decode leg is unchanged by them. The DP-attention veto fix is NOT fake-guarded: once its module is mounted it acts
on any server with DP attention > 1 and IndexShare seeding, and its in-file default is `allreduce` (the launcher
sets `DPA_MTP_FIX=seedoff`). The room fix is client-side only.

| File | Target module | Needed when | Symptom without it | Evidence |
|---|---|---|---|---|
| `fake_proposal.patch` | `srt/speculative/eagle_disaggregation.py` | EAGLE/MTP + ROCm rejection sampling (ROCm default) | first draft step: `torch.stack` on `None` (no first draft distribution in the fake handoff), crash at round r02 | 4 CPU cases: original 2 fail / 2 pass, patched 4 pass; r03 starts and one long input passes |
| `fake_index_elision.patch` | `srt/mem_cache/kv_cache_configurator.py` | DSA model whose later layers reuse an earlier layer's indexer top-k | decode allocates index-K for all 78 target layers instead of the 21 indexer layers (57 redundant layers, about 28 GiB/rank); 16 x 289652-token contexts do not fit | measured bytes per token: 55,932 to 48,408, pool 4034496 -> 4661568 tokens at mem 0.96; 72-case truth table |
| `fake_topk_domain.patch` | `srt/layers/attention/dsa/utils.py` | gfx950 fused indexer + PD index-share path | GPU memory fault at c16 long context (r07 bounds check: index max 2603590 vs logical table width 289653) | 48 cases (3 modes x 2 backends x 2 seed x 2 flag x 2 remap; early prose said 96, wrong); r08 16 long requests pass, r09 formal run passes |
| `dpa_mtp_draft_graph_veto.excerpt.py.txt` | `srt/speculative/eagle_worker_v2.py` | DP attention + EAGLE on a decode-mode server whose handoff carries no indexer top-k | DP group wedges on the first request even at concurrency 1 (no traceback; idle ranks 100 % util at about 330 W of a 1400 W cap) | same-node control r22 (fix off) hangs, r21 (fix on) 128/128 |
| `client_fake_room.excerpt.py.txt` | `sglang/benchmark/serving.py` (CLIENT, not the server) | DP attention on the fake server | constant `bootstrap_room=0` puts every request on one DP rank -> collectives never match -> wedge | of 16 warmup requests only DP1 and DP2 ever ran a batch before the fix |

Original env var names carried a personal prefix; they are renamed here to `DPA_MTP_FIX` and `FAKE_DP_SIZE`
(logic unchanged). The `.excerpt.py.txt` files contain only the changed hunks with their surrounding lines, not
the full 69 KB / 108 KB modules.

Patch #2 changes the decode memory layout versus real PD (index-K elided), so fake results do not prove real-PD
memory fit or the IndexShare-on path. Diagnostic variants used during bring-up (synchronizing / bounds-checking
copies of `dsa_backend.py`, `AMD_SERIALIZE_KERNEL`, `HIP_LAUNCH_BLOCKING`) were kept in separate launchers and
are NOT part of the measurement configuration.

For a new model: patches #1 and #3 are specific to EAGLE-with-rejection-sampling and DSA fused top-k; patch #2
is specific to DSA index-K sharing. Expect a different set of "the fake handoff leaves field X empty" fixes;
read `srt/disaggregation/utils.py` (what the fake handoff fills: zeros / None) and the model's speculative and
attention metadata consumers first.

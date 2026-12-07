# Patch ↔ upstream status

Every patch under `deploy/docker/patches/`, and where it stands relative to the
project it patches. Kept here so "why do we still carry this?" has one answer
per row, and so a patch that upstream has since merged gets dropped instead of
quietly outliving its reason.

**PR states and pinned source re-verified on 2026-09-02**, when the sglang mi35x
base moved to v0.5.18. The DSA, PD, Responses and ROCm defects below were checked
directly in image digest `sha256:6d68cd19206716cb3f1e31e2ad89cd0852d7ae614a792773c30a4277f8955c72`;
an anchor drift is recorded as a re-cut, not mistaken for an upstream fix.
State drifts; re-check before relying on a row. `gh search`
matches titles and bodies, **not diff content**, so "no upstream PR" means "none
found by search", not "none exists" — where a row could be checked by reading
upstream source instead, it says so.

## v0.5.22 — what `Dockerfile.sglang` bakes on its current base

Re-verified on 2026-10-19 against `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`
(`0.5.22.dev20261018+g8dee3f6bdb`): every patch below was applied in a throwaway
container of that base, and upstream fixes were checked in its source. The
sections further down describe the v0.5.16/v0.5.18 recipes
(`Dockerfile.sglang.gfx942`, `Dockerfile.sglang.glm53`), which keep using the
top-level patch files.

| patch | on v0.5.22 | evidence |
|---|---|---|
| `sglang_dsa/patch_dsa_indexer_hip_dp_padded_rows.py` | baked | anchors loosened for v0.5.19 also hold here |
| `sglang_dsa/dsa_dp_sync.diff` | baked | applies at an offset, `--fuzz=0` |
| `sglang_dsa/v0522/dsa_page_table_rows.diff` | baked, re-cut | `transform_index.py:289` still asserts equal rows |
| draft-graph DP vote | upstream, asserted | `dp_attn.py` `_spec_input_cuda_graph_compatible` |
| GLM NextN `fused_shared_experts_architecture` | upstream, asserted | `glm4_moe.py` NextN class body |
| `sglang_disagg/v0522/patch_prefill_nonfinal_chunk_wait_event.py` | baked | upstream consumer present, non-final overlap send records no event |
| `sglang_disagg/patch_mooncake_early_send_wait_event.py` | not baked | `conn.py` half upstream (sglang#41395) |
| `sglang_disagg/patch_responses_pd_bootstrap.py` | not baked | `ResponsesRequest(PDRoutingFields)` |
| PD-decode implicit rejection sampling guard | not baked | PD handoff rebuilds `draft_probs` (`eagle_disaggregation.py`) |
| `sglang_responses/v0522/patch_responses_unstreamed_tool_args.py` | baked | `serving_responses.py` still has no reconciliation |
| `sglang_responses/patch_responses_custom_encoder_prompt.py` | not baked | one `_engine_prompt` helper serves chat and Responses |
| `sglang_rocm/patch_hicache_rocm_staged_write_back.py` | baked | `pool_host/dsa.py:316` still gates on `_is_cuda` |
| `sglang_rocm/patch_hicache_rocm_host_alloc.py` | not baked | HIP-owned host pools, device pointer tables |
| `sglang_rocm/v0522/patch_mla_absorb_bmm_default_config.py` | baked | keeps aiter's own config, as the v0.5.21 deployments ran |
| `sglang_kv_events/patch_kv_metrics_send_noblock.py` | baked | `kv_events_publisher.py` still sends blocking |
| `sglang_pp/v0522/patch_deepseek_v2_pp_embed_dim.py` | baked (2026-10-23) | `deepseek_v2.py` sizes the gemm-output allocator from `embed_tokens`, a `PPMissingLayer` on middle stages |
| `sglang_decode_radix_spec/patch_decode_radix_spec.py` | no-op | the speculative-decoding rejection is gone |

Column meanings:

- **ours?** — was the upstream PR opened by a contributor of this repo?
  `yes` = us; `no` = a third party; `—` = no PR.
- **PR state** — of the upstream PR named in the same row.

## v0.5.21 on ROCm 10.2 — what `Dockerfile.sglang.rocm102` bakes

Verified on 2026-10-30 against
`rocm/ufb-private:sglang-v0.5.21-ubuntu24.04-py3.14-prereleases-device-all-rocm10.2.0rc0-aaaf7c860d`
(`0.5.21+amd.march.gaaaf7c860d`, digest `sha256:3385b5c1…`): the v0.5.22 patch set was
applied step by step in a throwaway container of the base, then baked by a full build.
This base sits between the v0.5.18 and v0.5.22 recipes, so three rows differ from the
v0.5.22 table above.

| patch | on v0.5.21 / ROCm 10.2 | evidence |
|---|---|---|
| `sglang_dsa/patch_dsa_indexer_hip_dp_padded_rows.py` | baked | self-locating, as on v0.5.22 |
| `sglang_dsa/dsa_dp_sync.diff` | baked | applies at an offset, `--fuzz=0` |
| `sglang_dsa/v0522/dsa_page_table_rows.diff` | baked | applies at an offset, `--fuzz=0` |
| draft-graph DP vote | upstream, asserted | `dp_attn.py` `_spec_input_cuda_graph_compatible` |
| GLM NextN `fused_shared_experts_architecture` | **baked, backport** (`sglang_dsa/v0521/`) | `GlmMoeDsaForCausalLMNextN` still inherits the DeepSeek name; the v0522 DSA script asserts it |
| `sglang_disagg/patch_mooncake_early_send_wait_event.py`, `utils.py` + `conn.py` half | **baked** (`sglang_disagg/v0521/`) | `prefill.py` records `_early_send_wait_event`, `mooncake/conn.py` never waits on it; the parent's `prefill.py` anchor no longer matches (assert reformatted) |
| `sglang_disagg/v0522/patch_prefill_nonfinal_chunk_wait_event.py` | baked | its consumer check passes once the row above is applied |
| `sglang_responses/v0522/patch_responses_unstreamed_tool_args.py` | baked | |
| `sglang_rocm/patch_hicache_rocm_staged_write_back.py` | baked | |
| `sglang_rocm/v0522/patch_mla_absorb_bmm_default_config.py` | **not baked** | this build has no `_absorb_bmm_config` |
| `sglang_kv_events/patch_kv_metrics_send_noblock.py` | baked | |
| `sglang_pp/v0522/patch_deepseek_v2_pp_embed_dim.py` | baked | |
| `sglang_decode_radix_spec/patch_decode_radix_spec.py` | **off** (`APPLY_SGLANG_DECODE_RADIX_SPEC_PATCH=0`) | the guard is now `not in (None, "DSPARK")`, a shape the patch refuses; infera never appends decode radix under speculation without `SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1` |

**Known defect on this base, not a patch.** The disaggregated decode of sglang
`0.5.21+amd.march.gaaaf7c860d` degrades after the first long request (~70k
tokens): every later response, short prompts included, comes back as runs of
"!" with nothing logged. A fresh worker answers correctly, so the smoke checks,
which put their short questions before the long one, pass. The same request
sequence is correct on the aggregated engine and on v0.5.22. The ROCm 10.3
preview replaces this sglang build for that reason (next section).

## v0.5.22 on ROCm 10.3 — `Dockerfile.sglang` on `Dockerfile.sglang-base.rocm103`

Verified on 2026-11-05. The ROCm 10.3 SGLang base
(`rocm/ufb-private:sglang-v0.5.21-ubuntu24.04-py3.14-nightlies-device-all-rocm10.3.0a20261103-aaaf7c860d`,
digest `sha256:bb27e0f5…`) ships the same sglang build as the 10.2 base, defect
included. `Dockerfile.sglang-base.rocm103` swaps in the sglang source tree of the
v0.5.22 base that `Dockerfile.sglang` pins (`0.5.22.dev20261018+g8dee3f6bdb`),
and the engine image is `Dockerfile.sglang` built on it unchanged. Every row of
the v0.5.22 table above therefore holds as written: the build applies the same
patch set, the DSA patches verify in bytecode, and no row needs a 10.3 variant.
The native libraries stay the 10.3 base's (sglang-kernel 0.4.7, aiter
`acf8fdf93`, torch 2.14.0+rocm10.3.0a20261103), older than the v0.5.22 base's
(sglang-kernel 0.4.10, aiter `2bb549102`); GLM-5.2 runs on them, other models are
not checked.

## sglang — `patches/sglang_dsa/` (baked by `Dockerfile.sglang` and `Dockerfile.sglang.gfx942`, `APPLY_SGLANG_DSA_PATCHES=1`)

Patch 01 is an anchor script and is baked by both images. The other three are
`--fuzz=0` diffs verified against the mi35x base (v0.5.18) and are not applied by the
gfx942 image, which substitutes `dsa_page_table_rows` and `draft_cuda_graph_dp_vote`
at runtime with `--json-model-override-args '{"index_share_for_mtp_iteration":false}'`
— `patches/sglang_dsa/README.md` carries the reasoning.
The apply script dry-runs both directions before mutation, so rerunning it skips
an applied diff instead of allowing GNU patch to auto-reverse the fix.
Patch 01 was freshly applied and bytecode-verified on both supported release
trees: v0.5.16 (`indexer`) and v0.5.18 (`full`).

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `sglang_dsa/patch_dsa_indexer_hip_dp_padded_rows.py` | HIP/aiter paged-MQA sizes its output from DP-padded rows while `lengths` is sized to real rows → `Expected lengths.size(0) == B` | none found | [sglang#33059](https://github.com/sgl-project/sglang/pull/33059) | **yes** (`dorado269`) | OPEN |
| ″ (same bug class, other platform) | — | none found | [sglang#32762](https://github.com/sgl-project/sglang/pull/32762) `[NPU] Fix DSA eager padding mismatch` — our diff is written in its shape | no (`stellaxcpeng`) | OPEN |
| ″ (anchor collision, **not** a fix) | — | — | [sglang#32738](https://github.com/sgl-project/sglang/pull/32738) pads heads for DeepGEMM at the same two aiter call sites; [#31480](https://github.com/sgl-project/sglang/pull/31480) extracts the paged-MQA backend and restructures the `is_aiter()` dispatch | no | both OPEN (re-read 2026-08-03) |
| `sglang_dsa/dsa_dp_sync.diff` | `seq_lens.max().item()` is a host sync on a branch only *some* DP ranks take → DP collectives desync → deadlock | none found | [sglang#33973](https://github.com/sgl-project/sglang/pull/33973) — this file **is** that PR's diff, so it drops by deletion when it merges | **yes** (`dorado269`) | OPEN |
| `sglang_dsa/dsa_page_table_rows.diff` | page table has one row per **request**, top-k one per **token** under MTP → `assert page_table.shape[0] == topk_indices.shape[0]` | none found | [sglang#32209](https://github.com/sgl-project/sglang/pull/32209) solves the same row mismatch by **trimming q/top-k**; porting that half here fails at conc=32 and is unresolved | no (`HZY-Wade`) | OPEN |
| `sglang_dsa/draft_cuda_graph_dp_vote.diff` | the draft graph/eager choice is per-rank, so under PD + DP-attention + MTP a DP group splits across the two paths and deadlocks on the first routed request | [sglang#32527](https://github.com/sgl-project/sglang/issues/32527) | [sglang#32209](https://github.com/sgl-project/sglang/pull/32209) carries the same vote at the same site; we take only that half | no (`HZY-Wade`) | OPEN |

Background, already present in the base and **not** patched by us:
[sglang#30378](https://github.com/sgl-project/sglang/pull/30378) /
[#30427](https://github.com/sgl-project/sglang/pull/30427) (MERGED) clamp padded-row
seq_lens **values**; our patch 01 fixes the HIP-side row **count**.
[#30839](https://github.com/sgl-project/sglang/pull/30839) /
[#31083](https://github.com/sgl-project/sglang/pull/31083) (MERGED 2026-07-14)
introduced the guard `draft_cuda_graph_dp_vote.diff` repairs — so that deadlock is a
regression in this baseline, not a legacy wart.
[#32722](https://github.com/sgl-project/sglang/pull/32722) (OPEN) adds a test for
PD + DP-attention + MTP, i.e. **no CI covers this topology today**.

## sglang PD — `patches/sglang_disagg/` (baked by `Dockerfile.sglang` and `Dockerfile.sglang.gfx942`)

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `sglang_disagg/patch_mooncake_early_send_wait_event.py` | `mooncake/conn.py` never waits on the forward's completion event and the overlap path records none, so chunked prefill hands a non-final chunk to the decode leg while the forward writing those pages is still running → prompts longer than one chunk come back **partially wrong**, with nothing in any log | [sglang#25583](https://github.com/sgl-project/sglang/issues/25583) reports the same corruption shape on GLM-5, but **aggregated** — no PD, no mooncake — so a shared root cause is unestablished; closed **inactive** 2026-07-18, no follow-up | [sglang#33970](https://github.com/sgl-project/sglang/pull/33970) | **yes** (`dorado269`) | OPEN |

> `prefill.py` already records the completion event this needs; only the `mori`
> backend ever read it, and the patch mirrors what `mori` does. **Drop it** once a
> base sglang synchronizes on that event itself — the script then reports "already
> present" and no-ops.
>
> Unlike the rest of this page, this row was **not** verified with `gh`: the issue
> state was read from the web UI on 2026-08-03, and no upstream PR search was run.
> "none found" here is weaker than elsewhere on the page.
>
> The import differs between supported bases (`Set` is added in v0.5.18), so the
> script accepts explicit v0.5.16 and v0.5.18 source shapes. Both apply and
> second-run idempotence checks pass.

## sglang Responses API — `patches/sglang_disagg/` and `patches/sglang_responses/`

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `sglang_disagg/patch_responses_pd_bootstrap.py` | `ResponsesRequest` drops `bootstrap_host/port/room` and its `GenerateReqInput` does not forward them, so every Responses request to a PD worker returns 400 | none found | none found | — | — |
| `sglang_responses/patch_responses_custom_encoder_prompt.py` | Responses takes empty prompt text instead of the authoritative prompt IDs for `kimi_k3`/`inkling`, so every request returns 400 | none found | none found | — | — |

Both defects are present in v0.5.16 and v0.5.18. The PD bootstrap script accepts
the explicit GenerateReqInput tail from each release; the custom-encoder anchor
is shared unchanged. Both release trees apply and re-run idempotently. Drop
either only when the corresponding fields/forwarding or shared prompt-selection
helper is present in the pinned source.

## sglang ROCm — `patches/sglang_rocm/` (baked by `Dockerfile.sglang`, `Dockerfile.sglang.gfx942`)

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `sglang_rocm/patch_hicache_rocm_host_alloc.py` | hicache allocates host pools with `mmap` + `hipHostRegister`, which on ROCm maps the pages at a device address ≠ the host VA, but the pools hand raw host `data_ptr()`s to GPU kernels via device-side pointer tables → `Memory access fault by GPU node-N on address <host VA>` on the first kvd write-back | none found | [sglang#33968](https://github.com/sgl-project/sglang/pull/33968) | **yes** (`dorado269`) | OPEN |
| `sglang_rocm/patch_hicache_rocm_staged_write_back.py` | On the v0.5.16 controller, `pool_host/mla.py` enables the staged write-back JIT on HIP while `DSAIndexerPoolHost` gates it on `_is_cuda`; group-level index movement then sends GPU indices to a JIT kernel requiring CPU/ROCm-host indices → scheduler exit −3. v0.5.18 adds per-pool index movement and no longer has that exact failure mode, but the shared patch keeps MLA on the conservative non-JIT path. | none found | [sglang#28534](https://github.com/sgl-project/sglang/pull/28534) `[AMD] Enable JIT staged HiCache write-back and fix CPU-index crash` | no (`AMD-yanfeiwang`) | **MERGED** 2026-07-09 |

**`patch_hicache_rocm_host_alloc.py`** — the fault is **gfx950-only so far**: MI300X
(amdgpu 6.14.14, ROCm 7.2.0) measures the two addresses equal, so
`Dockerfile.sglang.gfx942` carries this one preventively rather than to fix a crash.
Don't read its row above as evidence the fault was seen on both arches.

> Verified on 2026-08-03 by **reading upstream `main` directly** (contents API,
> `pool_host/common.py`): `ALLOC_MEMORY_FUNCS` still overrides only `"npu"` and
> `"musa"`, with no HIP entry — so main is affected too, and this is stronger
> than the usual "no search hit". [sglang#23361](https://github.com/sgl-project/sglang/pull/23361)
> (**MERGED**, MUSA) is the same one-line dispatch override for the same reason
> and is the shape this patch copies.
>
> **Drop this patch** when a base sglang routes HIP to `alloc_with_pin_memory`;
> the anchor stops matching and the script exits non-zero, so the drop is not
> silent. `ALLOC_MEMORY_FUNCS` still lists only `npu`/`musa` at v0.5.18. Note
> [#32503](https://github.com/sgl-project/sglang/pull/32503) /
> [#32792](https://github.com/sgl-project/sglang/pull/32792) (OPEN, Intel XPU
> HiCache) touch this same dict — expect an anchor conflict, not a fix.

**`patch_hicache_rocm_staged_write_back.py`** — **not preventive on v0.5.16**:
without it the gfx942 prefill scheduler dies on the first reused prefix, so that
image needs it to run kvd. v0.5.18 still has the mixed pool gates, but its
`HybridCacheController._move_write_operation()` checks
`supports_per_pool_backup_indices` and moves host/device indices separately for
each pool. Therefore the gate mismatch alone is no longer proof that v0.5.18
needs this patch. The final v0.5.18 image retains the conservative MLA non-JIT
gate; removing it there requires a direct pristine-MLA JIT A/B, not merely an
anchor match.

> **That repair was proposed but did not merge (re-checked 2026-09-02):**
> [sglang#30350](https://github.com/sgl-project/sglang/pull/30350) `Add HiCache JIT
> test and benchmark for ROCm/HIP CI support` (**CLOSED, unmerged**, `Emmanuel0612`) adds
> `_is_cuda_alike = _is_cuda or _is_hip` and flips exactly the three CUDA-only gates
> (`DSAIndexerPoolHost`, `DeepSeekV4PagedHostPool`, `DeepSeekV4StateHostPool`), so the
> group AND stops reading False on ROCm — **including the V4 stack our patch does not
> cover**. It also teaches `staged_write_back.cuh` to accept kDLROCM/kDLROCMHost (the
> TensorMatcher check that emits our crash) and adds an AMD CI lane for the HiCache
> JIT; the author reports 47/47 on MI355X. Stalled rather than rejected: amd-bot
> called its AMD suites green on 07-09 alongside a merge conflict, conflicts were
> cleared 07-13, nothing since 07-16, and #28534 landed in between. **Our leverage is
> a gfx942 reproduction on that thread, not a competing PR** — it has no MI300X
> datapoint.
>
> **Anchor drift cannot be the drop signal.** #30350 never touches
> `pool_host/mla.py`, so our anchor would keep matching and the patch would keep
> applying on top of the fix — not a crash, since both gates read False again, but a
> silent forfeit of the staged kernel #30350 enables. `check_group_still_poisoned()`
> checks the *precondition* instead: once `DSAIndexerPoolHost` stops gating on
> `_is_cuda` alone, the script refuses and exits 1 telling the operator to drop it.
>
> **Exercised 2026-08-04** against the v0.5.16 *and* current-`main` copies of both
> files, on throwaway trees. Stock: applies, exit 0. Re-run: "already applied", exit
> 0. #30350 simulated by flipping the three CUDA-only gates: refuses, exit 1, with
> `mla.py` byte-identical to pristine. `pool_host/mla.py` removed (a base predating
> staged write-back): tolerated, exit 0. Anchor or pool renamed: exit 1.
>
> **V4 scope rechecked on v0.5.18 (2026-09-03):** the V4 stack does put CUDA-only
> `DeepSeekV4PagedHostPool` children under an always-true `LogicalHostPool` anchor,
> but the per-pool controller path handles those indices independently. A real
> DeepSeek-V4-Pro TP8 run with `hicache-ratio=0.01`,
> `page_first/kernel/write_back` attached all V4 sidecars, served a 5,888-token
> prefix twice, reused 5,632 tokens, and remained alive after write-back. V4 is
> therefore covered on the v0.5.18/gfx950 image; this MLA-only patch neither fixes
> nor participates in that V4 path.

## sglang carried — `patches/sglang_carried/` (**baked by nothing**)

Held, reviewable, and deliberately not built. No Dockerfile copies or runs this
directory, which is why these scripts are not in `sglang_rocm/` beside their
siblings: every other patch directory is consumed by an unconditional
`for f in .../*.py; do python "$f"; done`, so a file placed there is wired into
every image that copies it, with no per-file opt-out.
`patches/sglang_carried/README.md` carries the rule and the exit criteria.

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `sglang_carried/patch_glm_moe_gate_bias_fp32.py` | `MoEGate.__init__` allocates the MoE `e_score_correction_bias` as **bf16** whenever a quant_config is present and `_use_aiter`, and `biased_grouped_topk_gpu` casts it down again at the aiter call. GLM's bias is a narrow band at a large offset, so bf16 cannot hold it: measured on the checkpoints themselves, GLM-5.3 / -MXFP4 collapse **238 distinct fp32 values to 8**, which reorders `noaux_tc` top-k routing | none found | [sglang#37133](https://github.com/sgl-project/sglang/pull/37133) `[GLM-5.2] Keep GlmMoeDsa MoE e_score_correction_bias in fp32` (`xiaobochen-amd`) — same defect, **narrower gate**: see below | no (`xiaobochen-amd`) | OPEN |

**Status: carried, not applied.** Verified as text and as predicate logic only —
applies to copies of `v0.5.18` and `c821c425`, idempotent on re-run, and both
drift cases exit 1 having written neither file. **It has never been executed on a
GPU, and no accuracy or throughput delta has been measured.** Do not read the row
above as validation.

Not wired because the defect is a routing perturbation, not a crash: the server
starts, answers, and reports plausible numbers either way. Rebuilding the engine
image mid-comparison would leave one arm the only one running the fixed router
and destroy the like-for-like property those ratios rest on. The exit criterion
is a hardware run plus a measurement of the thing it claims to change.

> **Why the gate is broader than upstream's.** #37133 gates on
> `any("GlmMoeDsa" in arch for arch in config.architectures)`, which only fires
> when the config object `MoEGate` actually receives carries that arch string.
>
> This script's `_moe_gate_bias_wants_fp32()` is a union of three tests:
> `moe_router_dtype == "float32"` (the model author's own declaration — carried by
> the GLM-5.3 configs and GLM-5.2-FP8, and **sglang has zero references to the
> field**, which is the actual root cause); `model_type` (`glm_moe_dsa`, needed
> because GLM-5.2-MXFP4 and GLM-5.1-FP8 predate that field, and it survives the
> NextN rewrite in `configs/model_config.py:623`); and upstream's arch test, kept
> so this stays a superset of #37133 and becomes a no-op once it lands. Checked
> against every checkpoint available: GLM keeps fp32, non-GLM stays
> byte-identical.
>
> **Both edits or neither, and that is not stylistic.** aiter's launcher
> (`csrc/kernels/topk_softmax_kernels_group.cu:1156`) dispatches on
> `gating_output.dtype()` and then `reinterpret_cast`s the bias pointer to that
> same `scalar_t` **without checking the bias tensor's own dtype**. An fp32 bias
> under a bf16 gating tensor is neither an error nor a cast — it reads fp32 bytes
> as bf16. So applying the `deepseek_v2.py` half alone is strictly worse than the
> defect, and the script plans both files before writing either.
>
> **Drop this patch** when a base sglang keeps the GLM bias fp32 on both sides;
> the replacement text is then already present and the script reports "already
> present" and no-ops. If only #37133's narrower form lands, keep this — its gate
> stays a superset.

## Mooncake C++ — `patches/mooncake_cpp/`

SGLang builds Mooncake `faae8dd4` with only the two `rdma_*.diff` files below;
both keep upstream behavior unless their environment variables are set.
`transfer_engine_impl.diff` is applied only by the vLLM and ATOM builds, and must
be removed there once they enable upstream multi-protocol routing.

`Dockerfile.atom` stayed on `747003c` through the retirement of B.1 and B.3 below,
on the premise that nothing passed the `MOONCAKE_HIP_DMABUF=1` its rebuild was
gated on; `ci.yml`'s `INFERA_E2E_BUILD_ARGS` reaches every engine's build, and at
that ref B.1's wiring is absent, so the image failed its own dma-buf assertion.

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `mooncake_cpp/transfer_engine_impl.diff` | old single-protocol builds preferred HIP IPC for cross-host targets | none | [Mooncake#2753](https://github.com/kvcache-ai/Mooncake/pull/2753) | no | **MERGED**; still needed while the vLLM build leaves `ENABLE_MULTI_PROTOCOL` off |
| `mooncake_cpp/rdma_dest_local_rail.diff` | Decode NICs wrote GPU memory across sockets and several NICs wrote one GPU, dropping frames inside the NIC; `MC_ENABLE_DEST_LOCAL_RAIL=1` pins each destination GPU to one HCA used on both hosts | none | [Mooncake#4540](https://github.com/kvcache-ai/Mooncake/pull/4540) | yes (`llying-001`) | DRAFT; SGLang builds only |
| `mooncake_cpp/rdma_ack_timeout.diff` | the RC ACK timeout is hardcoded at exponent 14 (about 67 ms), shorter than sender-NIC stalls; `MC_IB_TIMEOUT` makes it configurable, default unchanged | none | [Mooncake#4541](https://github.com/kvcache-ai/Mooncake/pull/4541) | yes (`llying-001`) | DRAFT; SGLang builds only |

The two RDMA diffs come from the cross-rank Mooncake RCA on MI355X/ionic, where the
original three-patch build took C80 transfer failures from 51 to 0. This extraction
was validated on its own: Mooncake rebuilt by `build_mooncake_sglang.sh` with these
two diffs, on two node pairs (P8D8, C80, 1200 s, `PD_DP_RANK_AFFINITY=0`). With both
switches unset, 41 cross-rank transfer failures reproduce. With
`MC_ENABLE_DEST_LOCAL_RAIL=1 MC_IB_TIMEOUT=18` on both legs, three runs had 0 transfer
failures at the original fix's throughput, and a 64-pair GPU matrix passed with no NIC
loss. `Dockerfile.sglang` and the overlay's `mooncake310` stage build;
`Dockerfile.sglang.glm53` gets through its Mooncake stage and then stops at the
sglang_disagg re-anchor step, as it does on main. Retire each diff when the pinned ref
carries its upstream PR.

Two files were deleted once the pinned ref carried them; see **Retired** below.
The upstream source includes a GPU dma-buf chunk test, but it is not registered
with CTest and does not cover a 1 GiB-aligned allocation on ionic. That
provider-specific case still needs a hardware regression test.

## vLLM — `patches/vllm/` (baked by `Dockerfile.vllm`)

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `vllm/patch_defer_kv_register.py` | registering the Mooncake KV pool before warmup trips a decode-boot crash at high util (`compile_or_warm_up_model` returns None → `AttributeError: 'NoneType' … language_model`); defer to the end of warmup | none found | none found | — | — |
| `vllm/patch_moriio_pagelen.py` | MoRIIO MLA derives per-block transfer size/stride from tensor **shape**, so block-scaled fp8 MLA + DSA transfers the wrong geometry → PD output is wrong while direct prefill is correct | none found | none found | — | — |
| `vllm/patch_moriio_write.py` | in WRITE (push) mode the decode addresses **itself** (`is_producer=True`), the consumer handler asserts, the notify thread dies and the request hangs | `AMD-AGI/Infera#67` | fixed on vLLM `main` / `v0.22.1rc0` **source**, but no AMD ROCm image ships it | no | n/a (source-only) |
| `vllm/patch_sched_guard.py` | decode EngineCore dies on `assert req_id in self.requests` when a KV-xfer-finished event arrives for an already-removed request | `AMD-AGI/Infera#69` | none found | — | — |
| `vllm/patch_vllm_mooncake_blocksize.py` | backends that force a kernel block size of 1 make the connector index logical pages at kernel granularity → RDMA moves empty rows, decode attends over zeros | none found | none found | — | — |
| `vllm/patch_vllm_mooncake_prom_metrics.py` | `MooncakeConnector` lacks `build_prom_metrics`, so `MultiKVConnectorPromMetrics.observe` asserts and kills the engine under `MultiConnector` | none found | internal PR #178 (the sibling fix for `InferaKvdConnector`) | **yes** | **MERGED** |

> The `AMD-AGI/Infera#NN` references above are quoted verbatim from the patches'
> own docstrings, which is the citation form this repo already uses. They resolve
> against an internal tracker, so treat a `404` as expected rather than as a
> stale number.

## vLLM DSv4 — `patches/vllm-dsv4/` (baked by `Dockerfile.vllm`)

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `vllm-dsv4/patch_aiter_flydsl_moe_memref_bufres.py` | aiter 0.1.16's `fx.ptrtoint` rejects flydsl memrefs → `MLIRError` in the 2-stage MoE GEMM (Kimi-K2.6 int4 W4A16) | none found | none found | — | — |
| `vllm-dsv4/patch_moriio_dsv4_hybrid_blocksize.py` | a global `block_size` equality check kills the prefill worker at KV registration, though DSv4 registers per-layer caches with different block sizes and offsets already use the per-layer map | none found | none found | — | — |
| `vllm-dsv4/patch_moriio_dsv4_noncontig_register.py` | `register_torch_tensor` rejects DSv4's 576B-aligned non-contiguous fp8_ds_mla KV view, and `.contiguous()` would detach from the buffer the forward writes into | none found | none found | — | — |
| `vllm-dsv4/patch_moriio_dsv4_sparse_backend.py` | the generic ROCm selector returns `ROCM_AITER_MLA_SPARSE` (no `fp8_ds_mla`) and raises, killing the prefill worker, though `backend_name` is only a P/D handshake tag | none found | none found | — | — |

### `patches/vllm-dsv4/legacy/` — archival, **not executed by any Dockerfile**

Kept for provenance; both are no-ops on the current verified stack
(vLLM `0.23.1rc1.dev748`, `amd-aiter 0.1.16.post2`).

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `vllm-dsv4/legacy/patch_dsv4_aiter_moe.py` | DSv4 MXFP4 MoE gate-mode plumbing, before aiter carried it | none found | [aiter#3123](https://github.com/ROCm/aiter/pull/3123) `[MoE] Align Swiglu MXFP4 fused quant paths` | no (`XiaobingSuper`) | **MERGED** 2026-05-12 |
| `vllm-dsv4/legacy/patch_dsv4_mhc_aiter.py` + `.diff` | `mhc_pre_gemm_sqrsum_kernel` store race → EngineCore dies | none found | [aiter#3033](https://github.com/ROCm/aiter/pull/3033) `Fix sqrsum store race condition` | no (`kkHuang-amd`) | **MERGED** 2026-05-06 |

## ATOM — `patches/atom/` (baked by `Dockerfile.atom`, `ATOM_NIGHTLY=0`)

ATOM is an internal engine; there is no public upstream to file against.
Written for the default release base. An ATOM nightly build (`ATOM_NIGHTLY=1`)
skips them: on `nightly_202610131505` they are duplicate or dead code (the
consumer slot is already initialized, `get_rope` accepts `dtype=`, the GDN
anchor is gone).

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `atom/patch_gdn_pd_state_transfer.py` | hybrid GDN models never transfer the GatedDeltaNet recurrent state in PD, so decode starts from a zero state and cannot recall prompt context (5/5 mixed vs 0/5 PD) | n/a — internal engine | n/a | — | — |
| `atom/patch_minimax_m2_qknorm_rope.py` | stock `minimax_m2.py` fails to load: `get_rope()` rejects `dtype=`, and the TP fused QK-norm kernel needs a batch guard | n/a | n/a | — | — |
| `atom/patch_mooncake_consumer_slot.py` | `UnboundLocalError: consumer_staging_pool_idx` crashes the decode worker on the first PD request for models with slot state but no `slot_regions` | n/a | n/a | — | — |

## ATOM nightly — `patches/atom_nightly/` (baked by `Dockerfile.atom`, `ATOM_NIGHTLY=1`)

Strict anchor scripts against `rocm/atom-dev:nightly_202610131505` (ATOM
`661ef766`, aiter `9205e1059`, LMCache 0.5.6.dev139+gf22dec28): drift fails the
build. Rationale is in each script's docstring and `atom_nightly/README.md`.
LMCache `dev` and its open PRs were checked on 2026-10-14. The ATOM and aiter
decode patches (the GLM-5.2 4P4D kit's) were written 2026-10-19/20 and none is
filed yet; aiter is public ([ROCm/aiter](https://github.com/ROCm/aiter)), so
its rows can go there.

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `atom_nightly/patch_lmcache_rocm_pinned_alloc.py` | LMCache's NUMA CPU pool is `hipHostRegister`ed (KFD USERPTR) on ROCm; a page migration (compaction, `move_pages`) evicts every GPU queue of the process → multi-second prefill stalls. With `HSA_USERPTR_FOR_PAGED_MEM=0` the pool comes from exact-size `hipHostMalloc` (GTT) instead | [LMCache#5361](https://github.com/LMCache/LMCache/issues/5361) (MP server pool) | none for the non-MP pool; [LMCache#5591](https://github.com/LMCache/LMCache/pull/5591) does the same for the MP server's L1 only; same approach as [sglang#42553](https://github.com/sgl-project/sglang/pull/42553) | no | #5591 draft |
| `atom_nightly/patch_atom_dcp_sparse_pad_rows.py` | with sparse MLA + DCP the fused DCP candidate exchange writes `dcp_sparse_kv_indptr_buffer` for the scheduled rows only, so an eager decode step padded to a graph bucket (the P/D producer's q_len=1 decode with MTP on) reads stale offsets in its padded rows; a stale offset below the real end gives a negative-length row, a work with kv_end < kv_start, and the persistent ASM decode kernel reads past kv_indices → `Memory access fault` on the prefill node under long-prefix load. Padded rows now end where the last real row ends | not filed yet | none | — | — |
| `atom_nightly/patch_atom_api_gc_stalls.py` | ATOM's API process: the output thread queued every batch of finished sequences on `CoreManager.outputs_queue`, which nothing reads when serving online, and every request added a per-request context gauge series that was never removed; both kept growing with requests served, and so did every gen-2 GC pass (~45% of the wall clock under AgentX load, ~0.7 s on each TTFT). Online the batch is no longer queued, and the gauges are opt-in (`ATOM_METRICS_PER_REQUEST_CONTEXT=1`) | not filed yet | not filed yet | — | — |
| `atom_nightly/patch_atom_dcp_topk_custom_ag.py` | the sparse indexer's DCP top-k exchange used `GroupCoordinator.all_gather` (pynccl, ~43 us per gather, 24 per GLM-5.2 decode step) while ATOM's own `dcp_all_gather` picks aiter's IPC all-gather; now it does too | not filed yet | not filed yet | — | — |
| `atom_nightly/patch_aiter_custom_alltoall.py` | aiter has no IPC all-to-all: adds `alltoall_vec` and `alltoall_combine_quant` (all-to-all + LSE combine + per-token FP8 quant) to the custom all-reduce, dispatched through `all_gather_reg/unreg`, and rebuilds `module_custom_all_reduce` | not filed yet | not filed yet (ROCm/aiter) | — | — |
| `atom_nightly/patch_atom_dcp_custom_a2a.py` | the DCP attention merge's `all_to_all_single` runs on RCCL (~40 us per layer, ~3.3 ms per GLM-5.2 step); uses `custom_all_to_all` where it applies | not filed yet | not filed yet | — | — |
| `atom_nightly/patch_atom_dcp_custom_a2a_combine.py` | the quantized DCP merge (pack, all-to-all, unpack + combine + quant) as pack + one aiter kernel (`custom_a2a_combine_quant`) where it applies | not filed yet | not filed yet | — | — |
| `atom_nightly/patch_aiter_mla_bmm_configs.py` | aiter's gfx950 configs of the MLA absorbed bmm (N=512 K=192, N=256 K=512) use BLOCK_SIZE_M 64 from M 64 up, so any decode M that is not a multiple of 64 takes a masked path at 2-2.5x the time; adds per-M buckets up to 512 from a sweep on MI355X | not filed yet | not filed yet (ROCm/aiter) | — | — |
| `atom_nightly/patch_aiter_glm52_decode_gemm_rows.py` | aiter's GLM-5.2 a8w8_bpreshuffle table has no rows for the decode's M 144-240 (MTP verify at graph 36 and up), which then take a padded or default kernel; adds 27 tuned rows | not filed yet | not filed yet (ROCm/aiter) | — | — |
| `atom_nightly/prebuild_aiter_mha_varlen.py` (a build step, not a source patch) | the base's AITER prebuilds five `mha_varlen_fwd` variants but not `..._mask_lse_ndropout_nskip_nqscale`, which chunked-MLA prefill calls once a prompt extends a cached prefix; its first call JIT-compiles it for ~30 s and stalls the prefill; built into the image instead. On gfx950 `nightly_202610131505` loads the ASM `fmha_v3` kernel instead; kept for gfx942 | not searched | not filed (add it to AITER `setup.py`'s prebuild list) | — | — |

## hipFile — `patches/hipfile_async/` (baked by `Dockerfile.vllm`)

| patch | fixes | upstream issue | upstream PR | ours? | PR state |
|---|---|---|---|---|---|
| `hipfile_async/hipfile_async.patch` (+ `file_async_fragment.py`, `patch_hipfile_async.sh`) | the ROCm hipFile binding exposes no async API; adds `write_async`/`read_async`, `Stream`, `supports_async()`. Cython stack-locals passed as `&local` die before the driver dereferences them → `bytes_done` reads 0 and intermittent `HipFileException 5022`, so the wrapper calls `libhipfile.so` via ctypes with heap-allocated slots | none found | none found | — | — |

## Not patches

Every file under `patches/` is covered above except these, which carry no fix of
their own: `mooncake_cpp/apply_mooncake_cpp_patches.sh`,
`sglang_dsa/README.md`, `sglang_disagg/README.md`,
`vllm-dsv4/legacy/README.md`, `atom_nightly/README.md`,
`atom_nightly/anchor_patch.py` (the strict anchor-edit helper) and
`atom_nightly/check_dcp_merge.py` (a GPU check of
`patch_aiter_custom_alltoall.py`, run by hand).

## Retired

Dropped because upstream carries the fix. Kept as the record of what this repo
once had to work around; the strongest record of the ones we fixed ourselves is
the upstream PR itself.

| patch | fixed | superseded by | dropped at |
|---|---|---|---|
| `atom_dcp/patch_dcp_prefill_mtp_metadata.py` | a DCP prefill running MTP crashed in `dcp_ops.py` on a `None` `dcp_token_block_tables` at the first draft step | ATOM `0574cebf5` (#2430), which publishes the table unconditionally (`_publish_dcp_token_block_tables`); the anchor is gone, so the strict script failed the build | base `rocm/atom-dev:nightly_202610131505` |
| `atom_dcp/patch_lmcache_lookup_pin.py` | LMCache `retrieve()` and `lookup_unpin()` both released a CPU lookup pin, so a prefix shared by two requests became evictable early | [LMCache#5098](https://github.com/LMCache/LMCache/pull/5098) (MERGED, `bdb66b8`); the script reported it as already applied | base `rocm/atom-dev:nightly_202610131505` (LMCache 0.5.6.dev139) |
| `atom_dcp/patch_moe_eager_decode_pad.py` | DP attention + eager decode handed MoE unpadded rows → `MoE was handed N rows ... expecting M` | nothing: not fixed in ATOM `661ef766`. Dropped because only DP attention with eager decode reaches it, which the nightly DCP kits do not use; restore it from git history if one does | base `rocm/atom-dev:nightly_202610131505` |
| `sglang/patch_glm52_nextn_quark_exclude.py` | GLM-5.2 MTP `eh_proj` built as an MXFP4 param because the quark-exclude check probed the bare layer prefix → draft weight-load died `3072 vs 6144` | [sglang#30265](https://github.com/sgl-project/sglang/pull/30265) (MERGED), whose `GlmMoeDsaForCausalLMNextN` overrides `_resolve_nextn_quant_config` outright | base v0.5.17. Keeping it would have been worse than useless: GLM no longer reaches the base-class path it edits, while DeepSeek-V4 still does. |
| `mooncake_cpp/rdma_auto_chunk_mr_2017.diff` | buffers over the device `max_mr_size` silently truncated by `ibv_reg_mr` → `IBV_WC_REM_ACCESS_ERR` past the boundary | [Mooncake#2644](https://github.com/kvcache-ai/Mooncake/pull/2644) (MERGED, ours — `jiejingzhangamd`) | Mooncake ref `faae8dd4` |
| `mooncake_cpp/rdma_transport_dmabuf_cmake.diff` | `USE_HIP_DMABUF` defined only on the `transfer_engine` target, so the `ibv_reg_dmabuf_mr` branch compiled out of `rdma_transport` | [Mooncake#2725](https://github.com/kvcache-ai/Mooncake/pull/2725) (MERGED) moved the wiring into `src/CMakeLists.txt`; the vLLM build now passes `-DUSE_HIP_DMABUF` | Mooncake ref `faae8dd4` |

## Maintenance

A row is ready to delete when its upstream PR is **merged and present in the
pinned base**. Merged-but-not-in-base still needs the local patch. The staged
write-back row is the exception: its `MERGED` PR (sglang#28534) is what
*introduced* the defect, so that patch drops on sglang#30350 instead.

Deleting a patch means moving its row to **Retired** in the same commit, not
removing it. A patch that stops applying is not evidence that upstream fixed it —
check the defect in the new base's source before dropping anything.

When adding a patch, add its row here in the same commit, and put the full
argument — evidence, alternatives, how it differs from our own upstream PR — in
the patch's own header. This table is the index, not the record.

## Experimental Decode radix/speculation — `patches/sglang_decode_radix_spec/`

Checked 2026-10-08. `patch_decode_radix_spec.py` adds the runtime-gated
EAGLE/NEXTN top-k-1 admission exception to the mi35x image; it is not a KV
ownership fix. Stock v0.5.18 and v0.5.19 still reject this combination in their
PD argument hook. SGLang [#40857](https://github.com/sgl-project/sglang/pull/40857)
is open and addresses hybrid-SWA ownership before allowing EAGLE/EAGLE3; this
patch does not backport it or claim support for those models. Decode HiCache
also needs SGLang [#35081](https://github.com/sgl-project/sglang/pull/35081)
(in v0.5.19, not v0.5.18). See the patch README for scope, source-shape checks
and the build opt-out.

## vLLM nightly de7cf7f8 — `patches/vllm_glm52/` (baked by `Dockerfile.vllm.glm52`)

Base `vllm/vllm-openai-rocm:nightly-rocm100-de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3` (vLLM main `de7cf7f8`,
2026-11-27). Applied in `series.txt` order with `git apply --include='vllm/*'`; every file is the PR's `gh pr diff`
at the head listed under "image built from" (re-checked 2026-11-30). The image is kept at these heads until the
patches land upstream; the "upstream status" column tracks where each one stands (2026-12-07).

| patch | image built from | upstream status (2026-12-07) | what | why this image needs it |
|---|---|---|---|---|
| `61985-mxfp4-indexer-kcache-glm5.diff` | vllm-project/vllm#61985 (`a7ec12ed`) | vllm-project/vllm#61985 open, awaiting ROCm review (head `02d029f4`, main merged and conflicts resolved 2026-12-04) | MXFP4 DSA indexer K cache on ROCm (`--attention-config '{"indexer_kv_dtype":"mxfp4"}'`) | indexer K cache at 68 B per token instead of 132 B |
| `61985-followup-mtp-draft-fp8-indexer-cache.diff` | llying-001/vllm#12 (`d0c0e5ea`), stacked on vllm-project/vllm#61985 | not yet upstream; vllm-project/vllm#61985's author asked for it as a separate follow-up PR (vllm-project/vllm#61985 keeps the draft following the target) | MTP draft layers keep the FP8 indexer cache | vllm-project/vllm#61985 also quantizes the draft; InferenceX requires the draft at shipped precision |
| `58710-rebased-seq-lens-sync-skip.diff` | llying-001/vllm#11 (`a3afc223`) = vllm-project/vllm#58710 (`6331e45c`) rebased | vllm-project/vllm#58710 open with merge conflicts (`needs-rebase`), no update since 2026-10-25 | skip the `seq_lens` D2H sync in the AITER sparse-MLA metadata builder | the sync is still on main |
| `69540-cpu-lru-no-heap-compaction.diff` | vllm-project/vllm#69540 (`f4966668`) | **merged** 2026-11-30 (`b3655725`); drop at the next rebase | O(1) CPU KV-offload LRU eviction, no heap compaction stalls | 1.9 TB CPU tier on the prefill |
| `68845-coalesce-adjacent-hit-ranges.diff` | vllm-project/vllm#68845 (`665b9aae`) | **merged** 2026-12-03 (`b3a1796a`); drop at the next rebase | coalesce adjacent CPU-tier hit ranges into one transfer | fewer, larger CPU → GPU loads |
| `69616-rocm-fused-shared-experts-once-per-token-dp.diff` | vllm-project/vllm#69616 (`d9dd5161`) | vllm-project/vllm#69616 open, `ready`, awaiting review (rebased 2026-12-02, same change) | fused shared experts computed once per token under DP + EP with AG/RS dispatch | correctness when the decode runs with `--enable-expert-parallel`; a no-op without EP |
| `aiter-agrs-full-graph.diff` | llying-001/vllm#13 (`741a4cab`) | superseded upstream by vllm-project/vllm#71125 (open, `ready`): same goal, keeps the uniform-batch condition of vllm-project/vllm#48247 by marking FULL captures of uniform batches | let the AITER custom AG/RS run in FULL CUDA graphs | the decode's MoE all-gather / reduce-scatter |
| `60909-exact-size-pinned-host-buffers.diff` | llying-001/vllm#14 (`1a173830`) = vllm-project/vllm#60909 at `15b5108c4` | vllm-project/vllm#60909 open (head `554da3f0`, rebased 2026-12-07) without the CPU KV-tier half, which its author moved to vllm-project/vllm#69254 (open) | pinned host buffers at their exact size, including the CPU KV tier | the caching host allocator rounds the 1.9 TB tier up to a power of two |
| `moe-mxfp4-dispatch.diff` | llying-001/vllm#15 (`ab887aef`) | vllm-project/vllm#71277 (open, `ready`); upstream version also restricts the MXFP4 dispatch to AITER's fused MoE | quantize to MXFP4 before the naive DP all-gather (`VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH`, off by default) | decode MoE dispatch bytes / 3.8 |
| `moe-mxfp4-dispatch-pack.diff` | llying-001/vllm#16 (`70d99ac2`), stacked on llying-001/vllm#15 | vllm-project/vllm#71278 (open, `ready`), stacked on vllm-project/vllm#71277; the gain needs the AITER custom AG path (vllm-project/vllm#71125) | one packed all-gather per MoE layer (`VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK`, off by default) | four AITER custom all-gathers per layer become one |
| `dsa-triton-decode-topk.diff` | llying-001/vllm#17 (`14798047`) | not proposed upstream: faster on AgentX-like long, uneven contexts, slower on short or uniform ones | exact Triton top-k for the DSA indexer decode (`VLLM_ROCM_USE_TRITON_INDEXER_DECODE_TOPK`, off by default) | AITER's one-workgroup-per-row top-k dominates the indexer on long contexts |

Mooncake for this image: `patches/mooncake_v0314/` on v0.3.14 (`scripts/build_mooncake_vllm.sh`): kvcache-ai/Mooncake#4540
(`MC_RDMA_WRITE_PREFER_DEST_NIC`, merged after 0.3.14), #4541 (`MC_IB_TIMEOUT`), and the include #4540 needs on v0.3.14.

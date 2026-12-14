# Delivering engine patches: runtime mounts, overlays, kit hooks

## Purpose

What it is: the method used on GLM-5.2 to get engine changes (bug fixes, workarounds, diagnostics, experiment
switches, tuned config files) into the serving containers without rebuilding the image for every change. Four
delivery forms were used, each with its own rules and traps:

1. **Single-file bind mounts** (`-v <patched file>:<image path>:ro`), listed in a TSV mount table, shared by both legs
   or role-scoped (prefill-only / decode-only). Used for the whole v0.5.21 phase.
2. **Whole-tree read-only overlay**: `git archive` of a modified SGLang branch's `python/` mounted over the image's
   `python/sglang` on a pinned image. Used for the DCP decode branch on v0.5.22.
3. **Thin image layer with an idempotent applier**: a script that edits one class attribute, anchored on a syntactic
   landmark, layered over an existing image in seconds instead of a 40-60 min rebuild.
4. **Kit hooks**: minimal, default-off variables in a borrowed deployment kit (`DECODE_CUSTOM_AR`, `DECODE_ENV_EXTRA`,
   `PREFILL_ENV_EXTRA`, `DECODE_MOUNT_EXTRA`) so that the best stack's overlay and csv mounts could be added per role
   without forking the kit.

When it applies: any PD tuning campaign on a pinned engine image where fixes and experiments arrive faster than images
can be rebuilt and re-verified, and where the two legs need different code (prefill-only patch, decode-only kernel
overlay, one leg with a modified model config). It is the plumbing under every other lever in this tree.

Transferability: **[agnostic]**. File paths, the SGLang module names and the harness variable names are GLM-5.2-kit
facts; the rules (record the base, diff-check the mount against the image file, one source of truth per code tree,
mount order vs config order, idempotent and loud appliers, verify in the real runtime) carry to any engine.

Takeaway for a new model: keep each engine change as a small, reversible, per-leg artifact (a mounted file with a
recorded base hash, an env-switched default-off patch, or a commit on an overlay branch) and verify, on every run,
that it actually reached the process. The traps found on GLM-5.2 were all *silent* ones, found by code reads and
audits rather than by a failing start-up: a single-file mount on top of a whole-branch overlay would have reverted
branch code; a base config re-assigns the mount list after an overlay that set it before sourcing; a positional
(slot-indexed) patch can compile and pass marker checks while reading the wrong field (the audited patch was correct);
a mount claimed "additive only" actually changed a line. None of these raises an error at start-up. When the work moves to a
public benchmark harness, the delivery must change again: inline patching, overwriting container files and replacing
engine components are not accepted there, so fixes have to become upstream PRs or pinned public wheels.

## Tree position

- Parent handoff: `ops` (Operations: bring-up, images, nodes, hygiene). Ancestors: `ops` -> `root`.
- Child handoffs: none (leaf).
- Sub-items covered inline (no separate tree nodes; sections under "Sub-items" below):
  A. single-file bind mounts and their mount table (v0.5.21 required runtime mounts);
  B. additive-diff verification of a mount against the image file;
  C. the base-config-overwrites-mount-list pitfall and stackable config overlays;
  D. whole-branch git-archive overlay on a pinned image, and why single-file mounts must not be stacked on it;
  E. idempotent class-anchored applier + thin image layer (NextN fusion fix);
  F. positional (slot-indexed) patches: manual pack/unpack audit;
  G. per-leg model variant via a mounted `config.json` with one model path;
  H. kit hooks on a borrowed deployment kit;
  I. patch catalogue (what was delivered this way, with switches);
  J. from mounts to baked image patches to upstream PRs / pinned wheels (public-harness delivery).
- Cross-links: no tree edges are declared for this node. Related nodes (not edges): `kernel-overlay-tool` (decode
  kernel overlay via import hooks, delivered through hook H), `run-automation` (role-scoped EXTRA hatches),
  `version-migration` (re-cutting runtime mounts on an engine upgrade), `image-provenance` (baked vs mounted patches),
  `live-config-verification` (verify the knob reached the process), `shell-harness-traps` (`:=` vs plain assignment),
  `capacity-probe-truncation` (the reduced-model leg of item G), `sender-queue-shard` and `offload-is-shuffled`
  (two patches delivered as mounts), `pp-integration-pitfalls` (the prefill `deepseek_v2.py` mount),
  `custom-ar-garble` (what `DECODE_CUSTOM_AR=1` turns on).

## How to run

Knobs and artifacts (see `items/command` for the full procedure with placeholders):

| knob / artifact | form | meaning |
|---|---|---|
| mount table TSV | `<host file>\t<container path>` per line | rendered by the engine launcher as `-v src:dst:ro`; launcher refuses a missing source (`invalid source mount`) |
| `LOCAL_MOUNTS` (harness name; call it `MOUNTS_TSV` in a new kit) | TSV path, both legs | the shared mount table; in the GLM-5.2 harness the base config hard-assigns it |
| `PREFILL_MOUNTS_ADD` / `DECODE_MOUNTS_ADD` | TSV path, one role | role-only mounts (e.g. prefill-only offloader patch, decode-only experiment) |
| `PREFILL_EXTRA_ENV` / `DECODE_EXTRA_ENV` (+ `*_EXTRA_ARGS_ADD`) | per-leg env / CLI | carry the patch's own switch (e.g. `LOCAL_XFER_SHARD=mix`, `LOCAL_NONFINAL_EVENT=orig`) |
| overlay dir | `${WORK}/src/sglang-<sha>/python/sglang -> /sgl-workspace/sglang/python/sglang:ro` | whole-tree overlay, one directory per commit sha |
| image ID pin | one row per node (`node<TAB>image<TAB>id`) | launcher refuses a node without a recorded image ID |
| kit hooks | `DECODE_CUSTOM_AR=1`, `DECODE_ENV_EXTRA="K=V ..."`, `PREFILL_ENV_EXTRA="K=V ..."`, `DECODE_MOUNT_EXTRA="src:dst:ro ..."` | default empty/0 = kit unchanged; required by the best stack (decode kernel overlay + two csv mounts) |

Procedure (a guide, not a gate: the steps below are a minimum bar for "the run tests what it claims"; adapt the
order and depth to the patch, and do not spend effort polishing trivia around them):
0. Before an image rebuild or a GPU run to test a patch, do the cheap analysis in `## Open directions` (read the
   target code path, search upstream for an existing fix, read the failing log). It often decides whether a mount,
   an overlay commit, an image bake or no patch at all is the right delivery.
1. Extract the image's source tree once per image ID (`docker create` + `docker cp` of the package root) and keep it
   next to the patches; record `sha256` of every image file you will replace as `<file>.orig`.
2. Write the patch as a full replacement file (`<module>.local-<purpose>.py`). Prefer default-off behaviour behind an
   env switch and a one-line log marker (`LOCAL-<TAG> ...`), so the same mount can run A and B arms.
3. Diff the mount against the image file and classify every hunk: pure insertions (`NaM,N`) vs changes (`NcM,N`) vs
   deletions. Re-check that the feature under test does not route through any mounted file, or that the change hunks
   are irrelevant to it (`items/code/classify_mount_diff.sh`).
4. Put the mount in the right table: both legs only if both need it; otherwise `*_MOUNTS_ADD`. Set mount-list
   variables AFTER sourcing the base config (item C).
5. Render the launch as a dryrun and token-diff it against the reference run's dryrun: the differences should be only
   node/IP and the intended mount/env; anything else means the run is not the one-variable change you intended.
6. On the running containers, verify: `docker inspect` shows the mount; the log marker line appears per rank;
   `sha256sum` inside the container equals the patched file; for a whole-tree overlay, `cd /tmp` before
   `python3 -c 'import sglang; print(sglang.__file__)'` and compare one known-changed file.
7. On every image bump: re-extract the image tree, re-diff each mount (base hash must equal the new image file or
   the patch must be re-cut), re-run positional audits (item F), and re-test whether each workaround is still needed.
8. When moving from single-file mounts to a whole-tree overlay, map every mount to branch content (folded commit,
   already upstream, cherry-pick) rather than mounting single files on top of the overlay (item D; this one is a
   correctness hazard, because the mount silently reverts branch code).

Measurement to read: not a throughput lever. The read-outs are (a) start-up/log evidence that the patch is active,
(b) the dryrun token diff, (c) the hunk classification, and (d) for a fix, the absence of the original failure
(scheduler wedge, LLVM abort) in the next run.

Decision rule (correctness of the experiment, not paperwork): trust a scored run's attribution to a patch when its
base hash matches the running image file (or it is part of the mounted overlay commit), the dryrun diff shows only the
intended change, and its log marker is present on every rank of the leg it targets. If one of these is missing, the
run may not test what it claims; GLM-5.2 had runs voided because env vars they set were read nowhere.

## Result

This node is a method; it has no throughput headline. What the method did on GLM-5.2:

| item | what happened | date | status | evidence |
|---|---|---|---|---|
| v0.5.21 KV-metrics PUSH made non-blocking (mount) | a blocking ZMQ send to an endpoint nothing binds wedged the prefill scheduler (debug round R001); mount sends `zmq.NOBLOCK`, drops on `zmq.Again`, warns once; carried on both legs in every v0.5.21 round | 2026-10-09..10-22 | fixed | experiment |
| v0.5.21 `_absorb_bmm_config` -> `None` (mount) | the image's hand-built absorb-BMM config at M=256 aborted Triton's LLVM backend in a prefill rank (R003); early `return None` lets aiter choose | 2026-10-09..10-22 | fixed | experiment |
| Mooncake region diagnostic (mount) | per-region `REGBASE ... interior=` log; all runs `interior=0`; behaviour-neutral | 2026-10-12..10-14 | info | experiment |
| additive-diff audit of the three mounts | `conn.py` 3283 -> 3336 lines, 3 insertion hunks (`82a83,133`, `382a434`, `507a560`), `defer_decode_allocation` unchanged (image :3075, mount :3128); `forward_mla_rocm` `158a159-162`; `kv_events_publisher` was claimed additive but has a change hunk `90c95,103` (harmless to the policy under test) | 2026-10-13 | info | code-read |
| mount-list overwrite found before launch | base config hard-assigns the mount TSV (base line 80); an overlay that set it before sourcing would silently lose the diagnostic mount; base default `CONC:=44` also had to be overridden (planned C48) | 2026-10-13 | info | code-read |
| DCP branch as whole-tree overlay on a v0.5.22 image | 23 GB image tar `docker load`ed per node, image ID recorded per node, launcher refuses unrecorded nodes; overlay base `fda84f80b7` is 90 commits ahead of the image's in-tree SGLang `eae134d61f`, compiled parts (sgl-kernel, aiter 0.1.25.dev178, triton 3.7.0) come from the image | 2026-10-21/22 | info | experiment |
| merge plan: no single-file mounts on the overlay | mounting `conn.<local>-xferfix2.py` would drop the DCP relayout in `mooncake/conn.py`; every mount mapped to branch content (noblock 36bc86517d, noabsorbcfg 4d1d6a647e, nonfinal-event e11f97495d + PP 6ee35f3617, #45483 idlefix 5fb03011d6 (PR closed 2026-10-27 as a duplicate of the open sglang #45156), is_shuffled c9394c114f; GTT #42553 in base; `XFER_SHARD=dest` = upstream) | 2026-10-21 | info | code-read |
| NextN fusion fix as idempotent applier + thin layer | class-anchored regex (the line had moved 36 lines between trees), skip-if-present, fail if marker absent; layer built in seconds vs 40-60 min rebuild that would reopen 7 DSA patches as variables; verification by importing the class in a GPU container | 2026-09-18 | kept (fix real, not the garble cause) | code-read |
| positional DSA patch audit (DP-vote slot 8) | upstream took slot 7 between nightlies 20260916 and 20260917, patch re-cut to slot 8; manual audit: 9 packed elements, index 7 = `prefill_cuda_graph_max_prefix_len`, index 8 = `int(can_run_draft_cuda_graph)`, unpack `[:,7].max()`, `[:,8].min()`; correct | 2026-09-18 | info | code-read |
| per-leg reduced model via mounted `config.json` | overlay `config.json` mounted over `${MODEL_DIR}/config.json` in one leg's container keeps one model path for router, validator and both legs | 2026-10-13 | info | code-read |
| kit hooks I07 | `DECODE_CUSTOM_AR`, `DECODE_ENV_EXTRA`, `PREFILL_ENV_EXTRA`, `DECODE_MOUNT_EXTRA` added to a teammate's kit; required for the best stack llr37 (= 48.2k stack run; decode kernel overlay + two aiter csv mounts) | 2026-10-24..10-28 | kept | code-read |
| later image bakes the fixes | per the patch inventory, the frozen image used for the 37-48k runs already bakes the S01 metrics-noblock and S02 absorb-BMM workarounds, so llr35/llr37 add no runtime mount for them; upstream status: S01 = PR #46820 (open, ready for review, not merged), S02 = issue #46829 (no workaround PR) | 2026-10-27 | info | code-read (inventory) |
| public-harness delivery plan | no overlay payload / launcher (it patches SGLang, overwrites libionic, replaces Mooncake: disallowed); install the deployment layer as a pinned GitHub-release wheel `--no-deps`; srt-slurm Draft #630 frontend; Infera #222 honours external `--kv-events-config` ports | 2026-10-28 | open | second-hand (teammate plan, official-source rule reads) |

Noise band and replicates: not applicable (no throughput claim). No run in this campaign measured the throughput cost
of the mounts themselves; the diagnostic mount is described as behaviour-neutral by its diff and by `interior=0` in
all runs, not by an A/B.

## Environment

- Hardware: 8 x AMD Instinct MI355X per node; same-node 1P1D P4D4 (`<node-A>`, prefill GPU0-3, decode GPU4-7) for the
  v0.5.21 mount work; cross-node `<prefill-node> -> <decode-node>` for the later stacks.
- v0.5.21 phase: `${IMAGE}` (SGLang v0.5.21-based ROCm image + Mooncake PR #4340 port + local patches),
  SGLang `0.5.21.dev20261008+g11b1fb21de`; patches mounted from `${KIT_DIR}/mounts-v0521/src/`.
- DCP phase: `${IMAGE}` built from public base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020` + Mooncake PR #4340
  port; in-image SGLang `0.5.22.dev20261020+geae134d61f`, aiter `0.1.25.dev178+g2bb549102`, triton
  `3.7.0+amd.rocm7.2.0`, torch `2.9.1+rocm7.2.0`, ROCm 7.2.0; overlay = SGLang `fda84f80b7` + PR #44322 merge + local
  commits (tree `93034eba91`).
- v0.5.19 phase (applier): `${IMAGE}` (SGLang v0.5.19 nightly 20260917 + 7 DSA patches).
- Best-stack phase: `${IMAGE}` frozen from Infera `fdbafb60` (SGLang v0.5.22-based), teammate's 2P1D kit
  (`${KIT_DIR}`: a reference PD example kit, Infera commit `06796e13`) + hooks I07.
- Details in `items/env/environment.md`.

## Watch out

- **Never mount a single file on top of a whole-tree overlay.** The mounted file replaces the branch version of that
  file, silently reverting branch commits (here: the DCP relayout in `mooncake/conn.py`, the PP wait-event fix in
  `prefill.py`). Map each mount to branch content instead.
- **Mount lists can be re-assigned by the base config.** In layered shell configs, `:=` defaults lose to an earlier
  export but a plain assignment in the base overwrites it. Set mount-list variables after sourcing the base; render
  and diff the dryrun to see the effective `-v` list.
- **"Additive only" must be checked, not assumed.** One of three mounts claimed additive had a change hunk. Classify
  every hunk against the exact image file of the image ID you run.
- **Positional patches can pass every automated check while wrong.** Slot-indexed packing (DP-sync tensor columns)
  needs a manual audit of absolute length and offsets on every base bump; "`Hunk succeeded at X (offset Y lines)`"
  is a line shift, not fuzz. Checking a read against its neighbours is not enough (the first audit made that mistake).
- **Line-addressed patches land in the wrong place when the file moves.** Anchor appliers on a syntactic landmark
  (class statement), skip if already applied, fail loudly if the marker is absent afterwards.
- **Verify in the real runtime.** Importing some model modules calls GPU queries at import time, so `docker build`
  cannot verify; run the check in a GPU container. Grepping the source is not proof either: Python's
  `__pycache__` bytecode is keyed on mtime, so a source grep can pass while a stale class is loaded. Inside containers `cd /tmp` before `import sglang` so a source tree
  in the working directory does not shadow the overlay.
- **One model path.** Routers and validators often assume a single model path for both legs; change a leg's model by
  mounting a file into that leg's container, not by pointing it at another directory.
- **Kit hooks turn things on.** `DECODE_CUSTOM_AR=1` enables decode custom all-reduce, which is implicated in garbled
  output with real acceptance (`custom-ar-garble`). All throughput numbers here used simulated acceptance; the
  delivery method says nothing about correctness.
- **Reconstructed launch strings are fragile.** One DCP round's driver env string was not captured and had to be
  reconstructed; record the exact rendered command (dryrun) and env at launch.
- **Public benchmark harnesses do not accept this delivery.** Inline patching, overwriting container files and
  replacing engine components with a rebuild are disallowed without a waiver; plan the upstream PR / pinned-wheel
  route early (item J). This plan is open and second-hand.
- Open: the exact `git archive` command for the overlay was not captured (an equivalent is given); a teammate planned to
  measure, patch by patch, which start-up patches are still needed on an unmodified nightly image (no result yet).

## Open directions

GLM-5.2 results here are priors, not rules. Not tried or not isolated:
- No A/B of the mounts' own cost: the diagnostic mount is "behaviour-neutral" by its diff and `interior=0`, not by a run.
- No systematic check that the overlay's Python (90 commits ahead) needs no compiled symbol the image lacks (item D).
- The per-patch "still needed on an unmodified nightly?" test was planned by a teammate; no result yet.
- The public-harness route (pinned wheel `--no-deps`, srt-slurm Draft #630, Infera #222) is open and second-hand.
- The exact overlay `git archive` command and one DCP round's driver env were not captured.
Where the conclusion could flip (inference): an engine whose patched code is compiled rather than Python makes
file mounts useless and pushes toward an image layer (item E); a harness that forbids container overwrites (InferenceX)
leaves only upstream PRs / pinned wheels; a newer image may already bake the fixes (S01/S02 were baked in the frozen
image, so llr35/llr37 carried no mount for them).
If this lever stalls (too many mounts, drift across bumps), consider the structural alternatives: fold mounts into an
overlay branch (item D, `version-migration`), bake into a recorded image (`image-provenance`), an import-hook overlay for
kernel swaps (`kernel-overlay-tool`), or upstream the fix (item J).
Cheap analysis before a rebuild or GPU run for a new patch:
- Code: open the target function with LSP/serena in the extracted image tree of the exact image ID (GLM-5.2 examples:
  the metrics ZMQ PUSH send in `kv_events_publisher.py`, `_absorb_bmm_config` in `forward_mla_rocm.py`,
  `_get_local_tensor` in `dp_attn.py`, `GlmMoeDsaForCausalLMNextN` in `glm4_moe.py`); classify the diff hunks (item B).
- Upstream: `gh search prs/issues` for the symbol and the error text (GLM-5.2: #46820, #46829, #45483 -> #45156, #45484,
  #42553, #44322); an open or merged fix may replace the mount or show it is already in the image.
- Logs: the failing run's own evidence (R001 scheduler wedge on a blocking ZMQ send, R003 LLVM abort at M=256), the
  per-rank log marker, `docker inspect` mounts, the dryrun token diff.
- Decisive / unnecessary: if the image file already contains the fix or the marker is absent, no GPU run is needed
  (fix the delivery first); a run is worth it only when it discriminates "patch active and failure gone" vs "still fails".

## Sub-items

### A. Single-file bind mounts and the mount table (v0.5.21 required runtime mounts)

Every v0.5.21 round mounted three files read-only over the image, on both legs, from one TSV:

| mounted file (desensitized name) | image path (`/sgl-workspace/sglang/python/sglang/srt/...`) | what | why |
|---|---|---|---|
| `kv_events_publisher.local-noblock.py` | `managers/scheduler_components/kv_events_publisher.py` | metrics ZMQ PUSH sent with `zmq.NOBLOCK`, dropped on `zmq.Again`, one warning | R001: blocking send to an endpoint nothing binds wedged the prefill scheduler |
| `forward_mla_rocm.local-noabsorbcfg.py` | `models/deepseek_common/attention_forward_methods/forward_mla_rocm.py` | `_absorb_bmm_config` returns `None` | R003: the image's hand config at M=256 aborted Triton's LLVM backend |
| `conn.local-regbase.py` | `disaggregation/mooncake/conn.py` | logs `REGBASE ... interior=` per registered region | diagnostic for the Mooncake #4340 relocation fix; all runs `interior=0` |

Desensitized diffs of the first two are in `items/code/`. A teammate's config comparison lists the same two as
"required on v0.5.21" and reports them byte-identical to this kit's copies (second-hand). Later, role-scoped tables
added a prefill-only `offloader.local-attrs.py` (`utils/offloader.py`, `is_shuffled` carry, upstream PR #45484) and
experiment mounts (`conn.local-xferfix2.py` with `LOCAL_XFER_LOG` / `LOCAL_XFER_SHARD`, `prefill.local-nonfinal-event.py`
with `LOCAL_NONFINAL_EVENT`), each default = image behaviour plus logging. The launcher renders each TSV row as
`-v src:dst:ro` and exits if a source is unreadable.

### B. Additive-diff verification against the image file

Before a planned policy experiment (`prefill_complete`), each mount was diffed against the file from the extracted
image tree (image ID recorded): see the Result table. Classification rule: `a` hunks = pure insertions (upstream
logic intact), `c`/`d` hunks = changed/removed upstream lines (must be justified and checked against the feature
under test). The verify pass caught that the noblock mount is not insertion-only (`90c95,103`). The audit also
listed the files of the feature under test that are NOT mounted, so the image version of that logic was known to run.
Helper: `items/code/classify_mount_diff.sh` (written for this handoff; reproduces the manual `diff` classification).

### C. Base config re-assigns the mount list; stackable config overlays

The GLM-5.2 harness used one overlay file per variable, each sourcing its base, e.g.
`offload overlay -> tok/detok 4/4 overlay -> per-node image-ID overlay -> E2-target (':=' defaults: HiCache 450,
SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512, index_share false, decode mem 0.95) -> v0.5.21 base`, and per-round env
files set node/IP/job/round plus `KEY=VALUE` overrides. Overrides are exported before the config is sourced, so they
win only over `:=` knobs. The base assigns the mount TSV unconditionally (base line 80); the image-ID overlay sets the
diagnostic TSV after sourcing the base (its lines 33-36). An overlay that exports the mount list before sourcing is
overwritten. `CONC` and `DECODE_MAX_RUNNING` were not checked for `:=` form, so the safe order is: source the base
chain, then set every knob. Tool to see the truth: render the dryrun and token-diff it against the reference.

### D. Whole-branch overlay on a pinned image

For the DCP decode branch the runs mounted `git archive` of the branch's `python/` read-only over the image's
`python/sglang`, one directory per sha (equivalent command in `items/command`; the exact command was not captured).
The image was a locally built v0.5.22 image (base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020` + Mooncake
#4340 port), shipped as a 23 GB tar and `docker load`ed per node; image IDs were recorded per node and the launcher
refused a node without a row. Compiled components (sgl-kernel, aiter, triton) come from the image while Python comes
from the overlay, which was 90 commits ahead of the in-image SGLang: check that the overlay's Python does not need
kernel symbols the image lacks (inference: the runs worked, but no systematic check is recorded). Rule learned when
merging the single-file-mount stack into the overlay stack: one source of truth per code tree; port mounts as commits.

### E. Idempotent class-anchored applier + thin image layer

The GLM-5.2 NextN draft inherited a `fused_shared_experts_architecture` value that could never match the rewritten
draft arch string, so shared-experts fusion was silently disabled. The fix was one class attribute. Delivery:
`apply_nextn_fusion_fix.sh` (in `items/code/`, desensitized) regex-anchors on
`class GlmMoeDsaForCausalLMNextN(DeepseekV3ForCausalLMNextN):`, inserts the attribute, skips if the marker exists,
exits non-zero if exactly one match is not found or the marker is absent afterwards. A two-line Dockerfile layers it
over the existing image (seconds; a rebuild would take 40-60 min and reopen 7 DSA patches as variables). Verification
by importing the class in a GPU container (`docker build` has no GPU and the module queries the device at import).
The fix was real but was not the cause of the garble being chased (`custom-ar-garble`).

### F. Positional (slot-indexed) patches

`draft_cuda_graph_dp_vote` packs a flag into the DP-sync tensor. Between nightlies 20260916 and 20260917 upstream
took slot 7, so the patch was re-cut to slot 8. A mis-anchor would compile and pass the bytecode-marker verification
while reading a prefix length as a boolean. Audit by hand in the built image: `_get_local_tensor` packs 9 elements
(0 num_tokens, 1 num_tokens_for_logprob, 2 can_run_decode_cuda_graph, 3 is_extend_in_batch, 4 local_can_run_tbo,
5 local_forward_mode, 6 can_run_prefill_cuda_graph, 7 prefill_cuda_graph_max_prefix_len, 8 can_run_draft_cuda_graph);
unpack reads `[:, 7].max()` and `[:, 8].min()`. Verified correct. The first audit had only checked that the read side
matched its neighbours; a peer's one-line command checked the absolute layout.

### G. Per-leg model variant with one model path

The harness used one `MODEL` for both legs' `--model-path`, the router tokenizer path and the AgentX validator (which
raises if a leg's model path differs). To run a reduced-expert model on one leg (`capacity-probe-truncation`), the
overlay `config.json` was mounted over `${MODEL_DIR}/config.json` inside that leg's container only, via that leg's
`*_MOUNTS_ADD`. The overlay config refuses any other `*_MOUNTS_ADD` (merge TSVs first).

### H. Kit hooks on a borrowed deployment kit (I07)

For the 37-48k stacks the team used a teammate's 2P1D kit. Four default-off hooks were added (diff in
`items/code/kit-hooks-I07.patch`): `DECODE_CUSTOM_AR=1` strips `--disable-custom-all-reduce` from the decode args;
`DECODE_ENV_EXTRA` / `PREFILL_ENV_EXTRA` add `-e K=V` per role; `DECODE_MOUNT_EXTRA` adds a space-separated list of
`src:dst:ro` mounts to the decode container (made a space-separated list on 10-26, for overlay + csvs). The variables
are also added to the kit's forwarded-variable list, otherwise they do not reach the remote worker. The best stack
llr37 used them for the decode kernel overlay (`DECODE_MOUNT_EXTRA` entry `${KIT_DIR}/overlay:/local_overlay:ro`
plus `DECODE_ENV_EXTRA="PYTHONPATH=/local_overlay LOCAL_KF_SPARSE=1 LOCAL_KF_INDEXER=1 LOCAL_KF_MOE=1 ..."`; the
overlay directory name is desensitized) and the two aiter tuned-GEMM csvs, each mounted as a new file under the
image's `aiter/configs/model_configs/` directory; `PREFILL_ENV_EXTRA="SGLANG_PP_COMM_OVERLAP=1"` in the same site file. The kit itself also mounts a patched
`deepseek_v2.py` on the prefill (PP non-first-stage hidden-size fix) and the host `libionic.so`.

### I. Patch catalogue (what went through these channels)

Seven patch sets, each a mount or overlay over a pinned image, each env-switched where behaviour changed:
(1) `mooncake/conn.py` KV-sender instrumentation + queue sharding (`LOCAL_XFER_LOG`, `LOCAL_XFER_SHARD=dest|room|mix`;
see `sender-queue-shard`), plus layer-parallel transfer; (2) `prefill.py` non-final-chunk wait-event switch
(`LOCAL_NONFINAL_EVENT=orig|launch|off`); (3) eager-runner idle-batch attention-metadata fix (upstream PR #45483, closed 2026-10-27 as a duplicate of the open sglang #45156);
(4) offloader `is_shuffled` carry-over (upstream PR #45484; see `offload-is-shuffled`); (5) router PD DP-rank affinity
(`router-dp-rank-affinity`); (6) NextN shared-experts-fusion class attribute (item E); (7) synthetic expert8 model
(item G). Outcome numbers live in the linked nodes, not here.

### J. From mounts to baked patches to upstream / pinned wheels

The delivery forms seen across the campaign phases (not one linear pipeline; the frozen image of the 37-48k stacks
came from a different recipe than the DCP overlay branch): runtime mount (v0.5.21) -> folded commit on the overlay
branch (v0.5.22 DCP) -> behaviour baked into the frozen image recipe (37-48k stacks) -> upstream PR / issue (noblock =
PR #46820, open and ready for review as of 10-27; absorb-BMM = issue #46829, no workaround PR). For a public benchmark (InferenceX) a teammate's plan (10-28, open, second-hand) drops the
deployment layer's own overlay payload/launcher because it patches SGLang at start-up, overwrites the image's
`libionic`, and replaces Mooncake with a rebuild, all disallowed by the harness review checklist; instead the router /
engine wrapper is installed as a pinned GitHub-release wheel (`--no-deps`, LMCache ROCm precedent), launched through
srt-slurm Draft #630 (`frontend.type: infera`, etcd discovery), with Infera #222 honouring external
`--kv-events-config` ports and the host `libionic` mounted read-only. Lesson: package custom layers the way the
target harness already accepts, and keep a per-version list of runtime fixes with a "still needed?" test.

## Sources

- pack-up v0521-hicache-sensitivity (2026-10-14), patches/README (three runtime mounts, mount TSV).
- pack-up v0521-prefill-complete (2026-10-14), analysis/research/pc_mounts (mount diff audit + VERIFY section).
- pack-up v0521-offloaderv2 (2026-10-15), offload / E2-target config overlays; pack-up offloaderv2-burst-c56c64
  (2026-10-19), REPRODUCE §2 config chain.
- pack-up v0521-g4tune-xfer (2026-10-20), patches/README (conn xferfix2, nonfinal-event, offloader attrs).
- pack-up dcp4-pd (2026-10-22): spec/design/phase6_merge §0, HANDOFF_r5b §4, REPRODUCE §0/§a.1/§a.4, environment
  §Software.
- pack-up mtp-garbled-decode-rootcause (2026-09-18): scripts/apply_nextn_fusion_fix.sh, Dockerfile.nextnfix, notes §4.
- pack-up 1p1d-samerail-c32-c40 (2026-09-18), notes §2.
- pack-up v0521-prefill-kv-bottleneck (2026-10-14), notes "Harness gotchas"; v0521-hicache-sensitivity
  research/res_harness §b.
- patch inventory (2026-10-27): INDEX §I01-I07, patches I07/S01/S02, PUBLIC_REPRODUCE §3.
- teammate notes: config comparison v0.5.19 vs v0.5.21 §4.2; InferenceX publish plan (2026-10-27/28) §1, §5.7.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/Dockerfile.nextnfix` (unreleased historical overlay, diff or raw log).
- `items/code/kit-hooks-I07.patch` (unreleased historical overlay, diff or raw log).
- `items/code/kv-events-metrics-send-noblock.v0521.patch` (unreleased historical overlay, diff or raw log).
- `items/code/rocm-absorb-bmm-config-off.v0521.patch` (unreleased historical overlay, diff or raw log).

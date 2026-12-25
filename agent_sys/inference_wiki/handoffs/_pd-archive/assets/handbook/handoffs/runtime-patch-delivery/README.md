# Delivering engine patches: runtime mounts, overlays, kit hooks

Completed diagnostic/reproduction procedure and selected observed outputs.

What it is: the method used on GLM-5.2 to get engine changes (bug fixes, workarounds, diagnostics, experiment switches, tuned config files) into the serving containers without rebuilding the image for every change. Four delivery forms were used, each with its own rules and traps:

1. **Single-file bind mounts** (`-v <patched file>:<image path>:ro`), listed in a TSV mount table, shared by both legs or role-scoped (prefill-only / decode-only). Used for the whole v0.5.21 phase. 2. **Whole-tree read-only overlay**: `git archive` of a modified SGLang branch's `python/` mounted over the image's `python/sglang` on a pinned image. Used for the DCP decode branch on v0.5.22. 3. **Thin image layer with an idempotent applier**: a script that edits one class attribute, anchored on a syntactic landmark, layered over an existing image in seconds instead of a 40-60 min rebuild. 4. **Kit hooks**: minimal, default-off variables in a borrowed deployment kit (`DECODE_CUSTOM_AR`, `DECODE_ENV_EXTRA`, `PREFILL_ENV_EXTRA`, `DECODE_MOUNT_EXTRA`) so that the best stack's overlay and csv mounts could be added per role without forking the kit.

When it applies: any PD tuning campaign on a pinned engine image where fixes and experiments arrive faster than images can be rebuilt and re-verified, and where the two legs need different code (prefill-only patch, decode-only kernel overlay, one leg with a modified model config). It is the plumbing under every other lever in this tree.

## Source and conditions

Original recorded handoff: `runtime-patch-delivery`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| v0.5.21 mount: KV-metrics PUSH non-blocking |  | debug round R001 (prefill scheduler wedged on a blocking ZMQ send) |
| v0.5.21 mount: Mooncake region diagnostic | interior=0 in all runs | image conn.py |
| additive-diff audit of 3 mounts | conn.py 3283 -> 3336 lines, hunks 82a83,133 / 382a434 / 507a560; forward_mla_rocm 158a159,162; kv_events_publisher change hunk 90c95,103 | image file of image ID 9d755dd6 |
| base config re-assigns mount TSV | base line 80 hard-assigns; image-ID overlay sets it after sourcing (lines 33-36) | planned overlay |
| DCP branch as whole-tree overlay | overlay tree 93034eba91 over image sha256:5b6565ef...; image sglang eae134d61f is 90 commits behind overlay base fda84f80b7 | image in-tree sglang |
| merge plan: no single-file mounts on the overlay | each mount mapped to a branch commit (36bc86517d, 4d1d6a647e, e11f97495d + 6ee35f3617, 5fb03011d6, c9394c114f; #42553 in base; XFER_SHARD=dest = upstream) | v0.5.21 single-file mount stack |
| positional DSA patch audit (DP-vote slot 8) | 9 packed elements; index 7 = prefill_cuda_graph_max_prefix_len, index 8 = can_run_draft_cuda_graph | bytecode-marker verification (cannot catch slot misalignment) |
| per-leg reduced model via mounted config.json |  | single MODEL path for both legs, router and validator |
| kit hooks I07 | DECODE_CUSTOM_AR / DECODE_ENV_EXTRA / PREFILL_ENV_EXTRA / DECODE_MOUNT_EXTRA | teammate's unmodified 2P1D kit |

## Procedure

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

## Applicability

Used across the GLM-5.2 PD campaign on MI355X from 2026-09-18 to 2026-10-28 with SGLang ROCm images: a thin-layer applier on a v0.5.19 nightly image, single-file mounts on a v0.5.21-based image (same-node P4D4), a whole-tree overlay (tree `93034eba91`) on a pinned v0.5.22-based image for the DCP decode branch, and kit hooks on a teammate's 2P1D kit run as a cross-node 4+4 best stack. The checks establish that a patch was delivered and active, not a throughput or correctness effect, and the line numbers, hunks and slot offsets are specific to those image trees.

## Watch out

1. Never mount a single file on top of a whole-tree overlay. The mounted file replaces the branch version and silently reverts branch commits (here it would have dropped the DCP relayout in `mooncake/conn.py` and the PP wait-event fix in `prefill.py`), so map each mount to branch content instead.
2. Set mount lists and other knobs after sourcing the base config. A plain assignment in the base overwrites an earlier export while `:=` defaults do not; render the dryrun, token-diff it against the reference and record the exact rendered command, image ID and overlay sha at launch.
3. Check every "additive only" claim. One of three mounts described as additive had a change hunk (`90c95,103`); classify every hunk against the file of the exact image ID you run and re-diff after each image bump.
4. Positional and line-addressed patches fail silently. A slot-indexed patch can compile and pass bytecode-marker checks while reading the wrong field, so audit the absolute pack length and offsets by hand; anchor appliers on a syntactic landmark such as the class statement, skip when already applied and fail when the marker is absent afterwards.
5. Verify in the real runtime. Some model modules query the GPU at import, so `docker build` cannot verify them, and a source grep can pass while stale `__pycache__` bytecode is loaded; use a GPU-container import, a per-rank log marker and `sha256sum` inside the container, and `cd /tmp` before `import sglang`.
6. Keep one model path for both legs. Routers and validators assume a single model path, so change one leg's model by mounting `config.json` over that path in that leg's container only.
7. Kit hooks turn features on. `DECODE_CUSTOM_AR=1` enables decode custom all-reduce, which is implicated in garbled output under real acceptance, and every hook variable must also be in the kit's forwarded-variable list; patch delivery says nothing about correctness.
8. Public benchmark harnesses do not accept this delivery. The InferenceX review checklist rejects inline patching, overwritten container files and rebuilt engine components without a waiver, so plan the upstream-PR or pinned-wheel route early and re-test on every engine upgrade whether each workaround is still needed.

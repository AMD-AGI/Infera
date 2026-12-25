# Image provenance: in-image commits, not tags

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the pitfall (and the verification method that answers it) that the engine container you benchmark is not identified by its tag, and not reliably by its image ID either. Over the GLM-5.2 PD-AgentX campaign (2026-09-18 .. 2026-10-28) six distinct identity failures showed up:

Applies to: every model and every deployment shape; it matters most in PD disaggregation because two legs on two nodes must run the same engine build, and in campaigns that patch the engine (overlays, thin layers, runtime mounts).

Transferability: [agnostic] (container practice). The concrete IDs, commit numbers and file names are GLM-5.2 / SGLang-ROCm specific; the method transfers unchanged.

Takeaway for a new model: identify every run by what is INSIDE the container, not by the tag: the engine version string with its `+g<commit>`, the actual source HEAD plus `git status`/diff of the installed tree, the aiter and Mooncake commits, the sha256 of the loaded native libraries (transfer engine `.so`, HIP/ROCr runtime), the RootFS layer DiffID list, and the list of runtime mounts. Pin the expected image ID per node and let the launcher stop on a mismatch; key compile caches so a re-ID cannot silently empty them; verify patches the way they run (GPU-attached import, or fresh bytecode compiled from the installed source plus a `__pycache__` freshness check), never by grepping source. Before blaming "the image" for a regression, hash the suspected component in both images.

## Source and conditions

Original recorded handoff: `image-provenance`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| tag drift (c29bd17/b02ab81 -> 402df1e/2c71811) | ITL p50 43.00/46.09/46.51 ms (C32/C48/C64); C96 12.36 ms | 9.9-11.8 ms known-good |
| thin layer per node | IDs fd7220a5 vs 972d8fd9 | per-node runtime checks |
| import check inside docker build | No HIP GPUs are available | post-build GPU-attached docker run |
| overlay2 vs containerd store | IDs fd7220a5 vs 291f148a; DiffID list sha 82048ee5...870887cd on both (72 layers) | content identity |
| tar load on a fresh node | ID 291f148a; 72 DiffIDs match | deployment fd7220a5 |
| R020 runtime-lib hashes | libamdhip64 / libhsa-runtime64 byte-identical across 3 images | suspected ROCr/HIP regression |
| EXPECTED_IMAGE_ID per node | 9d755dd6 on the build node + loaded nodes (8 total), e8e2838f on 1 (re-ID), 9872bbda own build | launcher refuses mismatch |
| 'v0.5.21' image base | main 11b1fb21de, ahead 540 / behind 2 vs tag | v0.5.21 tag |
| actual tree in that image | HEAD 9f5d8712 + 353-line local diff | recorded 11b1fb21de |
| JIT cache re-key after re-ID | seeded cache copied under e8e2838f | cold JIT otherwise |
| partial cache warm-up hang | 4 .so vs 16 + stale lock; warm-up failed after 30 min | re-seeded cache: warm-up 61 s |
| rebuild from Infera fdbafb60 Dockerfile | 37392 | teammate build 37,310 |
| llr37 baked vs mounted audit |  | frozen image Dockerfile |

## Procedure

There is no throughput lever here; this is a procedure to use at image builds, node moves and before any "the image
changed" conclusion. `items/command` has the commands in placeholder form; `items/code/verify_image_markers.py` is a
GPU-free patch-marker verifier. Treat the steps below as guidance and a minimum bar, not a checklist to polish: the
point is that every compared run can be tied to what actually ran. Spending time on cosmetic completeness (every
column of the table for every run) is a waste; spend it where a wrong identity would change a conclusion.

Identifiers worth recording (per run, per leg; the first three plus the mount list are the useful minimum):

| what | how to read it | why |
|---|---|---|
| engine version incl. commit | `python3 -c "import sglang; print(sglang.__version__)"` (e.g. `0.5.21.dev20261008+g11b1fb21de`) | tag names and version labels hide hundreds of commits |
| actual source tree | `git -C <engine src> rev-parse HEAD; git status --short; git diff > image_local.diff` inside the image | the version string can lag the tree (S3) |
| aiter / Mooncake / Infera commits | aiter git SHA (GPU-free; `aiter.__version__` needs a GPU), build ARGs (`SGLANG_SHA`, `AITER_SHA`, `MOONCAKE_GIT_REF`) | the tag-drift root cause was build ARGs not forwarded (S1) |
| loaded native libs | `sha256sum $(python3 -c 'import mooncake.engine as e; print(e.__file__)')`, `sha256sum libamdhip64.so* libhsa-runtime64.so*` | proves which binary runs; refutes "runtime regression" claims (S5) |
| image content | `docker image inspect --format '{{range .RootFS.Layers}}{{println .}}{{end}}'` piped into `sha256sum` | equal across storage backends, unlike `.Id` (S4) |
| image ID per node | `docker image inspect --format '{{.Id}}'` -> `EXPECTED_IMAGE_ID` per node | launcher guard; caches keyed by it must follow |
| node platform | kernel, amdgpu driver | different pools ran different drivers (S4) |
| mounts | the bind-mount list of each container (`docker inspect`) | baked vs mounted (S7) |

Suggested procedure:
0. Analyse before spending GPU hours (see "Open directions"): when a result is suspected to come from "the image",
   first diff identities - in-image engine commit and local diff, `gh api .../compare` for the PRs in question,
   sha256 of the suspected `.so` in both images, RootFS DiffIDs. Run a GPU A/B only if these differ in the component
   you blame, and then with the image as the single variable.
1. Build with explicit commit ARGs (engine, aiter, transfer engine) and a pinned base digest; after the build,
   check in the image that the version string carries the commit you asked for.
2. Verify patches without relying on source greps: either a GPU-attached import check
   (`docker run --device /dev/kfd --device /dev/dri ...`) or compile the installed source to fresh bytecode outside
   the tree and check the markers in the compiled code, plus a check that any `__pycache__/*.pyc` in the image is
   fresh or absent (S2). Dropping `__pycache__` after patching inside a build layer avoids the question.
3. Ship to the other leg by `docker save | docker load` (or a pinned registry digest). Compare RootFS DiffID lists,
   not image IDs. Record each node's loaded image ID in the per-node `EXPECTED_IMAGE_ID` map; a launcher guard on an
   empty or mismatching value is cheap protection against comparing different engines.
4. After a re-ID, re-key or re-seed caches keyed by image ID (aiter JIT, triton) and check completeness before launch
   (`.so` count per role vs a known-good node; no `lock_*` files; no KFD processes) - a partial cache can hang warm-up.
5. Keep a recipe manifest: image identity (steps 1-3) + mount list + site/env file. When moving to a newer upstream,
   check PR containment with `gh api repos/<owner>/<repo>/compare/<pr_merge_sha>...<image_commit> --jq .status`
   ("ahead"/"identical" = contained) rather than the version label; do not re-apply a fix that is already baked
   (different revisions of the same fix can conflict).
6. A/B a new nightly as a single variable.

Decision rule: runs without a recorded in-image identity (engine commit + transfer-engine `.so` hash + image ID per
node + mount list) are weak evidence when compared with other runs; a mismatching `EXPECTED_IMAGE_ID` is a reason to
stop and re-check the image before launching, because it means the two legs or two runs may not be the same engine.

## Applicability

This is a container-identity procedure with no throughput claim. It was exercised during the GLM-5.2 PD campaign (2026-09-18 to 2026-10-28) on 8 x MI355X nodes in cross-node and same-node 1P1D shapes, across four generations of SGLang ROCm images (v0.5.18-era to v0.5.22-based), ROCm 7.2, Mooncake, and docker 29.6.x with either the overlay2 or the containerd image store. It applies to every model and deployment shape, most of all when two PD legs on different nodes must run one engine build and the engine is patched by overlays, thin layers or runtime mounts; the IDs, commits and file names are GLM-5.2 and SGLang-ROCm specific.

## Watch out

1. A tag is not an identity, and neither is an image ID. Equal IDs across nodes did not catch a drifted rebuild, while thin-layer builds per node, overlay2 versus containerd stores and `docker load` re-IDs gave different IDs for the same content; compare RootFS DiffID lists and in-image commits.
2. Version labels hide hundreds of commits, and the version string can lag the installed tree: the "v0.5.21" image held a later HEAD plus a 353-line local diff. Check PR containment against the image commit and read code from the tree inside the image.
3. `docker build` has no GPU, and importing the ROCm SGLang model module calls `torch.cuda.get_device_properties(0)`. Import-check after the build with `/dev/kfd` and `/dev/dri`, or compile fresh bytecode and check `__pycache__` freshness; a source grep can pass while a stale `.pyc` runs, so drop `__pycache__` after patching.
4. Caches keyed by image ID (aiter JIT) are empty after a re-ID and dangerous when half-built: a partial cache with a stale build lock coincided with a warm-up that failed after 30 min. Re-seed with `cp -an` and check the `.so` count per role (16 prefill / 14 decode here), zero `lock_*` files and zero KFD processes before launch.
5. Pin `EXPECTED_IMAGE_ID` per node and let the launcher stop on a mismatch or an empty value. Add a new node in a new config copy, never in a config that a running chain re-sources.
6. Before blaming "the image", hash the suspect component in both images. The HIP/ROCr runtime was byte-identical across three images, and the real cause was a PID collision between the two legs.
7. Rebuilds from the same Dockerfile commit are not byte-identical when the base or build-time dependencies float: pin the base by registry digest and record the resulting ID, pip freeze and build log. Do not stack current-main PRs onto a frozen image that already bakes earlier revisions of the same fixes.
8. Record kernel and amdgpu driver per run, because node pools differed under one image (effect not measured). Open recording gaps: one re-ID's content identity rests on a harness comment, the Infera commit inside the v0.5.22-based image is unknown (`__commit_id__ = None`), and quoted throughput used simulated MTP acceptance.

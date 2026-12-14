# Image provenance: in-image commits, not tags

## Purpose

What this node is: the pitfall (and the verification method that answers it) that the engine container you
benchmark is not identified by its tag, and not reliably by its image ID either. Over the GLM-5.2 PD-AgentX
campaign (2026-09-18 .. 2026-10-28) six distinct identity failures showed up:

1. a tag that silently pointed at a rebuild from different sglang/aiter commits caused a ~4x decode ITL regression
   (second-hand, earlier campaign);
2. the image everyone called "v0.5.21" was upstream `main` of 2026-10-08 (540 commits ahead of / 2 behind the
   v0.5.21 tag), and its actual source tree was two commits later plus a 353-line uncommitted local diff;
3. the same content shows different top-level image IDs on different nodes (independent thin-layer builds,
   different docker storage backends, `docker load` re-IDs) - and a harness that keys JIT caches by image ID then
   runs cold or hangs on a half-built cache;
4. two images that "differ" were in fact byte-identical in the component being blamed (HIP/ROCr runtime), and the
   real variable was elsewhere;
5. rebuilding the "same" image from the same Dockerfile commit does not give the same bytes (nightly base drift);
6. a recipe is image + mounted patches + env, and patches baked into the image must not be applied again.

Applies to: every model and every deployment shape; it matters most in PD disaggregation because two legs on two
nodes must run the same engine build, and in campaigns that patch the engine (overlays, thin layers, runtime mounts).

Transferability: [agnostic] (container practice). The concrete IDs, commit numbers and file names are GLM-5.2 /
SGLang-ROCm specific; the method transfers unchanged.

Takeaway for a new model: identify every run by what is INSIDE the container, not by the tag: the engine version
string with its `+g<commit>`, the actual source HEAD plus `git status`/diff of the installed tree, the aiter and
Mooncake commits, the sha256 of the loaded native libraries (transfer engine `.so`, HIP/ROCr runtime), the RootFS
layer DiffID list, and the list of runtime mounts. Pin the expected image ID per node and let the launcher stop on
a mismatch; key compile caches so a re-ID cannot silently empty them; verify patches the way they run (GPU-attached
import, or fresh bytecode compiled from the installed source plus a `__pycache__` freshness check), never by
grepping source. Before blaming "the image" for a regression, hash the suspected component in both images.

## Tree position

- Parent handoff: `ops` - Operations: bring-up, images, nodes, hygiene.
- Ancestors: `ops` -> `root` (PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none (leaf).
- Inline sub-nodes: none assigned in the tree; covered here as subsections S1-S7 (see "Sub-items").
- Cross-links (edges from tree.final.json): none recorded for this node.
- Related siblings under `ops` (not formal edges): `jit-cache-warmup` (cache seeding, stale aiter locks - the
  cache side of S4), `runtime-patch-delivery` (how mounts/overlays are delivered - the patch side of S7),
  `version-migration` (why the exact engine commit matters across versions), `samenode-pid-collision` (the real
  cause behind the S5 "different image" suspicion); under `methodology`: `live-config-verification` (verify the
  knob reached the process).

## How to run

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

## Result

What happened on GLM-5.2 (MI355X, SGLang v0.5.18..v0.5.22-based ROCm images, PD 1P1D). No throughput delta belongs
to this node; the rows are the observations that establish the pitfall and the method. Node labels <node-A>.. are
distinct physical nodes; each row is one observation (n = 1) unless stated.

| # | observation | value | reference / comparison | date | status | evidence |
|---|---|---|---|---|---|---|
| 1 | Tag drift: an image tag whose name encoded sglang `c29bd17` / aiter `b02ab81` had been rebuilt and actually held `402df1e` / `2c71811` | decode ITL p50 C32/C48/C64 = 43.00 / 46.09 / 46.51 ms; C96 12.36 ms on the same bad image | known-good image ~9.9-11.8 ms | before 2026-09-18 (earlier v0.5.18 campaign; exact date and deployment shape not recorded) | fixed on the build side (anti-recurrence Infera commit `24ec6e2`; its contents not re-read here); whether the ITL behaviour recurs on later nightlies was left open by the register | second-hand (harness issue register) |
| 2 | Thin source-only layer (upstream sglang PR #37152) built independently on two nodes on top of independently built bases | image IDs `fd7220a5...` vs `972d8fd9...` (bases `6d6393c4` vs `e17780d2`) | per-node GPU-attached runtime checks a-d PASS on both; `.orig` backup sets (7 DSA patch files) identical | 2026-09-18 | info | experiment |
| 3 | Import check inside `docker build` | `RuntimeError: No HIP GPUs are available` on both nodes (module import of the model file pulls an fp8 kernel module that calls `torch.cuda.get_device_properties(0)`) | moved to post-build `docker run --device /dev/kfd --device /dev/dri` | 2026-09-18 | fixed | experiment |
| 4 | Same image on an overlay2 (legacy store, docker 29.6.1) node and a containerd-snapshotter node (docker 29.6.2) after `docker save` piped into `docker load` | top-level IDs `fd7220a5...` vs `291f148a...`, `.Size` 66,252,559,778 vs 66,713,112,973; RootFS DiffID list (72 layers) sha256 `82048ee5...870887cd` on both | content identical; in-image sglang `0.5.19.dev20260917+ga9fb1c3238` and patch markers PASS | 2026-09-22 | info | experiment |
| 5 | Same transfer: raw `docker save` over ssh piped into `docker load`, no tar staged | ~5 min 37 s for the ~66 GB image (~115 MB/s measured stream rate) | gzip rejected (layers already compressed) | 2026-09-22 | info | experiment |
| 6 | Image tar loaded on a fresh node | ID read `291f148a...` (containerd manifest digest) vs deployment `fd7220a5...`; all 72 DiffIDs match; in-container sglang `a9fb1c3238`, aiter `4ad99832`, triton 3.7.0 | reference environment record | 2026-10-08 | info | experiment |
| 7 | "Runtime regression" suspicion: v0.5.21 image + legacy IPC failed KV import 3x (`hipIpcOpenMemHandle` error 201) while v0.5.19 + legacy passed | three images (v0.5.19 `fd7220a5`, v0.5.21 `a3a45025`, v0.5.21 + Mooncake PR #4340 port `9872bbda`) share byte-identical `libamdhip64` (`36fb0b13...`) and `libhsa-runtime64` (`c534feb1...`), rocm-core 7.2.0-43, same torch; v0.5.19 and v0.5.21 share the Mooncake engine `.so` (`f22b1364`); env differs only in `AITER_COMMIT` | suspicion refuted; the real variable was PID layout (prefill DP0 and decode DP0 both pid 973 in private PID namespaces; CLR same-PID guard) | 2026-10-10 | info (see `samenode-pid-collision`) | experiment |
| 8 | Per-node image pin: `EXPECTED_IMAGE_ID` map in the harness config; launcher refuses a mismatch, `up` refuses an empty value | the v0.5.21 + Mooncake-port image had `9d755dd6...` on its build node and kept it on the other loaded nodes recorded (8 nodes in total), re-IDed to `e8e2838f...` on one node; a node with its own build had `9872bbda...`; unknown node -> exit 2 | acceptance = loaded Mooncake `engine.so` sha256 + verify scripts `fail=0` | 2026-10-10 .. 10-13 | kept (method) | experiment |
| 9 | Version label vs actual base | image `_version.py` = `0.5.21.dev20261008+g11b1fb21de` = upstream main 2026-10-08; `compare v0.5.21...11b1fb21de` = diverged, ahead 540 / behind 2; #40703 in image not in tag; #43407, #43442, #43173 not in image | v0.5.21 tag (released 2026-10-02) | 2026-10-12 | info | official source (gh compare) |
| 10 | Actual source tree in that image | HEAD `9f5d8712` (2 commits after `11b1fb21de`, which earlier kits recorded) + uncommitted 353-line local diff (DSA page-table trim, DSA indexer row trim/clip, HIP rejection sampling off on PD decode, NextN fused shared experts, prefill, host-pool MLA, Responses serving) | local checkouts used for code reading were a different commit | 2026-10-20 | info | code-read |
| 11 | JIT cache keyed by image ID: after `docker load` re-IDed the image on <prefill-node>/<decode-node> to `e8e2838f`, the seeded aiter cache had to be copied under the new key | otherwise cold JIT | - | 2026-10-21 | fixed | experiment |
| 12 | Related cache case: a cache key reused from another node was treated as seeded but held 4 aiter `.so` (known-good keys held 16 prefill) and a stale build lock from a killed process | PD warm-up failed after 30 min (`asyncio.TimeoutError`); a py-spy dump of the repeat run showed schedulers blocked on the stale `lock_module_norm`; why the first warm-up exceeded 30 min was not verified; removing only the lock -> `ModuleNotFoundError: module_norm`; re-seed with `cp -an` -> warm-up 61 s | launch checks since: `.so` count 16 prefill / 14 decode, `lock_*` 0, KFD pids 0 | 2026-10-15 | fixed (see `jit-cache-warmup`) | experiment |
| 13 | Node pools differ under the same image | one pool kernel `6.8.12-322` / amdgpu 6.16.13, the other `6.8.0-107-generic` / 6.14.14; one node ran its own build `9872bbda` vs `9d755dd6` elsewhere | effect not measured | 2026-10-15 | info (recorded as a variable) | experiment |
| 14 | Rebuild of a teammate's image from the same Infera Dockerfile commit (`fdbafb60`, default ARGs, base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`), shipped by `docker save` piped over ssh into `docker load` | ID `f69f49e3...` differs from the teammate's build; sglang `0.5.22.dev20261018+g8dee3f6bdb`, image sglang tree `e9b22a0818`; kit `deepseek_v2.py` hunks applied at a +3-line offset; Infera `_version.py` has `__commit_id__ = None` (router commit unknown) | AgentX C80 llr1 (our reproduction run of the teammate kit on the rebuilt image) = 37,392 vs teammate 37,310 (+0.2 %, one run each, simulated acceptance 3.61; different node pairs, so the rebuild is not the only difference) | 2026-10-23 | info | experiment |
| 15 | Recipe audit of llr37 (= the best stack of the campaign, C104; 48,713 tok/s/chip first run, 48,204 mean of 3; simulated acceptance 2.99, no correctness claim): what is baked vs mounted | baked in the frozen image: metrics no-block send, MLA absorb-BMM default-config workaround, DSA indexer padded rows, DSA DP sync, DSA page-table rows, prefill non-final-chunk wait event, Responses tool args, HiCache staged write-back, two Mooncake RDMA patches (dest-local rail, ACK timeout); mounted at launch: only the PP `deepseek_v2.py` fix, the decode kernel overlay, two aiter GEMM CSVs and the role hooks | "do not stack current-main PRs on the frozen image" | 2026-10-27 .. 10-28 | method | code-read |

Noise band and replicates: not applicable to the pitfall; rows 1 and 14 carry throughput/latency numbers measured
once per point, so the +0.2 % in row 14 is a single-run comparison, not an equivalence result.

Not measured: the throughput effect of the kernel/driver pool difference (row 13); whether `e8e2838f` and
`9d755dd6` are content-identical rests on a harness comment, not a DiffID or checksum comparison (row 8/11).

## Sub-items

### S1 - Tag drift (the 4x ITL case)
A mutable tag was rebuilt over and kept its name, which encoded the intended commits. The decode ITL p50 rose from
~9.9-11.8 ms to 43.00/46.09/46.51 ms at C32/C48/C64, while C96 read 12.36 ms on the same bad image, so it was not a
constant slowdown (mechanism not established). Build-side root cause (second-hand, harness issue register): the build
did not forward `SGLANG_SHA` / `AITER_SHA`, and the verify step only compared image IDs between nodes - equal IDs on
both nodes proved the nodes agreed with each other, not that either had the right source. The register
lists an anti-recurrence Infera commit `24ec6e2` (its contents were not re-read for this handoff). A fork PR of aiter was referenced as a possible fix
for the underlying kernel behaviour; not verified here. The register also notes the issue had to be re-checked on the
next nightly - i.e. A/B a new nightly as a single variable.

### S2 - Verify patches the way they run
- `docker build` has no GPU; on ROCm SGLang, importing the model module calls `torch.cuda.get_device_properties(0)`
  at import time, so import checks inside the build fail. Keep only marker greps (fail the build when a marker is
  missing) in the build, and import-check after the build with `--device /dev/kfd --device /dev/dri`.
- Why import at all: Python's `__pycache__` is keyed on source mtime/size, so a source grep can pass while a stale
  `.pyc` is what loads. Drop `__pycache__` after patching inside the layer.
- GPU-free alternative used by the v0.5.21 kit: compile each patched installed source file to fresh bytecode outside
  the tree, look for the marker in the compiled code (optionally inside a named function scope), and check that every
  `__pycache__` entry for that file is fresh (header mtime/size match, code equal) or absent
  (`items/code/verify_image_markers.py`). Plus: hash the LOADED Mooncake `engine.so` (the base image's own Mooncake
  checkout is not what the build installs) and `strings`-check it for expected symbols.
- Thin source-only layers (seconds-minutes vs a 40-60 min rebuild) are sound when every touched file is pure Python
  or runtime-JIT source (the JIT cache key is content-addressed over the source), but need per-node runtime checks
  because each node gets its own ID.

### S3 - Know your base
The image labelled "v0.5.21" was upstream main of 2026-10-08 (`11b1fb21de`), diverged from the v0.5.21 tag (ahead
540 / behind 2); one PR relevant to PD decode memory (#40703) was in the image but not in the tag, several later
ones were in neither. A later code read found the actual tree two commits further (`9f5d8712`) plus a 353-line
uncommitted local diff carried by the image recipe. Consequences: (a) "is fix X in our version" must be answered by
commit containment against the image commit, not the label; (b) line numbers and behaviour read from a local checkout
of "the same version" can differ - diff the tree inside the image against upstream before reading code for a root
cause; (c) the first code reads of the campaign were done against a different commit (recorded, not quantified).

### S4 - Image ID is not content identity
Three different mechanisms gave different IDs for the same content: (a) independent thin-layer builds per node on
independently built bases (row 2); (b) storage backend - the legacy overlay2 store names an image by its config
digest, the containerd image store by its manifest digest, and reports `.Size` differently (row 4); (c) `docker load`
re-ID on some nodes (rows 8, 11). Compare the RootFS DiffID list (identical for identical content across both
backends) and the in-image commits. The converse also holds: equal IDs across nodes did not catch the tag drift (S1).
Record the node platform too (kernel, amdgpu driver), because pools differed under the same image (row 13).

### S5 - Hash binaries before blaming the image
When v0.5.21 + legacy IPC failed and v0.5.19 + legacy passed, "the image" looked like the variable and the ROCr/HIP
runtime the suspect. A read-only hash across the three images showed `libamdhip64`, `libhsa-runtime64` and rocm-core byte-identical
and torch the same (the two images being compared also shared the Mooncake `.so`; env differing only in
`AITER_COMMIT`), which refuted that suspicion; the actual cause was a PID collision between the two legs, established by a CLR code read plus a two-container
experiment (pid 1 == 1 -> 201, `--pid host` -> OK; see `samenode-pid-collision`).
"Different image" often hides an incidental variable.

### S6 - Pin per node; caches follow the pin
The harness maps node -> `EXPECTED_IMAGE_ID`; the node-side launcher refuses a mismatch and the orchestrator refuses
an empty value; an unknown node exits 2. For a new node, add a line in a NEW copy of the config (never edit a config
that a running chain re-sources). Because the aiter JIT cache path includes the image ID
(`<cache>/<node-key>/aiter/<role>/<image-id>`), a re-ID means an empty cache (cold JIT; the kit notes estimate ~30 min saved by seeding, not measured) and
a cache seeded under the wrong key and left half-built (4 of 16 `.so` plus a stale build lock) coincided with a
warm-up that failed after 30 min; the repeat run was blocked on that lock (row 12). Seed with `cp -an`
(no clobber), then check `.so` counts, locks and KFD processes before launch.

### S7 - Baked vs mounted, and rebuilds that are not byte-identical
A rebuild from the same Dockerfile commit with default ARGs produced a different image ID from the teammate's build
and shifted kit patch hunks by +3 lines (the nightly base resolves dependencies at build time); the reproduced score
matched within 0.2 % (row 14), so this rebuild difference did not show up at that resolution - which is a single-run
statement, not proof of equivalence. A public reproduction therefore pins: the base image by registry digest, the
Dockerfile source commit, the transfer-engine source commit, and records the resulting image ID, `pip freeze` and the
build log. For the best stack, the recipe = frozen image (whose Dockerfile is the authoritative baked-patch list and
order) + an explicit mount list + the site env (row 15). Do not apply current-main PRs that correspond to baked
patches on top of the frozen image: they are different revisions of the same fixes. Before trusting a score, confirm
in logs/inspect: the mounts, the overlay's "installed" line and per-shape dispatch lines, aiter reporting both tuned
CSV names merged, the RDMA devices actually used, image IDs, simulation flags and error counts - a configured env var
alone does not prove a kernel executed.

## Environment

See `items/env/environment.md`. Summary: <prefill-node> -> <decode-node> (and same-node <tuning-node>, plus several
pool nodes <node-A>..), 8x AMD MI355X each, ${IMAGE} in four generations (SGLang v0.5.18-era, v0.5.19-based
`a9fb1c3238`, v0.5.21-based main `11b1fb21de` / actual `9f5d8712` + local diff, v0.5.22-based `8dee3f6bdb` built from
Infera `fdbafb60` on `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`), ROCm 7.2, Mooncake built from
`faae8dd4` (+ patches), docker 29.6.x with either the overlay2 or the containerd image store.

## Watch out

- A tag is not an identity, and neither is an image ID: equal IDs across nodes did not catch a drifted rebuild,
  and unequal IDs did not mean different content. Use in-image commits, loaded-library hashes and DiffIDs.
- Version labels lie by hundreds of commits ("v0.5.21" = main 2026-10-08, ahead 540 / behind 2); the version string
  itself can lag the installed tree (HEAD two commits later + 353-line local diff). Read code from the tree inside
  the image.
- Import checks need a GPU on ROCm SGLang; source greps can pass while a stale `.pyc` loads. Use a GPU-attached
  import or fresh-bytecode + freshness check.
- `docker load` can re-ID an image; anything keyed by the image ID (aiter JIT cache) is silently empty or partial on
  the new key -> cold JIT or a warm-up hang. Check `.so` counts / locks before launch.
- Do not conclude "image regression" without hashing the suspect component in both images (row 7 was a PID
  collision).
- Rebuilds from the same Dockerfile commit are not byte-identical when the base or build-time dependencies float;
  pin the base by digest and record the resulting ID.
- Do not stack current-main PRs onto a frozen image that already bakes earlier revisions of the same fixes.
- Recording gaps that remain open: the content identity of `e8e2838f` vs `9d755dd6` rests on a harness comment;
  the Infera commit inside the v0.5.22-based image is unknown (`__commit_id__ = None`); the effect of kernel/driver
  differences between pools was never measured.
- All throughput numbers quoted here (row 14) used simulated MTP acceptance; they say nothing about output
  correctness.

## Open directions

- Not isolated on GLM-5.2: whether the tag-drift ITL behaviour (43-47 ms at C32-C64, 12.36 ms at C96) recurs on later
  nightlies and its mechanism (a PR in a personal aiter fork was referenced, not verified); `e8e2838f` vs
  `9d755dd6` content identity; the Infera commit in the v0.5.22-based image; the pool kernel/driver effect (row 13);
  why the first partial-cache warm-up exceeded 30 min (row 12); rebuild equivalence (row 14 is one run each).
- Could differ elsewhere (inference, untested): builds whose model import does not touch the GPU (here `fp8_kernel`
  calls `torch.cuda.get_device_properties(0)` at import) can import-check inside `docker build`; pulling by registry
  digest on every node avoids the `docker load` re-ID; content-keyed JIT caches remove the cold/partial-cache hazard.
- If keeping this up stalls the campaign: patch a single pinned image via read-only overlays / mounts
  (`runtime-patch-delivery`), migrate with relaxed/target pairs (`version-migration`), seed caches per role/image
  (`jit-cache-warmup`), and confirm the patch reached the process (`live-config-verification`).
- Cheap analysis before a GPU A/B that blames "the image": read (LSP/serena, in the tree inside the image) the engine
  `_version.py`, the patched modules (GLM-5.2: `dsa_backend`, `dsa_indexer`, `speculative_hook`, `glm4_moe`) and the
  harness code that builds the JIT cache path (`engine.sh`); run `gh api .../compare/<pr_merge_sha>...<image_commit>`
  per relied-on PR (GLM-5.2: sglang #40703 in image not tag; #43407/#43442/#43173 in neither; thin layer #37152;
  Mooncake #4340 port); read DiffIDs, sha256 of loaded `.so`, `pip freeze`, overlay "installed" lines, py-spy on a
  stalled warm-up. Identical hashes in the blamed component make the A/B unnecessary (row 7 was a PID collision); a
  difference makes a single-variable A/B decisive.

## Sources

- harness issue register (repo bench notes, 2026-09/10) §3.2 "decode ITL regression after image upgrade"; the same
  text re-copied in four later kits (atom duplicates).
- pack-up 1p1d-samerail c32-c40 (2026-09-18) environment "Images - pinned by digest, not tag".
- pack-up agentx-c40-realacc (2026-09-18) notes §8, spec build-verification, patches Dockerfile (thin layer).
- pack-up mtp-garbled-decode-rootcause (2026-09-18) notes §2 (build import failure).
- pack-up samenode-p4d4 agentx-c40 (2026-09-22) environment "On the docker image difference", analysis image_transfer.
- pack-up decode-side-prefill-shapes (2026-10-08) working_process R1.
- pack-up samenode-v0521 c44 (2026-10-10) working_process R020, RUNBOOK v2 §2, REPRODUCE §1, verify scripts
  (per-image verify scripts).
- pack-up v0521-cap-c44c48 (2026-10-13) notes §3, REPRODUCE §1, research R5 §0 (upstream containment).
- pack-ups v0521-hicache-sensitivity research res_harness (a), v0521-prefill-kv-bottleneck REPRODUCE §2,
  v0521-decode-transfer-kvcap working_process TB3 (2026-10-13/14).
- pack-ups v0521-offloaderv2-highconc (2026-10-15) environment + notes §1, v0521-offloaderv2-burst-c56c64
  (2026-10-19) environment.
- pack-up v0521-idxshare-maf-fix (2026-10-21) environment "Software", analysis NOTES.prep "Source trees".
- pack-up v0521-baseline-xnode-g3g4 (2026-10-22) notes §4; handoff tune.p4p4 §6; pack-up v0521-g4tune-xfer
  REPRODUCE §1; v0521 conclusions §6.
- pack-up llrepro-pp4-dpa4 (2026-10-24) image build script + image ID record + notes §3 + README results table;
  pack-up llrepro-atomdyn-tune (2026-10-25) environment, code read r2/ec/kf.
- patch-inventory (2026-10-27/28) PUBLIC_REPRODUCE §2-§5, PR_PACKUP_MAP, SOURCE_PINS.

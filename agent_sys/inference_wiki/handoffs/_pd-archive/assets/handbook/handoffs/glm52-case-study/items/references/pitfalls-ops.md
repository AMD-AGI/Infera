# Operational pitfalls and practices (PD-AgentX tuning)

Load this when you bring up, migrate, babysit or tear down a prefill/decode-disaggregated (PD) serving stack for
AgentX tuning. On GLM-5.2 (SGLang + Mooncake RDMA on 8x MI355X nodes, 2026-09-18 .. 2026-10-28) infrastructure cost
more node-time than any experiment: in one 4-day stretch 26 of 34 rounds were lost to preempted or cancelled nodes
(`handoff:cluster-preemption`), and a migration to a new engine version took 27 debug rounds before one target run
passed (`handoff:version-migration`). None of the items below changes model throughput by itself. They decide whether
a number is a measurement at all, and how many measurements fit in a node hold.

How to read the tables. Each row is **symptom -> cause -> fix -> how to detect early**, with the evidence source.
Tags: **[agnostic]** = applies to any model/engine/cluster; **[specific]** = ROCm 7.2 / SGLang / aiter / Mooncake /
this cluster, listed so you know what class of fault to expect. "(second-hand)" = a teammate's observation not
re-measured by us. "(inference)" = not shown by an experiment or code read. Everything else is a first-hand
experiment, log read or code read recorded in the cited handoff. Throughput figures quoted here used simulated MTP
acceptance (`SGLANG_SIMULATE_ACC_LEN`) and say nothing about output correctness (`handoff:sim-acceptance-waiver`).

Placeholders: `<prefill-node>`, `<decode-node>`, `<node-A>`, `<login-host>`, `<cluster>`, `${IMAGE}` (SGLang-based
ROCm image + local patches), `${WORK}`, `${MODEL_DIR}`, `${KIT_DIR}`, `${NODE_LOCAL}`, `${SHARED_FS}`, `<task-prefix>`
(the name prefix every container you own carries).

Contents: 0 the twelve rules - 1 engine version migration - 2 same-node colocation - 3 image provenance - 4 runtime
patch delivery - 5 JIT caches and warm-up - 6 node preflight - 7 VRAM teardown - 8 cluster allocation and preemption -
9 disks, quotas, login hosts - 10 shell and harness traps - 11 shared-host safety - 12 run automation - 13 run
supervision - 14 time budget - 15 pre-launch checklist - 16 open items.

---

## 0. The twelve rules (if you read nothing else)

| # | Rule | Why (one incident) | Source |
|---|---|---|---|
| 1 | Find *any* passing config first (relaxed E1), then restore the target one hypothesis group at a time. | 5 consecutive failed rounds at the full target on a new engine version; 3 benchmark runs on the E1 -> E2 path then passed. | `handoff:version-migration` |
| 2 | A setting written in a config is not a setting the engine received: render the launch (dryrun), token-diff it against the parent run's *live* command, audit `server_args` / container env after bring-up. | A "proven" env knob was in a generic env list the launcher never read (0 matches in the proven run's docker command). | `handoff:version-migration`, `handoff:shell-harness-traps` |
| 3 | Identify the image by what is inside it (engine commit, `git status` of the tree, loaded `.so` sha256, RootFS DiffIDs), never by tag or image ID. | A silently rebuilt tag gave a ~4x decode ITL regression (second-hand); "v0.5.21" was upstream main, ahead 540 / behind 2 commits of the tag. | `handoff:image-provenance` |
| 4 | Two engines on one node: make rank PIDs disjoint, keep fixed ports < 30000 with a 256 port stride, same IPC mode on both legs. | The "RCCL init race" was a PID collision (ROCr `@hsa<pid>` socket, CLR same-PID guard 201). | `handoff:samenode-pid-collision` |
| 5 | Key every compile cache by image identity and by instance (role / GPU slot); a stack killed mid-JIT poisons its cache - re-seed, do not just delete the lock. | Stale aiter build lock + 4 of 16 modules -> warm-up deadlock; re-seed with `cp -an` -> warm-up 61 s. | `handoff:jit-cache-warmup` |
| 6 | Gate every launch on two VRAM readings 60 s apart (all GPUs < 400 MiB, an MI355X calibration value), 0 uncorrectable/deferred ECC and no large or growing correctable count (record a small static one), no foreign containers/ports. | A single idle reading hit a gap in a foreign loop; a run on a GPU with 13.2 M correctable ECC errors was the lowest of its series (voided). | `handoff:node-preflight` |
| 7 | After a large pinned host pool, VRAM drains for 10-65 min and blocks new GPU processes; never call a launch "hung" inside the drain or the known cold bring-up time. | Relaunch 2 min into a release jammed start-up and was misdiagnosed as a driver wedge. | `handoff:ops` (teardown items) |
| 8 | Size the experiment unit to the allocation lifetime; a hold job lives exactly as long as its batch script; bind containers to the job. | A preemptible partition cancels at 20 min, bring-up takes 25-35 min: 0 benches ever ran there. | `handoff:cluster-preemption` |
| 9 | Hot run output and caches on node-local disk, compact copy-back; disk gate before launch and a watcher during the run; validate output files before scoring. | A shared-FS quota hit wrote a NUL-filled line into the per-request jsonl and the official scorer failed. | `handoff:storage-host-limits` |
| 10 | Kill by PID or exact container name, never `pkill -f <pattern>`; run drivers from immutable copies on the compute node; freeze queued configs at queue time. | `pkill -f` inside `ssh bash -c '...'` killed its own shell before `docker stop`; ~30 min lost. | `handoff:shell-harness-traps` |
| 11 | Touch only what you own: task-prefixed containers, your own directories, no recursive delete with a variable target, never `docker rm -v`. | Stopping a colleague's 23 h warm container was irreversible; a late HOLD could not be honoured. | `handoff:ops` (shared-host safety items) |
| 12 | Supervise progress, not error strings: a guard on the decode node that stops the client when decode stops batching (armed after warm-up), plus a queue that keeps nodes busy. | A client ran ~55 min against a dead decode (patrol grepped errors only); nodes sat idle ~2.5 h unnoticed. | `handoff:tools` (guard, patrol and queue items) |

---

## 1. Engine version migration: relax, then step back  [agnostic method]

Source: `handoff:version-migration` (SGLang v0.5.19 -> v0.5.21, later v0.5.22).

**Method** (in order):

1. Pin the new base by digest; re-cut every local patch against the new tree; keep a status table per patch
   (baked / already upstream / not needed); assert inside the image what you built (patch markers, loaded transfer
   engine `.so` sha256); diff the CLI for renamed or split flags.
2. Re-audit inherited runtime mounts one by one (obsolete -> would downgrade new sources; still-needed fix).
3. Write two configs before launching: **E1 relaxed** (every suspect knob on its safe side, each relaxation mapped to
   exactly one hypothesis) and **E2 target**. Render both and diff them: only the intended knobs may differ.
4. Run E1 to a full pass (benchmark verdict, full window, 0 MAF on every rank, errors under threshold).
5. Step back to E2 in groups whose failures are separable; record confounded deltas.
6. Every fault gets hypotheses + a **no-model micro-repro** with control / trigger / fix arms whose outcomes you
   write down *before* running. Deploy a fix only after the repro discriminates.
7. Carry always-on diagnostics and hard-stop on any known fault signature before the expensive benchmark.
8. Compare throughput against the old version only after the target passes, as a separate controlled experiment
   (same node, concurrency, transport, model overrides, fresh-vs-warm protocol, >= 2 replicates per side).

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| Prefill answers one `/health`, then "no response from detokenizer"; GPUs 0 %, no error in logs | Scheduler main thread blocked in a blocking ZMQ PUSH of KV metrics to an endpoint nothing binds (py-spy + code read + CPU unit test) [specific] | Non-blocking send, drop on `zmq.Again`, warn once (upstream sglang PR #46820, open) | `py-spy dump` the scheduler whenever GPUs idle with no error; any telemetry inside the scheduler loop must be best-effort |
| Warm-up stalls; one prefill rank `Fatal Python error: Aborted`, LLVM `Assertion 'Begin <= End'` | Hand-built absorb-BMM Triton config aborts LLVM at M=256 (repro sweep, one process per case) [specific] | Return `None` so aiter picks its default config (issue #46829) | Repro sweep over M with one process per case; a logged M (2174) misled the first hypothesis |
| Prefill MAF minutes into profiling | HiCache host pool > 256 GiB registered in two chunks while JIT kernels translate only the base pointer (code read + micro-repro, fault exactly at the chunk boundary) [specific] | `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` (one registration); see `hicache-host-pool` | No-model repro at production pool size (420 GiB) before the expensive run |
| Identical rerun ends in warm-up, no fault | Node hold script was `sleep 86400`; raising TimeLimit did not extend it | `exec sleep infinity` (section 8) | Check hold script and remaining wall time before arming a round |
| Worker exits with code 2 after the bump | Renamed/split CLI flag (`--cuda-graph-max-bs` -> `-decode` / `-prefill`) became an ambiguous argparse prefix (second-hand, teammate PR) | Rename in every recipe; shim that rewrites the old spelling | Grep all recipes for changed flags; run the project's e2e tests, not only the benchmark |
| Harness topology check refuses a valid run | New version resolves `--dp-size N --enable-dp-attention` to `attn_dp_size=N, dp_size=1` | Validate `attn_dp_size` | Read the resolved `server_args`, not the CLI |
| Transport env silently ignored after a base bump | The new base's Mooncake had no `MOONCAKE_DISABLE_HIP_DMABUF` / `MC_DISABLE_HIP` and a new `MC_USE_HIP_IPC` | Re-derive transport env per base | Grep the installed transport source for every env name you set (`live-config-verification`) |

Lessons: one of five dropped inherited mounts was a live fix; "the old version was fine" was latent-bug luck twice
(host-pool chunking, PID layout); prepared fixes are not evidence. Upgrade throughput on GLM-5.2 was never isolated:
relaxed v0.5.21 vs v0.5.19 reference = +0.1 % (single runs, different node and index_share); the target recipe's
first run -6.6 % and its warm second run +5.1 % on the same stack (run order, not image; `handoff:warm-stack-protocol`).

---

## 2. Same-node P and D containers: PID, port and IPC collisions  [specific ROCm; rule agnostic]

Sources: `handoff:same-node-colocation` (port and harness items), `handoff:samenode-pid-collision` (start gate); the DPA port-stride item in
`handoff:same-node-colocation` is second-hand. Rule: **anything keyed by a PID, port or name
collides across containers that share the network or IPC namespace but not the PID namespace.**

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| One leg dies at RCCL init: `p2p.cc:256 hipIpcGetMemHandle failed : invalid argument`; a retry often works | Export side: ROCr default dma-buf IPC binds abstract socket `"\0hsa<getpid()>"`; abstract sockets are per network namespace (`--network host`), PIDs per container; a decode rank with a prefill rank's PID cannot bind (socket census + squat micro-test + ROCr source read) | Disjoint rank PIDs: `--pid host` on both engines (validated where allowed) or a PID offset on the second leg (below) | Census `@hsa<pid>` in the host's `/proc/net/unix` and every scheduler rank PID per leg; hard-stop before the smoke request if they overlap |
| Init passes but first KV transfer fails: `hipIpcOpenMemHandle ... 201 invalid device context`, `Failed to send kv chunk` / `Failed to get kvcache` | Import side: CLR stores the exporter PID in the handle and returns 201 when it equals the importer's PID, in both IPC modes (CLR source read + two-container PID-1/PID-1 test) | Same as above. **Legacy IPC (`HSA_ENABLE_IPC_MODE_LEGACY=1`) is not a fix**: it only moves the failure to import; legacy on one leg only breaks KV transfer | Same census; also count `201` in both legs' logs after the smoke request |
| `--pid host` refused by the cluster's docker authorization plugin | Policy | `DECODE_PID_OFFSET=30000`: wrap the decode command in `bash -c 'i=0; while [ $i -lt K ]; do ( : ); i=$((i+1)); done; exec "$@"'` (K=30000, costs ~8-13 s); ranks then get PIDs > K (e.g. prefill 968-1413, decode 30968-31407). Do not circumvent the policy | `exec` keeps the wrapper's PID: only forked ranks move; assert disjointness every bring-up; pick K above the other leg's highest rank PID and below `pid_max` |
| A third engine on the node, or a long hold (risk, not an observed failure) | Rank PIDs climb during a run; a collision needs one leg's counter to reach the next leg's offset band (inference). The teammate's 30000-offset instance reached only 34,141 after 12 h (~4,100 PIDs), well below the 60000 band (second-hand) | One disjoint range per engine (0 / 30000 / 60000) | Census at bring-up and after long runs |
| `zmq.error.ZMQError: Address already in use` on prefill (same node), or `port_base at <N> is not available` | SGLang derives an internal port block from `--port`; engine ports 29001/29002 overlapped 9 of 10 derived ports (code read `server_args.py`). The block starts at `--port`+233 (log read: engine 39357 -> dist_init 39590, port_base 39591) and spans 6 + dp ports (11 at DP4, teammate, second-hand) | `ENGINE_PORT_STRIDE=256` (prefill 29001, decode 29257; instance i at base + 256*i); re-derive the block from `server_args.py` on a new engine version | Dryrun prints both legs' port blocks; check `ss -ltn` before `up` |
| Launcher refuses the second leg (`node and data_ip must be unique`), or the client sends decode traffic to the wrong port | Harness topology check assumes one row per node/IP; the client re-derived worker URLs from `ENGINE_PORT_BASE + index` independently of the launcher (code read) | Reject only an exact duplicate `(role, node, ip)` row; mirror the port stride in every place that builds a URL (launcher, client, router) | Grep the harness for every port derivation before the first co-located launch |
| Same-host KV handshake `Connection refused` regardless of transport | Host firewall blocked connects to the node's own primary IP (hairpin); the transfer engine connects to the literal advertised `HOST_IP` (one node; which node/IP is ambiguous in the source note) | Per-node check, not a transfer-engine fix | Plain socket connect to the advertised `HOST_IP` from the same host |
| Decode fails deterministically: `scheduler_input_port at <port> is not available` | Fixed port inside the ephemeral range (32768-60999) was already an OS-assigned port of the other leg's scheduler | All fixed ports < 30000 (used: etcd 24501/24502, router 28100, engines 29101/29357, bootstrap 28198, kv-events 25657, snapshot 28901) | `cat /proc/sys/net/ipv4/ip_local_port_range`; port census before `up` |
| Two containers on one aiter JIT dir crash at first request (module missing or 0 bytes), "broke stale lock" | aiter's build lock is PID-based and breaks across PID namespaces (log read, second-hand) | One aiter dir per container (GPU slot) | Section 5 |
| "Start leg 2 after leg 1 `/health`" made it pass once | Not the cause: the failure also happened with prefill healthy and idle (4/4); retries only reshuffle the PID layout | Keep the start gate (harmless), but fix PIDs | A retry-fixable failure can still be deterministic: census identities before calling it a race |

Probe trap: plain RCCL, torch NCCL with the dead rank's full env, pynccl and transfer-engine probes all passed on
the failing node, because their PIDs did not collide. When probes pass and production fails, list structural
differences (process layout, PIDs, namespaces, ports), not only env vars. An N=1 success after a change (GPU swap)
was retracted. Open: a later failure with the same signature on a pool node was never investigated (no census), so
it is not attributed to PIDs.

---

## 3. Image provenance: in-image commits, not tags  [agnostic]

Source: `handoff:image-provenance`.

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| Decode ITL p50 rose from ~9.9-11.8 ms to 43-47 ms at C32-C64 (but 12.36 ms at C96) after "the same" image | A mutable tag was rebuilt from different sglang/aiter commits; the build did not forward the commit ARGs and verify only compared image IDs across nodes (second-hand, harness issue register) | Build with explicit commit ARGs and a pinned base digest; check the version string carries the commit | Record `sglang.__version__` (with `+g<commit>`), aiter / transfer-engine commits per run, per leg |
| Code read "of v0.5.21" does not match behaviour | The image labelled v0.5.21 was upstream main of 2026-10-08 (ahead 540 / behind 2 of the tag); its actual tree was 2 commits later plus a 353-line uncommitted local diff | Read code from the tree inside the image (`git rev-parse HEAD; git status; git diff`); answer "is PR X in?" by `gh api .../compare/<pr_merge_sha>...<image_commit>` | Store `image_local.diff` with every run |
| Same content, different image IDs on different nodes; a seeded JIT cache is cold or half-built | Independent thin-layer builds, storage backend (overlay2 config digest vs containerd manifest digest) and `docker load` re-ID | Compare the RootFS DiffID list (`docker image inspect --format '{{range .RootFS.Layers}}...'` piped to `sha256sum`); per-node `EXPECTED_IMAGE_ID` map, launcher refuses mismatch or empty value; re-key caches after a re-ID | Before launch: image ID == map; cache `.so` count == reference |
| "The new image broke IPC" | Suspicion: v0.5.21 + legacy IPC failed, v0.5.19 + legacy passed. Hashes showed `libamdhip64` / `libhsa-runtime64` byte-identical; real variable was PID layout | Hash the suspected component in both images before blaming the image | Make "hash the suspect" the first step of any image-regression triage |
| Patch "verified" but old code runs | `docker build` has no GPU (model module import queries the device), and a source grep can pass while a stale `__pycache__/*.pyc` loads | Import-check after build with `--device /dev/kfd --device /dev/dri`, or compile installed source to fresh bytecode and check markers + `.pyc` freshness; drop `__pycache__` in the patch layer | Verifier prints `fail=0` on each node |
| A rebuild from the same Dockerfile commit is not byte-identical (patch hunks at +3 lines) | Nightly base / build-time dependencies float | Pin base by registry digest, Dockerfile commit, transfer-engine commit; record resulting ID, `pip freeze`, build log | Reproduction of a teammate's kit on a rebuilt image matched within +0.2 % (one run each, different node pairs: not an equivalence proof) |
| Fix applied twice / reverted | Current-main PRs stacked onto a frozen image that already bakes earlier revisions of the same fixes | Recipe = frozen image (its Dockerfile is the baked-patch list) + explicit mount list + site env | Audit baked vs mounted for the best stack before adding anything |

Shipping: `docker save` piped over ssh into `docker load` (no tar on shared storage, `set -o pipefail`; gzip useless
on compressed layers) moved a ~66 GB image in ~5 min 37 s (~115 MB/s measured).

---

## 4. Delivering engine patches: mounts, overlays, kit hooks  [agnostic]

Source: `handoff:runtime-patch-delivery`. Four forms were used: single-file read-only bind mounts from a TSV mount
table; a whole-tree `git archive` overlay of `python/sglang` on a pinned image; a thin image layer built by an
idempotent class-anchored applier (seconds vs a 40-60 min rebuild); default-off kit hooks on a borrowed kit
(`DECODE_ENV_EXTRA`, `PREFILL_ENV_EXTRA`, `DECODE_MOUNT_EXTRA`, `DECODE_CUSTOM_AR`).

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| Branch code silently reverted (no error) | A single-file mount on top of a whole-tree overlay replaces the branch's file (would have dropped the DCP relayout in the transfer connector) | One source of truth per code tree: port mounts as commits on the overlay branch | Map every mount to branch content before switching to an overlay |
| Diagnostic mount missing from the launched container | Base config hard-assigns the mount-list variable; an overlay that set it before `source` lost it | Set mount lists (and every knob not in `:=` form) **after** sourcing the base chain | Render the dryrun; read the effective `-v` list |
| Mount claimed "additive only" changes behaviour | One of three mounts had a change hunk (`90c95,103`) | Diff each mount against the exact file of the running image ID; classify hunks `a` (insert) vs `c`/`d` | `classify_mount_diff` step in the procedure; keep `<file>.orig` sha256 |
| Positional patch compiles, passes marker checks, reads the wrong field | Upstream took slot 7 of the DP-sync tensor between two nightlies | Manual audit of absolute layout and offsets on every base bump ("Hunk succeeded at offset" is a line shift, not fuzz) | Check the absolute index list, not only "read matches neighbours" |
| Line-addressed patch lands in the wrong place | Target line moved 36 lines between trees | Anchor appliers on a syntactic landmark (class statement), skip if present, fail loudly if the marker is absent afterwards | Applier exit code |
| Overlay shadowed or not the one imported | A source tree in the working directory shadows the overlay | `cd /tmp` before `import sglang`; compare one known-changed file's sha256 inside the container | Log marker line per rank (`LOCAL-<TAG> ...`) |
| Per-leg model variant breaks router/validator | Routers and validators assume one model path | Mount an overlay `config.json` over `${MODEL_DIR}/config.json` in that leg's container only | Validator passes with one path |
| Hook variable does not reach the remote worker | Kit forwards only a listed set of variables | Add hooks to the forwarded-variable list; empty = kit unchanged | Dryrun shows the `-e` / `-v` |
| Kit hook turns on a correctness hazard | `DECODE_CUSTOM_AR=1` enables decode custom all-reduce, implicated in garbled output under real acceptance (`custom-ar-garble`) | Treat hooks as knobs in the ledger | Correctness gate with real acceptance |

Decision rule: a patch delivery is valid for a scored run only if its base hash matches the running image file (or it
is in the mounted overlay commit), the dryrun diff shows only the intended change, and its log marker appears on
every rank of the target leg. Public benchmark harnesses (InferenceX) reject inline patching, overwritten container
files and rebuilt engine components: plan upstream PRs or pinned wheels early (teammate plan, second-hand, open).

---

## 5. JIT caches, graph capture time and warm-up hangs  [specific ROCm/aiter; rules agnostic]

Source: `handoff:jit-cache-warmup`.

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| Bring-up takes 22-35 min (cold ~45 min vs warm ~15 min on one same-node setup) | aiter `.so` and Triton JIT + CUDA-graph capture on every fresh launch | Persistent caches per node key / role / GPU slot / image ID; budget the cold time into holds | One cold baseline per new model/image: per-stage times and artifact counts |
| PD warm-up "hangs"; py-spy shows ranks in `file_baton.wait <- build_module` | Stale aiter `lock_module_*` left by a stack killed mid-build; the reused key held 4 of 16 prefill `.so` | Re-seed from a known-good cache with `cp -an`; deleting only the lock gave `ModuleNotFoundError: module_norm`. After re-seed: warm-up 61 s | Before launch: 0 `lock_*` files, `.so` count == reference (16 prefill / 14 decode here) |
| Cache "seeded" but launch runs cold | Cache path includes the local image ID; `docker load` re-IDed the image | Copy the seed under the new ID | Compare local image ID with the cache key |
| Two containers on one node crash at first request | Shared aiter dir; PID-based lock across PID namespaces (second-hand) | One dir per GPU slot (`.../g0123`, `.../g4567`) | Mount table review |
| Every bring-up compiles Triton cold | Default Triton cache is inside the container | Bind-mount `TRITON_CACHE_DIR` (and `HF_HOME`, `XDG_CACHE_HOME`) per role | Count `.hsaco` after bring-up |
| `torch.fill_` SIGSEGV, HIP `Failed to unbundle code object` | `TMPDIR` on shared NFS (differential: only `TMPDIR` changed); mechanism not established | tmpfs `TMPDIR` (`--tmpfs <dir>:rw,exec,size=8g`) | Do not declare the node or GPU broken from this signature |
| "Hung" warm-up: `/health` 503 for 23 min | Four `<defunct>` schedulers behind a live HTTP server | Stop and relaunch | `docker exec ... ps` for `<defunct>` |
| Decode logs no batch lines for ~19 min after the client starts | AgentX client warm-up sends `max_tokens=1` requests (code read) - not a hang | Arm guards after profiling starts (section 13) | Client phase line |
| Weight-load straggler (one rank ~13 min vs ~230 s), bring-up 4-8x spread across same-class nodes | Not established (open) | Use measured times as thresholds | - |

Hang rule: call a launch hung only when no cache file is changing, py-spy shows no compile frames and the measured
cold budget has passed. A process waiting on a lock whose writer PID is dead is a deadlock: stop, re-seed, relaunch.
Root-owned files from containers survive a user-level wipe: wipe through a throwaway container and check the
directory is empty before using "cold cache" as a variable. PD warm-up posts to the engine's own URL with a fake
bootstrap host (code read), so a stuck warm-up is never a P/D pairing problem.

---

## 6. Node preflight and health  [agnostic checklist; specific commands]

Source: `handoff:node-preflight`; per-rail RDMA probe in `rdma-preflight-tools` (under `tools`).

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| Launch lands on top of a foreign job | One idle reading hit a gap in a foreign container's re-launch loop; another node ran a drain pool booting servers in VRAM gaps | Two VRAM readings 60 s apart, all GPUs < 400 MiB (idle ~283-284 MiB) | `rocm-smi --showmeminfo vram` (**not** `--showmemuse`, which is memory *activity* %) |
| Lowest score of a series; later MAF with `DRAM ECC failure / SRAM ECC failure` | GPU with 13,198,148 correctable + 2 deferred UMC ECC errors (whether it lowered the score: inference) | Gate 0 uncorrectable / deferred and no large or growing correctable count on every GPU (GLM-5.2 used 0/0; 85 ran once; no safe threshold measured); exclude a failing node; void runs on it | `amd-smi metric --ecc` before the round and after any outlier |
| Weight load hangs after "loading shards 100%", GPU idle | amdgpu 6.16.13 node class; SDMA copies hang (mechanism not established) | `HSA_ENABLE_SDMA=0` on both legs (load 83 s vs 38 s on a 6.14.14 node with SDMA) and label runs by node class | Record kernel + amdgpu version per node |
| Prefill scheduler aborts with `rocm-dbgapi: fatal error: os_queue_packet_id ...` | ROCm debug agent on the 6.16.13 class (2 of 2 perf runs) | `DEBUG_AGENT=0` for perf runs; keep the agent for fault localisation only | - |
| Node "healthy" but allocation hangs | `rocm-smi --showproductname` (enumeration) cannot fail; VRAM release was still in flight | Health test = allocate + run a kernel + compare + byte-verified RDMA transfer per rail | - |
| Rebooted node not ready | docker.service failed, docker root unmounted, `/` 93 % | Check `docker info`, `findmnt <docker-root>`, `df` | Fast checks first |
| Foreign listener on your engine port | Another tenant | Move the port base (derived blocks move with it), re-dryrun | `ss -ltn` for each fixed port |
| Repo preflight: every transfer `transfer_failed` with empty `dev` | `HOST_RDMA_LIB` not exported; auto HCA selection fails across isolated rails; network test covers diagonal GPU pairs only | Export it; pin NICs per rail; full cross-rank matrix | See `rdma-preflight-tools` |
| One node segfaults all schedulers while an identical node serves | Not established (kernel, driver, ROCm, image DiffIDs identical) | Solo-leg + cache-wipe + other-node differential, then move | - |

Do not over-preflight: an ordered preflight repeated 1.5 h after a passing end-to-end run on the same nodes, GPUs and
NIC map cost ~45 min and produced two probe-invocation artifacts. Re-validate only what changed.

---

## 7. Teardown: VRAM release lag and GPU-idle gates  [specific ROCm]

Sources: `handoff:ops` (teardown, VRAM-drain and GPU-idle-gate items; the HiCache teardown-reclaim and
late-release/GPU-reset items there are second-hand); cross-ref `handoff:node-preflight`.

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| GPUs keep 128-285 GB VRAM with no KFD process after `docker stop`/`rm` | Driver reclaim of large pinned host pools (mechanism not established): P4D4 prefill GPUs still at ~266 GB ~90 s after stop; P8D8 release took 33 and 40 min; 20-35 min after a 450 GB HiCache stack vs < 5 min after a 154 GB pool; 10-65 min in a teammate kit (second-hand); non-monotonic (one GPU at a time, a ~20-min plateau, then all at once) | Gate relaunch on per-GPU VRAM, two consecutive readings; give the waiting driver a long timeout (90 min was used) | Log the drain curve after each teardown; plan it into the round time |
| New engine on *other* GPUs of the same node stalls in D state with no logs; even `rocminfo` hangs | New KFD opens block (`flush_workqueue`) until reclaim ends (~17 min once); `rocm-smi` (sysfs) still works | Wait; do not start GPU work during a drain | py-spy / `cat /proc/<pid>/wchan` of the stuck process |
| Relaunch "wedged the driver" | Relaunch 2 min into a release; misdiagnosed as needing an admin reset | No "is it stuck" verdict inside the first 30 min of a launch after a large pool | VRAM gate |
| GPU-idle gate never passes | Gate counted KFD PIDs; a vendor monitoring agent holds a KFD PID with 0 VRAM | Gate on VRAM (< 400 MiB or < 1 GiB per GPU), not PID count | Test the gate on an idle node |
| GPU busy with no process after a prefill MAF at page -1 | Stays wedged until `rocm-smi --gpureset` (second-hand, ~1 per 19 prefill-instance hours) | Reset needs admin rights; one-line allocation per GPU before next start | - |
| A dead decode's VRAM drains only when the prefill container exits | Observation, mechanism not established | Stop both legs before judging the drain | - |

Debug tip (second-hand): running without the host pool releases in seconds, so drop HiCache while iterating on
bring-up bugs.

---

## 8. Cluster allocation and preemption  [cluster specific; rules agnostic]

Source: `handoff:cluster-preemption` (and the `machine-pool` skill that later supplied nodes on standing targets).

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| Preemptible job has 0 GPUs (`ReqTRES=cpu=1`, `ROCR_VISIBLE_DEVICES=-1`) | No `--gres` on that QoS | `--gres=gpu:<type>:8 -c 160` | Hold script prints `ROCR_VISIBLE_DEVICES`, `nproc`; verify 8 idle GPUs first |
| Jobs end at 20:00-20:03 elapsed (10 of 11) during bring-up | `PreemptMode=CANCEL PreemptExemptTime=1200` (read first-hand); bring-up 25-35 min | Preemptible capacity only for image staging, cache warm-up, sub-20-min probes | Read `scontrol show partition` / `sacctmgr show qos` before planning |
| 26 of 34 rounds lost over four days; scored points came from two long-lived allocations | `round_length` (~3.5 h: bring-up up to ~55 min + two 3600 s benches) >> allocation lifetimes (20 min .. 19.5 h, no pattern) | Scored rounds only on non-preemptible / pool-managed nodes; "short-round protocol" (one concurrency per allocation, lost round back to queue head under a new name) elsewhere | Compute `round_length` vs measured lifetime distribution |
| Hold ends at 24 h although TimeLimit was raised (accepted silently) | Batch script `sleep 86400`; a wrapper slept `HOLD_SECONDS` (default 8 h) regardless of `-t`; reserved QoS ended jobs at ~24 h (MaxWall inferred) | `exec sleep infinity` + explicit `-t`; queue the next hold with `--dependency=afterany:<job>`; stop the round before MaxWall | Check `RunTime` before arming a round |
| After preemption containers are "Up", router `/health` 200, GPU 0 % | Engines dead; detokenizer heartbeat stopped at the preemption second | Always `docker stop` leftovers and bring up fresh; never reuse | Health-check each engine `/health` and heartbeat, not the router or `docker ps` |
| Containers outlive the job and hold GPUs; one node afterwards killed every job (cause not established) | Slurm kills steps, not docker containers | `docker run --init` + a job-bound guard (heartbeat via `docker exec` every 30 s while the job is RUNNING; in-container watcher SIGTERMs PID 1 after 90 s without heartbeat; verified ~95 s from NODE_FAIL to server stop) or a stop-before-MaxWall timer; the guard cannot enter containers without `/bin/sh` (e.g. a distroless etcd): stop those explicitly | Guard log |
| Holds pending on prolog failure, `JobLaunchFailure` loops, controller errors ("raft propose failed"), a cluster-wide end of all jobs incl. a reserved one | Scheduler/controller faults | Drivers run on the compute node (`setsid nohup`), independent of controller and login host; persistent queue + rerun naming even on reserved nodes | Periodic poll of hold states |
| `sacct` end times disagree with node logs | Time base not verified | Use node-side log timestamps | - |

Mark any round interrupted by preemption invalid; never splice a partial window into a result.

---

## 9. Disks, quotas and login-host limits  [cluster specific; rules agnostic]

Source: `handoff:storage-host-limits`.

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| Decode node unreachable ~4 days; on return docker failed, nvme scratch unmounted | Node-local disk filled | Pre-launch guard: docker root on the big local disk, `/` and scratch < 92 % on both nodes; watcher every 600 s stops the round at 95 % | `df --output=pcent`, `docker info -f '{{.DockerRootDir}}'` |
| Drivers, `tee` wrappers and `docker logs -f` followers die; client keeps running; per-request jsonl gets a NUL-filled line -> official scorer `JSONDecodeError`; summary JSON missing | Shared filesystem or shared home volume full / EDQUOT, at least six times (two of them on a teammate's shared home, second-hand) | `WORK_DIR` on node-local disk + compact copy-back (`rsync -a --exclude 'agentx/tmp/' --max-size=300m`); `tee --output-error=warn`; retried copy-back (teammate, second-hand) | Validate output (no NUL bytes, every line parses, summary exists) before scoring |
| Lost summary JSON | Same | Re-score from the per-request jsonl with a scorer validated on runs that have the JSON (reproduced two earlier runs exactly); label "unofficial" when records were lost | - |
| A watcher reports "0 faults" for ~90 min | It read a dead follower's frozen file | Scan `docker logs` directly | Check the watched file's mtime |
| Freed space vanishes immediately | Shared quota is shared: the FS refilled from other users | Move hot output off the shared FS | - |
| Driver in D state ~50 min (twice) on the login host | Base64 tar of logs held in a shell variable; login hosts evict/throttle above ~4 GB per user | Stream (`ssh <node> tar -cf - . \| tar -xf -`); keep analysis stdlib/streaming (~140 MB RSS) | Never buffer bulk data in variables on the login host |
| Rounds lost when the login host died | Drivers ran there; `setsid nohup` does not survive the host | Run drivers on the compute node (scheduler exec + local ssh shim); resumable chains | - |
| Benchmark fails after 55 s: script not found | Bench repo cache was a symlink outside the client container's mounts | `readlink -f` before bind mounts | Dryrun lists mount sources |
| Client fails: `missing a _sysconfigdata_ file` | Reused per-node client caches were broken | Move them aside (do not delete) and let the client recreate | - |
| Some nodes cannot write to the shared FS | Read-only shared mount | One write-root knob (`NODE_RW_ROOT`) for logs, caches, tmpfs points, client output | `findmnt -no OPTIONS <mount>` per node |

Budget before the campaign (GLM-5.2 numbers): ~3.2 GB per AgentX run on the shared FS (mostly a 1.4-3.1 GB raw
server-metrics JSON; gzip -1 gave 22x), 6.22 GB dataset copy per client cache key, ~12 GB per per-node cache dir; a
read-only audit found 938.9 GB of own usage, 189 GB after the user-approved cleanup.

---

## 10. Shell and harness traps  [agnostic]

Source: `handoff:shell-harness-traps` (helpers and a 14-case self-test reproduce every trap). Core statement: the
setting written in a config file is not the setting the engine received, and a driver's status line is not the state
of the run.

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| JSON map loses its last character / extra trailing brace | Bare `}` inside `${VAR:=...}` ends the expansion | Explicit `if [[ -z ${VAR:-} ]]; then VAR='...'; fi` | Print structured values between brackets after sourcing |
| "Real acceptance" run is silently simulated | `${X:-3.61}` turns an empty "off" value into the default | `${X-3.61}` where empty means off; self-check prints `SIMACC=[]` | Same |
| Override (e.g. `index_share_for_mtp_iteration=false`) reaches the engine empty | Base config assigns the variable unconditionally after your earlier export | Assign after the `source` line; overlays append idempotently | Source the chain in a clean shell and read values back; dryrun token diff |
| ~24k `NCCL INFO` lines during graph capture | `NCCL_DEBUG=INFO` inherited from the base config | Remove debug env | Diff env, not only argv |
| Model path truncated, router dies | zsh history modifier `:r` in unquoted `-v $M:$M:ro` | Quote every variable | Dryrun |
| Server-side prefill rate halved (15.7k vs 30.8k tok/s) | Hard-coded `AGENTX_DURATION=3600` over an 1800 s window (second-hand) | `${AGENTX_DURATION:-3600}`; derive windows from the client's own timestamps | - |
| Stop helper kills its own shell; container keeps running (~30 min lost) | `pkill -f` / `pgrep -f` matches your own `bash -c` and ssh command line | Kill by PID or exact container name | - |
| Running driver crashes with a syntax error / "Stale file handle" | Script edited, `mv`-replaced or rebased while running (bash reads incrementally) | Run from a timestamped copy; change = new file + relaunch | - |
| Queued run started on the wrong parent | Site file edited after the queue had launched it (launch within 30 s of the previous DONE) | Freeze the site file at queue time; record the actual parent; STOP file before the next launch | Ledger records what ran |
| Healthy deployment aborted | `$(grep -c X f \|\| echo 0)` yields `0\n0` | `$(grep -c X f; true)` and `\| tail -1` | Test every checker on a known-positive and known-negative input |
| Valid artifact rejected (exit 141) | `set -o pipefail` + early-exiting consumer (`grep -q`, `head`) | Restructure the check (Infera PR #218) | Same |
| False fault alarms | `fault` matches `default`, `error` matches `errors=0`; bring-up `health_generate` TimeoutError counted as Traceback | Word-bounded, signature-exact patterns | Same |
| Driver died on remote-exec "transport error"; a retry would have launched a second bench | The command may have run anyway | Idempotent check-then-start; accept only a clean "not running"; stop retrying once the result JSON exists | Judge completion by client exit code + result JSON |
| Client died at 89 % of the window | Long ssh channel dropped (suspected, not shown) | `-o ServerAliveInterval=30 -o ServerAliveCountMax=1000`; client container without `--rm` | - |
| ssh in a loop checks only the first node | ssh reads the loop's stdin | `ssh -n` / `< /dev/null` | - |
| Round blocked at `up` | Stopped containers of a previous attempt hold the name | Unique rerun suffix | Orchestrator watches the chain log for STOP |
| Mount table's last row ignored | TSV without trailing newline | Ensure trailing newline | Dryrun |

Decision rule: a round whose rendered argv/env differs from its parent by anything but the intended variable is not
launched; a round whose result cannot be confirmed from client exit code + result JSON is VOID.

---

## 11. Shared-host safety: never touch others' work  [agnostic]

Sources: `handoff:ops` (delete safety, task-scoped stop, guarded container cleanup, foreign-container and
foreign-GPU checks; the shared-node-interference and exclusive-node items there are second-hand);
`handoff:node-preflight`, `handoff:storage-host-limits`.

| Hazard | What happened | Rule |
|---|---|---|
| Stopping someone else's container | With user authorization and an evidence snapshot, a colleague's 23 h warm decode container was `docker stop`ped; the leader's HOLD arrived after the stop: irreversible (restart would not recover warm state) | Never stop or remove a container you do not own without the owner's/lead's approval given *before* the action; if approved, `docker stop` only (never `rm`), snapshot first, report what happened |
| Generic stop prefix | A vendored `stop.sh` stopped every container matching a generic tool prefix | Scope teardown to exact task-owned names; every container carries `<task-prefix>` |
| Removing own containers | Allowed later for own **exited** containers only: prefix-guarded, logs copied first, no `-v` (named cache volumes kept), each removal logged, dry mode | Same |
| "Exclusive" node still occupied | Nodes allocated exclusively carried another user's leftover containers at 263-288 GB VRAM on all 8 GPUs; a small-allocation GPU check passed (second-hand) | Preflight checks VRAM and `docker ps -a`, not a tiny allocation |
| Interference mid-run | Other tenants on decode GPUs, an external root SIGTERM to decode schedulers, node-level cleanup killing all containers (second-hand) | Per-point environment check before launch; patrols during runs; void affected points |
| Deleting files | Campaign rule (user-mandated): shared filesystems may not stop you from deleting a colleague's files, so the guard has to be your own discipline | Never delete outside your own directory; never write a recursive delete whose target is a variable (one unset variable or failed `cd` turns it into a delete of `/`); delete named paths or nothing; shared-storage cleanup = read-only audit + list for the owner/user to decide |
| Stray files | Analysis subagents left helper files outside the sanctioned workspace | Report, do not delete; briefs must state the writable directory and the delete rule |
| Job control | Same-user job names from other sessions exist | `scancel` only jobs you submitted; never touch others' jobs |

---

## 12. Run automation: wrapper, hooks, queue  [agnostic pattern]

Sources: `handoff:tools` (run wrapper, kit hooks, per-role extra-args hatch, run queue, AgentX bench harness;
the preemptible-campaign item there is second-hand), `handoff:campaign-process` (orchestrator scripts);
`handoff:runtime-patch-delivery` (hooks). Shipped
implementations (desensitized, logic unchanged): `tools/run_llr.sh` (one-point run wrapper) and `tools/queue_runs.sh`
(run queue + `STOP_QUEUE` file); see `references/tools.md`.

| Component | What it does (as built on GLM-5.2) | Pitfall it answers |
|---|---|---|
| One-point run wrapper | Wait until both nodes run no containers -> remove only own exited `<task-prefix>-*` containers (no `-v`) -> disk check -> `up` -> AgentX bench -> save `docker logs` of every container into the run dir -> `docker stop` -> rsync compact results to shared storage -> print a DONE marker | Leftover stacks, lost logs, disk blowups, manual mistakes |
| One site env per run | Header comment states "run N = reference + ONE change"; layered on its parent | Non-attributable comparisons (`one-variable-discipline`) |
| Role-scoped escape hatches | `PREFILL_/DECODE_EXTRA_ARGS` (word-split, appended) and `*_EXTRA_ENV` (validated `NAME=` form) as `-e`; defaults unchanged | Each bisect step becomes a config change, not a script edit (this enabled the bisect that found the custom all-reduce garble) |
| Minimal hooks on a borrowed kit | Back up files, assert-unique string replacements, `bash -n` the result; empty hook = kit unchanged | Forking a teammate's kit; hooks also need to be in the kit's forwarded-variable list |
| Run queue + stop file | Queue of agreed experiments launched one after another; a `STOP_QUEUE` file halts before the next launch; a recurring check analyses finished runs, updates the idea ledger, appends the next run | Nodes idle ~2.5 h after a crash while waiting for a prompt; queue race: freeze site files at queue time (section 10) |
| Round orchestrator | Disk check on both nodes -> launch chain -> poll for "bench ok A1" (abort on fail or chain STOP) -> stop -> loop until both nodes show zero own containers and zero GPU PIDs | Half-stopped rounds |
| Bench validator | Before the bench: router workers == topology; per-instance TP/EP/DP/DPA, HiCache, MTP, max-running, graph bs, attention backends, model override, KV backend, model path, simulation env, identical settings per role, GPU model; abort on orphan client processes | "Knob in config, not in process" (`live-config-verification`) |
| Preemptible-cluster kit (second-hand) | ssh shim mapping to the scheduler's in-job exec; a guard step that removes experiment containers on SIGTERM; a campaign script that resumes the plan at each requeue; patrol every 2 min writing an alert log; windows cut to 1800 s after 9 preemptions in two days | Section 8 |

---

## 13. Unattended run supervision: guards, patrols, hang watch  [agnostic]

Sources: `handoff:tools` (progress guard, patrol liveness, stale serving metrics, warm-up py-spy watcher and
py-spy wedge; the remote-guard and hang-watch items there are second-hand), `handoff:campaign-process`
(agent-team polling, teammate mailbox blocking).
Shipped implementation of the progress guard: `tools/guard_llr.sh` (v2, arms after profiling starts).

| Symptom | Cause | Fix | Detect early |
|---|---|---|---|
| Client ran ~55 min against a dead decode (run llr8 = a run of the 4+4 reproduction campaign) | Patrols grepped the last 5000 log lines for errors only | Check **progress**: decode `Decode batch` lines, client `tot in/out` counters, completed requests | A guard caught a later dead decode within 1 min |
| Healthy run stopped during warm-up (guard v1) | Guard armed at start; decode logs no batch lines for ~19 min of AgentX warm-up | Arm after `Phase profiling (profiling) started`; then every 60 s: batch lines in the last 300 s, and `HSA_STATUS_ERROR` / `Memory access fault` / `Fatal Python error` in the last 90 s -> `docker stop` only our own client | - |
| `/metrics` answers 200 but nothing moves | A dead scheduler: the HTTP server outlives it (`num_running_reqs` frozen, client counters frozen, `/health` 000) | Never use `/metrics` liveness alone | Counter deltas over time |
| Agent idle ~9 h after an overnight crash (second-hand) | A local reminder did not wake the agent | Put the guard inside the remote chain: fatal log lines or 15 min without completed requests -> stop client, save `/metrics`, tear down (~2 min to react) | - |
| Silent hang, no error | Counters stop | Hang watch: requests present but token / KV-transfer counters flat for 10 min -> auto py-spy + rocgdb capture (rocgdb attaches in ~5 s) (second-hand) | - |
| "Is warm-up stuck?" | JIT, lock deadlock or real hang | Warm-up watcher: py-spy dumps of every python process in the prefill container if warm-up has not ended after 300 s (it found the aiter lock deadlock) | - |
| Wedge with idle GPUs and no error | Scheduler loop blocked | `py-spy dump` the scheduler main thread first | - |
| Supervising agent misses messages; stale status | Agents in long sleep loops do not read mail; status messages carry write-time state | Keep waits <= 5 min; timestamps in every status; leader polls ~20 min, records a first sighting, intervenes on the second (`agent-team-ops`) | - |

---

## 14. Time budget (GLM-5.2 measurements; re-measure for a new model)

| Item | Value | Source |
|---|---|---|
| PD bring-up with graph capture | 22-35 min typical; cold ~45 min vs warm ~15 min on one same-node setup; up to ~55 min incl. prep in one log | `handoff:jit-cache-warmup`, `handoff:cluster-preemption` |
| AgentX client warm-up with no decode batches | ~19 min | `handoff:jit-cache-warmup` |
| One 3600 s bench, wall time | ~86-90 min | `handoff:cluster-preemption` |
| Full round (bring-up + A1 fresh + A2 warm) | ~3.5 h; same-node 3600 s round ~1 h 50 min on a warm node incl. 10-30 min VRAM drain | `handoff:cluster-preemption`, `handoff:version-migration` |
| VRAM drain after a large pinned pool | 10-65 min, non-monotonic | section 7 |
| PID-offset wrapper | ~8-13 s | `handoff:samenode-pid-collision` |
| Image ship (~66 GB, save piped into load over ssh) | ~5 min 37 s | `handoff:image-provenance` |
| Cache seeding (aiter + Triton, ~831 MB) | "saves ~30 min" (estimate from cold/warm difference, not paired) | `handoff:jit-cache-warmup` |
| Engine-version migration (v0.5.19 -> v0.5.21) | 5 failed rounds, then 27 debug rounds to a passing target | `handoff:version-migration` |

---

## 15. Pre-launch checklist (copy into the round orchestrator)

1. Allocation: GPUs requested explicitly; hold script `exec sleep infinity`; remaining wall time > `round_length` +
   margin; job-bound container guard or stop-before-MaxWall armed.
2. Node: ssh, docker + docker root mounted; disks < 92 % on every node; shared-FS free space if anything writes there;
   driver/kernel recorded (node class in the run label; driver-specific env applied).
3. GPU: two VRAM readings 60 s apart, all near the idle baseline (MI355X: < 400 MiB); 0 uncorrectable / deferred ECC,
   no large or growing correctable count (record a small static one); no foreign containers, KFD
   processes or listeners on your fixed ports.
4. Image: local image ID == per-node expected ID; in-image markers verified on this node; transfer-engine `.so`
   sha256 recorded.
5. Caches: keyed by node / role / GPU slot / image ID; `.so` count == reference; 0 `lock_*` files; `TMPDIR` on tmpfs.
6. Same node: PID strategy set (host PID or offset), ports < 30000 with stride 256, identical IPC mode on both legs.
7. Config: chain sourced in a clean shell, structured values printed between brackets; dryrun token-diffed against
   the parent run's live command; site file frozen.
8. Bring-up: census gate (rank PIDs disjoint, 0 MAF / Traceback / 201 / KV-fail), live audit of `server_args` and
   env, smoke through the router (garbled text is expected under simulated acceptance; it only proves the KV moved).
9. Run: driver detached on the compute node from an immutable copy; warm-up watcher; progress guard armed after
   profiling starts; disk watcher.
10. After: validate output files, save `docker logs`, stop own containers, wait for the VRAM gate before the next
    round; mark preempted / quota-hit rounds VOID.

---

## 16. Open items (not established in the GLM-5.2 campaign)

- Cause of the per-node 4-8x bring-up spread, one 20 min 45 s warm-up on a complete cache, and a weight-load
  straggler rank (`handoff:jit-cache-warmup`).
- Mechanisms of the amdgpu 6.16.13 SDMA load hang, the debug-agent packet-id abort, and the `TMPDIR`-on-NFS
  code-object fault (`handoff:node-preflight`).
- Root cause of the node that segfaulted every scheduler; of the node that killed every job after orphaned containers;
  of the cluster-wide end of all jobs (`handoff:node-preflight`, `handoff:cluster-preemption`).
- A pool-node `hipIpcGetMemHandle` failure with the PID-collision signature, never investigated
  (`handoff:samenode-pid-collision`); upstream ROCm issue for the CLR same-PID guard drafted, not posted.
- Throughput effect of node-pool kernel/driver differences under the same image (`handoff:image-provenance`).
- Why VRAM reclaim after large pinned pools takes 10-65 min and is non-monotonic (section 7).

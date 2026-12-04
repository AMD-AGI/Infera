# REPRODUCE: Forge round 1 (part 3)

`$PART` = this directory. All node work ran on crusoe MI355X nodes via the machine-pool skill (request -> "granted"
-> Spur job id). Never launch before "granted". Hard rules carried by every script: write only under yihou dirs,
delete nothing outside them, node runtime on `/mnt/m2m_nobackup/yihou/...` (never NFS: exit 139).

## 0. Fixed inputs
| item | value |
|---|---|
| image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`, digest `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d` (sglang 5d521f0d2a, aiter 581579ab) |
| repo | infera `dev/yihou/dsv41` @ `02a3ff5f880bb4be0e228e682e2f9b6a4557637a` (kit `forge/kit`, KIT_VERSION in `scripts/kit/KIT_VERSION`) |
| Forge | Hyperloom (AMD-AGI/Hyperloom) `7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd` (AKLR branch head) |
| KB | AKLR (AMD-AGI/AKLR) main `3e4ed985088574601e07766562d7a7a8d1180691`, KB dir `harness/skills/kernel-optimization-book` (KB option A) |
| KB option B (not used) | AKLR `5d59c935e7e47410e1f84bc4c2a5077816d4071d` + Hyperloom `fa94e001b88d77e69d8d50973c868a8f4a11a15d`, KB `harness/skills/aklr-kb` |
| skills | `~/.claude/skills/agent-sys-kernel-forge` (prepare_forge_workspace.py, collect_forge_output.py), `gpu-burn`, `machine-pool` |
| model | `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` (crusoe NFS, 476 GB) -> staged node-local `/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash` |
| capture text | AgentX cc-traces-weka-062126, HF cache `/shared_nfs/yihou/dsv41_vllm_pd_20261119/hf_home` (revision 23f152f6), HF offline |
| Engram overlay | `/shared_nfs/yihou/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py` |
| gateway model | `FORGE_MODEL=Claude-Opus-5.5[1m]` |
| secrets | see sec. 6 (names only) |

Source trees used by the kit build but not copied here (record only): Hyperloom + AKLR checkouts in
`/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/src/{hyperloom,aklr}`; image sources
`forge/img_src/{aiter,sglang}` (extracted from the image) and `prep/aiter_src` (aiter 581579ab) — make_ws.py reads them.

## 1. Rebuild and CPU-check the kit (dev host, ~2 min)
### 1.0 Stage the source trees make_ws.py reads (not copied into this kit; sizes in LARGE_FILES.md)
`build/make_ws.py` resolves three trees relative to its own dir `B = <dir>/forge/kit/build` (make_ws.py lines 26-31, 245):
| path it expects | content | origin (read 2026-12-04) | how to stage |
|---|---|---|---|
| `<dir>/prep/aiter_src` (`AITER_FULL = B.parents[2]/prep/aiter_src`) | ROCm/aiter full checkout, 263 MB | git checkout, `origin https://github.com/ROCm/aiter.git`, HEAD `581579ab51ca26ddd4a08a6aa6aa983a78aaf276` (`git describe`: v0.1.28-156-g581579ab5), working tree clean; submodule `3rdparty/composable_kernel` (96afae1d) NOT initialised | `git clone https://github.com/ROCm/aiter.git <dir>/prep/aiter_src && git -C <dir>/prep/aiter_src checkout 581579ab51ca26ddd4a08a6aa6aa983a78aaf276` (no submodule init). Existing copy (EXTERNAL): `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/prep/aiter_src`. Single files only: `$PART/../2_gemm_tune/scripts/prep/fetch_aiter.sh <repo-relative path>...` (GitHub contents API at the same SHA; needs `gh` auth) |
| `<dir>/research/sgl5d5/python` (`SGL_FULL = B.parents[2]/research/sgl5d5/python`) | sglang `python/` tree at 5d521f0d2a, 69 MB | NOT its own git repo (untracked dir inside the infera worktree); how it was produced is not recorded (GAP) | check out sglang 5d521f0d2a (`git clone https://github.com/sgl-project/sglang.git && git checkout 5d521f0d2a`) and use its `python/` dir. Existing copy (EXTERNAL): `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/research/sgl5d5` |
| `<dir>/forge/img_src/{aiter/{aiter,op_tests},sglang/python}` (default `--img-src B.parents[1]/img_src`) | sources as shipped inside the pinned image, 76 MB | extraction command NOT recorded (GAP); not a git repo | from the image pinned by digest (environment.md), e.g. `docker create` + `docker cp` of `/sgl-workspace/aiter/{aiter,op_tests}` and the sglang `python/` dir; these in-image paths are an assumption (only `/sgl-workspace/aiter/aiter/jit` is confirmed by part 5 REPRODUCE step 4), not verified. Existing copies (EXTERNAL): `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/img_src` (76 MB); crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/forge/img_src` (158 MB, larger tree, not compared) |

So the layout is `<dir>/{prep/aiter_src, research/sgl5d5/python, forge/img_src, forge/kit}`.

### 1.1 Copy the kit and run the CPU checks
Run from a fresh copy so the tests' `local_test/` output lands in a new yihou dir:
```bash
cp -a $PART/scripts/kit /home/yihou/<your yihou dir>/forge/kit        # needs the trees of 1.0 under /home/yihou/<your yihou dir>/
cd /home/yihou/<your yihou dir>/forge/kit
WSK_DEVICE=cpu python3 -P tests/test_kit_cpu.py      # expect "0 failure(s)"
bash tests/test_node_cpu.sh                          # expect "0 failure(s)"
python3 -P tests/test_capture_cpu.py                 # expect "0 failure(s)"
bash launch_all.sh 0 --dry-run                       # prints every node command; stages into local_test/
```
Workset rebuild (only if `build/` changed): `python3 build/make_ws.py build <new dir> [--img-src <img_src>]`, then
point `stage/` at it. The staged worksets used are in `scripts/kit/stage/` (copied verbatim).

## 2. Capture job (one node, GPUs 0-3; was v3-121 / job 379260, NODE_ROLE=capture)
```bash
NODE_ROLE=capture MAX_HOURS=8 KB_OPTION=A bash launch_all.sh <spur_job>      # stage -> setup -> launch -> burn
bash status.sh <spur_job>
```
`node/ctr_kfcap.sh` stages the model, runs `capture/kfcap_engine.py` with hooks `capture/sitecustomize.py`
(D flags: TP4, attn-DP4, EP4, DSPARK 5, `--disable-decode-cuda-graph`; env `capture/dsv41_nt_d.env`). Waves that
actually produced the data (run 3, 06:36:30Z): `KFCAP_WAVES=8192:160,131072:96,307200:24` (see
`results/nfs_status/forge_status_capture/kfcap/PROVENANCE.md`). Then `capture/route_convert.py` -> `routing.pt`
(drops calls within 120 calls of any > 960-row call, i.e. prefill chunk tails) and `capture/chain_compact.py` ->
compacted indexer chains (page pools cut to referenced pages; mission log: "12 GB -> 0.38 GB"). The result was copied to crusoe NFS
`/shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121/` by hand (not by a kit script; gap: exact copy command not recorded).
Use the existing data instead of re-capturing: `routing.pt` is in `results/kfcap/`; the 63 indexer chains are on
NFS only (`LARGE_FILES.md`).

## 3. Campaigns (one node; was v3-233 / job 379261, NODE_ROLE=campaigns, then consolidated)
```bash
NODE_ROLE=campaigns MAX_HOURS=8 KB_OPTION=A bash launch_all.sh <spur_job>    # GEMM/smla/mHC on GPU 0-2, re-measure 3, burn 6-7
# after the capture data is on the node under $FR/kfcap (+ DONE): MoE GPU 4, indexer GPU 5
NODE_ROLE=consolidated bash launch_all.sh <spur_job> --only launch
```
Per op (`node/ctr_role.sh campaign <op>`): SRCCHECK -> anchor (correctness + 2 perf runs vs `anchor/inmodel_us.json`)
-> seal (`make_ws.py seal --gate`) -> engine checkout (`node/prep_engine.sh`) -> Forge fresh. Re-measure container:
every new engine commit, sealed workset, base/cand/base. GEMM and mHC anchors FAILED (workset faster than tool2) and
were overridden by the leader (`ANCHOR_OVERRIDE`, see notes N4). MoE uses guard = gate (30 dB) (notes N7).
Stop: `touch $FR/runs/<op>/engine/.stop` or `docker stop yihou-dsv41kf-c-<short>`.

## 4. Wrap-up and final pack
On the node, in a root container of the same image: `wrapup/ctr_final.sh <op> <gpu>` inside the remeasure container (final sealed re-measure of
each HEAD into `$FR/remeasure_final/<op>`; FINAL.log lines) and `wrapup/ctr_pack.sh <NFS outdir containing yihou>` (git format-patch base..HEAD
+ bundles + results < 5 MB, big files listed). Output of round 1 = `patches/` here = NFS
`/shared_nfs/yihou/dsv41_decode_kf/forge_status_campaigns/final_20261203/` (sha256-identical, `large_manifest/`).
Apply a series onto a rebuilt base (tree hash must match `patches/README.final_pack.md`):
```bash
git rev-parse HEAD^{tree}     # == base tree in README.final_pack.md
git apply --check $PART/patches/patches/<engine>/*.patch && git am $PART/patches/patches/<engine>/*.patch
```

## 5. Offline tool3 A/B/C (v3-233 GPUs 0-3, after the campaigns)
Needs the tool3 kit (`sglang_inproc/tool3_spec_step`, ported to the nightly by the measure part; preset
`presets/t3_nt_d.args`), exported `KIT_DIR WORK_DIR CONTAINER PINNED_DIGEST`.
- Arm B overlay: the node used `/kit/ab_overlay2` = `scripts/overlays/ab_overlay2_kit_nfs/` (sitecustomize.py + per-op
  `src/<run>/` copied from the commits; COMMIT files: mHC bd6b9b8, smla 84a287a, GEMM 264bf67). Enabled by
  `PYTHONPATH=/kit/ab_overlay2 KFOV_OPS=mhc,smla,gemm KFOV_REPORT=<dir>`.
- Arm C: aiter main 826369e9a + flydsl 0.5.5 at `/cache/aiter_main:/cache/pyov_c` inside the tool3 container, 10 D-path
  JIT modules prebuilt with an `aiter_prebuild.py`-style call (`scripts/kit/round2/aiter_prebuild.py` is the later
  version). Gap: the exact round-1 staging commands for /cache/aiter_main are not in the workspace (only the round-2
  redo `scripts/kit/round2/r2_cprof_redo.sh`); validity check = runtime.log import paths (abc2 C: 71 aiter_main imports).
- Run (what produced `results/t3_abc/`): `MR=1024 bash scripts/t3_abc/ab_seq.sh abc2 8:1:A 8:2:mhc,smla,gemm 8:3:C 32:1:A ...`
  (exact item order = the iteration dir names in `results/t3_abc/iterations_nfs_full/`; log `ab_abc2_seq.log`), point
  args: `--tp-size 4 --ep-size 4 --enable-dp-attention --batch-size 4*B --max-running-requests 1024 --input-len 131072
  --output-len 256 --accept-length 3.51 --warmup-steps 3 --synthetic-prefix-tail 2048`.
- Table: `python3 scripts/t3_abc/ab_table.py` over the iteration dirs -> `results/t3_abc/ab_table_abc2.md`.

## 6. Secrets (names / sources only)
- Forge gateway env file `~/.yihou_forge.env` on the crusoe NFS home (mode 0600; `node/kit.env` ENVF), passed to
  containers by `--env-file`; variable names listed in
  `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_kf_20261120/dsv41_kf_20261120.packup_20261201/SECRETS.md`; local
  source of the values `yihou/dsv41_kf_20261120/.secrets/forge.env` (0600). Never copy values.
- Crusoe access: ssh to login node spur005 + `spur exec` into the held job (machine-pool skill); docker socket 0666 on
  the node (machine-pool crusoe.md).
- No registry login needed if the image is present on the node (pull: public lmsysorg image).

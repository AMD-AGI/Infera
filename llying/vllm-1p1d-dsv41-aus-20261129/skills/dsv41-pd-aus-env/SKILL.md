---
name: dsv41-pd-aus-env
description: Environment requirements, node checks and known pitfalls for running DeepSeek-V4.1-Flash 1P1D (Infera + vLLM, P DP2 + D DP2 on one MI355X node, UMBP host KV tier, Mooncake P->D) on the AUS cluster (smci355-ccs-aus, Slurm Compute-DCPT). Use before bringing up a DSV4.1 PD deployment on a new AUS node, when a round fails at startup, or when results look off (slow P steps, KFD stalls, deadlocks).
---

# DSV4.1-Flash 1P1D on AUS: environment requirements and checks

This skill is the checklist that every AUS round of the DSV4.1 PD work (11-29 .. 12-07) depended on. Follow the
sections in order on a new node; section 6 lists the failure signatures and their fixes. A read-only node check
script is next to this file: `node_check.sh` (run it through `srun --overlap` on the node, see section 3).

Paths below are the 12-07 values; if they moved, read `w/scripts/env.sh` and `w/scripts/cluster.aus.sh` in the
work dir first (`W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w`).

## 1. What the deployment needs

| Item | Value / where |
|---|---|
| Engine image | `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2` (vLLM nightly 9c1d45c2 + Infera kit commit 054985cc1). Saved tar: `/perf_apps/liyingli/images/infera-vllm-dsv41_054985cc1e03-nightly-9c1d45c2.tar` (`docker load -i`, ~28 GB, a few minutes). Build only if the tar is gone: kit `build_image.sh` at commit 054985cc1; Docker Hub needs an anonymous pull (`DOCKER_CONFIG=$(mktemp -d) docker pull ...`) because the stored token is stale |
| Kit | Infera branch `llying/example/vllm_1p1d_dsv41_flash`, dir `examples/vllm_1p1d_dsv41_flash` (`$W/../kit`) |
| Model | `/perf_apps/data/models/DeepSeek-V4.1-Flash` (mounted read-only) |
| InferenceX / AgentX | `$W/InferenceX` at bd334b4f (agentx-harness 1.0.14); HF cache with `semianalysisai/cc-traces-weka-062126` at `HFC` in env.sh |
| GPUs | P = HIP 0,1 (DP2, TP1), D = HIP 4,5 (DP2, TP1). Use **HIP indices** (`torch.cuda.mem_get_info` inside the image), not rocm-smi numbers |
| Host memory | UMBP pool 800 GB + Engram tables 2 x 94.42 GiB per leg (P and D each, unless `engram_xleg` shares them) + UvaBuffers ~12 GiB. All of it is driver-managed (HIP VMM) and is charged to the **GTT of card1** (first ROCr GPU), limit **1,511 GiB**. Keep card1 GTT <= ~1,150 GiB (see 6.4) |
| Network | P->D over Mooncake RDMA on all 8 `ionic_*` rails, `MC_GID_INDEX=1` (must be an IPv4-mapped `::ffff:` GID), data-plane IP = address of interface `fenic`. `MC_IB_TIMEOUT=18` |
| KV / spec | fp8_e4m3 KV, block 128; DSpark spec decode with the InferenceX golden AL for the chosen k (k=4 3.26, k=3 2.90, k=2 2.43) |
| Node-local cache | `NODE_CACHE=/scratch/liyingli/dsv41opt-cache` (agentx runtime venv). `/scratch` itself is root-owned: create your own subdir |
| Ports | etcd 22379, router 28700, P 31300, D 31301 (off the kit defaults to avoid co-tenants) |

## 2. Slurm: getting and keeping a node

- Partition `Compute-DCPT`, account `emad`, QOS `batch` (others available: debug 1 h, normal prio 0, shared-low 8 h).
  `batch` is **preemptible by perf and shared-medium**; every QOS we have is preemptible. Hold the node for a day
  and run rounds inside it:
  `sbatch $W/scripts/hold_node.sbatch` (exclusive, `--mem=0`, `--gres=gpu:8`, 1 day), then
  `srun --jobid=<job> --overlap -w <node> -N1 ...` for every step.
- **Never** submit with `--begin` (it lowers the effective priority); queue the next hold job hours before the
  current one expires. Queue estimates on AUS swing by +-12 h; 14 of 20 nodes are often drained.
- After a preemption the job is requeued automatically; Docker containers started by srun keep running on the old
  node (you cannot log in any more), and the next node may have someone else's containers.
- Login node: only reading logs and submitting. No builds, image pulls, tests or `find /` there.

## 3. Node preparation (every new allocation)

Run `node_check.sh` first (read-only):
`srun --jobid=<job> --overlap -w <node> -N1 bash /perf_apps/liyingli/bench_agentx/.claude/skills/dsv41-pd-aus-env/node_check.sh`
Then, in this order (this is what `$W/scripts/auto_resume.sh` automates):

1. **Leftover containers**: `docker ps`. Stop (do not remove) any container that is not ours (`docker stop`) - the
   user authorised this; never wait on someone for a decision. Our own stale ones (`lyl-dsv41*`) are removed by
   `run_aus.sh`.
2. **Image**: `docker image inspect $IMAGE || docker load -i <tar>`.
3. **NODE_CACHE**: `mkdir -p $NODE_CACHE/agentx-runtime && chmod -R 777 $NODE_CACHE` ("chmod ... Operation not
   permitted" on files left by earlier containers is harmless).
4. **Page cache**: if `free -g` shows buff/cache > ~500 GB, run `$W/scripts/node_prime.sh 300` (touches
   MemAvailable-300 GB interleaved, ~7 min). Without it the first round's P is 15-40% slow (Engram lookups x5-15,
   page migrations).
5. **node_bench**: `$W/scripts/node_bench.sh <out>` - expect RCCL 16k all-gather / reduce-scatter 54-56 GB/s on the P
   pair (D pair RS ~51 GB/s is normal on every AUS node), bf16 GEMM 1,420-1,490 TFLOP/s per GPU. Use numeric
   group ids for `--group-add` (the name `render` may not resolve).
6. **amdgpu version** decides the memory-registration mode: >= 6.19 -> `MR_MODE=gem`, 6.16 -> `peermem`
   (`cluster.aus.sh` does this automatically; AUS mixes both).

## 4. Launch

```bash
cd $W; EX="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
srun --jobid=<job> --overlap -w <node> -N1 env ARM=arms/<arm>.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off \
  PREFILL_GPUS=0,1 DECODE_GPUS=4,5 EXTRA_INSTR="$EX" AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 DP_NEVER_PAUSE=0 \
  HOSTALLOC_LOG=0 RUN=<name> bash scripts/run_aus.sh > logs/<name>.out 2>&1
```
A round = bring-up (~6-13 min) + gate (gsm8k + needle 16k/64k/128k, ~2 min) + golden restart (~3.5 min) + AgentX
(warm-up + 3600 s scored window, ~105 min). Progress lines go to `$W/logs/summary.log`.

## 5. Checks that must pass in every round

- `summary.log` smoke line: router sees 1+1 workers, RDMA NICs on P sent bytes, "decode never timed out waiting for a
  prefill send (0)", both legs DP2 fp8_e4m3, KV cache in KFD memory with the expected MR mode, P wired to UMBP.
- Gate: gsm8k >= 0.95 (typical 0.955-0.985; a single runaway to 16,383 tokens happens occasionally and is not
  caused by the change), needle 32/32 at 16k/64k/128k, kv-aware probe 8/8.
- `decode.log`: `num_speculative_tokens` and `synthetic_acceptance_length` match the arm (the summary line
  "decode on golden X" prints `GOLDEN_AL`).
- No `queue-intercept` lines in P/D logs (see 6.1); every instr module prints its `[module] patched` line.
- After the run: KFD evictions near 0 s, compact_stall in the hundreds at most, UMBP "unavailable in the scored
  window" 0 s, "refused transfers" 0.

## 6. Known failure signatures and fixes

1. **Decode deadlock / hang with the segmented HIP-graph executor** (~half of runs before the fix): caused by
   rocprofiler-sdk queue interception (`ROCPROFILER_QUEUE_INTERPOSITION=0` in the image) with reused signals; it also
   silently drops stream priorities. Fix: `ROCPROFILER_REGISTER_ENABLED=0` in both legs' env (all arms from c22 on).
2. **Slow first round on a fresh node** (P 15-40% slow, high pgmigrate): page cache -> run `node_prime.sh` (3.4).
3. **Results drift for hours after the node starts**: on n10-29 the same baseline rose 812k -> 818k -> 829k over 15 h
   while KFD stalls fell 66 s -> 0. Never compare an early baseline with a late arm: alternate A/B/A/B on the same
   node and judge against the neighbouring baselines (same-node noise ~0.4%).
4. **Host-memory pressure** (P full steps +27%, compact_stall x10-75, KFD evictions > 60 s): card1 GTT near 1,511 GiB,
   e.g. UMBP 1,100 GB without Engram sharing (card1 ~1,414 GiB). The VMM "interleave over NUMA nodes" request does
   not take effect on this driver - everything lands on node 0. Keep UMBP at 800 GB, or share the Engram table
   across legs (`instr/engram_xleg`, frees 188.8 GiB of card1 GTT) before going to ~1,000 GB.
5. **"Stale file handle" / pipeline rc=2 mid-run**: a running bash script on NFS was edited in place. Never edit a
   script while a round uses it; write a new file and `mv` it.
6. **Requeue after preemption** leaves your containers on the old node; the next node needs the full section-3 prep.
7. **`pkill -f` / `pgrep -f` with a pattern that matches your own command kills your shell**: kill explicit PIDs.
8. **Killing a chain script does not kill the srun it started**: check `ps` for live `srun --jobid` steps before
   starting another round, or two rounds will share the GPUs.
9. **MORI "transfers are refused while N timed-out transfer(s) are still blocked"**: too many concurrent UMBP
   transfers (seen with the separate load pool `umbp_load_pool`); counts as misses.
10. **OOM in decode 45-47 min into warm-up** with `--max-num-seqs 512` variants: allocator fragmentation; the 6 GiB
    allocator cushion (`instr/d_alloc_cushion`, k23+) fixes it.

## 7. Where things are recorded

- Results and reasoning: `dsv41-opt-20261129/LOG-AUS-1202.zh-CN.md`; shared crusoe/AUS claim table:
  `repo/llying/vllm-1p1d-dsv41-aus-20261129/COORDINATION.md` (claim before starting, `git pull --rebase` first, read
  crusoe's latest LOG / commits before planning).
- Push with `$W/scripts/sync_repo.sh "<msg>"` (rebases first, never force-pushes). If GitHub returns a SAML SSO 403,
  the user must re-authorise the GitHub CLI / SSH key for AMD-AGI.

# Part 16 - reproduce the round-3 tool3 A/B and LOO on an openai (smci355) MI355X node

Prereqs: a pool grant on the openai cluster (machine-pool skill; never sbatch by hand), docker on the node host, the shared
`/perf_apps` mount, >= ~480 GB free under `/data/yihou` for the node-local model copy (476 GB at 12-05, mission.md 18:42:08Z).
Every command runs ON the node host from a node-local copy of the script (never run a script that lives on NFS while it
may be re-staged; memory `never-replace-running-script.md`).

## 0. Inputs on `/perf_apps/yihou/dsv41_decode_kf/round3_oai/` (N)
`kit_t3.tgz` (sha256 cacdbdea...1085), `aiter_main_826369e9a_topk.tar` (8f6cc01c...e2e2), `ab_overlay6_r3/` (prebuilt
round-3 root, `root/rebuild_report.json` lists the 5 HEADs), `ab_seq_v2.sh`, `ab_seq_v3.sh`, `ab_table.py`, `loo_table.py`.
The scripts are in `scripts/` here; the two archives and the overlay dir are by reference (README section 3).
Model source: `/perf_apps/data/models/DeepSeek-V4.1-Flash` (48 safetensors shards).
Image: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`, registry digest
`sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`; local image Id on n04-29 (containerd store)
`sha256:10e5a766c7030cd810a00ebf32e4b57b45e71097f3a021d47f4021160a66c790` (`container-inspect.json` of every run).

## 1. A/B (GPUs 0-3), ~50 min after the model copy
```bash
mkdir -p /data/yihou && cp /perf_apps/yihou/dsv41_decode_kf/round3_oai/r3_t3ab_oai.sh /data/yihou/r3_t3ab_oai.sh
TAG=r3o GPUS=0,1,2,3 STOP_HHMM=1640 bash /data/yihou/r3_t3ab_oai.sh
```
Steps inside (script comments): image pull + repo-digest check + local Id pin -> model copy (24 parallel cp, byte-total
check) -> kit + overlay to `/data/yihou/dsv41_decode_kf_t3/kit_t3/` -> container `yihou-dsv41-t3r3o` (kit
`create_container.sh`) -> top-k module build with the JIT seed (`notes.md` T2) -> GPU unit smoke (`FAILS: none`
required) -> hit smoke B8/B32/B40 + `check_hits.py` -> 8 runs `8:1:A 8:2:X 32:1:X 32:2:A 32:3:A 32:4:X 40:1:X 40:2:A` ->
`ab_table_r3o.md` + per-run files copied to `$N/t3ab_r3o/`.
Expect `check_hits B* not clean` on this kit even when hits are fine (`notes.md` T3); read `check_hits.log` "hits" and
compare with `overlay_ref/HITS_EXPECTED.md` instead of trusting the exit code.

## 2. LOO B32 L128k (what actually produced t3loo_r3n)
The LOO wrapper `r3_loo_oai.sh` (second container on GPUs 4-7, `--pid host`) never measured anything (r3l: STOP on the
false hit-smoke verdict; r3m: wrong pin, `notes.md` T1/T3). The successful r3n ran `ab_seq_v3.sh` directly in the A/B
container on GPUs 0-3 with work dir `/data/yihou/dsv41_decode_kf_t3/work_r3o`; the exact command line was not saved. The
equivalent, matching `r3n.log` (item order and names) and `r3_t3ab_oai.sh`'s exports:
```bash
K=/data/yihou/dsv41_decode_kf_t3/kit_t3; [ -f $K/ab_seq_v3.sh ] || cp /perf_apps/yihou/dsv41_decode_kf/round3_oai/ab_seq_v3.sh $K/
export KIT_DIR=$K WORK_DIR=/data/yihou/dsv41_decode_kf_t3/work_r3o CONTAINER=yihou-dsv41-t3r3o OVL=ab_overlay6_r3o \
  PINNED_DIGEST=$(docker image inspect -f '{{.Id}}' lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201)
X=moe,indexer,smla,mhc,gemm,topk; XI=moe,smla,mhc,gemm,topk; XT=moe,indexer,smla,mhc,gemm; L=131072
cd $WORK_DIR && STOP_HHMM=<HHMM UTC> bash $K/ab_seq_v3.sh r3n \
  32:1:$X:$L 32:1:$XI:$L 32:1:$XT:$L 32:2:$XI:$L 32:2:$XT:$L 32:2:$X:$L 32:3:$XT:$L 32:3:$X:$L 32:3:$XI:$L
python3 /perf_apps/yihou/dsv41_decode_kf/round3_oai/loo_table.py $WORK_DIR/iterations r3n
```
`ab_seq_v3.sh` sources the tool3 kit's `run_decode.sh`, whose container check (`lib_t3.sh` line 25) compares
`docker inspect .Image` with `PINNED_DIGEST`; set it to the local Id, not the registry digest. About 3.5-4 min per run
(r3n.log: 16:57:56Z -> 17:30:54Z for 9 runs).

## 3. Recompute the tables from this packup (CPU, read-only)
```bash
cd parts/16_r3_tool3_openai
IT=results/results_oai/t3loo_r3n/work_r3o_copy/work_r3o/iterations
python3 -I scripts/ab_table.py  $IT r3o   # == results/ab_table_recomputed_20261206.md
python3 -I scripts/loo_table.py $IT r3n   # == results/loo_table_recomputed_20261206.md
```

## 4. End of node use
`scripts/r3_oai_clean.NOT_RUN.sh` is forge2's end script (copies LOO files, removes the two containers by literal name,
deletes the node-local dirs by literal path via a root container). It was NOT run: on 12-06 the user chose to leave the
node data (part 17). Run it only with the user's explicit OK for that node.

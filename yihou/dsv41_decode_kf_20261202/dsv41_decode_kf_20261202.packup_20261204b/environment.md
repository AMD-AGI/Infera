# Environment: deltas since the 20261204 kit

Base environment (native 1.0 nightly image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`
`sha256:324984b5...0971d`, client, model, dataset, nodes before 08:00Z): `../dsv41_decode_kf_20261202.packup_20261204/environment.md`.
Times are UTC on 2026-12-04. Sources: `spec/mission.md`, `parts/9_aklr_node_validation/README.md`, `parts/10_forge_r3/README.md`,
`parts/11_ops_incidents/README.md`.

## New software: the AKLR test image (parts 8, 9)
| item | value | source |
|---|---|---|
| image | `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5` | AKLR main `stack.json`; part 9 kit |
| sglang | 0.5.23 | part 9 `results/node_live_v3-221/results/prep/image_stack.txt` |
| aiter | `amd-aiter 0.1.26.dev144+g285579b62` | same |
| triton | 3.8.0+git4cff872c | same |
| flydsl | 0.4.0 in the image's pip list, but 0.5.0 in the validate report header (container after `install_aklr.sh`). Not reconciled | part 9 notes |
| torch / HIP | 2.11.0+rocm10.0.0 / 7.15.26333 | same |
| fastokens | absent from the image; 0.3.7 pip-installed in every engine container (PD_PRE) = forced difference #6 | part 9 README |
| AKLR | PR branches based on upstream `61fb0fce4`; combined merge `c5d8d2ae6` = `local/dsv41-all-20261204-151211` on mirror main `43c6b8b4`; bundle `aklr_20261204-151243.bundle` sha256 `de7c3ce8...02f4` | parts 8, 9 |
| PR heads | mhc `753e54610`, gemm `bdd656697`, smla `185aab284`, moe `091875f20`, indexer `d37381b04` | part 8 (checked against `git ls-remote`) |

The AKLR e2e uses the native c320 2P1D AgentX config (previous kit, part 6, run v226nq) with 6 image-forced differences.
They are listed in `parts/9_aklr_node_validation/README.md`: 0.5.23 image, GEM overlay re-applied, Engram GTT overlay e1
re-applied, PD_SGL10 off, PD_KEV=1, and fastokens installed.

## Forge round 3 (part 10)
Same Forge kit family as rounds 1-2 (`kit_r3`), with BEST_FROM = the round-2 final pack. setup.txt records hyperloom
`7d51b4af` and aklr `3e4ed985`, model `Claude-Opus-5.5[1m]`, `MAX_HOURS=10`, and `NODE_ROLE=consolidated`: GPUs 0/1/2/4/5 run
the campaigns, GPU 3 the re-measure and GPUs 6-7 gpu-burn.

## Nodes used after 08:00Z (all crusoe `crsuse2-m2m-v3-*`, 8x MI355X, Spur partition amd-spur)
| node | Spur job (kind) | held (UTC) | used for | part |
|---|---|---|---|---|
| v3-194 | 383145 (oai) | granted 09:18-09:20Z -> running; Slurm start 09:15:57Z, 11.99 h wall (~21:15Z); pool expected_end 21:10:57Z; request lease 20:54Z (mission) | Forge round 3 | 10 |
| v3-218 | 383368 (agentx) | 13:01Z -> excluded 13:04Z | none: docker broken (`/var/lib/containerd` content store missing) | 9, 11 |
| v3-136 | 383698 (agentx) | 13:31Z -> released 15:04-15:06Z | per-op and 4-op validate, native smoke nax1/nax2, failed A/B r2 (alf2/aln2) | 9 |
| v3-221 | 383883 (agentx) | 15:18-15:19Z -> running; Slurm start 15:16:35Z, 8.0 h wall (~23:16Z); pool expected_end 23:12:51Z | 5-op validate (PASSED 15:22Z), smoke nax3, A/B r3 (alf3/aln3) | 9 |
| v3-182 | 382005 (oai) | -> released 07:00-07:15Z | previous kit only | - |

Runtime dirs on the nodes: `/mnt/m2m_nobackup/yihou/{aklr_node,dsv41_decode_kf}/`. NFS: `/shared_nfs/yihou/aklr_node_20261204/`
and `/shared_nfs/yihou/dsv41_decode_kf/`.

GAP: host amdgpu driver, GPU firmware, RDMA NIC/firmware and host CPU/RAM were not captured for v3-194, v3-136 or v3-221.

## Local host
`/home/yihou` is on a 100 GB quota. It was 98-100% full around 09:43-10:40Z and 76% (25 GB free) at 15:48Z
(part 11). Scratch and backups for this work live in `/var/tmp/yihou/`, which is on the same root filesystem.

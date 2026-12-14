# Code pointer — fake-input decode tool (tool 1)

## Where the original lives
| What | Location | Note |
|---|---|---|
| Experiment kits 01/02/03 + AgentX follow-up brief | repo `rocm-llm-bench` (a teammate's fork), branch `dev.<user>.glm52.decode.only.fake.input`, commit `311fcb2` ("Archive GLM-5.2 decode experiments and AgentX task brief"; adds `experiments/` only, 425 files, no change to the default server recipe) | `results/` is git-ignored in that repo, so REPORT/COMPARISON files are NOT in git; 03's results exist in a local pack-up; 02's `results/COMPARISON.md` was not located (gap) |
| `experiments/02-fake-d-long-c16/` | same branch | first bring-up, TP8/EP1, ISL 289652 / OSL 774, c16; `patches/` (the three fake-only patches), `source/RESEARCH.md` (code read of the fake path), `scripts/original/` |
| `experiments/03-fake-d-tp4ep4-10k500/` | same branch | TP4/EP4, ISL 10000 / OSL 500, c16 and c32; `reference/launcher-adaptation.diff` |
| `experiments/tasks/glm52-fake-input-agentx-variable-trace.md` | same branch | follow-up brief; its "NOT implemented" status was written before the follow-up actually ran the same day |
| TP8/EP8 DPA C256 workspace (DPA+MTP hang fix, client room fix, raw-data gate) | shared-NFS playground workspace (not in git) | `source/eagle_worker_v2_dpgraph_fix*.py`, `source/serving_fake_room_fix*.py`, `scripts/{launch,bench,gate}*.{sh,py}`, `results/{REPORT,FINDINGS}*.md` |
| AgentX variable-trace workspace | shared-NFS playground workspace (not in git) | `scripts/replay.sh`, `source/fake_agentx_guard.patch` (AIPerf `openai_chat.py`), `results/summary.json` |
| Upstream pieces used unmodified | SGLang `--disaggregation-transfer-backend fake` (`srt/disaggregation/fake/conn.py`), `sglang.benchmark.serving --fake-prefill` (`benchmark/serving.py:1988-1991, 2728-2735`), `FAKE_BOOTSTRAP_HOST` (`srt/disaggregation/utils.py`) | line numbers at SGLang `402df1e1` (a teammate's GLM-5.2 dev fork) |

## Pinned stack (all GLM-5.2 rounds)
- SGLang `402df1e1e453e1e85ec0f5ac4052d36598cc691a`, AITER `2c71811b32c8ce2e1266aedaec199df7d90f597d`.
- `${IMAGE}`: a rocm-llm-bench image built on `lmsysorg/sglang:v0.5.18-rocm720-mi35x`, pinned by digest.
- AgentX client: InferenceX `6d6d296c6d323540e566b005e68c6522c816ed23`, AIPerf `754356e9a39acc6cc6afb242d123bb57c3fb6f75`,
  dataset `semianalysisai/cc-traces-weka-062126` revision `23f152f6f0f9399a85901b89a6458def0ef16729` (train, 393 entries).

## Copied here (desensitized: paths, hosts, users and personal env-var prefixes replaced; logic kept)
| File | From | Changes vs original |
|---|---|---|
| `patches/fake_proposal.patch`, `fake_index_elision.patch`, `fake_topk_domain.patch` | 02 `patches/` | verbatim |
| `patches/dpa_mtp_draft_graph_veto.excerpt.py.txt` | DPA workspace `source/eagle_worker_v2_dpgraph_fix*.py` (69 KB) | changed hunks only; env var renamed to `DPA_MTP_FIX` |
| `patches/client_fake_room.excerpt.py.txt` | DPA workspace `source/serving_fake_room_fix*.py` (108 KB) | changed hunks only; env var renamed to `FAKE_DP_SIZE` |
| `launch_fake_decode.sh` | 02 `launch_fake_measure.sh` + 03 diff + DPA `launch*.sh` | merged into one parameterised launcher; reference-kit env toggles (`REF_ENV`, `PREWARM_NCCL`, `MTP=0`, `DSA_BACKEND`) dropped |
| `bench_fake_decode.sh` | DPA `bench*.sh` (shape of 02/03 `bench.sh`) | dataset-size guard added |
| `preflight_fake.py` | 02 `preflight.py` | sentinel imported; `--port`, `--room-per-request` added |
| `gate_round.py` | DPA `gate*.py` | rename only |
| `agentx_replay_forwarding.excerpt.sh` | AgentX workspace `scripts/replay.sh` | trimmed to the forwarding/assertion core |

Not copied: AIPerf guard patch, AgentX summarizer and CPU payload tests, 02 diagnostic launchers / bounds-check
`dsa_backend` copies, raw round data.

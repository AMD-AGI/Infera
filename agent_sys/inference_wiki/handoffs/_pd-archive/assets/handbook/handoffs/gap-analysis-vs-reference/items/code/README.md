# Analysis scripts and reference kit patch of the gap analysis (desensitized)
| file | what | why | how |
|---|---|---|---|
| `argdiff.py` | Diff of the SGLang `server_args` line of two server logs | Lists every effective engine argument that differs between your stack and the reference (env and router flags must be diffed separately) | `python3 -I argdiff.py ours/decode.log ref/decode.log ours ref` |
| `stage_diff.py` | Per-stage request-latency histogram compare (count and mean per metric, stage, DP rank, PP rank) between two `/metrics` snapshots | Locates the one stage that differs; equal per-rank counts reveal a count-based DP pick | `python3 -I stage_diff.py ours_decode.prom ref_decode.prom decode` |
| `prealloc_attrib.py` | Attribution of decode pre-allocation queueing from 5 s `/metrics` samples | Separates "pool too small / running cap" from "router sent work to a full rank while another had room" | `python3 -I prealloc_attrib.py samples.tsv <t0> <t1> <running_cap_per_rank>` |
| `sglang_2p1d_glm5.2.reference-kit.patch` | The reference kit's scripts, derived from Infera 06796e13, as a patch on `examples/sglang_2p1d_glm5.2` of Infera release v0.3.1 (README.md left out) | Rebuilds `${KIT_DIR}` for `items/command` without a development-branch checkout: the patched scripts equal the commit's byte for byte. The llr stack also needs the teammate's PP4 kit diff and the patched `deepseek_v2.py`, which are not shipped | `git apply sglang_2p1d_glm5.2.reference-kit.patch` at the root of a v0.3.1 checkout, then `KIT_DIR=<checkout>/examples/sglang_2p1d_glm5.2` |

Notes:
- The histograms are cumulative from process start (warm-up included). Compare means and per-rank counts, not totals.
- `stage_diff.py` was adapted from the script used in the analysis (which read our side from a key=value dump and the
  reference from Prometheus text); the arithmetic (sum/count per label set) is unchanged.
- `prealloc_attrib.py` is the analysis script with the running cap made a parameter (24 per rank in our stack:
  max running 96 over 4 DP ranks) and the rank count no longer fixed at 4.

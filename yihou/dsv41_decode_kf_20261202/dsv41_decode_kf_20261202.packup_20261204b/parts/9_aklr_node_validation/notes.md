# notes - part 9 (timeline, incidents, observations). Times UTC, 2026-12-04.
Sources: ../../../mission.md (12-04 entries), ../../../coordination/team-polls.md (lines 77-79), combined.log / go_*.log /
s3.log files copied under results/.

## Timeline
- ~10:00Z user: AKLR draft PRs first, then adapt to the newest AKLR-supported image and test there; one PR per op.
  AMD-AGI/AKLR#509 (issue). 10:06Z node requested; aklr-node builds the kit.
- 10:34Z user: AKLR e2e = exact c320 2P1D AgentX config; only the image differs.
- 11:10Z drafts #510 mhc, #511 gemm, #512 smla (703629d65), #513 moe (091875f20), #514 indexer (d37381b04); CPU-checked only.
- 11:15Z user: ONE combined pass (all 5 merged locally, one validate, one c320 A/B all-off vs all-on) + per-op serving proof.
- 13:03Z v3-218 (job 383368): docker broken, released (below).
- 13:32Z v3-136 (job 383698) granted; 13:35Z combined runid 1.
- 13:38Z validate (5 ops) rc=1: smla baseline platform_fault. 13:39Z smoke nax1: P0 died (fastokens ImportError).
- 13:49Z lead: node idle while reported busy (burn exited ~13:37). 14:07Z lead launched per-op validates; 14:08Z aklr-node
  unresponsive 16 min.
- 14:19-14:24Z nax2 smoke (no `--tokenizer-backend`) serves. Per-op validate: mhc/gemm/indexer/moe(pr, aiter) passed.
- 14:37Z merge without smla (local/dsv41-all-20261204-143732, 1199e61f); 14:41Z 4-op validate passed.
- 14:41Z A/B r1: both arms "no contract ids" (git dubious ownership -> origin/main...HEAD inaccessible) -> fixed with
  GIT_CONFIG_* safe.directory in env.sh.
- 14:44Z A/B r2 (alf2/aln2): P0 died at startup in both arms (ImportError DisaggregationMode). Root cause (lead 15:11Z):
  a comment + assignment inserted between backslash-continued env-prefix lines in go_cru_aklr.sh made PD_IMG & co plain
  shell variables, so the chain ran the lib defaults (11-11 image, gateway router) - s3.log of alf2 shows
  img=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111. combined.sh did not stop on the startup death; node idle
  14:46-15:05; 15:04Z lead released v3-136 (pool refused more excuse).
- 15:08Z smla #512 fixed (185aab284, baseline accepts kv_cache_layout). 15:10Z kit fixed (pd/chain_env.sh split out,
  stop on startup death, CPU dry-run pd/dry/ + pd/test_chain_env.sh). 15:12Z merge of all 5 (c5d8d2ae).
- 15:19Z v3-221 (job 383883) granted; combined runid 1: validate 5 ops PASSED 15:22:16Z (184 s); smoke reused tag nax1 whose
  NFS run dir was the 13:39Z v3-136 one -> stale s3.log read as "died during startup" -> STOP 15:23Z; GPUs idle 15:23-15:41.
  combined.sh got a preflight (refuses a run id whose NFS run dirs exist).
- 15:28Z user: after this batch at most ONE crusoe node at a time; openai DCPT may be used alongside.
- 15:41Z lead relaunch `smoke ab` runid 3; 15:45:58Z nax3 smoke served; 15:50:07Z A/B arm off (alf3) started.

## Node incidents
- v3-218 (job 383368, agentx): containerd content store /var/lib/containerd missing -> docker pull and run fail. Nothing
  changed on the node; pool asked to exclude/release/re-request.
- v3-136 (job 383698, agentx): (a) validate abort on smla baseline (kv_cache_layout kwarg); (b) fastokens missing in the AKLR
  image = forced difference #6; (c) env-block bug -> P/D ran the 11-11 image -> ImportError; (d) idle gaps (~13:37-13:51
  burn/validate gone while reported running; 14:46-15:05 after the A/B startup death). Released 15:04Z by the lead.
- v3-221 (job 383883, agentx): stale tag nax1 clash (18 min idle). Running.

## Observations (recorded, not interpreted)
- The AKLR main base moved between the two nodes' bundles: v3-136 validates show base 61fb0fce43f8, v3-221 shows 43c6b8b47640.
  The per-op branches are still based on 61fb0fce (patches/*.vs_main.diff use the merge base).
- `flydsl` 0.4.0 in the image's pip list vs 0.5.0 in the validate report header (container after `install_aklr.sh`).
- moe: 19/21 workloads demoted not_faster on both nodes (speedup 0.97-1.12 vs the aiter FusedMoeBaseline); on v3-221 n_tokens 24 and 528 passed.
- smla on v3-221: 12/42 demoted not_faster; speedup range 0.87-1.44.
- Smoke completions (smoke.json, aklr_chat*.json) on the AKLR image are short reasoning_content texts cut at max length;
  their text quality was not evaluated (perf phase; no correctness gate).
- Earlier AKLR assets test on 12-02 (aklr_e2e/RESULT.md, previous kit) is a different thing: existing upstream AKLR routes
  on the 1.0 nightly, no measurable TPOT gain.

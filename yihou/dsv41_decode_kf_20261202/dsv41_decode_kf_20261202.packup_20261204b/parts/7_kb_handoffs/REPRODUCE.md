# REPRODUCE / how to resume - KB handoffs

Tool: `astk` = `python3 /home/yihou/dev/git.16-19/infera/agent_sys/tools/skill/lib/astk.py` (infera main, agent_sys
commit 962845a65c03e1195dab41ae9a2d97940a415a63, as recorded in each staging META.astk.json). CPU only, no GPU/node.
Knowledge repo: `git@github.com:dorado269/infera_knowledge.git`, clone `~/.cache/infera-agent-sys/knowledge`,
config `~/.config/infera-agent-sys/config.json` (user `yihou`). Secrets: GitHub ssh key + `gh` auth (names only).

H=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/kb_handoffs_20261204

## 1. Verify what was released (re-run 2026-12-04 ~15:50Z, all 5 matched the manifests)
    for n in dsv41-decode-kf-campaign dsv41-decode-bench-tool-nightly dsv41-calibprof-c320-decode \
             dsv41-gemm-retune-nightly dsv41-decode-worksets-kfcap; do
      echo "$n $(python3 $ASTK digest $H/$n/content | tail -1)"; done
    # compare with results/store_seals/*/<latest v>/manifest.yaml and results/prs/staging_META.<name>.json "digest"
    python3 $ASTK audit $H/<name>/content          # size / secret / placeholder audit

## 2. Re-seal after an edit (the path the 12-04 fixers used)
    python3 $ASTK check --help                      # pre-check + all validators of a kind on a content dir
    python3 $ASTK seal --package <task package> --kind <kind> --content $H/<name>/content --store $H/store
    # kinds: kernel_campaign_result, decode_bench_tool, calibprof_server_profile, gemm_tuned_configs, operator_workset
    # task package paths used for the 12-04 seals: NOT recorded (gap; validation.yaml names the validators and task_id only)
  Edit rule learned from the incident: write via temp file + rename, check free space (`df -h /home/yihou`) first,
  and after any edit pass check `find $H/*/content -type f -empty` against the previous seal.

## 3. Back up, promote, release PR
    scripts/kb_backup.yihou.sh   # pattern: astk remote backup <latest store vN> --name <name> --context ... --tag ... --summary ...
    python3 $ASTK remote promote handoff <name>      # yihou/draft -> yihou/staging/handoffs/<name>
    python3 $ASTK remote release-pr handoff <name>   # PR release/yihou-handoff-<name> -> main
  Only the worksets invocation of `kb_backup.sh` survived on disk (the file was overwritten per handoff); context/tags
  for the other four are in `results/prs/staging_META.<name>.json` (`context`, `tags`, `summary`).

## 4. Rebuild the v0->v1 fix diffs (not copied here; reconstructable)
    diff -ru $H/store/handoff.<kind>.<id>/v0/content $H/store/handoff.<kind>.<id>/v1/content
  Changed-file counts v0->v1: kf-campaign 54, bench-tool 40, calibprof 23, gemm 100, worksets 23 (`diff -rq | wc -l`).

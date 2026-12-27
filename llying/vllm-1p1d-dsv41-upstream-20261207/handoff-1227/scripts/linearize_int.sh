#!/usr/bin/env bash
# linearize_int.sh SRC DST (12-25): branch DST = 22b45754a + one commit per first-parent step of SRC (scripts/build_int_branch.sh),
# each with SRC's tree at that step, so the image build can cherry-pick them one by one (the PRs' own commits conflict
# with this base). Ends with a check that DST's tree equals SRC's. Creates DST, never moves an existing branch.
set -eu
cd /shared_nfs/liyingli/vllm-pd-dpsk/src/up/vllm; SRC=$1 DST=$2 BASE=22b45754a
git show-ref -q --verify "refs/heads/$DST" && { echo "$DST exists"; exit 1; }
p=$(git rev-parse $BASE)
for c in $(git rev-list --first-parent --reverse $BASE..$SRC); do
  s=$(git log -1 --format=%s $c)
  case "$s" in
    *yw6*) m="[Core][Scheduler] Scheduling policies as Ordering classes and shortest-prefill-first (#73258, Yiranwu/vllm#6 at 2a79ec971d)";;
    *97b89d9408*) m="[ROCm][MoE] Quantize to MXFP4 before the naive DP all-gather (#71277 at 97b89d9408)";;
    *72385*) m="[ROCm][MoE] FP8 combine for the AG/RS backend (#72385 at 938ddf9691)";;
    *72389*) m="[ROCm][DSv4.1] a4w4 for the target model only (#72389 at 31cb515a80)";;
    *72394*) m="[ROCm][MoE] Split AG/RS overlap for prefill (#72394 at 2f49451bbe)";;
    *74895*) m="[ROCm][MoE] Overlap the decode combine with GEMM2 (#74895 at 7b5aab8276)";;
    *69230*) m="[Spec Decode] Profile the verify-step logits (#69230 at 2425179f8f)";;
    *72388*) m="[ROCm][MoE] MXFP4 dispatch window for DeepSeek-V4.1 (#72388 at 2580a7e8f8, on #71277's new head)";;
    *72384*) m="[ROCm] Optionally back UVA buffers with HIP VMM host memory (#72384 at 3a56908f7e)";;
    *63998*) m="[KVConnector][Mooncake] Send KV when the prefill ends on a stop token (#63998 at da67c5ceda, ported)";;
    *) m="$s (#72397)";;
  esac
  p=$(printf '%s\n\nTree of the experiment branch %s at %s.\n\nCo-authored-by: Claude <noreply@anthropic.com>\nSigned-off-by: liyingli <liyingli@amd.com>\n' "$m" "$SRC" "$(git rev-parse --short=10 $c)" | git commit-tree "$c^{tree}" -p "$p")
done
[ "$(git rev-parse $p^{tree})" = "$(git rev-parse $SRC^{tree})" ] || { echo "tree differs"; exit 1; }
git branch "$DST" "$p"; git log --format='%h %s' $BASE..$DST; echo "OK $DST $(git rev-parse --short=12 $DST) tree $(git rev-parse --short=12 $DST^{tree})"

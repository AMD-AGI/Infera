#!/usr/bin/env bash
# build_int_branch.sh (12-25): the recipe's PRs on the 12-25 nightly's vLLM commit, in worktree src/up/dev/int1225.
# #71277 at 97b89d9408, its last commit on the nightly's main (the head merges 19 later main commits, some in Rust,
# which the nightly's binaries do not have). The lookahead commits of #72397 come resolved from branch exp/int-1225.
set -eu
WT=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/int1225 W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up BASE=22b45754a BR=$1
cd $WT; [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "not clean"; exit 1; }
git checkout -q -b "$BR" $BASE
m() { git merge --no-ff --no-commit -q "$1" > /dev/null 2>&1 || true; }
done_() { [ -z "$(git diff --name-only --diff-filter=U)" ] || { echo "unresolved in $1: $(git diff --name-only --diff-filter=U)"; exit 1; }; git commit -q -s -m "$2"; echo "$(git log -1 --format='%h %s')"; }
for r in refs/pr/yw6 97b89d9408 refs/pr/72385 refs/pr/72389 refs/pr/72394 refs/pr/74895 refs/pr/69230; do m $r; done_ $r "exp: merge $r $(git rev-parse --short=10 $r)"; done
P=vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py T=tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py
m refs/pr/72388; python3 $W/scripts/resolve_conflict.py $P theirs; git checkout -q --ours -- $T
git show refs/pr/72388:$T > ${T%.py}_dsv4.py; git add $P $T ${T%.py}_dsv4.py
done_ 72388 "exp: merge #72388 (DeepSeek-V4.1 dispatch window on #71277's new head; its tests in a file of their own)"
U=tests/kernels/core/test_uva.py; m refs/pr/72384; python3 $W/scripts/resolve_conflict.py $U both; git add $U; done_ 72384 "exp: merge #72384 (both sides' tests kept)"
M=vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py; m refs/pr/63998
python3 - $M <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
new = '''        was_armed = self.far.finish(request)
        # The sampled token is discarded by the router, so a prefill that ends
        # on a stop token (FINISHED_STOPPED) still has KV the decoder needs.
        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
'''
s, n = re.subn(r"^<<<<<<< .*?^>>>>>>> [^\n]*\n", lambda m: new, s, flags=re.S | re.M)
assert n == 1 and "<<<<<<<" not in s, n
open(p, "w").write(s)
PY
git add $M; done_ 63998 "exp: merge #63998 (send KV when the prefill ends on a stop token), ported to the forward-anchored sends"
for c in 61b6accc32 81ef2a9c09 4a28de7a68 ea559a5afd; do git cherry-pick $c > /dev/null; git log -1 --format='%h %s'; done
echo "head $(git rev-parse --short=10 HEAD) tree $(git rev-parse --short=12 HEAD^{tree})"

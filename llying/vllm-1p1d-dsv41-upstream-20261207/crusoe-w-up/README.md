# w-up on crusoe (12-14)

Files of `/shared_nfs/liyingli/vllm-pd-dpsk/w-up` that differ from `w/` + crusoe-pack (see PLAN-1214-crusoe.zh-CN.md section 1):
`scripts/env.sh` (REPO = kit-up, IMAGE = the fixed image, BASE_IMAGE = its nightly), the network check, the image build job,
the login-node watcher, the UA queue entries (staged, not yet queued) and the outputs of the network check / build jobs.
All other w-up scripts are w/'s with `/shared_nfs/liyingli/vllm-pd-dpsk/w` replaced by `.../w-up`.

12-14 19:00 follow-up experiments (REVIEW-1214-PRs.zh-CN.md section 10.3): `scripts/pr_aba2.sh` (pr_aba.sh + workloads
prefill1 / dwave720), `ab/{dmo-recipe,prrope-p,diag72394,diag72394-recipe,aaa}-44d.spec`, `queue-E/E{1,2,3}` (the queue
entries), `overlay-diag-72394/split_ag_rs.py` (#72394's file plus diagnostic logs, mounted in place of the PR's).

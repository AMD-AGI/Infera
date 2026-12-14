# w-up on crusoe (12-14)

Files of `/shared_nfs/liyingli/vllm-pd-dpsk/w-up` that differ from `w/` + crusoe-pack (see PLAN-1214-crusoe.zh-CN.md section 1):
`scripts/env.sh` (REPO = kit-up, IMAGE = the fixed image, BASE_IMAGE = its nightly), the network check, the image build job,
the login-node watcher, the UA queue entries (staged, not yet queued) and the outputs of the network check / build jobs.
All other w-up scripts are w/'s with `/shared_nfs/liyingli/vllm-pd-dpsk/w` replaced by `.../w-up`.

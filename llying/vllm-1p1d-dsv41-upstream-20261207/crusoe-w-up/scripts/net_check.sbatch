#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-netcheck
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 00:15:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/netcheck-%j.out
# What can a crusoe compute node reach (12-14): the image build needs GitHub (api, raw, git fetch of vllm-project/vllm
# and llying-001/vllm), Docker Hub (nightly base, rust), PyPI / crates.io (pip / cargo inside the build); the PR A/B tests
# need the Hugging Face cache (module hfc). Read-only checks, nothing is pulled or written.
#   sbatch -A amd-hyperloom -q amd-burst-qos w-up/scripts/net_check.sbatch
echo "== $(date -u +%FT%TZ) $(hostname -s) job $SLURM_JOB_ID"
code() { curl -s -o /dev/null -m 20 -w '%{http_code} %{time_total}s' "$1" 2>&1 || echo "curl rc=$?"; }
for u in https://api.github.com/repos/vllm-project/vllm \
         https://raw.githubusercontent.com/vllm-project/vllm/899943466f2da961fc8b31da38a951547966b749/docker/Dockerfile.rocm \
         https://github.com/vllm-project/vllm.git/info/refs?service=git-upload-pack \
         https://registry-1.docker.io/v2/ https://auth.docker.io/token https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash \
         https://pypi.org/simple/pip/ https://index.crates.io/config.json https://static.rust-lang.org/ ; do
    echo "$(code "$u")  $u"
done
echo "-- git ls-remote (fork branches the build fetches)"
timeout 60 git ls-remote https://github.com/llying-001/vllm.git refs/heads/llying/exp-split-comm-prio 2>&1 | head -2
timeout 60 git ls-remote https://github.com/vllm-project/vllm.git refs/pull/72394/head 2>&1 | head -2
echo "-- docker"
docker version --format 'client {{.Client.Version}} server {{.Server.Version}}' 2>&1
timeout 120 docker manifest inspect vllm/vllm-openai-rocm:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4 > /dev/null 2>&1 && echo "manifest nightly-c0e35334: ok" || echo "manifest nightly-c0e35334: FAILED"
timeout 120 docker manifest inspect vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409 > /dev/null 2>&1 && echo "manifest nightly-5a571ad7: ok" || echo "manifest nightly-5a571ad7: FAILED"
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' 2>/dev/null | grep -E 'infera-vllm|vllm-openai-rocm' | head
echo "-- hfc"
source /etc/profile.d/lmod.sh 2>/dev/null || true
type module > /dev/null 2>&1 && { module load hfc 2>&1; echo "HF_HUB_CACHE=${HF_HUB_CACHE:-unset} hfc=$(command -v hfc)"; } || echo "no module command"
ls -d /mnt/hf_cache/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/* /mnt/hf_cache/datasets--openai--gsm8k/snapshots/* 2>&1
echo "== done"

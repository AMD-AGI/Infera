#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-diag
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 32
#SBATCH --mem 64G
#SBATCH -t 01:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/diag/dsv41-probe-%j.out
# The router's DeepSeek-V4.1 token ids for kvaware_check.sh's probe body (diag/dsv41_vllm_probe.rs in a clone of kit-ex).
set -uo pipefail
J=${SLURM_JOB_ID:-nojob}; CL=/tmp/lyl-diag-$J
rm -rf "$CL" && git clone -q --no-hardlinks /shared_nfs/liyingli/vllm-pd-dpsk/kit-ex "$CL" || exit 1
cp /shared_nfs/liyingli/vllm-pd-dpsk/w-up/diag/dsv41_vllm_probe.rs "$CL/rust/router/tests/"
R=/mnt/hf_cache/models--deepseek-ai--DeepSeek-V4.1-Flash; M=$R/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6
docker run --rm --network host -v "$CL:$CL" -v "$R:$R:ro" -w "$CL/rust" -e DSV41_TOKENIZER="$M" docker.io/library/rust:1-bookworm bash -c '
export CARGO_TARGET_DIR=/tmp/target
(command -v clang > /dev/null || (apt-get update -qq && apt-get install -y -qq libclang-dev > /dev/null))
export LIBCLANG_PATH="$(dirname "$(find /usr/lib -name "libclang.so*" | head -1)")"
cargo test --locked -p infera-router --test dsv41_vllm_probe -- --nocapture 2>&1 | grep -E "PROBE|error|panicked|test result" | head -20'
rm -rf "$CL"; echo "DIAG DONE"

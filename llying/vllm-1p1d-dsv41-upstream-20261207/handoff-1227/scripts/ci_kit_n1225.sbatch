#!/usr/bin/env bash
#SBATCH -J lyl-nogpu-ci-n1225
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 32
#SBATCH --mem 128G
#SBATCH -t 00:55:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/ci-n1225-%j.out
# Infera CI's checks (.github/workflows/ci.yml: lint, unit, rust) on the kit-n1225 branch head (12-25), in containers on a
# compute node, on a local clone of the branch:
#   fix    python:3.10: ruff format (the pre-commit pin, v0.13.0); its changes -> logs/ci-n1225-<job>.fix.patch (git apply)
#   lint   python:3.10: pre-commit run --all-files with CI=1 as on the runner (check-author-email skips itself there);
#          cargo-fmt and gofmt are skipped here (the runner has Rust and Go; cargo fmt runs in the rust step, and the
#          branch changes no Go file)
#   unit   python:3.10: pip install -e ".[dev,gaie,projection]"; pytest -m "not slow and not integration"
#   rust   rust:1-bookworm (root, build outputs inside the container): cargo fmt --check, clippy -D warnings, test
# lint / unit / rust run on the clone after the fix step. One "CI <step> rc=<n>" line per step, then "CI DONE".
#   sbatch -A amd-agentx -q amd-burst-qos w-up/scripts/ci_kit_ex.sbatch
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
SRC=/shared_nfs/liyingli/vllm-pd-dpsk/kit-n1225
J=${SLURM_JOB_ID:-nojob}
L=$W/logs/ci-n1225-$J
ts() { date -u +%FT%TZ; }
pull_image() {
    docker image inspect "$1" > /dev/null 2>&1 && return 0
    timeout 1800 docker pull -q "$1" && return 0
    local d; d="$(mktemp -d)"; DOCKER_CONFIG="$d" timeout 1800 docker pull -q "$1"; local rc=$?; rm -rf "$d"; return $rc
}
CL=/tmp/lyl-ci-n1225-$J
rm -rf "$CL"
git clone -q --no-hardlinks "$SRC" "$CL" || { echo "CI clone FAILED"; exit 1; }
echo "== $(ts) $(hostname -s) job $J: $(git -C "$CL" log --oneline -1)"
for im in python:3.10 docker.io/library/rust:1-bookworm; do pull_image "$im" || { echo "CI cannot pull $im"; exit 1; }; done
ME="$(id -u):$(id -g)"
run() {  # run <step> <image> <user> <command>
    local step=$1 im=$2 user=$3; shift 3
    docker run --rm --network host -u "$user" -e HOME=/tmp/home -v "$CL:$CL" -w "$CL" "$im" \
        bash -c "mkdir -p /tmp/home && git config --global --add safe.directory '*' && $*" > "$L.$step.log" 2>&1
    local rc=$?
    echo "CI $step rc=$rc ($(tail -1 "$L.$step.log" | cut -c1-200))"
}
run fix python:3.10 "$ME" "pip install -q --user ruff==0.13.0 && ~/.local/bin/ruff format . && git diff --stat"
git -C "$CL" diff > "$L.fix.patch"
echo "CI fix patch: $(git -C "$CL" diff --stat | tail -1)"
run lint python:3.10 "$ME" "pip install -q --user pre-commit && CI=1 SKIP=cargo-fmt,gofmt ~/.local/bin/pre-commit run --all-files --show-diff-on-failure"
run unit python:3.10 "$ME" "python -m venv /tmp/home/v && . /tmp/home/v/bin/activate && pip install -q -e '.[dev,gaie,projection]' && pytest -m 'not slow and not integration' -q"
RUST_CMD='export CARGO_TARGET_DIR=/tmp/target
rustup component add rustfmt clippy > /dev/null 2>&1
(command -v clang > /dev/null || (apt-get update -qq && apt-get install -y -qq libclang-dev > /dev/null))
export LIBCLANG_PATH="$(dirname "$(find /usr/lib -name "libclang.so*" | head -1)")"
cd rust && cargo fmt --all -- --check && cargo clippy --locked --all-targets -- -D warnings && cargo test --locked'
run rust docker.io/library/rust:1-bookworm 0:0 "$RUST_CMD"
rm -rf "$CL"
echo "CI DONE"

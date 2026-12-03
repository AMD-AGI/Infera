#!/bin/bash
# CPU-only rebuild of the Mooncake #5584 tests into builds-r2 (no engine image), plus a clang-format 20.1.8 check of the
# PR's changed C++ files (diff written to builds-r2/clang-format.diff; the source is not modified).
#SBATCH -J lyl-mc5584-build
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH -c 64
#SBATCH --mem 128G
#SBATCH -t 03:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/upstream-prs/mooncake-5584-test/logs/build2-%j.out
T=/shared_nfs/liyingli/upstream-prs/mooncake-5584-test
B=$T/builds-r2
srun -D /tmp bash -c "
bash $T/build_all.sh $B
for t in v0.5.22-rocm720-mi35x-20261018 v1.0.0-rocm10-mi35x-20261203; do cp $T/builds/\$t/run-image.txt $B/\$t/ 2>/dev/null; done
files=\$(cd $B/src/pr && git -C /shared_nfs/liyingli/upstream-prs/mooncake-5584 diff --name-only d392d197 -- '*.cpp' '*.h' | tr '\n' ' ')
docker run --rm --entrypoint bash -v $B/src/pr:/src:ro -v $B:/out lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018 -c \"
pip install -q clang-format==20.1.8 > /dev/null 2>&1; cd /src; for f in \$files; do [ -f \\\$f ] && clang-format --style=file \\\$f | diff -u \\\$f - | sed 's|^--- |--- a/|; s|^+++ - |+++ b/'\\\$f'|'; done > /out/clang-format.diff; clang-format --version > /out/clang-format.version\"
echo \"clang-format diff lines: \$(wc -l < $B/clang-format.diff)\" >> $B/summary.txt
exit 0"

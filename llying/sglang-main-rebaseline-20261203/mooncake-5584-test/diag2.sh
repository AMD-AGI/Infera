#!/usr/bin/env bash
B=${1:?} OUT=${2:?}
img=$(cat "$B/rocm10-image.txt"); tag=${img##*:}; P=$B/$tag/build-tests
docker run --rm --entrypoint bash -v "$B:$B:ro" "$img" -c "
for c in 'import mooncake.engine' 'import torch; import mooncake.engine' 'import torch; import mooncake.engine; from mooncake.allocator import HipGemAllocator; print(HipGemAllocator)'; do
  echo \"== stock: \$c\"; python3 -c \"\$c\" 2>&1 | tail -2; echo rc=\$?
done
mc=\$(python3 -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))')
cp -f $P/pkg/* $P/lib*.so \$mc/
for c in 'import mooncake.engine' 'import torch; import mooncake.engine' 'import torch; import mooncake.engine; from mooncake.allocator import HipGemAllocator; print(HipGemAllocator)'; do
  echo \"== ours: \$c\"; python3 -c \"\$c\" 2>&1 | tail -2; echo rc=\$?
done
" > "$OUT" 2>&1

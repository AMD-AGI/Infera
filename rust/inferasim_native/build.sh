#!/usr/bin/env bash
# Build the InferaSim native extension and drop it into the Python package.
#
#   rust/inferasim_native/build.sh [python]
#
# `python` is the interpreter the extension is built for (default: python3 on
# PATH). Nothing is installed into that environment: the only output is
#   infera/projection/native/_inferasim_native<EXT_SUFFIX>
# which is git-ignored. Remove that file (or set INFERASIM_NATIVE=0) to go back
# to pure Python.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
py="${1:-python3}"
py="$(command -v "$py")"
# Absolute, because cargo runs it from the crate directory (not resolved through
# symlinks: a virtualenv's python must stay the virtualenv's).
py="$(cd "$(dirname "$py")" && pwd)/$(basename "$py")"

if ! command -v cargo >/dev/null 2>&1; then
    if [ -x "$HOME/.cargo/bin/cargo" ]; then
        export PATH="$HOME/.cargo/bin:$PATH"
    else
        echo "cargo not found; install a Rust toolchain (https://rustup.rs)" >&2
        exit 1
    fi
fi

suffix="$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
dest="$repo/infera/projection/native/_inferasim_native$suffix"

(cd "$here" && PYO3_PYTHON="$py" cargo build --release --locked)

# Write-then-rename so a running process never maps a half-written library.
tmp="$dest.tmp.$$"
cp "$here/target/release/lib_inferasim_native.so" "$tmp"
mv -f "$tmp" "$dest"
echo "built $dest"

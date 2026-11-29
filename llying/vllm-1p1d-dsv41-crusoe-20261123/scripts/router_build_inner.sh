#!/usr/bin/env bash
# Runs inside rust:1-bookworm as root: libclang for bindgen, then as the host user: cargo fmt, clippy -D warnings,
# tests, release build; the binary goes to /out/infera-router.
set -euo pipefail
apt-get update -qq && apt-get install -y -qq --no-install-recommends libclang-dev protobuf-compiler > /dev/null
for i in 1 2 3; do timeout 300 rustup component add clippy rustfmt && break; ((i < 3)) || exit 1; sleep 10; done
LIBCLANG_PATH="$(dirname "$(find /usr/lib -name 'libclang.so*' | head -1)")"
export LIBCLANG_PATH HOME=/tmp CARGO_HOME=/tmp/ch CARGO_TARGET_DIR=/tmp/target
mkdir -p /tmp/ch /tmp/target && chown "$HOST_UID:$HOST_GID" /tmp/ch /tmp/target /out
exec setpriv --reuid="$HOST_UID" --regid="$HOST_GID" --clear-groups bash -c '
    set -e
    cd /work/rust && cargo --version
    cargo fmt --all
    cargo clippy --locked -p infera-router --all-targets -- -D warnings
    set -o pipefail; cargo test --locked -p infera-router -- session_ host_tier medium 2>&1 | grep -E "^test |test result|panicked|FAILED"
    cargo test --locked -p infera-router 2>&1 | grep -E "test result|FAILED|panicked"
    cargo build --locked --release -p infera-router
    cp /tmp/target/release/infera-router /out/infera-router && ls -la /out/infera-router'

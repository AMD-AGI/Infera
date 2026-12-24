#!/usr/bin/env bash
# Handle the image, output, and source snapshot shared by the Tool 3 launchers.

tool3_image_id() {
    local reference=$1 image_id
    image_id=$(docker image inspect --format '{{.Id}}' "$reference") || return 1
    if [[ ! "$image_id" =~ ^sha256:[[:xdigit:]]{64}$ ]]; then
        printf 'Could not resolve the immutable image ID for %s\n' "$reference" >&2
        return 1
    fi
    printf '%s\n' "$image_id"
}

tool3_output_root() {
    realpath -m -- "${OUTPUT_ROOT:-${WS:-$PWD}/iterations}"
}

check_tool3_output_mount() {
    local container=$1 output=$2 mounts source target writable
    local best_source= best_target= best_writable=

    mounts=$(docker inspect -f '{{range .Mounts}}{{printf "%s\t%s\t%t\n" .Source .Destination .RW}}{{end}}' "$container") ||
        return 1
    while IFS=$'\t' read -r source target writable; do
        [[ -n "$target" ]] || continue
        [[ "$output" == "$target" || "$output" == "${target%/}/"* ]] || continue
        if (( ${#target} > ${#best_target} )); then
            best_source=$source
            best_target=$target
            best_writable=$writable
        fi
    done <<< "$mounts"

    if [[ "$best_writable" != true || "$best_source" != "$best_target" ]]; then
        printf 'Output path %s lacks a writable same-path bind in %s. Start the container with the same WS or OUTPUT_ROOT.\n' \
            "$output" "$container" >&2
        return 1
    fi
}

reserve_tool3_iteration() {
    # Some mkdir implementations report success after losing the creation race.
    python3 -I - "$1" <<'PYTHON'
import os
import sys

output = sys.argv[1]
try:
    os.makedirs(os.path.dirname(output), exist_ok=True)
    os.mkdir(output)
except OSError as exc:
    sys.exit(f"Could not reserve a new iteration directory: {exc}")
PYTHON
}

tool3_source_checkout() {
    local bench=$1 checkout root
    [[ -n "${TOOL3_SOURCE_CHECKOUT:-}" ]] || return 0
    checkout=$(cd -- "$TOOL3_SOURCE_CHECKOUT" && pwd -P) || return 1
    root=$(git -C "$checkout" rev-parse --show-toplevel) || return 1
    if [[ "$root" != "$checkout" || "$bench" != "$checkout/"* ]] ||
        ! git --literal-pathspecs -C "$checkout" ls-files --error-unmatch -- \
            "${bench#"$checkout"/}/profile_decode.py" >/dev/null; then
        printf 'TOOL3_SOURCE_CHECKOUT must be a checkout root that tracks the selected benchmark driver.\n' >&2
        return 1
    fi
    printf '%s\n' "$checkout"
}

snapshot_tool3_source() {
    local output=$1 bench=$2 checkout=$3
    if [[ -n "$checkout" ]]; then
        printf '%s\n' 'mode=tracked-checkout' > "$output/source_provenance.txt"
        git -C "$checkout" rev-parse HEAD > "$output/git_head.txt"
        git --literal-pathspecs -C "$checkout" diff --binary --no-ext-diff --no-textconv HEAD -- \
            "${bench#"$checkout"/}/" > "$output/code.diff"
    elif [[ "$bench" == "$TOOL_ROOT/bench" ]]; then
        printf '%s\n' 'mode=package-snapshot' 'historical_packup_base=bce29162' > "$output/source_provenance.txt"
    else
        printf '%s\n' 'mode=local-snapshot' > "$output/source_provenance.txt"
    fi
    cp -aL -- "$bench" "$output/bench_snapshot"
    (cd -- "$output" && sha256sum bench_snapshot/*.py > code_hashes.sha256)
}

#!/usr/bin/env bash
# GATE - establish which DSA decode kernel ACTUALLY executed in a bench run.
# (Copied from the 2026-09-15 round, desensitized; logic unchanged. Line numbers refer to the
#  dsa_backend.py of the round-1 image: team GLM-5.2 SGLang fork + PR #51 + PR #50.)
#
# Usage:  bash assert_decode_backend.sh <run-dir-with-runtime.log> <expected-decode-backend>
#
# THREE STATES, not two. "I could not find evidence that X ran" is a different answer from
# "I proved X ran", and neither is "I proved X did not run". Conflating the first two is how an
# earlier 27-hour loss (recorded in a comment at dsa_backend.py:257) happened.
#
#   exit 0  PROVEN        positive log evidence that the expected kernel executed
#   exit 3  PROVEN OTHER  positive evidence that a DIFFERENT kernel executed
#   exit 4  NOT REQUESTED the backend flag never took effect (log says something else was asked for)
#   exit 5  NO EVIDENCE   the log cannot answer the question either way - a human must decide
#   exit 2  usage / no log
#
# Why the positive test is what it is (read from the built image):
#   dsa_backend.py has exactly three kernel-choice log sites:
#     _log_prefill_kernel_once("triton", ...), _log_prefill_kernel_once("tilelang", reason="triton_shape_gate"),
#     _log_decode_kernel_once("triton", seq=..., heads=...)
#   All three sit INSIDE the `dsa_impl == "triton"` branch (added by PR #50). So:
#   * `DSA sparse-MLA decode using triton (...)` is emitted immediately before the kernel call:
#     genuine proof. It fires once per process -> one line per TP rank.
#   * There is NO tilelang decode log line. A plain tilelang/flydsl selection logs nothing about the
#     decode kernel. Absence of the triton line is NOT positive evidence of TileLang.
#   * `Loading tilelang libs from ...` is printed by every rank at startup whatever backend is used:
#     an earlier version of this script treated it as proof (false positive). Not used.
#   * `FlyDSL sparse MLA decode declined: ...` proves FlyDSL did NOT run; flydsl is a
#     try-then-fall-back selector routed into the tilelang branch, so "TileLang ran" is an inference
#     from the code path, reported as such.
#   * A backend with no log line at all (e.g. aiter in PR #54) always returns NO EVIDENCE here; gate it
#     with the kernel-histogram count instead (main_kernel 0 vs baseline count).
set -uo pipefail

ITER=${1:?usage: assert_decode_backend.sh <run-dir> <expected-decode-backend>}
EXPECT=${2:?usage: assert_decode_backend.sh <run-dir> <expected-decode-backend>}

LOG="$ITER/runtime.log"
[[ -f "$LOG" ]] || LOG="$ITER/runtime.log.gz"
[[ -f "$LOG" ]] || { printf 'No runtime.log or runtime.log.gz in %s\n' "$ITER" >&2; exit 2; }

# Multi-megabyte single-line tqdm bars: \r -> \n makes the log greppable; stream, never `tail`.
read_log() { if [[ "$LOG" == *.gz ]]; then zcat "$LOG"; else cat "$LOG"; fi | tr '\r' '\n'; }
# grep -c through a pipe can report 141 under pipefail when the producer gets SIGPIPE.
count() { local n; n=$(read_log | grep -ac "$1" || true); printf '%s' "${n:-0}"; }

printf '=== gate: %s\n=== expected decode backend: %s\n' "$ITER" "$EXPECT"

RANKS=$(read_log | grep -aoE '\[TP[0-9]+|TP[0-9]+\]' | grep -oE '[0-9]+' | sort -un | wc -l)
printf 'TP ranks seen in log: %s\n' "$RANKS"

# 1. what was REQUESTED
REQ_LINE=$(read_log | grep -am1 'Set DSA backends for' || true)
if [[ -z "$REQ_LINE" ]]; then
    printf 'NO EVIDENCE(5): no "Set DSA backends for" line in the log.\n' >&2
    exit 5
fi
printf 'requested: %s\n' "${REQ_LINE#*] }"
REQ_DECODE=$(printf '%s' "$REQ_LINE" | sed -n 's/.*decode=\([a-z0-9_]*\).*/\1/p')
if [[ "$REQ_DECODE" != "$EXPECT" ]]; then
    printf 'NOT REQUESTED(4): log says decode=%s, expected %s. The flag never took effect.\n' \
        "$REQ_DECODE" "$EXPECT" >&2
    exit 4
fi

# 2. positive evidence, per kernel
TRITON_DECODE=$(count 'DSA sparse-MLA decode using triton')
FLYDSL_DECLINE=$(count 'FlyDSL sparse MLA decode declined')
SHAPE_GATE=$(count 'reason=triton_shape_gate')

printf 'positive "decode using triton" lines: %s (expect %s, one per rank)\n' "$TRITON_DECODE" "$RANKS"
printf 'FlyDSL decode declines: %s\n' "$FLYDSL_DECLINE"

# 3. the extend/prefill shape gate - recorded, never judged (it is about extend, not decode)
if (( SHAPE_GATE > 0 )); then
    printf '\n-- extend/prefill fell back to TileLang on the triton shape gate (recorded) --\n'
    read_log | grep -a 'reason=triton_shape_gate' | sed 's/^.*DSA/DSA/' | sort -u | head -6
fi
if read_log | grep -aq 'DSA sparse-MLA prefill using triton'; then
    printf '\n-- prefill DID use triton on at least one token bucket --\n'
    read_log | grep -a 'DSA sparse-MLA prefill using triton' | sed 's/^.*DSA/DSA/' | sort -u | head -6
fi
printf '\n'

# 4. verdict
case "$EXPECT" in
triton)
    if (( TRITON_DECODE > 0 )); then
        if (( TRITON_DECODE != RANKS )); then
            printf 'NO EVIDENCE(5): %s ranks but only %s logged the triton decode kernel.\n' \
                "$RANKS" "$TRITON_DECODE" >&2
            printf '  Partial adoption - some ranks took another path. Do not profile this.\n' >&2
            exit 5
        fi
        printf 'PROVEN(0): the triton decode kernel executed on all %s ranks.\n' "$RANKS"
        read_log | grep -a 'DSA sparse-MLA decode using triton' | sed 's/^.*DSA/DSA/' | sort -u
        exit 0
    fi
    printf 'PROVEN OTHER(3): triton was requested but NOT ONE rank logged the triton decode kernel.\n' >&2
    printf '  The decode log line sits immediately before the call, so the triton decode path never ran.\n' >&2
    read_log | grep -aiE 'declined|reason=|DSA sparse-MLA|Set DSA backends' | sed 's/^.*\] //' \
        | sort -u | head -30 >&2
    exit 3
    ;;
flydsl|tilelang)
    printf 'NO EVIDENCE(5): "%s" has no positive kernel log - a decode kernel line exists\n' "$EXPECT"
    printf '  ONLY on the triton path. Absence proves nothing by itself.\n'
    if (( TRITON_DECODE > 0 )); then
        printf 'PROVEN OTHER(3): and the triton decode line IS present - this run was not %s.\n' "$EXPECT" >&2
        exit 3
    fi
    if (( FLYDSL_DECLINE > 0 )); then
        printf '  What IS proven: FlyDSL did not run - %s decline lines across %s ranks:\n' \
            "$FLYDSL_DECLINE" "$RANKS"
        read_log | grep -ao 'FlyDSL sparse MLA decode declined.*' | sed 's/[[:space:]]*$//' \
            | sort | uniq -c
        printf '  Inference (from the dispatch code, NOT from the log): tilelang ran instead.\n'
    fi
    exit 5
    ;;
*)
    printf 'NO EVIDENCE(5): no verified positive marker for backend "%s".\n' "$EXPECT" >&2
    read_log | grep -aiE 'declined|reason=|DSA sparse-MLA|Set DSA backends' | sed 's/^.*\] //' \
        | sort -u | head -30 >&2
    exit 5
    ;;
esac

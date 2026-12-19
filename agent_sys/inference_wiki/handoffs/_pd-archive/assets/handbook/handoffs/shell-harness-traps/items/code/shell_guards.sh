#!/usr/bin/env bash
# shell_guards.sh - small, tested helpers that avoid the shell traps recorded in this handoff.
# Source it from a harness:  source "${KIT_DIR}/shell_guards.sh"
# Every helper was exercised by items/code/selftest.sh (bash 5.1); none deletes anything.

# --- 1. Assign a JSON (or any brace-bearing) default without ${VAR:=...} -------------------------
# ${VAR:={"0":"a"}} ends the expansion at the first '}' and drops the last character (and, unquoted,
# the double quotes). Use an explicit test instead.
set_default_json() {            # usage: set_default_json VAR '<json>'
  local __name=$1 __val=$2
  if [[ -z "${!__name:-}" ]]; then printf -v "$__name" '%s' "$__val"; fi
}

# --- 2. Count matches without the 'grep -c ... || echo 0' double-zero ---------------------------
# grep -c prints 0 AND exits 1 on no match; '|| echo 0' then yields "0\n0".
count_matches() {               # usage: n=$(count_matches PATTERN FILE)
  local n
  n=$(grep -c -- "$1" "$2" 2>/dev/null; true)
  printf '%s\n' "${n:-0}" | tail -1
}

# --- 3. Word-bounded error grep: 'fault' must not match 'default', 'error' not 'errors=0' -------
grep_fatal() {                  # usage: grep_fatal FILE   (prints matching lines)
  grep -E -w -- 'Traceback|CRITICAL|Segmentation fault|Memory access fault|HSA_STATUS_ERROR[A-Z_]*' "$1" \
    | grep -v -E 'health_generate|errors=0' || true
}

# --- 4. Kill by PID resolved from an exact container/process identity, never pkill -f ----------
# pkill -f PATTERN also matches any ancestor shell whose command line contains PATTERN
# (ssh host "bash -c '... PATTERN ...; docker stop X'" killed itself before docker stop ran).
pids_of_cmd() {                 # usage: pids_of_cmd PATTERN  -> PIDs, excluding this shell, its ancestors
  local pat=$1 p pp me=${BASHPID:-$$} chain a  #    and its own transient subshells
  chain=" $me "; a=$me
  while [[ $a -gt 1 ]]; do
    a=$(awk '{print $4}' "/proc/$a/stat" 2>/dev/null) || break
    [[ -n $a ]] || break
    chain+="$a "
  done
  for p in $(pgrep -f -- "$pat"); do
    pp=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)
    [[ $chain == *" $p "* || $pp == "$me" ]] || printf '%s\n' "$p"
  done
}

# --- 5. Run a long driver from an immutable copy (bash reads scripts incrementally) -----------
# Editing, mv-replacing or git-rebasing a running script breaks it (syntax error / Stale file handle).
run_from_copy() {               # usage: run_from_copy SCRIPT SCRATCH_DIR [args...]
  local src=$1 dir=$2; shift 2
  local copy="$dir/$(basename "$src").$(date -u +%Y%m%dT%H%M%SZ).$$"
  mkdir -p "$dir" && cp -- "$src" "$copy" && chmod +x "$copy" || return 1
  setsid nohup bash "$copy" "$@" < /dev/null > "$copy.log" 2>&1 &
  printf '%s\n' "$copy"
}

# --- 6. Read a TSV whose last row may lack a trailing newline ---------------------------------
read_tsv() {                    # usage: read_tsv FILE  -> prints "col1<TAB>col2" rows, last row kept
  local a b
  while IFS=$'\t' read -r a b || [[ -n $a ]]; do
    printf '%s\t%s\n' "$a" "$b"
  done < "$1"
}

# --- 7. Pipefail-safe "does this artifact contain X" check ------------------------------------
# 'set -o pipefail; producer | grep -q X' returns 141 when grep exits early and the producer gets SIGPIPE.
contains_text() {               # usage: contains_text PATTERN COMMAND [ARGS...]
  local pat=$1; shift
  grep -q -- "$pat" <("$@")
}

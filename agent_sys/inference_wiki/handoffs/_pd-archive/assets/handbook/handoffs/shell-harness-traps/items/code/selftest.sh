#!/usr/bin/env bash
# selftest.sh - reproduces each trap and checks the matching helper in shell_guards.sh.
# Run: bash selftest.sh   (needs bash >= 4.3, procps pgrep; creates files only under ${TMPDIR:-/tmp}/shell_guards_selftest.$$)
set -u
here=$(cd "$(dirname "$0")" && pwd)
source "$here/shell_guards.sh"
T="${TMPDIR:-/tmp}/shell_guards_selftest.$$"; mkdir -p "$T"
ok=0; bad=0
check() { if [[ "$2" == "$3" ]]; then echo "PASS $1"; ok=$((ok+1)); else echo "FAIL $1: got [$2] want [$3]"; bad=$((bad+1)); fi; }

# 1. brace truncation
unset R; : ${R:={\"0\":\"ionic_2\",\"1\":\"ionic_3\"}}
check "trap: \${R:={json}} drops the last brace" "$R" '{"0":"ionic_2","1":"ionic_3"'
unset R; set_default_json R '{"0":"ionic_2","1":"ionic_3"}'
check "fix: set_default_json" "$R" '{"0":"ionic_2","1":"ionic_3"}'

# 2. :- vs -
X=""
check "trap: \${X:-3.61} restores default on empty" "${X:-3.61}" "3.61"
check "single dash keeps empty" "${X-3.61}" ""

# 3. grep -c fallback
printf 'hello\n' > "$T/log"
v=$(grep -c zz "$T/log" || echo 0)
check "trap: grep -c || echo 0" "$v" $'0\n0'
check "fix: count_matches" "$(count_matches zz "$T/log")" "0"

# 4. 'fault' inside 'default'
printf 'policy=default\nerrors=0\nMemory access fault by GPU node-2\n' > "$T/log2"
check "trap: grep -c fault" "$(grep -c fault "$T/log2")" "2"
check "fix: grep_fatal" "$(grep_fatal "$T/log2" | wc -l | tr -d ' ')" "1"

# 5. TSV without trailing newline
printf 'a\tb\nc\td' > "$T/m.tsv"
n=0; while IFS=$'\t' read -r x y; do n=$((n+1)); done < "$T/m.tsv"
check "trap: while read drops last row" "$n" "1"
check "fix: read_tsv" "$(read_tsv "$T/m.tsv" | wc -l | tr -d ' ')" "2"

# 6. pipefail + early-exit consumer
rc=$(bash -c 'set -o pipefail; seq 1 200000 | grep -q 1; echo $?')
check "trap: pipefail SIGPIPE" "$rc" "141"
rc=$(bash -c "source '$here/shell_guards.sh'; set -o pipefail; contains_text 1 seq 1 200000; echo \$?")
check "fix: contains_text" "$rc" "0"

# 7. pgrep -f self-match
pat="selftest_marker_$$"
self=$(bash -c "pgrep -f $pat | wc -l")
[[ $self -ge 1 ]] && check "trap: pgrep -f matches own bash -c" "yes" "yes" || check "trap: pgrep -f matches own bash -c" "no" "yes"
check "fix: pids_of_cmd excludes own chain" "$(bash -c "source '$here/shell_guards.sh'; pids_of_cmd $pat | wc -l")" "0"

echo "selftest: $ok pass, $bad fail (scratch $T)"
[[ $bad -eq 0 ]]

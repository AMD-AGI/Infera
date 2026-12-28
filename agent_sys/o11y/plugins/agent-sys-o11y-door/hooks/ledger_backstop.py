"""PostToolUse backstop for the o11y run ledger (Write|Edit|Bash), started by hooks/backstop.sh for fleet members.

The ledger must be written only through the `ledger_append` MCP tool (or `bin/py -m o11y_door ledger append`).
This hook checks the ledger file itself, not the command line, so indirect writers (python scripts, sed -i,
echo >>) are caught too. Changed file: validate the new lines and detect edits of earlier lines; on a problem
exit 2 so Claude reads the hint (stderr) next to the tool result. A valid appended record is accepted.

A matching session grant or an authorized child is required even with an explicit fleet directory.
"""

import os
import sys

from o11y_door import membership
from o11y_protocol import fleet

HINT = (
    "Use the ledger_append tool (or `bin/py -m o11y_door ledger append '<json>'`) to record ledger facts; "
    "to correct a record, append a new record with the same identity (run_id, op_id, ...) instead of editing."
)


def read_cursor(path: str) -> list[str]:
    """`ino size mtime_ns offset prefix_sha1` written after the last check (private to the backstop)."""
    try:
        with open(path) as f:
            return f.read().split()
    except OSError:
        return []


def main() -> int:
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID")
    pid = os.environ.get("CLAUDE_PID", "")
    if not sid or not pid.isdecimal() or fleet.disabled():
        return 0
    payload = sys.stdin.read()
    base = str(fleet.fleet_dir(session_id=sid))
    ledger = os.path.join(base, "ledger", "runs.jsonl")
    try:
        st = os.stat(ledger)
    except FileNotFoundError:
        return 0
    cursor_path = os.path.join(base, "state", "backstop", "cursor")
    cursor = read_cursor(cursor_path)
    if cursor[:3] == [str(st.st_ino), str(st.st_size), str(st.st_mtime_ns)]:
        return 0
    # Import the registry and schema validators only when there is a change to check.
    if not membership.allowed(sid, int(pid)):
        return 0

    import hashlib
    import json
    from pathlib import Path

    from o11y_door import api
    from o11y_protocol import store

    try:
        hook = json.loads(payload or "{}")
    except ValueError:
        hook = {}
    with open(ledger, "rb") as f:
        data = f.read()
    known = int(cursor[3]) if len(cursor) == 5 and cursor[0] == str(st.st_ino) else 0
    known = known if len(data) >= known else 0
    rewritten = bool(known) and hashlib.sha1(data[:known]).hexdigest() != cursor[4]
    start = 0 if rewritten else known
    end = data.rfind(b"\n") + 1
    first = data[:start].count(b"\n") + 1
    problems = api.validate_lines(data[start:end], "runs.v1", first)
    if end < len(data):
        last = first + data[start:end].count(b"\n")
        problems.append(f"line {last}: incomplete last line (no trailing newline)")
    if rewritten:
        problems.insert(0, "earlier ledger lines were modified in place; the ledger is append-only")
    tool = hook.get("tool_name")
    target = (hook.get("tool_input") or {}).get("file_path") or ""
    if tool in ("Write", "Edit") and os.path.abspath(target) == os.path.abspath(ledger):
        problems.insert(0, f"{tool} was used on the ledger file directly")

    sha = hashlib.sha1(data[:end]).hexdigest()
    store.write_text(Path(cursor_path), f"{st.st_ino} {st.st_size} {st.st_mtime_ns} {end} {sha}\n")
    if not problems:
        return 0
    sys.stderr.write(f"o11y run ledger {ledger}:\n- " + "\n- ".join(problems[:20]) + f"\n{HINT}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())

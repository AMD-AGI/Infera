"""Count PR #271's added lines: IMPLEMENTATION vs TESTS.

TESTS: files under rust/router/tests/ or tests/, plus added lines of changed
src .rs files that sit inside a top-level `#[cfg(test)] mod ... { ... }` block
of the new file. IMPLEMENTATION: every other added line.

Usage: python count_271.py [--worktree] [--per-file]
  default compares origin/main...HEAD; --worktree compares the merge base with
  the working tree (uncommitted and untracked files included).
"""

import re
import subprocess
import sys

REPO = "/var/tmp/yihou/infera_enc_20261213/infera"


def git(*args):
    return subprocess.run(
        ["git", "-C", REPO, *args], check=True, capture_output=True, text=True
    ).stdout


def test_ranges(text):
    """1-based inclusive line ranges of top-level #[cfg(test)] mod blocks."""
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        if lines[i].strip() == "#[cfg(test)]":
            j = i + 1
            while j < len(lines) and lines[j].startswith("#["):
                j += 1
            if j < len(lines) and re.match(r"(pub(\(crate\))? )?mod \w+ \{$", lines[j]):
                k = j + 1
                while k < len(lines) and lines[k] != "}":
                    k += 1
                out.append((i + 1, k + 1))
                i = k
        i += 1
    return out


def main():
    worktree = "--worktree" in sys.argv
    base = git("merge-base", "origin/main", "HEAD").strip()
    if worktree:
        diff = git("diff", "-U0", "--no-color", base)
        # Untracked files count as wholly added.
        untracked = git("ls-files", "--others", "--exclude-standard").split()
    else:
        diff = git("diff", "-U0", "--no-color", f"{base}..HEAD")
        untracked = []
    added = {}  # path -> list of new-file line numbers
    path = None
    for line in diff.split("\n"):
        if line.startswith("+++ "):
            path = None if line == "+++ /dev/null" else line[6:]
            if path:
                added.setdefault(path, [])
        elif line.startswith("@@") and path:
            m = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line)
            start, count = int(m.group(1)), int(m.group(2) or 1)
            added[path].extend(range(start, start + count))
    for p in untracked:
        with open(f"{REPO}/{p}", encoding="utf-8", errors="replace") as f:
            added[p] = list(range(1, f.read().count("\n") + 1))
    impl = tests = 0
    rows = []
    for p, nums in sorted(added.items()):
        if not nums:
            continue
        if p.startswith("rust/router/tests/") or p.startswith("tests/"):
            t, i = len(nums), 0
        elif p.endswith(".rs"):
            if worktree:
                with open(f"{REPO}/{p}", encoding="utf-8") as f:
                    text = f.read()
            else:
                text = git("show", f"HEAD:{p}")
            ranges = test_ranges(text)
            t = sum(1 for n in nums if any(a <= n <= b for a, b in ranges))
            i = len(nums) - t
        else:
            t, i = 0, len(nums)
        impl += i
        tests += t
        rows.append((p, i, t))
    if "--per-file" in sys.argv:
        for p, i, t in rows:
            print(f"{i:6d} impl {t:6d} test  {p}")
    print(f"IMPLEMENTATION {impl}")
    print(f"TESTS {tests}")


if __name__ == "__main__":
    main()

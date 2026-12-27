"""resolve.py FILE MODE: ours | theirs | both, for every conflict block of FILE (both: ours, two blank lines, theirs)."""
import re, sys
path, mode = sys.argv[1:3]
s = open(path).read()
pat = re.compile(r"^<<<<<<< [^\n]*\n(.*?)^=======\n(.*?)^>>>>>>> [^\n]*\n", re.S | re.M)
pick = {"ours": lambda m: m[1], "theirs": lambda m: m[2], "both": lambda m: m[1].rstrip("\n") + "\n\n\n" + m[2]}[mode]
s, n = pat.subn(pick, s)
assert n and "<<<<<<<" not in s and ">>>>>>>" not in s, (path, n)
open(path, "w").write(s); print(path, mode, n, "block(s)")

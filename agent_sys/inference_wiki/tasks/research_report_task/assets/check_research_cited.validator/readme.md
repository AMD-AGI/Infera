# check_research_cited

Report carries >=3 file:line citations and >=50% of cited paths resolve under agent_sys_root

Hand-written; see check.py. Judges `research_report`.

## What it checks and why the bars are where they are

- `min_line_cites: 3` — at least 3 `<file>.<ext>:<line>` citations across `items/content` and
  `items/critic`. A floor that says "uncited", not a target: the seven real 2026-10-20 reports had 8-102.
- `min_resolve_ratio: 0.5` — of the distinct cited paths, at least half must resolve under
  `repo_root` (= `${agent_sys_root}`), exactly or as an abbreviated suffix (`AS/handoff/store.py`
  matches `.../handoff/store.py`; a 2-part cite must match its last 2 components). Measured on the
  real reports: 0.94-1.00 for the six agent_sys-topic reports, 0.60 for the out-of-scope Claude Code
  report (cites under ~/.claude), 0.00 for a fabricated report. `scratch/`, `.git`, `runs/`,
  venvs and caches are not indexed.
- Weak, by `validator/docs/spec.md`'s definition: a resolving path does not prove the cited line says
  what the claim says. It catches invented and unopenable citations only. The critic step in the
  task readme is what checks content.
- Skipped (note, not failure) when `repo_root` is not a directory on the validating machine.

## Controls (2026-10-20)

positive (real handoff.md report) PASS; fabricated citations FAIL (0/40 resolve);
skeleton and empty dirs are refused by the seal before validators run.

# research_topic — one cited, first-hand research report on an agent_sys topic

## What you are given

- `$TOPIC` — the subsystem or question to research (one line from the user).
- `$AGENT_SYS_ROOT` — the agent_sys directory of an infera checkout. **Read-only.** Start with
  `$AGENT_SYS_ROOT/docs/` (spec.md, design.md, interfaces.md), `README.md`, and the component's
  own `README.md` / `docs/spec.md`; then the code. Code wins over docs when they disagree.
- `$SCRATCH_DIR` — the only place you or any reader may write throwaway files.
- No input handoff. Your one output is `$AGENT_SYS_OUTPUT_RESEARCH_REPORT`.

## Success, stated so it can fail

The report answers the questions you fixed in step 1, each load-bearing claim carries a
`path/to/file.ext:<line>` citation (repo-relative to `$AGENT_SYS_ROOT`, or absolute) that a reader
can open, every claim is labelled **[R]** read / **[X]** ran / **[I]** inference, and the critic's
verdicts (verified / refuted / open) are applied: a refuted claim is corrected, not left standing.
Bar proposed from the 2026-10-20 run (the user stated no number): 7 reports of 93-403 lines, each
with 8-102 `file:line` citations, 94-100% of cited paths resolving under the repo.

## STEPS

0. Preflight — `test -d "$AGENT_SYS_ROOT/handoff" && git -C "$AGENT_SYS_ROOT" rev-parse HEAD`;
   `mkdir -p "$SCRATCH_DIR"`. Record the commit: citations are only meaningful against it.
   **Accept when:** both succeed and you have the commit hash.
1. Split the topic into 3-6 **non-overlapping reader areas**. For each, name the files/dirs to read
   and the concrete questions to answer ("full schema, every key, required/optional",
   "exact env var names a step sees", "can it run standalone — give the command"). The 2026-10-20
   split for "agent_sys for skill authors" was: task-format, handoff, validator-closure,
   packages-e2e, runtime, claude-code. **Accept when:** every question in `$TOPIC` falls in exactly
   one area.
2. Run the readers **in parallel** — a Workflow (`parallel(READERS.map(r => () => agent(r.prompt, …)))`)
   when ultracode is on, else parallel Agent calls. Every reader prompt starts with one shared CTX:
   the topic, "READ-ONLY research. Do not modify any file. Never delete anything. Write scratch only
   under $SCRATCH_DIR. Report facts with file:line citations; separate what you read (first-hand)
   from inference." **Accept when:** every area returned a report with citations.
   The 2026-10-20 script (readers + critic, verbatim, its CTX and areas specific to that topic):
   `$AGENT_SYS_TASK_PACKAGE/assets/research_topic.task/research_workflow.example.js` — adapt ROOT,
   CTX and READERS; keep the shape `parallel(readers) -> critic -> return {reports, critic}`.
3. Run **one critic** over all reader reports: identify contradictions and gaps, verify the 5 most
   load-bearing claims itself by reading the cited lines (and running a throwaway package under
   `$SCRATCH_DIR` when a claim is about runtime behaviour), answer the gaps it can, list what stays
   open. Output: (1) verified/refuted claims, (2) gap answers with citations, (3) open questions.
   **Accept when:** each of the 5 claims has VERIFIED / REFUTED / PARTLY with a citation.
4. Merge into one report: a **Key facts** list first (the 5-10 facts a designer relies on), then one
   section per area, with the critic's corrections applied in place, then **Open questions**.
   **Accept when:** no claim the critic refuted survives uncorrected.
5. Write the handoff (below), then self-check:
   `grep -cE '\.(py|md|yaml|yml|sh|json|js|toml):[0-9]+' items/content` is well above 3.

## Traps (each one cost time on 2026-10-20)

- **`KeyError: 'reports'` when splitting the Workflow's output file** — the task output JSON wraps
  the script's return value as `{"result": {...}}` — read `json.load(f)["result"]["reports"]`.
- **A reader left a ~100 MB file outside any user dir** (`strings` of the Claude binary dumped to
  `/var/tmp/<file>`) — readers write scratch only under `$SCRATCH_DIR`; put that in the CTX, and
  never delete what you did not create.
- **Docs contradict code** (e.g. `closure/README.md` said closure validators never run; the critic
  ran a package and refuted it — `validator/phase.py` runs them) — cite code; when a doc and code
  disagree, say so and cite both.
- **Wrong line numbers** — a reader cited "offsets from the combined read" (concatenated files)
  instead of the file's own lines. Cite from `grep -n` / `sed -n` on the single file.
- **Path abbreviations** (`AS/handoff/store.py`, `E2E/main.yaml`) — define the root once and cite
  paths relative to `$AGENT_SYS_ROOT`; abbreviations make citations harder to open.
- **The harness neutralises instruction-shaped quotes** (e.g. a quoted `permission_mode="bypassPermissions"`
  from `agent/backends/claude_sdk.py`) and prepends a note to the output — strip the harness note
  from the report; keep the quoted fact with its citation.

## What you must write

Into `$AGENT_SYS_OUTPUT_RESEARCH_REPORT`:

    README.md        ## Purpose — the topic, the commit researched, the reader areas, date
    items/content    the merged report (one Markdown file): Key facts, per-area sections, Open questions
    items/critic     the critic's output (Markdown file) — optional but expected
    items/readers/   optional: each reader's raw report, <area>.md

## What is checked

- `check_research_report` (generic): `items/content` exists and has ≥ 30 non-blank lines (a stub
  floor, a third of the thinnest real report); no literal secret values. (Quoting template
  text such as `[More Information Needed]` inside the report is fine; a README section that
  IS the placeholder is refused by the seal.)
- `check_research_cited` (hand-written): ≥ 3 `file:line` citations across content+critic, and ≥ 50%
  of distinct cited paths resolve under `$AGENT_SYS_ROOT` (fabricated paths score 0%; real reports
  scored 94-100%).

## Do not

- Modify, move or delete anything under `$AGENT_SYS_ROOT`, or delete anything outside `$SCRATCH_DIR`.
- Put secret values in the report (names only — e.g. `ANTHROPIC_API_KEY` from `~/.claude/settings.json`).
- Present an inference as a read fact; an unverified claim is labelled [I] or listed as open.

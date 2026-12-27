# Repeat the measured serving optimization loop

Read the mission and staged `AGENT_SYS_INPUT_SERVING_BASELINE`. Resolve the
Wiki at `$INFERA_CHECKOUT/agent_sys/inference_wiki`. Use the canonical Task
IDs in `task-links.json` at the workflow root, retaining the shared Task
contracts when adapting a procedure to the current native phase. Keep the
incumbent, qualified milestones and exploratory timing results distinct.

1. Collect the lowest-cost discriminating measurement at the incumbent
   point. Use `tasks/serving-experiment/README.md` for another live run
   when existing observations are insufficient.
2. Use `tasks/trace-analysis/README.md` for delivered workload and timing
   context, and `tasks/queue-residence/README.md` for actual role-level
   and rank-population evidence. Compare crossing rates with timestamps,
   effective engine code, and independent measurements. Other
   diagnostic Tasks can be discovered by tags:

   ```sh
   wiki="$INFERA_CHECKOUT/agent_sys/inference_wiki"
   python3 "$wiki/utils/route.py" diagnostics --tag stage:d
   ```

3. Identify one or more plausible causes, distinguish observations from
   hypotheses and check what evidence each needs. Retrieve solution
   candidates for each cause, applying only relevant context filters:

   ```sh
   python3 "$wiki/utils/route.py" candidates --cause "$CAUSE" --tag stage:d
   python3 "$wiki/utils/route.py" show "$RELATIONSHIP_ID"
   ```

   Inspect actual linked Tasks and prior positive, negative or inconclusive
   experiences. Several causes may remain plausible and each may have
   several solutions. Use cheap additional diagnosis where it can
   discriminate. Choose one or more candidate experiments by
   applicability, independent evidence and available cost. Reuse
   `rdma-mooncake`, `kernel_profiling`, `calibprof_server_profile`,
   `agentx_experiment_review` or another relevant diagnostic Task rather
   than redefining its output contract in this Workflow.
4. Apply the smallest discriminating change using the candidate Task or
   Workflow with its explicit inputs. Prove effective dispatch and
   preserve controls. For kernel hypotheses use reusable in-process,
   workset or Forge Tasks when their scope can answer the question.
5. Use `serving-experiment` for the profiler-off control and candidate
   measurements at matched load. Run routine curl + needle smoke.
   Re-bracket and re-localize after an improvement. Mark outcomes kept,
   neutral, rejected, invalid or open, retaining measured values,
   candidate cause and relationship identities, evidence and next question.

Repeat using the incumbent until the mission target, budget, plateau or
documented blocker applies. A kept round needs both smoke requests to pass.
Run strict native-acceptance correctness and quality checks at selected
milestones and for final qualification. Record forced acceptance
separately. Keep run, comparison and outcome records through the o11y writer
and delegate bounded experiments when authorized.

Produce `serving_tuning_evidence` at `AGENT_SYS_OUTPUT_SERVING_TUNING_EVIDENCE`
using the record format. Retain the baseline incumbent if no candidate was
accepted. A zero-round run requires a recorded stopping condition.

For a kept round, include numeric `improvement_pct` (positive in the favorable direction of the target metric) and `noise_band_pct` from the comparable measurements. The improvement must exceed this noise band.

# Repeat the measured serving optimization loop

Read the mission and staged `AGENT_SYS_INPUT_SERVING_BASELINE`. Use the Wiki
decision graph from the checked-out Infera source. Keep the current incumbent,
strictly qualified milestones and exploratory timing results distinct.

1. Collect the lowest-cost discriminating measurement at the incumbent
   operating point. Compare nearby concurrency and inspect role-level
   workload, timing and rank data.
2. Localize the binding phase and write the leading explanation and a rival.
   Match queue occupancy to the right population and use independent
   timestamps. Consult current engine source, tools and prior evidence.
3. Choose a lever and predict changes in both the mechanism signal and the
   mission metric. Preserve negative or neutral attempts and interact with
   other knobs only using matched comparison arms.
4. Apply the smallest change and prove its effective dispatch. Use fake input,
   in-process replay, a captured shape or an independent workset when it can
   resolve the question before paying for serving time.
5. Run the routine curl + needle smoke. Compare profiler-off against the
   current incumbent at the same load. Re-bracket and re-localize after a
   change that improves the best admissible throughput. Mark the round kept,
   neutral, rejected, invalid or open with its evidence and next question.

Repeat from step 1 using the current incumbent until the mission target,
budget, plateau or a documented blocker applies. A kept round needs both
smoke requests to pass. Run the larger real-acceptance and correctness checks
only for selected milestones and the final result. Record forced acceptance
separately as timing evidence. Log run, comparison and outcome records using
the o11y writer and delegate bounded measurements as the mission permits.

Produce `serving_tuning_evidence` at `AGENT_SYS_OUTPUT_SERVING_TUNING_EVIDENCE`
using the record format. Keep the baseline incumbent if no candidate was
accepted. A zero-round run requires a valid recorded stopping condition.

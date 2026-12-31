# Verification criteria (section 1 of the package's reproduction guide, translated)

| Question | Verification group | Criterion (judged automatically by `scripts/judge.py`) |
|---|---|---|
| Is every behaviour of the fix itself correct | `unit` (unit tests inside the image) | all pass |
| Does part 1 (verify captures only one set of graphs) remove E10's "bad start / garbled after a long generation" | capped-pool gates, A (control) × 2 alternating with B (fix) × 3 | A total ≥ 3 (otherwise this run has no power); B over 600 questions: bad starts ≤ 1, garbled ≤ 1; long context, each pass: needle ≥ 62/64, long-prefix GSM8K ≥ 60/64 |
| Does part 1 remove E11's garbling | C0 (E11 control), C (E11 + fix) × 2 | C0 garbled ≥ 10; C over 400 questions: garbled 0, bad starts ≤ 1 |
| Does the mechanism of part 2 (every rank uses the same bound in DECODE mode) hold | N1a (no MTP + fix + audit) | cross-rank mismatches 0; sequences > 2048 while dense: 0; bound exceeded 0; no bound 0; dense still in use |
| Effect of part 2 | N0 (control), N1 (fix) | N0 garbled > 0 establishes that part 2 is needed (if 0, record "not observed" as such); N1 garbled 0, bad starts ≤ 1 |
| Side effects of the production configuration | Bprod, Cprod (uncapped pool, 1,319 questions + 16k × 128 + 100k × 32 + InferenceX lm-eval) | accuracy ≥ 0.96, garbled 0, bad starts ≤ 1; 16k needle ≥ 62/64, long prefix ≥ 60/64; 100k each ≥ 15/16; lm-eval strict / flexible ≥ 0.96 |
| Performance | scoreB, scoreC (AgentX C104, 3600 s) | recorded only; predicted B ≥ 51,900, C ≥ 52,400 (E10 on the same cluster A node pair: 51,374, single run ±1 %) |

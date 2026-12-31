173: ### 6.3 A/A results of two rounds (12-14 08:17–08:49, measured; both groups are nightly 44d unmodified, `logs/prab/cr-UB{1,2}-020-aal-44d-r*b-*/result.txt`)
174: 
175: In both rounds, both groups took about 10 minutes to start up (603 s / 615 s), 0 tracebacks; for every load both groups completed everything, 0 failures; gsm8k.jsonl has 1319 lines in each group, 14 artifact files per group, inspected manually. The pr group started 90 s later, with a PID offset of 10000.
176: 
177: | Load (pr relative to main) | r1: UB1 node-001, main GPU 3,4 / pr 5,6 | r2: UB2 node-002, main 2,3 / pr 0,1 |
178: |---|---|---|
179: | prefill total throughput | 76,421 → 79,714 (**+4.3%**) | 74,817 → 77,284 (**+3.3%**) |
180: | prefill TTFT p50 / p90 | +16.7% / +10.9% | +23.6% / +6.8% |
181: | prefill TPOT p50 / ITL p50 | −8.0% / −20.9% (23.4 → 18.5 ms) | −6.8% / −92.8% (278.9 → 20.1 ms) |
182: | decode total throughput / TPOT p50 | −1.3% / +2.3% | −0.3% / 0.0% |
183: | decode512 total throughput / TPOT p50 | +1.0% / −1.4% | −0.2% / +0.3% |
184: | gsm8k (1319 questions) | 0.962 (runaway 0) → 0.960 (runaway 1) | 0.956 (runaway 4) → 0.966 (runaway 1) |
185: | MTP acceptance length (decode / gsm8k) | 1.984 → 1.966 / 2.543 → 2.547 | 1.971 → 1.976 / 2.561 → 2.543 |
186: 
187: Inferred (unverified, not a conclusion):
188: - The two rounds used different GPUs, yet in both the pr group has 3–4% higher prefill throughput, higher TTFT and lower TPOT, the same direction; this looks like a systematic difference between the two groups (start order, PID offset, and the two groups sharing one machine's CPU are all possible), not specific GPUs.
189: - prefill ITL p50 can differ by 20%–93% with both groups identical, so it cannot be used to compare PRs. The A/A gap of decode-type throughput is within ±1.3%; gsm8k about ±1 point.
190: - Impact: if the prefill conclusions of #72394 (splits AG/RS only on prefill of ≥4096 tokens) and #72385 fall within ±5%, the existing two rounds alone cannot distinguish them from this bias.
191: 
192: | ★34 | How to handle the prefill bias | **A: finish the first-tier A/B as planned, unchanged; then add one A/A round with "start order swapped" (pr group starts first, main group 90 s later with the PID offset, new script, without changing the `pr_ab5.sh` in use), to see whether the bias follows "the group started later"; if so, each PR with a prefill difference within ±5% gets one extra swapped A/B round** | B: no extra rounds; report each PR's prefill result divided directly by the same-node A/A ratio | C: for prefill report only "regression or not", no improvements |
193: |---|---|---|---|---|
194: | Rationale | | first find the source of the bias, then correct it; the cost is one A/A round (about 30 minutes) plus any necessary extra rounds | costs no machine time, but the ratios of the two A/A rounds already differ (1.043 / 1.033), so dividing per node would treat noise as a correction | least effort, but the main gain of #72394 is precisely in prefill |
195: 
196: ## 7. Problems with the PR comparison method, and ★35 (12-14 09:35, supersedes ★34)
197: 
198: Current method (`pr_ab5.sh`): start two services **simultaneously** on one machine, 2 GPUs each; the one without the PR starts first, the one with the PR starts 90 s later with a process-ID offset (to avoid the communication-initialization error caused by identical process IDs in the two containers); the same load drives both sides at the same time. Done once on each of two machines; the second time only the GPUs changed.
199: 
200: Problems (facts):
201: - Besides the code, the two sides also differ in GPUs, start order, process IDs and ports, and they share one machine's CPU, memory and NIC at the same time. In the A/A (neither side with the PR), prefill total throughput was 3–4% higher at "the second position" both times (on latency, by contrast, TTFT was higher and time per token lower).
202: - The service with the PR was at "the second position" both times, so this position's own bias was counted into the PR both times; repeats that only change GPUs cannot remove this bias, however many times they are repeated. This is a design flaw I did not re-examine when I kept using the old script.
203: 
204: | ★35 | What method to switch the PR comparison to | **A: run ABA sequentially on the same pair of 2 GPUs**: without PR → with PR → without PR, restarting the service for each segment, same GPU pair, same port; PR effect = with PR ÷ the mean of the two without-PR runs, and the difference between the two without-PR runs = the drift over that period. The job's other 2 GPUs run the same ABA at the same time as a second repeat, with the two groups' phases aligned (both without PR at the same time, both with PR at the same time), so the load on the machine is identical in the A and B segments | B: keep the current simultaneous method, adding the start-order swap per ★34 | C: run only one service at a time, leaving the other 2 GPUs idle |
205: |---|---|---|---|---|
206: | Rationale | | the comparison is made only within the same GPU pair; GPUs, start order, process IDs and same-machine load are the same in the A and B segments, so the biases cancel out; one ABA gives 2 repeats and a drift estimate. Time: each segment ≈ 10 minutes of service startup + 14 minutes of load, about 75 minutes per PR per machine; with two machines in parallel, the 3 first-tier PRs take about 2.5 hours | about 25 minutes per PR, but the source of the bias has to be inferred from extra rounds, so the conclusion is still indirect | cleanest, but GPUs sit idle and the time doubles |
207: 
208: If A is chosen: after the running old-style comparison of #72385 finishes (about 09:50), the old-style comparison of #72388 will no longer run; the new script `pr_aba.sh` (new file, `pr_ab5.sh` unchanged) is queued once written and fully reviewed, and #72394, #72385 and #72388 are all rerun with ABA. The existing old-style data stay in the document for reference, not as conclusions.
209: 
210: **Your decision (09:48): only one same-GPU ABA per PR, no second repeat (the two "without PR" runs in the ABA already give the variation); 4 GPU groups test 4 PRs at the same time.**
211: **Rule (10:00): only when an ABA result looks anomalous or not as expected, first analyze the cause, then do a second run; otherwise no repeat.** My criteria for "anomalous": the difference between the two "without PR" runs approaches or exceeds the PR's effect; the effect's direction is opposite to what the PR claims, or there is a clear change on a load it should not affect; the gsm8k drop exceeds the difference between the two "without PR" runs, or requests whose generation does not stop increase markedly; there are failures, errors or incomplete artifacts. Raw data are attached to each judgment.
212: 
213: Execution (12-14 09:58):
214: - The old-style comparison of #72388 had already started automatically at 09:42 / 09:46 before I withdrew it (#72385 finished earlier than I estimated); it is not interrupted, ends at about 10:15, and serves as reference only.
215: - New script `scripts/pr_aba.sh` + analysis `scripts/pr_aba_analyze.py`: each 2-GPU group runs a1 (A config) → b (with PR) → a2 (A config) in sequence, restarting the service for each segment; PR effect = b ÷ (a1 + a2)/2, a2 ÷ a1 = drift over the period. The two GPU groups on the same machine move in lockstep (both in a1 / b / a2 at the same time); in each segment the first group starts first and the second group 90 s later with a process-ID offset, and these conditions are identical across the three segments of the same group. Loads are unified as prefill, decode, decode512, gsm8k. Each run takes about 90 minutes (per segment: service startup about 11 minutes + load about 17 minutes).
216: - Ran the preparation stage on the login node with a stand-in docker: it refuses to run when baseline files are inconsistent; the numbers of mounted files of the four configs are correct (#72394 5, #72388 8, dmo's A = #72385's 6, B = 11). (This trial run wrote a few `wiki-replay-aba-dryrun` lines into `w-up/logs/summary.log`; an explanatory note was added after them.)
217: - Queued: machine node-001 (job <allocation>) `060-aba-72394-72385`: first GPU group #72394, second GPU group #72385, A is the unmodified image for both; machine node-002 (job <allocation>) `060-aba-72388-dmo`: first GPU group #72388 (A = unmodified image), second GPU group decode overlap (A = image + #72385 with FP8 combine enabled, B = dmo branch, the difference between the two being exactly dmo's 7 commits; spec `ab/prdmo-aba-44d.spec`). The fourth GPU group took dmo rather than fused Q RoPE: on the aiter side, the latter still has F1/F2/F4 requested by the maintainers unaddressed.
218: - Monitoring switched to `watch_up4.sh` (adding `psingle-aba` lines).
219: 

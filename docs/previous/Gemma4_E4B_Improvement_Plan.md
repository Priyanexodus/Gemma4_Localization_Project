# Gemma 4 E4B localization run review and improvement plan

SFT improved tool use, submission rate, and file identification on some Requests issues. Exact edit localization remains the bottleneck. Finish the next round of teacher and retrieval improvements before committing GPU time to another full SFT run.

## Final results

The log contains all 13 Requests evaluation episodes and ends with `grpo_skipped`. The notebook selected epoch 1 using the FastAPI holdout because all three epochs tied on score and edit F1, while epoch 1 had the highest nonempty submission rate.

| Cohort | Model | Nonempty submissions | Mean score | File F1 | Symbol F1 | Edit F1 |
|---|---|---:|---:|---:|---:|---:|
| FastAPI checkpoint-selection holdout | Base | 0/7 | 0 | 0 | 0 | 0 |
| FastAPI checkpoint-selection holdout | Selected SFT | 5/7 | 0 | 0 | 0 | 0 |
| Requests validation | Base | 0/13 | 0 | 0 | 0 | 0 |
| Requests validation | Selected SFT | 7/13 | 0.0513 | 0.2051 | 0 | 0 |

On Requests, three issues received file-level credit: `requests_7505`, `requests_7433`, and `requests_6589`. Mean invalid actions fell from 3.00 to 0.92 per episode, but 19 of the 20 selected-SFT episodes across both cohorts logged repeated actions. No evaluated issue had positive edit F1.

All 108 SFT updates logged positive adapter weight changes. The fixed 12-example **training** probe improved from **1.075 → 0.261 → 0.177 → 0.159**. Over the same three epochs, FastAPI nonempty submissions fell **5/7 → 4/7 → 2/7** and edit F1 stayed at zero. The teacher produced **6 positive episodes out of 60**, covering three insertions and three replacements. With one abstention included, the buffer held **36 action examples**. These results show better imitation of a small training buffer and weak transfer to exact edit decisions.

## Improvements in priority order

| Priority | Change | How to verify it |
|---|---|---|
| **P0** | **Instrument the teacher before rerunning SFT.** Save bounded per-turn traces for all 60 fitting tasks, including query, result count, visible candidate file and span, lines delivered by each read, and the final submission or abstention. Compare candidates and evidence with reference targets only in private diagnostics. Record the furthest stage reached by each zero-score episode. | Report the counts for target file retrieved, target symbol surfaced, target lines visible, valid nonempty submission, and positive edit score. Use the same 60 task IDs for before/after teacher comparisons. |
| **P0** | **Improve candidate retrieval and read coverage.** Try distinct identifiers and path terms from the issue. Alternate literal and semantic search after a miss. Rank candidate files and symbols before reading. When evidence suggests a relevant symbol, try a second adjacent read if the first window misses the likely edit. | Compare target-file recall and target-line coverage with the existing teacher at the same action budgets. Report positive demonstrations alongside the **6/60** baseline. Check that new demonstrations contain visible evidence IDs. |
| **P1** | **Teach what to do after a failed or repeated action.** Include recovery demonstrations where the next action changes the query or reads a new candidate. Include terminal examples that distinguish a supported prediction from abstention. Group the traces by failure type so repetitive searches do not dominate the dataset. | Compare the fraction of episodes with repeated calls against **19/20** for selected SFT. Track unique queries, evidence retrieved, invalid actions, and whether fewer repeats actually yield more correct edits. |
| **P1** | **Improve exact edit targets in the examples.** Add traces that connect file → symbol → smallest supported span or insertion anchor. Inspect the three Requests file hits to find where sampled reads and submitted spans diverged from the target. Build varied training examples using fitting tasks only. | Report edit F1 conditional on finding the correct file, as well as overall file, symbol, and edit F1. Use the Requests traces for diagnosis and preserve that split’s existing evaluation role. |
| **P1** | **Track clean validation and choose checkpoints by localization.** Keep the training probe as an optimization check. Use held-out edit F1 and the number of positively scored edits as the main checkpoint signals. Keep nonempty rate and invalid actions as secondary diagnostics. Keep the reserved Rich test split for a final check after design choices are fixed. | Compare each epoch with the base and prior selected checkpoint on identical task IDs. Show per-task outcomes alongside means because the FastAPI selection set has only seven issues. |
| **P2** | **Pilot GRPO after SFT can find edits.** Keep the current GRPO gate. Before a full run, inspect a small set of fitting-task rollout groups for positive terminal edit outcomes and reward variation attributable to localization. | Compare successful edits per group, actual optimizer steps, and held-out edit F1 against the selected SFT checkpoint. Report terminal localization scores separately from penalties for repeated or invalid actions. |

## Order for the next run

1. Run the teacher and score all 60 fitting tasks with the added diagnostics. Identify the largest loss of coverage between retrieval, reading, and submission.
2. Fix that stage and rerun the same teacher-only benchmark. Continue when the improvement produces more evidence-backed trajectories with correct edit locations.
3. Run one SFT epoch as a pilot. Compare with this run’s epoch-1 checkpoint on the same held-out tasks. Expand training or run GRPO once edit-level results improve.

The metrics identify where performance ends up. They do not expose enough per-turn evidence to assign each failure to retrieval, read coverage, or final span choice. The first improvement closes that diagnostic gap.

[Source: final metrics.jsonl](https://chatgpt.com/library?file_id=libfile_dac2b4c451c48191b1d0df79ec572352&account_id=personal)

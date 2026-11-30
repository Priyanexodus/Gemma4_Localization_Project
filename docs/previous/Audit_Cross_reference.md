Audit Cross-Reference: failure.md vs Audited Notebook vs Metrics
Verdict summary

failure.md lists 13 issues. 8 are already fixed in the audited notebook. 2 are overstated or incorrect. 3 are partially relevant but not the real bottleneck. The genuine remaining problem is teacher quality (6/60 positive episodes) and zero edit-level accuracy, which none of the 13 items directly address.

Issue-by-issue cross-reference
✅ Already Fixed in the Audited Notebook
#	failure.md claim	Evidence it is fixed
2	Single-pass SFT (~235 updates, no replay)	fit_supervised() (line 1902) collects ALL teacher demos into a buffer, then runs 3 shuffled epochs with cosine LR + weight decay 0.01. 108 total updates logged in metrics.jsonl.
3	Train FastAPI / eval Requests domain mismatch	Notebook uses FastAPI holdout (7 tasks) for checkpoint selection, then evaluates the selected checkpoint on Requests (13 tasks). Both cohorts are reported separately.
7	No LR schedule or weight decay	CosineAnnealingLR (line 1930) + weight_decay=0.01 (line 1929).
A	model.eval() breaks bnb 4-bit gradient flow	supervised_step() calls policy.model.train() before forward (line 1698) and policy.model.eval() after (line 1711). group_step() does the same (lines 1739, 1769). The CPU regression test at line 1810 verifies delta_l2 > 0.
C	Intra-episode weight drift during SFT	fit_supervised() uses offline collection: all teacher demonstrations are gathered first, then shuffled and trained in multi-epoch loops. No intra-episode updates.
E	fork_rng seeds only GPU 0	Line 1398: devices = list(range(torch.cuda.device_count())). Line 1400: torch.cuda.manual_seed_all(seed) — seeds all GPUs.
5	Prompt too minimal	instruction() (line 1342) provides tool-use rules, search examples, submission format with dynamic evidence-based examples, history of past actions, and final-only instructions.
8	Fragile str.replace patches in Cell 7	The audited notebook rewrites all training logic from scratch in visible cells. No str.replace patches exist.
❌ Overstated or Incorrect in failure.md
#	failure.md claim	Why it's wrong
D	torch_dtype renamed to invalid dtype	The audited notebook's markdown cell (line 27) states: "The shipped Transformers 5.13.1 loader explicitly accepts dtype and retains torch_dtype for compatibility." Line 1453 uses dtype=dtype in from_pretrained(). Transformers 5.13.1 documentation confirms dtype is a valid parameter. This is not a bug.
B	Multi-GPU balanced layout breaks cross-device gradients	The audited notebook deliberately keeps multi-GPU with custom e4b_device_map() (line 1408). Every single one of the 108 SFT updates logged positive delta_l2 (adapter weight changes) across all devices. squared_by_device accounting (line 1686) proves per-device parameter movement. The notebook's markdown notes: "No historical evidence establishes cross-device gradient corruption." failure.md's claim is speculative.
⚠️ Partially Relevant but Not the Real Bottleneck
#	failure.md claim	Status in audited notebook
1	Base model can't follow tool-calling format	The audited notebook's improved prompt + SFT training reduced invalid actions from 3.0/episode → 0.92/episode and increased submissions from 0/13 → 7/13 on Requests. The base model issue is solved by SFT, not by the prompt alone.
4	GRPO zero variance → skipped updates	GRPO is correctly gated (line 2040): only runs if SFT produces positively scored nonempty FastAPI holdout submissions. In this run, GRPO was skipped because the gate condition wasn't met. This is correct behavior, not a bug.
6	No KL regularization	The notebook sets KL = 0.01 (line 65). KL reference computation is implemented in group_step() (lines 1727–1738). However, since GRPO never ran, this fix is untested.
What failure.md Misses Entirely: The Real Bottlenecks
1. Teacher quality is the binding constraint
Metric	Value
Positive teacher episodes	6 out of 60 (10%)
Total action examples	36 (from 6 episodes)
Operations covered	3 insertions, 3 replacements

With only 36 examples from 6 positive episodes, no amount of training loop improvement can teach diverse localization. The improvement plan correctly identifies this as P0.

2. Edit F1 is zero everywhere

108 SFT updates across 3 epochs produced:

File F1: 0.2051 on Requests (3 issues got file credit)
Symbol F1: 0.0 everywhere
Edit F1: 0.0 everywhere

The model learns to find files but cannot identify the correct span. This matches the improvement plan's P1 priority about exact edit targets.

3. Action repetition is endemic

19 out of 20 evaluated episodes logged repeated actions. The model often repeats the same search_text query or read_file call. The improvement plan's P1 about recovery demonstrations addresses this.

4. Missing per-turn diagnostic instrumentation

The notebook adds TracedEnv with history tracking and actions.private.jsonl traces, but doesn't implement the full diagnostic pipeline from the improvement plan:

❌ Target file recall
❌ Target-line coverage
❌ Furthest stage reached (search → read → submit)
Metrics Evidence
Probe NLL (learning confirmed)
Epoch	Probe NLL	Trend
0 (base)	1.075	—
1	0.261	↓ 76%
2	0.177	↓ 32%
3	0.159	↓ 10%
Evaluation (transfer gap visible)
Metric	Base	SFT (epoch 1, selected)
Nonempty submissions (Requests)	0/13	7/13
Score (Requests)	0.0	0.0513
File F1 (Requests)	0.0	0.2051
Invalid actions/episode	3.0	0.92
Edit F1	0.0	0.0
FastAPI Holdout Overfitting
Epoch	Nonempty	Score	Edit F1
1	5/7	0.0	0.0
2	4/7	0.0	0.0
3	2/7	0.0	0.0

Nonempty submissions decline with more epochs while probe NLL continues to drop — classic sign of overfitting to the small buffer.

Conclusion

failure.md is useful as a historical record of what went wrong in the original notebook093826fac1.ipynb. However, it incorrectly criticizes the audited notebook for bugs that are already fixed. The audited notebook successfully addresses the training mechanics (multi-epoch SFT, cosine LR, train/eval toggle, offline collection, GRPO gate). The remaining problem is upstream: too few positive teacher demonstrations, no edit-level accuracy in those demonstrations, and no recovery/diversity training signal.
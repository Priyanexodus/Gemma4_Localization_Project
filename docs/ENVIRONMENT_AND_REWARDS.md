# Localization Gym environment and rewards

The Gemma 4 E4B Localization Gym gives the policy a repository issue and a small set of read-only tools. An episode ends when the policy submits the locations to edit or exhausts its budget. The Gym can reward useful discoveries along the way. The v12 GRPO optimizer uses the final **Edit F1** for its updates, and the episode logs retain the full Gym reward for diagnosis.

The v12 Kaggle notebook loads the Gym from `gemma_e4b_v12_assets.bin` inside the supplied asset ZIP. Its pack includes the Stage 1 dataset. The checked-in Python source is useful for navigation, and the packaged copy defines the v12 runtime behavior described here. [v12 notebook](../notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb) · [Literature analysis](LITERATURE_ANALYSIS.md)

## 1. What the environment contains

Code localization is a partially observable task. The policy can inspect only the repository evidence surfaced by its actions. It starts with the issue, repository, requested upstream commit, allowed actions, and remaining budget.

| Component | Role |
| --- | --- |
| **Task and repository session** | Reset selects a PatchPoint task and opens a fresh read-only session. The upstream base commit selects the graph and embedding assets. For a task-named archive with a different embedded commit, the recorded archive commit selects the source snapshot. |
| **Episode state** | The Gym maintains the evidence ledger, seen and rejected calls, resource counters, and any final prediction. Each reset clears those fields. |
| **Policy observation** | Task metadata, allowed tools and their schemas, remaining budget, status and feedback, and the evidence that fits the prompt. v12 also includes an abbreviated action history. |
| **Evidence ledger** | Delivered records receive episode-local IDs such as `e1`. Records can describe a candidate, source line, path, or graph edge. The prompt displays a recent suffix of the ledger, while submission validation can resolve previously delivered IDs from the retained ledger. |
| **Private labels and scorer** | Reference edit locations, rewards, and coverage diagnostics are available to the scoring and training code. The model prompt contains the task and observed evidence. The fitting teacher can use references to choose targets and verify demonstrations. |

The assets and dependencies include the Stage 1 bundle, matching repository snapshots and indexes, and the SWE-gemma wheel. Model runs also need a compatible local Gemma 4 E4B Instruct checkpoint and the CUDA, Transformers, PEFT, and bitsandbytes runtime. [PatchPoint data card](../dataset/DATA_CARD.md) · [Repository session](../source/localization_gym_fixed/host.py)

## 2. Actions and the episode loop

| Action | What it does |
| --- | --- |
| `search_text(query, k)` | Runs literal search over tracked files. The packaged backend ranks candidates and returns paths, spans, and symbols when resolved. |
| `search_similar_code(query, k)` | Uses the repository embeddings to propose related code symbols. |
| `get_code_neighbors(symbol_id, max_nodes, relation_type?)` | Follows a single hop from a code-graph node. |
| `get_code_subgraph(symbol_id, max_nodes, depth, relation_types?)` | Retrieves a bounded set of related nodes and edges. |
| `read_file(file, start_line, end_line)` | Reads a bounded 1-based inclusive range from the pinned source. Complete lines can be cited in a submission. |
| `submit_localization(locations)` | Validates the proposed edit locations and ends the episode on acceptance. An empty list records abstention. |

```mermaid
flowchart TD
    A["Reset on task"] --> B["Build policy observation"]
    B --> C["Parse and validate JSON action"]
    C -->|"Exploration"| D["Run tool and retain evidence"]
    D --> B
    C -->|"Invalid or repeated"| E["Return feedback"]
    E -->|"Budget allows another attempt"| B
    E -->|"Budget exhausted"| T["Truncate episode"]
    C -->|"Valid submission"| F["Score locations and end episode"]
```

A model turn consumes an attempt and generated tokens. A valid non-duplicate exploration call consumes a tool call when dispatched. Tool output consumes retrieved tokens only for complete evidence records that are delivered. An exact repeated call is rejected without rerunning the tool. Once exploration reaches a limit or the final reserve, the notebook pre-fills a `submit_localization` envelope and the policy completes its arguments. An invalid action on that final turn ends the episode with budget status. Infrastructure errors are recorded separately and stop the evaluation. [Gym source mirror](../source/localization_gym_fixed/env.py) · [v12 notebook](../notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb)

### Budget settings in the v12 light notebook

| Resource | Limit |
| --- | --- |
| Exploration calls and attempts | `E4B_CALLS` accepts 6, 10, or 30 and defaults to **30**. Total attempts equal calls plus 2. The base Gym class by itself defaults to 6 calls and 8 attempts. |
| Token budgets | 10,000 prompt tokens, 2,000 generated tokens per episode, and 8,000 retrieved tool tokens per episode. Caps per action and tool response are 512 and 1,500 tokens respectively. |
| Time | 120 seconds per episode, with the final 8 seconds reserved for submission. Each tool call has a cap of 10 seconds and is constrained by the remaining exploration time. |
| Result sizes | Search returns at most 10 results. Graph exploration supports depth up to 2 and at most 20 nodes. A file read requests at most 100 lines. |
| Submission size | Up to 12 locations and up to 300 cited source lines counted across submitted spans and insertion boundaries. |

## 3. What makes a submission valid

For each location, the agent names the operation, file path, and evidence IDs. A replacement or line deletion must cite every line in the proposed range. An insertion uses a boundary after old line `b`, with `0` meaning before the first line. It must cite the neighboring lines that exist. If supplied, the qualified symbol must own the required lines. A whole-file deletion needs evidence for the source file. A new file needs evidence in the destination directory. A rename needs evidence for the source file and destination directory.

This synthetic example submits a replacement covering lines 10 and 11. The episode must have delivered `e4` and `e5` for those two lines.

```json
{
  "tool": "submit_localization",
  "arguments": {
    "locations": [
      {
        "operation": "replace",
        "file": "demo/helpers.py",
        "symbol": "demo.helpers.format_title",
        "start_line": 10,
        "end_line": 11,
        "evidence_ids": ["e4", "e5"]
      }
    ]
  }
}
```

Syntactic validity, cited evidence, and agreement with the reference edit are separate checks. A valid, evidence-backed location can still score poorly when it targets the wrong line or uses the wrong operation. [Submission validator](../source/localization_gym_fixed/env.py) · [Reference scorer](../source/localization_gym_fixed/private_scorer.py)

## 4. Reward system

### Terminal localization score

The Gym assigns terminal quality on a valid submission. It combines three scores and renormalizes the weights over the applicable components.

| Component | Weight | How it is scored |
| --- | ---: | --- |
| File F1 | 0.25 | Set overlap between predicted and reference file paths. A new-file target uses its destination path. |
| Symbol F1 | 0.30 | Set overlap over file and qualified symbol pairs. The scorer masks reference files with incomplete symbol labels. If none remain eligible, Symbol F1 is null. |
| Edit F1 | 0.45 | Soft F1 based on a maximum-weight one-to-one match between canonicalized predictions and reference targets. |

The edit matcher first checks the operation and applicable paths. Replacements and line deletions earn credit according to span intersection-over-union. Insertions earn proximity credit given by `exp(-anchor_distance / 3)`. Whole-file operations use their applicable path matches. The total matched similarity is multiplied by 2 and divided by the sum of the predicted and reference target counts. A valid abstention earns zero localization quality. [Scorer](../source/localization_gym_fixed/private_scorer.py)

### Discovery and per-turn costs

Discovery potential is a weighted mean of reference-file recall (0.20), reference-symbol recall (0.30), and edit-evidence coverage (0.50). It renormalizes over the applicable components. A line edit counts as discovered after all required source lines appear in the ledger. Whole-file deletion and rename use source-file evidence. The edit-evidence component excludes new-file operations. The discovery reward is the change in potential since the previous turn, so seeing the same evidence again earns no additional discovery gain.

| Component | v12 Gym calculation |
| --- | --- |
| Terminal quality | Weighted localization score on valid submission, otherwise 0 |
| Discovery gain | `0.15 × (current potential − previous potential)` |
| Token cost | `−0.10 × min(1, (delivered tool tokens + generated tokens) / (episode tool-token budget + episode generation budget))` |
| Repeated action | `−0.02` |
| Invalid action | `−0.05` |

The Gym adds these components and records them in `reward_parts`. A repeated rejected action can incur both penalties. The Gym zeros the reward components for an unlabeled task or infrastructure failure. [Gym reward source mirror](../source/localization_gym_fixed/env.py)

**Worked example.** Suppose the reference is one replacement covering lines 10–12 in the cited file and symbol. Finding that file and symbol raises discovery from 0 to 0.50, for a discovery reward of 0.075 before token cost. Reading all three lines raises discovery to 1.00 and adds another 0.075 before cost. If the agent submits only lines 10–11 as in the example, File F1 and Symbol F1 are both 1, Edit F1 is 2/3, and the weighted terminal score is **0.85**. With that same rollout, the v12 GRPO optimizer would receive **2/3** as the terminal training reward.

## 5. Training and evaluation

| Phase | What runs |
| --- | --- |
| Audit | Loads the dataset and packaged Gym, checks its contracts, and runs available optimizer smoke checks. |
| Teacher | Builds fitting demonstrations using visible evidence and private reference scoring. The notebook compares teacher budgets of 10 and 30 in the default configuration. |
| SFT | Trains the adapter on teacher action tokens. v12 adds preference penalties for selected bad continuations and for alternatives to an evidence-backed submission. It selects a checkpoint using a seeded FastAPI holdout. |
| Optional GRPO | Starts from the selected SFT checkpoint when `RUN_GRPO` is enabled and the FastAPI holdout has at least one positive edit. It samples four independent rollouts per fitting issue, skips groups with identical Edit F1, and updates using terminal Edit F1 with a KL reference anchored to SFT. Trajectory credit is the default. Action-level reward-to-go credit is selectable. |

The base model stays frozen. The notebook uses 4-bit NF4 with double quantization and trains rank-128 LoRA adapters on language attention projections. SFT uses supervised losses, and GRPO is a separate stage. The Gym can compute intermediate discovery and cost rewards throughout an episode. In v12, the notebook logs those rewards before replacing the optimizer's reward sequence with terminal Edit F1. [v12 notebook](../notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb) · [Experiment record](EXPERIMENT.md)

The notebook uses 60 fitting issues (59 FastAPI and 1 HTTPX), a 7-issue seeded FastAPI holdout, and a 13-issue Requests transfer cohort. The Stage 1 set of 47 Rich issues remains reserved for test. Held-out evaluations use independent greedy model actions. Full v12 GPU training outcomes and held-out improvement remain unverified in the project record. [Dataset splits](../dataset/DATA_CARD.md) · [Experiment record](EXPERIMENT.md)

## 6. How to read a run

| Question | Where to look |
| --- | --- |
| Did the model find the relevant source? | `target_file_recall`, `target_symbol_recall`, and `target_line_coverage` in `metrics.jsonl`. Line coverage counts unique old lines for replacements and deletions. Fully covered line edit counts can also include insertion anchors. |
| Did it submit what it found? | `edit_f1`, `target_edits_exact`, `submitted`, and `abstained`. The Gym's issue metrics also measure how many discovered targets were committed exactly. |
| Why did a turn fail or consume budget? | `actions.private.jsonl` contains the emitted JSON, evidence IDs, rejection category, budget use, and signed `reward_parts`. |
| How did a checkpoint perform? | `sft_validation.json` summarizes the FastAPI holdout and Requests transfer results. Read `symbol_n` and `file_hit_n` alongside their conditional averages. |
| Did GRPO actually update the adapter? | `grpo_group` events report skipped groups and optimizer updates. Check the update counts and held-out scores to assess learning. |

Notebook runs create a fresh directory under `localization_runs/` in `E4B_WORK` and save logs and adapter checkpoints there. Private traces can contain per-target diagnostics derived from reference labels. [Metric implementation](../source/localization_gym_fixed/metrics.py) · [v12 notebook](../notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb)

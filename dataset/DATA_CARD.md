# PatchPoint data card

| Item | Details |
| --- | --- |
| Purpose | Train and evaluate agents that locate the files, symbols, and edit coordinates associated with a repository issue |
| Unit of observation | One issue against one repository revision. A corresponding label contains one or more edit targets. |
| Source | Training data from [Google – The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent/data) |
| Local release | Stage 1, compiler `localization-1.1`, UTF-8 JSON Lines in a ZIP archive |
| Local evidence | `local/dataset/localization_stage1_dataset.zip` and its `summary.json`, checked against the ZIP members and the local source registry |
| Kaggle page | [priyanexodus/local-rl-gemma](https://www.kaggle.com/datasets/priyanexodus/local-rl-gemma). The supplied Version 1 screenshot shows eight files and a build summary with the matching input registry checksum. File-by-file verification used the local archive. |
| License | Dataset redistribution rights and a Kaggle dataset license remain unverified. See [competition rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules). |

## How the records were built

The CPU compiler reads the training task registry and maps upstream `instance_id` to `task_id`. It retains the issue title and text from selected, explicitly marked problem or behavior sections. It parses the reference solution diff, reads the touched files from the task snapshot, checks old-source hunk text and coordinates, and derives edit targets and Python symbol owners. The separate test patch is excluded from label compilation. Files touched by the solution patch can include tests, docs, configuration, and tooling.

```mermaid
flowchart TD
    R["Competition task registry"]
    A["Task-named repository snapshot"]
    R --> E["Extract issue excerpt"]
    R --> P["Parse reference solution diff"]
    E --> T["129 task rows"]
    A --> V["Check old source and diff coordinates"]
    P --> V
    V --> L["127 accepted labels"]
    V --> X["2 task exclusions"]
    L --> S["Assign eligible split membership"]
    X --> Q["Record exclusion reasons"]
    S --> H["Train, validation, and test lists"]
```

### Snapshot identity

Each of the 127 accepted labels has a status row that records the identity method `task_named_archive_commit_differs`. The task's `base_commit` is the upstream revision from the registry. The status row records the archive's embedded commit separately. The compiler accepted this discrepancy for task-named archives and checked the applicable patch text and coordinates against the supplied snapshot. These checks establish alignment at the affected locations. Exact whole-tree equivalence to the upstream commit remains unverified. The Gym uses the recorded archive commit to open the snapshot and the task's upstream `base_commit` to select the graph and embedding files.

- Stage 1 ZIP SHA-256 `d6c5994091b4bd2558ef8cd0cbb19a377e41f4778766d11f0a537aa141f3b2c1`.
- Input registry SHA-256 `e4b3fd60f69dbc2b9213e54eeb9636db78aefe92c1d06269d73d9f5f8f3c8ad6`, matching the local source registry.
- The local v12 Kaggle asset package embeds a byte-identical Stage 1 ZIP inside `gemma_e4b_v12_assets.bin`. The v12 notebook looks for that asset filename and verifies its digest. For a runnable Gym, attach authorized repository snapshots, graphs, and embeddings separately. The model and offline dependencies are also separate inputs for training.

## Files and joins

| Archive member | Rows | Role and top-level fields |
| --- | ---: | --- |
| `public/tasks.jsonl` | 129 | Model-facing issue rows with `task_id`, `repo`, `base_commit`, `problem_statement` |
| `private/labels.jsonl` | 127 | Scorer rows with `task_id`, `repo`, `base_commit`, `compiler`, `cache_key`, `edit_targets` |
| `private/task_status.jsonl` | 129 | `task_id`, proposed `split`, and `status`. Eligible rows also record `identity`, `snapshot`, and `test_only`. Excluded rows record `reason`. |
| `private/splits/train.jsonl` | 67 | Eligible training task IDs |
| `private/splits/validation.jsonl` | 13 | Eligible validation task IDs |
| `private/splits/test.jsonl` | 47 | Eligible test task IDs |
| `private/split_flags.jsonl` | 0 | Cross-split duplicate candidates. If populated, rows contain a `tasks` pair and `reason`. |
| `summary.json` | 1 object | Compiler version, input digest, counts, exclusions, snapshot identity methods, and split settings |

```mermaid
erDiagram
    TASK ||--o| LABEL : "joins by task_id"
    TASK ||--|| STATUS : "joins by task_id"
    TASK ||--o| SPLIT_MEMBER : "joins by task_id"
    LABEL ||--|{ EDIT_TARGET : contains
    TASK {
        string task_id PK
        string repo
        string base_commit
        string problem_statement
    }
    LABEL {
        string task_id PK
        string compiler
        string cache_key
    }
    STATUS {
        string task_id PK
        string split
        string status
    }
    SPLIT_MEMBER {
        string task_id PK
    }
    EDIT_TARGET {
        string operation
        string old_path
        string new_path
        string symbol
        boolean symbol_mask
        array old_span
        int insertion_anchor
    }
```

`task_id` is the join key. Check that the label's `repo` and `base_commit` also agree with the task record. `cache_key` fingerprints the compilation inputs. It is distinct from the join key. The split name comes from the membership filename. The `public` folder name describes what the model may see during an episode. Distribution rights are a separate question.

### Edit target dictionary

| Field | Type | Meaning |
| --- | --- | --- |
| `operation` | string | Observed values are `replace`, `insert`, `delete`, and `new_file`. The schema also supports `delete_file` and `rename`. |
| `old_path` | string or null | Repository-relative path in the base tree. Null for `new_file`. |
| `new_path` | string or null | Repository-relative destination path. Null for `delete_file`. Ordinary in-file edits use the same old and new path. |
| `old_span` | two integers or null | For `replace` and `delete`, a 1-based inclusive span in old source. For instance, `[41, 43]` selects three lines. |
| `insertion_anchor` | integer or null | For `insert`, the boundary after old line `b`. Anchor `0` means before old line 1. |
| `symbol` | string or null | Qualified Python owner when available. A `.<module>` suffix marks module scope. |
| `symbol_mask` | boolean | True when a symbol is available for this target. The scorer omits symbol credit for any gold file that contains a target with a missing symbol. |

Whole-file operations use paths with null line coordinates. A synthetic `replace` target might use `demo/helpers.py` for both paths, `demo.helpers.format_title` for the symbol, `true` for `symbol_mask`, `[41, 43]` for `old_span`, and `null` for `insertion_anchor`. This covers three old-source lines. The original checkout contains a real `new_file` example in `local-instance/INSTANCE_CARD.md`.

## Composition and splits

![Three charts showing eligible tasks by repository, reference edits by operation, and the distribution of edit targets per task](patchpoint-dataset-charts.png)

Of the 127 eligible tasks, 43 have one edit target. The median is three targets per task, and the maximum is 69.

The [dataset profile](dataset-profile.json) adds the exact count distributions and per-split label coverage. Of the 127 eligible tasks, 91 have targets in a single file. The training split contains 595 edit targets, validation contains 26, and test contains 252. Across the splits, 771 of 873 targets carry a symbol label.

| Repository | Registered | Eligible | Stage 1 split |
| --- | ---: | ---: | --- |
| `fastapi/fastapi` | 67 | 66 | Train |
| `encode/httpx` | 1 | 1 | Train |
| `psf/requests` | 13 | 13 | Validation |
| `Textualize/rich` | 48 | 47 | Test |
| **Total** | **129** | **127** | **67 train, 13 validation, 47 test** |

All 129 solution patches parsed. One FastAPI task and one Rich task were excluded with `ambiguous_full_file_removal`. The 127 eligible labels contain 873 targets.

| Operation | Targets | Targets with a symbol |
| --- | ---: | ---: |
| `replace` | 461 | 461 |
| `insert` | 306 | 230 |
| `delete` | 80 | 80 |
| `new_file` | 26 | 0 |
| **Total** | **873** | **771** |

The v12 notebook adds a seeded FastAPI holdout of 7 from the Stage 1 train split. That leaves 60 fitting tasks, which comprise 59 FastAPI and 1 HTTPX. The 13 Requests tasks remain the transfer-validation cohort. The 47 Rich tasks stay assigned to the Stage 1 test split. These are project splits of the competition training data.

## How the Gym uses the data

```mermaid
flowchart TD
    T["Model-facing issue row"] --> E["Read-only localization environment"]
    A["Task snapshot and retrieval indexes"] --> E
    E --> P["Evidence-backed file, symbol, and edit prediction"]
    P --> S["Private scorer"]
    G["Reference edit targets"] --> S
    S --> M["File, symbol, and edit F1"]
```

For an independent rollout, give the agent the task fields and the authorized repository tools. The scorer reads matching private labels separately. The training teacher may use fitting labels to select and verify demonstrations. File and symbol credit use exact identifiers. Edit credit also accounts for span overlap and insertion-anchor distance. These scores measure localization against a reference diff. Kaggle's official competition score evaluates submitted repair patches by running tests. [Competition evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview)

## Known limitations

- The excerpt is title-only for 126 of 129 tasks. Some changes will be underspecified from the task text.
- Coverage is concentrated in four Python repositories. The training split has only one HTTPX task.
- Gold targets describe the selected reference patch. Another valid implementation can change different code.
- The cross-split audit reported zero flags using patch, title, PR link, and changed-token similarity heuristics. Semantic duplicates can escape those checks.
- The Stage 1 archive contains reference labels and split bookkeeping. Rollouts, teacher traces, model weights, snapshots, graphs, embeddings, and dependency wheels live outside that archive.
- Keep evaluation labels and traces out of policy observations. Review the [competition rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules) and upstream permissions before broader sharing.

Implementation references include the [Stage 1 builder](../source/localization_training/build_dataset.py), the [snapshot loader](../source/localization_training/snapshots.py), the [Gym dataset loader](../source/localization_gym_fixed/env.py), and the [private scorer](../source/localization_gym_fixed/private_scorer.py).

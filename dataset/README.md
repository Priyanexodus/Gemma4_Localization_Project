# PatchPoint dataset

Code-localization data for the Gemma 4 E4B research project. A task pairs an issue excerpt and an upstream repository commit with one or more reference edit locations for private scoring.

Download the Stage 1 dataset records from [PatchPoint on Kaggle](https://www.kaggle.com/datasets/priyanexodus/local-rl-gemma).

| File | What it contains |
| --- | --- |
| [DATA_CARD.md](DATA_CARD.md) | Provenance, archive inventory, schemas, split counts, limitations, and three diagrams |
| [patchpoint-dataset-charts.png](patchpoint-dataset-charts.png) | Three charts showing repository coverage, edit operations, and edit targets per task |
| [dataset-profile.json](dataset-profile.json) | Additional aggregate data by repository and split, including symbol coverage and distributions of target counts and affected files |

## Downloaded file layout

- `summary.json` records the build version, counts, and exclusions.
- `public/tasks.jsonl` contains issue excerpts and repository revisions.
- `private/labels.jsonl`, `private/task_status.jsonl`, and `private/split_flags.jsonl` contain reference labels, eligibility records, and duplicate candidates.
- The `private/splits/` directory contains one list of eligible task IDs per split.

Join task inputs, labels, and status by `task_id`. See the [Stage 1 build guide](../source/localization_training/README.md) for the compiler.

## Files in the original checkout

The Git-ignored `stage1/` directory contains the eight files extracted from `local/dataset/localization_stage1_dataset.zip`. The worked example with its exact reference label is in `local-instance/INSTANCE_CARD.md`. The derived `local-analysis/task-profile.jsonl` adds eligibility, excerpt length, target and affected-file counts, available symbols, and operation counts. Join it by `task_id`. Excluded tasks have an `exclusion_reason` and null label-derived fields.

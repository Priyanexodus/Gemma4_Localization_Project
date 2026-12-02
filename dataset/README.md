# PatchPoint dataset

Code-localization data for the Gemma 4 E4B research project. A task pairs an issue excerpt and an upstream repository commit with one or more reference edit locations for private scoring.

| File | What it contains |
| --- | --- |
| [DATA_CARD.md](DATA_CARD.md) | Provenance, archive inventory, schemas, split counts, limitations, and three diagrams |
| [KAGGLE_METADATA.md](KAGGLE_METADATA.md) | Copy-ready Kaggle subtitle, description, file descriptions, and field choices |
| [patchpoint-dataset-charts.png](patchpoint-dataset-charts.png) | Three charts showing repository coverage, edit operations, and edit targets per task |
| [dataset-cover-image.png](dataset-cover-image.png) | Cover image for the Kaggle listing |
| [dataset-profile.json](dataset-profile.json) | Additional aggregate data by repository and split, including symbol coverage and distributions of target counts and affected files |
| [Stage 1 build summary](stage1/summary.json) | Entry point for the eight original files extracted under `stage1/` |
| [INSTANCE_CARD.md](local-instance/INSTANCE_CARD.md) | Real worked example from Stage 1, including the exact task, label, status, and split rows. Available in this local checkout and ignored by Git. |
| [task-profile.jsonl](local-analysis/task-profile.jsonl) | One derived record per task with excerpt length, eligibility, target count, affected-file count, available symbols, and operation counts |

## Local dataset files

- [Task inputs](stage1/public/tasks.jsonl) contains issue excerpts and repository revisions.
- [Reference labels](stage1/private/labels.jsonl), [task status](stage1/private/task_status.jsonl), and [duplicate candidates](stage1/private/split_flags.jsonl) contain label and validation records.
- The [train](stage1/private/splits/train.jsonl), [validation](stage1/private/splits/validation.jsonl), and [test](stage1/private/splits/test.jsonl) lists record eligible task IDs.

The original files match the [Stage 1 ZIP](../local/dataset/localization_stage1_dataset.zip) byte for byte. Join task inputs, labels, status, and the task profile by `task_id`. For an excluded task, the profile gives an `exclusion_reason` and uses null for label-derived fields. Its `target_file_count` counts distinct reference paths, using the new path for file creation and the old path for existing-file edits.

`stage1/`, `local-analysis/`, and `local-instance/` are kept in this checkout and ignored by Git. The derived aggregate profile contains counts without task IDs or label rows. See the [Stage 1 build guide](../source/localization_training/README.md) for the compiler and the [Kaggle listing](https://www.kaggle.com/datasets/priyanexodus/local-rl-gemma) for dataset access.

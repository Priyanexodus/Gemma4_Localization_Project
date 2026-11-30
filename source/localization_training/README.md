# Stage 1 · Build the localization dataset on CPU

Import `01_build_localization_dataset_CPU.ipynb` into Kaggle, attach the Gemma 4 Developer Agent competition data, choose **Accelerator → None**, and run all cells. The notebook contains the compiler and its tests. It needs Python 3.10+ and Git. It uses the mount shown in the sample screenshot, `/kaggle/input/competitions/gemma-4-developer-agent`. Override `DATA_DIR` in the first code cell for another mount. This stage needs only the task registry and base snapshots.

Download `/kaggle/working/localization_stage1_dataset.zip` and open `summary.json`. The archive contains private evaluation data. For the later Gym, give the policy access only to public task records and the approved read-only base assets. Keep the input registry, label cache and private output outside its tool roots.

## What the build produces

| File | Contents |
|---|---|
| `public/tasks.jsonl` | One allowlisted record per input task, including tasks awaiting a snapshot. Fields are task ID, repository, base commit and issue excerpt. |
| `private/labels.jsonl` | Only successfully compiled reference edits, with old spans, insertion boundaries, qualified Python symbols and symbol-availability masks. |
| `private/task_status.jsonl` | One row per task with its split, eligibility and a reason for exclusion where applicable. |
| `private/splits/*.jsonl` | Verified, eligible task IDs for train, validation and test. Join to public and private data by task ID. |
| `private/split_flags.jsonl` | Cross-split duplicate candidates that need review. |
| `summary.json` | Input digest, compiler version, stage counts, exclusions, split sizes and label operation totals. |

**Read the counts in order.** Registered counts task records. Parsed counts syntactically valid patches. Verified labels additionally require base identity and consistent old-source context. Eligible excludes any held-back cross-split duplicate candidates. A zero eligible count means the archive is diagnostic. Review exclusions and verify the relevant snapshots on CPU before moving on.

## Local execution

From the project root, use a fresh output directory for each build. The build publishes it only after all rows have been accounted for.

```text
python -m unittest discover -s localization_training -p test_dataset.py -v
python localization_training/build_dataset.py --input sample --output stage1_local_run
```

The default private label cache is a sibling of the output. Repeated builds reuse labels keyed by task, repository, commit, compiler version, patch and touched source content.

## Dataset decisions

- The source registry contains PR descriptions, some with resolutions or AI transcripts. The public issue defaults to its title plus explicitly marked problem or behavior sections. Unstructured bodies, hints, solution patches and test patches are omitted. Titles alone can underspecify issues. Inspect a sample of excerpts before using model scores to make training decisions.
- Keep all paths in the reference solution patch, including test files, scripts, docs and non-Python files. The separate test patch is never a source of labels. Test-only solution patches have a flag. Unavailable symbols keep their file and operation labels.
- Spans are 1-based and inclusive. Insertions use a boundary after old line b, including 0. At file edges or between different owners the symbol is masked. A new path in a plain diff qualifies as a new file only when absent from the validated base with an insertion at 0. A full plain deletion without reliable file-operation metadata is quarantined. Unsupported encodings, binary data and unsupported Git metadata are reported.
- Lookup supports extracted Git repositories and `.tgz`, `.tar.gz`, or `.tar` snapshots named by task ID, repository basename plus commit, or full commit. Extracted Git trees are read by commit object. Archives use embedded Git HEAD/refs or a Git archive commit comment and validate old hunk text and ranges. For a metadata-free archive, an independently trusted `snapshot_sha256.json` beside the registry may map a task ID to `{"base_commit": "...", "sha256": "..."}`. Generating that mapping from an unidentified archive cannot establish provenance.
- Default validation holds out `psf/requests`. Test holds out `Textualize/rich`. FastAPI and HTTPX go to train. This is a repository generalization experiment. The resulting 68 registered training tasks are unrelated to the historical 68-task failure cohort. The CLI supports different holdout repositories. Keep these choices fixed before model evaluation. The cross-split audit checks exact normalized titles and patches, shared PR links, and similar changed-token shingles. It is a heuristic and cannot detect all semantic duplicates.
- Graphs, embeddings and wheels are inputs to later work. Stage 1 never loads model weights, creates embeddings, generates rollouts or fits an adapter.

## Next milestone

After reviewing verified coverage and exclusions, implement and test the six read-only Gym actions against matching snapshots and indexes on CPU. A scripted search/read/submit episode and the private reward tests precede any GPU baseline, SFT or GRPO session.

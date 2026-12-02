# Gemma 4 E4B code localization

This project investigates training a Gemma 4 E4B adapter to locate relevant files, symbols and edit lines using a read-only repository tool environment. It includes a teacher, supervised fine-tuning, evaluation and an opt-in GRPO phase.

**Dataset** · [PatchPoint on Kaggle](https://www.kaggle.com/datasets/priyanexodus/local-rl-gemma)

## Start here

| What you want to understand | Where to start |
| --- | --- |
| Task records, reference labels, and splits | [PatchPoint data card](dataset/DATA_CARD.md) |
| The six tools, episode flow, and reward calculation | [Gym environment and rewards](docs/ENVIRONMENT_AND_REWARDS.md) |
| The prompts, tool-call examples, and submission prefix | [Localization Gym prompts](docs/PROMPTS.md) |
| What the adapter trains and how checkpoints are selected | [Rank-128 adapter guide](docs/RANK_128_ADAPTER.md) |
| Why these design choices were made | [Literature analysis](docs/LITERATURE_ANALYSIS.md) |
| What the pilot showed and what v12 still needs to verify | [Experiment record](docs/EXPERIMENT.md) |

## Run a local smoke test

From the repository root, run the Gym fixture tests with Python 3.10 or later and Git. They use a generated repository and run on CPU without model weights or Kaggle inputs.

```sh
python -m unittest discover -s source -p test_gym.py
```

## Run the v12 notebook on Kaggle

1. Import the [v12 light notebook](notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb).
2. Obtain the v12 runtime bundle from the project maintainer if you do not already have it. Upload `Gemma4_E4B_v12_Kaggle_Assets.zip` as a private Kaggle dataset and attach it. The setup cell looks for `gemma_e4b_v12_assets.bin` and verifies its SHA-256. The PatchPoint listing above provides the Stage 1 dataset records. The runtime bundle packages the Gym code and Stage 1 archive together and is excluded from Git.
3. Attach the Gemma 4 E4B Instruct model, competition snapshots, graphs and embeddings, and the offline wheelhouse. Set `E4B_MODEL`, `LOCALIZATION_ASSETS`, `E4B_WHEELHOUSE`, or `E4B_ASSET_BUNDLE` before setup if the inputs use different paths. To evaluate the earlier adapter in Phase 2, attach it and set `E4B_PREVIOUS_ADAPTER` to its directory.
4. Select a GPU and run through Phase 6 for supervised training and validation. The light notebook starts with a fresh rank-128 adapter and defaults to 30 exploration calls. Set `E4B_CALLS` to 6 or 10 for a smaller budget.
5. Review `sft_validation.json` and the fitting submission probes in the run directory. Phase 7 enables GRPO only when explicitly selected and when the FastAPI holdout has at least one positive edit.

## Repository map

| Location | Contents |
| --- | --- |
| [`dataset/`](dataset/README.md) | Data card, charts, aggregate profile, and file inventory |
| [`source/localization_gym_fixed/`](source/localization_gym_fixed/README.md) | Gym, scorer, training CLI, and tests. The Kaggle notebook executes its own packaged Gym copy. |
| [`source/localization_training/`](source/localization_training/README.md) | Stage 1 label compiler and dataset tests |
| [`diagnostics/`](diagnostics/) | Fitting-issue submission diagnostic |
| [`docs/`](docs/) | Design, provenance, experiments, and historical troubleshooting |
| `local/` | Earlier adapter, Stage 1 archive, and private run artifacts available in the original checkout |

The v12 notebook passed local CPU contract checks. Its full GPU training outcome and held-out improvement remain unverified. See the [experiment record](docs/EXPERIMENT.md).

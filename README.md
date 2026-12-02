# Gemma 4 E4B code localization

This project investigates training a Gemma 4 E4B adapter to locate relevant files, symbols and edit lines using a read-only repository tool environment. It includes a teacher, supervised fine-tuning, evaluation and an opt-in GRPO phase.

## Start on Kaggle

1. Import `notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb`.
2. Upload `assets/Gemma4_E4B_v12_Kaggle_Assets.zip` as a private Kaggle dataset and attach it. Setup checks the SHA-256 of the extracted asset.
3. Attach the Gemma 4 E4B Instruct base model, competition snapshots, graphs and embeddings, offline wheelhouse, and the previous adapter if comparing against it. Configure paths in the notebook if mounts differ.
4. Select a GPU and execute the cells in order through Phase 6. The light notebook defaults to 30 exploration calls and a fresh rank-128 adapter. Set `E4B_CALLS` to 6 or 10 to use a smaller budget. Phase 2 compares the previous adapter when found.
5. Inspect the fitting submission probes and held-out evaluation before opting into GRPO.

The asset ZIP and full notebook include the Stage 1 dataset and are excluded from Git pending redistribution review. The model, competition assets and external wheels are separate Kaggle inputs. The saved epoch-1 adapter is in `local/run_v4/ADAPTER` for local recovery. See `docs/EXPERIMENT.md` for results and limitations.

## Directory guide

- `notebooks/` contains the lightweight notebook and the full v12 notebook.
- `assets/` contains the Kaggle dataset upload for the lightweight notebook.
- `source/` contains the available gym and dataset-building source. The notebook runs its packaged gym copy, which is the authoritative code for that run.
- `diagnostics/` contains the earlier fitting-issue submission diagnostic.
- `docs/` contains the [Gym environment and reward reference](docs/ENVIRONMENT_AND_REWARDS.md), [rank-128 adapter guide](docs/RANK_128_ADAPTER.md), [literature analysis](docs/LITERATURE_ANALYSIS.md), the experiment record, and earlier project documents.
- [Dataset directory](dataset/README.md) contains the Stage 1 records, data card, charts, and Kaggle listing copy.
- `local/` contains the previous adapter, private traces and Stage 1 dataset. It is excluded from Git.

The v12 notebook passed local CPU contracts. GPU training and held-out improvement for v12 remain to be measured. Run artifacts can contain private labels and traces. Review their provenance and permissions before sharing.

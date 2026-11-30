# Gemma 4 E4B localization gym

Open `Gemma4_E4B_Localization_Gym.ipynb` on Kaggle. The notebook includes the gym source and your Stage 1 dataset. Attach the official wheelhouse (or `wheel_gemma.zip`) and the matching repository assets. The default run audits the dataset, checks the six actions on a fixture and replays the real FastAPI episode. The optional training cell needs a local Hugging Face E4B instruction checkpoint compatible with NF4 training, CUDA, PEFT, bitsandbytes and accelerate.

## Repository interface

The host opens a fresh SWE-gemma 0.2.11 context per rollout. Four actions delegate to its bound functions. Semantic search uses the official symbol/embedding lookup. Neighbor and induced-subgraph calls use the official graph. File reads use the official range reader over a transport that copies only committed blobs. The gym supplies literal tracked-file search and evidence-validated submission. The upstream base commit identifies the indexes. The archive HEAD recorded by Stage 1 identifies the source blobs. The policy sees the curated public issue and bounded evidence. Private patches, scores, PR metadata and labels stay outside its prompt.

## Local entry points

From the package parent, set `LOCALIZATION_ASSETS` to the directory containing `snapshots`, `graphs` and `embeddings`. For the provided real sample use `resources/fastapi_15745`. Install the supplied host wheel in its compatible Python environment.

```sh
python -m localization_gym audit
python -m unittest localization_gym.test_gym -v
python -m unittest localization_gym.test_official localization_gym.test_training -v
python -m localization_gym.smoke
```

Run model experiments with a full asset mount and one new output directory per command. The following commands use POSIX shell syntax. Set MODEL to the local E4B checkpoint path first.

```sh
python -m localization_gym combined --output runs/retrieval
python -m localization_gym evaluate --model "$MODEL" --output runs/base
python -m localization_gym sft --model "$MODEL" --output runs/sft
python -m localization_gym evaluate --model "$MODEL" --adapter runs/sft/adapter --output runs/sft-validation
python -m localization_gym grpo --model "$MODEL" --adapter runs/sft/adapter --discovery 0 --output runs/terminal
python -m localization_gym grpo --model "$MODEL" --adapter runs/sft/adapter --discovery 0.15 --output runs/shaped
python -m localization_gym action --model "$MODEL" --adapter runs/sft/adapter --discovery 0.15 --output runs/action
```

Each RL arm starts from the same SFT checkpoint. Evaluate its selected adapter with the same held-out tasks, decoding settings and budgets. Use `--tasks` or `--task-id` for a bounded run. Training defaults to 67 eligible training issues. Evaluation defaults to 13 validation issues, with 47 test issues reserved for final evaluation. Two of the 129 registered tasks were excluded during label compilation. Only training steps write adapter weights. Group rollouts log exact prompt/action IDs, sampling log probabilities and private per-step rewards in the output directory.

## Validation and interpretation

The six-action real-data control is deliberately scripted to submit the first visible declaration line of a candidate method. It tests repository navigation, source evidence, termination and scoring. Its trace is in `fastapi_15745_smoke.json`. The task has 43 raw edit targets and a 12-location default submission cap. The control submitted line 1578 of `fastapi/routing.py`, earned file F1 of 0.40, symbol and edit F1 of 0, and terminal quality of 0.10.

Local validation exercised the actual wheel functions and SWE-gemma context with a read-only Git transport. The Windows test process isolated optional ADK sandbox imports and used an in-memory cache substitute. The Kaggle notebook uses normal wheel imports. CPU tensor tests exercised SFT and both GRPO credit modes on a small frozen-base model. Full E4B GPU training, memory fit, held-out model scores and the experimental ablations remain unmeasured.

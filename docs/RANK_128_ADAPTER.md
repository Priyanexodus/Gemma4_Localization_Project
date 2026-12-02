# Rank-128 Gemma 4 E4B localization adapter

The adapter trains Gemma 4 E4B to search a repository, inspect relevant source, and submit evidence-backed edit locations. The base model stays frozen. The v12 notebook starts supervised fine-tuning (SFT) with a fresh rank-128 LoRA adapter. The saved rank-128 checkpoint in `local/run_v4/ADAPTER/` is from the earlier SFT pilot. [v12 notebook](../notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb) · [Experiment record](EXPERIMENT.md)

## 1. What rank 128 means

A LoRA adapter adds a low-rank update to each selected weight matrix. For a projection with frozen weight $W \in \mathbb{R}^{d_{out}\times d_{in}}$, the adapter learns $A \in \mathbb{R}^{r\times d_{in}}$ and $B \in \mathbb{R}^{d_{out}\times r}$. The effective weight is

$$W_{\mathrm{effective}} = W + \frac{\alpha}{r}BA.$$

Here, **$r = 128$** is the dimension between the two adapter matrices, and **$\alpha = 256$** gives a scale of **2**. Each projection adds $r(d_{in}+d_{out})$ trainable parameters. The notebook checks that every fresh `lora_B` matrix is zero, so the adapter's initial contribution is zero. [Literature analysis](LITERATURE_ANALYSIS.md) · [Model loader in the v12 notebook](../notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb)

## 2. Configuration and trainable weights

| Setting | v12 configuration |
| --- | --- |
| Base model | Gemma 4 E4B Instruct, loaded from the local checkpoint configured by `E4B_MODEL` |
| Base quantization | 4-bit NF4 with double quantization for eligible base weights |
| Compute dtype | BF16 when every visible GPU supports it, otherwise FP16 |
| LoRA target modules | Existing `q_proj`, `k_proj`, `v_proj`, and `o_proj` modules in the language model |
| Adapter rank and scale | Rank 128, alpha 256, standard scaling $\alpha/r=2$ |
| LoRA dropout and bias | Dropout 0.0, bias set to `none` |
| Trainable parameters | LoRA tensors only. The loader checks this before training. |
| Memory handling | Whole decoder layers are placed across the visible GPUs. The tied token embeddings, output head, and per-layer input embeddings and projections share GPU 0. The notebook keeps frozen weights in their loaded dtypes and enables non-reentrant gradient checkpointing. |

The saved pilot's adapter covers **132 projections** and contains **72,613,888 trainable parameters**. The 132 targets are 42 query, 24 key, 24 value, and 42 output projections. These counts were verified from the saved adapter config and tensor headers. The safetensors file contains 264 FP32 tensors, two per projection, and occupies **277.0 MiB**. Base quantization and adapter storage are tracked separately. End-to-end training memory also includes the loaded base model, activations, gradients, and optimizer state. The recorded pilot ran on four NVIDIA L4 GPUs. Single-GPU training capacity remains unverified by this project record. [Experiment record](EXPERIMENT.md)

## 3. How the adapter is trained and selected

1. **Verify the training path.** The notebook loads a fresh adapter, takes one supervised update on a teacher action, and checks the loss, gradient norm, and weight change. It restores the initial weights after the probe.
2. **Compare a previous checkpoint when attached.** Set `E4B_PREVIOUS_ADAPTER` to the directory containing `adapter_config.json` and `adapter_model.safetensors`. The notebook checks the rank, alpha, and weight keys, runs the comparison, then restores the fresh initialization for SFT.
3. **Train on teacher demonstrations.** SFT uses teacher action tokens and preference terms for selected recovery and submission alternatives. The default is one epoch, with AdamW, an initial learning rate of `5e-5`, and cosine decay.
4. **Select and validate.** The notebook saves each epoch's adapter and selects by FastAPI holdout Edit F1 first. It reloads the selected adapter and reports transfer on Requests. Fitting probes help explain behavior before and after SFT.
5. **Optionally run GRPO.** GRPO is off by default. If enabled, the selected SFT checkpoint must have at least one positive edit on the FastAPI holdout. The optimizer updates the same adapter using terminal Edit F1. The default RL learning rate is `1e-5`, with a KL coefficient of `0.01` and four rollouts per fitting issue.

The Gym's evidence rules, reward components, cohort definitions, and logs are documented separately. [Environment and rewards](ENVIRONMENT_AND_REWARDS.md) · [v12 notebook](../notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb)

## 4. Saved checkpoint and pilot evidence

| Item | Verified detail |
| --- | --- |
| Local recovery | `local/run_v4/ADAPTER/` contains the PEFT configuration and learned adapter tensors. Load them with the compatible Gemma 4 E4B Instruct base checkpoint and tokenizer. |
| Checkpoint identity | The saved weight file's SHA-256 matches the earlier pilot's `sft-epoch-1` record. |
| New checkpoints | v12 writes each checkpoint to a directory under its run folder, stores the adapter in safetensors format, and logs the weights' SHA-256. Reload compares the tensor keys and verifies exact tensor restoration. |
| Pilot optimization | One epoch ran for 221 SFT updates. The fitting probe's mean token negative log-likelihood fell from 0.6549 to 0.1653 on 12 examples drawn from the fitting buffer. |
| Held-out FastAPI | 0 of 7 issues earned positive edit credit after SFT. |
| Requests transfer | 1 of 13 issues earned positive edit credit. Mean Edit F1 was 0.0769. The incomplete Requests baseline prevents a full paired comparison. |

The fitting probe shows that the pilot learned to assign higher probability to the demonstrated tool actions. Held-out performance measures whether that behavior transfers when the model searches and submits on its own. The saved checkpoint represents the earlier SFT pilot. The v12 GPU training outcome and held-out gains remain unverified. [Experiment record](EXPERIMENT.md)

## 5. What the rank choice establishes

Rank 128 is the configuration used by the saved pilot and the v12 notebook. Its effect on localization quality has yet to be isolated in a controlled rank comparison. For the same 132 projections, trainable parameter count scales linearly with rank.

| Rank | Trainable parameters on the same projections |
| ---: | ---: |
| 32 | 18,153,472 |
| 64 | 36,306,944 |
| 128 | 72,613,888 |

The 32 and 64 rows are calculated counts. A rank comparison can keep $\alpha/r$ at 2 and hold the base checkpoint, fitting examples, target projections, held-out tasks, and rollout budgets fixed. Compare Edit F1, positive-edit count, and peak GPU memory under those controls.

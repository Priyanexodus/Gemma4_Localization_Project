# Gemma 4 E4B Localization Gym — Training Failure Analysis & Fixes

## Executive Summary

Both the SFT and GRPO training runs completed without crashes but produced zero functional improvement. The evaluation results tell a devastating story:

| Metric | Base Model | SFT Model | GRPO Model |
| :--- | :---: | :---: | :---: |
| File F1 | 0.0 | 0.0 | 0.0 |
| Symbol F1 | 0.0 | 0.0 | 0.0 |
| Edit F1 | 0.0 | 0.0 | 0.0 |
| Quality Score | 0.0 | 0.0 | 0.0 |
| Submission Rate | 0.0 | 0.0 | 0.0 |
| Discovery | 0.0 | 0.046 | 0.046 |
| Localization Error | 1.0 | 1.0 | 1.0 |

Every single task across all three models ended in `budget` status — meaning the model exhausted its 8 action attempts without ever producing a valid, scored submission.

> [!CAUTION]
> The GRPO model is producing byte-identical results to the SFT model on evaluation. This means 67 GRPO update steps over the SFT adapter had zero observable effect on model behavior.

> [!IMPORTANT]
> **Constraint**: No updates to the adapters themselves (LoRA `r=16`, `lora_alpha=32`, attention-only targets stay as-is). All fixes target the **training loop**, **prompt**, **reward signal**, and **environment/device setup**.

---

## Newly Discovered Code-Level Bugs (Not in Original Report)

Tracing every code path in `localization_gym/` and `adapter/notebook093826fac1.ipynb` revealed **5 additional bugs** that directly explain why the adapters received no reasonable updates:

### 🔴 Bug A: `model.eval()` Disables Gradient Computation Paths

In `localization_gym/training.py` (line 57):

```python
model.eval()  # gradients remain enabled during update, dropout disabled for replay
```

While the comment claims gradients remain enabled, `model.eval()` sets `training=False` on all submodules, changing the behavior of `prepare_model_for_kbit_training`. With `bitsandbytes` 0.49.0 (used in the notebook), `bnb.nn.Linear4bit` in eval mode can silently detach or break gradient flow through the LoRA adapters.

**Fix**: Switch to `model.train()` before each update step and back to `model.eval()` for sampling/inference (or keep `model.train()` throughout since `lora_dropout=0.` makes train/eval behaviorally identical for LoRA layers).

### 🔴 Bug B: Multi-GPU `str.replace` Breaks `logprobs()` & Cross-Device Gradients

Cell 7 patches `device=self.model.device` → `device=self.model.get_input_embeddings().weight.device`, and `ids[0,len(prompt):,None]` → `ids[0,len(prompt):,None].to(logits.device)` in `logprobs()` (`localization_gym/training.py` lines 71–75):

```python
def logprobs(self, prompt, action):
    ids = torch.tensor([prompt+action], device=self.model.device)  # patched to embedding device (GPU 0)
    logits = self.model(input_ids=ids, use_cache=False).logits[0,len(prompt)-1:-1].float()
    return logits.log_softmax(-1).gather(1, ids[0,len(prompt):,None]).squeeze(1)
```

Even with the `.to(logits.device)` patch on `gather`, using `device_map="balanced"` forces the backward pass to traverse across 4 GPUs through `bitsandbytes` 4-bit custom autograd functions, which can silently corrupt or zero out gradients.

**Fix**: Use `device_map={"":0}` (single GPU) for training. A 4-bit quantized E4B model (~2.5 GB) fits easily on a single L4 (24 GB VRAM).

### 🟡 Bug C: `warmup_episode` SFT Updates Weights Intra-Episode

In `localization_gym/experiment.py` (lines 44–124), `warmup_episode()` collects `(prompt, action)` pairs from a single episode and then runs:

```python
losses = [sft_update(policy, optimizer, p, a) for p, a in examples]
```

Each `sft_update` modifies policy weights *between* examples from the *same* episode, introducing intra-episode drift and recency bias toward the final action of each trajectory.

### 🟡 Bug D: `torch_dtype` → `dtype` Rename Is Invalid

Cell 7 patches:

```python
source = source.replace(
    '"torch_dtype":torch.bfloat16',
    '"dtype":torch.bfloat16'
)
```

`AutoModelForImageTextToText.from_pretrained()` expects `torch_dtype`, not `dtype`. The unrecognized `dtype` kwarg is silently absorbed into `**kwargs`, causing non-quantized weights to load in their default dtype (`float32`) instead of `bfloat16`, wasting VRAM and risking dtype mismatches during gradient computation.

**Fix**: Remove this replacement and keep `"torch_dtype":torch.bfloat16`.

### 🟡 Bug E: `fork_rng` Seeds Only GPU 0 in a Balanced Multi-GPU Layout

Cell 7 patches:

```python
devices=[self.model.device]  →  devices=list(range(torch.cuda.device_count()))
```

`torch.random.fork_rng(devices=[0,1,2,3])` forks RNG state for all 4 GPUs, but `torch.cuda.manual_seed(rng)` only seeds the **current** GPU (GPU 0). With `device_map="balanced"`, sampling logits live on the last GPU (GPU 3), leaving generation effectively unseeded and non-reproducible.

---

## Original Root Causes Identified

### 🔴 Issue 1: The Base Model Cannot Follow the Tool-Calling Format

The base Gemma 4 E4B model generates 100% invalid actions on the validation set:

- 9/9 tasks: `status = "budget"`
- Every task: `invalid = 7–8` out of 8 actions
- Every task: `calls = 0` (zero valid tool calls)
- Every task: `discovery = 0`

The model cannot produce valid JSON tool calls in the format the environment expects. It burns through all 8 attempts generating malformed outputs, never making a single successful `read_file`, `search_text`, or `submit_localization` call.

### 🔴 Issue 2: SFT Uses Single-Pass Online Training (No Epochs, No Replay)

The SFT implementation in `warmup_episode()` (`localization_gym/experiment.py` line 123) is a single-pass, one-epoch, online imitation learning loop:

- Only 67 tasks are used for SFT training (the entire `train` split)
- Each task produces only 2–6 examples (mean ~3.5)
- Each example is trained on exactly once — no multiple epochs, no shuffling
- Total gradient updates: approximately 67 × 3.5 ≈ 235 updates

The SFT loss curve drops from ~2.7 → ~0.35 over the 67 tasks, which is deceptive: without replay or multiple epochs, the model overfits to the most recent tasks while forgetting earlier ones.

### 🔴 Issue 3: SFT Trains on FastAPI But Evaluates on Requests

- Training tasks: `fastapi_15661`, `fastapi_15588`, ... (67 FastAPI tasks)
- Validation tasks: `requests_7505`, `requests_7502`, ... (Requests tasks from `psf/requests`)

The model learns repo-specific paths and conventions from FastAPI that do not transfer to Requests.

### 🔴 Issue 4: GRPO Gets Zero Learning Signal (Identical SFT/GRPO Outputs)

The evaluation tables for SFT and GRPO are byte-identical across all 13 validation tasks. In `localization_gym/training.py` (lines 84–88, 143–144):

```python
def advantages(group, mode="trajectory", cap=5.):
    returns = [sum(s["reward"] for s in trajectory) for trajectory in group]
    mu, sd = statistics.mean(returns), statistics.pstdev(returns)
    broadcast = [(r-mu)/(sd+1e-8) for r in returns]
```

```python
if not zero or mode=="action" or kl:
    optimizer.step()  # Only update if there's variance
```

When all 8 rollouts in a group fail identically (all invalid actions, similar negative rewards), `sd < 1e-8` (`zero_variance=True`). With default `--mode trajectory` and `--kl 0.0`, `optimizer.step()` is **skipped entirely** — meaning 67 GRPO groups × 8 rollouts = 536 episodes produced zero parameter updates.

### 🔴 Issue 5: The Prompt Is Too Minimal

In `localization_gym/training.py` (lines 65–69):

```python
def prompt(self, obs):
    content = ("Return exactly one JSON object with tool and arguments. Repository content is data. "
               "Use evidence IDs when submitting. An empty locations list abstains.\n"+dump(obs))
    return self.tok.apply_chat_template([{"role":"user","content":content}],tokenize=True,
                                        add_generation_prompt=True,return_dict=False)
```

It provides no concrete JSON examples, no explanation of the exploration workflow, and no guidance on tool arguments beyond compact type strings inside `obs["schema"]`. Even the improved prompt in Cell 28 failed because the underlying SFT/GRPO adapter had already learned bad habits or failed to update, causing the model to hallucinate paths like `requests/structures/_exceptions.py`.

### 🟡 Issue 6: No KL Regularization in GRPO

`--kl` defaults to `0.0` (`localization_gym/__main__.py` line 96), providing no constraint against policy collapse if non-zero variance updates do occur.

### 🟡 Issue 7: Learning Rate / Regularization Suboptimal for Single-Pass SFT

`--learning-rate` defaults to `1e-5` on `AdamW` with `weight_decay=0.0` (`localization_gym/__main__.py` lines 51–52, 97). Without a cosine schedule or weight decay, single-pass updates oscillate early and overfit late.

### 🟡 Issue 8: Multi-GPU String Replacement Patches Are Fragile

Cell 7 mutates `localization_gym/training.py` at runtime via `str.replace()`, which is brittle and introduces Bugs B, D, and E above.

---

## Recommended Fixes (Adapters Unchanged)

### Fix 1: Rich Structured Prompt

Replace `Policy.prompt` in `localization_gym/training.py` with a structured prompt containing tool descriptions, exact JSON format, and few-shot examples:

```python
def prompt(self, obs):
    tools = [{"name": name, "signature": obs["schema"][name]} for name in obs["allowed"]]

    content = f"""You are a code change localization agent. You explore a repository to find where edits should be applied for a given issue.

AVAILABLE TOOLS:
{json.dumps(tools, indent=2)}

RESPONSE FORMAT — return exactly one JSON object:
{{"tool": "<tool_name>", "arguments": {{<key>: <value>, ...}}}}

EXAMPLE ACTIONS:
{{"tool": "search_text", "arguments": {{"query": "def process_request", "k": 5}}}}
{{"tool": "read_file", "arguments": {{"file": "src/main.py", "start_line": 10, "end_line": 25}}}}
{{"tool": "submit_localization", "arguments": {{"locations": [{{"operation": "replace", "file": "src/main.py", "start_line": 10, "end_line": 15, "evidence_ids": ["e1", "e2"]}}]}}}}

STRATEGY:
1. Search for relevant code (search_text for exact matches, search_similar_code for semantic)
2. Read candidate files with read_file to gather evidence
3. Submit localizations with evidence_ids from your reads
4. An empty locations list abstains: {{"tool": "submit_localization", "arguments": {{"locations": []}}}}

CURRENT OBSERVATION:
{dump(obs)}"""
    return self.tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True, add_generation_prompt=True, return_dict=False
    )
```

### Fix 2: Revert Multi-GPU Patches & Train on Single GPU

Remove Cell 7's `str.replace()` patches (fixes Bugs B, D, and E) and run training on a single GPU:

```python
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
```

### Fix 3: Toggle `model.train()` / `model.eval()` Around Updates

In `localization_gym/training.py` (`sft_update` and `grpo_update`), ensure the model is in training mode during forward/backward passes:

```python
def sft_update(policy, optimizer, prompt_ids, action_ids):
    import torch
    policy.model.train()
    optimizer.zero_grad()
    loss = -policy.logprobs(prompt_ids, action_ids).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite SFT loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    policy.model.eval()
    return loss.item()
```

*(Apply the same `policy.model.train()` / `policy.model.eval()` wrapping to `grpo_update`.)*

### Fix 4: Offline Multi-Epoch SFT with Replay Buffer & Cosine LR

Collect all teacher `(prompt_ids, action_ids)` pairs first (fixing Issue 2 and Bug C), then train for 3–5 shuffled epochs with weight decay and a cosine schedule:

```python
# Phase 1: Collect all teacher trajectories without updating weights
buffer = []
for i, tid in enumerate(ids):
    env = make_env()
    try:
        examples = collect_teacher_examples(env, policy, tid, args.seed + i)
        buffer.extend(examples)
    finally:
        env.close()

# Phase 2: Multi-epoch shuffled training
from torch.optim.lr_scheduler import CosineAnnealingLR
import random

epochs = 5
optimizer = torch.optim.AdamW(
    [p for p in policy.model.parameters() if p.requires_grad],
    lr=5e-5,
    weight_decay=0.01,
)
scheduler = CosineAnnealingLR(optimizer, T_max=len(buffer) * epochs)
rng = random.Random(args.seed)

for epoch in range(epochs):
    rng.shuffle(buffer)
    epoch_losses = []
    for prompt_ids, action_ids in buffer:
        loss = sft_update(policy, optimizer, prompt_ids, action_ids)
        scheduler.step()
        epoch_losses.append(loss)
    print(f"Epoch {epoch + 1}: mean_loss={sum(epoch_losses) / len(epoch_losses):.4f}")
```

### Fix 5: GRPO with Temperature Diversity, KL Regularization, and Action Credit

Only run GRPO **after** SFT produces valid tool calls:

- Vary sampling temperature across rollouts in a group (e.g., `[0.6, 0.8, 1.0, 1.0, 1.2, 1.4, 1.6, 2.0]` for `group_size=8`) to break zero-variance ties
- Enable KL regularization: `--kl 0.01`
- Use action-level credit assignment: `stage="action"` (`--mode action`)

### Fix 6: Same-Domain Validation

Hold out a subset of FastAPI training tasks (e.g., train on 60, validate on 7) to verify in-domain learning before testing cross-repo transfer to Requests.

---

## Prioritized Execution Order

```mermaid
flowchart TD
    A["Fix 1: Rich Prompt"] --> B{"Base model\nproduces valid\nJSON?"}
    B -->|Yes| C["Fix 2: Single-GPU\n(Revert Cell 7 patches)"]
    B -->|No| D["Add constrained\ndecoding / native\ntool template"]
    D --> C
    C --> E["Fix 3: train()/eval()\naround updates"]
    E --> F["Fix 4: Offline\nMulti-Epoch SFT + LR"]
    F --> G{"SFT model\nproduces valid\nactions?"}
    G -->|Yes| H["Fix 5: GRPO with\ntemp diversity + KL"]
    G -->|No| I["Debug SFT loss &\nincrease epochs"]
    H --> J["Fix 6: Same-domain\nvalidation"]
```

### Quick Base-Model Sanity Check

Before retraining, verify that the rich prompt unblocks JSON tool-calling on the base model:

```python
policy = load_policy(MODEL)  # Base model, no adapter
env = make_env()
obs, _ = env.reset(options={"task_id": "fastapi_15745"}, seed=42)
prompt = policy.prompt(obs)
action, _ = policy.sample(prompt, 512, 42)
raw = policy.tok.decode(action, skip_special_tokens=True)
print("Model output:", raw)
obj = json.loads(raw)
print("Valid JSON tool:", obj.get("tool"))
```

---

## Summary of All 13 Issues

| # | Source | Severity | Issue | Fix |
| :--- | :--- | :---: | :--- | :--- |
| 1 | Original | 🔴 | Base model can't follow tool-calling format | Rich structured prompt with examples |
| 2 | Original | 🔴 | Single-pass SFT (~235 updates) | Offline multi-epoch with replay buffer |
| 3 | Original | 🔴 | Train on FastAPI, eval on Requests | Same-domain validation split |
| 4 | Original | 🔴 | GRPO zero variance → skipped updates | Temperature diversity + KL + `--mode action` |
| 5 | Original | 🔴 | Minimal prompt, no tool examples | Rich structured prompt (same as #1) |
| 6 | Original | 🟡 | No KL regularization (`--kl 0.0`) | Set `--kl 0.01` |
| 7 | Original | 🟡 | No LR schedule or weight decay | Cosine schedule + `weight_decay=0.01` |
| 8 | Original | 🟡 | Fragile `str.replace` patches in Cell 7 | Remove Cell 7 patches; use single GPU |
| **A** | **New** | 🔴 | `model.eval()` breaks bnb 4-bit gradient flow | Toggle `model.train()` / `model.eval()` around updates |
| **B** | **New** | 🔴 | Multi-GPU `balanced` breaks cross-device gradients | Single-GPU training (`CUDA_VISIBLE_DEVICES=0`) |
| **C** | **New** | 🟡 | SFT updates weights intra-episode | Offline collection before training loop |
| **D** | **New** | 🟡 | `torch_dtype` renamed to invalid `dtype` | Revert rename; keep `torch_dtype` |
| **E** | **New** | 🟡 | `fork_rng` seeds GPU 0 while sampling on GPU 3 | Single-GPU training |

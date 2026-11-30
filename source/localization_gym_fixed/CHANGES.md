# localization_gym_fixed — Changes from Original

This directory is a corrected copy of `localization_gym/`.
All fixes keep the LoRA adapter architecture unchanged (r=16, α=32, attention-only targets).

## Files Modified

| File | Changes |
|---|---|
| `training.py` | Rich prompt, train/eval toggle, temperature parameter, single-GPU device_map |
| `experiment.py` | New `collect_teacher_examples()` for offline SFT collection |
| `__main__.py` | Multi-epoch SFT, cosine LR, weight decay, diverse temps, KL default |

All other files (`env.py`, `backend.py`, `host.py`, `labels.py`, `metrics.py`,
`private_scorer.py`, `session.py`, `smoke.py`, tests) are unchanged copies.

---

## Fix-by-Fix Summary

### training.py

1. **Rich structured prompt** (`Policy.prompt`)
   - Added tool descriptions, JSON format specification, and three few-shot examples.
   - Replaced the original two-sentence instruction that gave the model no information
     about valid output format or exploration strategy.

2. **`model.train()` / `model.eval()` toggle** (`sft_update`, `grpo_update`)
   - The original called `model.eval()` once at load time and never switched back.
   - With bitsandbytes 0.49.0, `bnb.nn.Linear4bit` in eval mode can silently break
     gradient propagation through LoRA adapters.
   - Now: `model.train()` before each update, `model.eval()` after.

3. **Single-GPU `device_map`** (`load_policy`)
   - Kept `device_map={"":0}` (the original default). The notebook's Cell 7 patched
     this to `"balanced"` across 4 GPUs, which caused:
     - Cross-device gradient corruption through bnb autograd functions.
     - `fork_rng` seeding GPU 0 while sampling happened on GPU 3.
     - `ids` on one device, `logits` on another in `logprobs()`.
   - A 4-bit E4B model fits on a single L4 (24 GB).

4. **Kept `torch_dtype`** (`load_policy`)
   - The notebook's Cell 7 renamed `torch_dtype` to `dtype`, which is not a valid
     HuggingFace `from_pretrained` parameter. It was silently ignored, causing the
     model to load in float32 instead of bfloat16.

5. **Temperature parameter** (`sample`, `collect`, `run_groups`)
   - `sample()` accepts a `temperature` kwarg (default 1.0, backward compatible).
   - `run_groups()` accepts a `temperatures` list to vary temperature across rollouts,
     breaking zero-variance ties that caused GRPO to skip `optimizer.step()`.

### experiment.py

6. **`collect_teacher_examples()`** (new function)
   - Replicates the teacher trajectory logic from `warmup_episode()` but returns
     `(examples, status)` without calling `sft_update()`.
   - The original `warmup_episode()` trained inline after each episode, causing:
     - Intra-episode weight drift (Example 2's gradient computed on a model already
       updated from Example 1).
     - Single-pass learning (each example seen exactly once, in task order, no replay).
   - `warmup_episode()` is preserved for backward compatibility and debugging.

### __main__.py

7. **Offline multi-epoch SFT**
   - Phase 1: Collect all teacher `(prompt_ids, action_ids)` pairs without updating
     weights (uses `collect_teacher_examples`).
   - Phase 2: Train for `--epochs` (default 5) shuffled epochs over the full buffer.
   - With ~235 examples × 5 epochs = ~1175 gradient updates (vs. ~235 single-pass).

8. **Cosine LR schedule**
   - `CosineAnnealingLR` with `T_max = len(buffer) * epochs`.
   - Decays learning rate smoothly from `--learning-rate` to 0.

9. **Weight decay** (`--weight-decay`, default 0.01)
   - Original hardcoded `weight_decay=0.`, providing no regularization.

10. **KL regularization** (`--kl`, default changed from 0.0 to 0.01)
    - With `kl=0` and `mode=trajectory`, zero-variance groups skipped `optimizer.step()`
      entirely, producing GRPO output byte-identical to SFT.

11. **Temperature diversity** (`--diverse-temps` flag)
    - When enabled, uses temperatures `[0.6, 0.8, 1.0, 1.0, 1.2, 1.4, 1.6, 2.0]`
      across the 8 rollouts in each GRPO group.

---

## Usage

```bash
# Single-GPU training (no Cell 7 patches needed)
export CUDA_VISIBLE_DEVICES=0

# Step 1: Test that the base model can produce valid JSON with the new prompt
python -m localization_gym_fixed evaluate \
  --model /path/to/gemma-4-e4b-it \
  --split validation --tasks 1

# Step 2: Offline multi-epoch SFT
python -m localization_gym_fixed sft \
  --model /path/to/gemma-4-e4b-it \
  --output runs/sft-fixed \
  --epochs 5 --learning-rate 1e-5 --weight-decay 0.01

# Step 3: GRPO with KL + temperature diversity
python -m localization_gym_fixed grpo \
  --model /path/to/gemma-4-e4b-it \
  --adapter runs/sft-fixed/adapter \
  --output runs/grpo-fixed \
  --kl 0.01 --diverse-temps

# Step 4: Evaluate
python -m localization_gym_fixed evaluate \
  --model /path/to/gemma-4-e4b-it \
  --adapter runs/grpo-fixed/adapter-67 \
  --output runs/eval-fixed
```

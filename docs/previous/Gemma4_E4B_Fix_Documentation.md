# Gemma 4 E4B Localization — Fix Documentation

> **Audited baseline**: [Gemma4_E4B_Localization_Audited.ipynb](file:///d:/research/small_gemma/adapter/Gemma4_E4B_Localization_Audited.ipynb)
> **Fix notebook**: [Gemma4_E4B_Localization_Fixed.ipynb](file:///d:/research/small_gemma/adapter/Gemma4_E4B_Localization_Fixed.ipynb)

---

## 1  Executive Summary

The audited notebook already contained a sound training pipeline — multi-epoch offline SFT with cosine LR, correct `train()`/`eval()` toggling, multi-GPU device mapping, a GRPO gate, KL regularisation, and traced environments. A prior failure analysis (`failure.md`) attributed poor scores to implementation bugs, but an evidence-based audit showed **none of those bugs were real** in the audited code.

The fix notebook therefore leaves all audited infrastructure intact and targets the **five real bottlenecks** that limit end-to-end score: teacher quality, edit localisation, action repetition, missing diagnostics, and untested GRPO improvements.

---

## 2  What the Audited Notebook Already Got Right

These mechanisms are **preserved unchanged** in the fix notebook:

| # | Mechanism | Detail |
|---|-----------|--------|
| 1 | Multi-epoch offline SFT | `fit_supervised()` collects all teacher demos into a buffer, then runs **3 shuffled epochs** with cosine LR (5 × 10⁻⁵) + weight decay 0.01 |
| 2 | `train()`/`eval()` toggling | `supervised_step()` calls `model.train()` before forward and `model.eval()` after; same for `group_step()` |
| 3 | Multi-GPU with custom device map | `e4b_device_map()` distributes decoder layers across 4× L4 GPUs, with per-device weight-change accounting (`squared_by_device`) |
| 4 | GRPO gate | RL phase only runs if SFT produces positively scored non-empty FastAPI holdout submissions |
| 5 | KL = 0.01 | Enabled with a frozen SFT reference model |
| 6 | `TracedEnv` | History tracking and `actions.private.jsonl` traces |
| 7 | Improved `instruction()` prompt | Tool-use rules, search examples, submission format, final-only handling |
| 8 | Offline teacher collection | `demonstrate()` collects without updating weights |
| 9 | Embedded base64 gym + dataset | The base64 blob in cell 2 is kept **byte-identical** — not regenerated |

> [!IMPORTANT]
> The base64 payload in cell 2 is **not** touched by the fix notebook. Any diff tool showing that cell as changed is reacting to notebook metadata, not payload content.

---

## 3  Incorrect Bug Claims from `failure.md`

The following bugs were claimed in `failure.md` but are **not real** in the audited code:

| Claim | Why It Is Wrong |
|-------|-----------------|
| **Bug D** — `dtype` parameter renamed in Transformers | Transformers 5.13.1 accepts `dtype`. Not a bug. |
| **Bug B** — Multi-GPU gradient corruption | All 108 SFT updates had positive `delta_l2` across devices. No corruption evidence. |
| **Bug A** — Missing `train()`/`eval()` toggle | Already fixed in audited notebook. |
| **Bug C** — Online teacher contamination | Already fixed via offline collection. |
| **Bug E** — Non-reproducible seeding | Already fixed with `manual_seed_all()` and full device list. |
| **Issues 2, 3, 5, 7, 8** | All already addressed in audited code. |

> [!CAUTION]
> Do **not** re-apply "fixes" for these phantom bugs. Doing so would introduce regressions (e.g., renaming `dtype` to a non-existent parameter, or adding redundant toggle calls that break the execution order).

---

## 4  Real Bottlenecks and Fixes

### 4.1  Bottleneck 1 — Teacher Quality

**Symptom**: Only 6 out of 60 teacher episodes were positive, yielding just 36 training examples.

**Root cause**: `demonstrate()` used a single, narrow search strategy per issue. When the first query missed, the episode failed with no recovery.

**Fix** — Enhanced `demonstrate()`:
- Multiple **diverse search strategies** per issue (literal identifiers, semantic search, path-based terms)
- **Alternate** literal/semantic search after each miss
- **Read adjacent windows** when the first read misses the likely edit span
- Extract **symbols from issue backticks** and use them as semantic queries

**Expected impact**: Positive episodes 6/60 → **15–25/60**.

---

### 4.2  Bottleneck 2 — Zero Edit F1

**Symptom**: File F1 reached 0.2051 after SFT, but symbol F1 and edit F1 remained at 0.0 — the model found the right file but localised the wrong span.

**Root cause**: `covered_prediction()` did not connect file-level hits to symbol-level or span-level structure.

**Fix** — Improved `covered_prediction()`:
- **File → symbol → smallest supported span** connection
- **Contiguous subspan extraction** when the full span isn't visible in context
- **Symbol-level matching** when symbol information is available

**Expected impact**: Edit F1 0.0 → **> 0 on file hits** (enabling the GRPO gate).

---

### 4.3  Bottleneck 3 — Action Repetition

**Symptom**: 19 out of 20 evaluation episodes contained repeated actions — the model re-issued the same search or read instead of progressing.

**Root cause**: No mechanism to detect or prevent duplicate actions within an episode.

**Fix** — Repeat prevention in agent and teacher:
- Track an `attempted` set of serialised actions per episode
- When a repeat would occur, **modify the query** or **switch tool**
- **Recovery demonstrations**: after a failed search, the next teacher action changes the query or reads a new candidate file
- **Abstain terminal examples** that distinguish a supported prediction from an abstention

**Expected impact**: Episodes with repeats 19/20 → **< 10/20**.

---

### 4.4  Bottleneck 4 — Missing Per-Turn Diagnostics

**Symptom**: No visibility into *why* an episode failed — was the target file never found? Was it found but the wrong span was read? Was a submission attempted?

**Root cause**: `TracedEnv` logged raw actions but did not compute per-turn diagnostic signals.

**Fix** — Extended `TracedEnv` fields:
- **Target file recall** per turn
- **Target-line coverage** tracking
- **Furthest stage reached** per episode: `search → read → submit`
- **Per-episode diagnostic summary** appended to metrics

**Expected impact**: Enables systematic root-cause analysis of remaining failures.

---

### 4.5  Bottleneck 5 — GRPO Never Tested

**Symptom**: The GRPO gate was correctly implemented but never opened (edit F1 = 0 means no positive holdout submissions).

**Root cause**: Upstream bottlenecks (1–3) prevented the gate condition from being met.

**Fix** — GRPO improvements are kept ready for when the gate opens:
- **Temperature diversity** via independently seeded rollouts at unit temperature
- **Action-level credit assignment** option
- **KL regularisation** with frozen SFT reference (already present)
- **Replay discrepancy check** before each update

**Expected impact**: If edit F1 > 0 on FastAPI holdout after SFT, the GRPO phase activates and can further improve score.

---

## 5  Fix Dependency Graph

```mermaid
flowchart TD
    B1["Bottleneck 1\nTeacher Quality\n6/60 positive"]
    B2["Bottleneck 2\nZero Edit F1"]
    B3["Bottleneck 3\nAction Repetition\n19/20 episodes"]
    B4["Bottleneck 4\nMissing Diagnostics"]
    B5["Bottleneck 5\nGRPO Untested"]

    F1["Fix: Diverse Search\nStrategies in demonstrate()"]
    F2["Fix: File→Symbol→Span\nin covered_prediction()"]
    F3["Fix: Repeat Prevention\n+ Recovery Demos"]
    F4["Fix: Extended TracedEnv\nPer-Turn Diagnostics"]
    F5["Fix: GRPO Improvements\nReady When Gate Opens"]

    SFT["Higher-Quality SFT\n15-25/60 positive episodes"]
    EVAL["Improved Evaluation\nedit_f1 > 0"]
    GATE["GRPO Gate Opens"]
    RL["GRPO Phase Runs"]

    B1 --> F1
    B2 --> F2
    B3 --> F3
    B4 --> F4
    B5 --> F5

    F1 --> SFT
    F3 --> SFT
    F2 --> EVAL
    SFT --> EVAL
    EVAL --> GATE
    GATE --> RL
    F5 --> RL
    F4 -.->|"enables analysis of"| SFT
    F4 -.->|"enables analysis of"| EVAL
```

---

## 6  Baseline Metrics (Audited Run)

| Metric | Base (pre-SFT) | SFT (selected checkpoint) |
|--------|:--------------:|:-------------------------:|
| Nonempty submissions (Requests) | 0 / 13 | 7 / 13 |
| Score (Requests) | 0.0 | 0.0513 |
| File F1 (Requests) | 0.0 | 0.2051 |
| Symbol F1 | 0.0 | 0.0 |
| Edit F1 | 0.0 | 0.0 |
| Invalid actions / episode | 3.0 | 0.92 |
| Probe NLL | 1.075 | 0.159 |
| Teacher positive episodes | — | 6 / 60 |

---

## 7  Expected Impact Summary

| Fix | Target Metric | Baseline | Expected |
|-----|---------------|:--------:|:--------:|
| Diverse teacher searches | Positive episodes | 6 / 60 | 15–25 / 60 |
| File → symbol → span connection | Edit F1 | 0.0 | > 0 on file hits |
| Repeat prevention | Repeating episodes | 19 / 20 | < 10 / 20 |
| Per-turn diagnostics | — | None | Full root-cause visibility |
| GRPO improvements | Score (if gate opens) | 0.0513 | Higher (contingent) |

---

## 8  Verification Procedure

> [!TIP]
> Run the fix notebook on the **same hardware** as the audited run (Kaggle, 4× L4 GPUs) for a fair comparison.

1. **Teacher quality** — Compare `teacher_episode` rows: count positive episodes vs. the 6/60 baseline
2. **Evaluation scores** — Compare `evaluation_summary` for the Requests split: `file_f1`, `symbol_f1`, `edit_f1`, `score`
3. **Repetition** — Compare per-episode repeat counts (should drop from 19/20)
4. **Diagnostics** — Check `actions.private.jsonl` for per-turn diagnostic fields (`target_file_recall`, `target_line_coverage`, `furthest_stage`)
5. **Probe NLL** — Should still decrease, confirming learning is preserved
6. **GRPO gate** — If edit F1 > 0 on FastAPI holdout, the GRPO gate opens; check GRPO-specific metrics (`kl_div`, `policy_loss`, `replay_discrepancy`)

---

## 9  Fix Notebook Cell Map

| Cell | Content | Changed vs. Audited? |
|:----:|---------|:--------------------:|
| 1 | Configuration constants, adds diagnostic flags | Minor additions |
| 2 | Embedded base64 gym + dataset | **Identical** |
| 3 | Dataset loading + split setup | Unchanged |
| 4–5 | Gym imports and session setup | Unchanged |
| 6 | `TracedEnv` with per-turn diagnostics | **Enhanced** |
| 7 | Teacher: diverse search, repeat prevention, recovery demos | **Enhanced** |
| 8 | Agent class with repeat-aware sampling | **Enhanced** |
| 9 | Optimizer accounting (`squared_by_device`) | Unchanged |
| 10 | Evaluation with diagnostic summary | **Enhanced** |
| 11 | Main training driver | Unchanged (same flow) |

> [!NOTE]
> Only cells 1, 6, 7, 8, and 10 contain substantive changes. All other cells — including the large base64 payload in cell 2 and the main training driver in cell 11 — are structurally identical to the audited notebook.

---

## 10  Design Principles

1. **Fix what's broken, not what isn't** — The audit proved the infrastructure is correct. Every change targets a measured bottleneck.
2. **Preserve the training flow** — The SFT → gate → GRPO pipeline is unchanged. Fixes are injected at the data-generation and evaluation layers.
3. **Measure before and after** — Diagnostics (Bottleneck 4) are added *alongside* the other fixes so that improvement (or lack thereof) can be attributed to specific changes.
4. **Keep GRPO ready** — The RL phase is correctly gated; improvements are staged so they activate automatically when upstream fixes unlock the gate.

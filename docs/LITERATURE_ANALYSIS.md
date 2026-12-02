# Literature analysis and design synthesis

The Gemma 4 E4B Localization Gym starts with a repository issue and returns evidence-backed edit locations at a pinned revision. The design draws on research in repository navigation, context management, and reinforcement learning. Its central insight is that **finding the relevant source and submitting the right edit are two separate outcomes**. The Gym measures both, so a low final score can be traced to failed retrieval, incomplete source inspection, or a submission error.

This review brings together the project's original research mapping, the workspace implementation proposal (`RL_GYM_LOCALIZATION_IMPLEMENTATION.md`), and the E4B literature notes. The table cites the underlying papers. The implementation status refers to the v12 Kaggle notebook and the Gym packaged with it. Prior-run results come from the [experiment record](EXPERIMENT.md).

## 1. Research findings and how they informed the Gym

| Research | Finding or technique | Concept adopted for this project | Source |
| --- | --- | --- | --- |
| **Agentless** | Localize hierarchically from files to code elements and then to precise edit locations. Use compact code structure during coarse localization. | Represent an edit as a file, qualified symbol when available, and an old-source line span or insertion anchor. Candidate records stay compact, with bounded reads for exact lines. A dedicated outline of signatures and summaries is a follow-up. | [Xia et al., *Agentless*](https://arxiv.org/abs/2407.01489) |
| **AutoFL** | Function-call navigation can gather repository context and support an explanation of a suspected fault. | Limit exploration to read-only retrieval and source inspection. Require the agent to cite observed evidence in its final submission. | [Kang, An, and Yoo, *A Quantitative and Qualitative Evaluation of LLM-Based Explainable Fault Localization*](https://arxiv.org/abs/2308.05487) |
| **LocAgent** | A heterogeneous repository graph exposes code entities and dependencies for multi-hop navigation. | Use `get_code_neighbors` and `get_code_subgraph` to follow relationships from candidate symbols. | [Chen et al., *LocAgent*](https://aclanthology.org/2025.acl-long.426/) |
| **RepoGraph and CodexGraph** | Repository structure can serve as a retrieval interface spanning multiple files and symbols. | Use the existing task graph to support dependency-aware exploration through bounded tool calls. | [Ouyang et al., *RepoGraph*](https://arxiv.org/abs/2410.14684) · [Liu et al., *CodexGraph*](https://arxiv.org/abs/2408.03910) |
| **Agent Retrieval Bench** | The useful retrieval method depends on the query and the evidence the agent needs next. The benchmark evaluates retrieval as its own stage. | Offer literal text search, embedding-based retrieval, and graph navigation. Measure whether the agent sees the right file and source lines before it submits. | [Qin and Xie, *Agent Retrieval Bench*](https://arxiv.org/abs/2607.24882) |
| **SWE-agent** | An agent-computer interface shapes how reliably a model can navigate and interact with a repository. | Define six bounded tools with strict argument schemas, structured observations, and targeted feedback for invalid or repeated actions. | [Yang et al., *SWE-agent*](https://arxiv.org/abs/2405.15793) |
| **SWE-Compressor and Context Segmentation** | Selective context management can reduce the accumulation of tool output in long interactions. SWE-Compressor studies learned context operations. Nordio and Lotto study context isolation with small models on a different task domain. | Keep an episode evidence ledger and show the most recent evidence that fits the prompt budget. This is the Gym's local context policy. | [*Context as a Tool*](https://arxiv.org/abs/2512.22087) · [Nordio and Lotto, *Evaluating Context Segmentation*](https://arxiv.org/abs/2609.12839) |
| **SHERLOC** | Structured diagnostic findings can accompany candidate locations and support downstream repair. | Validate citations for each submitted location. Retaining a concise diagnosis in the final structured output is a follow-up. | [Tamoyan et al., *SHERLOC*](https://aclanthology.org/2026.emnlp-main.711/) |
| **A²Agent** | Distinguish discovery from commitment and estimate credit for individual actions by comparing turns with shared exploration context. | Track both outcomes and compute intermediate discovery rewards. The Gym's optional action-credit variant compares reward-to-go with peer trajectories at the same turn index, with a trajectory-credit fallback. | [Kim et al., *A²Agent*](https://aclanthology.org/2026.emnlp-main.1363/) |
| **GRPO** | Compare sampled outcomes for the same problem using group-relative advantages. | Generate independent trajectories for each fitting issue. The v12 optimizer uses verified terminal Edit F1 and defaults to trajectory-level credit. | [Shao et al., *DeepSeekMath*](https://arxiv.org/abs/2402.03300) |
| **DAPO** | Dynamic sampling filters prompts with uniform outcomes and gathers more samples to fill the effective training batch. | v12 logs and skips groups with identical edit scores. Adaptive resampling for localization is a proposed experiment. | [Yu et al., *DAPO*, §3.2](https://arxiv.org/html/2503.14476#S3.SS2) |
| **Gemma 4 and QLoRA** | Gemma 4 provides the base model. QLoRA trains low-rank adapters through a frozen quantized model. | Load Gemma 4 E4B Instruct in 4-bit NF4 with double quantization, freeze the base model, and train rank-128 LoRA adapters on language attention projections. | [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770) · [Dettmers et al., *QLoRA*](https://arxiv.org/abs/2305.14314) |

## 2. Final design concepts

### Patch-aware labels and evidence-backed predictions

The PatchPoint dataset provides the issue excerpt, repository, and base revision. The local scorer uses private labels compiled from reference diffs. These labels represent removed or replaced old-source spans, insertion boundaries, and whole-file operations. The Gym checks that the cited evidence supports the proposed location. A replacement or deletion requires evidence for the old lines being changed. An insertion uses the adjacent old-source lines where they exist. Qualified symbols are scored where suitable reference labels are available. [PatchPoint data card](../dataset/DATA_CARD.md) · [Submission validation](../source/localization_gym_fixed/env.py) · [Scorer](../source/localization_gym_fixed/private_scorer.py)

### Search, inspection, and commitment

Literal and semantic search provide candidate locations. Graph navigation follows structural relationships when needed, and bounded file reads provide the lines that the agent can cite. The policy receives the issue, remaining tool budget, structured evidence, and a bounded view of prior actions. The scorer tracks file and source-line exposure so that a discovered edit that never reaches the final answer can be counted explicitly. [Tool backend](../source/localization_gym_fixed/backend.py) · [Localization metrics](../source/localization_gym_fixed/metrics.py) · [v12 notebook](../notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb)

### Training and reward attribution

1. **Supervised fine-tuning (SFT).** A teacher uses private labels on fitting tasks to construct and score evidence-backed demonstrations. The model trains on the teacher's tool-action tokens. v12 also compares verified submissions with alternatives such as continued searching, abstaining, or selecting a neighboring line.
2. **Trajectory-level GRPO.** The optional v12 phase samples independent rollouts per issue and applies a group-relative update to the adapter. It uses terminal Edit F1 as the training signal. Intermediate Gym rewards remain in the traces for diagnostics.
3. **Action-level credit.** The optional implementation compares each turn's reward-to-go against other rollouts at the same turn index. This is a project-specific approximation of comparable decision context. The v12 default uses trajectory credit. Discovery shaping and credit granularity can be tested independently.

The Gym computes discovery gains, terminal localization quality, and penalties for invalid calls, repeats, and token cost. Separating these components makes it possible to distinguish what the environment measures from what a given training run optimizes. [Gym reward code](../source/localization_gym_fixed/env.py) · [Advantage calculation](../source/localization_gym_fixed/training.py) · [Experiment record](EXPERIMENT.md)

## 3. What the project evidence supports

The saved pilot recorded one positive edit among 13 Requests validation issues, for mean Edit F1 of **0.0769**. It recorded zero positive edits on the FastAPI holdout. In a separate diagnostic on three fitting observations where the teacher had exact edit credit, the adapter continued searching before a forced submission. When required to submit, it abstained twice and chose a neighboring line once. These observations motivate measuring **commitment given discovery** alongside retrieval coverage. The Requests baseline was interrupted after three issues, so the available pilot data do not establish a full paired improvement. The saved pilot ends at SFT and evaluation, and the v12 held-out training outcome remains unverified. [Experiment record](EXPERIMENT.md)

For a fair evaluation, compare base E4B, SFT, and SFT plus GRPO on the same held-out tasks, snapshots, and tool budgets. Report File F1, Symbol F1 where applicable, Edit F1, target-line exposure, commitment given discovery, invalid calls, and tool cost. The notebook keeps fitting issues separate from its FastAPI holdout and Requests transfer cohort. PatchPoint's Rich split remains reserved for test. [v12 notebook](../notebooks/Gemma4_E4B_v12_Kaggle_Light.ipynb) · [Dataset splits](../dataset/DATA_CARD.md)

## 4. Open concepts from the literature review

| Concept | Remaining work | Evaluation question |
| --- | --- | --- |
| **Compact code outlines** | Surface extracted signatures and brief code summaries before agents request detailed line reads. | Do agents reach the relevant source lines with fewer calls or tokens? |
| **Evidence-linked diagnostic output** | Preserve a short diagnosis alongside the final location and its evidence IDs. The current validator accepts a `reason` field, while the scored prediction drops it. | Can a reader verify why the cited lines support the proposed edit? |
| **Adaptive sampling for GRPO** | Test bounded additional sampling when the first rollout group has uniform Edit F1. Record extra rollouts, retained groups, and optimizer updates. | Does additional sampling produce more useful updates per rollout token and improve held-out Edit F1? |

The resulting design uses a small tool set to retrieve and inspect source, requires evidence for exact edit locations, and measures where each rollout succeeds or fails. Gains from the RL variants require held-out comparisons against the SFT policy.

# Experiment record

## Objective

Train a tool-using localization adapter to search a repository and submit evidence-backed file, symbol and line predictions. Teacher trajectories use fitting labels to select and verify demonstrations. Validation uses independent model actions.

## Recorded pilot

The previous run has its original records under `local/run_v4/`. Requests validation covered 13 issues and achieved mean edit F1 of 0.0769, with one positive edit. The FastAPI holdout had zero positive edits. The previous FastAPI baseline was complete, while the Requests baseline was interrupted after three issues. These records therefore do not support a full paired baseline comparison across Requests.

A fitting diagnostic used three teacher-positive observations. Without a forced submission, the adapter searched in all three. When prompted to submit, it abstained twice and submitted a neighboring line on the third. Teacher edit F1 was 1.0 on each diagnostic case.

## Revision

Version 12 adds training comparisons between verified submissions and abstention, continued search and valid neighboring-line alternatives. It records fitting probes before and after training. Fitting probes are a diagnostic and held-out rollouts are needed to assess transfer. Version 12 has passed local CPU gym and optimizer checks. Its training outcome has not been verified.

## Data and evaluation

The notebook constructs a seeded FastAPI holdout and uses Requests validation. Its fitting split includes 59 FastAPI and one HTTPX issue. Graphs, embeddings and snapshots must correspond to the task base commits. Evidence and reference labels in the private outputs should be handled according to the applicable competition terms.

## Checkpoints

The saved adapter was trained in the earlier pilot. It requires its compatible E4B base and PEFT configuration. Version 12 initializes a fresh adapter and optionally evaluates the earlier adapter as a comparison. GRPO is opt-in and gated on positive FastAPI edit credit.

# ProtRL Reinforcement-Learning Finetuning

Finetune ProtGPT3-112M on your own scored protein sequences with reinforcement learning on Tamarind, so it generates
sequences that score higher. Watch the loss and reward-correlation curves live, compare runs in Experiments, and sample
from the trained model. Open source; fork it to change the training.

## What it trains

ProtGPT3-112M (a small Mixtral-style protein language model) is finetuned offline on sequences you have already scored,
with one of two objectives from [ProtRL](https://github.com/AI4PDLab/ProtRL): weighted DPO (`wdpo`) or GRPO (`grpo`).
The "reward" is a column you supply (an assay value, a predictor's output, any number; higher is better).

**Input.** `csvFile`: one row per sequence. `sequenceColumn` (default `sequence`) and `rewardColumn` (default `reward`)
name the two columns. Whitespace is stripped and sequences are upper-cased; a row is dropped when the sequence is blank, longer
than 1,022 residues or has characters other than `ACDEFGHIKLMNPQRSTVWYBXZUO`, or when the score is blank, not a number or
infinite. At least 10 usable rows with at least two different scores are required. Example:

```csv
sequence,reward
MKTAYIAKQRQISFVKSHFSRQ,0.82
MKLVFFAEDVGSNKGAIIGLM,1.37
```

The `direction` setting is the ProtGPT3 direction token (1 = N to C, 2 = C to N); direction 2 trains on the reversed
sequences, and sampling from that model reverses them back.

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `method` | `wdpo` / `grpo` | `wdpo` | RL objective (both read the same scored sequences) |
| `direction` | `1` / `2` | `1` | direction token; it changes the training sequences, so runs with different directions are scored on different rows |
| `epochs` | int, 1 to 100 | 3 | passes over the data |
| `beta` | float, 0.001 to 10 | 0.1 | how far the model may drift from the base (lower moves further) |
| `learningRate` | float, 1e-7 to 1e-2 | 2e-5 | learning rate |
| `batchSize` | int, 2 to 64 | 8 | sequences per step; at least 2 because both objectives compare sequences within a batch. When the training rows leave a remainder of 1 (for example 25 rows at 8), the last batch of each epoch is one sequence, which carries no preference signal (wDPO: zero loss; GRPO: only the drift penalty); the built-in tool does the same. Pick a batch size that avoids it |
| `irpoRegularisation` | bool | false | wDPO only: keep high-scoring sequences likely |
| `tuningMode` | `full` / `lora` / `layers` | `full` | all weights, LoRA adapters (merged before saving), or only the last blocks |
| `trainableLayers` | int, 0 to 8 | 0 | last blocks to train for `lora` and `layers` (0 = all 8) |
| `loraRank`, `loraAlpha`, `loraDropout`, `loraTargets` | int, int, float, `attention` / `attention+experts` | 8, 16, 0.05, `attention` | LoRA settings; `attention+experts` needs `loraDropout` 0. **On this image (transformers 5.25.0) `attention+experts` adapts the attention projections only**: the Mixtral experts are fused parameters there, so the `w1`/`w2`/`w3` targets match no module. The built-in tool carries the same target list; the run prints a warning |

Input (not a hyperparameter): `protrlModel`, a single option, `AI4PD/ProtGPT3-112M`. Fixed as in the built-in tool: seed 42,
a 20% validation split (seeded, shuffled), logging every 10 steps.

## What it reports

* Live: `train/loss`, `train/lr`, `train/grad_norm`, `train/i_reward_correlation`, `train/logp_correlation`, `train/log_ratio`
  (wDPO; GRPO reports `train/log` instead), `train/true_rwd_mean`, `train/true_rwd_std`, `epoch`.
* Every epoch, on the 20% validation split: `val/loss`, `val/i_reward_correlation` (Spearman correlation between the
  implicit reward and your score; **the objective, max**), `val/logp_correlation`, `val/log_ratio` (GRPO: `val/log`), `val/true_rwd_mean`,
  `val/true_rwd_std`.
* Checkpoints: the best epoch by `val/i_reward_correlation`, registered as the model. Each checkpoint is a complete
  merged model, tokenizer and `tamarind_sidecar.json`.
* Final: the best epoch's validation metrics, logged again at its step and as `final/*`.
* Datasets: train and validation fingerprints (`tm.log_dataset`).

**No test split.** The validation split picks the epoch and also reports the score, so the numbers are optimistic. With the
minimum of 10 rows the split is 8 / 2 sequences and upstream itself warns that a Spearman correlation over a batch below 3 is
unreliable; use a few hundred sequences or more. Each correlation is computed inside one batch and the batches' values are averaged. A batch whose scores are all equal has no defined correlation, and upstream's guard for that never fires (it ranks ties by position, so it reports an arbitrary number: 0.8 in the smoke); such a batch is left out of the average here, in training (`train/*`) and in validation alike. If every validation batch is like that (for example every sequence of the validation split has the same score, possible with heavily tied scores since the split is seeded, or the scores are binary and the batches small), the correlation is not reported for that epoch: no epoch can be ranked, every epoch is checkpointed and the last one is registered, as the built-in tool did, and no `final/*` scores are logged. Use a larger `batchSize` or more varied scores. Batches that are only partly tied still get a correlation, with ties ranked by position (upstream's choice), so treat it as approximate.

## Serving the model

`@tm.predictor` (L4, 24Gi), models trained by this tool only; the base ProtGPT3 model is not served here. Unconditional
sampling, no input file. Inputs: `numSequences` (1 to 1000, default 20), `maxLength` (10 to 1024, default 200),
`temperature` (0.1 to 2.0, default 1.0), `topP` (0.1 to 1.0, default 1.0). Output `predictions.csv`: `design_id`, `sequence`
(always N to C), `length`, `perplexity` (over the generated residues only). The direction token the model was trained with
is read from the checkpoint's `tamarind_sidecar.json`; a checkpoint without it is refused (the built-in tool read it from the
model record and silently used `1` when it was missing). Sampling is not seeded. As in the built-in tool, a sequence ends at the first
`<|eos|>` or `<|pad|>` the model samples, but its perplexity is scored on the row up to the first `<|eos|>`, so a sampled `<|pad|>` before it
leaves the perplexity covering residues the returned sequence does not contain.

## Differences from the built-in Tamarind tool

* **Renamed input.** `baseModel` is `protrlModel` here: the platform reads a submit that sets `baseModel` (or `model`, `modelId`,
  `trainingJob`, `task`) as attaching a finetuned model, so a tool with a predictor cannot use those names.
* **Best epoch ships, not the last.** The built-in kept the last epoch (`save_total_limit=1`, no best-model selection).
  Tracking requires a checkpoint per improving epoch and the platform registers the best by `val/i_reward_correlation`.
  Each checkpoint writes a 0.45 GB merged model.
* **Correlations of constant batches are left out.** The built-in logged upstream's arbitrary number for a batch whose scores are all
  equal; here that batch has no correlation (see "What it reports"), because the best epoch is chosen on it.
* **Direction token in the artifact.** Written to `tamarind_sidecar.json` in every checkpoint (see above).
* **Memory.** The predictor declares 24Gi (the built-in inference tool used 16Gi, which custom tools cannot declare) and L4
  (the built-in also allowed an L40S tier). Training is L40S, 32Gi, 8 hours, as before.
* **Public sources.** The built-in staged the base model from a private mirror and ran in an image with no recorded source. Here
  the base model is `AI4PD/ProtGPT3-112M` at a pinned Hugging Face revision and upstream ProtRL is a pinned commit, both baked at
  build; dependency versions are pinned to the ones the smoke test ran (torch 2.10.0, transformers 5.25.0, trl 1.19.0,
  peft 0.22.0).
* **Checks that changed.** The wrapper's range checks are now the SDK's min/max. Kept: batch size at least 2, `loraTargets=
  attention+experts` needs `loraDropout` 0, IRPO only with wDPO. The sampler's check of the checkpoint's `config.json` keeps the
  architecture pin and drops the list of allowed config keys, which moves with the transformers version.
* Not carried over: the built-in tool's `reinforce` method (absent from its form; upstream's trainer cannot be constructed).

## Upstream and licences

* Code: [AI4PDLab/ProtRL](https://github.com/AI4PDLab/ProtRL), commit `4f3bbdad4d81dfd8115d8e825ddb3048ec07a7ab`, MIT
  (GitHub licence API). The built-in image's checkout revision is not recorded anywhere readable; this is the public head
  that was audited, so a behaviour difference from the built-in tool is possible.
* Weights: `AI4PD/ProtGPT3-112M` on Hugging Face, revision `49689e760955993b9e6b6ce944616084d0221e5d`
  (`model.safetensors` sha256 `9b842055...5640`, checked at build). **The model card states no licence** (no `license` field, no
  licence text; the same holds for the 1.3B card). It needs a human read, or a statement from the authors, before this
  repository or an image holding the weights is published.
* `peft`, `trl`, `transformers`, `accelerate`: Apache-2.0.

## Develop locally (CPU, no Docker)

The smoke test builds a tiny random Mixtral with a ProtGPT3-style tokenizer and runs the real training and sampling code with
upstream ProtRL on it (set `PROTRL_ROOT` to a checkout of the commit above, or it downloads the tarball).

```bash
python -m pytest tests -q
python dev/check_conformance.py tamarind_run --objective val/i_reward_correlation:max --require-file tamarind_sidecar.json --source train.py
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.

"""ProtRL reinforcement-learning finetuning of ProtGPT3-112M on Tamarind.

Port of the built-in protrl-finetune and protrl-inference (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
run_scripts/run_protrl.py, run_scripts/run_protrl_sample.py, get_inputs.py), reporting through tm_track. Training lives in
protrl_train.py (upstream's wDPO / GRPO trainers, imported unmodified), the data table in protrl_data.py and the sampler in
protrl_sample.py; this file holds the decorators (the platform reads them without importing the file, so every argument is a
literal) and the hooks.

`python train.py` trains; with TAMARIND_MODE=predict the SDK serves the @tm.predictor class below instead.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import tamarind as tm

import tm_track


@tm.training_run(
    gpu="L40S",
    memory="32Gi",
    cpu=4,
    timeout_hours=8,
    hyperparameters={
        "method": tm.Choice(
            "wdpo", ["wdpo", "grpo"],
            options_descr={
                "wdpo": {"displayName": "Weighted DPO",
                         "descr": "Preference optimization weighted by how far apart the scores are. A good default."},
                "grpo": {"displayName": "GRPO",
                         "descr": "Group-relative policy optimization: each sequence is scored against the rest of the batch."},
            },
        ),
        "direction": tm.Choice(
            "1", ["1", "2"],
            options_descr={"1": {"displayName": "N to C (forward)"}, "2": {"displayName": "C to N (reverse)"}},
        ),
        "epochs": tm.Int(3, 1, 100),
        "beta": tm.Float(0.1, 0.001, 10.0),
        "learningRate": tm.Float(2e-5, 1e-7, 1e-2),
        "batchSize": tm.Int(8, 2, 64),
        "irpoRegularisation": tm.Bool(
            False, conditionals=[{"otherSettingName": "method", "checkType": "equals", "otherSettingValue": "wdpo"}]
        ),
        "tuningMode": tm.Choice(
            "full", ["full", "lora", "layers"],
            options_descr={
                "full": {"displayName": "Full", "descr": "Update every weight in the model. The default."},
                "lora": {"displayName": "LoRA",
                         "descr": "Train small adapter matrices instead of the full weights. Cheaper and less prone to "
                                  "overfitting on a small dataset. The adapter is merged back into the model, so the result "
                                  "is used exactly like any other finetuned model."},
                "layers": {"displayName": "Selected layers",
                           "descr": "Update only the last few transformer blocks and freeze the rest."},
            },
        ),
        "trainableLayers": tm.Int(
            0, 0, 8, conditionals=[{"otherSettingName": "tuningMode", "checkType": "not-equals", "otherSettingValue": "full"}]
        ),
        "loraRank": tm.Int(
            8, 1, 256, conditionals=[{"otherSettingName": "tuningMode", "checkType": "equals", "otherSettingValue": "lora"}]
        ),
        "loraAlpha": tm.Int(
            16, 1, 1024, conditionals=[{"otherSettingName": "tuningMode", "checkType": "equals", "otherSettingValue": "lora"}]
        ),
        "loraDropout": tm.Float(
            0.05, 0.0, 0.9, conditionals=[{"otherSettingName": "tuningMode", "checkType": "equals", "otherSettingValue": "lora"}]
        ),
        "loraTargets": tm.Choice(
            "attention", ["attention", "attention+experts"],
            options_descr={
                "attention": {"displayName": "Attention only",
                              "descr": "Adapt the attention projections. The standard choice."},
                "attention+experts": {"displayName": "Attention and experts",
                                      "descr": "Also adapt the mixture-of-experts feed-forward matrices. More capacity, "
                                               "more memory. Requires LoRA Dropout to be 0."},
            },
            conditionals=[{"otherSettingName": "tuningMode", "checkType": "equals", "otherSettingValue": "lora"}],
        ),
    },
    objective=("val/i_reward_correlation", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/i_reward_correlation"},
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "val/logp_correlation"},
        {"type": "distribution", "metric": "val/i_reward_correlation"},
        {"type": "scatter", "metric": "val/i_reward_correlation", "x": "learningRate"},
        {"type": "scatter", "metric": "val/i_reward_correlation", "x": "beta"},
    ],
)
def main():
    import protrl_data
    import protrl_train as pt

    hp = tm.hyperparameters()
    base_model = _setting("protrlModel", pt.BASE_MODEL_ID)
    if base_model != pt.BASE_MODEL_ID:
        # The built-in staged only an allow-list of base models; this image holds one.
        raise ValueError(f"protrlModel must be {pt.BASE_MODEL_ID}; got '{base_model}'")
    tm.base_model(base_model)

    # The training table: rows of (prompt = direction token, sequence, reward), built exactly as the built-in tool built it.
    rows, _ = protrl_data.prepare_training_frame(
        _input_path("csvFile"), _setting("sequenceColumn"), _setting("rewardColumn"), str(hp["direction"])
    )
    work = Path(pt.scratch_output_dir())
    train_csv = work / "protrl_train.csv"
    rows.to_csv(train_csv, index=False)

    args = pt.settings_from_hyperparameters(hp, model_dir=pt.BASE_MODEL_DIR, csv=str(train_csv), output=str(work / "trainer"))
    tokenizer, split = pt.setup(args)

    # The 20% evaluation split is seeded (42) and does not depend on any setting, but `direction` changes the sequences (a
    # direction-2 run reverses them), so runs with different directions are scored on different rows. Report both sets.
    tm_track.log_dataset_safe(split["train"], role="train")
    tm_track.log_dataset_safe(split["test"], role="validation")

    sidecar = {
        "tool": "protrl-finetune",
        "format": 1,
        "base_model": base_model,
        # What protrl-inference read from the model row: the direction token the model was trained with. There is no
        # default: a checkpoint without it is refused by the predictor.
        "direction": str(hp["direction"]),
        "method": args.method,
        "tuning_mode": args.tuning_mode,
        "hyperparameters": dict(hp),
    }
    steps_per_epoch = max(1, math.ceil(len(split["train"]) / args.batch_size))
    callbacks = [
        tm_track.hf_callback(
            objective=("val/i_reward_correlation", "max"),
            save_fn=lambda model, tok, path: pt.save_model_dir(model, tok or tokenizer, path),
            sidecar=sidecar,
            stride=tm_track.Stride(total_steps=steps_per_epoch * args.num_epochs, max_points=2000),
        )
    ]
    # One validation reward value: every correlation is undefined (pt.defined_spearman leaves each out), so no epoch can be ranked.
    if pt.validation_rewards_tied(split):
        print(
            "protrl: WARNING every row of the validation split has the same reward, so the validation correlations are "
            "undefined: they are not reported and no epoch can be ranked. Every epoch is checkpointed and the last one is "
            "registered, as the built-in tool did. Use more sequences with differing scores to rank epochs."
        )
    trainer = pt.build_trainer(args, tokenizer, split, callbacks=callbacks)
    trainer.train()

    # No test split exists (the 20% evaluation set is also what picks the epoch). The best epoch's validation metrics are
    # logged again at the best step so the registered model carries them, and as a step-less summary.
    best_step, best_metrics = _best_evaluation(trainer.state.log_history)
    tm_track.log_final(best_metrics, best_step=best_step)


@tm.predictor(
    gpu="L4",
    memory="24Gi",
    inputs=[
        {
            "name": "numSequences",
            "type": "number",
            "required": True,
            "default": 20,
            "lowerBound": 1,
            "upperBound": 1000,
            "displayName": "Number of sequences",
            "descr": "How many sequences to generate, from 1 to 1000. They are sampled 20 at a time, so runtime grows with the count.",
        },
        {
            "name": "maxLength",
            "type": "number",
            "required": True,
            "default": 200,
            "lowerBound": 10,
            "upperBound": 1024,
            "displayName": "Max length",
            "descr": "Longest sequence to generate, in residues. Sampling stops early when the model ends a sequence on its own.",
        },
        {
            "name": "temperature",
            "type": "number",
            "required": True,
            "default": 1.0,
            "lowerBound": 0.1,
            "upperBound": 2.0,
            "displayName": "Temperature",
            "descr": "Higher values give more diverse, less likely sequences; lower values stay closer to what the model is most confident about.",
        },
        {
            "name": "topP",
            "type": "number",
            "default": 1.0,
            "lowerBound": 0.1,
            "upperBound": 1.0,
            "displayName": "Top-p",
            "descr": "Nucleus sampling: only sample from the most likely residues whose probabilities sum to this. 1.0 means no filtering.",
        },
    ],
    outputs={"design_id": "string", "sequence": "sequence", "length": "number", "perplexity": "number"},
)
class ProtRLSampler:
    """Samples sequences from a model trained by this tool, with the direction token it was trained with (read from the
    checkpoint's tamarind_sidecar.json)."""

    def load(self, artifact_dir):
        import protrl_sample

        self._sample = protrl_sample
        self._loaded = protrl_sample.load(artifact_dir)

    def predict(self, inputs):
        # Non-file inputs arrive in inputs.json; fall back to the environment variable of the same name.
        def value(name, default):
            raw = inputs.get(name)
            if raw is None or raw == "":
                raw = os.environ.get(name)
            return default if raw is None or raw == "" else raw

        return self._sample.sample(
            self._loaded,
            num_sequences=int(float(value("numSequences", 20))),
            max_length=int(float(value("maxLength", 200))),
            temperature=float(value("temperature", 1.0)),
            top_p=float(value("topP", 1.0)),
        )


def _best_evaluation(log_history):
    """(step, val/* metrics) of the evaluation with the highest finite `eval_i_reward_correlation`, as the tracker picked it
    (the first one wins a tie); (None, {}) when no evaluation had one (an epoch whose every batch had no reward variation has none:
    upstream leaves an undefined correlation out of the log)."""
    best_step, best, best_value = None, {}, None
    for entry in log_history:
        value = entry.get("eval_i_reward_correlation")
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        if best_value is None or value > best_value:
            best_value, best_step = value, int(entry.get("step", 0))
            best = {
                f"val/{k[5:]}": v for k, v in entry.items() if k.startswith("eval_") and k[5:] not in _HF_EVAL_SKIP
            }
    return best_step, best


_HF_EVAL_SKIP = {"runtime", "samples_per_second", "steps_per_second", "model_preparation_time"}


def _setting(name: str, default: str | None = None) -> str | None:
    """A scalar input: an environment variable of the same name (unset or empty -> default)."""
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _input_path(name: str) -> str:
    """A file input arrives as a path; if it is relative and missing, look for it under /app/inputs."""
    value = os.environ.get(name, "")
    if not value:
        raise ValueError(f"no input file was provided for {name}")
    path = Path(value)
    if not path.exists() and not path.is_absolute() and (Path("/app/inputs") / value).exists():
        return str(Path("/app/inputs") / value)
    return str(path)


if __name__ == "__main__":
    main()

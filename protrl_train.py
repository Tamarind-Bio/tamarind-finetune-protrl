"""Offline RL finetuning of a ProtGPT3-family model with ProtRL: the training launcher of the built-in tool.

Vendored from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/run_protrl.py (the launcher, which
imports upstream's trainers unmodified) and the setting checks of tool_scripts/run-protrl-finetune.sh (the bounds the
SDK's min/max now cover are dropped; the checks that are not bounds are kept in `settings`).

Upstream: AI4PDLab/ProtRL (MIT), checked out at $PROTRL_ROOT (the Dockerfile pins the commit). Upstream ships
`train_exp.py`, which hardcodes the GRPO trainer, so this launcher generalises it over the wDPO and GRPO trainers.

Dataset contract (upstream README section 7): one row per scored sequence, with `prompt` the model's conditioning tag,
`completion` the RAW amino-acid sequence, and `reward` a float where higher is better. `protrl_data` builds the table.

Changes from run_protrl.py, all forced by the platform or by tracking:
  * `main()` is split into `setup` / `build_trainer` so train.py can attach the reporting callback;
  * `save_model_dir` writes one complete checkpoint directory (the merge + the merge guard moved there), so it can run
    at every improving epoch on a COPY of the live model; the built-in saved once, after the last epoch;
  * no argparse: `Settings` carries what the wrapper passed on the command line;
  * a Spearman correlation over a batch whose rewards (or log-ratios) do not vary is undefined, and upstream's guard for that
    never fires (it ranks ties by position), so it returned an arbitrary number that the built-in only logged; here it would
    pick the epoch and become the final score. `_methods` routes every consumer of `spearman_correlation` (the training and
    evaluation batches of both trainers) through `defined_spearman`, which returns NaN for such a batch, as upstream means to;
    upstream already leaves a NaN out of the averages it reports.
"""

from __future__ import annotations

import copy
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from accelerate.utils import set_seed
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# Upstream imports itself as `src.*`, so its root has to be importable.
PROTRL_ROOT = os.environ.get("PROTRL_ROOT", "/opt/protrl/ProtRL")

BASE_MODEL_ID = "AI4PD/ProtGPT3-112M"
# Where the Dockerfile bakes the base checkpoint.
BASE_MODEL_DIR = os.environ.get("PROTRL_BASE_DIR", "/opt/protrl/base/ProtGPT3-112M")

# ProtGPT3-112M is MixtralForCausalLM, not GPT-2: the projections are the Llama-style q/k/v/o_proj and the MoE expert
# matrices are w1/w2/w3 under block_sparse_moe.experts. `gate` (the MoE router) is deliberately absent from both sets:
# adapting the router on a small preference set re-routes tokens between experts, a much larger behavioural change than
# the customer asked for.
LORA_TARGETS = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attention+experts": ["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
}
METHOD_NAMES = ("wdpo", "grpo")  # `reinforce` is unreachable: upstream's REINFORCE trainer fails at construction
TUNING_MODES = ("full", "lora", "layers")


def _methods() -> dict[str, tuple[Any, Any]]:
    """The upstream trainer and argument classes per method (importing them needs $PROTRL_ROOT on sys.path)."""
    if PROTRL_ROOT not in sys.path:
        sys.path.insert(0, PROTRL_ROOT)
    import src.pLM_GRPO
    import src.pLM_weightedDPO
    from src.pLM_GRPO import ProtRL_GRPOTrainer
    from src.pLM_weightedDPO import ProtRL_wDPOTrainer, ProtRL_wDPOTrainingArgument
    from src.ProtRL_Trainer import ProtRLTrainingArgument

    # Each trainer module imported the function by name, so each has its own binding. Reading the attribute (no default) fails loudly
    # if a different upstream commit renames it.
    for trainer_module in (src.pLM_GRPO, src.pLM_weightedDPO):
        trainer_module.spearman_correlation = defined_spearman(trainer_module.spearman_correlation)

    # GRPO reuses the base argument class; wDPO carries its own subclass.
    return {
        "grpo": (ProtRL_GRPOTrainer, ProtRLTrainingArgument),
        "wdpo": (ProtRL_wDPOTrainer, ProtRL_wDPOTrainingArgument),
    }


def _has_no_variation(values: torch.Tensor) -> bool:
    """True when every element is equal (exact comparison: the collator already cast the rewards to float32)."""
    flat = values.reshape(-1)
    return flat.numel() > 0 and bool((flat == flat[0]).all())


_WARNED_UNDEFINED = False


def defined_spearman(spearman):
    """`spearman` (upstream's `spearman_correlation`) with its own documented guard made to work: NaN when either side has no variation.

    Upstream ranks with argsort of argsort, which gives tied values distinct ranks, so its "constant rewards" check on the ranks
    never fires and a constant batch yields an arbitrary number (0.8 on one in the smoke). Upstream's trainers already skip a NaN
    correlation when they average a batch's metrics into the epoch's, so a constant batch simply drops out of the average and an
    epoch whose batches are all constant has no correlation at all. Idempotent. Only the correlation changes: the loss, the optimizer
    step and every other metric are untouched.
    """
    if getattr(spearman, "_protrl_defined_only", False):
        return spearman

    def defined(x, y, *args, **kwargs):
        global _WARNED_UNDEFINED
        if _has_no_variation(x) or _has_no_variation(y):
            if not _WARNED_UNDEFINED:
                _WARNED_UNDEFINED = True
                print(
                    "protrl: WARNING a batch had no variation in its rewards (or its log-probabilities), so its Spearman correlation "
                    "is undefined: it is left out of the reported averages (upstream would report an arbitrary number). Scores that "
                    "repeat a lot (binary assays) make this common; use a larger batchSize or more varied scores."
                )
            return torch.tensor(float("nan"), device=x.device)
        return spearman(x, y, *args, **kwargs)

    defined._protrl_defined_only = True
    return defined


class SettingsError(ValueError):
    """A combination of settings the built-in wrapper refused."""


@dataclass
class Settings:
    """What run-protrl-finetune.sh passed to run_protrl.py on the command line."""

    model_dir: str
    csv: str
    output: str
    method: str = "wdpo"
    learning_rate: float = 2e-5
    beta: float = 0.1
    num_epochs: int = 3
    batch_size: int = 8
    split_percent: float = 0.2
    irpo_regularisation: bool = False
    tuning_mode: str = "full"
    trainable_layers: int = 0
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_targets: str = "attention"


def settings_from_hyperparameters(hp: dict[str, Any], *, model_dir: str, csv: str, output: str) -> Settings:
    """The wrapper's non-bound checks (the numeric bounds are the SDK's min/max now) and its defaulting rules."""
    method = str(hp["method"])
    if method not in METHOD_NAMES:
        raise SettingsError(f"method must be one of {', '.join(METHOD_NAMES)}; got '{method}'")
    tuning = str(hp["tuningMode"] or "full")
    if tuning not in TUNING_MODES:
        raise SettingsError(f"tuningMode must be one of {', '.join(TUNING_MODES)}; got '{tuning}'")
    batch = int(hp["batchSize"])
    # Floor of 2, not 1: both objectives take their signal ACROSS the batch, so a batch of one trains nothing and still
    # writes a checkpoint the customer gets back as "finetuned" (wDPO softmaxes the rewards over the batch; GRPO
    # subtracts the batch mean).
    if batch < 2:
        raise SettingsError(f"batchSize must be at least 2, got {batch}")
    out = Settings(
        model_dir=model_dir,
        csv=csv,
        output=output,
        method=method,
        learning_rate=float(hp["learningRate"]),
        beta=float(hp["beta"]),
        num_epochs=int(hp["epochs"]),
        batch_size=batch,
        # A boolean is only meaningful for wDPO (the wrapper passed the flag only then).
        irpo_regularisation=bool(hp["irpoRegularisation"]) and method == "wdpo",
        tuning_mode=tuning,
    )
    if tuning != "full":
        out.trainable_layers = int(hp["trainableLayers"])
    if tuning == "lora":
        out.lora_rank = int(hp["loraRank"])
        out.lora_alpha = int(hp["loraAlpha"])
        out.lora_dropout = float(hp["loraDropout"])
        out.lora_targets = str(hp["loraTargets"])
        if out.lora_targets not in LORA_TARGETS:
            raise SettingsError(f"loraTargets must be one of {', '.join(LORA_TARGETS)}; got '{out.lora_targets}'")
        # The expert matrices are fused parameters in transformers 5.x, which peft wraps in a ParamWrapper that raises on
        # any nonzero dropout, after the base model has loaded.
        if out.lora_targets == "attention+experts" and out.lora_dropout != 0:
            raise SettingsError(f"loraTargets=attention+experts requires loraDropout 0, got '{out.lora_dropout}'")
    return out


# ----------------------------------------------------------------------------------------------- model construction

def _num_hidden_layers(model_dir):
    from transformers import AutoConfig

    return int(AutoConfig.from_pretrained(model_dir).num_hidden_layers)


def _last_layer_indices(model_dir, trainable_layers):
    """The indices of the last `trainable_layers` blocks, or None for every block."""
    n_layers = _num_hidden_layers(model_dir)
    if trainable_layers <= 0 or trainable_layers >= n_layers:
        return None, n_layers
    return list(range(n_layers - trainable_layers, n_layers)), n_layers


def build_lora_config(args: Settings):
    from peft import LoraConfig

    layers, n_layers = _last_layer_indices(args.model_dir, args.trainable_layers)
    print(
        f"protrl: lora rank={args.lora_rank} alpha={args.lora_alpha} "
        f"targets={args.lora_targets} layers={layers if layers is not None else f'all {n_layers}'}"
    )
    if args.lora_targets == "attention+experts":
        # Measured on the pinned transformers 5.25.0 (modeling_mixtral.py): MixtralExperts holds fused gate_up_proj and down_proj
        # PARAMETERS, so w1/w2/w3 match no module. The built-in tool carries the same target list (run_protrl.py), so the port keeps
        # it and says so rather than letting the option read as if experts were trained.
        print(
            "protrl: WARNING loraTargets=attention+experts adapts the attention projections only: transformers 5.x stores the "
            "Mixtral experts as fused parameters, so the w1/w2/w3 targets match no module (the built-in tool behaves the same)",
            flush=True,
        )
    kwargs = {
        "r": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": LORA_TARGETS[args.lora_targets],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    if layers is not None:
        kwargs["layers_to_transform"] = layers
    return LoraConfig(**kwargs)


def build_frozen_model(args: Settings):
    """Load the base model with every block but the last `trainable_layers` frozen.

    Returned as an OBJECT rather than a path because the freezing has to happen before the trainer builds its optimiser.
    """
    # float32, as the trainer itself loads a path (trl defaults a string model id to float32). Without it the checkpoint's
    # stored bf16 is kept, and 1e-4 updates round away in bf16.
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32)
    layers, n_layers = _last_layer_indices(args.model_dir, args.trainable_layers)
    if layers is None:
        print(f"protrl: layers mode with trainable_layers>={n_layers}, training every block")
        return model
    keep = tuple(f".layers.{i}." for i in layers)
    trainable = 0
    for name, param in model.named_parameters():
        param.requires_grad = any(k in f".{name}." for k in keep)
        trainable += param.numel() if param.requires_grad else 0
    total = sum(p.numel() for p in model.parameters())
    if trainable == 0:
        raise SystemExit(
            f"protrl: freezing left no trainable parameters (layers={layers}); refusing to "
            f"run a finetune that cannot change the model"
        )
    print(
        f"protrl: layers mode, training blocks {layers} of {n_layers} "
        f"({trainable}/{total} parameters, {100 * trainable / total:.1f}%)"
    )
    return model


# ----------------------------------------------------------------------------------------------- saving

def _sample_adapted_weight(model, name=None):
    """One LoRA-adapted base weight as (name, detached clone), or None.

    Before the merge the adapted module is a PEFT wrapper holding `base_layer.weight`; after it, a plain Linear at the
    corresponding name. Matching on the name with the PEFT wrapper segments stripped is what lets the two be compared.
    """

    def _clean(n):
        # PEFT nests the whole model under `base_model.model.`, and merge_and_unload returns the bare base model, so the
        # prefix has to go as well as the per-module `.base_layer` / `.default` segments.
        for prefix in ("base_model.model.", "base_model."):
            if n.startswith(prefix):
                n = n[len(prefix):]
                break
        for seg in (".base_layer", ".default"):
            n = n.replace(seg, "")
        return n

    best = None
    for n, p in model.named_parameters():
        if "lora_" in n or not n.endswith(".weight"):
            continue
        c = _clean(n)
        if name is not None:
            if c == name:
                return (c, p.detach().clone())
            continue
        # Pick the first adapted projection deterministically so both calls agree.
        if ".base_layer." in n or (
            best is None and any(k in n for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
        ):
            if ".base_layer." in n:
                return (c, p.detach().clone())
            best = (c, p.detach().clone())
    return best


def save_model_dir(model, tokenizer, path) -> None:
    """Save a FULL model (and its tokenizer) into `path`, merging the LoRA adapter back in when there is one.

    A PEFT save writes only `adapter_config.json` plus the adapter weights: no `model.safetensors` and no `config.json`.
    Merging keeps the artifact byte-compatible with a full finetune, so the predictor needs to know nothing about which
    mode produced it. The tokenizer is saved with it because the predictor loads the directory with HF_HUB_OFFLINE=1.

    Called at every improving epoch while training goes on, so a LoRA model is merged on a COPY (`merge_and_unload`
    replaces the adapted layers in place and the live model must keep training).
    """
    if getattr(model, "peft_config", None) is not None:
        print("protrl: merging the LoRA adapter into the base weights before saving")
        snapshot = copy.deepcopy(model)
        # Snapshot one adapted weight BEFORE the merge, then assert the merge moved it: on another finetune tool,
        # merge_and_unload() was INEFFECTIVE against a forked backbone and every customer got base-model predictions
        # while training-eval looked healthy. ProtGPT3-112M is a stock MixtralForCausalLM, so this is expected to pass.
        before = _sample_adapted_weight(snapshot)
        merged = snapshot.merge_and_unload()
        after = _sample_adapted_weight(merged, name=before[0] if before else None)
        if before and after and before[0] == after[0]:
            delta = float((after[1] - before[1]).abs().max())
            print(f"protrl: merge moved {before[0]} by max |delta| {delta:.6g}")
            if delta == 0.0:
                raise SystemExit(
                    "protrl: merging the LoRA adapter changed no weights, so the saved "
                    "model would be the base checkpoint with the training discarded. "
                    "Refusing to register it as a finetuned model."
                )
        else:
            # Not fatal: the guard could not find a comparable weight, which says nothing about the merge.
            print(
                "protrl: WARNING could not verify the merge moved any weight "
                f"(before={before[0] if before else None}, after={after[0] if after else None})"
            )
        merged.save_pretrained(str(path), safe_serialization=True)
    else:
        model.save_pretrained(str(path), safe_serialization=True)
    tokenizer.save_pretrained(str(path))


# ----------------------------------------------------------------------------------------------- data and trainer

def seed_everything(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    set_seed(seed)


def build_dataset(csv_path):
    df = pd.read_csv(csv_path)
    missing = [c for c in ("prompt", "sequence", "reward") if c not in df.columns]
    if missing:
        raise SystemExit(f"protrl: training CSV is missing column(s): {', '.join(missing)}")
    rows = [
        {
            # pandas reads a direction-token prompt like "1" back as an int; the tokenizer needs a string.
            "prompt": str(row["prompt"]),
            # The tokenizer is character-level with no space token, so a space-separated sequence maps every space to
            # [UNK] and silently destroys the RL signal.
            "completion": str(row["sequence"]).replace(" ", ""),
            "reward": float(row["reward"]),
        }
        for _, row in df.iterrows()
    ]
    if not rows:
        raise SystemExit("protrl: training CSV has no rows")
    return Dataset.from_list(rows)


def setup(args: Settings):
    """run_protrl.main up to the trainer: seed, tokenizer, dataset, the seeded 80/20 split and its reward check."""
    seed_everything()

    # Both flags are False, and both for the same reason: the TRAINER adds these itself, so asking the tokenizer for them
    # too doubles the special tokens silently. add_eos_token=False even though upstream's own train_exp.py passes True:
    # the trainer's runtime warning is the more specific authority.
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        add_eos_token=False,
        add_bos_token=False,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = build_dataset(args.csv)
    split = dataset.train_test_split(test_size=args.split_percent, seed=42, shuffle=True)
    # The reward-variation check in protrl_data is on the WHOLE file and this split is what training actually sees: a
    # mostly-tied dataset whose few distinct rewards all land in the 20% eval half leaves every TRAINING reward equal, and
    # both objectives are group-relative, so the run would train on a zero signal and still save a checkpoint. Read by
    # iteration, and fail soft on the read itself (a guard that cannot read the split must not kill every healthy job).
    try:
        train_rewards = [row["reward"] for row in split["train"]]
    except Exception as e:  # noqa: BLE001 - any read failure degrades, none of them should block
        print(f"protrl: could not re-check reward variation after the split ({e!r}); continuing")
        train_rewards = None
    # Compared at float32, the precision the collator casts to.
    if train_rewards is not None:
        train_rewards = [float(np.float32(r)) for r in train_rewards]
    if train_rewards is not None and len(set(train_rewards)) < 2:
        raise SystemExit(
            f"protrl: after the {args.split_percent:.0%} evaluation split every training row has "
            f"the same reward ({train_rewards[0] if train_rewards else 'none'}), so there is "
            f"nothing to learn from. Supply more sequences with differing scores."
        )
    print(f"protrl: method={args.method} train={len(split['train'])} eval={len(split['test'])}")
    return tokenizer, split


def validation_rewards_tied(split) -> bool:
    """True when every row of the validation split has the same reward (compared at float32, as the collator casts).

    Used only to warn: `defined_spearman` is what keeps the undefined correlations out of the report. The train-split guard in
    `setup` does not cover this: the split is seeded and can leave several distinct rewards in training and one in validation.
    Read by iteration and fail soft, like that guard: a check that cannot read the split must not end a healthy job.
    """
    try:
        rewards = {float(np.float32(row["reward"])) for row in split["test"]}
    except Exception as e:  # noqa: BLE001 - any read failure degrades to reporting the correlations
        print(f"protrl: could not check reward variation in the validation split ({e!r}); continuing")
        return False
    return len(rewards) < 2


def build_trainer(args: Settings, tokenizer, split, callbacks: list[Any] | None = None):
    trainer_cls, args_cls = _methods()[args.method]
    kwargs = {
        "output_dir": args.output,
        "logging_steps": 10,
        "beta": args.beta,
        "num_train_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "do_train": True,
        "do_eval": True,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "report_to": [],
    }
    if args.method == "wdpo":
        kwargs["IRPO_regularisation"] = args.irpo_regularisation
    training_args = args_cls(**kwargs)

    # `model` is the base path for full and lora (the trainer builds it, and for lora _prepare_peft_model wraps it), but an
    # already-frozen OBJECT for layers mode. Only the lora path sets is_peft_model, and that is what drops the reference
    # model: ProtRL_BaseTrainer uses the adapter-disabled base as the DPO reference instead of a second full copy.
    trainer_kwargs = {
        "args": training_args,
        "train_dataset": split["train"],
        "eval_dataset": split["test"],
        "processing_class": tokenizer,
    }
    if callbacks:
        trainer_kwargs["callbacks"] = callbacks
    if args.tuning_mode == "lora":
        trainer_kwargs["model"] = args.model_dir
        trainer_kwargs["peft_config"] = build_lora_config(args)
    elif args.tuning_mode == "layers":
        trainer_kwargs["model"] = build_frozen_model(args)
    else:
        trainer_kwargs["model"] = args.model_dir

    trainer = trainer_cls(**trainer_kwargs)
    if args.tuning_mode == "lora" and not getattr(trainer, "is_peft_model", False):
        # peft resolved no target modules, or is not importable. Either way the run would train the full model while the
        # customer asked for LoRA.
        raise SystemExit(
            "protrl: tuning_mode=lora but the trainer did not wrap the model with PEFT; "
            "refusing to silently run a full finetune instead"
        )
    return trainer


def scratch_output_dir() -> str:
    """The Trainer's own per-epoch checkpoints (model + optimizer, save_total_limit=1) go outside the run's output."""
    return tempfile.mkdtemp(prefix="protrl-output-", dir=os.environ.get("TMPDIR") or None)

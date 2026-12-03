"""Build the ProtRL training set from a customer's scored sequences.

Vendored from the built-in tool: tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8, get_inputs.py
`protrl_finetune` (lines 41123-41241) and its constants (PROTRL_DIRECTION_TOKENS, PROTRL_MIN_TRAINING_ROWS,
PROTRL_MAX_SEQUENCE_LENGTH, lines 186-263). Upstream wants one row per sequence with `prompt` (the conditioning tag),
`completion` (the raw residues) and `reward` (higher is better); the customer supplies only a sequence and a score, and
the prompt is the ProtGPT3 DIRECTION token, which is added here because getting it wrong degrades generation silently
rather than failing.

The only change is that the problems a customer can fix raise `InputError` (the built-in raised TamarindInputError) and
that the function returns the table instead of writing it to a fixed path.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# The ProtGPT3 conditioning tag is a DIRECTION token, "1" forward N-to-C or "2" reverse, and the model was trained on it.
# Prompting with anything else (notably "M") drives the model out of distribution and yields repetitive junk.
DIRECTION_TOKENS = ("1", "2")
# A floor, chosen rather than derived: the trainers treat every row sharing a prompt value as ONE preference group, and
# every row here shares the direction token, so a handful of sequences gives the objective almost nothing to rank.
MIN_TRAINING_ROWS = 10
# max_position_embeddings (1025) minus [BOS], the direction token and [EOS]: the trainer never truncates, so a longer
# sequence trains on positions the model has no embedding for.
MAX_SEQUENCE_LENGTH = 1025 - 3


class InputError(ValueError):
    """A problem with the user's input that they can fix."""


def prepare_training_frame(
    csv_path: str | os.PathLike[str],
    sequence_col: str | None,
    reward_col: str | None,
    direction: str | int | None,
) -> tuple[pd.DataFrame, int]:
    """Returns (rows with columns prompt, sequence, reward; number of dropped rows)."""
    try:
        df = pd.read_csv(csv_path)
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        raise InputError(f"Could not parse the training CSV: {e}") from e

    sequence_col = sequence_col or "sequence"
    reward_col = reward_col or "reward"
    for label, col in (("sequenceColumn", sequence_col), ("rewardColumn", reward_col)):
        if col not in df.columns:
            raise InputError(
                f"{label} '{col}' is not a column in your CSV. Columns found: {', '.join(map(str, df.columns))}"
            )

    direction = str(direction or "1")
    if direction not in DIRECTION_TOKENS:
        raise InputError(f"direction must be 1 (N-to-C) or 2 (C-to-N); got '{direction}'.")

    # errors="coerce" so a non-numeric reward becomes NaN and is reported as a dropped row below, rather than raising
    # somewhere inside the trainer an hour into the job.
    rewards = pd.to_numeric(df[reward_col], errors="coerce")
    # The tokenizer is character-level with no space token, so an embedded space maps to [UNK] and silently destroys the
    # training signal. Strip rather than reject: a space-separated or wrapped sequence is a common export shape.
    #
    # notna() on the ORIGINAL column, BEFORE astype(str), because astype's handling of a missing cell is
    # pandas-version-dependent: on 2.3.3 astype yields the literal "nan", three real amino-acid letters (N-A-N), so the
    # row would train on the sequence NAN; on 3.x it keeps NaN and the row drops without help.
    present = df[sequence_col].notna()
    sequences = df[sequence_col].astype(str).str.replace(r"\s+", "", regex=True).str.upper()
    # Anything outside the 20 standard residues (plus the ambiguity codes the model's vocabulary carries) is junk to a
    # character-level tokenizer: it maps to [UNK] and degrades the run silently rather than failing it.
    valid_residues = sequences.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYBXZUO]+").fillna(False)
    # Under direction token 2 ProtGPT3 reads and writes residues C-to-N (upstream's dataset builder pairs that token with
    # `seq[::-1]`). A customer CSV is N-to-C by convention, so a direction-2 run has to reverse it.
    if direction == "2":
        sequences = sequences.str[::-1]

    # isfinite rather than notna: `pd.to_numeric` ACCEPTS "inf" / "-inf", and a single infinite reward corrupts the whole
    # batch (wDPO's softmax returns nan for EVERY element; GRPO's mean goes inf and its std nan).
    # float32, not float64: the trainer's collator builds its reward tensor as torch.float32, so a value that is finite
    # here can still overflow to inf THERE (1e39 passes np.isfinite in float64 and is inf in float32).
    with np.errstate(over="ignore"):
        finite_reward = np.isfinite(rewards.astype(np.float32))
    fits = sequences.str.len().between(1, MAX_SEQUENCE_LENGTH)
    keep = finite_reward & present & fits & valid_residues
    dropped = int((~keep).sum())
    rows = pd.DataFrame({"prompt": direction, "sequence": sequences[keep], "reward": rewards[keep]})

    if len(rows) < MIN_TRAINING_ROWS:
        raise InputError(
            f"ProtRL finetuning needs at least {MIN_TRAINING_ROWS} scored sequences; your CSV has {len(rows)} usable. "
            f"{dropped} row(s) were dropped for a blank, non-numeric or infinite score, a blank sequence, a sequence "
            f"longer than {MAX_SEQUENCE_LENGTH} residues, or a sequence containing characters that are not amino acids."
        )
    # Every reward identical gives the group-relative objectives a zero advantage on every row, so the run completes and
    # changes nothing. float32 again: rewards that differ only below float32 precision are ONE value to the collator.
    if rows["reward"].astype(np.float32).nunique() == 1:
        raise InputError(
            f"Every row in '{reward_col}' has the same value ({rows['reward'].iloc[0]}). "
            "Reinforcement learning needs sequences that score differently from each other."
        )
    print(f"protrl-finetune: {len(rows)} training rows ({dropped} dropped), direction token '{direction}'", flush=True)
    return rows, dropped

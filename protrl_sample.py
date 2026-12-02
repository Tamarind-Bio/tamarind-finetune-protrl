"""Sample sequences from a ProtRL-finetuned ProtGPT3 checkpoint: the serving half of the built-in tool.

Vendored from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/run_protrl_sample.py (the sampler),
tool_scripts/run-protrl-inference.sh (batch of 20, the bounds) and get_inputs.py `_protrl_check_config` /
`_protrl_inference_direction` (41243-41432). Upstream's `seq_gen.py` does the same generation but is wired into the online RL
loop; this is that generation contract lifted out and pointed at one checkpoint.

Two things here are load-bearing and both fail SILENTLY, producing repetitive junk like "MMMKKK...GGGG" rather than an error
(upstream README section 7):
  1. The prompt is the DIRECTION token, "1" forward N-to-C or "2" reverse, never "M".
  2. The tokenizer is loaded add_bos_token=True, so encode(prompt) yields [BOS, <direction token>], which is the
     in-distribution prompt the model was trained on.
The tokenizer is character-level (one token per residue), so a generation is read token by token rather than decoded, which is
what lets a non-residue token be refused.

What changed: the direction token is read from the artifact's `tamarind_sidecar.json` (the built-in read it from the model row's
training settings, where a missing value silently became "1"; a missing sidecar value is an error here). Failures raise
RuntimeError instead of SystemExit so the SDK reports them. The config check keeps the sizing pins and drops the allow-list of
config keys, which moves with the transformers version.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DIRECTION_TOKENS = ("1", "2")
SIDECAR_NAME = "tamarind_sidecar.json"
# At most 20 sequences per decode: the batch holds a KV cache per sequence for the whole decode, so this bounds peak GPU
# memory independently of the requested count.
DECODE_BATCH = 20
# ProtGPT3-112M is 208 MiB in bfloat16 and 416 MiB as the Trainer saves it (float32); this is headroom, not a fit.
MAX_WEIGHTS_BYTES = 2 * 1024**3
# Every field from_pretrained reads to SIZE the allocation before it looks at a weight. ProtRL finetunes the 112M checkpoint in
# place and adds no tokens, so each of these must match the base EXACTLY.
BASE_ARCHITECTURE = {
    "model_type": "mixtral",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 8,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "num_local_experts": 8,
    "num_experts_per_tok": 2,
    "max_position_embeddings": 1025,
    "vocab_size": 31,
}
BASE_HEAD_DIM = 64
CONFIG_DTYPES = ("float32", "bfloat16", "float16")

# The alphabet protrl-finetune trains on (protrl_data: valid_residues).
RESIDUE_TOKENS = frozenset("ACDEFGHIKLMNPQRSTVWYBXZUO")


class ModelError(ValueError):
    """The artifact directory is not a ProtRL checkpoint this tool can serve."""


def perplexity(ids, model, prompt_len, eos_token_id):
    """Perplexity over the GENERATED residues of one sampled row.

    `generate` pads every row in a batch out to the longest one, and the pad token here is the EOS token, so scoring the row as
    it comes back makes a sequence's reported perplexity depend on how long its BATCH-MATES happened to be. Score the generated
    span only: drop the prompt, stop at the first EOS, and mask everything else with -100.
    """
    labels = ids.clone()
    labels[:prompt_len] = -100  # the [BOS, direction] prompt is given, not predicted
    generated = ids[prompt_len:]
    eos = (generated == eos_token_id).nonzero()
    if eos.numel():
        # Keep the first EOS as a target (ending the sequence is a real prediction), mask past it.
        labels[prompt_len + int(eos[0]) + 1:] = -100
    if int((labels != -100).sum()) == 0:
        # Nothing was generated at all, so the row is all prompt. An all-masked label row makes the loss nan rather than an
        # error; the caller drops such a row as empty anyway.
        return float("nan")
    with torch.no_grad():
        out = model(ids.unsqueeze(0), labels=labels.unsqueeze(0))
    try:
        return math.exp(out.loss.item())
    except OverflowError:
        return float("inf")


def orient(seq, direction):
    """Return a generation in N-to-C order, whichever direction token produced it.

    Direction token 2 makes ProtGPT3 emit C-to-N (upstream's dataset builder pairs that token with `seq[::-1]`), so the decode
    order is the reverse of the convention every downstream tool assumes.
    """
    return seq[::-1] if str(direction) == "2" else seq


def generated_residues(tokens, stop_tokens):
    """The residues of one generation, or None if it emitted anything that is not a residue.

    The vocabulary also holds the direction tokens, [UNK] and the special tokens. Decoding with skip_special_tokens would drop
    the specials and splice the residues on either side into one protein, so read the tokens up to the first stop token and
    refuse the generation instead.
    """
    residues = []
    for token in tokens:
        if token in stop_tokens:
            break
        if token not in RESIDUE_TOKENS:
            return None
        residues.append(token)
    return "".join(residues)


def generation_budget(max_length, max_positions, prompt_len):
    """New tokens the model can produce before it runs past the positions it was trained on."""
    return max(1, min(max_length, max_positions - prompt_len))


def read_direction(artifact_dir: Path) -> str:
    """The direction token the model was TRAINED with, from the sidecar the trainer wrote into every checkpoint.

    A checkpoint finetuned under token 2 has only ever seen C-to-N residues after that token, so sampling it under token 1 runs
    the policy off its training distribution and returns near-base generations with no error: no silent default here.
    """
    path = Path(artifact_dir) / SIDECAR_NAME
    if not path.is_file():
        raise ModelError(f"{path} is missing: this directory was not written by this tool, so the direction it was trained with is unknown")
    try:
        direction = str(json.loads(path.read_text()).get("direction") or "")
    except (OSError, ValueError) as e:
        raise ModelError(f"{path} is unreadable ({type(e).__name__})") from e
    if direction not in DIRECTION_TOKENS:
        raise ModelError(f"{path} records direction '{direction}', which is not 1 (N-to-C) or 2 (C-to-N)")
    return direction


def check_checkpoint(artifact_dir: Path) -> None:
    """Refuse a directory that does not describe the ProtGPT3-112M architecture (get_inputs._protrl_check_config).

    from_pretrained allocates the layers, width, context and vocabulary config.json names before it reads a weight; ProtRL adds no
    tokens, so every sizing field must equal the base exactly. An omitted one would be read as the Mixtral default, which is far
    larger, so absence is refused as well.
    """
    weights = Path(artifact_dir) / "model.safetensors"
    if not weights.is_file() or not (Path(artifact_dir) / "config.json").is_file():
        raise ModelError("the model directory is missing model.safetensors or config.json")
    if weights.stat().st_size > MAX_WEIGHTS_BYTES:
        raise ModelError(f"its weights are {weights.stat().st_size:,} bytes, over the {MAX_WEIGHTS_BYTES:,}-byte limit")
    try:
        config = json.loads((Path(artifact_dir) / "config.json").read_text())
    except (OSError, ValueError) as e:
        raise ModelError(f"its config.json is unreadable ({type(e).__name__})") from e
    if not isinstance(config, dict):
        raise ModelError("its config.json is not a JSON object")
    for key in ("torch_dtype", "dtype"):
        if config.get(key) is not None and config[key] not in CONFIG_DTYPES:
            raise ModelError(f"its config.json asks for {key} {config[key]!r}")
    if config.get("architectures") != ["MixtralForCausalLM"]:
        raise ModelError(f"its config.json declares architectures {config.get('architectures')!r}")
    for key, expected in BASE_ARCHITECTURE.items():
        if config.get(key) != expected:
            raise ModelError(f"its config.json sets {key} to {config.get(key)!r}, and ProtGPT3-112M is {expected!r}")
    if config.get("head_dim") is not None and config["head_dim"] != BASE_HEAD_DIM:
        raise ModelError(f"its config.json sets head_dim to {config['head_dim']!r}, and ProtGPT3-112M is {BASE_HEAD_DIM!r}")


@dataclass
class Loaded:
    model: Any
    tokenizer: Any
    direction: str
    device: torch.device


def load(artifact_dir: str | os.PathLike[str]) -> Loaded:
    artifact_dir = Path(artifact_dir)
    direction = read_direction(artifact_dir)
    check_checkpoint(artifact_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"protrl-inference: device={device} model={artifact_dir} direction={direction}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(artifact_dir), add_eos_token=False, add_bos_token=True, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(artifact_dir)).to(device).eval()
    return Loaded(model=model, tokenizer=tokenizer, direction=direction, device=device)


def sample(
    ld: Loaded,
    num_sequences: int,
    max_length: int,
    temperature: float,
    top_p: float,
    batch_size: int | None = None,
) -> list[dict[str, Any]]:
    """The generation loop of run_protrl_sample.main: rows design_id, sequence, length, perplexity."""
    tokenizer, model, device = ld.tokenizer, ld.model, ld.device
    batch_size = batch_size or min(DECODE_BATCH, num_sequences)
    input_ids = tokenizer.encode(ld.direction, return_tensors="pt").to(device)
    prompt_len = input_ids.shape[1]
    max_new_tokens = generation_budget(max_length, model.config.max_position_embeddings, prompt_len)
    if max_new_tokens < max_length:
        print(
            f"protrl-inference: max_length {max_length} capped at {max_new_tokens}, "
            f"the context the model has left after its {prompt_len}-token prompt"
        )

    rows: list[dict[str, Any]] = []
    # Bound the retries. The loop decrements by what it ACCEPTED, not by what it attempted, so a model that keeps emitting an
    # immediate EOS would otherwise spin forever; with the bound it fails loudly instead.
    max_attempts = 2 * math.ceil(num_sequences / batch_size) + 2
    attempts = 0
    rejected = 0
    stop_tokens = {tokenizer.eos_token, tokenizer.pad_token}
    while len(rows) < num_sequences and attempts < max_attempts:
        attempts += 1
        # Batched so peak memory is bounded by batch_size rather than by the requested count. A FULL batch every time, NOT one
        # sized to the shortfall (that cannot make progress once it shrinks to 1 and that one sample comes back empty);
        # over-generating is cheap and the tail is trimmed after the loop.
        n = min(batch_size, num_sequences)
        outputs = model.generate(
            input_ids,
            do_sample=True,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=1.0,
            # Everything generate() would otherwise take from the loaded checkpoint is pinned here, because what the
            # checkpoint supplies is its OWNER's to choose. num_beams allocates batch times beams of KV cache. use_cache has to
            # be forced rather than merely bounded: the Trainer saves use_cache=False, and sampling without the cache
            # recomputes the whole prefix per token.
            num_beams=1,
            use_cache=True,
            max_new_tokens=max_new_tokens,
            num_return_sequences=n,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        for ids in outputs:
            # Drop [BOS, direction token] so only the generated protein is kept.
            seq = generated_residues(tokenizer.convert_ids_to_tokens(ids[prompt_len:].tolist()), stop_tokens)
            if seq is None:
                rejected += 1
                continue
            if not seq:
                continue
            # The STRING is reoriented and the ids are not, so the perplexity below still scores the token order the model
            # actually produced.
            seq = orient(seq, ld.direction)
            rows.append(
                {
                    "design_id": f"seq_{len(rows) + 1}",
                    "sequence": seq,
                    "length": len(seq),
                    "perplexity": round(perplexity(ids, model, prompt_len, tokenizer.eos_token_id), 4),
                }
            )
        print(
            f"protrl-inference: {len(rows)}/{num_sequences} sequences"
            f"{f', {rejected} rejected for non-residue tokens' if rejected else ''}",
            flush=True,
        )

    # Trim the over-generation from the full-batch retries, and renumber so design_id is contiguous.
    rows = rows[:num_sequences]
    for i, row in enumerate(rows, start=1):
        row["design_id"] = f"seq_{i}"

    if not rows:
        raise RuntimeError("protrl-inference: the model generated no non-empty sequences")
    if len(rows) < num_sequences:
        # Loud rather than short: a CSV with fewer rows than requested, delivered as a successful job, is the
        # silent-wrong-result case.
        raise RuntimeError(
            f"protrl-inference: asked for {num_sequences} sequences but the model produced only {len(rows)} usable ones in "
            f"{attempts} batches ({rejected} rejected for non-residue tokens). "
            f"Try a different temperature or a longer maximum length."
        )
    return rows

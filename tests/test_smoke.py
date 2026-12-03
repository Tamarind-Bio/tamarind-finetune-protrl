"""CPU smoke: the REAL training path (data table, split, upstream's wDPO / GRPO trainers, LoRA / layers / full, tm_track hooks,
merge-and-save) and the REAL sampler on a tiny fixture, then the conformance checker.

What is stubbed: the ProtGPT3-112M weights. A 2-layer, 32-wide random Mixtral with a character tokenizer built in code to
match the real one (same 31-token vocabulary, same special tokens) stands in for the 218 MB checkpoint, and the sampler's
architecture pin is pointed at it for the serving tests (a separate test checks the pin against the real 112M config values).
Upstream ProtRL (MIT, pinned commit) is the real code: set PROTRL_ROOT to a checkout, or the test downloads the tarball the
Dockerfile uses.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import os
import random
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_SHA = "4f3bbdad4d81dfd8115d8e825ddb3048ec07a7ab"

pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")
pytest.importorskip("tamarind.finetune")

AA = "ACDEFGHIKLMNPQRSTVWY"
VOCAB = ["<|pad|>", "<|bos|>", "<|eos|>", "[UNK]", "1", "2", *"ABCDEFGHIKLMNOPQRSTUVWXYZ"[:25]]


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_conformance", ROOT / "dev" / "check_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def upstream_root(tmp_path_factory) -> str:
    existing = os.environ.get("PROTRL_ROOT")
    if existing and (Path(existing) / "src" / "pLM_weightedDPO.py").exists():
        return existing
    target = tmp_path_factory.mktemp("protrl_upstream")
    url = f"https://github.com/AI4PDLab/ProtRL/archive/{UPSTREAM_SHA}.tar.gz"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except OSError as exc:
        pytest.skip(f"no PROTRL_ROOT and the upstream tarball is unreachable: {exc}")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(target, filter="data")
    return str(next(target.iterdir()))


@pytest.fixture(scope="session")
def tiny_base(tmp_path_factory) -> Path:
    """A random-weight Mixtral plus a tokenizer shaped like ProtGPT3-112M's (LlamaTokenizerFast over a WordLevel
    character vocabulary), written to a directory the way the Dockerfile's snapshot would be."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import MixtralConfig, MixtralForCausalLM, PreTrainedTokenizerFast

    assert len(VOCAB) == 31
    out = tmp_path_factory.mktemp("tiny_protgpt3")
    tok = Tokenizer(models.WordLevel({t: i for i, t in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<|bos|>", eos_token="<|eos|>", pad_token="<|pad|>", unk_token="[UNK]"
    )
    fast.save_pretrained(out)
    torch.manual_seed(0)
    config = MixtralConfig(
        vocab_size=31, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, num_local_experts=2, num_experts_per_tok=2, max_position_embeddings=1025,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, router_aux_loss_coef=0.05,
    )
    MixtralForCausalLM(config).save_pretrained(out, safe_serialization=True)
    return out


def _write_csv(path: Path, n: int = 30) -> None:
    rng = random.Random(1)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seq", "score"])
        for _ in range(n):
            seq = "".join(rng.choice(AA) for _ in range(rng.randint(6, 12)))
            writer.writerow([seq, round(rng.random() * 5, 3)])


@pytest.fixture
def env(tmp_path, monkeypatch, upstream_root, tiny_base):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("epochs", "2")
    monkeypatch.setenv("batchSize", "4")
    monkeypatch.setenv("sequenceColumn", "seq")
    monkeypatch.setenv("rewardColumn", "score")
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT))
    import protrl_sample
    import protrl_train

    monkeypatch.setattr(protrl_train, "PROTRL_ROOT", upstream_root)
    monkeypatch.setattr(protrl_train, "BASE_MODEL_DIR", str(tiny_base))
    # the serving pin describes the real 112M model; point it at the stand-in
    monkeypatch.setattr(protrl_sample, "BASE_ARCHITECTURE", {**protrl_sample.BASE_ARCHITECTURE, "hidden_size": 32,
                        "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
                        "num_key_value_heads": 2, "num_local_experts": 2})
    monkeypatch.setattr(protrl_sample, "BASE_HEAD_DIM", 16)
    csv_path = tmp_path / "scores.csv"
    _write_csv(csv_path)
    monkeypatch.setenv("csvFile", str(csv_path))
    return tmp_path


def _train(env, monkeypatch, **settings) -> Path:
    for key, value in settings.items():
        monkeypatch.setenv(key, str(value))
    import train

    train.main()
    return env / "run"


def _registered(run_dir: Path) -> Path:
    checker = _load_checker()
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    pick = checker.chosen_checkpoint(records, ("val/i_reward_correlation", "max"), run_dir)
    assert pick is not None, "no checkpoint would register"
    return Path(pick[0])


def _conformance(run_dir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/i_reward_correlation:max",
         "--require-file", "tamarind_sidecar.json", "--require-file", "model.safetensors", "--require-file", "config.json",
         "--require-file", "tokenizer.json", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )


def _predict(registered: Path, out: Path, **inputs) -> list[dict]:
    """The SDK's own prediction entry (the same call `python -m tamarind.finetune predict` makes): load, predict, write."""
    from tamarind.finetune import predict as sdk_predict

    import train

    sdk_predict.run(train.ProtRLSampler, weights_dir=registered, inputs=inputs, out=out)
    with out.open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize(
    ("method", "tuning", "direction"),
    [("wdpo", "full", "1"), ("grpo", "lora", "2"), ("wdpo", "layers", "1")],
)
def test_training_and_serving_end_to_end(env, monkeypatch, method, tuning, direction):
    run_dir = _train(env, monkeypatch, method=method, tuningMode=tuning, direction=direction, trainableLayers=1, loraRank=2)

    out = _conformance(run_dir)
    assert out.returncode == 0, out.stdout + out.stderr
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {k for m in metrics for k in m}
    assert {"train/loss", "val/loss", "val/i_reward_correlation"} <= names, sorted(names)
    assert any("final/val/i_reward_correlation" in m for m in metrics), "no step-less final summary"
    assert not any(math.isnan(v) for m in metrics for v in m.values() if isinstance(v, float))
    roles = {json.loads(line)["role"] for line in (run_dir / "datasets.jsonl").read_text().splitlines() if line.strip()}
    assert roles == {"train", "validation"}

    registered = _registered(run_dir)
    sidecar = json.loads((registered / "tamarind_sidecar.json").read_text())
    assert sidecar["direction"] == direction and sidecar["method"] == method and sidecar["tuning_mode"] == tuning
    # a LoRA run is merged: a full model, not an adapter
    assert (registered / "model.safetensors").exists() and not (registered / "adapter_config.json").exists()

    rows = _predict(registered, env / "p.csv", numSequences=5, maxLength=12, temperature=1.0, topP=1.0)
    assert [r["design_id"] for r in rows] == [f"seq_{i}" for i in range(1, 6)]
    assert all(r["sequence"] and int(r["length"]) == len(r["sequence"]) for r in rows)
    assert all(float(r["perplexity"]) > 0 for r in rows)


@pytest.mark.parametrize("method", ["wdpo", "grpo"])
@pytest.mark.parametrize(
    ("held_out_rewards", "batch_size"),
    [
        pytest.param([1.0] * 6, 4, id="every validation row has one reward"),
        # Two rewards in the split, but ProtRL computes each correlation inside one evaluation batch of 3, and each batch is constant.
        pytest.param([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], 3, id="every validation batch has one reward"),
    ],
)
def test_validation_batches_without_reward_variation_report_no_correlation_and_the_last_epoch_ships(
    env, monkeypatch, method, held_out_rewards, batch_size
):
    """Several rewards in training and, in the seeded 20% validation split (6 of 30 rows, taken in order into evaluation batches), none
    within any batch: the guard in setup() passes it. Upstream's Spearman ranks ties by position, so it returns a number (0.8 here) for a
    constant instead of NaN; that number must not be reported, ranked on or logged as the final score."""
    from datasets import Dataset

    count = 30
    split = Dataset.from_list([{"i": i} for i in range(count)]).train_test_split(test_size=0.2, seed=42, shuffle=True)
    held_out = dict(zip(split["test"]["i"], held_out_rewards, strict=True))  # CSV row -> reward, in evaluation order
    rng = random.Random(1)
    path = env / "tied.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seq", "score"])
        for i in range(count):
            seq = "".join(rng.choice(AA) for _ in range(rng.randint(6, 12)))
            writer.writerow([seq, held_out[i] if i in held_out else round(rng.random() * 5, 3)])
    monkeypatch.setenv("csvFile", str(path))

    run_dir = _train(env, monkeypatch, method=method, tuningMode="full", direction="1", epochs=3, batchSize=batch_size)

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {k for m in metrics for k in m}
    assert {"val/loss", "train/i_reward_correlation"} <= names, sorted(names)  # the rest is still reported
    assert not {n for n in names if n.endswith("_correlation") and n.split("/")[0] in ("val", "final")}, sorted(names)
    assert not any(n.startswith("final/val/") for n in names), sorted(names)  # no best epoch to score
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    assert len(records) >= 2  # with the objective absent every evaluation is checkpointed
    assert all("val/i_reward_correlation" not in r["metrics"] for r in records)
    registered = _registered(run_dir)
    assert registered.name == max((Path(r["path"]) for r in records if Path(r["path"]).exists()), key=lambda p: p.name).name


def test_every_consumer_of_the_spearman_correlation_leaves_a_batch_without_variation_undefined(env):
    """The one rule behind the test above: upstream's function, as BOTH trainer modules bind it, is NaN when either side has no
    variation (the training batches of a binary assay included) and is upstream's own number otherwise."""
    import torch

    import protrl_train

    modules = ("src.pLM_GRPO", "src.pLM_weightedDPO")
    protrl_train._methods()
    first = {name: sys.modules[name].spearman_correlation for name in modules}
    protrl_train._methods()
    assert all(sys.modules[name].spearman_correlation is first[name] for name in modules)  # idempotent: no second wrapper stacked
    varied, tied = torch.tensor([0.3, -1.2, 0.8, 0.1]), torch.tensor([1.0, 1.0, 1.0, 1.0])
    for name in modules:
        spearman = sys.modules[name].spearman_correlation
        assert math.isnan(spearman(varied, tied).item()) and math.isnan(spearman(tied, varied).item())
        assert spearman(varied, torch.tensor([1.0, 0.0, 3.0, 2.0])).item() == pytest.approx(0.8)  # upstream's value, unchanged
        assert math.isnan(spearman(varied[:2], torch.tensor([1.0, 2.0])).item())  # under 3 samples: upstream's own NaN


def test_predictor_refuses_a_checkpoint_without_a_direction(env, monkeypatch):
    run_dir = _train(env, monkeypatch, method="wdpo", tuningMode="full", direction="1")
    registered = _registered(run_dir)
    import protrl_sample

    (registered / "tamarind_sidecar.json").write_text(json.dumps({"tool": "protrl-finetune"}))
    with pytest.raises(protrl_sample.ModelError, match="records direction ''"):
        protrl_sample.read_direction(registered)
    (registered / "tamarind_sidecar.json").unlink()
    with pytest.raises(protrl_sample.ModelError, match="is missing"):
        protrl_sample.read_direction(registered)


def test_architecture_pin_matches_the_real_model():
    """The sampler's pin is the real ProtGPT3-112M config (values from its config.json), not the test stand-in."""
    import protrl_sample

    real = {"architectures": ["MixtralForCausalLM"], "head_dim": None, "torch_dtype": "bfloat16", **protrl_sample.BASE_ARCHITECTURE}
    assert real["hidden_size"] == 512 and real["num_hidden_layers"] == 8 and real["num_local_experts"] == 8
    assert real["vocab_size"] == 31 and real["max_position_embeddings"] == 1025


def test_training_table_follows_the_built_in_data_preparation(tmp_path):
    import protrl_data as pd_

    path = tmp_path / "t.csv"
    rows = [("ACDE", 1.0), (" AC DE ", 2.0), ("acdef", 3.0), ("AC*", 4.0), ("", 5.0), ("ACDEFG", "high"), ("MKV", float("inf"))]
    rows += [(f"MKV{'A' * i}", float(i)) for i in range(1, 12)]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence", "reward"])
        writer.writerows(rows)

    table, dropped = pd_.prepare_training_frame(path, None, None, "1")
    assert dropped == 4  # "AC*" (not residues), "" (blank), the non-numeric reward, the infinite reward
    assert set(table["prompt"]) == {"1"} and "ACDE" in set(table["sequence"]) and "ACDEF" in set(table["sequence"])

    reversed_table, _ = pd_.prepare_training_frame(path, None, None, "2")  # direction 2 reverses N-to-C input
    assert reversed_table["sequence"].tolist() == [s[::-1] for s in table["sequence"]]

    with pytest.raises(pd_.InputError, match="direction must be 1"):
        pd_.prepare_training_frame(path, None, None, "3")
    with pytest.raises(pd_.InputError, match="rewardColumn 'nope'"):
        pd_.prepare_training_frame(path, None, "nope", "1")
    few = tmp_path / "few.csv"
    few.write_text("sequence,reward\nMKV,1\nMKVA,2\n")
    with pytest.raises(pd_.InputError, match="at least 10"):
        pd_.prepare_training_frame(few, None, None, "1")
    same = tmp_path / "same.csv"
    same.write_text("sequence,reward\n" + "".join(f"MKV{'A' * i},1.0\n" for i in range(12)))
    with pytest.raises(pd_.InputError, match="same value"):
        pd_.prepare_training_frame(same, None, None, "1")


def test_settings_keep_the_wrappers_non_bound_checks():
    import protrl_train as pt

    base = {"method": "wdpo", "direction": "1", "epochs": 3, "beta": 0.1, "learningRate": 2e-5, "batchSize": 8,
            "irpoRegularisation": True, "tuningMode": "lora", "trainableLayers": 2, "loraRank": 8, "loraAlpha": 16,
            "loraDropout": 0.05, "loraTargets": "attention"}
    ok = pt.settings_from_hyperparameters(base, model_dir="m", csv="c", output="o")
    assert ok.irpo_regularisation and ok.lora_rank == 8
    # IRPO is a wDPO option only
    assert not pt.settings_from_hyperparameters({**base, "method": "grpo"}, model_dir="m", csv="c", output="o").irpo_regularisation
    with pytest.raises(pt.SettingsError, match="requires loraDropout 0"):
        pt.settings_from_hyperparameters({**base, "loraTargets": "attention+experts"}, model_dir="m", csv="c", output="o")
    with pytest.raises(pt.SettingsError, match="at least 2"):
        pt.settings_from_hyperparameters({**base, "batchSize": 1}, model_dir="m", csv="c", output="o")
    with pytest.raises(pt.SettingsError, match="method must be"):
        pt.settings_from_hyperparameters({**base, "method": "reinforce"}, model_dir="m", csv="c", output="o")

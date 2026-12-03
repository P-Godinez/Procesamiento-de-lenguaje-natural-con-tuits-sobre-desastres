"""Unit and smoke tests for Bloque B (BiLSTM, DistilBERT, Inference, CUDA)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import pytest
import torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification

from src.bilstm import BiLSTMClassifier, BiLSTMConfig, Vocab, load_bilstm, train_bilstm
from src.distilbert import DistilBERTDataset, DistilBERTTrainConfig
from src.inference import clear_cache, predict


def _synthetic_df(n: int = 24) -> pd.DataFrame:
    rows = []
    for i in range(n):
        if i % 2 == 0:
            rows.append(
                {
                    "id": i,
                    "keyword": "fire",
                    "location": "CA",
                    "text": f"Massive wildfire near highway {i}, evacuate immediately!",
                    "target": 1,
                }
            )
        else:
            rows.append(
                {
                    "id": i,
                    "keyword": "coffee",
                    "location": "NY",
                    "text": f"Drinking hot coffee and watching a great movie tonight {i}",
                    "target": 0,
                }
            )
    return pd.DataFrame(rows)


def test_cuda_available_and_blackwell_kernel_runs() -> None:
    """Verify CUDA is available on the RTX 5070 Ti and executes a tensor op."""
    assert torch.cuda.is_available(), "Expected CUDA to be available with cu128 PyTorch"
    device = torch.device("cuda")
    x = torch.randn(16, 16, device=device)
    y = x @ x.T
    assert y.shape == (16, 16)
    assert y.device.type == "cuda"


def test_inference_stub_contract(tmp_path: Path) -> None:
    """Verify `predict` contract and graceful stub fallback when weights are absent."""
    clear_cache()
    res_disaster = predict(
        "Huge wildfire spreading fast, evacuate now!",
        model="distilbert",
        models_dir=tmp_path,
    )
    res_safe = predict(
        "Enjoying a quiet Sunday afternoon with friends.",
        model="bilstm",
        models_dir=tmp_path,
    )

    expected_keys = {"label", "label_name", "confidence", "prob_disaster", "model"}
    for res, expected_model in (
        (res_disaster, "distilbert-stub"),
        (res_safe, "bilstm-stub"),
    ):
        assert set(res.keys()) == expected_keys
        assert res["label"] in (0, 1)
        assert res["label_name"] in ("Desastre real", "No desastre")
        assert 0.0 <= res["confidence"] <= 1.0
        assert 0.0 <= res["prob_disaster"] <= 1.0
        assert res["model"] == expected_model

    assert res_disaster["label"] == 1
    assert res_safe["label"] == 0


def test_bilstm_forward_pass() -> None:
    """Verify BiLSTMClassifier forward pass output shape."""
    cfg = BiLSTMConfig(vocab_size=100, embedding_dim=16, hidden_dim=16, num_layers=1)
    model = BiLSTMClassifier(cfg)
    input_ids = torch.randint(0, 100, (4, 12))
    logits = model(input_ids)
    assert logits.shape == (4,)


def test_bilstm_all_padding_empty_tweet_finite_logits() -> None:
    """Verify empty/whitespace-only tweets (all-pad) produce finite, non-extreme logits."""
    vocab = Vocab.build(["wildfire near highway", "coffee movie"], min_freq=1)
    cfg = BiLSTMConfig(
        vocab_size=len(vocab),
        embedding_dim=16,
        hidden_dim=16,
        num_layers=1,
        pad_idx=vocab.pad_idx,
    )
    model = BiLSTMClassifier(cfg)
    model.eval()
    empty_ids = torch.tensor(
        [vocab.encode("", max_len=12), vocab.encode("   ", max_len=12)],
        dtype=torch.long,
    )
    assert torch.all(empty_ids == vocab.pad_idx)
    with torch.no_grad():
        logits = model(empty_ids)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()
    assert (logits.abs() < 100.0).all()


def test_bilstm_train_and_inference_smoke(tmp_path: Path) -> None:
    """End-to-end BiLSTM smoke test on synthetic data + real checkpoint inference."""
    clear_cache()
    train_df = _synthetic_df(24)
    val_df = _synthetic_df(12)
    models_root = tmp_path / "models"
    model_dir = models_root / "bilstm"
    results_dir = tmp_path / "results"

    summary = train_bilstm(
        train_df=train_df,
        val_df=val_df,
        model_dir=model_dir,
        results_dir=results_dir,
        epochs=2,
        batch_size=8,
        embedding_dim=16,
        hidden_dim=16,
        num_layers=1,
        max_len=16,
        min_freq=1,
        seed=42,
    )

    assert (model_dir / "bilstm.pt").exists()
    assert (model_dir / "vocab.json").exists()
    assert (model_dir / "config.json").exists()
    assert (results_dir / "bilstm_metrics.json").exists()
    assert (results_dir / "bilstm_preds.csv").exists()
    assert (results_dir / "figures" / "bilstm_cm.png").exists()

    metrics = json.loads((results_dir / "bilstm_metrics.json").read_text(encoding="utf-8"))
    assert "f1" in metrics and "accuracy" in metrics
    assert summary["metrics"]["f1"] == metrics["f1"]

    loaded_model, loaded_vocab, loaded_cfg, _ = load_bilstm(model_dir=model_dir)
    assert isinstance(loaded_vocab, Vocab)
    assert loaded_cfg.vocab_size == len(loaded_vocab)
    assert isinstance(loaded_model, BiLSTMClassifier)

    pred = predict("Wildfire evacuate now!", model="bilstm", models_dir=models_root)
    assert pred["model"] == "bilstm"
    assert pred["label"] in (0, 1)
    assert 0.0 <= pred["prob_disaster"] <= 1.0


def test_distilbert_config_dataset_and_tiny_forward() -> None:
    """Smoke test DistilBERT config, dataset, and tiny model forward pass (offline-safe)."""
    cfg = DistilBERTTrainConfig(epochs=1, batch_size=4, max_len=16, seed=42)
    assert cfg.model_name == "distilbert-base-uncased"
    assert cfg.seed == 42

    class _DummyTokenizer:
        def __call__(self, texts, truncation=True, padding="max_length", max_length=16, return_tensors="pt"):
            n = len(texts)
            return {
                "input_ids": torch.ones((n, max_length), dtype=torch.long),
                "attention_mask": torch.ones((n, max_length), dtype=torch.long),
            }

    ds = DistilBERTDataset(
        texts=["Earthquake reported downtown", "Nice sunny day at the park"],
        tokenizer=_DummyTokenizer(),  # type: ignore[arg-type]
        labels=[1, 0],
        max_len=16,
    )
    assert len(ds) == 2
    sample = ds[0]
    assert sample["input_ids"].shape == (16,)
    assert sample["attention_mask"].shape == (16,)
    assert int(sample["labels"].item()) == 1

    tiny_hf_cfg = DistilBertConfig(
        vocab_size=128,
        dim=32,
        n_layers=1,
        n_heads=2,
        hidden_dim=64,
        num_labels=2,
    )
    tiny_model = DistilBertForSequenceClassification(tiny_hf_cfg)
    out = tiny_model(
        input_ids=sample["input_ids"].unsqueeze(0),
        attention_mask=sample["attention_mask"].unsqueeze(0),
    )
    assert out.logits.shape == (1, 2)

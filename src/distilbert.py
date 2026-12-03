"""DistilBERT tweet disaster classifier (Bloque B).

Clean, reproducible HuggingFace `distilbert-base-uncased` fine-tuning pipeline:
- PyTorch `Dataset` / `DataLoader` with `AutoTokenizer`
- Mixed precision (`bf16` on RTX 5070 Ti / Ampere+, `fp16` fallback on older CUDA)
- AdamW + linear warmup/decay schedule + gradient clipping
- Early stopping on validation F1 with best checkpoint saved to `models/distilbert/`
- Evaluation artifact export (`results/distilbert_metrics.json`,
  `results/distilbert_preds.csv`, `results/figures/distilbert_cm.png`),
  compatible with `src/evaluate.py` when present.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from src.bilstm import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    REPO_ROOT,
    _amp_dtype,
    _get_device,
    save_evaluation_artifacts,
    set_seed,
)

DEFAULT_MODEL_NAME = "distilbert-base-uncased"
DEFAULT_DISTILBERT_DIR = REPO_ROOT / "models" / "distilbert"

logger = logging.getLogger(__name__)


@dataclass
class DistilBERTTrainConfig:
    model_name: str = DEFAULT_MODEL_NAME
    max_len: int = 128
    batch_size: int = 32
    eval_batch_size: int = 64
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 4
    patience: int = 2
    seed: int = 42


class DistilBERTDataset(Dataset):
    """PyTorch Dataset returning tokenized tensors for DistilBERT."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: PreTrainedTokenizerBase,
        labels: Optional[Sequence[int]] = None,
        max_len: int = 128,
    ) -> None:
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = (
            torch.tensor(list(labels), dtype=torch.long) if labels is not None else None
        )

    def __len__(self) -> int:
        return int(self.encodings["input_ids"].size(0))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


@torch.no_grad()
def predict_proba_distilbert(
    model: PreTrainedModel,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Return class-1 probabilities for all items in a DataLoader."""
    model.eval()
    probs: List[np.ndarray] = []
    amp_dtype = _amp_dtype(device)
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
        batch_probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        probs.append(batch_probs)
    return np.concatenate(probs, axis=0) if probs else np.array([], dtype=np.float32)


def train_distilbert(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    model_dir: Path = DEFAULT_DISTILBERT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    config: Optional[DistilBERTTrainConfig] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Fine-tune DistilBERT on `train_df` / `val_df`, save best checkpoint and artifacts."""
    cfg = config or DistilBERTTrainConfig()
    set_seed(cfg.seed)
    device = device or _get_device()
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    hf_config = AutoConfig.from_pretrained(
        cfg.model_name,
        num_labels=2,
        id2label={0: "No desastre", 1: "Desastre real"},
        label2id={"No desastre": 0, "Desastre real": 1},
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, config=hf_config
    ).to(device)

    train_ds = DistilBERTDataset(
        texts=train_df["text"].astype(str).tolist(),
        tokenizer=tokenizer,
        labels=train_df["target"].astype(int).tolist(),
        max_len=cfg.max_len,
    )
    val_ds = DistilBERTDataset(
        texts=val_df["text"].astype(str).tolist(),
        tokenizer=tokenizer,
        labels=val_df["target"].astype(int).tolist(),
        max_len=cfg.max_len,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.eval_batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    total_steps = max(len(train_loader) * cfg.epochs, 1)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    amp_dtype = _amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_val_f1 = -1.0
    best_probs: Optional[np.ndarray] = None
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []
    y_val = val_df["target"].astype(int).to_numpy()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()
            total_loss += float(loss.item()) * len(labels)

        avg_loss = total_loss / max(len(train_ds), 1)
        val_probs = predict_proba_distilbert(model, val_loader, device)
        val_preds = (val_probs >= 0.5).astype(int)
        val_f1 = float(f1_score(y_val, val_preds, zero_division=0))

        history.append(
            {"epoch": epoch, "train_loss": round(avg_loss, 4), "val_f1": round(val_f1, 4)}
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_probs = val_probs
            epochs_no_improve = 0
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            (model_dir / "train_config.json").write_text(
                json.dumps(asdict(cfg), indent=2), encoding="utf-8"
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    if test_df is not None:
        best_model, best_tok, best_dev = load_distilbert(
            model_dir=model_dir, device=device
        )
        test_ds = DistilBERTDataset(
            texts=test_df["text"].astype(str).tolist(),
            tokenizer=best_tok,
            labels=test_df["target"].astype(int).tolist(),
            max_len=cfg.max_len,
        )
        test_loader = DataLoader(test_ds, batch_size=cfg.eval_batch_size, shuffle=False)
        eval_probs = predict_proba_distilbert(best_model, test_loader, best_dev)
        eval_preds = (eval_probs >= 0.5).astype(int)
        eval_y = test_df["target"].astype(int).to_numpy()
        eval_ids = test_df["id"].tolist() if "id" in test_df.columns else None
    else:
        if best_probs is None:
            best_probs = predict_proba_distilbert(model, val_loader, device)
        eval_probs = best_probs
        eval_preds = (eval_probs >= 0.5).astype(int)
        eval_y = y_val
        eval_ids = val_df["id"].tolist() if "id" in val_df.columns else None

    metrics = save_evaluation_artifacts(
        model_name="distilbert",
        y_true=eval_y,
        y_pred=eval_preds,
        y_prob=eval_probs,
        ids=eval_ids,
        results_dir=results_dir,
    )

    robustness: Optional[Dict[str, Any]] = None
    if test_df is not None and Path(results_dir).resolve() == DEFAULT_RESULTS_DIR.resolve():
        try:
            from src.evaluate import robustness_report  # type: ignore

            best_model, best_tok, best_dev = load_distilbert(
                model_dir=model_dir, device=device
            )

            def _predict_batch(texts: List[str]) -> List[int]:
                ds = DistilBERTDataset(texts=texts, tokenizer=best_tok, max_len=cfg.max_len)
                loader = DataLoader(ds, batch_size=cfg.eval_batch_size, shuffle=False)
                probs = predict_proba_distilbert(best_model, loader, best_dev)
                return (probs >= 0.5).astype(int).tolist()

            robustness = robustness_report(
                model_name="distilbert",
                predict_fn=_predict_batch,
                texts=test_df["text"].astype(str).tolist(),
                y_true=eval_y,
            )
        except Exception as exc:
            logger.warning("robustness_report failed for distilbert: %s", exc)

    return {
        "metrics": metrics,
        "robustness": robustness,
        "best_val_f1": round(best_val_f1, 4),
        "history": history,
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "model_dir": str(model_dir),
    }


def load_distilbert(
    model_dir: Path = DEFAULT_DISTILBERT_DIR,
    device: Optional[torch.device] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase, torch.device]:
    """Load a fine-tuned DistilBERT model and tokenizer from `model_dir`."""
    model_dir = Path(model_dir)
    device = device or _get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    return model, tokenizer, device


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT disaster classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DISTILBERT_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_path = args.data_dir / "train.csv"
    val_path = args.data_dir / "val.csv"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Expected processed splits at {train_path} and {val_path}. "
            "Run Bloque A preprocessing first."
        )

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_path = args.data_dir / "test.csv"
    test_df = pd.read_csv(test_path) if test_path.exists() else None
    cfg = DistilBERTTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_len=args.max_len,
        seed=args.seed,
    )
    summary = train_distilbert(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
        config=cfg,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

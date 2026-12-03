"""BiLSTM tweet disaster classifier (Bloque B).

Clean, reproducible PyTorch implementation with:
- Regex tokenizer and frequency-filtered vocabulary (`Vocab`)
- PyTorch `Dataset` / `DataLoader`
- `BiLSTMClassifier` (Embedding + BiLSTM + Dropout + Linear)
- Training loop with AdamW, gradient clipping, early stopping on validation F1,
  mixed precision (`bf16`/`fp16`) on CUDA, and best checkpoint saving to `models/bilstm/`
- Evaluation artifact export (`results/bilstm_metrics.json`, `results/bilstm_preds.csv`,
  `results/figures/bilstm_cm.png`), compatible with `src/evaluate.py` when present.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "bilstm"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
TOKEN_RE = re.compile(r"[a-z0-9']+|[!?#@]")

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize(text: str) -> List[str]:
    """Simple, deterministic tweet tokenizer."""
    if not isinstance(text, str):
        return []
    cleaned = re.sub(r"https?://\S+|www\.\S+", " <url> ", text.lower())
    return TOKEN_RE.findall(cleaned)


class Vocab:
    """Word-to-index vocabulary with padding and unknown tokens."""

    def __init__(self, stoi: Dict[str, int]) -> None:
        self.stoi = stoi
        self.itos = {idx: tok for tok, idx in stoi.items()}
        self.pad_idx = stoi[PAD_TOKEN]
        self.unk_idx = stoi[UNK_TOKEN]

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        min_freq: int = 2,
        max_size: int = 20000,
    ) -> "Vocab":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))
        stoi: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for token, freq in counter.most_common(max_size):
            if freq < min_freq:
                break
            if token not in stoi:
                stoi[token] = len(stoi)
        return cls(stoi)

    def encode(self, text: str, max_len: int = 64) -> List[int]:
        tokens = tokenize(text)[:max_len]
        ids = [self.stoi.get(tok, self.unk_idx) for tok in tokens]
        if len(ids) < max_len:
            ids.extend([self.pad_idx] * (max_len - len(ids)))
        return ids

    def __len__(self) -> int:
        return len(self.stoi)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.stoi, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        stoi = json.loads(path.read_text(encoding="utf-8"))
        return cls(stoi)


class TweetDataset(Dataset):
    """PyTorch Dataset for tokenized tweets."""

    def __init__(
        self,
        texts: Sequence[str],
        vocab: Vocab,
        labels: Optional[Sequence[int]] = None,
        max_len: int = 64,
    ) -> None:
        self.encodings = [vocab.encode(t, max_len=max_len) for t in texts]
        self.labels = list(labels) if labels is not None else None

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item: Dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(self.encodings[idx], dtype=torch.long)
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


@dataclass
class BiLSTMConfig:
    vocab_size: int
    embedding_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    max_len: int = 64
    pad_idx: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 15
    patience: int = 4
    seed: int = 42


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM binary classifier with max+mean pooling."""

    def __init__(self, config: BiLSTMConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=config.pad_idx,
        )
        self.lstm = nn.LSTM(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.fc = nn.Linear(config.hidden_dim * 4, 1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != self.config.pad_idx).unsqueeze(-1)  # (B, L, 1)
        emb = self.dropout(self.embedding(input_ids))
        out, _ = self.lstm(emb)  # (B, L, 2H)

        # Masked mean pooling
        lengths = mask.sum(dim=1).clamp(min=1)
        mean_pool = (out * mask).sum(dim=1) / lengths

        # Masked max pooling (zero out rows with 0 non-pad tokens)
        has_tokens = mask.any(dim=1)  # (B, 1)
        masked_out = out.masked_fill(~mask, -1e4)
        max_pool, _ = masked_out.max(dim=1)
        max_pool = torch.where(has_tokens, max_pool, torch.zeros_like(max_pool))

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        logits = self.fc(self.dropout(pooled)).squeeze(-1)
        return logits


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _amp_dtype(device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def predict_proba_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Return class-1 probabilities for all items in a DataLoader."""
    model.eval()
    probs: List[np.ndarray] = []
    amp_dtype = _amp_dtype(device)
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            logits = model(input_ids)
        batch_probs = torch.sigmoid(logits).float().cpu().numpy()
        probs.append(batch_probs)
    return np.concatenate(probs, axis=0) if probs else np.array([], dtype=np.float32)


def save_evaluation_artifacts(
    model_name: str,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[float],
    ids: Optional[Sequence[Any]] = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> Dict[str, Any]:
    """Save metrics JSON, predictions CSV, and confusion matrix PNG.

    Delegates to `src.evaluate.evaluate_model` if Bloque A's module is available,
    otherwise writes the standard Bloque B artifacts directly.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    if Path(results_dir).resolve() == DEFAULT_RESULTS_DIR.resolve():
        try:
            from src.evaluate import evaluate_model  # type: ignore

            return evaluate_model(
                model_name=model_name,
                y_true=y_true_arr,
                y_pred=y_pred_arr,
                y_prob=y_prob_arr,
                ids=ids,
            )
        except ImportError:
            logger.warning(
                "src.evaluate.evaluate_model not found; using built-in artifact exporter for '%s'.",
                model_name,
            )
        except Exception as exc:
            logger.warning(
                "src.evaluate.evaluate_model failed (%s); falling back to built-in artifact exporter for '%s'.",
                exc,
                model_name,
            )

    results_dir = Path(results_dir)
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics: Dict[str, Any] = {
        "model": model_name,
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
    }
    if len(np.unique(y_true_arr)) > 1:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4)

    metrics_path = results_dir / f"{model_name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    preds_df = pd.DataFrame(
        {
            "id": list(ids) if ids is not None else list(range(len(y_true_arr))),
            "y_true": y_true_arr,
            "y_pred": y_pred_arr,
            "y_prob": np.round(y_prob_arr, 6),
        }
    )
    preds_df.to_csv(results_dir / f"{model_name}_preds.csv", index=False)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["No desastre (0)", "Desastre (1)"],
        yticklabels=["No desastre (0)", "Desastre (1)"],
        ylabel="Etiqueta real",
        xlabel="Predicción",
        title=f"Matriz de Confusión — {model_name}",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(figures_dir / f"{model_name}_cm.png", dpi=150)
    plt.close(fig)

    return metrics


def train_bilstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    model_dir: Path = DEFAULT_MODEL_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    embedding_dim: int = 128,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    max_len: int = 64,
    min_freq: int = 2,
    patience: int = 4,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train BiLSTM on `train_df` / `val_df`, save best checkpoint and evaluation artifacts."""
    set_seed(seed)
    device = device or _get_device()
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab = Vocab.build(train_df["text"].astype(str).tolist(), min_freq=min_freq)
    config = BiLSTMConfig(
        vocab_size=len(vocab),
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        max_len=max_len,
        pad_idx=vocab.pad_idx,
        lr=lr,
        batch_size=batch_size,
        epochs=epochs,
        patience=patience,
        seed=seed,
    )

    train_ds = TweetDataset(
        train_df["text"].astype(str).tolist(),
        vocab=vocab,
        labels=train_df["target"].astype(int).tolist(),
        max_len=max_len,
    )
    val_ds = TweetDataset(
        val_df["text"].astype(str).tolist(),
        vocab=vocab,
        labels=val_df["target"].astype(int).tolist(),
        max_len=max_len,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = BiLSTMClassifier(config).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.weight_decay)

    amp_dtype = _amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_val_f1 = -1.0
    best_probs: Optional[np.ndarray] = None
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []
    y_val = val_df["target"].astype(int).to_numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                logits = model(input_ids)
                loss = criterion(logits, labels)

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

            total_loss += float(loss.item()) * len(labels)

        avg_loss = total_loss / max(len(train_ds), 1)
        val_probs = predict_proba_loader(model, val_loader, device)
        val_preds = (val_probs >= 0.5).astype(int)
        val_f1 = float(f1_score(y_val, val_preds, zero_division=0))

        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_f1": round(val_f1, 4)})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_probs = val_probs
            epochs_no_improve = 0
            torch.save(model.state_dict(), model_dir / "bilstm.pt")
            vocab.save(model_dir / "vocab.json")
            (model_dir / "config.json").write_text(
                json.dumps(asdict(config), indent=2), encoding="utf-8"
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if test_df is not None:
        best_model, best_vocab, best_cfg, best_dev = load_bilstm(
            model_dir=model_dir, device=device
        )
        test_ds = TweetDataset(
            test_df["text"].astype(str).tolist(),
            vocab=best_vocab,
            labels=test_df["target"].astype(int).tolist(),
            max_len=best_cfg.max_len,
        )
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        eval_probs = predict_proba_loader(best_model, test_loader, best_dev)
        eval_preds = (eval_probs >= 0.5).astype(int)
        eval_y = test_df["target"].astype(int).to_numpy()
        eval_ids = test_df["id"].tolist() if "id" in test_df.columns else None
    else:
        if best_probs is None:
            best_probs = predict_proba_loader(model, val_loader, device)
        eval_probs = best_probs
        eval_preds = (eval_probs >= 0.5).astype(int)
        eval_y = y_val
        eval_ids = val_df["id"].tolist() if "id" in val_df.columns else None

    metrics = save_evaluation_artifacts(
        model_name="bilstm",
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

            best_model, best_vocab, best_cfg, best_dev = load_bilstm(
                model_dir=model_dir, device=device
            )

            def _predict_batch(texts: List[str]) -> List[int]:
                ds = TweetDataset(texts, vocab=best_vocab, max_len=best_cfg.max_len)
                loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
                probs = predict_proba_loader(best_model, loader, best_dev)
                return (probs >= 0.5).astype(int).tolist()

            robustness = robustness_report(
                model_name="bilstm",
                predict_fn=_predict_batch,
                texts=test_df["text"].astype(str).tolist(),
                y_true=eval_y,
            )
        except Exception as exc:
            logger.warning("robustness_report failed for bilstm: %s", exc)

    return {
        "metrics": metrics,
        "robustness": robustness,
        "best_val_f1": round(best_val_f1, 4),
        "history": history,
        "device": str(device),
        "model_dir": str(model_dir),
    }


def load_bilstm(
    model_dir: Path = DEFAULT_MODEL_DIR,
    device: Optional[torch.device] = None,
) -> Tuple[BiLSTMClassifier, Vocab, BiLSTMConfig, torch.device]:
    """Load a saved BiLSTM checkpoint, vocabulary, and config."""
    model_dir = Path(model_dir)
    device = device or _get_device()
    config_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config = BiLSTMConfig(**config_dict)
    vocab = Vocab.load(model_dir / "vocab.json")
    model = BiLSTMClassifier(config).to(device)
    state_dict = torch.load(model_dir / "bilstm.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, vocab, config, device


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiLSTM disaster tweet classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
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
    summary = train_bilstm(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

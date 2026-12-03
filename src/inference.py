"""Inference contract (Bloque B -> Bloque C).

Exposes `predict(text, model="distilbert")` so `app.py` can be developed
independently and wired to the final trained checkpoint without API changes.

Loads trained checkpoints lazily from `models/distilbert/` or `models/bilstm/`
when present, and gracefully falls back to the keyword stub (`<model>-stub`)
if weights have not been trained/downloaded yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"

_CACHE: Dict[str, Any] = {}
_STUB_KEYWORDS = (
    "fire",
    "earthquake",
    "flood",
    "evacuate",
    "wildfire",
    "tsunami",
    "crash",
)


def clear_cache() -> None:
    """Clear lazily loaded model cache (useful for testing)."""
    _CACHE.clear()


def _format_response(prob_disaster: float, model_name: str) -> Dict[str, Any]:
    prob = float(min(max(prob_disaster, 0.0), 1.0))
    label = 1 if prob >= 0.5 else 0
    confidence = prob if label == 1 else (1.0 - prob)
    return {
        "label": label,
        "label_name": "Desastre real" if label == 1 else "No desastre",
        "confidence": round(confidence, 4),
        "prob_disaster": round(prob, 4),
        "model": model_name,
    }


def _stub_predict(text: str, model: str) -> Dict[str, Any]:
    text_lower = text.lower()
    prob = 0.82 if any(k in text_lower for k in _STUB_KEYWORDS) else 0.18
    return _format_response(prob_disaster=prob, model_name=f"{model}-stub")


def _predict_distilbert(text: str, model_dir: Path) -> Optional[Dict[str, Any]]:
    if not (model_dir / "config.json").exists():
        return None

    import torch

    from src.distilbert import load_distilbert

    cache_key = f"distilbert::{model_dir.resolve()}"
    if cache_key not in _CACHE:
        _CACHE[cache_key] = load_distilbert(model_dir=model_dir)

    hf_model, tokenizer, device = _CACHE[cache_key]
    encoded = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        logits = hf_model(**encoded).logits
        prob = float(torch.softmax(logits.float(), dim=-1)[0, 1].item())
    return _format_response(prob_disaster=prob, model_name="distilbert")


def _predict_bilstm(text: str, model_dir: Path) -> Optional[Dict[str, Any]]:
    required = ("bilstm.pt", "vocab.json", "config.json")
    if not all((model_dir / fname).exists() for fname in required):
        return None

    import torch

    from src.bilstm import load_bilstm

    cache_key = f"bilstm::{model_dir.resolve()}"
    if cache_key not in _CACHE:
        _CACHE[cache_key] = load_bilstm(model_dir=model_dir)

    bilstm_model, vocab, config, device = _CACHE[cache_key]
    input_ids = torch.tensor(
        [vocab.encode(text, max_len=config.max_len)],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        logits = bilstm_model(input_ids)
        prob = float(torch.sigmoid(logits.float())[0].item())
    return _format_response(prob_disaster=prob, model_name="bilstm")


def predict(
    text: str,
    model: str = "distilbert",
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Classify a tweet as disaster (1) or non-disaster (0).

    Args:
        text: Raw tweet text.
        model: One of {"distilbert", "bilstm", "baseline"}.
        models_dir: Base directory containing trained model subdirectories.

    Returns:
        Dict with keys:
            - label (int): 1 (disaster) or 0 (non-disaster)
            - label_name (str): "Desastre real" or "No desastre"
            - confidence (float): Probability of the predicted class [0.0, 1.0]
            - prob_disaster (float): Probability of class 1 [0.0, 1.0]
            - model (str): Name of the model used (or "<model>-stub" if untrained)
    """
    model_key = model.strip().lower()
    base_dir = Path(models_dir)

    if model_key == "distilbert":
        result = _predict_distilbert(text, base_dir / "distilbert")
        if result is not None:
            return result
    elif model_key == "bilstm":
        result = _predict_bilstm(text, base_dir / "bilstm")
        if result is not None:
            return result

    return _stub_predict(text, model_key)

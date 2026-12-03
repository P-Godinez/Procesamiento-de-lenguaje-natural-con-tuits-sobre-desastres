"""Inference contract (Bloque B -> Bloque C).

Exposes `predict(text, model="distilbert")` so `app.py` can be developed
independently and wired to the final trained checkpoint without API changes.
"""

from __future__ import annotations

from typing import Dict, Any


def predict(text: str, model: str = "distilbert") -> Dict[str, Any]:
    """Classify a tweet as disaster (1) or non-disaster (0).

    Args:
        text: Raw tweet text.
        model: One of {"distilbert", "bilstm", "baseline"}.

    Returns:
        Dict with keys:
            - label (int): 1 (disaster) or 0 (non-disaster)
            - label_name (str): "Desastre real" or "No desastre"
            - confidence (float): Probability of the predicted class [0.0, 1.0]
            - prob_disaster (float): Probability of class 1 [0.0, 1.0]
            - model (str): Name of the model used
    """
    # TODO (Bloque B): replace placeholder with trained DistilBERT / BiLSTM / Baseline loaders.
    text_lower = text.lower()
    keywords = ("fire", "earthquake", "flood", "evacuate", "wildfire", "tsunami", "crash")
    prob = 0.82 if any(k in text_lower for k in keywords) else 0.18
    label = 1 if prob >= 0.5 else 0
    return {
        "label": label,
        "label_name": "Desastre real" if label == 1 else "No desastre",
        "confidence": prob if label == 1 else round(1.0 - prob, 4),
        "prob_disaster": prob,
        "model": f"{model}-stub",
    }

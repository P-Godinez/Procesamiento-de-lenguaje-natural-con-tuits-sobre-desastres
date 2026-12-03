"""Unit and smoke tests for Bloque C (Gradio demo, handlers, and results loaders)."""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import (
    DRIVE_WEIGHTS_URL,
    FAILURE_EXAMPLES,
    MODEL_CHOICES,
    SUCCESS_EXAMPLES,
    build_demo,
    build_weights_banner,
    load_confusion_matrices,
    load_error_analysis,
    load_metrics_table,
    load_robustness_table,
    predict_all_models,
    predict_handler,
    sanitize_markdown_for_gradio,
)


def test_build_demo_returns_blocks() -> None:
    """Verify `build_demo()` constructs a valid `gr.Blocks` app."""
    demo = build_demo()
    assert isinstance(demo, gr.Blocks)
    assert set(MODEL_CHOICES.values()) == {"distilbert", "bilstm", "baseline"}


def test_predict_handler_all_three_models(tmp_path: Path) -> None:
    """Verify `predict_handler` works for DistilBERT, BiLSTM, and Baseline (real + stub)."""
    tweet = "Forest fire near La Ronge Sask. Canada. Residents ordered to evacuate immediately."

    for model_label in (
        "DistilBERT (Recomendado)",
        "BiLSTM (PyTorch)",
        "Baseline (TF-IDF + LogReg)",
    ):
        probs, status = predict_handler(tweet, model_label)
        assert set(probs.keys()) == {"Desastre real", "No desastre"}
        assert 0.0 <= probs["Desastre real"] <= 1.0
        assert 0.0 <= probs["No desastre"] <= 1.0
        assert abs((probs["Desastre real"] + probs["No desastre"]) - 1.0) <= 1e-3
        assert "Latencia:" in status
        assert "ms" in status
        assert "—" not in status

    # Verify graceful stub fallback & Drive banner when models_dir/results_dir are empty
    banner = build_weights_banner(models_dir=tmp_path)
    assert DRIVE_WEIGHTS_URL in banner
    assert "—" not in banner

    probs_stub, status_stub = predict_handler(
        tweet, "DistilBERT (Recomendado)", models_dir=tmp_path, results_dir=tmp_path
    )
    assert "distilbert-stub" in status_stub
    assert probs_stub["Desastre real"] >= 0.5

    probs_base_stub, status_base_stub = predict_handler(
        tweet, "Baseline (TF-IDF + LogReg)", models_dir=tmp_path, results_dir=tmp_path
    )
    assert "baseline-stub" in status_base_stub
    assert probs_base_stub["Desastre real"] >= 0.5


def test_empty_input_handling() -> None:
    """Verify empty and whitespace-only inputs are handled gracefully without crashing."""
    for bad_input in ("", "   ", "\n\t  "):
        probs, status = predict_handler(bad_input, "DistilBERT (Recomendado)")
        assert probs == {}
        assert "no vacío" in status.lower()

        res_all = predict_all_models(bad_input)
        assert len(res_all) == 6
        for idx in (0, 2, 4):
            assert res_all[idx] == {}
        for idx in (1, 3, 5):
            assert "no vacío" in res_all[idx].lower()


def test_predict_all_models_parallel() -> None:
    """Verify `predict_all_models` runs DistilBERT, BiLSTM, and Baseline concurrently."""
    tweet = "Forest fire near La Ronge Sask. Canada. Residents ordered to evacuate immediately."
    db_p, db_s, bl_p, bl_s, base_p, base_s = predict_all_models(tweet)
    for probs, status in ((db_p, db_s), (bl_p, bl_s), (base_p, base_s)):
        assert set(probs.keys()) == {"Desastre real", "No desastre"}
        assert 0.0 <= probs["Desastre real"] <= 1.0
        assert "Latencia:" in status
        assert "—" not in status


def test_latex_and_em_dash_sanitization() -> None:
    """Verify LaTeX math tokens and em dashes are cleaned for Gradio Markdown."""
    raw = "Test ($n = 1{,}124$) — sig. $\\alpha=0.05$, $\\epsilon = 0.05$, $p$."
    cleaned = sanitize_markdown_for_gradio(raw)
    assert "$" not in cleaned
    assert "—" not in cleaned
    assert "n = 1,124" in cleaned
    assert "α = 0.05" in cleaned
    assert "ε = 0.05" in cleaned

    err_md = load_error_analysis()
    assert "$" not in err_md
    assert "—" not in err_md
    assert "Caso 1" in err_md


def test_example_groups_only_fill_tweet_input() -> None:
    """Verify both example groups exist and each row has only the tweet text (1 item)."""
    assert len(SUCCESS_EXAMPLES) == 3
    assert len(FAILURE_EXAMPLES) == 4
    for row in SUCCESS_EXAMPLES + FAILURE_EXAMPLES:
        assert isinstance(row, list) and len(row) == 1
        assert isinstance(row[0], str) and len(row[0].strip()) > 0


def test_results_loaders(tmp_path: Path) -> None:
    """Verify results loaders parse real Bloque A/B artifacts and degrade safely if missing."""
    metrics_df = load_metrics_table()
    assert isinstance(metrics_df, pd.DataFrame)
    assert len(metrics_df) == 3
    assert set(metrics_df.columns) >= {
        "Modelo",
        "F1",
        "Precisión",
        "Recall",
        "Accuracy",
        "McNemar vs Baseline",
    }

    robust_df = load_robustness_table()
    assert isinstance(robust_df, pd.DataFrame)
    assert len(robust_df) == 3

    cms = load_confusion_matrices()
    assert len(cms) == 3
    for img_path, caption in cms:
        assert Path(img_path).exists()
        assert caption

    # Safe fallback when results_dir is empty
    assert len(load_confusion_matrices(tmp_path)) == 0
    assert "no encontrado" in load_error_analysis(tmp_path).lower()

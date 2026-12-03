"""Demo interactiva en Gradio para clasificacion de tuits sobre desastres (Bloque C).

Consume el contrato `src.inference.predict(text, model=...)` para DistilBERT y BiLSTM,
carga `results/baseline_model.joblib` para Baseline (TF-IDF + LogReg) y lee dinamicamente
los artefactos de evaluacion generados por Bloque A y Bloque B en `results/`.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import joblib
import pandas as pd

from src.inference import predict

REPO_ROOT = Path(__file__).resolve().parent
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"
DRIVE_WEIGHTS_URL = (
    "https://drive.google.com/file/d/1QoNaph0jtlPzzAeABWuhGcO8k7rPqknN/view?usp=drivesdk"
)

MODEL_CHOICES: Dict[str, str] = {
    "DistilBERT (Recomendado)": "distilbert",
    "BiLSTM (PyTorch)": "bilstm",
    "Baseline (TF-IDF + LogReg)": "baseline",
}

SUCCESS_EXAMPLES: List[List[str]] = [
    ["Forest fire near La Ronge Sask. Canada. Residents ordered to evacuate immediately."],
    ["Magnitude 6.2 earthquake hits coastal town; multiple buildings collapsed and power is out."],
    ["My new mixtape is straight fire, literally blowing up the charts right now!"],
]

FAILURE_EXAMPLES: List[List[str]] = [
    ["People with netflix there's a really good documentary about Hiroshima narrated by John Hurt. 2 Parter that interviews Pilots + Survivors."],
    ["#hot  C-130 specially modified to land in a stadium and rescue hostages in Iran in 1980 http://t.co/zY3hpdJNwg #prebreak #best"],
    ["And please don't flood poor @RobertBEnglund's mentions. He's put in his work!"],
    ["Zayn Malik &amp; Perrie Edwards End Engagement: She's 'Devastated' http://t.co/GedOxSPpL9"],
]

_BASELINE_CACHE: Dict[str, Any] = {}


def sanitize_markdown_for_gradio(text: str) -> str:
    """Convert inline LaTeX math tokens and em dashes into clean plain text / Unicode."""
    def _clean_math(match: re.Match[str]) -> str:
        inner = match.group(1)
        inner = inner.replace("{,}", ",")
        inner = inner.replace(r"\alpha", "α")
        inner = inner.replace(r"\epsilon", "ε")
        inner = inner.replace(r"\Delta", "Δ")
        inner = re.sub(r"\\text\{([^}]*)\}", r"\1", inner)
        inner = inner.replace("=", " = ")
        inner = re.sub(r"\s+", " ", inner).strip()
        return inner

    cleaned = re.sub(r"\$([^$]+)\$", _clean_math, text)
    cleaned = cleaned.replace(" — ", " - ").replace("—", "-")
    return cleaned


def has_trained_weights(models_dir: Path = MODELS_DIR) -> Dict[str, bool]:
    """Check whether local trained checkpoints exist for DistilBERT and BiLSTM."""
    base = Path(models_dir)
    distilbert_ok = (base / "distilbert" / "config.json").exists()
    bilstm_ok = all(
        (base / "bilstm" / fname).exists()
        for fname in ("bilstm.pt", "vocab.json", "config.json")
    )
    return {"distilbert": distilbert_ok, "bilstm": bilstm_ok}


def build_weights_banner(models_dir: Path = MODELS_DIR) -> str:
    """Return a status banner indicating local checkpoint availability."""
    status = has_trained_weights(models_dir)
    if all(status.values()):
        return (
            "> **Checkpoints locales activos:** `models/distilbert/` y `models/bilstm/` "
            "detectados (además de `results/baseline_model.joblib`). "
            "La inferencia se ejecuta con los modelos entrenados reales."
        )
    missing = [name for name, ok in status.items() if not ok]
    return (
        f"> **Modo fallback (`-stub`) activo para:** `{', '.join(missing)}`. "
        f"Para usar los pesos entrenados reales, descarga `TC2035_Bloque_B_Models.zip` desde "
        f"[Google Drive]({DRIVE_WEIGHTS_URL}) y descomprímelo en la raíz del repositorio "
        f"(`models/bilstm/` y `models/distilbert/`)."
    )


def _predict_baseline(
    text: str,
    results_dir: Path = RESULTS_DIR,
) -> Optional[Dict[str, Any]]:
    """Run local TF-IDF + LogReg baseline from `results/baseline_model.joblib`."""
    model_path = Path(results_dir) / "baseline_model.joblib"
    if not model_path.exists():
        return None

    cache_key = str(model_path.resolve())
    if cache_key not in _BASELINE_CACHE:
        _BASELINE_CACHE[cache_key] = joblib.load(model_path)

    clf = _BASELINE_CACHE[cache_key]
    if hasattr(clf, "predict_proba"):
        prob = float(clf.predict_proba([text])[0, 1])
    else:
        prob = float(clf.predict([text])[0])

    prob = min(max(prob, 0.0), 1.0)
    label = 1 if prob >= 0.5 else 0
    confidence = prob if label == 1 else (1.0 - prob)
    return {
        "label": label,
        "label_name": "Desastre real" if label == 1 else "No desastre",
        "confidence": round(confidence, 4),
        "prob_disaster": round(prob, 4),
        "model": "baseline",
    }


def predict_handler(
    text: str,
    model_label: str = "DistilBERT (Recomendado)",
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Tuple[Dict[str, float], str]:
    """Classify a tweet and return Gradio Label probabilities + status markdown."""
    if not isinstance(text, str) or not text.strip():
        return {}, "**Aviso:** Ingresa un tuit no vacío para clasificar."

    cleaned_text = text.strip()
    model_key = MODEL_CHOICES.get(model_label, model_label.strip().lower())
    t0 = time.perf_counter()

    if model_key == "baseline":
        res = _predict_baseline(cleaned_text, results_dir=results_dir)
        if res is None:
            res = predict(cleaned_text, model="baseline", models_dir=models_dir)
    else:
        res = predict(cleaned_text, model=model_key, models_dir=models_dir)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    prob_disaster = float(res["prob_disaster"])
    prob_non_disaster = round(max(0.0, 1.0 - prob_disaster), 4)
    label_probs = {
        "Desastre real": prob_disaster,
        "No desastre": prob_non_disaster,
    }

    used_model = str(res["model"])
    is_stub = used_model.endswith("-stub")
    mode_badge = (
        f"Modo stub (pesos no encontrados: [descargar de Drive]({DRIVE_WEIGHTS_URL}))"
        if is_stub
        else "Modelo entrenado local"
    )
    status_md = (
        f"**Predicción:** `{res['label_name']}` (clase `{res['label']}`) | "
        f"**Confianza:** `{res['confidence'] * 100:.2f}%` | "
        f"**Modelo:** `{used_model}` ({mode_badge}) | "
        f"**Latencia:** `{elapsed_ms:.1f} ms`"
    )
    return label_probs, status_md


def predict_all_models(
    text: str,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Tuple[
    Dict[str, float],
    str,
    Dict[str, float],
    str,
    Dict[str, float],
    str,
]:
    """Run DistilBERT, BiLSTM, and Baseline concurrently on the same tweet."""
    if not isinstance(text, str) or not text.strip():
        warn = "**Aviso:** Ingresa un tuit no vacío para clasificar."
        return {}, warn, {}, warn, {}, warn

    with ThreadPoolExecutor(max_workers=3) as executor:
        fut_db = executor.submit(
            predict_handler, text, "distilbert", models_dir, results_dir
        )
        fut_bl = executor.submit(
            predict_handler, text, "bilstm", models_dir, results_dir
        )
        fut_base = executor.submit(
            predict_handler, text, "baseline", models_dir, results_dir
        )
        db_probs, db_status = fut_db.result()
        bl_probs, bl_status = fut_bl.result()
        base_probs, base_status = fut_base.result()

    return db_probs, db_status, bl_probs, bl_status, base_probs, base_status


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_metrics_table(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Load Baseline, BiLSTM, and DistilBERT test metrics into a DataFrame."""
    base = Path(results_dir)
    specs = [
        ("Baseline (TF-IDF + LogReg)", "baseline"),
        ("BiLSTM (PyTorch)", "bilstm"),
        ("DistilBERT (bf16)", "distilbert"),
    ]
    rows: List[Dict[str, Any]] = []
    for display_name, key in specs:
        data = _read_json_safe(base / f"{key}_metrics.json")
        if not data:
            continue
        ci = data.get("f1_ci95") or [None, None]
        ci_str = (
            f"[{ci[0]:.4f}, {ci[1]:.4f}]"
            if ci[0] is not None and ci[1] is not None
            else "-"
        )
        mcnemar = data.get("mcnemar_vs_baseline") or _read_json_safe(
            base / f"mcnemar_{key}_vs_baseline.json"
        )
        if key == "baseline" or not mcnemar:
            mcnemar_str = "-"
        else:
            sig = "sí" if mcnemar.get("significativo_alpha_0.05") else "no"
            mcnemar_str = f"p = {mcnemar.get('p_value', 1.0):.6f} ({sig})"

        rows.append(
            {
                "Modelo": display_name,
                "n_test": data.get("n_test", "-"),
                "F1": round(float(data.get("f1", 0.0)), 4),
                "F1 IC 95%": ci_str,
                "Precisión": round(float(data.get("precision", 0.0)), 4),
                "Recall": round(float(data.get("recall", 0.0)), 4),
                "Accuracy": round(float(data.get("accuracy", 0.0)), 4),
                "ROC-AUC": (
                    round(float(data["roc_auc"]), 4)
                    if data.get("roc_auc") is not None
                    else "-"
                ),
                "McNemar vs Baseline": mcnemar_str,
            }
        )
    if not rows:
        return pd.DataFrame(
            [{"Modelo": "Sin resultados en results/", "F1": 0.0}]
        )
    return pd.DataFrame(rows)


def load_robustness_table(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Load perturbation robustness metrics across all available models."""
    base = Path(results_dir)
    specs = [
        ("Baseline", "baseline"),
        ("BiLSTM", "bilstm"),
        ("DistilBERT", "distilbert"),
    ]
    rows: List[Dict[str, Any]] = []
    for display_name, key in specs:
        data = _read_json_safe(base / f"{key}_robustness.json")
        if not data:
            continue
        row: Dict[str, Any] = {"Modelo": display_name}
        for pert_name, vals in data.items():
            f1 = vals.get("f1", 0.0)
            delta = vals.get("cambio_vs_original", 0.0)
            row[pert_name] = f"{f1:.4f} ({delta:+.4f})"
        rows.append(row)
    if not rows:
        return pd.DataFrame([{"Modelo": "Sin reportes de robustez"}])
    return pd.DataFrame(rows)


def load_confusion_matrices(results_dir: Path = RESULTS_DIR) -> List[Tuple[str, str]]:
    """Return list of (image_path, caption) tuples for available confusion matrices."""
    figures_dir = Path(results_dir) / "figures"
    specs = [
        ("baseline_cm.png", "Baseline (TF-IDF + LogReg)"),
        ("bilstm_cm.png", "BiLSTM (PyTorch)"),
        ("distilbert_cm.png", "DistilBERT (bf16)"),
    ]
    gallery: List[Tuple[str, str]] = []
    for filename, caption in specs:
        img_path = figures_dir / filename
        if img_path.exists():
            gallery.append((str(img_path), caption))
    return gallery


def load_error_analysis(results_dir: Path = RESULTS_DIR) -> str:
    """Load and sanitize `results/error_analysis.md` with a safe fallback."""
    path = Path(results_dir) / "error_analysis.md"
    if not path.exists():
        return "_Archivo `results/error_analysis.md` no encontrado._"
    raw = path.read_text(encoding="utf-8")
    return sanitize_markdown_for_gradio(raw)


def build_demo(
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> gr.Blocks:
    """Build and return the Gradio Blocks application."""
    with gr.Blocks(title="TC2035: Clasificador de Tuits sobre Desastres") as demo:
        gr.Markdown(
            "# Procesamiento de Lenguaje Natural con Tuits sobre Desastres\n"
            "**TC2035 (Equipo Deep Learning 2):** Diego Perea, Laura Thomas, Paulina Godínez"
        )
        gr.Markdown(build_weights_banner(models_dir))

        with gr.Tabs():
            with gr.Tab("Clasificador en vivo"):
                tweet_input = gr.Textbox(
                    label="Texto del tuit",
                    placeholder="Escribe o pega un tuit en inglés...",
                    lines=3,
                )
                classify_btn = gr.Button(
                    "Clasificar con los 3 modelos", variant="primary"
                )

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### DistilBERT (Modelo final)")
                        db_label = gr.Label(
                            num_top_classes=2, label="Probabilidad por clase"
                        )
                        db_status = gr.Markdown(
                            value="_Esperando tuit para clasificar._"
                        )
                    with gr.Column():
                        gr.Markdown("### BiLSTM (PyTorch)")
                        bl_label = gr.Label(
                            num_top_classes=2, label="Probabilidad por clase"
                        )
                        bl_status = gr.Markdown(
                            value="_Esperando tuit para clasificar._"
                        )
                    with gr.Column():
                        gr.Markdown("### Baseline (TF-IDF + LogReg)")
                        base_label = gr.Label(
                            num_top_classes=2, label="Probabilidad por clase"
                        )
                        base_status = gr.Markdown(
                            value="_Esperando tuit para clasificar._"
                        )

                all_outputs = [
                    db_label,
                    db_status,
                    bl_label,
                    bl_status,
                    base_label,
                    base_status,
                ]
                classify_btn.click(
                    fn=lambda txt: predict_all_models(
                        txt, models_dir=models_dir, results_dir=results_dir
                    ),
                    inputs=[tweet_input],
                    outputs=all_outputs,
                )
                tweet_input.submit(
                    fn=lambda txt: predict_all_models(
                        txt, models_dir=models_dir, results_dir=results_dir
                    ),
                    inputs=[tweet_input],
                    outputs=all_outputs,
                )

                gr.Examples(
                    examples=SUCCESS_EXAMPLES,
                    inputs=[tweet_input],
                    label="Ejemplos exitosos (casos claros y metáforas bien clasificadas)",
                )

                gr.Examples(
                    examples=FAILURE_EXAMPLES,
                    inputs=[tweet_input],
                    label="Casos donde suele fallar (ejemplos difíciles del test)",
                )

            with gr.Tab("Comparativa de modelos y resultados (n = 1,124)"):
                gr.Markdown("### Métricas en conjunto de prueba deduplicado (`n = 1,124`)")
                gr.Dataframe(
                    value=load_metrics_table(results_dir),
                    interactive=False,
                    wrap=True,
                )

                gr.Markdown("### Matrices de confusión (Test)")
                cm_items = load_confusion_matrices(results_dir)
                if cm_items:
                    gr.Gallery(
                        value=cm_items,
                        columns=3,
                        height="auto",
                        object_fit="contain",
                        label="Matrices de confusión",
                    )
                else:
                    gr.Markdown("_No se encontraron imágenes en `results/figures/`._")

                gr.Markdown("### Pruebas de robustez ante perturbaciones (F1 y cambio vs original)")
                gr.Dataframe(
                    value=load_robustness_table(results_dir),
                    interactive=False,
                    wrap=True,
                )

                gr.Markdown("### Análisis de errores")
                gr.Markdown(load_error_analysis(results_dir))

    return demo


if __name__ == "__main__":
    build_demo().launch()

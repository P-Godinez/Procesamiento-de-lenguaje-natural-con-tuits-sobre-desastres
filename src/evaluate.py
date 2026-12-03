import json
import random
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

RESULTS = Path("results")
TEST_CSV = Path("data/processed/test.csv")


def bootstrap_f1_ci(y_true, y_pred, n=1000, seed=42):
    "Intervalo de confianza al 95% del F1 (remuestreo del test con reemplazo)."
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    vals = [f1_score(y_true[s], y_pred[s], zero_division=0)
            for s in (rng.choice(idx, size=len(idx), replace=True) for _ in range(n))]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    "b: A acierta y B falla. c: A falla y B acierta. H0: ambos igual de probables."
    b = int(((pred_a == y_true) & (pred_b != y_true)).sum())
    c = int(((pred_a != y_true) & (pred_b == y_true)).sum())
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"b_ref_acierta_modelo_falla": b, "c_ref_falla_modelo_acierta": c,
            "p_value": p, "significativo_alpha_0.05": bool(p < 0.05)}


def evaluate_model(model_name, y_true, y_pred, y_prob=None, ids=None) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if ids is None:
        ids = pd.read_csv(TEST_CSV)["id"].values
    assert len(ids) == len(y_true) == len(y_pred), "Longitudes distintas: revisa el orden/ids del test"

    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)

    preds = pd.DataFrame({"id": ids, "y_true": y_true, "y_pred": y_pred})
    if y_prob is not None:
        preds["prob"] = np.asarray(y_prob, dtype=float)
    preds.to_csv(RESULTS / f"{model_name}_preds.csv", index=False)

    lo, hi = bootstrap_f1_ci(y_true, y_pred)
    metrics = {
        "model": model_name, "n_test": int(len(y_true)),
        "f1": float(f1_score(y_true, y_pred)), "f1_ci95": [lo, hi],
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if y_prob is not None else None,
        "confusion_matrix [[TN,FP],[FN,TP]]": confusion_matrix(y_true, y_pred).tolist(),
    }

    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["No desastre", "Desastre"], cmap="Blues")
    plt.title(f"Matriz de confusión: {model_name} (test)")
    plt.tight_layout(); plt.savefig(RESULTS / "figures" / f"{model_name}_cm.png", dpi=150); plt.close()

    base_file = RESULTS / "baseline_preds.csv"
    if model_name != "baseline" and base_file.exists():
        base = pd.read_csv(base_file)
        d = preds.merge(base[["id", "y_pred"]].rename(columns={"y_pred": "pred_base"}), on="id")
        assert len(d) == len(preds), "Los ids del modelo no coinciden con los del baseline"
        res = mcnemar_exact(d["y_true"].values, d["pred_base"].values, d["y_pred"].values)
        res.update({"modelo": model_name, "referencia": "baseline"})
        (RESULTS / f"mcnemar_{model_name}_vs_baseline.json").write_text(json.dumps(res, indent=2))
        metrics["mcnemar_vs_baseline"] = res

    (RESULTS / f"{model_name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{model_name}: F1={metrics['f1']:.4f} (IC95 {lo:.4f}-{hi:.4f})  "
          f"P={metrics['precision']:.4f}  R={metrics['recall']:.4f}  Acc={metrics['accuracy']:.4f}")
    if "mcnemar_vs_baseline" in metrics:
        print(f"  McNemar vs baseline: p={metrics['mcnemar_vs_baseline']['p_value']:.4g}")
    return metrics


# Robustez
def _sin_ruido(t):
    t = re.sub(r"https?://\S+", "", t)
    return re.sub(r"[@#]\w+", "", t).strip()


def _typos(t, prob=0.08):
    rng = random.Random(42)
    ch = list(t)
    for i in range(len(ch) - 1):
        if ch[i].isalpha() and ch[i + 1].isalpha() and rng.random() < prob:
            ch[i], ch[i + 1] = ch[i + 1], ch[i]
    return "".join(ch)


PERTURBACIONES = {
    "original": lambda t: t,
    "sin URLs/menciones/hashtags": _sin_ruido,
    "todo en MAYUSCULAS": lambda t: t.upper(),
    "errores de ortografia": _typos,
}


def robustness_report(model_name, predict_fn, texts, y_true) -> dict:
    "predict_fn: función(lista de textos) -> lista de etiquetas 0/1 (cualquier modelo)."
    y_true = np.asarray(y_true).astype(int)
    out, base_f1 = {}, None
    for nombre, f in PERTURBACIONES.items():
        f1 = float(f1_score(y_true, predict_fn([f(t) for t in texts])))
        base_f1 = f1 if base_f1 is None else base_f1
        out[nombre] = {"f1": f1, "cambio_vs_original": f1 - base_f1}
        print(f"{nombre:30s} F1={f1:.4f} ({f1 - base_f1:+.4f})")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{model_name}_robustness.json").write_text(json.dumps(out, indent=2))
    return out

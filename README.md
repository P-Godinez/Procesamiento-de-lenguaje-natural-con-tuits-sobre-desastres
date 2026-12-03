# Procesamiento de Lenguaje Natural con Tuits sobre Desastres

Proyecto final de **TC2035 — Diseño de redes neuronales y aprendizaje profundo** (Equipo **Deep Learning 2**: Diego Perea, Laura Thomas, Paulina Godínez).  
Dataset: [Kaggle — Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started).

## Estructura del repositorio (propiedad por bloque)

```text
├── .gitignore                 # Bloquea pesos >100MB, data/raw/ y cachés
├── requirements.txt           # Dependencias comunes
├── README.md                  # Guía del repo (cierre: Bloque C)
├── app.py                     # [Bloque C] Demo en vivo (Gradio o Streamlit)
├── data/
│   ├── raw/                   # [Gitignored] train.csv, test.csv de Kaggle
│   └── processed/             # [Bloque A] train.csv, val.csv, test.csv
├── models/                    # [Gitignored] Pesos descargados desde HF Hub / Drive
├── notebooks/
│   ├── 01_eda_baseline.ipynb  # [Bloque A]
│   ├── 02_bilstm.ipynb        # [Bloque B]
│   └── 03_distilbert.ipynb    # [Bloque B]
├── results/
│   ├── figures/               # Gráficas con prefijo (<modelo>_cm.png)
│   ├── baseline_{metrics.json,preds.csv}      # [Bloque A]
│   ├── bilstm_{metrics.json,preds.csv}        # [Bloque B]
│   ├── distilbert_{metrics.json,preds.csv}    # [Bloque B]
│   ├── mcnemar_<modelo>_vs_baseline.json      # [Bloque B vía evaluate.py]
│   └── error_analysis.md                      # [Bloque B] 3 casos de fallo + hipótesis
└── src/
    ├── __init__.py
    ├── baseline.py            # [Bloque A] TF-IDF + Regresión Logística
    ├── evaluate.py            # [Bloque A] F1, McNemar y robustez
    └── inference.py           # [Bloque B] Expone predict(text) para app.py
```

## Contratos entre bloques

1. **Splits (`data/processed/{train,val,test}.csv` — Bloque A):**  
   Deduplicar `train.csv` por `text` antes de dividir (evita *data leakage*), split estratificado con `random_state=42`.  
   Columnas requeridas: `id, keyword, location, text, target` (`target` en `{0, 1}`).
2. **Evaluación (`src/evaluate.py` — Bloque A → B):**  
   `evaluate_model(model_name, y_true, y_pred, y_prob=None, ...)` guarda `<model>_preds.csv`, `<model>_metrics.json`, `mcnemar_<model>_vs_baseline.json` y `results/figures/<model>_cm.png`.
3. **Inferencia (`src/inference.py` — Bloque B → C):**  
   `predict(text: str, model: str = "distilbert") -> dict` devuelve:
   ```python
   {"label": 1, "label_name": "Desastre real", "confidence": 0.94, "prob_disaster": 0.94, "model": "distilbert"}
   ```
   *(Ya existe un stub funcional en `src/inference.py` para que Bloque C pueda armar `app.py` desde ya).*

## Flujo de Git (cero conflictos)

Cada bloque trabaja en su propia rama desde `main`:
- **Bloque A (Paulina):** `git checkout -b bloque-a-eda-baseline`
- **Bloque B (Perea):** `git checkout -b bloque-b-modelos-dl`
- **Bloque C:** `git checkout -b bloque-c-demo`

> **Importante:** Nunca subir checkpoints (`.pt`, `.bin`, `.safetensors`) a GitHub (límite 100 MB). Alojar pesos en HuggingFace Hub o Google Drive y descargarlos en `models/`.

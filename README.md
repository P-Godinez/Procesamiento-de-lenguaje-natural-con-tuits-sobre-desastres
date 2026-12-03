# Procesamiento de Lenguaje Natural con Tuits sobre Desastres

Proyecto final de **TC2035 — Diseño de redes neuronales y aprendizaje profundo** (Equipo **Deep Learning 2**: Diego Perea, Laura Thomas, Paulina Godínez).  
Dataset: [Kaggle — Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started).

---

## Resultados finales en Test ($n = 1{,}124$)

Evaluación sobre el conjunto de prueba deduplicado por texto (`data/processed/test.csv`, `random_state=42`) utilizando `src/evaluate.py`:

| Modelo | F1 (IC 95%) | Precisión | Recall | Accuracy | ROC-AUC | McNemar vs Baseline ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (TF-IDF + Regresión Logística)** | 0.7400 (0.7045–0.7738) | 0.8505 | 0.6548 | 0.8043 | 0.8667 | — |
| **BiLSTM (PyTorch)** | 0.7247 (0.6894–0.7574) | 0.8280 | 0.6444 | 0.7918 | 0.8261 | 0.2504 (no sig.) |
| **DistilBERT (`distilbert-base-uncased`, `bf16`)** | **0.8151** (0.7869–0.8421) | 0.8434 | **0.7887** | **0.8479** | **0.9023** | **0.000114** (sig. $\alpha=0.05$) |

- **Ganancia clave:** DistilBERT supera al baseline en **+7.51 puntos de F1** y **+13.39 puntos de Recall**, con mejora estadísticamente significativa según la prueba exacta de McNemar ($p = 0.000114$, $b = 54$, $c = 103$).
- **Análisis de errores y robustez:** Documentados en [`results/error_analysis.md`](results/error_analysis.md) y `results/*_robustness.json`.

---

## Instalación y ejecución de la demo (`app.py`)

### 1. Clonar el repositorio e instalar dependencias
```bash
git clone https://github.com/P-Godinez/Procesamiento-de-lenguaje-natural-con-tuits-sobre-desastres.git
cd Procesamiento-de-lenguaje-natural-con-tuits-sobre-desastres

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Nota para GPU NVIDIA (opcional):** Si cuentas con GPU CUDA (p. ej. RTX 5070 Ti / Blackwell), instala PyTorch con CUDA 12.8 antes de `requirements.txt`:  
> `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`

### 2. Descargar los pesos entrenados (Google Drive)
Por el límite de 100 MB de GitHub, los checkpoints de `models/` están excluidos en `.gitignore`. Para ejecutar la demo con los modelos entrenados reales:

1. Descarga **`TC2035_Bloque_B_Models.zip`** desde Google Drive:  
   👉 [Descargar pesos entrenados (Google Drive)](https://drive.google.com/file/d/1QoNaph0jtlPzzAeABWuhGcO8k7rPqknN/view?usp=drivesdk)
2. Descomprime el archivo en la **raíz del repositorio** de forma que existan:
   - `models/distilbert/` (`config.json`, `model.safetensors`, `tokenizer.json`, etc.)
   - `models/bilstm/` (`bilstm.pt`, `vocab.json`, `config.json`)

> **Fallback seguro (`-stub`):** Si ejecutas `app.py` sin descargar los pesos, la aplicación **no falla**: muestra un banner con el enlace de descarga y usa automáticamente el clasificador heurístico `*-stub` de `src/inference.py`.

### 3. Lanzar la demo interactiva en Gradio
```bash
python app.py
```
Abre en tu navegador: **`http://127.0.0.1:7860`**

La interfaz incluye dos pestañas:
- **Clasificador en vivo:** Ingresa cualquier tuit o selecciona uno de los 5 ejemplos rápidos, alterna entre **DistilBERT (Recomendado)** y **BiLSTM (PyTorch)** y visualiza probabilidades, confianza y latencia (`ms`).
- **Comparativa de modelos y resultados (`n = 1,124`):** Tabla de métricas reales, galería de matrices de confusión, tabla de robustez ante perturbaciones y análisis de errores.

### 4. Ejecutar pruebas unitarias
```bash
python -m pytest -v
```

---

## Estructura del repositorio

```text
├── .gitignore                 # Bloquea pesos >100MB, data/raw/ y cachés
├── requirements.txt           # Dependencias comunes
├── README.md                  # Guía completa del proyecto [Bloque C]
├── app.py                     # Demo interactiva en Gradio [Bloque C]
├── data/
│   ├── raw/                   # [Gitignored] train.csv, test.csv de Kaggle
│   └── processed/             # [Bloque A] train.csv, val.csv, test.csv deduplicados
├── models/                    # [Gitignored] Pesos descargados desde Google Drive
├── notebooks/
│   ├── 01_eda_baseline.ipynb  # [Bloque A] EDA + Baseline TF-IDF/LogReg
│   ├── 02_bilstm.ipynb        # [Bloque B] Entrenamiento BiLSTM
│   └── 03_distilbert.ipynb    # [Bloque B] Fine-tuning DistilBERT
├── results/
│   ├── figures/               # Matrices de confusión y gráficas EDA
│   ├── baseline_{metrics.json,preds.csv,robustness.json}
│   ├── bilstm_{metrics.json,preds.csv,robustness.json}
│   ├── distilbert_{metrics.json,preds.csv,robustness.json}
│   ├── mcnemar_{bilstm,distilbert}_vs_baseline.json
│   └── error_analysis.md      # [Bloque B] 4 casos de fallo + hipótesis
├── src/
│   ├── baseline.py            # [Bloque A] TF-IDF + Regresión Logística
│   ├── evaluate.py            # [Bloque A] F1 + IC95, McNemar y robustez
│   ├── bilstm.py              # [Bloque B] Clasificador BiLSTM en PyTorch
│   ├── distilbert.py          # [Bloque B] Fine-tuning DistilBERT (bf16)
│   └── inference.py           # [Bloque B] Contrato predict(text, model) para app.py
└── tests/
    ├── test_bloque_b.py       # Pruebas CUDA, modelos DL e inferencia
    └── test_bloque_c.py       # Pruebas de la app Gradio y loaders de resultados
```

---

## Bitácora de participación del equipo

| Bloque | Responsable | Entregables principales | Pull Request |
| :--- | :--- | :--- | :---: |
| **Bloque A** | Paulina Godínez | Deduplicación y splits estratificados (`data/processed/`), EDA (`01_eda_baseline.ipynb`), Baseline TF-IDF + LogReg (`src/baseline.py`), módulo oficial de evaluación, McNemar y robustez (`src/evaluate.py`). | PR #1 (mergeado) |
| **Bloque B** | Diego Perea | Clasificador BiLSTM (`src/bilstm.py`, `02_bilstm.ipynb`), fine-tuning de DistilBERT en `bf16` (`src/distilbert.py`, `03_distilbert.ipynb`), contrato de inferencia con fallback (`src/inference.py`), evaluación en test, análisis de errores (`results/error_analysis.md`) y pruebas (`tests/test_bloque_b.py`). | PR #2 (mergeado) |
| **Bloque C** | Laura Thomas & cierre colaborativo | Demo interactiva en Gradio (`app.py`), pruebas de UI/loaders (`tests/test_bloque_c.py`), documentación final y guía reproducible en `README.md`. | PR #3 |

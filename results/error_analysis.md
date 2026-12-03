# Análisis de Errores — Modelos de Deep Learning (Bloque B)

Este documento analiza los errores más confiados de **DistilBERT** y **BiLSTM** sobre el conjunto de prueba deduplicado (`data/processed/test.csv`, $n = 1{,}124$), junto con hipótesis técnicas y estrategias de mitigación.

## Resumen comparativo en Test ($n = 1{,}124$)

| Modelo | F1 (IC 95%) | Precisión | Recall | Accuracy | ROC-AUC | McNemar vs Baseline ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (TF-IDF + LogReg)** | 0.7400 (0.7045–0.7738) | 0.8505 | 0.6548 | 0.8043 | 0.8667 | — |
| **BiLSTM (PyTorch)** | 0.7247 (0.6894–0.7574) | 0.8280 | 0.6444 | 0.7918 | 0.8261 | 0.2504 (no sig.) |
| **DistilBERT (`bf16`)** | **0.8151** (0.7869–0.8421) | 0.8434 | **0.7887** | **0.8479** | **0.9023** | **0.000114** (sig. $\alpha=0.05$) |

---

## Casos de Fallo Concretos

### Caso 1 — Falso Positivo por Evento Histórico / Documental (`ID=9434`)
- **Texto:** `"People with netflix there's a really good documentary about Hiroshima narrated by John Hurt. 2 Parter that interviews Pilots + Survivors."`
- **Keyword:** `survivors`
- **Etiqueta real:** `0` (No desastre)
- **Predicciones:** DistilBERT = `1` (`prob = 0.983`) · BiLSTM = `1` (`prob = 1.000`)
- **Hipótesis:** Ambos modelos asignan un peso excesivo a entidades y términos históricamente asociados a catástrofes (*Hiroshima*, *Survivors*) sin ponderar suficientemente las pistas de contexto mediático (*netflix*, *documentary*, *narrated*). En BiLSTM la falta de preentrenamiento contextual agrava el sesgo léxico; en DistilBERT el fine-tuning sobre 5,939 tuits refuerza la correlación positiva de *Hiroshima* con la clase `1`.
- **Mitigación:** Incorporar ejemplos negativos difíciles (*hard negatives*) de documentales, películas y efemérides históricas durante el entrenamiento o aplicar *data augmentation* con plantillas mediáticas.

### Caso 2 — Falso Positivo por Noticia Histórica con Vocabulario de Rescate (`ID=6366`)
- **Texto:** `"#hot  C-130 specially modified to land in a stadium and rescue hostages in Iran in 1980 http://t.co/zY3hpdJNwg #prebreak #best"`
- **Keyword:** `hostages`
- **Etiqueta real:** `0` (No desastre)
- **Predicciones:** DistilBERT = `1` (`prob = 0.986`) · BiLSTM = `1` (`prob = 1.000`)
- **Hipótesis:** La presencia simultánea de *rescue*, *hostages*, *Iran* y una URL acortada imita la estructura de un titular de noticias de última hora. Ninguno de los dos modelos utiliza el marcador temporal explícito (*in 1980*) para descartar que se trate de una emergencia actual.
- **Mitigación:** Incluir señales temporales o entrenar con pares contrastivos que distingan eventos históricos (fechas pasadas) de incidentes en curso.

### Caso 3 — Falso Negativo por Ruido de Etiquetado (*Label Noise*) en Metáfora (`ID=5576`)
- **Texto:** `"And please don't flood poor @RobertBEnglund's mentions. He's put in his work!"`
- **Keyword:** `flood`
- **Etiqueta real:** `1` (Desastre real — etiqueta ruidosa en Kaggle)
- **Predicciones:** DistilBERT = `0` (`prob = 0.031`) · BiLSTM = `0` (`prob = 0.258`)
- **Hipótesis:** El tuit usa *flood* en sentido estrictamente figurado ("saturar menciones en Twitter"). Tanto DistilBERT como BiLSTM clasifican correctamente la semántica real como `0`, pero reciben penalización porque el anotador humano original etiquetó el tuit como `1`. Este patrón de *label noise* es una limitación conocida del dataset de Kaggle y establece un techo práctico de F1 cercano a ~0.83–0.85.
- **Mitigación:** Aplicar *label smoothing* (p. ej. $\epsilon = 0.05$) o *confident learning* (Cleanlab) para reducir el sobreajuste a etiquetas ruidosas durante el fine-tuning.

### Caso 4 — Discrepancia entre Modelos: Contexto Semántico vs. Sesgo Léxico (`ID=3903`)
- **Texto:** `"Zayn Malik &amp; Perrie Edwards End Engagement: She‰Ûªs ‰Û÷Devastated‰Ûª http://t.co/GedOxSPpL9 http://t.co/ACZRUOrYtD"`
- **Keyword:** `devastated`
- **Etiqueta real:** `1` (etiqueta ruidosa de farándula)
- **Predicciones:** DistilBERT = `0` (`prob = 0.029`) · BiLSTM = `1` (`prob = 0.895`)
- **Hipótesis:** BiLSTM se apoya casi exclusivamente en la presencia de la palabra *devastated* y la presencia de URLs, prediciendo `1`. DistilBERT reconoce las entidades de entretenimiento (*Zayn Malik*, *Perrie Edwards*, *End Engagement*) y predice `0` con alta confianza, además de tolerar mejor los artefactos de codificación (`‰Ûª`).
- **Mitigación:** Normalizar entidades HTML (`&amp;`) y artefactos de codificación UTF-8/mojibake en el preprocesamiento, y priorizar modelos contextuales (DistilBERT) para el despliegue en producción (`app.py`).

---

## Conclusión sobre Robustez
En las pruebas de perturbación (`results/*_robustness.json`), ambos modelos son completamente invariantes a mayúsculas (`+0.0000` F1) y sufren una caída moderada al eliminar URLs/menciones/hashtags (`-0.0223` BiLSTM, `-0.0257` DistilBERT). La mayor vulnerabilidad compartida son los **errores de ortografía** (`-0.1004` BiLSTM, `-0.1336` DistilBERT), lo que sugiere que incorporar *character-level noise* durante el entrenamiento sería la mejora de mayor impacto para robustez en tiempo real.

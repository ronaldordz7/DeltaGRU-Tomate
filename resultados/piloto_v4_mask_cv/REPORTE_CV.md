# Validación cruzada por tomate `piloto_v4_mask_cv` (5 pliegues)

> Cada tomate está en el conjunto de prueba de exactamente un pliegue; el extractor y los modelos se reentrenan en cada pliegue solo con sus tomates de entrenamiento. Métricas «agrupadas»: las predicciones de prueba de los k pliegues juntas (media ± d. e. entre semillas).

> **Lote piloto**: k = número de ronda; ver `config_usada.yaml`.

## 1. Pliegues

| Pliegue | Tomates train/val/test | Muestras train/val/test | F1 M0 | F1 M1 |
|---|---|---|---|---|
| 0 | 48/16/16 | 29/11/9 | 0.413 ± 0.067 | 0.495 ± 0.172 |
| 1 | 48/16/16 | 28/10/11 | 0.720 ± 0.083 | 0.661 ± 0.045 |
| 2 | 48/16/16 | 29/10/10 | 0.791 ± 0.154 | 0.742 ± 0.076 |
| 3 | 48/16/16 | 30/9/10 | 0.395 ± 0.042 | 0.444 ± 0.000 |
| 4 | 48/16/16 | 31/9/9 | 0.447 ± 0.055 | 0.474 ± 0.043 |
| **media ± d. e. entre pliegues** | | | **0.553 ± 0.187** | **0.563 ± 0.131** |

## 2. Linear probe del extractor (validación, media entre pliegues)

| Pesos | F1-macro |
|---|---|
| imagenet | 0.687 ± 0.084 |
| tomate_publico | 0.724 ± 0.015 |

## 3. Desempeño agrupado (todas las predicciones de prueba)

| Métrica | M0 | M1 |
|---|---|---|
| **F1-score macro** | 0.643 ± 0.075 | 0.644 ± 0.032 |
| Exactitud | 0.747 ± 0.077 | 0.804 ± 0.031 |
| Precisión macro | 0.641 ± 0.070 | 0.683 ± 0.061 |
| Recall macro | 0.673 ± 0.064 | 0.639 ± 0.042 |
| Tomates / muestras por semilla | 49 / 49 | 49 / 49 |

![Matrices de confusión](figures/confusion_test.png)

### Días restantes de aptitud (MAE, en rondas)

| Métrica | M0 | M1 |
|---|---|---|
| **MAE (observados)** (rondas) | 0.475 ± 0.150 | 0.526 ± 0.038 |
| Tomates con días observados | 14 | 14 |
| Referencia trivial: decir siempre 0.5 | 0.500 | 0.500 |

Días observados: tomates que llegaron a «no apta» (días = capturas que faltaban hasta la primera «no apta»). Los demás están censurados y no entran en el entrenamiento ni en el MAE (censored_strategy: mask). Un MAE menor es mejor. La referencia trivial usa la mediana de los días observados de la propia prueba (favorable a la referencia): un modelo útil debe quedar por debajo.

> **Piloto:** la unidad es la ronda, no el día: las rondas no están separadas por 24 h.

## 4. Contraste de la hipótesis (agrupado)

ΔF1-macro (M1 - M0) = **+0.0011**, IC 95 % [-0.1160; +0.1077], p unilateral = 0.5025 (bootstrap pareado por tomate, 10000 réplicas, 49 tomates, 5 semillas).

**No hay evidencia suficiente para aceptar H1** (el IC incluye 0).

## 5. Opción «revisar» (el modelo responde solo cuando está seguro)

Si la confianza del modelo (probabilidad máxima, promedio de las semillas) es menor que el umbral, la salida es «revisar» y decide una persona. Las métricas se calculan **solo sobre los casos que el modelo responde**; por eso siempre se informan junto con la cobertura.

**Referencia trivial:** decir siempre «usar_pronto» sin mirar las fotos da exactitud 81.6 % y F1-macro 0.449. Una exactitud por debajo de ese valor no aporta nada.

### 5.1 Umbral elegido en validación (resultado a informar)

Cada pliegue elige su umbral con **sus datos de validación** (máximo F1-macro entre los umbrales que responden al menos el 50.0 % de los casos) y lo aplica a su prueba. La prueba no interviene en la elección.

| | M0 | M1 |
|---|---|---|
| Casos que responde | 71.4 % | 81.6 % |
| **Exactitud** (respondidos) | 85.7 % | 87.5 % |
| **F1-macro** (respondidos) | 0.764 | 0.736 |
| Recall macro (respondidos) | 0.782 | 0.699 |
| Respondidos / total | 35 / 49 | 40 / 49 |
| Umbral por pliegue | 0.60, 0.60, 0.50, 0.50, 0.65 | 0.60, 0.70, 0.50, 0.50, 0.60 |

### 5.2 Curva completa (exploratoria: todos los umbrales sobre la prueba)

| Umbral | M0: responde · exactitud · F1 | M1: responde · exactitud · F1 |
|---|---|---|
| 0.50 | 100.0 % · 77.6 % · 0.667 | 100.0 % · 81.6 % · 0.646 |
| 0.55 | 65.3 % · 87.5 % · 0.714 | 89.8 % · 86.4 % · 0.711 |
| 0.60 | 53.1 % · 92.3 % · 0.729 | 65.3 % · 90.6 % · 0.759 |
| 0.65 | 40.8 % · 95.0 % · 0.820 | 44.9 % · 95.5 % · 0.821 |
| 0.70 | 30.6 % · 93.3 % · 0.483 | 32.7 % · 93.8 % · 0.816 |
| 0.75 | 22.4 % · 100.0 % · 0.500 | 16.3 % · 87.5 % · 0.467 |

Elegir un umbral mirando esta tabla sobrestima el resultado: para la tesis vale la sección 5.1.

![Cobertura frente a acierto](figures/revisar_test.png)

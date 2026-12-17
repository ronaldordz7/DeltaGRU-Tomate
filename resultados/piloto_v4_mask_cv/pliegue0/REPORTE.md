# Reporte del experimento `piloto_v4_mask_cv/pliegue0`

> Generado automáticamente por `tomate run`. Los valores son media ± desviación estándar entre semillas.

> **Lote piloto**: k = número de ronda (sin hora de captura); los desvíos del protocolo están en `config_usada.yaml`.

## 1. Conjunto de datos

| Conjunto | Tomates | Muestras (ventanas 2 rondas → la siguiente) |
|---|---|---|
| train | 48 | 29 |
| val | 16 | 11 |
| test | 16 | 9 |

Detalle de la validación: [dataset/validacion.md](dataset/validacion.md)

## 2. Preentrenamiento del extractor (linear probe, validación)

| Pesos | F1-macro | Exactitud |
|---|---|---|
| imagenet | 0.604 | 0.605 |
| tomate_publico | 0.744 | 0.744 |

## 3. Desempeño en el conjunto de prueba

| Métrica | M0 | M1 |
|---|---|---|
| **F1-score macro** (indicador principal) | 0.413 ± 0.067 | 0.495 ± 0.172 |
| Exactitud | 0.667 ± 0.222 | 0.756 ± 0.093 |
| Precisión macro | 0.460 ± 0.071 | 0.496 ± 0.142 |
| Recall macro | 0.463 ± 0.163 | 0.512 ± 0.240 |
| MAE días restantes (observados) | 0.252 ± 0.161 | 0.491 ± 0.076 |
| MAE días restantes (incl. estimados) | 0.252 ± 0.161 | 0.491 ± 0.076 |

![Matrices de confusión](figures/confusion_test.png)

## 4. Contraste de la hipótesis

ΔF1-macro (M1 - M0) = **+0.0821**, IC 95 % [-0.0164; +0.1817], p unilateral = 0.0635 (bootstrap pareado por tomate, 10000 réplicas, 9 tomates de prueba, 5 semillas).

**No hay evidencia suficiente para aceptar H1** (el IC incluye 0).

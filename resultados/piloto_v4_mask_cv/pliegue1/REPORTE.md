# Reporte del experimento `piloto_v4_mask_cv/pliegue1`

> Generado automáticamente por `tomate run`. Los valores son media ± desviación estándar entre semillas.

> **Lote piloto**: k = número de ronda (sin hora de captura); los desvíos del protocolo están en `config_usada.yaml`.

## 1. Conjunto de datos

| Conjunto | Tomates | Muestras (ventanas 2 rondas → la siguiente) |
|---|---|---|
| train | 48 | 28 |
| val | 16 | 10 |
| test | 16 | 11 |

Detalle de la validación: [dataset/validacion.md](dataset/validacion.md)

## 2. Preentrenamiento del extractor (linear probe, validación)

| Pesos | F1-macro | Exactitud |
|---|---|---|
| imagenet | 0.731 | 0.732 |
| tomate_publico | 0.706 | 0.707 |

## 3. Desempeño en el conjunto de prueba

| Métrica | M0 | M1 |
|---|---|---|
| **F1-score macro** (indicador principal) | 0.720 ± 0.083 | 0.661 ± 0.045 |
| Exactitud | 0.782 ± 0.050 | 0.782 ± 0.050 |
| Precisión macro | 0.763 ± 0.105 | 0.796 ± 0.143 |
| Recall macro | 0.746 ± 0.124 | 0.642 ± 0.034 |
| MAE días restantes (observados) | 0.348 ± 0.243 | 0.566 ± 0.155 |
| MAE días restantes (incl. estimados) | 0.348 ± 0.243 | 0.566 ± 0.155 |

![Matrices de confusión](figures/confusion_test.png)

## 4. Contraste de la hipótesis

ΔF1-macro (M1 - M0) = **-0.0584**, IC 95 % [-0.3071; +0.2194], p unilateral = 0.7154 (bootstrap pareado por tomate, 10000 réplicas, 11 tomates de prueba, 5 semillas).

**No hay evidencia suficiente para aceptar H1** (el IC incluye 0).

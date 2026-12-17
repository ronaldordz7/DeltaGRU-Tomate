# Reporte del experimento `piloto_v4_mask_cv/pliegue2`

> Generado automáticamente por `tomate run`. Los valores son media ± desviación estándar entre semillas.

> **Lote piloto**: k = número de ronda (sin hora de captura); los desvíos del protocolo están en `config_usada.yaml`.

## 1. Conjunto de datos

| Conjunto | Tomates | Muestras (ventanas 2 rondas → la siguiente) |
|---|---|---|
| train | 48 | 29 |
| val | 16 | 10 |
| test | 16 | 10 |

Detalle de la validación: [dataset/validacion.md](dataset/validacion.md)

## 2. Preentrenamiento del extractor (linear probe, validación)

| Pesos | F1-macro | Exactitud |
|---|---|---|
| imagenet | 0.762 | 0.762 |
| tomate_publico | 0.734 | 0.738 |

## 3. Desempeño en el conjunto de prueba

| Métrica | M0 | M1 |
|---|---|---|
| **F1-score macro** (indicador principal) | 0.791 ± 0.154 | 0.742 ± 0.076 |
| Exactitud | 0.800 ± 0.158 | 0.780 ± 0.084 |
| Precisión macro | 0.840 ± 0.123 | 0.818 ± 0.089 |
| Recall macro | 0.838 ± 0.106 | 0.767 ± 0.062 |
| MAE días restantes (observados) | 0.580 ± 0.209 | 0.529 ± 0.088 |
| MAE días restantes (incl. estimados) | 0.580 ± 0.209 | 0.529 ± 0.088 |

![Matrices de confusión](figures/confusion_test.png)

## 4. Contraste de la hipótesis

ΔF1-macro (M1 - M0) = **-0.0491**, IC 95 % [-0.2977; +0.1376], p unilateral = 0.6937 (bootstrap pareado por tomate, 10000 réplicas, 10 tomates de prueba, 5 semillas).

**No hay evidencia suficiente para aceptar H1** (el IC incluye 0).

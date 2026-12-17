# Reporte del experimento `piloto_v4_mask_cv/pliegue3`

> Generado automáticamente por `tomate run`. Los valores son media ± desviación estándar entre semillas.

> **Lote piloto**: k = número de ronda (sin hora de captura); los desvíos del protocolo están en `config_usada.yaml`.

## 1. Conjunto de datos

| Conjunto | Tomates | Muestras (ventanas 2 rondas → la siguiente) |
|---|---|---|
| train | 48 | 30 |
| val | 16 | 9 |
| test | 16 | 10 |

Detalle de la validación: [dataset/validacion.md](dataset/validacion.md)

## 2. Preentrenamiento del extractor (linear probe, validación)

| Pesos | F1-macro | Exactitud |
|---|---|---|
| imagenet | 0.588 | 0.615 |
| tomate_publico | 0.717 | 0.718 |

## 3. Desempeño en el conjunto de prueba

| Métrica | M0 | M1 |
|---|---|---|
| **F1-score macro** (indicador principal) | 0.395 ± 0.042 | 0.444 ± 0.000 |
| Exactitud | 0.660 ± 0.114 | 0.800 ± 0.000 |
| Precisión macro | 0.382 ± 0.016 | 0.400 ± 0.000 |
| Recall macro | 0.412 ± 0.071 | 0.500 ± 0.000 |
| MAE días restantes (observados) | 0.393 ± 0.111 | 0.377 ± 0.152 |
| MAE días restantes (incl. estimados) | 0.393 ± 0.111 | 0.377 ± 0.152 |

![Matrices de confusión](figures/confusion_test.png)

## 4. Contraste de la hipótesis

ΔF1-macro (M1 - M0) = **+0.0492**, IC 95 % [+0.0000; +0.1257], p unilateral = 0.0282 (bootstrap pareado por tomate, 10000 réplicas, 10 tomates de prueba, 5 semillas).

**No hay evidencia suficiente para aceptar H1** (el IC incluye 0).

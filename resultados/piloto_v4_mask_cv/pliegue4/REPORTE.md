# Reporte del experimento `piloto_v4_mask_cv/pliegue4`

> Generado automáticamente por `tomate run`. Los valores son media ± desviación estándar entre semillas.

> **Lote piloto**: k = número de ronda (sin hora de captura); los desvíos del protocolo están en `config_usada.yaml`.

## 1. Conjunto de datos

| Conjunto | Tomates | Muestras (ventanas 2 rondas → la siguiente) |
|---|---|---|
| train | 48 | 31 |
| val | 16 | 9 |
| test | 16 | 9 |

Detalle de la validación: [dataset/validacion.md](dataset/validacion.md)

## 2. Preentrenamiento del extractor (linear probe, validación)

| Pesos | F1-macro | Exactitud |
|---|---|---|
| imagenet | 0.749 | 0.750 |
| tomate_publico | 0.721 | 0.725 |

## 3. Desempeño en el conjunto de prueba

| Métrica | M0 | M1 |
|---|---|---|
| **F1-score macro** (indicador principal) | 0.447 ± 0.055 | 0.474 ± 0.043 |
| Exactitud | 0.822 ± 0.169 | 0.911 ± 0.145 |
| Precisión macro | 0.500 ± 0.000 | 0.500 ± 0.000 |
| Recall macro | 0.411 ± 0.084 | 0.456 ± 0.072 |
| MAE días restantes (observados) | 0.632 ± 0.369 | 0.632 ± 0.132 |
| MAE días restantes (incl. estimados) | 0.632 ± 0.369 | 0.632 ± 0.132 |

![Matrices de confusión](figures/confusion_test.png)

## 4. Contraste de la hipótesis

ΔF1-macro (M1 - M0) = **+0.0270**, IC 95 % [-0.0075; +0.0822], p unilateral = 0.1075 (bootstrap pareado por tomate, 10000 réplicas, 9 tomates de prueba, 5 semillas).

**No hay evidencia suficiente para aceptar H1** (el IC incluye 0).

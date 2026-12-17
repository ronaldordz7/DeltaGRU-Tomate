# 03 · Arquitectura: de la tesis al código

## Ecuaciones

| Ecuación de la tesis | Código |
|---|---|
| (1) `z_t = Fusión(F_A,t, F_B,t)`: concatenación + proyección lineal 2560 → 128 | `models.ViewFusion` |
| (2) `Δz_t = z_t − z_(t−1)`, con `Δz = 0` en la primera captura de la secuencia | `models.change_features` |
| (3) `Δz_t⁽⁰⁾ = z_t − z_0` | `models.change_features` |
| (4) `x_t = [z_t ; Δz_t ; Δz_t⁽⁰⁾]` (M1); `x_t = z_t` (M0) | `models.TemporalModel.forward` |
| (5) `h_τ = GRU(x_τ, h_(τ−1))`, τ ∈ {t−48, t−24, t} | `TemporalModel.gru` |
| (6) `ŷ_(t+24) = softmax(W h_t + b)` | `TemporalModel.cls_head` (Dropout 0,3 + Linear) |
| (7)–(11) exactitud, precisión, recall, F1, F1-macro | `evaluate.classification_metrics` |
| (12) `d̂_t = w_dᵀ h_t + b_d` | `TemporalModel.reg_head` |
| (13) MAE de días restantes | `evaluate.mae_days` |
| (14) reducción potencial de merma | `fefo.run_fefo` |

## Tabla 9 ↔ `configs/default.yaml`

| Componente (Tabla 9) | Valor | Clave |
|---|---|---|
| Entrada | A y B en t−48, t−24, t (+ z₀ en M1) | `data.window: 3` |
| Preprocesamiento | 224×224, media/desv. de ImageNet | `segment.image_size`, `dataset.IMAGENET_MEAN/STD` |
| Extractor | EfficientNet-B0 ImageNet, pesos compartidos, 1280 | `backbone.name`, `backbone.feat_dim` |
| Ajuste previo | imágenes individuales, 2 últimos bloques | `backbone.trainable_blocks: 2`, `backbone.finetune` |
| Fusión | 2560 → d = 128 | `temporal.fusion_dim` |
| GRU | 1 capa, 64 unidades | `temporal.gru_layers`, `temporal.gru_hidden` |
| Clasificación | dropout 0,3 + softmax de 3 clases | `temporal.dropout`, `data.classes` |
| Pérdida | CE ponderada por clase + λ·L1, λ = 1 | `train.class_weighted_ce`, `train.lambda_reg` |
| Optimizador | Adam, 1e-4 (EfficientNet) y 1e-3 (GRU y salidas) | `train.lr_backbone`, `train.lr_head` |
| Entrenamiento | lote 16, ≤ 50 épocas, detención temprana por F1-macro de validación | `train.batch_size`, `train.max_epochs`, `train.patience` |
| Semillas | ≥ 5 | `train.seeds` |

La prueba `tests/test_models.py::test_m0_m1_differ_only_in_gru_input` verifica que la **única** diferencia de parámetros entre M0 y M1 es la matriz de entrada de la GRU (128 vs 384).

## Decisiones de implementación (para describir en la tesis)

1. **Entrenamiento en dos fases** (sección 5.7: "se ajustó la EfficientNet-B0 con imágenes individuales … y luego se entrenaron la GRU y el clasificador"):
   - Fase 1: la EfficientNet-B0 se ajusta para clasificar la categoría **actual** de cada imagen, usando solo tomates de entrenamiento.
   - Fase 2: con la red congelada se extraen las características una vez (`features.pt`) y se entrenan M0 y M1. Esto hace que las 5 semillas × 2 modelos tarden minutos.
   - Opción: `train.freeze_backbone: false` entrena todo junto (más lento, con aumento de datos por secuencia).
2. **Δz = 0 en la primera captura de la ventana** (t−48), como dice la Tabla 9, aunque exista una captura anterior.
3. **Días restantes de tomates censurados** (usados antes de deteriorarse): `data.censored_strategy`
   - `estimate` (por defecto): días hasta la última captura + mediana de días que tardaron los tomates de **entrenamiento** en pasar de esa categoría a `no_apta`.
   - `mask`: se excluyen de la pérdida L1.
   - El MAE se reporta en dos versiones: **solo observados** (el principal) e incluyendo estimados.
4. **Etiqueta de la captura** = categoría más deteriorada entre las dos vistas si difieren (criterio conservador).
5. **Partición por tomate estratificada** por la peor categoría alcanzada; se guarda en `splits.json` y se reutiliza siempre.
6. **ΔF1 con IC 95 %**: bootstrap pareado por tomate (se remuestrean tomates de prueba; en cada réplica se promedia ΔF1 sobre las semillas). H1 se acepta si el límite inferior del IC es > 0.

# 04 · Ejecución

Todos los comandos se ejecutan desde la raíz del repositorio con el entorno activado (`source .venv/bin/activate`).

## Instalación

```bash
python3 -m venv .venv && source .venv/bin/activate
# GPU RTX serie 50 (Blackwell) necesita CUDA 12.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[segment,public,dev]"
pytest                      # todas las pruebas deben pasar
```

## Preparación (se puede hacer ya, sin el dataset real)

```bash
# Prueba de extremo a extremo con datos sintéticos
tomate synthetic
tomate run --config configs/synthetic.yaml

# Etapa A: backbone que "sabe" de tomates
tomate download-public                  # -> data/public/tomato_quality_classification/
tomate pretrain-public                  # -> weights/backbone_tomato.pt

# SAM 3: solicitar acceso y copiar weights/sam3.pt (ver weights/README.md)
```

## Con el dataset real

```bash
tomate validate                         # revisar outputs/los_betos/dataset/validacion.md
tomate segment                          # recortes en data/crops/ + lámina de control
tomate run                              # todo lo demás
```

Pasos sueltos: `tomate run --steps train evaluate stats report`

| Paso | Qué hace | Salida |
|---|---|---|
| `validate` | valida el protocolo, crea capturas y la partición por tomate | `dataset/` y `splits.json` |
| `segment` | recorta el tomate de cada foto | `data/crops/`, `figures/segmentacion_muestras.png` |
| `finetune` | ajusta la EfficientNet-B0 con imágenes individuales (Fase 1) | `backbone/backbone_finetuned.pt` |
| `probe` | ImageNet vs backbone de tomate (linear probe) | `metrics/linear_probe.json` |
| `features` | extrae 1280 características por imagen | `features/features.pt` |
| `train` | M0 y M1 × 5 semillas (Fase 2) | `models/`, `predictions/` |
| `evaluate` | métricas de validación y prueba | `metrics/metrics_{val,test}.json`, `figures/confusion_test.png` |
| `stats` | ΔF1 con IC 95 % y κ de Cohen | `metrics/stats.json` |
| `fefo` | simulación FEFO | `metrics/fefo.json` |
| `report` | resumen para el capítulo 6 | `REPORTE.md` |

## Carpeta de resultados

```
outputs/<run_name>/
├── REPORTE.md                 # tablas listas para la tesis
├── config_usada.yaml          # configuración exacta (reproducibilidad)
├── splits.json                # tomates de entrenamiento / validación / prueba
├── dataset/                   # validacion.md, capturas.csv, muestras_por_conjunto.json
├── backbone/                  # backbone_finetuned.pt + historial
├── features/                  # features.pt
├── models/                    # M0_seed0.pt … M1_seed4.pt + historiales
├── predictions/               # predictions.csv, predictions_fefo.csv
├── metrics/                   # *.json
└── figures/                   # matrices de confusión, lámina de segmentación
```

## Experimentos y ablaciones

Cada experimento usa su propio `run_name`, así no se pisan:

```bash
tomate run --set run_name=sin_recorte segment.method=none paths.crops_dir=data/crops_none
tomate run --set run_name=sin_pre_tomate backbone.tomato_checkpoint=null
tomate run --set run_name=censura_mask data.censored_strategy=mask
```

> **Regla de oro:** el conjunto de prueba se usa una sola vez (sección 5.7). Ajustar hiperparámetros mirando solo `metrics_val.json`.

### Validación cruzada por tomate (lotes pequeños)

Con pocos tomates, una sola partición deja muy pocas muestras de prueba y el resultado depende de qué tomates cayeron ahí. `tomate cv` reparte los tomates en k pliegues estratificados. En cada pliegue, uno es prueba, el siguiente es validación (parada temprana) y el resto es entrenamiento, así que **cada tomate se prueba una sola vez**. El extractor se reajusta en cada pliegue solo con sus tomates de entrenamiento, para que no haya fuga.

```bash
tomate cv --config configs/piloto.yaml --pliegues 5
```

Salidas en `outputs/<run_name>_cv/`:
- `pliegues.json`
- `pliegueN/`: un experimento completo por pliegue.
- `predictions/predictions_test_cv.csv`: las predicciones de prueba juntas.
- `metrics/`: métricas y bootstrap pareado por tomate sobre todos los tomates.
- `REPORTE_CV.md`.

## Tiempos de referencia

En la RTX 5060 Laptop (8 GB): el dataset sintético completo (60 tomates, 10 entrenamientos) tarda unos minutos. La segmentación con SAM 3 se hace una sola vez por imagen; los recortes ya hechos se omiten al volver a ejecutar.

## Opción «revisar» de M0 y M1

Con esta opción el modelo responde solo cuando su confianza es suficiente: la probabilidad máxima,
promediada entre las semillas, debe ser ≥ umbral. En los demás casos la salida es «revisar» y
decide una persona. El cálculo está en `src/tomate/evaluate.py` y la configuración en
`eval.revisar` de `configs/default.yaml`. `tomate cv` agrega la sección 5 a `REPORTE_CV.md`:

- **5.1, resultado a informar.** Cada pliegue elige su umbral **con su validación**: el de mayor
  F1-macro entre los que responden al menos `cobertura_min` de los casos. Luego lo aplica a su
  prueba; la prueba no interviene en la elección. Las decisiones quedan en
  `predictions/revisar_test_cv.csv` y las métricas en `metrics/revisar_validacion.json`.
- **5.2, curva exploratoria.** Muestra todos los umbrales sobre la prueba. Sirve para ver el
  compromiso entre cobertura y acierto, pero elegir un umbral mirándola sobrestima el resultado.
  El valor `umbral: 0.65` de la configuración se eligió así, mirando la prueba del piloto v3, y
  solo marca un punto en la figura.
- **Referencia trivial.** Se informa siempre: es la exactitud de decir siempre la clase más
  frecuente. En el piloto da 81,6 %, porque 40 de 49 tomates terminan en «usar pronto». Una
  exactitud cercana a ese valor no demuestra nada; la métrica principal sigue siendo el F1-macro.
- **Las métricas valen solo para los casos respondidos.** Se reportan siempre junto con la
  cobertura.

Resultado en el piloto v3 (49 tomates; outputs/piloto_v3_cv/REPORTE_CV.md, sección 5.1):

| | M0 | M1 |
|---|---|---|
| Casos que responde | 95,9 % | 81,6 % |
| Exactitud de los respondidos | 78,7 % | 82,5 % |
| F1-macro de los respondidos | 0,656 | 0,679 |

## Días restantes de aptitud (MAE, objetivo específico 4) en el piloto

**Cómo se calcula.**
- Días restantes en la captura k = capturas que faltan hasta la primera «no apta» (ecuación 12).
- «No apta» se guarda en la columna `unfit` (src/tomate/manifest.py) **antes** de agrupar las
  clases. Así los días se miden aunque el piloto clasifique en 2 clases.
- Los tomates que nunca llegan a «no apta» están censurados.
- El MAE principal usa solo los tomates con días **observados** (`mae_days_observed`, en
  src/tomate/evaluate.py).

**Resultados.** Validación cruzada por tomate, 49 tomates, 14 de ellos con días observados:

| Corrida | Censurados | F1 M0 | F1 M1 | MAE M0 | MAE M1 |
|---|---|---|---|---|---|
| piloto_v4_cv | estimate (mediana de entrenamiento) | 0,628 | 0,562 | 1,207 | 1,032 |
| **piloto_v4_mask_cv** (configs/piloto.yaml) | mask (no entran) | 0,643 | 0,644 | **0,475** | **0,526** |
| Referencia trivial: decir siempre 0,5 | | | | 0,500 | 0,500 |

El MAE está en **rondas**. La opción `mask` se eligió **después** de ver las dos corridas: con
solo 3 rondas, la mediana de estimación sale de muy pocos tomates y su ruido empeora también la
categoría. Hay que declararlo.

**Limitación.** Los 14 tomates observados tienen 0 o 1 ronda restante. Por eso decir siempre 0,5
ya da un MAE de 0,5, y M0 y M1 quedan alrededor de ese valor. El MAE **se puede evaluar**, como
pide el OE4, pero con este piloto no muestra que el modelo prediga los días mejor que una
constante. Para un MAE informativo, el dataset final debe seguir cada tomate hasta «no apta»,
con fotos diarias, y medir en días (`capture_index: horas`).

### Estado de los objetivos (piloto v4)

| Objetivo | Estado |
|---|---|
| OE1 · Arquitectura de M1 y M0 | Hecho |
| OE2 · Dataset longitudinal | Piloto: 3 rondas, 49 tomates completos, un evaluador |
| OE3 · Mismo entrenamiento y partición por tomate | Hecho (validación cruzada de 5 pliegues) |
| OE4 · F1, exactitud, precisión, recall, matriz de confusión y MAE | Hecho en el piloto (MAE en rondas, n = 14) |
| OE5 · Simulación FEFO | Falta el registro de la rotación real |
| Hipótesis (F1 de M1 > F1 de M0) | No demostrada: ΔF1 +0,001, IC 95 % [−0,116; +0,108] |

# 00 · Metodología: CRISP-DM

El estudio sigue **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*; Chapman et al., 2000), que tiene seis fases iterativas. El prototipo web de demostración se desarrolla dentro de la fase 6 y puede seguir un ciclo en **cascada** (requisitos → diseño → implementación → pruebas), porque sus requisitos son fijos y pequeños.

```
 1 Comprensión del negocio ⇄ 2 Comprensión de los datos
              │                          │
              ▼                          ▼
        3 Preparación de los datos ⇄ 4 Modelado
                                         │
                                         ▼
                                   5 Evaluación ──(si no cumple)──► vuelve a 1 o 3
                                         │
                                         ▼
                                   6 Despliegue (FEFO + prototipo web)
```

## Fases ↔ objetivos ↔ código

| Fase CRISP-DM | Objetivo específico de la tesis | Actividades | Código / comando | Entregable |
|---|---|---|---|---|
| **1. Comprensión del negocio** | (contexto, cap. 1-2) | Problema de merma en Los Betos; categorías ligadas a decisiones (reservar / usar primero / descartar); criterio de éxito: F1-macro de M1 > M0 con IC 95 % | — | [05_observaciones_tesis.md](05_observaciones_tesis.md), capítulos 1-2 |
| **2. Comprensión de los datos** | OE2: construir el dataset longitudinal | Protocolo de captura A/B cada 24 h; guía de etiquetado; dos evaluadores; revisión de continuidad, balance y concordancia (Tabla 8) | `tomate validate`, `manifest.py`, `stats.cohen_kappa` | `dataset/validacion.md`, κ de Cohen |
| **3. Preparación de los datos** | OE2 (cont.) | Limpieza; recorte del tomate (SAM 3); 224×224 y normalización; ventanas t−48, t−24, t → t+24; días restantes; partición por tomate; aumento de datos (Tabla 7) | `tomate segment`, `segment.py`, `windows.py`, `splits.py`, `dataset.py` | `data/crops/`, `splits.json`, `capturas.csv` |
| **4. Modelado** | OE1: diseñar M0 y M1. OE3: entrenarlos | Selección de modelos preentrenados; EfficientNet-B0 → fusión → GRU → 2 salidas; preentrenamiento en tomates; 5 semillas, mismo presupuesto | `models.py`, `pretrain_backbone.py`, `train.py`, `tomate run --steps finetune features train` | `models/*.pt`, [01](01_seleccion_de_modelos.md), [03](03_arquitectura.md) |
| **5. Evaluación** | OE4: F1-macro, exactitud, precisión, recall, matriz de confusión, MAE; contraste de hipótesis | Métricas en prueba (una sola vez); ΔF1 con bootstrap pareado por tomate | `evaluate.py`, `stats.py`, `tomate run --steps evaluate stats` | `metrics/*.json`, `figures/confusion_test.png` |
| **6. Despliegue** | OE5: potencial de reducción de merma (FEFO) + prototipo web | Simulación contrafactual FEFO; prototipo de consulta por tomate (en cascada) | `fefo.py`, `report.py`; prototipo web (pendiente) | `metrics/fefo.json`, `REPORTE.md` |

## Iteraciones previstas

- **5 → 3:** si la matriz de confusión muestra que `no_apta` casi no aparece, revisar el balance o los pesos de clase.
- **5 → 4:** el ajuste de hiperparámetros usa **solo** validación; prueba se evalúa una vez al final.
- **2 → 1:** si el κ entre evaluadores es bajo, refinar la guía de etiquetado antes de seguir.

## Dónde va en la tesis

- **5.3 Método de investigación** o **5.7 Procedimiento:** declarar CRISP-DM y presentar esta tabla de fases.
- **Capítulo 6:** se puede ordenar por objetivo específico, como ya está, e indicar en cada uno la fase CRISP-DM.

## Referencia

Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.

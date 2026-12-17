# Implementation Plan: Comprensión de los datos: protocolo, validación y EDA

**Branch**: `001-comprension-datos` (carpeta; git diferido) | **Date**: 2026-12-13 | **Spec**: [spec.md](./spec.md)

**Note**: This template is filled in by the `/speckit-plan` command; its definition describes the execution workflow.

## Summary

Fase 2 de CRISP-DM (OE2). Se completa la validación existente del dataset longitudinal (archivos
inexistentes, muestras perdidas por días faltantes, reporte legible) y se agrega un módulo de EDA
que produce **dos anexos de la tesis**, cada uno en Markdown y PDF con el mismo contenido:

- **Anexo A: dataset de Los Betos**: volumen, calidad de captura, etiquetas y κ, dinámica temporal
  (matriz de transición y Kaplan–Meier con censura), color del fruto en CIELAB, muestras para el
  modelo, galería, hallazgos y alertas.
- **Anexo B: datasets públicos de tomate**: fuente y licencia, clases y desbalance, resoluciones,
  calidad, duplicados (dHash), color por clase, galería y comparación con Los Betos.

Enfoque técnico (ver [research.md](./research.md)): un documento intermedio de bloques con dos
renderizadores (Markdown y ReportLab), así ambas versiones tienen el mismo contenido. Kaplan–Meier,
CIELAB, nitidez y dHash se implementan en NumPy, sin dependencias pesadas.

## Technical Context

**Language/Version**: Python 3.12 (mínimo 3.10)

**Primary Dependencies**: pandas, NumPy, matplotlib, Pillow, scikit-learn (κ); **nueva**:
ReportLab ≥ 4 (PDF). Reutiliza `tomate.manifest`, `tomate.windows`, `tomate.segment`.

**Storage**: archivos: CSV de entrada (`manifest.csv`, `tomatoes.csv`, `source.json`); salidas en
`outputs/<run_name>/eda/…` (Markdown, PDF, PNG, CSV, JSON).

**Testing**: pytest; datos sintéticos (`tomate synthetic`) más errores sembrados; dataset público
sintético en formato carpeta/clase para el anexo B.

**Target Platform**: WSL Ubuntu 24.04 (laptop con RTX 5060); el EDA no necesita GPU.

**Project Type**: librería de Python con CLI (`tomate`).

**Performance Goals**: validación < 2 min y anexo A < 10 min para 1200 imágenes (SC-002); anexo B
de unas 3600 imágenes públicas < 10 min.

**Constraints**: sin `sudo` ni paquetes del sistema; salida determinista (SC-005); figuras a 300 ppp
con leyendas en español y numeración por anexo (A1, A2…; B1…); fuentes con tildes y símbolos.

**Scale/Scope**: ~85 tomates, ~600 capturas, ~1200 imágenes (Tabla 4); 1 a 3 datasets públicos con
unas 1600 a 2000 imágenes cada uno.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principio | Evaluación | Estado |
|---|---|---|
| I. La tesis es la fuente | Cada FR cita una sección de la tesis (2.5, 4.1, 5.6, 5.7, Tabla 8). Los anexos no cambian la arquitectura de la Tabla 9 | ✅ |
| II. Sin fuga de información | El EDA es descriptivo (FR-023); no fija parámetros del modelo. El balance por conjunto (FR-016) solo se lee de `splits.json`, no lo crea | ✅ |
| III. Comparabilidad M0/M1 | No aplica (no toca los modelos) | ✅ N/A |
| IV. Prueba sellada | Solo se reporta la distribución de etiquetas de prueba, no el desempeño. Queda declarado en el anexo | ✅ |
| V. Reproducibilidad | Una acción (`tomate eda`), salida determinista, carpeta por fecha de corte, `config_usada.yaml`; se agrega `requirements.lock` (R11) | ✅ |
| VI. Harness primero | Cada FR tiene un test (ver Trazabilidad); errores sembrados para SC-001; prueba de determinismo para SC-005 | ✅ |
| VII. Integridad de datos | Lectura sola de `data/raw/`; κ obligatorio; las transiciones de mejora se señalan, no se corrigen | ✅ |
| VIII. Simplicidad | Una sola dependencia nueva (ReportLab), justificada en R1; KM, CIELAB y dHash propios en lugar de 3 librerías | ✅ |

**Resultado**: pasa sin violaciones. Re-evaluado tras la fase 1: sin cambios.

## Project Structure

### Documentation (this feature)

```text
specs/001-comprension-datos/
├── plan.md              # este archivo
├── research.md          # fase 0: decisiones técnicas R1–R11
├── data-model.md        # fase 1: entidades, reglas de validación, estados
├── quickstart.md        # fase 1: escenarios de verificación ejecutables
├── contracts/
│   ├── cli.md           # comandos `tomate validate` y `tomate eda`
│   ├── input-data.md    # manifest.csv, tomatoes.csv, source.json, carpeta/clase
│   └── eda-outputs.md   # estructura de los anexos y de la carpeta de salida
├── checklists/
│   └── requirements.md  # calidad de la especificación
└── tasks.md             # fase 2 (/speckit-tasks)
```

### Source Code (repository root)

```text
src/tomate/
├── manifest.py              # (modificar) archivos inexistentes, muestras perdidas, reporte
├── validation_report.py     # (nuevo) reporte de validación como documento (MD + PDF)
├── eda/                     # (nuevo)
│   ├── __init__.py
│   ├── document.py          # bloques, numeración por anexo, renderizadores Markdown y PDF
│   ├── image_stats.py       # nitidez, brillo, exposición, CIELAB, a*/b*, dHash, máscara del fruto
│   ├── survival.py          # Kaplan–Meier con IC de Greenwood, mediana
│   ├── alerts.py            # reglas de alerta con umbrales configurables
│   ├── figures.py           # estilo común de figuras (300 ppp, deterministas)
│   ├── longitudinal.py      # anexo A: secciones FR-010 a FR-019
│   └── public.py            # anexo B: secciones FR-024 / FR-025
├── pretrain_backbone.py     # (modificar) download_public escribe source.json
├── synthetic.py             # (modificar) dataset público sintético y siembra de errores
└── cli.py                   # (modificar) subcomando `tomate eda`

configs/default.yaml         # (modificar) sección `eda:`
data/plantillas/source.json  # (nuevo) plantilla de metadatos de un dataset público
docs/02_protocolo_de_datos.md# (modificar) alinear con FR-001 a FR-008
docs/trazabilidad.md         # (nuevo) FR ↔ tesis ↔ módulo ↔ test
requirements.lock            # (nuevo) versiones exactas (R11)

tests/
├── test_data.py             # (existente) se amplía con FR-002/003/005/006
├── test_validation.py       # (nuevo) errores sembrados (SC-001), FR-004, FR-007
└── eda/
    ├── test_document.py     # MD y PDF con igual contenido, numeración (FR-019, FR-020)
    ├── test_image_stats.py  # CIELAB contra valores de referencia, nitidez, dHash
    ├── test_survival.py     # KM contra un ejemplo publicado, censura
    ├── test_alerts.py       # umbrales FR-018
    ├── test_longitudinal.py # secciones completas y determinismo (SC-003, SC-005, SC-006)
    └── test_public.py       # anexo B sin Los Betos (FR-025), duplicados
```

**Structure Decision**: se mantiene la librería única `src/tomate/` con un subpaquete `eda/`,
porque el EDA reutiliza la lectura de capturas (`manifest.py`), las ventanas (`windows.py`) y la
máscara del fruto (`segment.py`). Los tests de EDA van en `tests/eda/`, igual que el subpaquete.

## Trazabilidad (resumen; la tabla completa va en `docs/trazabilidad.md`)

| FR | Módulo | Test |
|---|---|---|
| FR-001–FR-006 | `manifest.py`, `windows.py` | `test_data.py`, `test_validation.py` |
| FR-007 | `manifest.py` (solo lectura) | `test_validation.py::test_raw_untouched` |
| FR-008 | `docs/02_protocolo_de_datos.md`, `data/plantillas/` | `test_validation.py::test_templates_validate` |
| FR-009 | `validation_report.py` | `test_validation.py` |
| FR-010–FR-018 | `eda/longitudinal.py`, `eda/survival.py`, `eda/image_stats.py`, `eda/alerts.py` | `tests/eda/*` |
| FR-019–FR-020 | `eda/document.py`, `eda/figures.py` | `test_document.py` |
| FR-021, FR-024, FR-025 | `eda/public.py` | `test_public.py` |
| FR-022 | `cli.py`, `eda/*` | `test_longitudinal.py::test_deterministic` |
| FR-023 | `eda/longitudinal.py` (solo lee `splits.json`) | `test_longitudinal.py::test_no_split_creation` |

## Complexity Tracking

Sin violaciones de la constitución; no hay nada que justificar.

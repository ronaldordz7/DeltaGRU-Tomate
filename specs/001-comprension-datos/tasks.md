---

description: "Lista de tareas de la funcionalidad 001: comprensión de los datos (validación y EDA)"
---

# Tasks: Comprensión de los datos: protocolo, validación y EDA

**Input**: Design documents from `/specs/001-comprension-datos/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: OBLIGATORIOS por la constitución (principio VI: cada FR con al menos un test que lo cite
por su ID). Dentro de cada historia, los tests se escriben primero y deben fallar antes de implementar.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

## Path Conventions

Proyecto único: `src/tomate/`, `tests/` en la raíz del repositorio (ver plan.md, Project Structure).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: dependencias, configuración y esqueleto del subpaquete `eda`

- [x] T001 Agregar `reportlab>=4` a `dependencies` en pyproject.toml e instalarla en `.venv` (research R1)
- [x] T002 [P] Agregar la sección `eda:` de contracts/input-data.md a configs/default.yaml y reducir `eda.target_tomatoes` a 60 en configs/synthetic.yaml
- [x] T003 [P] Crear el subpaquete con docstrings de módulo vacíos: src/tomate/eda/__init__.py, document.py, figures.py, image_stats.py, survival.py, alerts.py, longitudinal.py, public.py
- [x] T004 Verificar que la línea base existente pasa: `pytest tests/test_models.py tests/test_data.py tests/test_stats.py` (registrar el resultado en specs/001-comprension-datos/quickstart.md si algo falla)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: documento de anexo (MD + PDF), estilo de figuras, estadísticas de imagen, alertas y
generadores de datos de prueba que usan TODAS las historias

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

### Tests (escribir primero)

- [x] T005 [P] Test de documento en tests/eda/test_document.py: numeración por anexo A1, A2… con contadores separados de figura y tabla; mismo título, nota y fuente en MD y en el texto extraído del PDF; tildes y símbolos κ Δ ± a*/b* presentes en el PDF (FR-019, FR-020, SC-003)
- [x] T006 [P] Test de estadísticas de imagen en tests/eda/test_image_stats.py: CIELAB de colores de referencia (blanco D65 → L*=100; rojo sRGB puro → L*≈53,2, a*≈80,1, b*≈67,2), la nitidez baja al desenfocar, la exposición detecta recortes, dHash da distancia 0 en la misma imagen y > 4 en imágenes distintas (research R3–R5)
- [x] T007 [P] Test de alertas en tests/eda/test_alerts.py: cada regla se dispara justo por encima o por debajo del umbral y produce Alerta.codigo, Alerta.nivel, Alerta.mensaje, Alerta.valor, Alerta.umbral y Alerta.recomendacion de data-model.md (FR-018)

### Implementation

- [x] T008 Implementar en src/tomate/eda/document.py los bloques `Heading`, `Paragraph`, `Table`, `Figure`, `AlertList` y la clase `AnnexDocument(letter)` con numeración automática (data-model.md, Documento de anexo)
- [x] T009 Implementar en src/tomate/eda/document.py el renderizador Markdown (formato de contracts/eda-outputs.md: título en negrita arriba, nota y fuente abajo) y el renderizador PDF con ReportLab Platypus: fuente DejaVu Sans tomada de matplotlib, A4, tablas con repetición de encabezado, imágenes escaladas al ancho útil (depende de T008)
- [x] T010 [P] Implementar en src/tomate/eda/figures.py el estilo común (tamaño, fuente, paleta accesible, 300 ppp) y `save_figure(fig, path)` sin metadatos de fecha para que sea determinista (research R9)
- [x] T011 [P] Implementar en src/tomate/eda/image_stats.py: `sharpness` (varianza del Laplaciano), `brightness`, `exposure_clipping`, `srgb_to_lab`, `fruit_color_stats` (máscara de `segment.SaturationSegmenter`; L*, a*, b*, a*/b*, tono), `dhash` y `hamming`, todo sobre imagen reducida a 512 px; y `image_table(paths)` que devuelve un DataFrame (research R3–R5)
- [x] T012 [P] Implementar en src/tomate/eda/alerts.py `Alert` con los campos data-model.md Alerta.codigo, Alerta.nivel, Alerta.mensaje, Alerta.valor, Alerta.umbral y Alerta.recomendacion, y las reglas `CLASE_MINORITARIA`, `KAPPA_BAJO`, `EXCLUSION_ALTA`, `TOMATE_SIN_MUESTRAS`, `TRANSICION_MEJORA`, `META_TOMATES`, `SIN_LICENCIA`, `DUPLICADOS` leyendo umbrales de `cfg.eda`
- [x] T013 Agregar a src/tomate/synthetic.py `inject_errors(out_dir)`, que siembra los 6 errores de research R10 sobre una copia del dataset sintético y devuelve la lista esperada, y `generate_public(out_dir)`, que genera un dataset público sintético carpeta/clase (`fresh`, `rotten`) con su `source.json`

**Checkpoint**: T005–T007 en verde; ya se pueden implementar las historias

---

## Phase 3: User Story 1 - Validar el dataset entregado (Priority: P1) 🎯 MVP

**Goal**: la validación detecta todos los incumplimientos del protocolo, separa errores de
advertencias, cuenta muestras útiles y perdidas, y produce un reporte en Markdown y PDF

**Independent Test**: `pytest tests/test_validation.py` con los errores sembrados de T013, y
`tomate validate --config configs/synthetic.yaml` termina con código 0

### Tests for User Story 1 ⚠️

- [x] T014 [P] [US1] Test de errores sembrados en tests/test_validation.py: los 6 errores de `inject_errors` se detectan con la severidad de data-model.md (100 %, SC-001, FR-004); además, FR-001: tablas con columnas faltantes o vacías dan un error que nombra las columnas, y un dataset que cumple el formato se acepta; caso borde: dos fotos del mismo tomate, vista y día dan una advertencia de duplicado
- [x] T015 [P] [US1] Test en tests/test_validation.py: las fotos de data/raw/ no cambian (hash antes y después) tras validar (FR-007); data-model.md Muestra.muestras_perdidas es exacto en un tomate con un día faltante (FR-006); `validacion.md`, `validacion.pdf` y `validacion.json` existen y contienen resumen, errores, advertencias y distribución de categorías (FR-009); la primera foto en un día distinto del ingreso es un error (FR-002, FR-004)
- [x] T016 [P] [US1] Ampliar tests/test_data.py con casos de FR-002 (±2 h exactos en el límite), FR-003 (vista faltante) y FR-005 (consenso, discrepancia → más deteriorada, etiquetas distintas entre vistas)

### Implementation for User Story 1

- [x] T017 [US1] En src/tomate/manifest.py validar que cada data-model.md Imagen.archivo exista y se pueda abrir (error), que Imagen.tomate_id exista en tomatoes.csv (advertencia), que Imagen.fecha_hora sea interpretable (error con número de fila) y que Imagen.vista sea A o B (error con número de fila)
- [x] T018 [US1] En src/tomate/manifest.py validar data-model.md Tomate.tomate_id (único), Tomate.fecha_ingreso (obligatoria y del mismo día que la primera foto: si no, error de captura de ingreso faltante), Tomate.fecha_uso y Tomate.fecha_descarte (≥ ingreso, excluyentes); y reportar la fila exacta de cada etiqueta inválida (Imagen.etiqueta_ev1, Imagen.etiqueta_ev2, Imagen.etiqueta)
- [x] T019 [US1] En src/tomate/manifest.py revisar `build_captures` contra data-model.md Captura.k, Captura.desfase, Captura.vistas y Captura.label (corregir lo que no coincida), y agregar `samples_report(captures, window, horizon)` con data-model.md Muestra.muestras_utiles y Muestra.muestras_perdidas por tomate, usando `windows.build_windows`
- [x] T020 [US1] Crear src/tomate/validation_report.py: construir el reporte con `AnnexDocument` (resumen, errores, advertencias, categorías por captura, muestras por tomate) y escribir `validacion.md`, `validacion.pdf` y `validacion.json` según contracts/cli.md (FR-009)
- [x] T021 [US1] Actualizar `tomate validate` en src/tomate/cli.py y `pipeline.prepare` en src/tomate/pipeline.py para usar validation_report.py; código de salida 1 si hay errores (contracts/cli.md)

**Checkpoint**: US1 completa: el dataset se puede validar y el reporte se lee sin herramientas técnicas

---

## Phase 4: User Story 2 - Informe EDA (anexos A y B) (Priority: P1)

**Goal**: con un comando se generan el anexo A (Los Betos) y el anexo B (datasets públicos), cada
uno en Markdown y PDF, con figuras y tablas numeradas listas para la tesis

**Independent Test**: `tomate eda --config configs/synthetic.yaml` genera ambos anexos con todas las
secciones de contracts/eda-outputs.md, y `pytest tests/eda` pasa

### Tests for User Story 2 ⚠️

- [ ] T022 [P] [US2] Test de Kaplan–Meier en tests/eda/test_survival.py: reproduce un ejemplo publicado de libro de texto (supervivencia e IC de Greenwood), maneja censuras y devuelve "no estimable" si no hay eventos (FR-014, caso borde)
- [ ] T023 [P] [US2] Test del anexo A en tests/eda/test_longitudinal.py, un caso por sección con su FR: A.1–A.2 conteos correctos (FR-010), A.3 desfase y exclusiones por motivo (FR-011), A.4 distribución y razón de desbalance (FR-012), A.5 κ igual al de sklearn (FR-013), A.6 transiciones de mejora sembradas detectadas (FR-014), A.7 a* mayor en no_apta que en optima en el sintético (FR-015), A.8 muestras por objetivo (FR-016), A.9 galería con las trayectorias pedidas (FR-017), A.10 alertas (FR-018); cada figura y tabla con número, título, nota y fuente (SC-003); dos generaciones dan `resumen.json` idénticos (FR-022, SC-005); no crea `splits.json` si no existe (FR-023)
- [ ] T024 [P] [US2] Test del anexo B en tests/eda/test_public.py: secciones B.1–B.6 con conteos por clase, resoluciones, calidad, color y galería correctos (FR-024); se genera sin dataset de Los Betos y B.7 lo declara (FR-025); detecta duplicados sembrados (FR-024); alerta `SIN_LICENCIA` si falta `source.json`; B.8 declara los análisis temporales no aplicables (FR-021)

### Implementation for User Story 2: base

- [ ] T025 [P] [US2] Implementar src/tomate/eda/survival.py: `kaplan_meier(durations, events)` con IC de Greenwood log-log y `median_survival`; duración = días hasta la primera captura "no apta" o hasta la última captura si es censurado (data-model.md, Tomate: estados de seguimiento)

### Implementation for User Story 2: anexo A (src/tomate/eda/longitudinal.py)

- [ ] T026 [US2] A.1–A.2 Volumen (FR-010): fecha de corte; tomates, capturas, imágenes y muestras; histograma de capturas por tomate y de días de seguimiento; tabla por lote y variedad
- [ ] T027 [US2] A.3 Calidad de captura (FR-011): histograma del desfase horario respecto de data-model.md Captura.desfase con la franja de ±2 h; tabla de exclusiones por motivo; mapa tomate × día de capturas presentes y faltantes; distribuciones de nitidez, brillo y exposición con atípicas por MAD (usa image_stats.py)
- [ ] T028 [US2] A.4 Etiquetas (FR-012): distribución total y por día de almacenamiento (barras apiladas) y por lote o variedad de data-model.md Captura.label; razón mayoritaria/minoritaria
- [ ] T029 [US2] A.5 Concordancia (FR-013): κ simple y ponderado cuadrático, acuerdo, matriz evaluador 1 × evaluador 2 (Imagen.etiqueta_ev1, Imagen.etiqueta_ev2 de data-model.md) e interpretación con la escala de Landis y Koch (1977)
- [ ] T030 [US2] A.6 Dinámica temporal (FR-014): matriz de transición día k → k+1, tabla de transiciones de mejora con tomate y día, curva de Kaplan–Meier con IC y mediana de días hasta "no apta" (usa survival.py)
- [ ] T031 [US2] A.7 Atributos visuales (FR-015): L*, a*, b* y a*/b* del fruto por día de almacenamiento (media ± IC) y por categoría (diagramas de caja); comparación vista A frente a B
- [ ] T032 [US2] A.8 Muestras para el modelo (FR-016, FR-023): objetivo t+24 por categoría, % de tomates censurados y, solo si existe `outputs/<run>/splits.json`, balance por conjunto con la advertencia de que el EDA no usa el desempeño en prueba
- [ ] T033 [US2] A.9 Galería (FR-017): `gallery_per_class` ejemplos por categoría y `gallery_trajectories` trayectorias completas (A y B por día con su etiqueta), elegidas con semilla fija y orden estable
- [ ] T034 [US2] A.10 Hallazgos y alertas (FR-018) con alerts.py y `build_losbetos_annex(cfg, letter)`, determinista (FR-022), que arma A.1–A.10 y escribe la carpeta `losbetos_<AAAAMMDD>/` de contracts/eda-outputs.md (anexo.md, anexo.pdf, figuras/, tablas/, resumen.json)

### Implementation for User Story 2: anexo B (src/tomate/eda/public.py)

- [ ] T035 [US2] B.1–B.3 (FR-024): tabla de fuentes con data-model.md DatasetPublico.source_json (alerta `SIN_LICENCIA` si falta); clases de DatasetPublico.imagenes, número de imágenes y desbalance; correspondencia con las 3 categorías según data-model.md DatasetPublico.class_map; distribución de resoluciones y proporciones
- [ ] T036 [US2] B.4–B.6 (FR-024): calidad de imagen y duplicados dHash (exactos y casi duplicados, con ejemplos); color del fruto por clase; galería por clase
- [ ] T037 [US2] B.7–B.8 y `build_public_annex(cfg, letter)` (FR-024, FR-022): comparación de color, fondo y encuadre con Los Betos si hay capturas (si no, se declara la omisión, FR-025); declaración de análisis no aplicables; hallazgos y alertas; escritura en `publicos_<AAAAMMDD>/`
- [ ] T038 [P] [US2] En src/tomate/pretrain_backbone.py hacer que `download_public` escriba `source.json` (URL, licencia leída de la ficha del dataset, cita, fecha de descarga) y crear la plantilla data/plantillas/source.json (contracts/input-data.md)

### Integration for User Story 2

- [ ] T039 [US2] Agregar `tomate eda --dataset losbetos|public|all --anexo-losbetos A --anexo-public B` en src/tomate/cli.py según contracts/cli.md (código 1 si Los Betos tiene errores de validación; el anexo B se genera igual)

**Checkpoint**: US1 + US2 completas: el docente puede recibir los dos anexos

---

## Phase 5: User Story 3 - Seguimiento de la grabación en curso (Priority: P2)

**Goal**: el anexo A se genera sobre un dataset parcial y muestra el avance frente a la meta y frente
al corte anterior

**Independent Test**: generar el anexo A con los primeros 5 días del dataset sintético; termina sin
error y A.1 muestra la fecha de corte, el avance y la comparación con el corte previo

### Tests for User Story 3 ⚠️

- [ ] T040 [P] [US3] Test en tests/eda/test_longitudinal.py: dataset parcial (primeros 5 días) genera el anexo sin error, los tomates abiertos cuentan como censurados y no como errores, y A.1 muestra el avance frente a `eda.target_tomatoes` y `eda.target_images` (SC-006)

### Implementation for User Story 3

- [ ] T041 [US3] En src/tomate/eda/longitudinal.py marcar los tomates sin fecha de uso ni de descarte y sin captura "no apta" como estado `abierto` (data-model.md, Tomate: estados de seguimiento) y tratarlos como censurados en A.6 y A.8
- [ ] T042 [US3] En src/tomate/eda/longitudinal.py agregar a A.1 la tabla de avance frente a la meta y, si existe un `resumen.json` de un corte anterior en `outputs/<run>/eda/`, la variación de tomates, capturas, muestras y alertas desde ese corte

**Checkpoint**: el informe sirve como seguimiento semanal de la grabación

---

## Phase 6: User Story 4 - Protocolo y plantillas para quien graba (Priority: P2)

**Goal**: la guía y las plantillas describen exactamente lo que exige la validación

**Independent Test**: las plantillas, completadas con 2 tomates × 4 días de imágenes sintéticas,
validan sin errores

### Tests for User Story 4 ⚠️

- [ ] T043 [P] [US4] Test en tests/test_validation.py: las plantillas de data/plantillas/ completadas con 2 tomates × 4 días de imágenes sintéticas validan con 0 errores (FR-008)

### Implementation for User Story 4

- [ ] T044 [US4] Completar data/plantillas/manifest.csv y data/plantillas/tomatoes.csv con 2 tomates × 4 días coherentes entre sí
- [ ] T045 [US4] Alinear docs/02_protocolo_de_datos.md con data-model.md (todos los campos de Tomate e Imagen y su severidad), la sección de EDA semanal (US3) y la plantilla source.json

**Checkpoint**: todas las historias de usuario funcionan por separado

---

## Phase 7: Polish & Cross-Cutting Concerns

- [ ] T046 [P] Crear docs/trazabilidad.md: FR-001…FR-025 y SC-001…SC-007 ↔ sección de la tesis ↔ módulo ↔ test (constitución, Restricciones)
- [ ] T047 [P] Generar requirements.lock con `uv pip compile pyproject.toml --extra segment --extra public --extra dev` (research R11)
- [ ] T048 [P] Agregar `.claude/settings.local.json` a .gitignore y documentar `tomate eda` en docs/04_ejecucion.md, README.md (tabla de módulos con fase CRISP-DM) y docs/00_metodologia_crisp_dm.md (fase 2)
- [ ] T049 Medir los tiempos de SC-002 con un dataset sintético de ≈ 1200 imágenes (`tomate synthetic --n-tomatoes 85 --seed 0`, anotar el número exacto) y anotarlos en specs/001-comprension-datos/quickstart.md
- [ ] T050 Ejecutar de punta a punta specs/001-comprension-datos/quickstart.md, revisar a ojo ambos PDF (tildes, símbolos, figuras legibles) y responder las 8 preguntas de SC-004 y las de SC-007 solo con los anexos
- [ ] T051 Ejecutar `pytest` completo y la prueba de extremo a extremo `tomate run --config configs/synthetic.yaml` (puerta de calidad de la constitución)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (fase 1)**: sin dependencias. T004 requiere el entorno instalado.
- **Foundational (fase 2)**: depende de la fase 1; BLOQUEA todas las historias.
- **US1 (fase 3)**: depende de la fase 2 (usa `AnnexDocument` en T020).
- **US2 (fase 4)**: depende de la fase 2; usa la lectura de capturas de US1 (T017–T019) para el anexo A. El anexo B (T035–T038) solo depende de la fase 2.
- **US3 (fase 5)**: depende de US2 (amplía longitudinal.py).
- **US4 (fase 6)**: depende de US1 (la validación ampliada); es independiente de US2 y US3.
- **Polish (fase 7)**: depende de todas las historias.

### User Story Dependencies

```
Fase 1 ─► Fase 2 ─┬─► US1 ─┬─► US2 (anexo A) ─► US3
                  │        └─► US4
                  └─► US2 (anexo B)
                                   todas ─► Fase 7
```

### Within Each User Story

- Tests primero, y deben fallar.
- base (survival) → secciones → constructor del anexo → CLI.
- Las secciones del anexo A (T026–T034) modifican el mismo archivo: van en secuencia.

### Parallel Opportunities

- Fase 1: T002 y T003 en paralelo.
- Fase 2: T005, T006 y T007 (tests) en paralelo; T010, T011 y T012 en paralelo tras T008.
- US1: T014, T015 y T016 en paralelo.
- US2: T022, T023 y T024 en paralelo; T025 y T038 en paralelo con las secciones; el anexo B (T035–T037) en paralelo con el anexo A (T026–T034), porque son archivos distintos.
- Fase 7: T046, T047 y T048 en paralelo.

---

## Parallel Example: User Story 2

```bash
# Tests de US2 a la vez:
Task: "Test de Kaplan–Meier en tests/eda/test_survival.py"
Task: "Test del anexo A en tests/eda/test_longitudinal.py"
Task: "Test del anexo B en tests/eda/test_public.py"

# Dos frentes independientes:
Frente A: T026 → T027 → … → T034   (src/tomate/eda/longitudinal.py)
Frente B: T035 → T036 → T037       (src/tomate/eda/public.py)
```

---

## Implementation Strategy

### MVP First (User Story 1)

1. Fases 1 y 2.
2. Fase 3 (US1): validación completa con reporte MD/PDF.
3. **Parar y validar**: `tomate validate` sobre el dataset sintético y sobre el dataset parcial real
   en cuanto el compañero entregue los primeros días.

### Incremental Delivery

1. MVP (US1): se puede validar lo que el compañero ya grabó.
2. + anexo B (no necesita los datos reales): primer entregable para el docente.
3. + anexo A (US2): EDA completo del dataset.
4. + US3: seguimiento semanal.
5. + US4 y fase 7: protocolo alineado, trazabilidad y bloqueo de versiones.

### Notes

- Los resultados sobre datos sintéticos nunca se presentan como resultados de la tesis
  (constitución VI).
- Marcar cada tarea con `[x]` al completarla.

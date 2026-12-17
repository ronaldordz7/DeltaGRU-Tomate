<!--
Sync Impact Report
- Version change: 1.0.1 → 1.1.0 (MINOR): el principio I amplía el origen admisible de un
  requisito (tesis, docente o asesor, autores, constitución), con fecha y registro en
  docs/05_observaciones_tesis.md cuando afecte a la tesis. Motivo: hallazgo D2 de /speckit-analyze
  en 001-comprension-datos (requisitos pedidos por el docente, como el EDA en anexos).
- Principios modificados: I. La tesis es la especificación fuente (redacción ampliada; el nombre
  no cambia)
- Plantillas: sin cambios.
- Historial: 1.0.0 → 1.0.1 (PATCH, git diferido); (plantilla sin completar) → 1.0.0
- Principios definidos (nuevos):
  I. La tesis es la especificación fuente
  II. El tomate es la unidad de análisis: cero fuga de información (NO NEGOCIABLE)
  III. Comparabilidad M0/M1: una sola variable independiente (NO NEGOCIABLE)
  IV. Conjunto de prueba sellado
  V. Reproducibilidad total
  VI. Verificación con harness antes que código
  VII. Integridad de los datos y reporte honesto
  VIII. Simplicidad proporcional a los datos
- Secciones agregadas: Restricciones técnicas y de documentación; Flujo de desarrollo y
  puertas de calidad; Gobierno
- Secciones eliminadas: ninguna
- Plantillas (.specify/templates/*): no requieren cambios; leen la constitución en tiempo de
  ejecución. La sección "Constitution Check" de plan-template.md debe evaluarse contra I–VIII.
- TODO diferidos: ninguno
-->

# Constitución de tomate-temporal

Proyecto de tesis: *Modelo temporal basado en cambios visuales longitudinales para predecir la
calidad externa del tomate en el restaurante Los Betos, 2026* (UPAO).

## Core Principles

### I. La tesis es la especificación fuente

- Todo requisito funcional de una especificación DEBE citar su origen, en este orden de preferencia:
  1. la sección, tabla o ecuación de la tesis (p. ej. "Tabla 9", "ec. 2", "4.1 (a)");
  2. un pedido del docente o asesor, con fecha (p. ej. "Docente, 2026-12-13");
  3. una decisión de los autores, con fecha (p. ej. "Autores, 2026-12-13");
  4. un principio de esta constitución (p. ej. "Constitución VII").
  Si un requisito tiene origen 2 o 3 y afecta a lo que la tesis describe, DEBE registrarse en
  `docs/05_observaciones_tesis.md` para incorporarlo al documento.
- Los valores de arquitectura y entrenamiento de la Tabla 9 (EfficientNet-B0, fusión 2560→128,
  GRU 1×64, dropout 0,3, CE ponderada + λ·L1 con λ = 1, Adam 1e-4/1e-3, lote 16, ≤ 50 épocas,
  ≥ 5 semillas) DEBEN residir en `configs/default.yaml` y NO DEBEN cambiarse sin una enmienda
  registrada en la especificación correspondiente y el cambio equivalente en el documento de tesis.
- Cualquier agregado que la tesis no describa (p. ej. segmentación con SAM 3, preentrenamiento
  intermedio en tomates) DEBE documentarse en `docs/05_observaciones_tesis.md` como cambio
  pendiente de incorporar a la tesis.

Razón: el jurado evalúa la tesis; el código debe ser su implementación verificable, no una
versión paralela.

### II. El tomate es la unidad de análisis: cero fuga de información (NO NEGOCIABLE)

- La partición entrenamiento/validación/prueba DEBE hacerse por `tomate_id`; ningún tomate
  puede aparecer en más de un conjunto. La partición DEBE guardarse en `splits.json` y
  reutilizarse en todo el experimento.
- Todo estadístico derivado de los datos (pesos de clase, mediana de días para tomates censurados,
  vida útil de respaldo en FEFO, ajuste del backbone, selección de hiperparámetros) DEBE
  calcularse solo con tomates de entrenamiento, o de validación cuando se seleccionan modelos.
- El aumento de datos DEBE aplicarse solo en entrenamiento y con los mismos parámetros para todas
  las imágenes de una secuencia.
- Debe existir un test automático que falle si dos conjuntos comparten un tomate.

Razón: las capturas de un mismo tomate son dependientes (supuesto 4.1 a); mezclarlas infla las
métricas e invalida el contraste de la hipótesis.

### III. Comparabilidad M0/M1: una sola variable independiente (NO NEGOCIABLE)

- M0 y M1 DEBEN diferir únicamente en el vector de entrada de la GRU: `z_t` (128) frente a
  `[z_t ; Δz_t ; Δz_t⁽⁰⁾]` (384).
- Ambos DEBEN usar el mismo backbone ajustado, las mismas características, la misma partición,
  las mismas semillas, los mismos hiperparámetros y el mismo presupuesto de búsqueda.
- Debe existir un test automático que verifique que la única diferencia de parámetros entre M0 y
  M1 es la matriz de entrada de la GRU.

Razón: es el diseño experimental de la tesis (Tablas 1 y 5); cualquier otra diferencia confunde
el efecto de representar el cambio visual.

### IV. Conjunto de prueba sellado

- Las decisiones de diseño, hiperparámetros y detención temprana DEBEN tomarse solo con
  validación.
- El conjunto de prueba DEBE evaluarse una sola vez por configuración final. Si se reevalúa tras
  un cambio, el reporte DEBE declararlo.
- DEBEN reportarse todas las semillas (media ± desviación estándar) y la matriz de confusión
  completa; no se permite elegir la mejor semilla.

Razón: la sección 5.7 exige que los datos de prueba "se usaron una sola vez".

### V. Reproducibilidad total

- `configs/*.yaml` es la única fuente de hiperparámetros; cada ejecución DEBE guardar
  `config_usada.yaml`, `splits.json` y sus semillas en `outputs/<run_name>/`.
- Cada experimento o ablación DEBE tener su propio `run_name`; no se sobrescriben resultados.
- Las versiones de dependencias DEBEN fijarse en `pyproject.toml` o en un archivo de bloqueo.
- Las fotos, los pesos y los resultados NO DEBEN versionarse en git; su procedencia (fecha,
  fuente, licencia) DEBE documentarse en `data/README.md` y `weights/README.md`.

Razón: cada cifra del capítulo 6 debe poder regenerarse con un comando.

### VI. Verificación con harness antes que código

- Cada requisito (FR-xxx) de una especificación DEBE tener al menos un criterio de aceptación
  verificable y, siempre que sea automatizable, un test en `tests/` que lo cite por su ID.
- Antes de integrar cambios DEBEN pasar `pytest` y la ejecución de extremo a extremo con datos
  sintéticos (`tomate run --config configs/synthetic.yaml`).
- Los resultados obtenidos con datos sintéticos NUNCA DEBEN presentarse como resultados de la tesis.

Razón: el dataset real llega tarde; el harness permite tener todo verificado antes de esa fecha.

### VII. Integridad de los datos y reporte honesto

- Las fotos originales en `data/raw/` son inmutables; todo procesamiento escribe en otras carpetas.
- `tomate validate` DEBE bloquear el entrenamiento ante errores del protocolo (vista faltante en
  la captura de ingreso, etiqueta inválida, columnas faltantes).
- Las etiquetas DEBEN registrar a los dos evaluadores y reportar el κ de Cohen.
- H1 solo se acepta si el límite inferior del IC 95 % de ΔF1-macro es mayor que 0. Un resultado
  nulo o negativo DEBE reportarse tal cual.
- No se almacenan datos personales del personal del restaurante.

Razón: credibilidad científica y cumplimiento ético del estudio.

### VIII. Simplicidad proporcional a los datos

- La unidad efectiva es el número de tomates (decenas), no de imágenes; toda capa, modelo o
  dependencia nueva DEBE justificarse en el `plan.md` de su especificación (sección Complexity
  Tracking).
- Se prefieren modelos preentrenados y componentes congelados antes que entrenar desde cero.

Razón: con pocos tomates, la complejidad añadida tiende al sobreajuste y es difícil de defender.

## Restricciones técnicas y de documentación

- Lenguaje y entorno: Python ≥ 3.10, PyTorch + timm; segmentación con Ultralytics (SAM 3 o YOLO);
  GPU de referencia NVIDIA RTX 5060 Laptop de 8 GB (CUDA 12.8) en WSL Ubuntu 24.04.
- Interfaz: toda etapa DEBE poder ejecutarse con el CLI `tomate` y dejar sus salidas en
  `outputs/<run_name>/`.
- Idioma: identificadores de código en inglés; comentarios, docstrings, documentación,
  especificaciones y reportes en español con ortografía completa.
- Metodología: CRISP-DM. Cada especificación DEBE declarar su fase CRISP-DM y el objetivo
  específico (OE1–OE5) que atiende (`docs/00_metodologia_crisp_dm.md`).
- Trazabilidad: `docs/trazabilidad.md` DEBE relacionar cada requisito con su sección de la tesis,
  su módulo y su test.

## Flujo de desarrollo y puertas de calidad

- Cada funcionalidad sigue el flujo de Spec Kit: `/speckit-specify` → `/speckit-clarify` →
  `/speckit-plan` → `/speckit-tasks` → `/speckit-analyze` → `/speckit-implement`. En código ya
  existente se usa `/speckit-converge` para alinear especificación y código.
- Cada funcionalidad vive en `specs/NNN-nombre/`, numerada en el orden de las fases de CRISP-DM.
- Control de versiones diferido: hasta el inicio del entrenamiento con el dataset real, el
  proyecto NO usa git (la extensión git de Spec Kit está desactivada). Al adoptarlo
  (`specify extension enable git`), cada funcionalidad tendrá su rama `NNN-nombre`.
- Puertas para dar por terminada una funcionalidad: (1) `pytest` en verde, (2) ejecución sintética
  de extremo a extremo sin errores, (3) `/speckit-analyze` sin hallazgos críticos,
  (4) trazabilidad actualizada, (5) revisión del otro autor.
- Los commits y pushes los decide un autor; no se hacen de forma automática.

## Governance

- Esta constitución prevalece sobre cualquier especificación, plan o práctica del repositorio.
  Un plan que la viole DEBE registrarlo y justificarlo en Complexity Tracking o modificarse.
- Enmiendas: las propone cualquier autor mediante un cambio a este archivo con su Sync Impact
  Report; requieren la aprobación de ambos autores y, si afectan el diseño experimental
  (principios II, III o IV), la conformidad del asesor y el cambio equivalente en la tesis.
- Versionado semántico: MAJOR si se elimina o redefine un principio, MINOR si se agrega un
  principio o sección, PATCH para aclaraciones de redacción.
- Revisión de cumplimiento: `/speckit-analyze` y cada revisión de rama verifican los principios
  I–VIII.

**Version**: 1.1.0 | **Ratified**: 2026-12-13 | **Last Amended**: 2026-12-14

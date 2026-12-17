# Feature Specification: Comprensión de los datos: protocolo, validación y análisis exploratorio (EDA)

**Feature Branch**: `001-comprension-datos` (carpeta; git diferido según la constitución v1.0.1)

**Created**: 2026-12-13

**Status**: Draft

**Input**: User description: "Fase 2 de CRISP-DM (Comprensión de los datos, OE2): protocolo de entrega del dataset longitudinal, validación antes de entrenar y análisis exploratorio de datos (EDA) que pide el docente."

**Fase CRISP-DM**: 2 · Comprensión de los datos | **Objetivo específico**: OE2 | **Tesis**: 2.5, 4.1 (a)–(c), 5.6, 5.7, Tabla 8

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Validar el dataset entregado antes de usarlo (Priority: P1)

Quien graba entrega las fotos de las cámaras A y B con las dos tablas de registro (una por imagen y
otra por tomate). Un autor ejecuta la validación y recibe un reporte que dice si el dataset cumple
el protocolo: qué errores impiden entrenar, qué capturas se descartan y por qué, y cuántas muestras
útiles quedan para el modelo.

**Why this priority**: sin un dataset válido no existe ninguna fase posterior. Un error de
protocolo detectado tarde (días saltados, vistas faltantes, etiquetas mal escritas) obliga a volver
a grabar.

**Independent Test**: entregar un dataset sintético con errores sembrados (una vista faltante, una
foto fuera de horario, una etiqueta inválida, un día saltado, un tomate sin captura de ingreso) y
comprobar que el reporte los lista todos y clasifica cada uno como error o advertencia.

**Acceptance Scenarios**:

1. **Given** un dataset que cumple el protocolo, **When** se valida, **Then** el reporte indica
   cero errores, el número de tomates, capturas e imágenes, y el número de muestras utilizables.
2. **Given** una foto tomada 3 h después de la hora esperada, **When** se valida, **Then** esa
   imagen se excluye con una advertencia que indica el tomate, el archivo y el desfase.
3. **Given** una etiqueta escrita fuera de las tres categorías, **When** se valida, **Then** el
   reporte muestra un error que bloquea el entrenamiento e indica la fila exacta.
4. **Given** un tomate al que le falta un día, **When** se valida, **Then** el reporte advierte qué
   días faltan y cuántas muestras se pierden por ello.

---

### User Story 2 - Informe EDA para el docente y para la tesis (Priority: P1)

El docente pide un análisis exploratorio del dataset. Un autor genera, con una sola acción, un
informe que describe el dataset con tablas y figuras numeradas, con leyendas en español, listas
para insertar en la tesis. El informe responde a: cuánto dato hay, qué calidad tiene la captura,
cómo se distribuyen y cuán confiables son las etiquetas, cómo evoluciona el tomate en el tiempo y
cuántas muestras quedan para entrenar y evaluar.

**Why this priority**: es un entregable pedido explícitamente por el docente y es la evidencia de
la fase 2 de CRISP-DM (Tabla 8: cantidad de imágenes por tomate, continuidad temporal, balance de
categorías y concordancia entre evaluadores).

**Independent Test**: generar el informe sobre el dataset sintético y comprobar que contiene todas
las secciones obligatorias (FR-010 a FR-019), que cada figura y tabla está numerada y tiene leyenda,
y que una persona sin acceso al código puede responder las 8 preguntas de SC-004 solo con el informe.

**Acceptance Scenarios**:

1. **Given** un dataset validado, **When** se genera el informe EDA, **Then** el informe contiene
   las secciones de volumen, calidad de captura, etiquetas, dinámica temporal, atributos visuales,
   muestras para el modelo, galería y hallazgos.
2. **Given** que existen tomates usados antes de deteriorarse, **When** se genera el informe,
   **Then** el análisis del tiempo hasta "no apta" los trata como observaciones censuradas y no
   como deterioros observados.
3. **Given** el mismo dataset, **When** se genera el informe dos veces, **Then** todas las cifras
   coinciden.
4. **Given** una clase con menos del 10 % de las capturas o un κ menor que 0,61, **When** se genera
   el informe, **Then** el apartado de hallazgos muestra una alerta con la recomendación
   correspondiente.
5. **Given** los datasets públicos de tomate descargados, **When** se genera su informe, **Then**
   se obtiene un anexo separado, en Markdown y en PDF, con las secciones de FR-024, aunque el
   dataset de Los Betos todavía no exista.

---

### User Story 3 - Seguimiento de la grabación en curso (Priority: P2)

Mientras el compañero sigue grabando, un autor genera cada semana el mismo informe sobre el dataset
parcial para corregir el protocolo a tiempo: si hay días saltados, si algún tomate no llega a
"no apta", si la clase minoritaria es muy pequeña o si al ritmo actual no se alcanzará el número
de tomates necesario.

**Why this priority**: el dataset todavía se está grabando; detectar a tiempo un problema de
protocolo cuesta horas, detectarlo al final cuesta semanas.

**Independent Test**: generar el informe sobre una fracción del dataset sintético (por ejemplo, los
primeros 5 días) y comprobar que se genera sin error y que muestra el avance frente a la meta.

**Acceptance Scenarios**:

1. **Given** un dataset incompleto, **When** se genera el informe, **Then** se genera sin error,
   indica la fecha de corte y compara tomates y muestras actuales con la meta.
2. **Given** tomates con seguimiento todavía abierto, **When** se genera el informe, **Then** se
   cuentan como censurados y no como errores.

---

### User Story 4 - Protocolo y plantillas para quien graba (Priority: P2)

Quien graba dispone de una guía breve con las reglas de captura, el formato de nombres, las tablas
de registro con ejemplos y la guía operativa de etiquetado, para entregar el dataset en el formato
que la validación espera.

**Why this priority**: evita errores en el origen; ya existe una primera versión y debe quedar
alineada con esta especificación.

**Independent Test**: una persona que no participó en el desarrollo llena las plantillas para 2
tomates × 4 días siguiendo solo la guía, y la validación termina sin errores.

**Acceptance Scenarios**:

1. **Given** la guía y las plantillas, **When** se registran 2 tomates siguiendo la guía, **Then**
   la validación termina sin errores.

---

### Edge Cases

- Una captura tiene la vista A pero no la B (o al revés): se excluye la captura completa con una
  advertencia.
- Dos fotos del mismo tomate, vista y día: se usa una y se advierte el duplicado.
- La captura de ingreso (día 0) falta o es inválida: error bloqueante para ese tomate, porque sin
  ella no existe el cambio desde el ingreso.
- Los evaluadores discrepan y no hay etiqueta de consenso: se usa la categoría más deteriorada y se
  advierte.
- Las vistas A y B de una misma captura tienen etiquetas distintas: se usa la más deteriorada y se
  advierte.
- Una etiqueta "mejora" de un día a otro (p. ej. de "no apta" a "óptima"): se señala como posible
  error de etiquetado en el EDA, sin corregirla de forma automática.
- La foto no existe en disco o no se puede abrir: error con la ruta exacta.
- Un tomate tiene menos de 4 capturas consecutivas: es válido, pero aporta 0 muestras, y el informe
  lo dice.
- Ningún tomate llegó todavía a "no apta": el análisis de tiempo hasta deterioro indica que no es
  estimable, en vez de fallar.
- Dataset vacío o tablas con columnas faltantes: error claro que nombra las columnas faltantes.

## Requirements *(mandatory)*

### Functional Requirements

**Entrega y validación (User Stories 1 y 4)**

- **FR-001**: El sistema DEBE aceptar el dataset como un conjunto de imágenes más dos tablas: una
  fila por imagen (tomate, fecha y hora, vista, archivo, etiqueta del evaluador 1, etiqueta del
  evaluador 2, etiqueta final) y una fila por tomate (lote, variedad, ingreso, fecha de uso,
  fecha de descarte). *(5.7)*
- **FR-002**: El sistema DEBE agrupar las imágenes en capturas numeradas desde la primera foto del
  tomate (día 0), que DEBE ser del mismo día calendario que su ingreso registrado, y excluir las
  imágenes que se desvíen más de ±2 h de la hora esperada. *(4.1 b; 3.3, ec. 3: z₀)*
- **FR-003**: El sistema DEBE considerar válida una captura solo si tiene las vistas A y B.
  *(Tabla 9, entrada)*
- **FR-004**: El sistema DEBE separar los hallazgos en errores (bloquean el entrenamiento:
  columnas faltantes, etiquetas inválidas, vistas inválidas, archivos inexistentes, tomate sin
  captura de ingreso o cuya primera foto no es del día de ingreso) y advertencias (se excluyen
  datos y se continúa), indicando para cada uno el tomate, el archivo o la fila.
  *(5.7; Constitución VII)*
- **FR-005**: El sistema DEBE determinar la etiqueta de cada captura con este orden: etiqueta
  final; si falta, consenso de los evaluadores; si discrepan, la categoría más deteriorada,
  con una advertencia. *(2.5: dos evaluadores; Autores, 2026-12-13: criterio conservador)*
- **FR-006**: El sistema DEBE calcular cuántas muestras útiles aporta cada tomate (secuencias de 3
  capturas consecutivas con la captura siguiente disponible) y cuántas se pierden por días
  faltantes. *(4.1 b, 6.1)*
- **FR-007**: El sistema NO DEBE modificar las imágenes ni las tablas originales. *(Constitución VII)*
- **FR-008**: La guía para quien graba y sus plantillas DEBEN describir exactamente el formato que
  exige FR-001 a FR-005, con ejemplos que pasen la validación sin errores. *(5.7; 5.6.1 pendiente)*
- **FR-009**: El reporte de validación DEBE poder leerse sin herramientas técnicas (documento con
  resumen, errores, advertencias y distribución de categorías). *(Tabla 8; Autores, 2026-12-13)*

**Análisis exploratorio (User Stories 2 y 3)**

- **FR-010 · Volumen**: El informe DEBE mostrar el número de tomates, capturas, imágenes y muestras;
  la distribución de capturas por tomate y de días de seguimiento; y el desglose por lote y
  variedad. *(Tabla 8)*
- **FR-011 · Calidad de captura**: El informe DEBE mostrar la distribución del desfase horario
  respecto de la hora esperada con la banda de ±2 h, las capturas excluidas por motivo, los días
  faltantes por tomate y medidas de calidad de imagen (nitidez, brillo y exposición), señalando
  las imágenes atípicas. *(Tabla 8: continuidad temporal; 4.1: condiciones controladas)*
- **FR-012 · Etiquetas**: El informe DEBE mostrar la distribución de las tres categorías en
  total, por día de almacenamiento y por lote y variedad, y la razón entre la clase mayoritaria y
  la minoritaria. *(2.5, 4.1 c)*
- **FR-013 · Concordancia**: El informe DEBE mostrar el κ de Cohen simple y el ponderado (escala
  ordinal), el porcentaje de acuerdo, la matriz de confusión entre evaluadores y su interpretación
  según una escala de referencia citada. *(2.5)*
- **FR-014 · Dinámica temporal**: El informe DEBE mostrar la matriz de transición entre categorías
  de un día al siguiente, señalar las transiciones de mejora como posibles errores de etiquetado,
  y estimar el tiempo hasta "no apta" con un método que trate a los tomates no deteriorados como
  observaciones censuradas (curva de permanencia y mediana de días). *(3.3, 4.1 f)*
- **FR-015 · Atributos visuales**: El informe DEBE mostrar cómo cambian los descriptores de color
  del fruto (excluyendo el fondo) a lo largo de los días y entre categorías, y comparar las vistas
  A y B, para respaldar que la calidad externa es visible en las imágenes. *(3.3, calidad externa)*
- **FR-016 · Muestras para el modelo**: El informe DEBE mostrar el número de muestras por
  categoría objetivo (t+24), el porcentaje de tomates censurados y, cuando exista la partición por
  tomate, el balance de categorías en entrenamiento, validación y prueba. *(4.1 a, 5.7)*
- **FR-017 · Galería**: El informe DEBE incluir ejemplos de imágenes por categoría y al menos 3
  trayectorias completas de tomates (vistas A y B por día) con su etiqueta. *(Docente, 2026-12-13: EDA)*
- **FR-018 · Hallazgos y alertas**: El informe DEBE terminar con hallazgos y alertas automáticas,
  como mínimo: clase con menos del 10 % de las capturas, κ < 0,61, más del 20 % de capturas
  excluidas, tomates con 0 muestras útiles, transiciones de mejora y avance frente a la meta de
  tomates. *(Tabla 8; Tabla 4: meta; Docente, 2026-12-13)*
- **FR-019 · Presentación para la tesis**: Cada figura y tabla DEBE estar numerada, tener título y
  leyenda en español con la fuente ("Elaboración propia") y exportarse con calidad de impresión,
  para insertarla en la tesis sin editarla. *(Docente, 2026-12-13: EDA en anexos)*
- **FR-020 · Formato del entregable**: El EDA DEBE entregarse como documentos de anexo de la tesis,
  cada uno en Markdown (editable) y en PDF (listo para imprimir), con el mismo contenido. Se genera
  un documento por dataset; su unión en los anexos finales se hace después, fuera de esta
  funcionalidad. Las figuras y tablas DEBEN numerarse por anexo (p. ej. "Figura A1",
  "Tabla B2") para que la unión no obligue a renumerar. *(Docente y Autores, 2026-12-13)*
- **FR-021 · Alcance**: El EDA DEBE cubrir dos datasets: (a) el dataset longitudinal de Los Betos
  con todo lo de FR-010 a FR-019, y (b) los datasets públicos de tomate usados en el
  preentrenamiento, con los análisis de FR-024. Los análisis que requieren seguimiento en el tiempo
  (FR-014, la parte temporal de FR-011 y FR-016) no aplican a los públicos, y el documento lo
  declara. *(Autores, 2026-12-13)*
- **FR-024 · EDA de los datasets públicos**: Para cada dataset público, el informe DEBE mostrar:
  fuente, licencia y fecha de descarga; número de imágenes por clase y desbalance; distribución de
  resoluciones y proporciones; medidas de calidad de imagen (nitidez, brillo, exposición);
  posibles duplicados; descriptores de color del fruto por clase; galería por clase; y una
  comparación con Los Betos (color, fondo, encuadre y correspondencia entre sus clases y las tres
  categorías del estudio) que justifique su uso para el preentrenamiento. *(3.3, aprendizaje por
  transferencia; docs/01)*
- **FR-025 · Sin dataset real todavía**: El informe de los datasets públicos DEBE poder generarse
  sin el dataset de Los Betos; en ese caso la comparación con Los Betos se omite y el documento lo
  indica. *(Autores, 2026-12-13: el dataset real aún se graba)*
- **FR-022 · Reproducibilidad**: El informe DEBE generarse con una sola acción, sobre datasets
  completos o parciales, indicar la fecha de corte de los datos y producir cifras idénticas en cada
  regeneración. *(Constitución V)*
- **FR-023 · No contaminar el experimento**: El EDA describe todo el dataset, pero ningún umbral ni
  parámetro del modelo DEBE fijarse a partir de cifras del conjunto de prueba. Los análisis por
  conjunto (FR-016) solo verifican el balance. *(Constitución II y IV)*

### Key Entities *(include if feature involves data)*

- **Tomate**: unidad de análisis independiente. Identificador, lote, variedad, ingreso, fecha de
  uso o de descarte. Tiene una secuencia de capturas.
- **Imagen**: una foto de un tomate, desde una vista (A o B), en una fecha y hora, con las
  etiquetas de dos evaluadores y una final.
- **Captura**: el par de imágenes A y B de un tomate en un día de almacenamiento (k = 0, 1, 2…),
  con una categoría de calidad externa.
- **Categoría de calidad externa**: escala ordinal de tres niveles: óptima < uso prioritario <
  no apta.
- **Muestra**: tres capturas consecutivas (t−48, t−24, t) más la de ingreso, con la categoría en
  t+24 como objetivo y los días restantes de aptitud.
- **Reporte de validación**: resumen, errores, advertencias y distribución de categorías.
- **Informe EDA**: secciones FR-010 a FR-019, con figuras y tablas numeradas, hallazgos y alertas.
- **Alerta**: condición detectada, umbral, valor observado y recomendación.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Sobre un dataset con errores sembrados, la validación detecta el 100 % de ellos y
  clasifica cada uno correctamente como error o advertencia.
- **SC-002**: Para un dataset del tamaño previsto (1200 imágenes), la validación termina en menos
  de 2 minutos y el informe EDA completo en menos de 10 minutos.
- **SC-003**: El 100 % de las figuras y tablas del informe tienen número de anexo, título, leyenda
  en español y fuente, y se pueden insertar en la tesis sin editarlas; las versiones Markdown y PDF
  de cada anexo tienen el mismo contenido.
- **SC-007**: El anexo de los datasets públicos permite responder solo leyéndolo: cuántas imágenes y
  clases tiene cada dataset, cuál es su licencia, y en qué se parecen y se diferencian de las fotos
  de Los Betos.
- **SC-004**: Una persona que solo lee el informe responde correctamente estas 8 preguntas:
  (1) cuántos tomates y capturas hay, (2) cuántas muestras quedan para el modelo, (3) qué
  categoría es la minoritaria y en qué proporción, (4) cuánto concuerdan los evaluadores,
  (5) cuántos días tarda en mediana un tomate en llegar a "no apta", (6) qué porcentaje de capturas
  se excluyó y por qué, (7) si el color del fruto cambia entre categorías, (8) qué riesgos tiene el
  dataset para el modelo.
- **SC-005**: Al regenerar el informe con los mismos datos, el 100 % de las cifras coincide.
- **SC-006**: Sobre un dataset parcial, el informe se genera sin errores e indica el avance frente
  a la meta de tomates y de muestras.

## Assumptions

- Las fotos se toman con fondo, distancia e iluminación controlados (supuesto 4.1); por eso los
  descriptores de color del fruto se calculan separando el fruto del fondo con un método simple.
- La meta de referencia es la de la Tabla 4: 1200 imágenes, unas 600 capturas, que son
  aproximadamente 85 tomates con unos 7 días de seguimiento. La meta se puede configurar.
- Umbrales de alerta por defecto: clase minoritaria < 10 %; κ < 0,61 (por debajo de "sustancial"
  en la escala de Landis y Koch, 1977); capturas excluidas > 20 %. Todos se pueden configurar.
- El tiempo hasta "no apta" se mide en días de almacenamiento desde el ingreso; los tomates usados
  antes de deteriorarse y los que siguen en seguimiento son censurados.
- El EDA es descriptivo y se calcula sobre todo el dataset; no reemplaza la partición por tomate
  ni la evaluación del modelo.
- La guía del protocolo existente (`docs/02_protocolo_de_datos.md`) y sus plantillas son el punto
  de partida de User Story 4.
- Fuera de alcance: la segmentación de alta calidad para el modelo (especificación 002), el
  entrenamiento y la evaluación del modelo (003 y 004), y la unión final de los anexos en el
  documento de tesis (la hacen los autores).
- Decisiones del usuario (2026-12-13): el EDA va en los anexos de la tesis; por ahora un documento
  Markdown y uno PDF por dataset, que luego se unen; cubre Los Betos y los datasets públicos.

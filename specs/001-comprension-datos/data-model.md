# Data Model: Comprensión de los datos (001)

## Entidades

### Tomate (`tomatoes.csv`, una fila por tomate)

| Campo | Tipo | Regla |
|---|---|---|
| `tomate_id` | texto | único; obligatorio; coincide con el de `manifest.csv` |
| `lote` | texto | opcional |
| `variedad` | texto | opcional |
| `fecha_ingreso` | fecha-hora | obligatorio |
| `fecha_uso` | fecha | vacío o ≥ ingreso; excluyente con `fecha_descarte` |
| `fecha_descarte` | fecha | vacío o ≥ ingreso |

**Estados de seguimiento** (derivados):

```
en_seguimiento ──(captura "no apta")──► deteriorado (evento observado)
      │
      ├──(fecha_uso, sin "no apta" previa)──► usado (censurado)
      └──(fin del dataset sin evento)───────► abierto (censurado)
```

### Imagen (`manifest.csv`, una fila por imagen)

| Campo | Tipo | Regla | Severidad si falla |
|---|---|---|---|
| `tomate_id` | texto | existe en `tomatoes.csv` | advertencia |
| `fecha_hora` | fecha-hora | interpretable | error |
| `vista` | `A`/`B` | uno de los dos | error |
| `archivo` | ruta relativa | existe en `data/raw/` y se puede abrir | error |
| `etiqueta_ev1`, `etiqueta_ev2` | categoría | vacía o válida | error si inválida |
| `etiqueta` | categoría | vacía o válida | error si inválida |

Categorías válidas (ordinal): `optima` (0) < `uso_prioritario` (1) < `no_apta` (2), normalizadas
a minúsculas y con `_` en lugar de espacios.

### Captura (derivada)

`(tomate_id, k)`, con k = round(h / 24) y h = horas desde la primera foto del tomate.
La primera foto DEBE ser del mismo día calendario que `Tomate.fecha_ingreso`; si no lo es, falta
la captura de ingreso (z₀) y es un **error** del tomate (FR-002, FR-004).

| Campo | Regla |
|---|---|
| `k` | entero ≥ 0; k = 0 es el ingreso (z₀) y su fecha coincide con el día de `Tomate.fecha_ingreso` |
| desfase | \|h − 24k\| ≤ 2 h; si no, la imagen se excluye (advertencia) |
| vistas | A y B presentes; si no, la captura se excluye (advertencia) |
| `label` | final → consenso → más deteriorada (advertencia si se usa esta regla); si las vistas difieren, la más deteriorada |
| `days_remaining`, `censored` | ver `windows.add_days_remaining` |

Errores por tomate: no hay captura válida con k = 0, o la primera foto no es del día de ingreso.

### Muestra (derivada)

Capturas k−2, k−1, k consecutivas más k + 1 (objetivo) y k = 0. Un tomate con *n* capturas
consecutivas desde k = 0 aporta *n − 3* muestras.

| Campo (por tomate) | Regla |
|---|---|
| `muestras_utiles` | número de ventanas válidas (secuencia completa y objetivo disponible) |
| `muestras_perdidas` | muestras que aportaría sin huecos entre su primera y su última captura − `muestras_utiles` |

### DatasetPublico (carpeta `data/public/<dataset>/`)

| Campo | Regla |
|---|---|
| `imagenes` | `<dataset>/[train|val|test/]<clase>/*.jpg|png`; la clase es la carpeta padre sin el nombre de partición |
| `source_json` | `source.json` con `nombre`, `url`, `licencia`, `cita`, `fecha_descarga`; si falta o no tiene `licencia`, alerta `SIN_LICENCIA` |
| `class_map` | `eda.public_class_map` en la configuración: clase pública → `optima` / `uso_prioritario` / `no_apta` / `sin_equivalente` (por defecto) |

### Alerta

| Campo | Ejemplo |
|---|---|
| `codigo` | `CLASE_MINORITARIA` |
| `nivel` | `alta` / `media` / `info` |
| `mensaje` | "La clase no_apta tiene el 6,2 % de las capturas (umbral 10 %)." |
| `valor`, `umbral` | 0.062, 0.10 |
| `recomendacion` | "Seguir más tomates hasta que lleguen a no_apta." |

Reglas mínimas (FR-018): `CLASE_MINORITARIA`, `KAPPA_BAJO`, `EXCLUSION_ALTA`,
`TOMATE_SIN_MUESTRAS`, `TRANSICION_MEJORA`, `META_TOMATES`, `SIN_LICENCIA` (anexo B),
`DUPLICADOS` (anexo B).

### Documento de anexo

Secuencia ordenada de bloques: `Heading(nivel, texto)`, `Paragraph(texto)`,
`Table(id, título, DataFrame, nota)`, `Figure(id, título, ruta_png, leyenda)`,
`AlertList(alertas)`. Los `id` se asignan al agregarse: `{letra}{n}`, con contadores separados
para figuras y tablas. Fuente de figuras y tablas: "Elaboración propia" (o la del dataset
público, si se reproduce una imagen suya).

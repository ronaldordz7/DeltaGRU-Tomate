# 02 · Protocolo de datos (para quien graba el dataset)

El código espera los datos en este formato. Si se respeta, después solo hay que copiar la carpeta y ejecutar `tomate validate`.

## 1. Reglas de captura

| Regla | Por qué |
|---|---|
| **Cada tomate tiene un ID único** (`T001`, `T002`…) que no cambia nunca | Es la unidad de análisis y la base de la partición por tomate |
| **Foto con cámara A y cámara B en cada captura** | Si falta una vista, la captura se descarta |
| **Una captura cada 24 h, a la misma hora (±2 h)** | Fuera de ±2 h la foto se excluye (supuesto b, sección 4.1) |
| **No saltar días** | Cada muestra necesita **4 capturas seguidas** (t−48, t−24, t y la etiqueta en t+24). Un día faltante elimina hasta 4 muestras |
| La primera foto es el **día de ingreso** (k = 0) | Es z₀, la referencia del cambio desde el ingreso |
| Mismo fondo, distancia e iluminación siempre | Δz debe medir cambios del tomate, no del montaje |
| Seguir cada tomate **hasta que sea `no_apta`** siempre que se pueda | Así los días restantes son observados y no estimados |
| Un tomate por foto, centrado | El recorte automático elige el tomate más grande y centrado |

**Cantidad mínima útil:** con 1200 imágenes (600 capturas) y ~7 días por tomate salen ~85 tomates y ~340 muestras. Cuantos **más tomates** distintos, mejor: las métricas dependen del número de tomates de prueba, no del número de fotos.

## 2. Carpetas y nombres de archivo

```
data/
├── raw/
│   ├── T001/
│   │   ├── T001_A_20260814-0905.jpg
│   │   ├── T001_B_20260814-0906.jpg
│   │   ├── T001_A_20260815-0858.jpg
│   │   └── ...
│   └── T002/ ...
├── manifest.csv
└── tomatoes.csv
```

Nombre: `<tomate_id>_<vista>_<AAAAMMDD>-<HHMM>.jpg`. El código usa la columna `archivo` del CSV, no el nombre, pero este formato evita errores al llenar el CSV.

## 3. `manifest.csv`: una fila por IMAGEN

Plantilla: [data/plantillas/manifest.csv](../data/plantillas/manifest.csv)

| Columna | Ejemplo | Descripción |
|---|---|---|
| `tomate_id` | `T001` | ID del tomate |
| `fecha_hora` | `2026-08-14 09:05` | Fecha y hora de la foto (`AAAA-MM-DD HH:MM`) |
| `vista` | `A` | `A` o `B` |
| `archivo` | `T001/T001_A_20260814-0905.jpg` | Ruta relativa a `data/raw/` |
| `etiqueta_ev1` | `optima` | Categoría según el evaluador 1 |
| `etiqueta_ev2` | `optima` | Categoría según el evaluador 2 (para el κ de Cohen) |
| `etiqueta` | `optima` | Categoría final por consenso. Si se deja vacía y los evaluadores discrepan, se usa la **más deteriorada** |

Categorías válidas: `optima`, `uso_prioritario`, `no_apta`. Se aceptan mayúsculas y espacios (`Uso prioritario`), pero no tildes en "óptima": escribir `optima`.

## 4. `tomatoes.csv`: una fila por TOMATE

Plantilla: [data/plantillas/tomatoes.csv](../data/plantillas/tomatoes.csv)

| Columna | Ejemplo | Descripción |
|---|---|---|
| `tomate_id` | `T001` | ID del tomate |
| `lote` | `L03` | Lote de compra |
| `variedad` | `italiano` | Variedad |
| `fecha_ingreso` | `2026-08-14 08:30` | Ingreso al almacén |
| `fecha_uso` | `2026-08-19` | Día en que la cocina lo usó (vacío si no se usó) |
| `fecha_descarte` | | Día en que se descartó por deterioro (vacío si se usó) |

`fecha_uso` y `fecha_descarte` alimentan la simulación FEFO: la demanda diaria simulada es el número de tomates usados cada día y la merma real es el número de tomates descartados.

## 5. Guía de etiquetado (resumen operativo)


| Categoría | Decisión en cocina | Señales visuales típicas |
|---|---|---|
| `optima` | reservar | color uniforme, brillo, piel tensa, sin manchas |
| `uso_prioritario` | usar primero | pérdida de brillo, inicio de arrugas, manchas pequeñas, color muy maduro |
| `no_apta` | descartar | arrugas marcadas, manchas extensas, lesiones, moho, zonas blandas visibles |

- Los dos evaluadores etiquetan **por separado**, sin ver la etiqueta del otro.
- El consenso (`etiqueta`) se decide después, revisando juntos los desacuerdos.

## 6. Antes de entregar

```bash
tomate validate
```

Revisar `outputs/los_betos/dataset/validacion.md`: errores (bloquean), advertencias (fotos fuera de hora, vistas faltantes, días saltados) y distribución de categorías.

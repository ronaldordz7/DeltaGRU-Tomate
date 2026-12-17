# Research: Comprensión de los datos (001)

Fase 0 del plan. Cada decisión responde una pregunta técnica abierta de la especificación.

## R1. Cómo producir Markdown y PDF con el mismo contenido (FR-019, FR-020, SC-003)

- **Decision**: construir cada anexo como un **documento intermedio** (lista de bloques: título,
  párrafo, tabla, figura, alerta) y renderizarlo dos veces: a Markdown y a PDF con **ReportLab**
  (Platypus). Fuente DejaVu Sans, incluida con matplotlib, para las tildes y los símbolos (Δ, κ, ±).
- **Rationale**: un único origen garantiza que el Markdown y el PDF tengan las mismas cifras,
  tablas y numeración. ReportLab es Python puro (licencia BSD), no necesita `sudo` ni paquetes del
  sistema, y maneja bien tablas largas, saltos de página e imágenes a 300 ppp.
- **Alternatives considered**:
  - Pandoc + LaTeX: es la mejor tipografía, pero requiere instalar TeX Live con `sudo` (~2 GB);
    se puede usar más adelante sobre el mismo Markdown, al unir los anexos.
  - WeasyPrint (HTML → PDF): depende de Pango y Cairo del sistema; es frágil en WSL.
  - Navegador sin interfaz (Playwright): descarga Chromium y librerías del sistema; es pesado.
  - Convertir Markdown → PDF: dos fuentes de verdad, y el formato de las tablas se pierde.

## R2. Curva de permanencia hasta "no apta" con censura (FR-014)

- **Decision**: estimador de **Kaplan–Meier** implementado en el proyecto (≈ 30 líneas), con
  intervalo de confianza de Greenwood (transformación log-log) y mediana de días hasta "no apta".
  Evento = primera captura "no apta"; censura = tomate usado antes o con seguimiento abierto.
- **Rationale**: es el método estándar para tiempos con censura por la derecha; los días son
  discretos y la implementación es corta y verificable contra un ejemplo publicado (test).
  Evita la dependencia `lifelines` y su árbol de dependencias (constitución VIII).
- **Alternatives considered**: `lifelines` (completo, pero solo usaríamos KM); promedio de días de
  los tomates deteriorados (sesgado hacia abajo: ignora a los censurados).

## R3. Descriptores de color del fruto (FR-015, FR-024)

- **Decision**: separar el fruto del fondo con el umbral de Otsu sobre la saturación (ya
  implementado en `segment.SaturationSegmenter`) y calcular, dentro de la máscara, **CIELAB**
  (L\*, a\*, b\*), el índice de color **a\*/b\*** y el tono medio (H de HSV). La conversión sRGB →
  CIELAB (D65) se implementa con la fórmula estándar en NumPy.
- **Rationale**: CIELAB es perceptualmente uniforme y es el espacio que mejor funcionó en el
  antecedente nacional (Castro et al., 2019, en la tesis); a\* (verde–rojo) y a\*/b\* son índices
  clásicos de la madurez del tomate. Excluir el fondo evita medir la mesa en lugar del fruto.
- **Alternatives considered**: `scikit-image` (agrega una dependencia solo para `rgb2lab`); RGB
  medio (no es perceptual); SAM 3 para la máscara (exige GPU y pesos; es excesivo para describir).

## R4. Calidad de imagen (FR-011, FR-024)

- **Decision**: sobre la imagen reducida a 512 px de lado mayor: **nitidez** = varianza del
  Laplaciano en gris; **brillo** = media de V (HSV); **exposición** = % de píxeles con V < 5 o
  V > 250. Una imagen es atípica si está fuera de la mediana ± 3·MAD (desviación absoluta mediana).
- **Rationale**: son medidas estándar, rápidas (1200 imágenes en menos de 1 min) y fáciles de
  explicar en la tesis; el criterio MAD es robusto con pocas imágenes.
- **Alternatives considered**: métricas sin referencia como BRISQUE o NIQE (difíciles de explicar,
  requieren modelos entrenados); un umbral fijo de nitidez (depende de la cámara).

## R5. Duplicados en datasets públicos (FR-024)

- **Decision**: *difference hash* (dHash) de 64 bits implementado en NumPy; duplicado exacto si
  la distancia de Hamming es 0, casi duplicado si es ≤ 4. Se reporta el número de pares y ejemplos.
- **Rationale**: los datasets públicos agregados con aumento de datos suelen repetir imágenes;
  duplicados entre entrenamiento y validación inflan la validación del preentrenamiento.
- **Alternatives considered**: `imagehash` (dependencia extra para unas líneas); embeddings con
  CNN (más lentos y menos explicables).

## R6. Correspondencia de clases públicas con las categorías del estudio (FR-024)

- **Decision**: correspondencia declarada en la configuración (`eda.public_class_map`, p. ej.
  `fresh → optima`, `rotten → no_apta`; clases sin equivalente → `sin_equivalente`). El anexo la
  presenta como tabla y compara las distribuciones de color por categoría equivalente.
- **Rationale**: la correspondencia es una decisión del investigador y debe quedar explícita y
  revisable, no inferida.

## R7. Metadatos de los datasets públicos: fuente, licencia, fecha (FR-024)

- **Decision**: cada carpeta `data/public/<dataset>/` lleva un `source.json` (nombre, URL,
  licencia, cita, fecha de descarga). `tomate download-public` lo escribe solo; para datasets
  descargados a mano se copia la plantilla `data/plantillas/source.json`. Si falta, el anexo lo
  marca como alerta.

## R8. Umbrales de alerta y meta (FR-018, US3)

- **Decision**: sección `eda:` de la configuración con `min_class_fraction: 0.10`,
  `min_kappa: 0.61` (Landis y Koch, 1977), `max_excluded_fraction: 0.20`, `target_tomatoes: 85`,
  `target_images: 1200` (Tabla 4).

## R9. Organización de las salidas y reproducibilidad (FR-022, SC-005)

- **Decision**: `outputs/<run_name>/eda/<dataset>_<AAAAMMDD-de-corte>/` con `anexo.md`,
  `anexo.pdf`, `figuras/*.png` (300 ppp), `tablas/*.csv` y `resumen.json`. La galería se elige con
  una semilla fija y orden estable. Las figuras se guardan sin metadatos de fecha (matplotlib
  `metadata={"Date": None}`), para que regenerar dé archivos idénticos.
- **Rationale**: una carpeta por fecha de corte permite comparar el avance semanal (US3) sin
  sobrescribir. Los CSV permiten reconstruir cualquier tabla en Word o Excel.

## R10. Validación: errores sembrados (SC-001)

- **Decision**: función de prueba que toma el dataset sintético e inyecta 6 tipos de error
  conocidos (vista faltante, foto fuera de horario, etiqueta inválida, día saltado, tomate sin
  captura de ingreso, archivo inexistente); el test verifica que la validación detecta cada uno con
  la severidad correcta.

## R11. Fijar versiones de dependencias (constitución V)

- **Decision**: `pyproject.toml` declara rangos compatibles; además se genera
  `requirements.lock` con `uv pip compile` (versiones exactas de la máquina de entrenamiento).

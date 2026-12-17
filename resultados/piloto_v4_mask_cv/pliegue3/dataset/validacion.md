# Reporte de validación del dataset

Datos revisados: `data/manifest.csv`, `data/tomatoes.csv` y la carpeta de fotos `data/raw`. Fecha de la última foto: 2026-12-16. La validación no modifica ningún archivo original.

## 1. Resumen

**Resultado: el dataset cumple el protocolo y se puede usar para entrenar.** Las advertencias (sección 3) indican datos que se excluyen.

**Tabla 1.** Resumen de la validación.

| Indicador | Valor |
|---|---|
| Imágenes | 449 |
| Tomates (unidades independientes) | 81 |
| Capturas válidas (vistas A y B) | 205 |
| Errores | 0 |
| Advertencias | 87 |
| Muestras útiles para el modelo | 49 |
| Muestras perdidas por días faltantes | 12 |
| Tomates que no aportan muestras | 31 |

*Nota.* Una muestra usa tres capturas seguidas (t−48, t−24, t), la captura de ingreso y la etiqueta de la captura siguiente (t+24); por eso un tomate con n capturas seguidas aporta n − 3 muestras. Fuente: elaboración propia.

## 2. Errores

Los errores bloquean el entrenamiento: hay que corregirlos en las tablas o en las fotos y volver a validar.

No se encontraron errores.

## 3. Advertencias

Las advertencias no bloquean: el dato afectado se excluye y la validación continúa.

**Tabla 2.** Advertencias por tipo.

| Código | Descripción | Casos |
|---|---|---|
| INGRESO_SIN_CAPTURA | Falta la captura de ingreso (z₀) del tomate | 30 |
| IMAGEN_EXCLUIDA | Imagen marcada como no válida al etiquetar (etiqueta «excluir»); se excluye | 42 |
| VISTA_UNICA | Captura con una sola vista; se usa esa vista para las dos (data.single_view) | 3 |
| CAPTURAS_FALTANTES | Días sin captura; las ventanas que los incluyen se excluyen | 12 |

*Nota.* Fuente: elaboración propia.

**Tabla 3.** Detalle de advertencias.

| Código | Tomate | Tabla | Fila | Detalle |
|---|---|---|---|---|
| INGRESO_SIN_CAPTURA | T008 | manifest.csv | — | Tomate T008: la primera foto (2026-12-14 01:55) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T008 | manifest.csv | — | Tomate T008: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T009 | manifest.csv | — | Tomate T009: la primera foto (2026-12-14 01:19) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T009 | manifest.csv | — | Tomate T009: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T018 | manifest.csv | — | Tomate T018: la primera foto (2026-12-14 01:18) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T018 | manifest.csv | — | Tomate T018: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T032 | manifest.csv | — | Tomate T032: la primera foto (2026-12-14 01:18) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T032 | manifest.csv | — | Tomate T032: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T051 | manifest.csv | — | Tomate T051: la primera foto (2026-12-14 01:18) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T051 | manifest.csv | — | Tomate T051: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T055 | manifest.csv | — | Tomate T055: la primera foto (2026-12-16 02:52) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T055 | manifest.csv | — | Tomate T055: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T057 | manifest.csv | — | Tomate T057: la primera foto (2026-12-14 01:18) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T057 | manifest.csv | — | Tomate T057: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T062 | manifest.csv | — | Tomate T062: la primera foto (2026-12-16 02:52) no es del día de ingreso (2026-12-14); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T062 | manifest.csv | — | Tomate T062: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T065 | manifest.csv | — | Tomate T065: la primera foto (2026-12-16 02:52) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T065 | manifest.csv | — | Tomate T065: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T067 | manifest.csv | — | Tomate T067: la primera foto (2026-12-14 01:18) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T067 | manifest.csv | — | Tomate T067: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T068 | manifest.csv | — | Tomate T068: la primera foto (2026-12-14 01:18) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T068 | manifest.csv | — | Tomate T068: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T074 | manifest.csv | — | Tomate T074: la primera foto (2026-12-14 01:19) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T074 | manifest.csv | — | Tomate T074: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T075 | manifest.csv | — | Tomate T075: la primera foto (2026-12-14 01:19) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T075 | manifest.csv | — | Tomate T075: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T077 | manifest.csv | — | Tomate T077: la primera foto (2026-12-14 01:19) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T077 | manifest.csv | — | Tomate T077: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| INGRESO_SIN_CAPTURA | T080 | manifest.csv | — | Tomate T080: la primera foto (2026-12-14 01:19) no es del día de ingreso (2026-12-12); falta la captura de ingreso z₀. |
| INGRESO_SIN_CAPTURA | T080 | manifest.csv | — | Tomate T080: no tiene una captura de ingreso válida (k = 0, vistas A y B). |
| IMAGEN_EXCLUIDA | T002 | manifest.csv | 10 | Tomate T002: T002/T002_A_20261214-0118.jpg (fila 10) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T006 | manifest.csv | 33 | Tomate T006: T006/T006_A_20261214-0118.jpg (fila 33) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T008 | manifest.csv | 42 | Tomate T008: T008/T008_A_20261212-2059.jpg (fila 42) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T009 | manifest.csv | 47 | Tomate T009: T009/T009_A_20261212-2100.jpg (fila 47) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T010 | manifest.csv | 54 | Tomate T010: T010/T010_A_20261214-0119.jpg (fila 54) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T012 | manifest.csv | 65 | Tomate T012: T012/T012_A_20261214-0119.jpg (fila 65) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T013 | manifest.csv | 70 | Tomate T013: T013/T013_A_20261214-0117.jpg (fila 70) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T018 | manifest.csv | 95 | Tomate T018: T018/T018_A_20261212-2103.jpg (fila 95) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T020 | manifest.csv | 108 | Tomate T020: T020/T020_A_20261214-0155.jpg (fila 108) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T021 | manifest.csv | 113 | Tomate T021: T021/T021_A_20261214-0118.jpg (fila 113) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T023 | manifest.csv | 122 | Tomate T023: T023/T023_A_20261212-2105.jpg (fila 122) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T023 | manifest.csv | 123 | Tomate T023: T023/T023_A_20261214-0118.jpg (fila 123) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T023 | manifest.csv | 124 | Tomate T023: T023/T023_A_20261216-0251.jpg (fila 124) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T023 | manifest.csv | 125 | Tomate T023: T023/T023_B_20261216-0251.jpg (fila 125) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T027 | manifest.csv | 146 | Tomate T027: T027/T027_A_20261214-0155.jpg (fila 146) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T030 | manifest.csv | 163 | Tomate T030: T030/T030_A_20261214-0155.jpg (fila 163) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T032 | manifest.csv | 166 | Tomate T032: T032/T032_A_20261212-2110.jpg (fila 166) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T032 | manifest.csv | 167 | Tomate T032: T032/T032_B_20261212-2112.jpg (fila 167) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T042 | manifest.csv | 225 | Tomate T042: T042/T042_A_20261214-0118.jpg (fila 225) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T051 | manifest.csv | 276 | Tomate T051: T051/T051_A_20261212-2121.jpg (fila 276) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T055 | manifest.csv | 299 | Tomate T055: T055/T055_A_20261212-2124.jpg (fila 299) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T055 | manifest.csv | 300 | Tomate T055: T055/T055_B_20261212-2125.jpg (fila 300) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T055 | manifest.csv | 301 | Tomate T055: T055/T055_A_20261214-0118.jpg (fila 301) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T055 | manifest.csv | 302 | Tomate T055: T055/T055_B_20261214-0118.jpg (fila 302) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T057 | manifest.csv | 311 | Tomate T057: T057/T057_A_20261212-2126.jpg (fila 311) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T057 | manifest.csv | 312 | Tomate T057: T057/T057_B_20261212-2126.jpg (fila 312) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T059 | manifest.csv | 325 | Tomate T059: T059/T059_A_20261214-0118.jpg (fila 325) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T062 | manifest.csv | 334 | Tomate T062: T062/T062_A_20261214-0119.jpg (fila 334) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T062 | manifest.csv | 335 | Tomate T062: T062/T062_B_20261214-0119.jpg (fila 335) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T065 | manifest.csv | 350 | Tomate T065: T065/T065_A_20261212-2129.jpg (fila 350) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T065 | manifest.csv | 351 | Tomate T065: T065/T065_A_20261214-0118.jpg (fila 351) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T065 | manifest.csv | 352 | Tomate T065: T065/T065_B_20261214-0118.jpg (fila 352) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T067 | manifest.csv | 355 | Tomate T067: T067/T067_A_20261212-2129.jpg (fila 355) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T068 | manifest.csv | 360 | Tomate T068: T068/T068_A_20261212-2129.jpg (fila 360) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T068 | manifest.csv | 363 | Tomate T068: T068/T068_A_20261216-0252.jpg (fila 363) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T072 | manifest.csv | 384 | Tomate T072: T072/T072_A_20261214-0119.jpg (fila 384) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T074 | manifest.csv | 392 | Tomate T074: T074/T074_A_20261212-2133.jpg (fila 392) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T074 | manifest.csv | 393 | Tomate T074: T074/T074_B_20261212-2133.jpg (fila 393) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T075 | manifest.csv | 398 | Tomate T075: T075/T075_A_20261212-2133.jpg (fila 398) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T077 | manifest.csv | 409 | Tomate T077: T077/T077_A_20261212-2134.jpg (fila 409) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T077 | manifest.csv | 410 | Tomate T077: T077/T077_B_20261212-2134.jpg (fila 410) se marcó como imagen no válida; se excluye. |
| IMAGEN_EXCLUIDA | T080 | manifest.csv | 427 | Tomate T080: T080/T080_A_20261212-2135.jpg (fila 427) se marcó como imagen no válida; se excluye. |
| VISTA_UNICA | T033 | manifest.csv | 174 | Tomate T033, captura 1: falta la vista B; se usa T033/T033_A_20261214-0118.jpg para las dos vistas. |
| VISTA_UNICA | T072 | manifest.csv | 385 | Tomate T072, captura 2: falta la vista B; se usa T072/T072_A_20261216-0252.jpg para las dos vistas. |
| VISTA_UNICA | T084 | manifest.csv | 446 | Tomate T084, captura 0: falta la vista B; se usa T084/T084_A_20261212-2135.jpg para las dos vistas. |
| CAPTURAS_FALTANTES | T002 | manifest.csv | — | Tomate T002: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T006 | manifest.csv | — | Tomate T006: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T010 | manifest.csv | — | Tomate T010: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T012 | manifest.csv | — | Tomate T012: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T013 | manifest.csv | — | Tomate T013: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T020 | manifest.csv | — | Tomate T020: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T021 | manifest.csv | — | Tomate T021: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T027 | manifest.csv | — | Tomate T027: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T030 | manifest.csv | — | Tomate T030: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T042 | manifest.csv | — | Tomate T042: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T059 | manifest.csv | — | Tomate T059: falta la captura k = 1; se excluyen las ventanas que la incluyen. |
| CAPTURAS_FALTANTES | T072 | manifest.csv | — | Tomate T072: falta la captura k = 1; se excluyen las ventanas que la incluyen. |

*Nota.* Fila: número de fila en el CSV (la fila 1 es el encabezado). Fuente: elaboración propia.

## 4. Distribución de categorías

**Tabla 4.** Capturas válidas por categoría de calidad externa.

| Categoría | Capturas | % |
|---|---|---|
| Óptima | 96 | 46,83 |
| Usar pronto | 109 | 53,17 |

*Nota.* Categoría de la captura: la más deteriorada de las vistas A y B. Fuente: elaboración propia.

## 5. Muestras por tomate

Muestras útiles: ventanas completas con su etiqueta a t+24. Muestras perdidas: las que el tomate aportaría si no le faltara ningún día entre su primera y su última captura.

**Tabla 5.** Capturas y muestras por tomate.

| Tomate | Capturas válidas | Último día (k) | Muestras útiles | Muestras perdidas |
|---|---|---|---|---|
| T001 | 3 | 2 | 1 | 0 |
| T002 | 2 | 2 | 0 | 1 |
| T003 | 3 | 2 | 1 | 0 |
| T004 | 3 | 2 | 1 | 0 |
| T005 | 3 | 2 | 1 | 0 |
| T006 | 2 | 2 | 0 | 1 |
| T007 | 3 | 2 | 1 | 0 |
| T008 | 2 | 2 | 0 | 0 |
| T009 | 2 | 2 | 0 | 0 |
| T010 | 2 | 2 | 0 | 1 |
| T011 | 3 | 2 | 1 | 0 |
| T012 | 2 | 2 | 0 | 1 |
| T013 | 2 | 2 | 0 | 1 |
| T014 | 3 | 2 | 1 | 0 |
| T015 | 3 | 2 | 1 | 0 |
| T016 | 3 | 2 | 1 | 0 |
| T017 | 2 | 1 | 0 | 0 |
| T018 | 2 | 2 | 0 | 0 |
| T019 | 3 | 2 | 1 | 0 |
| T020 | 2 | 2 | 0 | 1 |
| T021 | 2 | 2 | 0 | 1 |
| T022 | 3 | 2 | 1 | 0 |
| T024 | 3 | 2 | 1 | 0 |
| T025 | 3 | 2 | 1 | 0 |
| T026 | 3 | 2 | 1 | 0 |
| T027 | 2 | 2 | 0 | 1 |
| T028 | 3 | 2 | 1 | 0 |
| T029 | 3 | 2 | 1 | 0 |
| T030 | 2 | 2 | 0 | 1 |
| T032 | 2 | 2 | 0 | 0 |
| T033 | 3 | 2 | 1 | 0 |
| T034 | 2 | 1 | 0 | 0 |
| T035 | 3 | 2 | 1 | 0 |
| T036 | 3 | 2 | 1 | 0 |
| T037 | 3 | 2 | 1 | 0 |
| T038 | 3 | 2 | 1 | 0 |
| T039 | 3 | 2 | 1 | 0 |
| T040 | 3 | 2 | 1 | 0 |
| T041 | 3 | 2 | 1 | 0 |
| T042 | 2 | 2 | 0 | 1 |
| T043 | 3 | 2 | 1 | 0 |
| T044 | 3 | 2 | 1 | 0 |
| T045 | 3 | 2 | 1 | 0 |
| T046 | 3 | 2 | 1 | 0 |
| T047 | 3 | 2 | 1 | 0 |
| T048 | 3 | 2 | 1 | 0 |
| T049 | 3 | 2 | 1 | 0 |
| T050 | 3 | 2 | 1 | 0 |
| T051 | 2 | 2 | 0 | 0 |
| T052 | 3 | 2 | 1 | 0 |
| T053 | 3 | 2 | 1 | 0 |
| T054 | 3 | 2 | 1 | 0 |
| T055 | 1 | 2 | 0 | 0 |
| T056 | 3 | 2 | 1 | 0 |
| T057 | 2 | 2 | 0 | 0 |
| T058 | 3 | 2 | 1 | 0 |
| T059 | 2 | 2 | 0 | 1 |
| T061 | 3 | 2 | 1 | 0 |
| T062 | 1 | 1 | 0 | 0 |
| T063 | 3 | 2 | 1 | 0 |
| T064 | 3 | 2 | 1 | 0 |
| T065 | 1 | 2 | 0 | 0 |
| T067 | 2 | 2 | 0 | 0 |
| T068 | 1 | 1 | 0 | 0 |
| T069 | 3 | 2 | 1 | 0 |
| T070 | 3 | 2 | 1 | 0 |
| T071 | 3 | 2 | 1 | 0 |
| T072 | 2 | 2 | 0 | 1 |
| T073 | 3 | 2 | 1 | 0 |
| T074 | 2 | 2 | 0 | 0 |
| T075 | 2 | 2 | 0 | 0 |
| T076 | 3 | 2 | 1 | 0 |
| T077 | 2 | 2 | 0 | 0 |
| T078 | 3 | 2 | 1 | 0 |
| T079 | 3 | 2 | 1 | 0 |
| T080 | 2 | 2 | 0 | 0 |
| T081 | 2 | 1 | 0 | 0 |
| T082 | 3 | 2 | 1 | 0 |
| T083 | 2 | 1 | 0 | 0 |
| T084 | 3 | 2 | 1 | 0 |

*Nota.* k = días desde la captura de ingreso (k = 0). Fuente: elaboración propia.

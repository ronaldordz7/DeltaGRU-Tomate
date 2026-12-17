# Contrato: salidas del EDA

## Carpeta

```
outputs/<run_name>/eda/
├── losbetos_<AAAAMMDD>/          # fecha de corte = última foto del dataset
│   ├── anexo.md
│   ├── anexo.pdf
│   ├── figuras/A01_*.png         # 300 ppp, sin metadatos de fecha
│   ├── tablas/A01_*.csv
│   └── resumen.json              # cifras clave + alertas (para comparar cortes semanales)
└── publicos_<AAAAMMDD>/          # fecha de generación
    └── (misma estructura, prefijo B)
```

## Anexo A: dataset de Los Betos (orden de secciones)

| § | Sección | FR |
|---|---|---|
| A.1 | Descripción y fecha de corte; avance frente a la meta | FR-010, FR-022, US3 |
| A.2 | Volumen: tomates, capturas, imágenes, muestras; capturas por tomate; días de seguimiento; lote y variedad | FR-010 |
| A.3 | Calidad de captura: desfase horario, exclusiones por motivo, días faltantes, nitidez, brillo, exposición, atípicas | FR-011 |
| A.4 | Etiquetas: distribución total, por día y por lote o variedad; razón mayoritaria/minoritaria | FR-012 |
| A.5 | Concordancia entre evaluadores: κ, κ ponderado, acuerdo, matriz, interpretación | FR-013 |
| A.6 | Dinámica temporal: matriz de transición, transiciones de mejora, curva de Kaplan–Meier y mediana | FR-014 |
| A.7 | Atributos visuales: L\*, a\*, b\*, a\*/b\* por día y por categoría; vista A frente a B | FR-015 |
| A.8 | Muestras para el modelo: objetivo t+24, censurados, balance por conjunto (si existe `splits.json`) | FR-016, FR-023 |
| A.9 | Galería: ejemplos por categoría y trayectorias | FR-017 |
| A.10 | Hallazgos y alertas | FR-018 |

## Anexo B: datasets públicos

| § | Sección | FR |
|---|---|---|
| B.1 | Fuentes, licencias y fechas de descarga | FR-024 |
| B.2 | Clases, número de imágenes y desbalance; correspondencia con las 3 categorías | FR-024 |
| B.3 | Resoluciones y proporciones | FR-024 |
| B.4 | Calidad de imagen y duplicados | FR-024 |
| B.5 | Color del fruto por clase | FR-024 |
| B.6 | Galería por clase | FR-024 |
| B.7 | Comparación con Los Betos (omitida si no hay datos, FR-025) | FR-024, FR-025 |
| B.8 | Análisis no aplicables (temporales) y hallazgos y alertas | FR-021, FR-018 |

## Formato de figuras y tablas

```
**Figura A3.** Distribución del desfase horario respecto de la hora esperada.
![Figura A3](figuras/A03_desfase_horario.png)
*Nota.* La franja gris marca la tolerancia de ±2 h. Fuente: elaboración propia.
```

La misma numeración, título y nota aparecen en el PDF (formato de tesis: título arriba, nota
abajo).

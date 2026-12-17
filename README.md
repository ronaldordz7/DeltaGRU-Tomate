# DeltaGRU-Tomate

Código, etiquetas y resultados de la tesis **«Modelo temporal basado en cambios visuales longitudinales para predecir la calidad externa del tomate en el restaurante Los Betos, 2026»** (Ingeniería de Computación y Sistemas, Universidad Privada Antenor Orrego).

**DeltaGRU-Tomate** (modelo M1) sigue a un mismo tomate en fotos tomadas en varias rondas, desde dos vistas, y predice:

1. su **categoría de calidad externa** en la ronda siguiente: `optima` o `usar_pronto`. En esta etapa, «uso prioritario» y «no apta» se agruparon en `usar_pronto`.
2. sus **días restantes de aptitud** (en esta etapa, en rondas).

El nombre viene de sus dos piezas: los **cambios visuales Δz** entre capturas y la red recurrente **GRU** que los resume. Se compara con un modelo de referencia (M0) idéntico salvo en la entrada de la GRU:

| Modelo | Entrada de la GRU en cada instante | Dimensión |
|---|---|---|
| **M0**: referencia | `z_t` (estado visual) | 128 |
| **M1**: DeltaGRU-Tomate | `[z_t ; Δz_t ; Δz_t⁽⁰⁾]` (estado + cambio reciente + cambio desde el ingreso) | 384 |

```
foto A, foto B ──► recorte del tomate ──► EfficientNet-B0 (preentrenada en tomates públicos)
                                                 │ 1280 + 1280
                                                 ▼
                               fusión de vistas (2560 → 128) = z_t
                                                 │
                      M0: z_t   |   M1: [z_t ; Δz_t ; Δz_t⁽⁰⁾]
                                                 ▼
                                    GRU (1 capa, 64 unidades)
                                ├─► categoría de calidad externa
                                └─► días restantes de aptitud
```

## Resultados

Validación cruzada de cinco pliegues **por tomate** (cada tomate se evalúa una sola vez), cinco semillas por modelo, 49 tomates con secuencia completa. Reporte completo: [`resultados/piloto_v4_mask_cv/REPORTE_CV.md`](resultados/piloto_v4_mask_cv/REPORTE_CV.md).

| Métrica (prueba, media ± d. e. entre semillas) | M0 | M1 (DeltaGRU-Tomate) |
|---|---|---|
| **F1-score macro** | 0,643 ± 0,075 | 0,644 ± 0,032 |
| Exactitud | 0,747 ± 0,077 | 0,804 ± 0,031 |
| Precisión macro | 0,641 ± 0,070 | 0,683 ± 0,061 |
| Recall macro | 0,673 ± 0,064 | 0,639 ± 0,042 |
| MAE de días restantes (rondas, 14 tomates observados) | 0,475 ± 0,150 | 0,526 ± 0,038 |

- Diferencia de F1-score macro (M1 − M0): **+0,001**, IC 95 % [−0,116; +0,108], p unilateral = 0,503 (bootstrap pareado por tomate, 10 000 réplicas).
- Referencia trivial (responder siempre `usar_pronto`): exactitud 0,816 y F1-score macro 0,449.
- Consistencia del etiquetado (un evaluador, 34 repeticiones ocultas): κ = 0,493 en la categoría, κ ponderado = 0,565 en la madurez y 0,714 en el defecto.

## Contenido

```
DeltaGRU-Tomate/
├── src/tomate/        # paquete de Python (CLI: `tomate`)
├── tests/             # 71 pruebas automáticas (pytest)
├── configs/           # hiperparámetros; piloto.yaml = configuración de los resultados
├── data/
│   ├── manifest.csv   # una fila por imagen (tomate, ronda, vista, etiqueta)
│   ├── tomatoes.csv   # una fila por tomate
│   ├── etiquetado/    # etiquetas por captura (madurez, defecto, categoría), κ y consistencia temporal
│   └── plantillas/    # plantillas CSV del protocolo de captura
├── resultados/piloto_v4_mask_cv/   # métricas, predicciones, figuras, particiones y reportes por pliegue
├── weights/           # extractor EfficientNet-B0 ajustado con tomates públicos (backbone_tomato.pt)
├── docs/              # metodología CRISP-DM, arquitectura, protocolo, ejecución y guía de etiquetado
└── specs/             # especificación de requisitos (Spec Kit)
```

**Las fotografías no se incluyen en el repositorio.** Las etiquetas, los manifiestos y las predicciones usan códigos anónimos (`T001`, `T002`, …) y no contienen datos personales. Los pesos de los 50 modelos entrenados (5 pliegues × 5 semillas × 2 modelos) tampoco se incluyen por su tamaño; se regeneran con los comandos de abajo.

## Instalación

```bash
# Linux o WSL con GPU NVIDIA (Python ≥ 3.10)
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[segment,public,dev]"
pytest                                   # 71 pruebas
```

## Uso

```bash
# Prueba rápida de todo el flujo con datos sintéticos
tomate synthetic
tomate run --config configs/synthetic.yaml          # -> outputs/synthetic/REPORTE.md

# Con fotografías propias organizadas según docs/02_protocolo_de_datos.md
tomate validate --config configs/piloto.yaml        # revisa el protocolo
tomate segment  --config configs/piloto.yaml        # recorta el tomate de cada foto
tomate cv --config configs/piloto.yaml --pliegues 5 --set run_name=piloto_v4_mask_cv
```

Detalle de comandos, etapas y carpeta de resultados: [`docs/04_ejecucion.md`](docs/04_ejecucion.md). Correspondencia entre las ecuaciones de la tesis y el código: [`docs/03_arquitectura.md`](docs/03_arquitectura.md).

## Autores

- Fernandez Muguerza, Andy Lee
- Rodriguez Acevedo, Emerson Ronaldo

Asesor: Gutierrez Gutierrez, Jorge Luis.

## Licencia

Código bajo licencia [MIT](LICENSE). Etiquetas y resultados bajo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es). Para citar este trabajo, ver [`CITATION.cff`](CITATION.cff).

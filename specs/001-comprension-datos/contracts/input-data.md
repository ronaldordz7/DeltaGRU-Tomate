# Contrato: datos de entrada

La guía para quien graba es `docs/02_protocolo_de_datos.md`; este contrato es su versión formal.
Las reglas de cada campo están en [../data-model.md](../data-model.md).

## `data/manifest.csv`

```csv
tomate_id,fecha_hora,vista,archivo,etiqueta_ev1,etiqueta_ev2,etiqueta
T001,2026-08-14 09:05,A,T001/T001_A_20260814-0905.jpg,optima,optima,optima
```

- Codificación UTF-8, separador coma, encabezado obligatorio con estos nombres exactos.
- `fecha_hora`: `AAAA-MM-DD HH:MM` (hora local del restaurante).

## `data/tomatoes.csv`

```csv
tomate_id,lote,variedad,fecha_ingreso,fecha_uso,fecha_descarte
T001,L01,italiano,2026-08-14 08:30,,2026-08-21
```

## `data/raw/`

Imágenes JPEG o PNG en las rutas de la columna `archivo`. Solo lectura.

## `data/public/<dataset>/`

```
data/public/<dataset>/
├── source.json
└── [train|val|test/]<clase>/*.jpg
```

`source.json`:

```json
{
  "nombre": "Tomato quality classification",
  "url": "https://huggingface.co/datasets/Project-AgML/tomato_quality_classification",
  "licencia": "CC BY 4.0",
  "cita": "Project-AgML. (s. f.). tomato_quality_classification [Conjunto de datos]. Hugging Face.",
  "fecha_descarga": "2026-12-13"
}
```

(La licencia del ejemplo es ilustrativa; se toma de la ficha real del dataset.)

## Configuración (`configs/default.yaml`, sección nueva)

```yaml
eda:
  min_class_fraction: 0.10
  min_kappa: 0.61
  max_excluded_fraction: 0.20
  target_tomatoes: 85
  target_images: 1200
  gallery_trajectories: 3
  gallery_per_class: 6
  public_class_map: {}        # p. ej. {fresh: optima, rotten: no_apta}
  dpi: 300
```

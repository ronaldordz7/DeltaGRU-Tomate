# data/

Solo se versionan los manifiestos, las etiquetas y las plantillas. **Las fotografías no se incluyen.**

| Ruta | Contenido | En el repositorio |
|---|---|---|
| `manifest.csv` | una fila por imagen: tomate, fecha y hora, vista, archivo y etiqueta ([plantilla](plantillas/manifest.csv)) | sí |
| `tomatoes.csv` | una fila por tomate: fecha de ingreso, uso y descarte ([plantilla](plantillas/tomatoes.csv)) | sí |
| `etiquetado/` | etiquetas por captura (`madurez.csv`: madurez, defecto y categoría derivada), códigos ciegos (`capturas.csv`), concordancia y consistencia temporal (`*.json`) | sí (CSV y JSON) |
| `plantillas/` | plantillas CSV del protocolo de captura | sí |
| `raw/` | fotografías de las vistas A y B, `<tomate>/<tomate>_<vista>_<AAAAMMDD>-<HHMM>.jpg` | no |
| `organizacion/` | `inventario.csv` (foto → tomate y vista) y `correspondencia.csv`, entrada de `tomate organize` | no |
| `crops/` | recortes 224×224 del tomate (`tomate segment`) | no |
| `public/` | datasets públicos de tomate (`tomate download-public`) | no |
| `synthetic/` | dataset sintético de prueba (`tomate synthetic`) | no |

Formato completo: [docs/02_protocolo_de_datos.md](../docs/02_protocolo_de_datos.md).

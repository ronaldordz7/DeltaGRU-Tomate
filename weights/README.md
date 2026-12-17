# weights/

Pesos de modelos. Solo se incluye `backbone_tomato.pt` (con su `.json`); los demás no se suben (son pesados o tienen licencia propia).

| Archivo | Qué es | Cómo obtenerlo |
|---|---|---|
| `sam3.pt` | SAM 3 (segmentación por texto "tomato") | 1) Solicitar acceso en la página del modelo SAM 3 en Hugging Face (`facebook/sam3`). 2) Descargar `sam3.pt` y guardarlo aquí. Ultralytics **no** lo descarga automáticamente |
| `tomato_yolo_seg.pt` | respaldo: YOLO-seg de tomates (opcional) | Exportar desde Roboflow Universe o entrenar con `ultralytics` |
| `backbone_tomato.pt` | EfficientNet-B0 preentrenada en tomates públicos | `tomate download-public` + `tomate pretrain-public` |
| `backbone_tomato.json` | clases, historial y tamaño del preentrenamiento | se genera junto al anterior |

Los pesos de EfficientNet-B0 en ImageNet los descarga `timm` automáticamente.

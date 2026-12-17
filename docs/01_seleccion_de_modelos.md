# 01 · Selección de modelos preentrenados

## El problema

La tesis usa una **EfficientNet-B0 preentrenada en ImageNet** (Tabla 9). Pero **ImageNet-1k no tiene la clase "tomate"**: el modelo sabe de bordes, texturas y colores, pero no ha visto tomates ni su deterioro. Con pocos tomates en el dataset (la unidad independiente es el tomate, no la imagen), conviene que el modelo **ya sepa identificar tomates** antes de ver los datos de Los Betos.

## La solución: dos modelos que ya conocen el tomate

```
foto original ──► [1] SAM 3 "tomato" ──► recorte 224×224 sin fondo ──► [2] EfficientNet-B0 de tomate ──► z_t
```

### [1] Segmentación: SAM 3 (Meta, 2025)

| | |
|---|---|
| Qué es | *Segment Anything with Concepts*: segmenta todas las instancias de un concepto descrito con texto |
| Por qué | Reconoce "tomato" **sin entrenamiento** (zero-shot). No hay que etiquetar cajas ni máscaras |
| Uso aquí | Una sola vez por foto, antes del entrenamiento (`tomate segment`). Produce el recorte con fondo gris |
| Integración | Ultralytics ≥ 8.3.237, clase `SAM3SemanticPredictor`, prompt `text=["tomato"]` |
| Pesos | `sam3.pt`: **acceso con solicitud** en Hugging Face (ver [weights/README.md](../weights/README.md)) |
| Encaje con la tesis | Tabla 7 ya prevé "segmentación o recorte de la región de interés, si es necesario" |

**Por qué recortar:** las fotos de dos cámaras tienen posiciones y fondos ligeramente distintos día a día. Si el modelo ve el fondo, Δz puede medir cambios del fondo o de la posición en vez del deterioro del fruto. Con el recorte centrado y el fondo neutro, `Δz_t = z_t − z_(t−1)` refleja cambios **del tomate**.

**Respaldos** (misma interfaz, `segment.method` en la configuración):

| Método | Cuándo usarlo |
|---|---|
| `yolo` | Si no se obtiene acceso a SAM 3 o no cabe en la GPU. Un YOLO-seg de tomates de Roboflow Universe, p. ej. *Tomato-Ripeness-Segmentation*, o el detector `afeefaazam/tomato-ripeness-detector` de Hugging Face (recorte por caja) |
| `saturation` | Fondo blanco o gris controlado: umbral de Otsu sobre la saturación. Sin GPU ni pesos. Puede bastar con el montaje de Los Betos |
| `none` | Solo redimensiona (para comparar en una ablación) |

### [2] Extractor: EfficientNet-B0 con preentrenamiento intermedio en tomates

Se mantiene **exactamente** la red de la tesis (timm `efficientnet_b0`, 1280 características) y se agrega una etapa:

```
ImageNet ──(Etapa A)──► tomates públicos ──(Etapa B)──► imágenes individuales de Los Betos ──► M0 / M1
           pretrain-public  fresco/podrido, madurez        finetune: 2 últimos bloques, lr 1e-4
```

| Dataset público | Contenido | Uso |
|---|---|---|
| Hugging Face `Project-AgML/tomato_quality_classification` | ~1 986 imágenes de tomates por calidad | Etapa A (descarga automática: `tomate download-public`) |
| Mendeley *Fresh and rotten tomato* | 1 600 imágenes fresco/podrido | Etapa A (descarga manual a `data/public/`) |
| Kaggle *Fruits fresh and rotten* | manzana, plátano, naranja | Opcional; no es tomate |

> Verificar la licencia de cada dataset antes de usarlo y citarlo en la tesis.

**Cómo se justifica en la tesis:** `tomate run --steps probe` compara, con una regresión logística sobre las capturas de Los Betos (*linear probe*), las características de ImageNet puro frente a las del backbone de tomate. El resultado queda en `outputs/<run>/metrics/linear_probe.json` y en el reporte.

**Comparabilidad M0 vs M1:** ambos modelos usan el **mismo** backbone ajustado y las **mismas** características. Agregar el preentrenamiento no cambia la variable independiente.

## Alternativas descartadas

| Alternativa | Motivo |
|---|---|
| Cambiar el backbone (DINOv2, ConvNeXt, Swin) | Contradice la Tabla 9 y la sección 6.1.2 ya redactadas; B0 es suficiente para 224×224 |
| YOLO de madurez como extractor | Está entrenado para detectar, no para dar vectores que comparar entre días |
| Entrenar el detector desde cero | Exige anotar cajas o máscaras; SAM 3 lo evita |
| Clasificadores de enfermedades de hoja de tomate (PlantVillage) | Aprenden lesiones en **hojas** con fondo de laboratorio; no ven el fruto ni el deterioro poscosecha |
| Clasificadores fresco/podrido de Kaggle | Poca documentación, licencia dudosa y otra arquitectura; sus **datos** sí se reutilizan en el preentrenamiento intermedio |
| Modelos de dominio biológico (BioCLIP, DINOv2 de PlantCLEF) | Son ViT: cambiarían la Tabla 9; solo se considerarían como comparación extra con aprobación del asesor |

**Decisión (autores, 2026-12-14):** se mantiene EfficientNet-B0 de ImageNet como punto de partida y
se especializa en tomate con el preentrenamiento intermedio (ImageNet → tomates públicos → Los Betos).
ImageNet no aporta por sus clases, sino por sus filtros de color, textura y brillo, que son los rasgos
del deterioro. El *linear probe* de `pretrain_backbone.py` (ImageNet vs. `backbone_tomato.pt`) aporta
la evidencia empírica de que la especialización mejora. Pendiente con internet: buscar en Hugging Face una
EfficientNet-B0 ya ajustada con **frutos** de tomate y licencia clara, para añadirla como candidata al
*linear probe*.

## Referencias sugeridas (APA 7)

- Carion, N., et al. (2025). *SAM 3: Segment anything with concepts*. arXiv. https://arxiv.org/abs/2511.16719 (verificar la lista completa de autores)
- Ultralytics. (2025). *SAM 3 documentation*. https://docs.ultralytics.com/models/sam-3
- Project-AgML. *tomato_quality_classification* [Dataset]. Hugging Face. https://huggingface.co/datasets/Project-AgML/tomato_quality_classification
- Tan, M., & Le, Q. V. (2019). EfficientNet (ya está en la tesis).

Fuentes consultadas:
[Ultralytics SAM 3](https://docs.ultralytics.com/models/sam-3) ·
[Meta, SAM 3](https://ai.meta.com/blog/segment-anything-model-3/) ·
[arXiv 2511.16719](https://arxiv.org/abs/2511.16719) ·
[AgML tomato quality](https://huggingface.co/datasets/Project-AgML/tomato_quality_classification) ·
[Mendeley tomato dataset](https://data.mendeley.com/datasets/vy5y8p2kdb/1) ·
[Roboflow Tomato-Ripeness-Segmentation](https://universe.roboflow.com/apu-assignment/tomato-ripeness-segmentation) ·
[HF tomato-ripeness-detector](https://huggingface.co/afeefaazam/tomato-ripeness-detector)

# 08 · Clasificador de la calidad actual

Este es el componente del producto que, con las fotos de **hoy**, dice si un tomate está «óptimo» o hay que «usarlo pronto». Si no está seguro, responde «revisar». El código está en `src/tomate/quality.py`. El pronóstico para los días siguientes (M0 vs. M1) se evalúa aparte, con `tomate cv`.

## Uso

```bash
tomate segment --config configs/piloto.yaml --set segment.image_size=448 paths.crops_dir=data/crops448 run_name=crops448
tomate calidad --config configs/piloto.yaml --evaluar         # outputs/calidad/REPORTE.md
tomate calidad --config configs/piloto.yaml --entrenar        # weights/calidad.joblib
tomate calidad --config configs/piloto.yaml --predecir CARPETA   # CARPETA/calidad_predicciones.csv
```

La sección `calidad:` de `configs/piloto.yaml` define el extractor, la resolución, la regularización C y el umbral de abstención.

## Resultados en el lote piloto

Son 205 capturas de 80 tomates, reetiquetadas con la guía de docs/07. La validación es cruzada, con 5 pliegues agrupados por tomate y 5 repeticiones.

| | Exactitud |
|---|---|
| Sin abstención | **74,1 %** (F1-macro 0,741) |
| Umbral 0,70: decide en el 60 % de las capturas | **81,3 %** |
| Umbral 0,75: decide en el 46 % | **84,2 %** |
| Umbral 0,80: decide en el 31 % | **92,2 %** |
| Techo: acuerdo de la persona consigo misma (32 repeticiones) | 87,5 % |

**Dónde se equivoca:**
- Acierta el 88 % en los tomates rojos sin defectos y el 86 % en los de defecto grave.
- Falla sobre todo en los **defectos leves** (57–62 %) y en los rojo claro sin defectos (50 %). Es la misma frontera en la que más duda quien etiqueta: el κ intra-evaluador del defecto es 0,67.

## Qué se probó (todo con la misma validación cruzada)

| Variante | F1-macro |
|---|---|
| EfficientNet-B0 ImageNet, congelado (el extractor de la tesis) | 0,69 |
| EfficientNet-B0 ajustado con el dataset público Fresh/Rotten | 0,71 |
| CLIP ViT-B/16, congelado | 0,72 |
| ConvNeXt-S, congelado | 0,74 |
| DINOv2 ViT-S/14, congelado | 0,73 |
| **DINOv2 ViT-B/14, congelado, 448 px** (elegido) | **0,74** |
| Combinación de 4 extractores | 0,75 |
| ConvNeXt-S con ajuste fino multitarea (Los Betos + Fresh/Rotten público) | 0,73 |
| «Manda la peor vista» (máximo de A y B) | 0,71 |

**Conclusión:** todas las variantes quedan entre 0,73 y 0,75. Con este lote, el límite no lo pone el modelo sino la frontera ambigua de las etiquetas. Lo que sube el acierto por encima del 80 % es la **abstención**: decidir solo cuando el modelo está seguro y mandar el resto a revisión. Se elige DINOv2-B porque es el mejor de los modelos simples, y se descarta la combinación de 4 extractores porque gana solo +0,01 a cambio de cuatro veces más cómputo.

## Más datos públicos

Se revisaron en Hugging Face. Casi todos los datasets de tomate son de **plantas o invernadero** (detección en la mata, enfermedades de la hoja) y no del fruto cosechado sobre una mesa. El único que se parece, Fresh/Rotten, ya se usó: ayuda a reconocer los defectos graves, pero no los leves.

Los candidatos para el dataset final son:
- `ParsaVictor/tomato-ripeness-detection` (CC-BY-4.0): estadios de madurez.
- `pictograph/laboro-tomato` (CC-BY-NC-SA): madurez en invernadero, uso no comercial.

Ninguno de los dos tiene defectos leves ni sobremaduración, que es donde hoy falla el modelo.

Lo que más subiría el acierto es tener **más fotos propias de defectos leves**, etiquetadas por dos personas, y **fotos con luz y fondo constantes** (tarjeta gris de referencia).

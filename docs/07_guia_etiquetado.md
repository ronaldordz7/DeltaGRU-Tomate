# 07 · Guía de etiquetado por madurez y defectos

Esta guía reemplaza la elección directa de la categoría de calidad (óptima, uso prioritario o no apta).

En el lote piloto, la etiqueta elegida «a ojo» no se relacionaba con lo que se ve en la foto:
- Un clasificador lineal no la reconocía (F1 ≈ 0,45, nivel de azar).
- 37 de 135 transiciones entre rondas pasaban de «usar pronto» a «óptima».

En cambio, el color medido en la foto sí aumentaba entre rondas (Wilcoxon, p = 0,001). El problema estaba en el criterio de etiquetado, no en las imágenes.

Con esta guía, la persona describe **dos atributos visibles** del tomate y la clase **se deriva con una regla fija**, igual para todas las capturas.

## 1. Madurez (color de la superficie)

| Nivel | Nombre | Qué se ve |
|---|---|---|
| 1 | Verde o pintón | Verde, o menos del 60 % de la superficie coloreada |
| 2 | Rojo claro / anaranjado | Coloreado casi entero, pero anaranjado o rojo claro |
| 3 | Rojo firme | Rojo intenso y uniforme, piel tensa y con brillo |
| 4 | Sobremaduro | Rojo oscuro u opaco, sin brillo, aspecto blando |

## 2. Defectos

| Nivel | Nombre | Qué se ve |
|---|---|---|
| 0 | Sin defectos | Piel lisa. La cicatriz seca del tallo **no** cuenta como defecto. |
| 1 | Defecto leve | Arrugas finas, mancha pequeña (menos de 1 cm), grieta seca junto al tallo |
| 2 | Defecto grave | Lesión oscura o hundida, moho, arrugas marcadas, partes blandas o aplastadas |

Si las vistas A y B difieren, **manda la peor de las dos**.

## 3. Regla de la clase

| Condición | Clase |
|---|---|
| Defecto grave | **No apta** |
| Defecto leve, o madurez 4 (sobremaduro) | **Uso prioritario** |
| Sin defectos y madurez 1–3 | **Óptima** |

La regla está en `relabel.derive_label`. El umbral de madurez se puede cambiar en `relabel.madurez_uso_prioritario`.

En el piloto de dos clases, «uso prioritario» y «no apta» se agrupan en «usar pronto» (`configs/piloto.yaml`).

**«Imagen no válida»** describe la **foto**, no el tomate: borrosa, sin tomate visible, o las vistas A y B son la misma foto. Esas capturas se excluyen del dataset.

## 4. Etiquetado asistido

Cada captura llega con una **sugerencia** ya marcada, calculada en `prelabel.py`:
- **Madurez sugerida (niveles 1–3):**
  - Se calcula la fracción de la superficie del tomate con color (a* > 5 en CIELAB) y la fracción roja (ángulo de tono h_ab < 50°).
  - Se mide sobre el recorte del tomate, después de corregir el balance de blancos con los píxeles neutros de la foto.
  - El nivel 4 no se sugiere: sin una tarjeta de color de referencia, el color no lo separa de forma fiable de una sombra.
- **Defecto sugerido:**
  - Es la probabilidad de «podrido» de una regresión logística sobre el extractor preentrenado con el dataset público Fresh/Rotten.
  - Grave si la probabilidad es al menos 0,95; leve si es al menos 0,60.
  - Hay cambio de dominio, así que confunde a veces la cicatriz del tallo con una lesión.

La sugerencia **no es una etiqueta**:
- Se confirma con Enter solo si coincide con lo que se ve; si no, se corrige.
- Para medir su efecto y la consistencia de quien etiqueta, el **15 % de las capturas se repite** sin aviso y **sin sugerencia**, al menos 40 capturas después.
- `tomate merge-relabel` informa:
  - el κ intra-evaluador (clase, y madurez y defecto con ponderación cuadrática);
  - el acuerdo con la sugerencia.
- Así se reporta en la tesis: «etiquetado asistido con verificación humana».

**Fotos de referencia**:
- Están en el panel «Guía» de la página. Son ejemplos del propio lote, revisados a mano, y se listan en `data/etiquetado/referencias.csv`.
- Si ese archivo no existe, se eligen automáticamente según las sugerencias.

## 5. Número del tomate: tapado y lectura automática

El número escrito al pie del tomate se detecta y se tapa en las copias para etiquetar (`ink.py`), así el etiquetado sigue siendo ciego:
- **Detección de la tinta:** se toma el núcleo azul del trazo más su borde tenue cercano. Las manchas azules gruesas (telas, la base verde azulada) se descartan por grosor de trazo.
- **Tapado:** se cubre todo el azulado alrededor del número y se rellena por inpainting (OpenCV, Telea).

`tomate leer-numeros` lee ese número para proponer `lecturas.csv` en lotes nuevos (`digits.py`):
- **Método:**
  1. Se ubica el número al pie del tomate principal.
  2. Se separan sus cifras (las pegadas se cortan por la columna con menos tinta).
  3. Cada cifra se clasifica con una CNN pequeña, preentrenada con MNIST y ajustada con las cifras de este lote.
- **Resultado en la vista A, con validación cruzada por tomate:**
  - 69 % de acierto sin filtrar.
  - Con confianza ≥ 0,8: el 58 % de las fotos, con 94 % de acierto (detalle en `weights/digitos.json`).
- **Vista B:** muestra el número con menos frecuencia, porque suele quedar detrás o de lado del tomate.
- **Control de secuencia:** las fotos llegan en orden de tomate, así que dentro de cada día se conserva la subsecuencia no decreciente más larga de las lecturas seguras, con saltos de a lo sumo 3. Las demás suelen ser el número de un tomate vecino que se ve al fondo y pasan a revisión.
- **En este lote** (544 fotos; el lector se entrenó con ellas, así que es una cifra optimista):
  - 246 lecturas se aceptan solas y el 99 % tiene el número correcto del tomate.
  - 201 quedan para revisar.
  - 97 no tienen tinta visible.
- **Uso:** las lecturas dudosas se marcan con «?» y `revisar = sí` para revisarlas a mano. La propuesta revisada se guarda como `data/organizacion/lecturas.csv`.

## 6. Comandos

```bash
tomate relabel-page  --config configs/piloto.yaml           # data/etiquetado/reetiquetar_ev1.html
#   abrir la página, etiquetar, «Exportar CSV» → reetiquetado_ev1.csv
tomate merge-relabel --config configs/piloto.yaml --csv data/entrada/reetiquetado_ev1.csv
tomate cv            --config configs/piloto.yaml --pliegues 5   # volver a entrenar y evaluar

tomate leer-numeros --entrenar                 # una vez: weights/digitos.pt (+ .json con la evaluación)
tomate leer-numeros                            # lote nuevo: data/organizacion/lecturas_propuestas.csv
```

`merge-relabel` escribe:
- `data/etiquetado/madurez.csv`: tomate, k, madurez, defecto y clase.
- `reetiquetado.json`: distribución de clases, κ intra-evaluador y acuerdo con las sugerencias.
- Las clases en el manifiesto, guardando antes un respaldo en `data/organizacion/respaldos/`.

## 7. Revisión de consistencia temporal (rondas del mismo tomate)

**Por qué.** En la realidad, un defecto no desaparece y la madurez no retrocede. Sin embargo, en el
primer reetiquetado hay tomates con «defecto leve» en una ronda y «sin defectos» en la siguiente
(19 casos), o con «rojo firme» seguido de «rojo claro» (16 casos). Cada captura se etiquetó sola, en
orden aleatorio. Esas contradicciones son ruido justo en lo que M1 aprende: cómo cambia el mismo
tomate de una ronda a otra. Con las etiquetas así, ni la clase real de hoy predice la de mañana
(F1 0,53).

**Qué se hace.** Se buscan los tomates contradictorios con `contradictions` (src/tomate/consistency.py)
y se muestran sus rondas juntas, para volver a etiquetarlas viendo la secuencia.
- La página **no muestra las etiquetas anteriores ni la salida de ningún modelo**.
- Se mezclan 10 tomates consistentes (controles) sin indicarlos. Sirven para medir cuánto cambia
  una etiqueta solo por volver a mirarla junto a sus otras rondas.
- Si las rondas marcadas se contradicen, la página avisa, pero deja confirmar igual cuando las
  fotos lo muestran así.

**Sesgo.** La selección sale de las etiquetas, nunca de las predicciones. Por eso la evaluación
posterior de M0 y M1 no favorece a ningún modelo. En la tesis se declara como «revisión de
consistencia temporal». Los resultados de antes y de después se reportan por separado.

```bash
tomate sequence-page   --config configs/piloto.yaml   # data/etiquetado/revisar_secuencias_ev1.html
#   abrir la página, revisar, «Exportar CSV» → secuencias_ev1.csv (copiarlo a data/entrada/)
tomate merge-sequences --config configs/piloto.yaml --csv data/entrada/secuencias_ev1.csv
tomate cv              --config configs/piloto.yaml --pliegues 5 --set run_name=piloto_v3
```

`merge-sequences` hace lo siguiente:
- Reemplaza esas capturas en la primera pasada de `data/entrada/reetiquetado_ev1.csv`. Las
  repeticiones ocultas no cambian.
- Escribe el resultado en `data/etiquetado/reetiquetado_ev1_secuencias.csv` y lo une con
  `merge-relabel` (madurez.csv y manifiesto, con respaldo).
- Guarda `data/etiquetado/consistencia.json`: cuántas etiquetas cambiaron en los contradictorios y
  en los controles, y cuántos tomates siguen contradictorios.
- El κ intra-evaluador de la primera pasada queda guardado en `reetiquetado_inicial.json`.

### Resolución automática (`tomate merge-sequences --auto`), usada en el lote piloto

Esta resolución reemplaza a la revisión manual. Para cada tomate contradictorio, `monotone_fit` elige
la secuencia sin retrocesos (para la madurez y para el defecto, por separado) que menos cambia las
etiquetas humanas.
- **Empate entre corregir una ronda u otra:** decide la medición automática de cada foto
  (`sugerencias.csv`, con peso 0,5): el color medido para la madurez y el detector de podredumbre,
  entrenado solo con datos públicos, para el defecto.
- **Si sigue el empate:** se conserva el defecto o la madurez que ya se habían visto.
- **No se usan** M0, M1 ni el clasificador de calidad actual.

Resultado en el piloto (`data/etiquetado/consistencia.json`):

| | Antes de corregir | Después |
|---|---|---|
| Tomates contradictorios | 26 | 0 |
| Capturas que cambian de clase | — | 17 de 70 |
| κ intra-evaluador (clase) | 0,415 | 0,493 |
| Clase real de hoy → clase real de mañana (F1) | 0,53 | 0,66 |
| M0, validación cruzada (F1 · exactitud) | 0,510 · 67 % | 0,614 · 75 % |
| M1, validación cruzada (F1 · exactitud) | 0,563 · 73 % | 0,626 · 76 % |

**Cómo leer el κ.** Las repeticiones ocultas no se corrigieron, y ahora coinciden más con la primera
pasada corregida. Es un indicio independiente de que la corrección va en la dirección correcta.

**Qué declarar en la tesis.**
- La corrección es automática y sin un segundo evaluador.
- Elegir «conservar el defecto visto» en los empates es un supuesto.
- El ΔF1 de M1 frente a M0 es +0,013 (IC 95 % [−0,093; +0,121]): con 49 tomates no es significativo
  (outputs/piloto_v3_cv/REPORTE_CV.md).

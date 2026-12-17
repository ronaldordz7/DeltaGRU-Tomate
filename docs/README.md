# Documentación

| Documento | Para quién | Contenido |
|---|---|---|
| [00_metodologia_crisp_dm.md](00_metodologia_crisp_dm.md) | autores, asesor | Fases de CRISP-DM ↔ objetivos específicos ↔ código |
| [01_seleccion_de_modelos.md](01_seleccion_de_modelos.md) | autores, asesor | Modelos preentrenados elegidos, alternativas y referencias para citar |
| [02_protocolo_de_datos.md](02_protocolo_de_datos.md) | **quien graba el dataset** | Cómo nombrar las fotos, llenar los CSV y etiquetar |
| [03_arquitectura.md](03_arquitectura.md) | autores, jurado | Ecuaciones de la tesis ↔ código |
| [04_ejecucion.md](04_ejecucion.md) | autores | Comandos, etapas, carpeta de resultados |
| [07_guia_etiquetado.md](07_guia_etiquetado.md) | evaluadores, autores | Reetiquetado por madurez y defectos (clase derivada), sugerencias, número del tomate tapado y leído |
| [08_clasificador_calidad.md](08_clasificador_calidad.md) | autores, docente | Clasificador de la calidad actual: uso, resultados, abstención y variantes comparadas |

Flujo general:

```
grabación (02) ─► validate ─► segment ─► finetune ─► features ─► train M0/M1 ×5 semillas
                                                                   │
                         REPORTE.md ◄─ fefo ◄─ stats (ΔF1, κ) ◄─ evaluate
```

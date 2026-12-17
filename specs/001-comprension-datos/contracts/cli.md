# Contrato: comandos

Todos aceptan `--config <yaml>` y `--set clave=valor …` (ver `src/tomate/cli.py`).

Convención de idioma: las opciones y sus valores son identificadores en inglés (`--dataset public`),
mientras que las carpetas y los documentos de salida van en español (`publicos_<fecha>/`, `anexo.pdf`),
según la constitución (Restricciones técnicas y de documentación).

## `tomate validate`

Valida `paths.manifest` + `paths.tomatoes` + `paths.raw_dir`.

| Salida | Ruta |
|---|---|
| Reporte Markdown | `outputs/<run_name>/dataset/validacion.md` |
| Reporte PDF | `outputs/<run_name>/dataset/validacion.pdf` |
| Resumen | `outputs/<run_name>/dataset/validacion.json` (`n_errores`, `n_advertencias`, `muestras_utiles`, `muestras_perdidas`) |

Código de salida: `0` sin errores, `1` con errores (las advertencias no cambian el código).

## `tomate eda`

```
tomate eda [--dataset losbetos|public|all] [--anexo-losbetos A] [--anexo-public B]
```

| Opción | Por defecto | Efecto |
|---|---|---|
| `--dataset` | `all` | qué anexo(s) generar; `all` omite con aviso el que no tenga datos |
| `--anexo-losbetos` | `A` | letra de numeración del anexo de Los Betos |
| `--anexo-public` | `B` | letra de numeración del anexo de los públicos |

Salidas: ver [eda-outputs.md](eda-outputs.md). Código de salida `0`; `1` si el dataset de Los
Betos tiene errores de validación (el anexo A no se genera; el B sí).

## `tomate download-public` (modificación)

Además de las imágenes, escribe `data/public/<dataset>/source.json` con la URL de Hugging Face,
la licencia declarada en la ficha del dataset y la fecha de descarga.

"""Reporte de validación del dataset en Markdown, PDF y JSON (spec 001, US1, FR-009).

Pensado para quien graba y para el asesor: se lee sin herramientas técnicas. Contiene el resumen,
los errores (bloquean el entrenamiento), las advertencias (datos que se excluyen), la distribución
de categorías y las muestras que aporta cada tomate. Salidas (contracts/cli.md):

    outputs/<run_name>/dataset/validacion.md
    outputs/<run_name>/dataset/validacion.pdf
    outputs/<run_name>/dataset/validacion.json   (n_errores, n_advertencias, muestras_utiles, muestras_perdidas, …)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .eda.document import AnnexDocument
from .eda.figures import CLASS_NAMES
from .manifest import CODES, ERROR, WARNING, Validation
from .utils import write_json

MAX_DETAIL = 300  # filas de detalle por severidad en MD/PDF; la lista completa va en el JSON


def cut_date(v: Validation) -> str | None:
    dates = pd.to_datetime(v.manifest.get("fecha_hora", pd.Series(dtype=str)), errors="coerce", format="mixed")
    return None if dates.dropna().empty else f"{dates.max():%Y-%m-%d}"


def summary(v: Validation) -> dict:
    rep = v.report
    counts = v.captures["label"].value_counts() if len(v.captures) else pd.Series(dtype=int)
    by_code = rep.findings_frame().groupby(["severidad", "codigo"]).size()
    return {
        "fecha_corte": cut_date(v),
        "apto_para_entrenar": rep.n_errors == 0 and not (len(v.captures) and (v.captures["label"] < 0).any()),
        "n_imagenes": rep.n_images,
        "n_tomates": rep.n_tomatoes,
        "n_capturas": rep.n_captures,
        "capturas_sin_etiqueta": int((v.captures["label"] < 0).sum()) if len(v.captures) else 0,
        "n_errores": rep.n_errors,
        "n_advertencias": rep.n_warnings,
        "muestras_utiles": int(v.samples["muestras_utiles"].sum()) if len(v.samples) else 0,
        "muestras_perdidas": int(v.samples["muestras_perdidas"].sum()) if len(v.samples) else 0,
        "tomates_sin_muestras": int((v.samples["muestras_utiles"] == 0).sum()) if len(v.samples) else 0,
        "categorias": {name: int(counts.get(i, 0)) for i, name in enumerate(v.classes)},
        "hallazgos_por_codigo": {f"{sev}:{code}": int(n) for (sev, code), n in by_code.items()},
        "datos": v.paths,
        "hallazgos": [f.to_dict() for f in rep.findings],
    }


def build_document(v: Validation) -> AnnexDocument:
    rep, s = v.report, summary(v)
    doc = AnnexDocument("", "Reporte de validación del dataset")
    corte = f" Fecha de la última foto: {s['fecha_corte']}." if s["fecha_corte"] else ""
    doc.paragraph(f"Datos revisados: `{v.paths['manifest']}`, `{v.paths['tomatoes']}` y la carpeta de fotos "
                  f"`{v.paths['raw_dir']}`.{corte} La validación no modifica ningún archivo original.")

    # 1. Resumen
    doc.heading(1, "1. Resumen")
    if rep.n_errors:
        doc.paragraph(f"**Resultado: el dataset todavía no se puede usar para entrenar.** Hay {rep.n_errors} errores que "
                      "se deben corregir (sección 2). Las advertencias (sección 3) no bloquean, pero indican datos que se excluyen.")
    elif s["capturas_sin_etiqueta"]:
        doc.paragraph("**Resultado: la estructura del dataset cumple el protocolo, pero falta etiquetarlo.** Las "
                      "advertencias (sección 3) indican datos que se excluyen.")
    else:
        doc.paragraph("**Resultado: el dataset cumple el protocolo y se puede usar para entrenar.** Las advertencias "
                      "(sección 3) indican datos que se excluyen.")
    indicators = {
        "Imágenes": s["n_imagenes"],
        "Tomates (unidades independientes)": s["n_tomates"],
        "Capturas válidas (vistas A y B)": s["n_capturas"],
        "Errores": s["n_errores"],
        "Advertencias": s["n_advertencias"],
        "Muestras útiles para el modelo": s["muestras_utiles"],
        "Muestras perdidas por días faltantes": s["muestras_perdidas"],
        "Tomates que no aportan muestras": s["tomates_sin_muestras"],
    }
    if s["capturas_sin_etiqueta"]:
        indicators["Capturas pendientes de etiquetar"] = s["capturas_sin_etiqueta"]
        doc.paragraph(f"Hay {s['capturas_sin_etiqueta']} capturas pendientes de etiquetar: el dataset tiene la "
                      "estructura correcta, pero no se puede entrenar hasta etiquetarlas (`tomate label-page`).")
    doc.table("Resumen de la validación", pd.DataFrame({"Indicador": list(indicators), "Valor": list(indicators.values())}), note="Una muestra usa tres capturas seguidas (t−48, t−24, t), la captura de ingreso y la etiqueta de la captura "
             "siguiente (t+24); por eso un tomate con n capturas seguidas aporta n − 3 muestras.")

    # 2 y 3. Errores y advertencias
    for number, sev, name, intro in [
        (2, ERROR, "Errores", "Los errores bloquean el entrenamiento: hay que corregirlos en las tablas o en las fotos y volver a validar."),
        (3, WARNING, "Advertencias", "Las advertencias no bloquean: el dato afectado se excluye y la validación continúa."),
    ]:
        doc.heading(1, f"{number}. {name}")
        doc.paragraph(intro)
        _findings_section(doc, v, sev, name.lower())

    # 4. Categorías
    doc.heading(1, "4. Distribución de categorías")
    total = max(sum(s["categorias"].values()), 1)
    doc.table("Capturas válidas por categoría de calidad externa", pd.DataFrame({
        "Categoría": [CLASS_NAMES.get(c, c) for c in s["categorias"]],
        "Capturas": list(s["categorias"].values()),
        "%": [100 * n / total for n in s["categorias"].values()],
    }), note="Categoría de la captura: la más deteriorada de las vistas A y B.")

    # 5. Muestras
    doc.heading(1, "5. Muestras por tomate")
    doc.paragraph("Muestras útiles: ventanas completas con su etiqueta a t+24. Muestras perdidas: las que el tomate "
                  "aportaría si no le faltara ningún día entre su primera y su última captura.")
    samples = v.samples.rename(columns={"tomate_id": "Tomate", "capturas": "Capturas válidas", "k_max": "Último día (k)",
                                        "muestras_utiles": "Muestras útiles", "muestras_perdidas": "Muestras perdidas"})
    doc.table("Capturas y muestras por tomate", samples, note="k = días desde la captura de ingreso (k = 0).")
    return doc


def _findings_section(doc: AnnexDocument, v: Validation, sev: str, word: str) -> None:
    df = v.report.findings_frame()
    df = df[df["severidad"] == sev]
    if df.empty:
        doc.paragraph(f"No se encontraron {word}.")
        return
    order = {c: i for i, c in enumerate(CODES)}
    counts = df.groupby("codigo").size().reset_index(name="Casos")
    counts = counts.sort_values("codigo", key=lambda s: s.map(order)).reset_index(drop=True)
    counts.insert(1, "Descripción", counts["codigo"].map(CODES))
    doc.table(f"{word.capitalize()} por tipo", counts.rename(columns={"codigo": "Código"}))
    detail = df.sort_values(["codigo", "tomate_id", "fila"], key=lambda s: s.map(order) if s.name == "codigo" else s,
                            na_position="first", kind="stable")
    shown = detail.head(MAX_DETAIL)
    note = "Fila: número de fila en el CSV (la fila 1 es el encabezado)."
    if len(detail) > MAX_DETAIL:
        note += f" Se muestran los primeros {MAX_DETAIL} de {len(detail)}; la lista completa está en validacion.json."
    doc.table(f"Detalle de {word}", pd.DataFrame({
        "Código": shown["codigo"], "Tomate": shown["tomate_id"], "Tabla": shown["tabla"],
        "Fila": shown["fila"].astype("Int64"), "Detalle": shown["mensaje"],
    }), note=note)


def write_validation_report(v: Validation, out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = build_document(v)
    md = doc.write_markdown(out_dir / "validacion.md")
    pdf = doc.write_pdf(out_dir / "validacion.pdf")
    js = out_dir / "validacion.json"
    write_json(summary(v), js)
    return [md, pdf, js]

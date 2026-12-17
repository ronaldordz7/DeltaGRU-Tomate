"""Organización del inventario revisado con el formato del protocolo (spec 002, US2, FR-008).

    tomate organize [--inventario data/organizacion/inventario.csv]

Por cada fila no excluida del inventario copia la foto (nunca la mueve ni la modifica) a

    paths.raw_dir/<tomate>/<tomate>_<vista>_<AAAAMMDD>-<HHMM>.jpg

y escribe `paths.manifest` (etiquetas vacías o las ya existentes) y `paths.tomatoes` (conserva lote,
variedad y fechas de uso y descarte ya cargadas; si falta, la fecha de ingreso es la de la primera
foto). Guarda `correspondencia.csv` (archivo de origen → archivo del dataset) y valida el resultado.

El inventario puede venir editado en Excel: se aceptan «,» o «;», UTF-8 o Windows-1252, fechas
dd/mm/aaaa, «sí/si/x/1» en `excluir`, IDs como «5» o «t5» (→ T005) y vistas en minúscula.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import pandas as pd

from .manifest import LABEL_COLUMNS, MANIFEST_COLUMNS, TOMATO_COLUMNS, validate_dataset
from .utils import LOG, run_dir

TRUE_WORDS = {"si", "sí", "s", "x", "1", "true", "yes", "y", "excluir"}


def read_table_any(path: str | Path) -> pd.DataFrame:
    """Lee un CSV guardado por este programa o por Excel (separador y codificación automáticos)."""
    last = None
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=enc) as f:
                header = f.readline()
            sep = None if any(c in header for c in ",;\t") else ","  # una sola columna: no hay qué adivinar
            df = pd.read_csv(path, sep=sep, engine="python", dtype=str, keep_default_na=False, encoding=enc)
            df.columns = [str(c).strip().lower() for c in df.columns]
            return df.apply(lambda s: s.str.strip())
        except UnicodeDecodeError as exc:
            last = exc
    raise last  # pragma: no cover


def normalize_tomato_id(value: str, cfg) -> str:
    v = str(value).strip()
    m = re.fullmatch(r"(?i)(?:t|tomate)?\s*0*(\d{1,6})", v)
    if m:
        return f"{cfg.ingest.id_prefix}{int(m.group(1)):0{cfg.ingest.id_digits}d}"
    return v.upper()


def _parse_when(value: str) -> pd.Timestamp | None:
    value = str(value).strip()
    if not value:
        return None
    try:
        when = pd.to_datetime(value, dayfirst="/" in value, format="mixed")
    except (ValueError, TypeError):
        return None
    return None if pd.isna(when) else when


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plan(cfg, inv: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Filas a copiar ya normalizadas, o la lista de problemas (con número de fila del CSV)."""
    problems, rows = [], []
    for i, r in inv.iterrows():
        fila = i + 2
        if str(r.get("excluir", "")).strip().lower() in TRUE_WORDS:
            continue
        tid = normalize_tomato_id(r.get("tomate_id", ""), cfg) if str(r.get("tomate_id", "")).strip() else ""
        view = str(r.get("vista", "")).strip().upper()
        when = _parse_when(r.get("fecha_hora", ""))
        src = Path(str(r.get("archivo_origen", "")))
        if not tid:
            problems.append(f"fila {fila}: falta tomate_id (o marca la fila en «excluir»).")
        if view not in set(cfg.ingest.views_order):
            problems.append(f"fila {fila}: vista '{r.get('vista', '')}' no válida (usa {', '.join(cfg.ingest.views_order)}).")
        if when is None:
            problems.append(f"fila {fila}: fecha_hora '{r.get('fecha_hora', '')}' no se puede interpretar.")
        if not src.is_file():
            problems.append(f"fila {fila}: no existe el archivo {src}.")
        rows.append({"fila": fila, "tomate_id": tid, "vista": view, "fecha_hora": when, "origen": src})
    return pd.DataFrame(rows), problems


def organize(cfg, inventory_path: str | Path | None = None) -> dict:
    inventory_path = Path(inventory_path or Path(cfg.ingest.work_dir) / "inventario.csv")
    inv = read_table_any(inventory_path)
    missing = [c for c in ("tomate_id", "vista", "fecha_hora", "archivo_origen") if c not in inv.columns]
    if missing:
        raise ValueError(f"Faltan columnas en {inventory_path}: {', '.join(missing)}.")
    plan, problems = _plan(cfg, inv)
    if problems:  # no se copia ni se escribe nada hasta que el inventario esté completo
        raise ValueError("El inventario tiene problemas; corrígelos y vuelve a ejecutar:\n- " + "\n- ".join(problems))
    if plan.empty:
        raise ValueError("El inventario no tiene filas para organizar.")

    raw = Path(cfg.paths.raw_dir)
    manifest_path, tomatoes_path = Path(cfg.paths.manifest), Path(cfg.paths.tomatoes)
    work = Path(cfg.ingest.work_dir)

    # Etiquetas ya cargadas en una organización anterior (por archivo de origen)
    previous_labels: dict[str, dict] = {}
    corr_path = work / "correspondencia.csv"
    if manifest_path.exists() and corr_path.exists():
        old_m = read_table_any(manifest_path).set_index("archivo")
        for _, c in read_table_any(corr_path).iterrows():
            if c["archivo"] in old_m.index:
                previous_labels[c["archivo_origen"]] = old_m.loc[c["archivo"], LABEL_COLUMNS].to_dict()

    plan = plan.sort_values(["tomate_id", "fecha_hora", "vista"], kind="stable")
    used: set[str] = set()
    manifest_rows, corr_rows = [], []
    copied = skipped = 0
    for _, r in plan.iterrows():
        ext = r["origen"].suffix.lower().replace(".jpeg", ".jpg")
        base = f"{r['tomate_id']}/{r['tomate_id']}_{r['vista']}_{r['fecha_hora']:%Y%m%d-%H%M}"
        rel, n = f"{base}{ext}", 1
        while rel in used or ((raw / rel).exists() and _sha(raw / rel) != _sha(r["origen"])):
            n += 1
            rel = f"{base}-{n}{ext}"
        used.add(rel)
        dest = raw / rel
        if dest.exists():
            skipped += 1
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r["origen"], dest)
            copied += 1
        labels = previous_labels.get(r["origen"].as_posix(), {c: "" for c in LABEL_COLUMNS})
        manifest_rows.append({"tomate_id": r["tomate_id"], "fecha_hora": f"{r['fecha_hora']:%Y-%m-%d %H:%M}",
                              "vista": r["vista"], "archivo": rel, **labels})
        corr_rows.append({"archivo_origen": r["origen"].as_posix(), "archivo": rel, "fila_inventario": r["fila"]})

    manifest = pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS)
    first_photo = plan.groupby("tomate_id")["fecha_hora"].min()
    tomatoes = _merge_tomatoes(tomatoes_path, first_photo)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    tomatoes.to_csv(tomatoes_path, index=False)
    work.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(corr_rows).to_csv(corr_path, index=False, encoding="utf-8-sig")

    in_manifest = {Path(p).as_posix() for p in manifest["archivo"]}
    orphans = [p for p in raw.rglob("*") if p.is_file() and p.relative_to(raw).as_posix() not in in_manifest]
    if orphans:
        LOG.warning("%d archivos de %s no están en el manifiesto (quedaron de una organización anterior).", len(orphans), raw)

    from .validation_report import summary as validation_summary
    from .validation_report import write_validation_report

    v = validate_dataset(cfg, require_labels=False)
    report = write_validation_report(v, run_dir(cfg) / "dataset")
    s = validation_summary(v)
    LOG.info("%d fotos copiadas (%d ya estaban), %d tomates. Validación: %d errores, %d advertencias, %d muestras "
             "útiles. Reporte: %s", copied, skipped, manifest["tomate_id"].nunique(), s["n_errores"],
             s["n_advertencias"], s["muestras_utiles"], report[1])
    return {"manifest": manifest_path, "tomatoes": tomatoes_path, "correspondencia": corr_path, "copiadas": copied,
            "ya_estaban": skipped, "huerfanos": len(orphans), "validacion": s, "reporte": report[1], "ok": v.ok}


def _merge_tomatoes(path: Path, first_photo: pd.Series) -> pd.DataFrame:
    """tomatoes.csv con los tomates del manifiesto; conserva lo ya cargado a mano."""
    old = read_table_any(path) if path.exists() else pd.DataFrame(columns=TOMATO_COLUMNS)
    for c in TOMATO_COLUMNS:
        if c not in old.columns:
            old[c] = ""
    old = old.set_index("tomate_id")
    rows = []
    for tid, first in first_photo.items():
        row = old.loc[tid].to_dict() if tid in old.index else {c: "" for c in TOMATO_COLUMNS if c != "tomate_id"}
        if not str(row.get("fecha_ingreso", "")).strip():
            row["fecha_ingreso"] = f"{first:%Y-%m-%d %H:%M}"
        rows.append({"tomate_id": tid, **{c: row.get(c, "") for c in TOMATO_COLUMNS if c != "tomate_id"}})
    # tomates anteriores sin fotos: se conservan solo si tienen datos cargados a mano
    for tid, row in old.iterrows():
        if tid not in first_photo.index and any(str(row.get(c, "")).strip() for c in ("lote", "variedad", "fecha_uso", "fecha_descarte")):
            rows.append({"tomate_id": tid, **{c: row.get(c, "") for c in TOMATO_COLUMNS if c != "tomate_id"}})
    return pd.DataFrame(rows, columns=TOMATO_COLUMNS)

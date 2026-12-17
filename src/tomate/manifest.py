"""Lectura y validación del manifiesto de imágenes y de la tabla de tomates (spec 001, US1).

Formato (ver docs/02_protocolo_de_datos.md y specs/001-comprension-datos/data-model.md):

manifest.csv  -> una fila por IMAGEN
    tomate_id, fecha_hora, vista, archivo, etiqueta_ev1, etiqueta_ev2, etiqueta
tomatoes.csv  -> una fila por TOMATE
    tomate_id, lote, variedad, fecha_ingreso, fecha_uso, fecha_descarte

El resultado principal es la tabla de CAPTURAS: una fila por (tomate, captura k) con las rutas de
las vistas A y B y la categoría de calidad externa. Cada problema encontrado es un `Finding` con
severidad (error: bloquea el entrenamiento; advertencia: se excluyen datos y se continúa, FR-004),
código, tomate, archivo y fila del CSV. Los archivos originales nunca se modifican (FR-007).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import LOG

MANIFEST_COLUMNS = ["tomate_id", "fecha_hora", "vista", "archivo", "etiqueta_ev1", "etiqueta_ev2", "etiqueta"]
TOMATO_COLUMNS = ["tomate_id", "lote", "variedad", "fecha_ingreso", "fecha_uso", "fecha_descarte"]
LABEL_COLUMNS = ["etiqueta_ev1", "etiqueta_ev2", "etiqueta"]
VIEWS = ("A", "B")
ERROR, WARNING = "error", "advertencia"

# Descripción de cada código para el reporte (en el orden en que se presentan).
CODES = {
    # errores (FR-004)
    "TABLA_INEXISTENTE": "No se encontró la tabla",
    "COLUMNAS_FALTANTES": "Faltan columnas obligatorias en la tabla",
    "TABLA_VACIA": "La tabla no tiene filas",
    "TOMATE_ID_VACIO": "Fila sin tomate_id",
    "TOMATE_DUPLICADO": "tomate_id repetido en tomatoes.csv",
    "FECHA_INVALIDA": "Fecha u hora que no se puede interpretar",
    "INGRESO_FALTANTE": "Tomate sin fecha de ingreso",
    "VISTA_INVALIDA": "Vista distinta de A o B",
    "ETIQUETA_INVALIDA": "Etiqueta que no es una categoría válida",
    "ARCHIVO_INEXISTENTE": "La foto no existe en la carpeta de imágenes",
    "ARCHIVO_ILEGIBLE": "La foto existe, pero no se puede abrir",
    "INGRESO_SIN_CAPTURA": "Falta la captura de ingreso (z₀) del tomate",
    # advertencias
    "TOMATE_DESCONOCIDO": "Tomate del manifiesto sin fila en tomatoes.csv",
    "TOMATE_SIN_IMAGENES": "Tomate de tomatoes.csv sin imágenes",
    "FECHAS_INCOHERENTES": "Fechas de uso o descarte incoherentes",
    "FUERA_DE_HORARIO": "Foto fuera de la tolerancia de ±2 h; se excluye",
    "IMAGEN_DUPLICADA": "Más de una foto del mismo tomate, vista y día; se usa la primera",
    "VISTA_FALTANTE": "Captura sin una de las dos vistas; se excluye",
    "IMAGEN_EXCLUIDA": "Imagen marcada como no válida al etiquetar (etiqueta «excluir»); se excluye",
    "VISTA_UNICA":"Captura con una sola vista; se usa esa vista para las dos (data.single_view)",
    "SIN_ETIQUETA": "Captura sin etiqueta; se excluye",
    "DISCREPANCIA_EVALUADORES": "Evaluadores en desacuerdo sin etiqueta final; se usa la más deteriorada",
    "VISTAS_DISCREPAN": "Vistas A y B con etiquetas distintas; se usa la más deteriorada",
    "CAPTURAS_FALTANTES": "Días sin captura; las ventanas que los incluyen se excluyen",
}


@dataclass
class Finding:
    severidad: str  # error | advertencia
    codigo: str
    mensaje: str
    tomate_id: str | None = None
    archivo: str | None = None
    fila: int | None = None  # fila del CSV contando el encabezado como fila 1
    tabla: str | None = None  # manifest.csv | tomatoes.csv

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ValidationReport:
    n_images: int = 0
    n_tomatoes: int = 0
    n_captures: int = 0
    findings: list[Finding] = field(default_factory=list)

    def add(self, severidad: str, codigo: str, mensaje: str, **where) -> Finding:
        assert codigo in CODES, codigo
        f = Finding(severidad, codigo, mensaje, **{k: _clean(v) for k, v in where.items()})
        self.findings.append(f)
        return f

    def error(self, codigo: str, mensaje: str, **where) -> Finding:
        return self.add(ERROR, codigo, mensaje, **where)

    def warning(self, codigo: str, mensaje: str, **where) -> Finding:
        return self.add(WARNING, codigo, mensaje, **where)

    @property
    def errors(self) -> list[str]:
        return [f.mensaje for f in self.findings if f.severidad == ERROR]

    @property
    def warnings(self) -> list[str]:
        return [f.mensaje for f in self.findings if f.severidad == WARNING]

    @property
    def n_errors(self) -> int:
        return len(self.errors)

    @property
    def n_warnings(self) -> int:
        return len(self.warnings)

    def findings_frame(self) -> pd.DataFrame:
        cols = list(Finding.__dataclass_fields__)
        return pd.DataFrame([f.to_dict() for f in self.findings], columns=cols)


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _row_of(row) -> int | None:
    return _clean(row.get("_fila")) if hasattr(row, "get") else None


def normalize_label(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower().str.replace(" ", "_").replace("", pd.NA)


def _label_to_index(series: pd.Series, classes: list[str]) -> pd.Series:
    mapping = {name: i for i, name in enumerate(classes)}
    return normalize_label(series).map(mapping).astype("float")


# ---------------------------------------------------------------------------------------------
# Lectura de las tablas (FR-001)
# ---------------------------------------------------------------------------------------------
def _read_csv(path: str | Path, columns: list[str], rep: ValidationReport) -> pd.DataFrame | None:
    path = Path(path)
    name = path.name
    if not path.exists():
        rep.error("TABLA_INEXISTENTE", f"No existe {path}.", tabla=name)
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        rep.error("COLUMNAS_FALTANTES", f"Faltan las columnas {', '.join(missing)} en {name}.", tabla=name)
        return None
    if df.empty:
        rep.error("TABLA_VACIA", f"{name} no tiene filas.", tabla=name)
        return None
    df = df.apply(lambda s: s.str.strip())
    df = df.replace("", np.nan)
    df.insert(0, "_fila", np.arange(len(df)) + 2)
    return df


def _parse_dates(df: pd.DataFrame, col: str) -> tuple[pd.Series, pd.Series]:
    """Devuelve (fechas, máscara de valores no vacíos que no se pudieron interpretar)."""
    parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
    bad = df[col].notna() & parsed.isna()
    return parsed, bad


def read_tables(manifest_path, tomatoes_path, rep: ValidationReport) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Lee y valida las dos tablas. Devuelve None en la tabla que no se pudo usar (con su error)."""
    manifest = _read_csv(manifest_path, MANIFEST_COLUMNS, rep)
    tomatoes = _read_csv(tomatoes_path, TOMATO_COLUMNS, rep)
    if manifest is not None:
        empty_id = manifest["tomate_id"].isna()
        for _, r in manifest[empty_id].iterrows():
            rep.error("TOMATE_ID_VACIO", f"Fila {r['_fila']} de manifest.csv sin tomate_id.", fila=r["_fila"],
                      archivo=r["archivo"], tabla="manifest.csv")
        manifest = manifest[~empty_id].copy()
    if tomatoes is not None:
        tomatoes = _check_tomatoes(tomatoes, rep)
    return manifest, tomatoes


def _check_tomatoes(t: pd.DataFrame, rep: ValidationReport) -> pd.DataFrame:
    """Reglas de data-model.md, Tomate (T018)."""
    where = {"tabla": "tomatoes.csv"}
    for _, r in t[t["tomate_id"].isna()].iterrows():
        rep.error("TOMATE_ID_VACIO", f"Fila {r['_fila']} de tomatoes.csv sin tomate_id.", fila=r["_fila"], **where)
    t = t[t["tomate_id"].notna()].copy()
    for tid, g in t.groupby("tomate_id"):
        if len(g) > 1:
            rep.error("TOMATE_DUPLICADO", f"El tomate {tid} aparece {len(g)} veces en tomatoes.csv (filas {', '.join(map(str, g['_fila']))}).",
                      tomate_id=tid, fila=int(g["_fila"].iloc[1]), **where)
    for col in ("fecha_ingreso", "fecha_uso", "fecha_descarte"):
        parsed, bad = _parse_dates(t, col)
        for _, r in t[bad].iterrows():
            rep.error("FECHA_INVALIDA", f"Tomate {r['tomate_id']}: {col} '{r[col]}' no es una fecha válida (fila {r['_fila']}).",
                      tomate_id=r["tomate_id"], fila=r["_fila"], **where)
        t[col] = parsed
    for _, r in t[t["fecha_ingreso"].isna()].iterrows():
        rep.error("INGRESO_FALTANTE", f"Tomate {r['tomate_id']}: falta la fecha de ingreso (fila {r['_fila']}).",
                  tomate_id=r["tomate_id"], fila=r["_fila"], **where)
    entry_day = t["fecha_ingreso"].dt.normalize()
    for col in ("fecha_uso", "fecha_descarte"):
        early = t[col].notna() & entry_day.notna() & (t[col].dt.normalize() < entry_day)
        for _, r in t[early].iterrows():
            rep.warning("FECHAS_INCOHERENTES", f"Tomate {r['tomate_id']}: {col} ({r[col]:%Y-%m-%d}) es anterior al ingreso "
                        f"({r['fecha_ingreso']:%Y-%m-%d}) (fila {r['_fila']}).", tomate_id=r["tomate_id"], fila=r["_fila"], **where)
    both = t["fecha_uso"].notna() & t["fecha_descarte"].notna()
    for _, r in t[both].iterrows():
        rep.warning("FECHAS_INCOHERENTES", f"Tomate {r['tomate_id']}: tiene fecha de uso y de descarte; son excluyentes (fila {r['_fila']}).",
                    tomate_id=r["tomate_id"], fila=r["_fila"], **where)
    return t.drop_duplicates("tomate_id", keep="first")


def load_tables(manifest_path: str | Path, tomatoes_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lectura estricta para los pasos que solo necesitan las tablas (p. ej. `segment`)."""
    rep = ValidationReport()
    manifest, tomatoes = read_tables(manifest_path, tomatoes_path, rep)
    if manifest is None or tomatoes is None:
        raise ValueError("; ".join(rep.errors))
    manifest["fecha_hora"] = pd.to_datetime(manifest["fecha_hora"], errors="coerce", format="mixed")
    return manifest, tomatoes


# ---------------------------------------------------------------------------------------------
# Imágenes (T017)
# ---------------------------------------------------------------------------------------------
def check_files(manifest: pd.DataFrame, raw_dir: str | Path, rep: ValidationReport) -> None:
    """Cada archivo del manifiesto debe existir en raw_dir y poder abrirse (solo lectura)."""
    from PIL import Image

    raw_dir = Path(raw_dir)
    for _, r in manifest.drop_duplicates("archivo").iterrows():
        if pd.isna(r["archivo"]):
            continue
        path = raw_dir / str(r["archivo"])
        where = {"tomate_id": r["tomate_id"], "archivo": r["archivo"], "fila": _row_of(r), "tabla": "manifest.csv"}
        if not path.is_file():
            rep.error("ARCHIVO_INEXISTENTE", f"No existe la foto {path} (tomate {r['tomate_id']}, fila {_row_of(r)}).", **where)
            continue
        try:
            with Image.open(path) as im:
                im.verify()
        except Exception as exc:  # noqa: BLE001 - cualquier fallo de lectura es el mismo hallazgo
            rep.error("ARCHIVO_ILEGIBLE", f"No se puede abrir {path}: {exc}.", **where)


# ---------------------------------------------------------------------------------------------
# Capturas (FR-002, FR-003, FR-005; T019)
# ---------------------------------------------------------------------------------------------
CAPTURE_COLUMNS = ["tomate_id", "k", "fecha_hora", "offset_h", "path_A", "path_B", "label", "unfit", "label_ev1", "label_ev2"]


def build_captures(
    manifest: pd.DataFrame,
    classes: list[str],
    interval_h: float = 24.0,
    tolerance_h: float = 2.0,
    tomatoes: pd.DataFrame | None = None,
    rep: ValidationReport | None = None,
    require_label: bool = True,
    index_mode: str = "horas",
    single_view: bool = False,
    require_entry: bool = True,
    class_map: dict | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Agrupa las imágenes en capturas (tomate, k) y valida el protocolo.

    index_mode="horas" (protocolo de la tesis): k = round(h / 24), con h = horas desde la primera
    foto del tomate (k = 0 es el ingreso, z₀). Una imagen con |h − 24k| > tolerance_h se excluye
    (advertencia). Si se da `tomatoes`, la primera foto debe ser del mismo día calendario que
    `fecha_ingreso` (error si no).
    index_mode="ronda" (lote piloto sin hora de captura): las fotos de todo el lote se agrupan en
    rondas (una ronda nueva cuando pasan más de interval_h / 2 sin fotos) y k = n.º de ronda desde
    la ronda de ingreso del tomate (la de `fecha_ingreso` si se da `tomatoes`; si no, la de su
    primera foto); no se evalúa la tolerancia horaria.
    require_entry=False (lote piloto): un tomate sin captura de ingreso válida es una advertencia
    en lugar de un error; no aporta muestras (las ventanas necesitan k = 0), pero sus otras
    capturas se conservan. El intervalo real entre rondas
    no es constante: los resultados no son comparables con los del protocolo.
    single_view=True: una captura con una sola vista se conserva usando esa vista para A y B
    (advertencia VISTA_UNICA) en lugar de excluirse.
    class_map: agrupa categorías antes de indexarlas, p. ej. {uso_prioritario: usar_pronto,
    no_apta: usar_pronto} con classes = [optima, usar_pronto] (piloto de dos clases).
    Etiqueta de cada imagen: final → consenso de los evaluadores → la más deteriorada (advertencia).
    Etiqueta de la captura: la más deteriorada de las dos vistas (advertencia si difieren).
    Con require_label=False (dataset recién organizado, aún sin etiquetar, spec 002) las capturas
    sin etiqueta se conservan con label = -1, sin advertencia.
    """
    rep = rep if rep is not None else ValidationReport()
    df = manifest.copy()
    if "_fila" not in df:
        df["_fila"] = np.nan
    rep.n_images = rep.n_images or len(df)
    rep.n_tomatoes = rep.n_tomatoes or df["tomate_id"].nunique()

    def where(r) -> dict:
        return {"tomate_id": r["tomate_id"], "archivo": r["archivo"], "fila": _row_of(r), "tabla": "manifest.csv"}

    def at_row(r) -> str:
        return f" (fila {_row_of(r)})" if _row_of(r) else ""

    # Fecha y hora
    raw_dates = df["fecha_hora"]
    df["fecha_hora"] = pd.to_datetime(raw_dates, errors="coerce", format="mixed")
    for idx, r in df[df["fecha_hora"].isna()].iterrows():
        rep.error("FECHA_INVALIDA", f"Fecha y hora '{raw_dates.loc[idx]}' no válida en {r['archivo']}{at_row(r)}.", **where(r))
    df = df[df["fecha_hora"].notna()]

    # Vista
    df["vista"] = df["vista"].astype("string").str.strip().str.upper()
    bad_view = ~df["vista"].isin(VIEWS)
    for _, r in df[bad_view].iterrows():
        rep.error("VISTA_INVALIDA", f"Vista inválida '{r['vista']}' en {r['archivo']}{at_row(r)} (válidas: A, B).", **where(r))
    df = df[~bad_view]

    # Imágenes no válidas (etiqueta «excluir» en la etiqueta final o, sin final, en la de algún evaluador)
    def _is_excl(col):
        return normalize_label(df[col]).fillna("").eq("excluir") if col in df else pd.Series(False, index=df.index)
    final_set = normalize_label(df["etiqueta"]).fillna("").ne("")
    excluded = _is_excl("etiqueta") | (~final_set & (_is_excl("etiqueta_ev1") | _is_excl("etiqueta_ev2")))
    for _, r in df[excluded].iterrows():
        rep.warning("IMAGEN_EXCLUIDA", f"Tomate {r['tomate_id']}: {r['archivo']}{at_row(r)} se marcó como imagen no válida; "
                    "se excluye.", **where(r))
    df = df[~excluded]

    # «No apta» se guarda ANTES de agrupar clases: los días restantes (ecuación 12) se miden hasta
    # «no apta» aunque el clasificador use dos clases. Misma regla que la etiqueta: final; si no, la
    # más deteriorada de los evaluadores.
    def _norm(col):
        return normalize_label(df[col]).fillna("") if col in df else pd.Series("", index=df.index)
    final_lab, ev1_lab, ev2_lab = _norm("etiqueta"), _norm("etiqueta_ev1"), _norm("etiqueta_ev2")
    df["unfit"] = np.where(final_lab != "", final_lab == "no_apta", (ev1_lab == "no_apta") | (ev2_lab == "no_apta"))

    # Etiquetas (las tres columnas)
    if class_map:
        for col in LABEL_COLUMNS:
            df[col] = normalize_label(df[col]).replace({str(k): str(v) for k, v in dict(class_map).items()})
    for col in LABEL_COLUMNS:
        df[col + "_idx"] = _label_to_index(df[col], classes)
        bad = df[col].notna() & normalize_label(df[col]).notna() & df[col + "_idx"].isna()
        for _, r in df[bad].iterrows():
            rep.error("ETIQUETA_INVALIDA", f"{col} = '{r[col]}' no es válida en {r['archivo']}{at_row(r)} (válidas: {', '.join(classes)}).",
                      **where(r))
    no_final = df["etiqueta_idx"].isna()
    evals = df[["etiqueta_ev1_idx", "etiqueta_ev2_idx"]]
    df.loc[no_final, "etiqueta_idx"] = evals[no_final].max(axis=1)
    disagree = no_final & evals.notna().all(axis=1) & (df["etiqueta_ev1_idx"] != df["etiqueta_ev2_idx"])
    for _, r in df[disagree].iterrows():
        rep.warning("DISCREPANCIA_EVALUADORES", f"Tomate {r['tomate_id']}: {r['archivo']} sin etiqueta final y evaluadores en desacuerdo "
                    f"({r['etiqueta_ev1']} / {r['etiqueta_ev2']}); se usa la más deteriorada.", **where(r))

    entry = {}
    if tomatoes is not None and len(tomatoes):
        entry = {tid: d for tid, d in zip(tomatoes["tomate_id"], pd.to_datetime(tomatoes["fecha_ingreso"])) if pd.notna(d)}

    if index_mode not in ("horas", "ronda"):
        raise ValueError(f"data.capture_index = '{index_mode}' no es válido (horas | ronda).")
    entry_issue = rep.error if require_entry else rep.warning
    round_of: dict = {}
    if index_mode == "ronda" and len(df):
        times = np.sort(df["fecha_hora"].unique())
        gaps = np.diff(times) > np.timedelta64(int(interval_h * 1800), "s")  # > interval_h / 2
        rounds = np.concatenate([[0], np.cumsum(gaps)])
        round_of = dict(zip(times, rounds))

        def round_near(ts) -> int:  # ronda de un instante cualquiera (p. ej. la fecha de ingreso)
            return int(rounds[np.argmin(np.abs(times - np.datetime64(ts)))])

    rows = []
    for tid, g in df.groupby("tomate_id", sort=True):
        g = g.sort_values(["fecha_hora", "vista"], kind="stable")
        t0 = g["fecha_hora"].min()
        if tid in entry and t0.normalize() != entry[tid].normalize():
            entry_issue("INGRESO_SIN_CAPTURA", f"Tomate {tid}: la primera foto ({t0:%Y-%m-%d %H:%M}) no es del día de ingreso "
                        f"({entry[tid]:%Y-%m-%d}); falta la captura de ingreso z₀.", tomate_id=tid, tabla="manifest.csv")
        hours = (g["fecha_hora"] - t0).dt.total_seconds() / 3600.0
        if index_mode == "ronda":
            r = g["fecha_hora"].map(lambda t: round_of[np.datetime64(t)]).astype(int)
            base = round_near(entry[tid]) if tid in entry else int(r.min())
            k = r - base
            off = pd.Series(0.0, index=g.index)
        else:
            k = np.rint(hours / interval_h).astype(int)
            off = (hours - k * interval_h).abs()
        g = g.assign(k=np.asarray(k), offset_h=np.asarray(off))
        late = g["offset_h"] > tolerance_h + 1e-9
        for _, r in g[late].iterrows():
            off_txt = f"{r['offset_h']:.1f}".replace(".", ",")
            rep.warning("FUERA_DE_HORARIO", f"Tomate {tid}: {r['archivo']} está a {off_txt} h de la captura {r['k']} "
                        f"(> ±{tolerance_h:g} h); se excluye.", **where(r))
        g = g[~late]
        ks = []
        for kk, gk in g.groupby("k"):
            views = {}
            for view, gv in gk.groupby("vista"):
                for _, extra in gv.iloc[1:].iterrows():
                    rep.warning("IMAGEN_DUPLICADA", f"Tomate {tid}, captura {kk}, vista {view}: {len(gv)} fotos; se usa "
                                f"{gv.iloc[0]['archivo']} y se descarta {extra['archivo']}.", **where(extra))
                views[view] = gv.iloc[0]
            if set(views) != set(VIEWS):
                missing = ", ".join(sorted(set(VIEWS) - set(views)))
                present = next(iter(views.values()))
                if not single_view:
                    rep.warning("VISTA_FALTANTE", f"Tomate {tid}, captura {kk}: falta la vista {missing}; se excluye.", **where(present))
                    continue
                rep.warning("VISTA_UNICA", f"Tomate {tid}, captura {kk}: falta la vista {missing}; se usa {present['archivo']} "
                            "para las dos vistas.", **where(present))
                views = {v: present for v in VIEWS}
            labels = [views[v]["etiqueta_idx"] for v in VIEWS]
            unlabeled = any(pd.isna(x) for x in labels)
            if unlabeled and require_label:
                rep.warning("SIN_ETIQUETA", f"Tomate {tid}, captura {kk}: sin etiqueta; se excluye.", **where(views["A"]))
                continue
            if not unlabeled and labels[0] != labels[1]:
                rep.warning("VISTAS_DISCREPAN", f"Tomate {tid}, captura {kk}: la vista A es {classes[int(labels[0])]} y la B "
                            f"{classes[int(labels[1])]}; se usa la más deteriorada.", **where(views["A"]))
            ks.append(int(kk))
            rows.append({
                "tomate_id": tid,
                "k": int(kk),
                "fecha_hora": views["A"]["fecha_hora"],
                "offset_h": float(max(views["A"]["offset_h"], views["B"]["offset_h"])),
                "path_A": views["A"]["archivo"],
                "path_B": views["B"]["archivo"],
                "label": -1 if unlabeled else int(max(labels)),
                "unfit": bool(views["A"]["unfit"] or views["B"]["unfit"]) and not unlabeled,
                "label_ev1": views["A"]["etiqueta_ev1_idx"],
                "label_ev2": views["A"]["etiqueta_ev2_idx"],
            })
        gaps = sorted(set(range(min(ks), max(ks) + 1)) - set(ks)) if ks else []
        if gaps:
            days = ", ".join(map(str, gaps))
            what = f"faltan las capturas k = {days}" if len(gaps) > 1 else f"falta la captura k = {days}"
            rep.warning("CAPTURAS_FALTANTES", f"Tomate {tid}: {what}; se excluyen las ventanas que la{'s' * (len(gaps) > 1)} incluyen.",
                        tomate_id=tid, tabla="manifest.csv")
        if not ks or ks[0] != 0:
            entry_issue("INGRESO_SIN_CAPTURA", f"Tomate {tid}: no tiene una captura de ingreso válida (k = 0, vistas A y B).",
                      tomate_id=tid, tabla="manifest.csv")

    captures = pd.DataFrame(rows, columns=CAPTURE_COLUMNS).sort_values(["tomate_id", "k"]).reset_index(drop=True)
    rep.n_captures = len(captures)
    return captures, rep


# ---------------------------------------------------------------------------------------------
# Muestras (FR-006)
# ---------------------------------------------------------------------------------------------
def samples_report(captures: pd.DataFrame, window: int = 3, horizon: int = 1) -> pd.DataFrame:
    """Por tomate: capturas válidas, muestras útiles y muestras perdidas por días faltantes.

    útiles   = ventanas (k−2, k−1, k) completas, con k = 0 y con la captura k + horizon (build_windows).
    perdidas = las que aportaría sin huecos entre su primera y su última captura − útiles.
    """
    from .windows import build_windows

    cols = ["tomate_id", "capturas", "k_max", "muestras_utiles", "muestras_perdidas"]
    if captures.empty:
        return pd.DataFrame(columns=cols)
    w = build_windows(captures, window, horizon, require_label=True)
    useful = w.groupby("tomate_id").size() if len(w) else pd.Series(dtype=int)
    need = window + horizon  # capturas consecutivas que necesita una muestra
    rows = []
    for tid, g in captures.groupby("tomate_id", sort=True):
        span = int(g["k"].max() - g["k"].min() + 1)
        potential = max(span - need + 1, 0)
        u = int(useful.get(tid, 0))
        rows.append({"tomate_id": tid, "capturas": len(g), "k_max": int(g["k"].max()),
                     "muestras_utiles": u, "muestras_perdidas": max(potential - u, 0)})
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------------------------
# Validación completa
# ---------------------------------------------------------------------------------------------
@dataclass
class Validation:
    captures: pd.DataFrame
    tomatoes: pd.DataFrame
    manifest: pd.DataFrame
    report: ValidationReport
    samples: pd.DataFrame
    classes: list[str]
    paths: dict

    @property
    def ok(self) -> bool:
        return self.report.n_errors == 0


def validate_dataset(cfg, require_labels: bool = True) -> Validation:
    """Valida paths.manifest + paths.tomatoes + paths.raw_dir sin modificar nada (FR-001 a FR-007).

    require_labels=False valida la estructura de un dataset aún sin etiquetar (spec 002).
    """
    classes = list(cfg.data.classes)
    paths = {"manifest": str(cfg.paths.manifest), "tomatoes": str(cfg.paths.tomatoes), "raw_dir": str(cfg.paths.raw_dir)}
    rep = ValidationReport()
    manifest, tomatoes = read_tables(cfg.paths.manifest, cfg.paths.tomatoes, rep)
    tomatoes_df = tomatoes if tomatoes is not None else pd.DataFrame(columns=TOMATO_COLUMNS)
    if manifest is None:
        empty = pd.DataFrame(columns=CAPTURE_COLUMNS)
        return Validation(empty, tomatoes_df, pd.DataFrame(columns=MANIFEST_COLUMNS), rep, samples_report(empty), classes, paths)

    rep.n_images, rep.n_tomatoes = len(manifest), manifest["tomate_id"].nunique()
    check_files(manifest, cfg.paths.raw_dir, rep)
    known = set(tomatoes_df["tomate_id"])
    if tomatoes is not None:
        for tid in sorted(set(manifest["tomate_id"]) - known):
            rep.warning("TOMATE_DESCONOCIDO", f"El tomate {tid} tiene fotos, pero no tiene fila en tomatoes.csv.",
                        tomate_id=tid, tabla="tomatoes.csv")
        for tid in sorted(known - set(manifest["tomate_id"])):
            rep.warning("TOMATE_SIN_IMAGENES", f"El tomate {tid} está en tomatoes.csv, pero no tiene fotos en el manifiesto.",
                        tomate_id=tid, tabla="tomatoes.csv")
    captures, rep = build_captures(manifest, classes, cfg.data.capture_interval_h, cfg.data.tolerance_h,
                                   tomatoes=tomatoes, rep=rep, require_label=require_labels,
                                   index_mode=cfg.data.get("capture_index", "horas"),
                                   single_view=bool(cfg.data.get("single_view", False)),
                                   require_entry=bool(cfg.data.get("require_entry", True)),
                                   class_map=dict(cfg.data.get("class_map") or {}))
    samples = samples_report(captures, cfg.data.window, cfg.data.horizon)
    return Validation(captures, tomatoes_df, manifest, rep, samples, classes, paths)


def load_captures(cfg) -> tuple[pd.DataFrame, pd.DataFrame, ValidationReport]:
    v = validate_dataset(cfg)
    rep = v.report
    for w in rep.warnings[:20]:
        LOG.warning(w)
    if rep.n_warnings > 20:
        LOG.warning("... %d advertencias más (ver reporte de validación)", rep.n_warnings - 20)
    for e in rep.errors:
        LOG.error(e)
    return v.captures, v.tomatoes, rep

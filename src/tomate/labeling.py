"""Etiquetado ciego por dos evaluadores (spec 002, US3; tesis 2.5; constitución VII).

    tomate label-page   [--evaluador ev1 ev2]     → data/etiquetado/etiquetar_ev1.html, etiquetar_ev2.html
    tomate merge-labels --ev1 a.csv --ev2 b.csv [--consenso desacuerdos.csv]

La página es un único HTML que funciona sin internet ni instalación. Cada captura (vistas A y B)
aparece con un código anónimo, en un orden aleatorio distinto para cada evaluador (semilla fija):
no se muestran el tomate, la fecha ni las etiquetas del otro evaluador (FR-009). Las imágenes se
copian, reducidas y sin metadatos, a data/etiquetado/imagenes/<código>_A.jpg, para que tampoco
el nombre del archivo revele el tomate o el día. El avance se guarda en el navegador y se exporta
a CSV (codigo, etiqueta).

`merge-labels` escribe etiqueta_ev1 y etiqueta_ev2 en las dos imágenes de cada captura, pone la
etiqueta final donde coinciden, deja vacía la de los desacuerdos (hasta el consenso) y calcula κ
(FR-010). `capturas.csv` relaciona cada código con su tomate: no se entrega a los evaluadores.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import cohen_kappa_score

from .eda.figures import CLASS_NAMES
from .manifest import validate_dataset
from .organize import read_table_any
from .utils import LOG, write_json

GUIDE = {  # docs/02_protocolo_de_datos.md, sección 5
    "optima": ("reservar", "color uniforme, brillo, piel tensa, sin manchas"),
    "uso_prioritario": ("usar primero", "pérdida de brillo, inicio de arrugas, manchas pequeñas, color muy maduro"),
    "no_apta": ("descartar", "arrugas marcadas, manchas extensas, lesiones, moho, zonas blandas visibles"),
}


EXCLUDE = "excluir"  # «imagen no válida»: no es una categoría de calidad; la imagen se excluye del dataset


def capture_code(tomate_id: str, k: int) -> str:
    return hashlib.sha1(f"{tomate_id}|{int(k)}".encode()).hexdigest()[:6].upper()


def mask_ink(im: Image.Image) -> Image.Image:
    """Tapa el número escrito con tinta azul junto al tomate (detección y relleno en `ink.py`).

    Así quien etiqueta no reconoce el tomate y no recuerda cómo lo etiquetó otro día (FR-009).
    Se tapa también el borde tenue del trazo, que antes dejaba un «fantasma» legible del número.
    """
    from .ink import hide_numbers

    return hide_numbers(im)


def _anonymous_copy(src: Path, dest: Path, max_side: int, hide_ink: bool = True) -> None:
    with Image.open(src) as im:
        im = im.convert("RGB")  # sin EXIF ni otros metadatos
        im.thumbnail((max_side, max_side))
        if hide_ink:
            im = mask_ink(im)
        im.save(dest, quality=90)


def _codes_from(path: str | Path) -> set[str]:
    df = read_table_any(path)
    if "codigo" not in df.columns:
        raise ValueError(f"{path} debe tener la columna codigo.")
    return {c.strip().upper() for c in df["codigo"] if c.strip()}


def prepare_label_images(cfg, max_side: int = 1100) -> pd.DataFrame:
    """Copias anónimas (sin metadatos y con el número tapado) en <labeling_dir>/imagenes/ y
    capturas.csv (código → tomate, k). Devuelve esa tabla ordenada por código."""
    v = validate_dataset(cfg, require_labels=False)
    if not v.ok:
        raise ValueError(f"El dataset tiene {v.report.n_errors} errores de validación: corrígelos antes de etiquetar "
                         "(ver el reporte de `tomate validate`).")
    out = Path(cfg.ingest.labeling_dir)
    img_dir = out / "imagenes"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw = Path(cfg.paths.raw_dir)
    caps = v.captures.copy()
    caps["codigo"] = [capture_code(t, k) for t, k in zip(caps["tomate_id"], caps["k"])]
    if caps["codigo"].duplicated().any():  # pragma: no cover - 16⁶ combinaciones
        raise RuntimeError("Colisión de códigos de captura.")
    hide_ink = bool(cfg.ingest.get("label_hide_ink", True))
    for _, c in caps.iterrows():
        for view in ("A", "B"):
            _anonymous_copy(raw / c[f"path_{view}"], img_dir / f"{c['codigo']}_{view}.jpg", max_side, hide_ink)
    mapping = (caps[["codigo", "tomate_id", "k", "path_A", "path_B"]]
               .rename(columns={"path_A": "path_a", "path_B": "path_b"}).sort_values("codigo"))
    mapping.to_csv(out / "capturas.csv", index=False, encoding="utf-8-sig")
    return mapping


def build_label_page(cfg, evaluator: str, max_side: int = 1100, codes: str | Path | None = None) -> dict:
    """codes: CSV con la columna codigo para una página parcial (p. ej. revisar las «no apta»)."""
    out = Path(cfg.ingest.labeling_dir)
    mapping = prepare_label_images(cfg, max_side)
    shown = mapping
    if codes is not None:
        wanted = _codes_from(codes)
        unknown = wanted - set(mapping["codigo"])
        if unknown:
            raise ValueError(f"Códigos que no son de este dataset: {', '.join(sorted(unknown))}.")
        shown = mapping[mapping["codigo"].isin(wanted)]
    seed = [int(cfg.ingest.label_seed), zlib.crc32(evaluator.encode())]
    order = np.random.default_rng(seed).permutation(len(shown))
    items = [{"c": code, "a": f"imagenes/{code}_A.jpg", "b": f"imagenes/{code}_B.jpg"}
             for code in shown["codigo"].iloc[order]]
    classes = [{"v": c, "t": CLASS_NAMES.get(c, c), "d": GUIDE.get(c, ("", ""))[0], "s": GUIDE.get(c, ("", ""))[1]}
               for c in cfg.data.classes]
    classes.append({"v": EXCLUDE, "t": "Imagen no válida", "d": "excluir",
                    "s": "borrosa, sin tomate visible o la misma foto en A y B: no es una categoría de calidad"})
    dataset_id = hashlib.sha1("".join(sorted(shown["codigo"])).encode()).hexdigest()[:8]
    html = (_TEMPLATE
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__CLASSES__", json.dumps(classes, ensure_ascii=False))
            .replace("__EVAL__", evaluator)
            .replace("__KEY__", f"tomate-etiquetado-{evaluator}-{dataset_id}"))
    page = out / f"etiquetar_{evaluator}.html"
    page.write_text(html, encoding="utf-8")
    LOG.info("Página de etiquetado de %s: %s (%d capturas)", evaluator, page, len(items))
    return {"pagina": page, "capturas": out / "capturas.csv", "n": len(items)}


# --------------------------------------------------------------------------------------------
# Unión de etiquetas (FR-010)
# --------------------------------------------------------------------------------------------
def _norm_label(value: str) -> str:
    v = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode().strip().lower()
    return v.replace(" ", "_")


def _read_labels(path: str | Path, classes: list[str], known: set[str], who: str) -> tuple[dict, list[str]]:
    df = read_table_any(path)
    problems = []
    if not {"codigo", "etiqueta"} <= set(df.columns):
        return {}, [f"{who}: {path} debe tener las columnas codigo y etiqueta."]
    labels = {}
    for i, r in df.iterrows():
        code, lab = r["codigo"].upper(), _norm_label(r["etiqueta"])
        if not code:
            continue
        if code not in known:
            problems.append(f"{who}, fila {i + 2}: el código {code} no es de este dataset.")
        elif lab and lab not in classes and lab != EXCLUDE:
            problems.append(f"{who}, fila {i + 2}: etiqueta '{r['etiqueta']}' no válida (válidas: {', '.join(classes)}, {EXCLUDE}).")
        elif lab:
            labels[code] = lab
    return labels, problems


def landis_koch(kappa: float) -> str:
    if kappa != kappa:
        return "no calculable"
    for limit, text in [(0, "pobre"), (0.20, "leve"), (0.40, "aceptable"), (0.60, "moderada"), (0.80, "sustancial")]:
        if kappa <= limit:
            return text
    return "casi perfecta"


def _read_passes(paths, classes, known, who) -> tuple[dict, list[str]]:
    """Una o varias pasadas del mismo evaluador: las posteriores (revisiones) reemplazan a las anteriores."""
    if paths is None:
        return {}, []
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    labels, problems = {}, []
    for p in paths:
        lab, prob = _read_labels(p, classes, known, who)
        labels.update(lab)
        problems += prob
    return labels, problems


def merge_labels(cfg, ev1, ev2=None, consensus: str | Path | None = None) -> dict:
    """ev1, ev2: CSV (o lista de CSV: primera pasada y revisiones). ev2=None: un solo evaluador;
    la etiqueta final es la suya y κ no se puede calcular (debe declararse como limitación).
    La etiqueta «excluir» (imagen no válida) se copia tal cual: la validación excluye esas imágenes."""
    out = Path(cfg.ingest.labeling_dir)
    mapping = read_table_any(out / "capturas.csv")
    mapping["codigo"] = mapping["codigo"].str.upper()
    classes = list(cfg.data.classes)
    known = set(mapping["codigo"])
    single = ev2 is None
    l1, p1 = _read_passes(ev1, classes, known, "evaluador 1")
    l2, p2 = _read_passes(ev2, classes, known, "evaluador 2")
    agreed: dict[str, str] = {}
    p3 = []
    if consensus:
        c = read_table_any(consensus)
        for i, r in c.iterrows():
            lab = _norm_label(r.get("etiqueta_consenso", ""))
            if lab and lab not in classes and lab != EXCLUDE:
                p3.append(f"consenso, fila {i + 2}: etiqueta '{r['etiqueta_consenso']}' no válida.")
            elif lab:
                agreed[r["codigo"].upper()] = lab
    problems = p1 + p2 + p3
    if problems:
        raise ValueError("No se unieron las etiquetas:\n- " + "\n- ".join(problems))

    manifest_path = Path(cfg.paths.manifest)
    manifest = read_table_any(manifest_path)
    backup = Path(cfg.ingest.work_dir) / "respaldos" / f"manifest_{pd.Timestamp.now():%Y%m%d-%H%M%S}.csv"
    backup.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(backup, index=False)

    index = {a: i for i, a in enumerate(manifest["archivo"])}
    disagreements = []
    for _, m in mapping.iterrows():
        code = m["codigo"]
        a, b = l1.get(code), l2.get(code)
        rows = [index[p] for p in (m["path_a"], m["path_b"]) if p in index]
        for i in rows:
            if a:
                manifest.at[i, "etiqueta_ev1"] = a
            if b:
                manifest.at[i, "etiqueta_ev2"] = b
            if code in agreed:
                manifest.at[i, "etiqueta"] = agreed[code]
            elif single and a:
                manifest.at[i, "etiqueta"] = a
            elif a and b and a == b:
                manifest.at[i, "etiqueta"] = a
            elif a and b and a != b and not str(manifest.at[i, "etiqueta"]).strip():
                manifest.at[i, "etiqueta"] = ""
        if a and b and a != b:
            disagreements.append({"codigo": code, "imagen_A": f"imagenes/{code}_A.jpg", "imagen_B": f"imagenes/{code}_B.jpg",
                                  "ev1": a, "ev2": b, "etiqueta_consenso": agreed.get(code, "")})
    manifest.to_csv(manifest_path, index=False)

    both = [c for c in mapping["codigo"] if c in l1 and c in l2]
    y1, y2 = [l1[c] for c in both], [l2[c] for c in both]
    kappa = float(cohen_kappa_score(y1, y2)) if len(set(y1) | set(y2)) > 1 else float("nan")
    graded = [(x, y) for x, y in zip(y1, y2) if x in classes and y in classes]  # κ ponderado: solo categorías
    kappa_w = float(cohen_kappa_score([classes.index(x) for x, _ in graded], [classes.index(y) for _, y in graded],
                                      weights="quadratic")) if len({v for g in graded for v in g}) > 1 else float("nan")
    dis_path = out / "desacuerdos.csv"
    pd.DataFrame(disagreements, columns=["codigo", "imagen_A", "imagen_B", "ev1", "ev2", "etiqueta_consenso"]).to_csv(
        dis_path, index=False, encoding="utf-8-sig")
    result = {
        "capturas": len(mapping),
        "etiquetadas_ev1": len(l1),
        "etiquetadas_ev2": len(l2),
        "etiquetadas_por_ambos": len(both),
        "acuerdo": float(np.mean([x == y for x, y in zip(y1, y2)])) if both else float("nan"),
        "kappa": kappa,
        "kappa_ponderado": kappa_w,
        "interpretacion": "no calculable (un solo evaluador)" if single else landis_koch(kappa_w),
        "excluidas": sum(1 for c in mapping["codigo"] if agreed.get(c, l1.get(c) if single else None) == EXCLUDE),
        "distribucion_ev1": {k: sum(1 for x in l1.values() if x == k) for k in [*classes, EXCLUDE]},
        "desacuerdos": dis_path,
        "desacuerdos_sin_consenso": sum(1 for d in disagreements if not d["etiqueta_consenso"]),
        "respaldo_manifest": backup,
    }
    write_json({k: (str(v) if isinstance(v, Path) else v) for k, v in result.items()}, out / "concordancia.json")
    LOG.info("Capturas: %d | etiquetadas por ambos: %d | κ = %.3f | κ ponderado = %.3f (%s) | desacuerdos sin consenso: %d",
             len(mapping), len(both), kappa, kappa_w, result["interpretacion"], result["desacuerdos_sin_consenso"])
    return result


# --------------------------------------------------------------------------------------------
# Página HTML (sin dependencias externas)
# --------------------------------------------------------------------------------------------
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Etiquetado ciego · __EVAL__</title>
<style>
  :root { --bg:#f6f6f4; --fg:#1d1d1b; --muted:#6b6b66; --line:#d9d9d4; --accent:#0B5394;
          --c0:#009E73; --c1:#E69F00; --c2:#D55E00; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); }
  header { display:flex; gap:16px; align-items:center; flex-wrap:wrap; padding:10px 18px; border-bottom:1px solid var(--line); background:#fff; position:sticky; top:0; }
  header h1 { font-size:16px; margin:0 12px 0 0; }
  .bar { flex:1; min-width:160px; height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
  .bar > div { height:100%; background:var(--accent); width:0; }
  button { font:inherit; border:1px solid var(--line); background:#fff; border-radius:6px; padding:6px 12px; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  main { padding:14px 18px; max-width:1500px; margin:0 auto; }
  .meta { display:flex; justify-content:space-between; color:var(--muted); font-size:14px; margin-bottom:8px; }
  .views { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  figure { margin:0; background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px; text-align:center; }
  figure img { max-width:100%; max-height:62vh; object-fit:contain; cursor:zoom-in; }
  figcaption { color:var(--muted); font-size:13px; margin-top:4px; }
  .choices { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-top:12px; }
  .choice { text-align:left; padding:12px 14px; border-width:2px; }
  .choice b { font-size:17px; display:block; }
  .choice small { color:var(--muted); }
  .choice.sel { color:#fff; }
  .choice.sel small { color:#fff; }
  .choice[data-i="0"].sel { background:var(--c0); border-color:var(--c0); }
  .choice[data-i="1"].sel { background:var(--c1); border-color:var(--c1); }
  .choice[data-i="2"].sel { background:var(--c2); border-color:var(--c2); }
  .choice[data-i="3"] { border-style:dashed; }
  .choice[data-i="3"].sel { background:#6b6b66; border-color:#6b6b66; }
  .nav { display:flex; gap:8px; margin-top:12px; flex-wrap:wrap; }
  .hint { color:var(--muted); font-size:13px; margin-top:10px; }
  .done { background:#e8f5ee; border:1px solid var(--c0); padding:10px 14px; border-radius:8px; margin-bottom:10px; display:none; }
  @media (max-width:800px) { .views, .choices { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <h1>Etiquetado ciego · evaluador <span id="ev">__EVAL__</span></h1>
  <div class="bar"><div id="bar"></div></div>
  <span id="count"></span>
  <button id="export" title="Descarga el CSV con tus etiquetas">Exportar CSV</button>
  <button id="importBtn" title="Recupera el avance desde un CSV exportado">Importar CSV</button>
  <input type="file" id="import" accept=".csv,text/csv" hidden>
</header>
<main>
  <div class="done" id="done">Etiquetaste todas las capturas. Pulsa <b>Exportar CSV</b> y entrega el archivo.</div>
  <div class="meta"><span id="pos"></span><span>Código de captura: <b id="code"></b></span></div>
  <div class="views">
    <figure><img id="imgA" alt="Vista A"><figcaption>Vista A</figcaption></figure>
    <figure><img id="imgB" alt="Vista B"><figcaption>Vista B</figcaption></figure>
  </div>
  <div class="choices" id="choices"></div>
  <div class="nav">
    <button id="prev">← Anterior</button>
    <button id="next">Siguiente →</button>
    <button id="pending">Ir a la siguiente sin etiquetar</button>
  </div>
  <p class="hint">Atajos: <b>1</b>, <b>2</b>, <b>3</b> eligen la categoría y avanzan (<b>4</b>: imagen no válida); <b>←</b> y <b>→</b> navegan.
  «No apta» describe el <b>tomate</b>; si el problema es la <b>foto</b> (borrosa, sin tomate, A y B iguales) usa «Imagen no válida».
  Clic en una foto para verla en tamaño completo. El avance se guarda solo en este navegador:
  exporta el CSV al terminar cada sesión. Etiqueta sin consultar al otro evaluador.</p>
</main>
<script>
const ITEMS = __ITEMS__;
const CLASSES = __CLASSES__;
const EVAL = "__EVAL__";
const KEY = "__KEY__";
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { labels = {}; }
let idx = Math.max(0, ITEMS.findIndex(it => !labels[it.c]));
if (idx < 0) idx = 0;

const $ = id => document.getElementById(id);
const choices = $("choices");
CLASSES.forEach((c, i) => {
  const b = document.createElement("button");
  b.className = "choice"; b.dataset.i = i;
  b.innerHTML = `<b>${i + 1} · ${c.t}</b><small>${c.d}: ${c.s}</small>`;
  b.onclick = () => choose(i);
  choices.appendChild(b);
});

function save() { localStorage.setItem(KEY, JSON.stringify(labels)); }
function nDone() { return ITEMS.filter(it => labels[it.c]).length; }
function render() {
  const it = ITEMS[idx];
  $("imgA").src = it.a; $("imgB").src = it.b; $("code").textContent = it.c;
  $("pos").textContent = `Captura ${idx + 1} de ${ITEMS.length}`;
  const done = nDone();
  $("count").textContent = `${done} / ${ITEMS.length} etiquetadas`;
  $("bar").style.width = (100 * done / ITEMS.length) + "%";
  $("done").style.display = done === ITEMS.length ? "block" : "none";
  [...choices.children].forEach((b, i) => b.classList.toggle("sel", labels[it.c] === CLASSES[i].v));
  const nxt = ITEMS[idx + 1]; if (nxt) { new Image().src = nxt.a; new Image().src = nxt.b; }
}
function go(i) { idx = Math.min(ITEMS.length - 1, Math.max(0, i)); render(); }
function nextPending() {
  for (let s = 1; s <= ITEMS.length; s++) { const j = (idx + s) % ITEMS.length; if (!labels[ITEMS[j].c]) return go(j); }
  render();
}
function choose(i) { labels[ITEMS[idx].c] = CLASSES[i].v; save(); nextPending(); }

$("prev").onclick = () => go(idx - 1);
$("next").onclick = () => go(idx + 1);
$("pending").onclick = nextPending;
$("imgA").onclick = () => window.open(ITEMS[idx].a);
$("imgB").onclick = () => window.open(ITEMS[idx].b);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  if (["1", "2", "3", "4"].includes(e.key) && CLASSES[+e.key - 1]) choose(+e.key - 1);
  else if (e.key === "ArrowLeft") go(idx - 1);
  else if (e.key === "ArrowRight") go(idx + 1);
});
$("export").onclick = () => {
  const rows = ["codigo,etiqueta"].concat(ITEMS.map(it => `${it.c},${labels[it.c] || ""}`).sort());
  const blob = new Blob(["﻿" + rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "etiquetas___EVAL__.csv"; a.click();
};
$("importBtn").onclick = () => $("import").click();
$("import").onchange = async e => {
  const text = await e.target.files[0].text();
  const valid = new Set(CLASSES.map(c => c.v));
  text.replace(/^﻿/, "").split(/\r?\n/).slice(1).forEach(line => {
    const [c, v] = line.split(/[;,]/).map(s => (s || "").trim());
    if (c && valid.has(v)) labels[c.toUpperCase()] = v;
  });
  save(); render();
};
window.addEventListener("beforeunload", save);
render();
</script>
</body>
</html>
"""

"""Reetiquetado con criterios visibles: madurez (4 niveles) + defectos (3 niveles) → clase.

    tomate relabel-page   → data/etiquetado/reetiquetar_ev1.html (+ sugerencias.csv)
    tomate merge-relabel  --csv reetiquetado_ev1.csv

Criterios: docs/07_guia_etiquetado.md. La clase de calidad NO se elige: se deriva de los dos
atributos con una regla fija (derive_label), así el criterio es el mismo en todas las capturas.

Etiquetado asistido: cada captura llega con una SUGERENCIA marcada (prelabel.py: color medido y
probabilidad de defecto). La persona la confirma (Enter) o la corrige. Para medir la
consistencia y el efecto de las sugerencias, un 15 % de las capturas se repite más adelante, sin
avisar y SIN sugerencia: κ intra-evaluador (primera vista vs. repetición) y acuerdo con la
sugerencia en las dos condiciones.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .labeling import EXCLUDE, landis_koch, merge_labels, prepare_label_images
from .organize import read_table_any
from .utils import LOG, write_json

LABELS = ["optima", "uso_prioritario", "no_apta"]

MADUREZ = [
    {"v": 1, "t": "Verde o pintón", "s": "verde o con menos de 60 % de la superficie coloreada"},
    {"v": 2, "t": "Rojo claro / anaranjado", "s": "coloreado casi entero, pero anaranjado o rojo claro"},
    {"v": 3, "t": "Rojo firme", "s": "rojo intenso y uniforme, piel tensa y con brillo"},
    {"v": 4, "t": "Sobremaduro", "s": "rojo oscuro u opaco, sin brillo, aspecto blando"},
]
DEFECTO = [
    {"v": 0, "t": "Sin defectos", "s": "piel lisa; la cicatriz seca del tallo no cuenta"},
    {"v": 1, "t": "Defecto leve", "s": "arrugas finas, mancha pequeña (< 1 cm), grieta seca junto al tallo"},
    {"v": 2, "t": "Defecto grave", "s": "lesión oscura o hundida, moho, arrugas marcadas, partes blandas o aplastadas"},
]


def derive_label(madurez: int, defecto: int, madurez_uso: int = 4) -> str:
    """Regla fija (docs/07): grave → no apta; leve o sobremaduro → uso prioritario; si no, óptima."""
    if defecto >= 2:
        return "no_apta"
    if defecto == 1 or madurez >= madurez_uso:
        return "uso_prioritario"
    return "optima"


def _relabel_cfg(cfg) -> dict:
    rc = dict(cfg.get("relabel", {}) or {})
    return {"repeticion": float(rc.get("repeticion", 0.15)), "distancia_min": int(rc.get("distancia_min", 40)),
            "madurez_uso_prioritario": int(rc.get("madurez_uso_prioritario", 4)), "semilla": int(rc.get("semilla", 7))}


def _excluded_codes(cfg, mapping: pd.DataFrame) -> set[str]:
    """Capturas marcadas antes como «imagen no válida»: no se vuelven a mostrar."""
    man = read_table_any(cfg.paths.manifest)
    bad = set(man.loc[man["etiqueta"].str.strip().str.lower() == EXCLUDE, "archivo"])
    return {r.codigo for r in mapping.itertuples() if r.path_a in bad and r.path_b in bad}


def _order(codes: list[str], frac: float, min_gap: int, seed: list[int]) -> list[tuple[str, bool]]:
    """Orden aleatorio; las repeticiones van al menos `min_gap` posiciones después del original."""
    rng = np.random.default_rng(seed)
    seq = [(c, False) for c in np.array(codes)[rng.permutation(len(codes))]]
    eligible = [c for c, _ in seq[: max(0, len(seq) - min_gap)]]  # dejan sitio para ir `min_gap` después
    n_rep = min(int(round(frac * len(codes))), len(eligible))
    for c in sorted(rng.choice(eligible, size=n_rep, replace=False)) if n_rep else []:
        pos = next(i for i, (x, r) in enumerate(seq) if x == c and not r)
        seq.insert(int(rng.integers(pos + min_gap, len(seq) + 1)), (c, True))
    return seq


def load_or_compute_suggestions(cfg, mapping: pd.DataFrame, recompute: bool = False) -> pd.DataFrame | None:
    path = Path(cfg.ingest.labeling_dir) / "sugerencias.csv"
    if path.exists() and not recompute:
        s = pd.read_csv(path, dtype={"codigo": str})
        if set(mapping["codigo"]) <= set(s["codigo"]):
            return s
    try:
        from .prelabel import prelabel_captures

        caps = mapping.rename(columns={"path_a": "path_A", "path_b": "path_B"})
        s = prelabel_captures(cfg, caps)
    except (FileNotFoundError, ImportError) as exc:
        LOG.warning("Sin sugerencias (%s): la página se genera sin valores marcados.", exc)
        return None
    s.to_csv(path, index=False)
    LOG.info("Sugerencias guardadas en %s", path)
    return s


def _references(out: Path, suggestions: pd.DataFrame | None, shown: set[str]) -> list[dict]:
    """Fotos de referencia: referencias.csv (codigo, grupo) si existe; si no, las más claras según
    las sugerencias. Son ejemplos orientativos del propio lote."""
    groups = []
    ref = out / "referencias.csv"
    if ref.exists():
        r = read_table_any(ref)
        for g, part in r.groupby("grupo", sort=False):
            groups.append({"g": g, "imgs": [f"imagenes/{c.upper()}_A.jpg" for c in part["codigo"] if c.upper() in shown]})
        return groups
    if suggestions is None:
        return []
    s = suggestions[suggestions["codigo"].isin(shown)]
    clean = s[s["defecto_sug"] == 0]
    picks = [
        ("Madurez 2 · Rojo claro / anaranjado", clean.nsmallest(3, "frac_rojo_A")),
        ("Madurez 3 · Rojo firme", clean.nlargest(3, "frac_rojo_A")),
        ("Defecto grave (ejemplos sugeridos)", s.nlargest(3, "p_podrido")),
    ]
    return [{"g": g, "imgs": [f"imagenes/{c}_A.jpg" for c in d["codigo"]]} for g, d in picks]


def build_relabel_page(cfg, evaluator: str = "ev1", max_side: int = 1100, suggestions: pd.DataFrame | None | str = "auto",
                       recompute: bool = False) -> dict:
    out = Path(cfg.ingest.labeling_dir)
    rc = _relabel_cfg(cfg)
    mapping = prepare_label_images(cfg, max_side)
    excluded = _excluded_codes(cfg, mapping)
    shown = [c for c in mapping["codigo"] if c not in excluded]
    if isinstance(suggestions, str):
        suggestions = load_or_compute_suggestions(cfg, mapping, recompute)
    sug = {} if suggestions is None else {r.codigo: {"m": int(r.estadio_sug), "d": int(r.defecto_sug)}
                                          for r in suggestions.itertuples()}
    seq = _order(shown, rc["repeticion"], rc["distancia_min"], [rc["semilla"], zlib.crc32(evaluator.encode())])
    items = [{"c": c, "r": int(rep), "a": f"imagenes/{c}_A.jpg", "b": f"imagenes/{c}_B.jpg",
              "s": None if rep else sug.get(c)} for c, rep in seq]
    dataset_id = hashlib.sha1("".join(sorted(shown)).encode()).hexdigest()[:8]
    html = (_TEMPLATE
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__MADUREZ__", json.dumps(MADUREZ, ensure_ascii=False))
            .replace("__DEFECTO__", json.dumps(DEFECTO, ensure_ascii=False))
            .replace("__REFS__", json.dumps(_references(out, suggestions, set(shown)), ensure_ascii=False))
            .replace("__MUSO__", str(rc["madurez_uso_prioritario"]))
            .replace("__EVAL__", evaluator)
            .replace("__KEY__", f"tomate-reetiquetado-{evaluator}-{dataset_id}"))
    page = out / f"reetiquetar_{evaluator}.html"
    page.write_text(html, encoding="utf-8")
    n_rep = sum(1 for _, r in seq if r)
    LOG.info("Página de reetiquetado: %s (%d capturas + %d repeticiones; %d excluidas antes; %s sugerencias)",
             page, len(shown), n_rep, len(excluded), "con" if sug else "sin")
    return {"pagina": page, "n": len(shown), "repeticiones": n_rep, "excluidas": len(excluded), "sugerencias": bool(sug)}


# ---------------------------------------------------------------------------------------- unión
def _kappa(a, b, weights=None) -> float:
    a, b = list(a), list(b)
    if len(a) < 2 or len(set(a) | set(b)) < 2:
        return float("nan")
    return float(cohen_kappa_score(a, b, weights=weights))


def merge_relabel(cfg, csv_path: str | Path) -> dict:
    """Valida el CSV exportado, escribe madurez.csv y lleva la clase derivada al manifiesto.

    Las repeticiones no cambian las etiquetas: solo miden la consistencia (κ intra-evaluador)."""
    out = Path(cfg.ingest.labeling_dir)
    rc = _relabel_cfg(cfg)
    df = read_table_any(csv_path)
    need = {"codigo", "madurez", "defecto", "repeticion"}
    if not need <= set(df.columns):
        raise ValueError(f"{csv_path} debe tener las columnas {', '.join(sorted(need))}.")
    mapping = read_table_any(out / "capturas.csv")
    known = set(mapping["codigo"].str.upper())
    problems, rows = [], []
    for i, r in df.iterrows():
        code = r["codigo"].upper()
        if not code:
            continue
        if code not in known:
            problems.append(f"fila {i + 2}: el código {code} no es de este dataset.")
            continue
        if str(r.get("etiqueta", "")).strip().lower() == EXCLUDE:
            rows.append({"codigo": code, "rep": r["repeticion"] == "1", "m": None, "d": None, "etiqueta": EXCLUDE})
            continue
        if not r["madurez"] and not r["defecto"]:
            continue  # sin etiquetar
        try:
            m, d = int(r["madurez"]), int(r["defecto"])
        except ValueError:
            problems.append(f"fila {i + 2}: madurez '{r['madurez']}' o defecto '{r['defecto']}' no son números.")
            continue
        if m not in (1, 2, 3, 4) or d not in (0, 1, 2):
            problems.append(f"fila {i + 2}: madurez debe ser 1-4 y defecto 0-2.")
            continue
        rows.append({"codigo": code, "rep": r["repeticion"] == "1", "m": m, "d": d,
                     "etiqueta": derive_label(m, d, rc["madurez_uso_prioritario"]),
                     "sug_m": r.get("sug_madurez", ""), "sug_d": r.get("sug_defecto", "")})
    if problems:
        raise ValueError("No se unió el reetiquetado:\n- " + "\n- ".join(problems))
    lab = pd.DataFrame(rows)
    first = lab[~lab["rep"]].drop_duplicates("codigo", keep="last").set_index("codigo")
    rep = lab[lab["rep"]].drop_duplicates("codigo", keep="last").set_index("codigo")

    table = mapping.assign(codigo=mapping["codigo"].str.upper()).merge(
        first[["m", "d", "etiqueta"]].rename(columns={"m": "madurez", "d": "defecto"}), left_on="codigo", right_index=True)
    table[["codigo", "tomate_id", "k", "madurez", "defecto", "etiqueta"]].to_csv(out / "madurez.csv", index=False, encoding="utf-8-sig")
    final = out / "etiquetas_reetiquetado.csv"
    first.reset_index()[["codigo", "etiqueta"]].to_csv(final, index=False, encoding="utf-8-sig")

    merge_cfg = type(cfg)(dict(cfg))
    merge_cfg["data"] = dict(cfg.data) | {"classes": LABELS}
    merged = merge_labels(merge_cfg, [final])

    both = [c for c in rep.index if c in first.index]
    graded = [c for c in both if first.at[c, "etiqueta"] != EXCLUDE and rep.at[c, "etiqueta"] != EXCLUDE]
    intra = {
        "repeticiones": len(both),
        "kappa_clase": _kappa([first.at[c, "etiqueta"] for c in both], [rep.at[c, "etiqueta"] for c in both]),
        "kappa_madurez_ponderado": _kappa([first.at[c, "m"] for c in graded], [rep.at[c, "m"] for c in graded], "quadratic"),
        "kappa_defecto_ponderado": _kappa([first.at[c, "d"] for c in graded], [rep.at[c, "d"] for c in graded], "quadratic"),
        "acuerdo_clase": float(np.mean([first.at[c, "etiqueta"] == rep.at[c, "etiqueta"] for c in both])) if both else float("nan"),
    }
    intra["interpretacion"] = landis_koch(intra["kappa_clase"])
    num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731
    sugg = first[num(first["sug_m"]).notna() & first["m"].notna()] if "sug_m" in first else first.iloc[0:0]
    anchoring = {  # sin sugerencia (repeticiones) vs. con sugerencia: cuánto se aceptó lo propuesto
        "con_sugerencia_igual_madurez": float((num(sugg["m"]) == num(sugg["sug_m"])).mean()) if len(sugg) else None,
        "con_sugerencia_igual_defecto": float((num(sugg["d"]) == num(sugg["sug_d"])).mean()) if len(sugg) else None,
    }
    result = {
        "capturas_etiquetadas": int(len(first)),
        "distribucion": first["etiqueta"].value_counts().to_dict(),
        "madurez": {str(k): int(v) for k, v in first["m"].dropna().astype(int).value_counts().sort_index().items()},
        "defecto": {str(k): int(v) for k, v in first["d"].dropna().astype(int).value_counts().sort_index().items()},
        "intra_evaluador": intra,
        "acuerdo_con_sugerencias": anchoring,
        "manifiesto": {k: str(merged[k]) if isinstance(merged[k], Path) else merged[k]
                       for k in ("etiquetadas_ev1", "excluidas", "respaldo_manifest")},
    }
    write_json({k: (str(v) if isinstance(v, Path) else v) for k, v in result.items()}, out / "reetiquetado.json")
    LOG.info("Reetiquetado: %d capturas | κ intra-evaluador (clase) = %.3f (%s, %d repeticiones) | %s",
             len(first), intra["kappa_clase"], intra["interpretacion"], len(both), result["distribucion"])
    return result


# ------------------------------------------------------------------------------- página HTML
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reetiquetado por madurez y defectos · __EVAL__</title>
<style>
  :root { --bg:#f6f6f4; --fg:#1d1d1b; --muted:#6b6b66; --line:#d9d9d4; --accent:#0B5394;
          --ok:#009E73; --mid:#E69F00; --bad:#D55E00; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); }
  header { display:flex; gap:14px; align-items:center; flex-wrap:wrap; padding:10px 18px; border-bottom:1px solid var(--line); background:#fff; position:sticky; top:0; z-index:2; }
  header h1 { font-size:16px; margin:0 10px 0 0; }
  .bar { flex:1; min-width:160px; height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
  .bar > div { height:100%; background:var(--accent); width:0; }
  button { font:inherit; border:1px solid var(--line); background:#fff; border-radius:6px; padding:6px 12px; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  main { padding:12px 18px; max-width:1500px; margin:0 auto; }
  .meta { display:flex; justify-content:space-between; color:var(--muted); font-size:14px; margin-bottom:8px; gap:10px; flex-wrap:wrap; }
  .views { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  figure { margin:0; background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px; text-align:center; }
  figure img { max-width:100%; max-height:55vh; object-fit:contain; cursor:zoom-in; }
  figcaption { color:var(--muted); font-size:13px; margin-top:4px; }
  .row { display:grid; grid-template-columns:110px repeat(4,1fr); gap:8px; margin-top:10px; align-items:stretch; }
  .row.def { grid-template-columns:110px repeat(3,1fr) 1fr; }
  .row > span { align-self:center; font-weight:600; }
  .opt { text-align:left; padding:8px 10px; border-width:2px; position:relative; }
  .opt b { display:block; font-size:15px; }
  .opt small { color:var(--muted); }
  .opt.sel { background:var(--accent); border-color:var(--accent); color:#fff; }
  .opt.sel small { color:#fff; }
  .opt.sug::after { content:"sugerido"; position:absolute; top:4px; right:6px; font-size:11px; color:var(--mid); font-weight:700; }
  .opt.sel.sug::after { color:#ffe2a8; }
  .opt.x { border-style:dashed; }
  .opt.x.sel { background:#6b6b66; border-color:#6b6b66; }
  .result { margin-top:10px; display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
  .pill { padding:6px 12px; border-radius:16px; font-weight:700; color:#fff; background:#999; }
  .pill.optima { background:var(--ok); } .pill.uso_prioritario { background:var(--mid); } .pill.no_apta { background:var(--bad); }
  .pill.excluir { background:#6b6b66; }
  .confirm { background:var(--accent); color:#fff; border-color:var(--accent); font-weight:700; padding:8px 18px; }
  .hint { color:var(--muted); font-size:13px; margin-top:10px; line-height:1.5; }
  .done { background:#e8f5ee; border:1px solid var(--ok); padding:10px 14px; border-radius:8px; margin-bottom:10px; display:none; }
  #guide { display:none; background:#fff; border:1px solid var(--line); border-radius:8px; padding:12px 16px; margin-bottom:12px; }
  #guide h2 { font-size:15px; margin:10px 0 6px; }
  #guide table { border-collapse:collapse; font-size:14px; }
  #guide td, #guide th { border:1px solid var(--line); padding:4px 8px; text-align:left; vertical-align:top; }
  .refs { display:flex; gap:16px; flex-wrap:wrap; }
  .refs div { font-size:13px; color:var(--muted); }
  .refs img { height:130px; border-radius:6px; margin:4px 4px 0 0; border:1px solid var(--line); }
  @media (max-width:900px) { .views { grid-template-columns:1fr; } .row, .row.def { grid-template-columns:1fr 1fr; } }
</style>
</head>
<body>
<header>
  <h1>Reetiquetado · <span>__EVAL__</span></h1>
  <div class="bar"><div id="bar"></div></div>
  <span id="count"></span>
  <button id="guideBtn">Guía (G)</button>
  <button id="export" title="Descarga el CSV con tus etiquetas">Exportar CSV</button>
  <button id="importBtn" title="Recupera el avance desde un CSV exportado">Importar CSV</button>
  <input type="file" id="import" accept=".csv,text/csv" hidden>
</header>
<main>
  <section id="guide">
    <h2>Cómo etiquetar (docs/07_guia_etiquetado.md)</h2>
    <p>Mira <b>las dos vistas</b> y marca dos cosas del <b>tomate</b>: su <b>madurez</b> y sus <b>defectos</b>. La clase de calidad
    sale sola con esta regla:</p>
    <table><tr><th>Defecto grave</th><td>→ <b>No apta</b></td></tr>
    <tr><th>Defecto leve, o madurez «Sobremaduro»</th><td>→ <b>Uso prioritario</b></td></tr>
    <tr><th>Sin defectos y madurez 1-3</th><td>→ <b>Óptima</b></td></tr></table>
    <p>Usa la vista con el defecto más visible: <b>manda la peor de las dos</b>. Si la <b>foto</b> no sirve (borrosa, sin tomate,
    A y B iguales), marca «Imagen no válida». La sugerencia es una medición automática: confírmala solo si coincide con lo
    que ves.</p>
    <div class="refs" id="refs"></div>
  </section>
  <div class="done" id="done">Etiquetaste todas las capturas. Pulsa <b>Exportar CSV</b> y entrega el archivo.</div>
  <div class="meta"><span id="pos"></span><span id="sugInfo"></span><span>Código: <b id="code"></b></span></div>
  <div class="views">
    <figure><img id="imgA" alt="Vista A"><figcaption>Vista A</figcaption></figure>
    <figure><img id="imgB" alt="Vista B"><figcaption>Vista B</figcaption></figure>
  </div>
  <div class="row" id="rowM"><span>Madurez</span></div>
  <div class="row def" id="rowD"><span>Defectos</span></div>
  <div class="result">
    <span>Clase:</span><span class="pill" id="pill">—</span>
    <button class="confirm" id="confirm">Confirmar y seguir (Enter)</button>
    <button id="prev">← Anterior</button><button id="next">Siguiente →</button>
    <button id="pending">Siguiente sin etiquetar</button>
  </div>
  <p class="hint">Atajos: madurez <b>1</b>-<b>4</b> · defectos <b>Q</b> (ninguno), <b>W</b> (leve), <b>E</b> (grave) ·
  <b>X</b> imagen no válida · <b>Enter</b> confirma · <b>←</b>/<b>→</b> navegan · <b>G</b> guía.
  Clic en una foto para verla completa. El avance se guarda en este navegador: exporta el CSV al terminar cada sesión.
  Algunas capturas aparecen dos veces, sin sugerencia: etiquétalas igual, sin buscar la anterior.</p>
</main>
<script>
const ITEMS = __ITEMS__, MAD = __MADUREZ__, DEF = __DEFECTO__, REFS = __REFS__;
const MUSO = __MUSO__, KEY = "__KEY__", EVAL = "__EVAL__";
const NAMES = { optima: "Óptima", uso_prioritario: "Uso prioritario", no_apta: "No apta", excluir: "Imagen no válida" };
const id = it => it.c + (it.r ? "#r" : "");
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { labels = {}; }
let idx = Math.max(0, ITEMS.findIndex(it => !labels[id(it)]));
let draft = null;
const $ = x => document.getElementById(x);

function derive(m, d, x) {
  if (x) return "excluir";
  if (d === null || d === undefined || m === null || m === undefined) return null;
  if (d >= 2) return "no_apta";
  if (d === 1 || m >= MUSO) return "uso_prioritario";
  return "optima";
}
function mk(row, list, kind, keys) {
  list.forEach((o, i) => {
    const b = document.createElement("button");
    b.className = "opt"; b.dataset.k = kind; b.dataset.v = o.v;
    b.innerHTML = `<b>${keys[i]} · ${o.t}</b><small>${o.s}</small>`;
    b.onclick = () => { draft[kind] = o.v; draft.x = false; paint(); };
    row.appendChild(b);
  });
}
mk($("rowM"), MAD, "m", ["1", "2", "3", "4"]);
mk($("rowD"), DEF, "d", ["Q", "W", "E"]);
const xb = document.createElement("button");
xb.className = "opt x"; xb.innerHTML = "<b>X · Imagen no válida</b><small>borrosa, sin tomate o A = B</small>";
xb.onclick = () => { draft.x = !draft.x; paint(); };
$("rowD").appendChild(xb);
$("refs").innerHTML = REFS.map(r => `<div>${r.g}<br>${r.imgs.map(s => `<img src="${s}" loading="lazy">`).join("")}</div>`).join("");

function save() { localStorage.setItem(KEY, JSON.stringify(labels)); }
function nDone() { return ITEMS.filter(it => labels[id(it)]).length; }
function load() {
  const it = ITEMS[idx], saved = labels[id(it)];
  draft = saved ? { ...saved } : { m: it.s ? it.s.m : null, d: it.s ? it.s.d : null, x: false };
}
function paint() {
  const it = ITEMS[idx];
  document.querySelectorAll(".opt[data-k]").forEach(b => {
    const v = +b.dataset.v, k = b.dataset.k;
    b.classList.toggle("sel", !draft.x && draft[k] === v);
    b.classList.toggle("sug", !!it.s && it.s[k] === v);
  });
  xb.classList.toggle("sel", !!draft.x);
  const lab = derive(draft.m, draft.d, draft.x);
  $("pill").className = "pill " + (lab || ""); $("pill").textContent = lab ? NAMES[lab] : "—";
  $("confirm").disabled = !lab;
}
function render() {
  const it = ITEMS[idx];
  load();
  $("imgA").src = it.a; $("imgB").src = it.b; $("code").textContent = it.c;
  $("pos").textContent = `Captura ${idx + 1} de ${ITEMS.length}` + (labels[id(it)] ? " · etiquetada" : "");
  $("sugInfo").textContent = it.s ? "Sugerencia marcada: confírmala o corrígela" : "Sin sugerencia";
  const done = nDone();
  $("count").textContent = `${done} / ${ITEMS.length}`;
  $("bar").style.width = (100 * done / ITEMS.length) + "%";
  $("done").style.display = done === ITEMS.length ? "block" : "none";
  paint();
  const nxt = ITEMS[idx + 1]; if (nxt) { new Image().src = nxt.a; new Image().src = nxt.b; }
}
function go(i) { idx = Math.min(ITEMS.length - 1, Math.max(0, i)); render(); }
function nextPending() {
  for (let s = 1; s <= ITEMS.length; s++) { const j = (idx + s) % ITEMS.length; if (!labels[id(ITEMS[j])]) return go(j); }
  render();
}
function confirm() {
  if (!derive(draft.m, draft.d, draft.x)) return;
  labels[id(ITEMS[idx])] = { ...draft }; save(); nextPending();
}
$("confirm").onclick = confirm;
$("prev").onclick = () => go(idx - 1);
$("next").onclick = () => go(idx + 1);
$("pending").onclick = nextPending;
$("guideBtn").onclick = () => { const g = $("guide"); g.style.display = g.style.display === "block" ? "none" : "block"; };
$("imgA").onclick = () => window.open(ITEMS[idx].a);
$("imgB").onclick = () => window.open(ITEMS[idx].b);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (["1", "2", "3", "4"].includes(k)) { draft.m = +k; draft.x = false; paint(); }
  else if (k === "q" || k === "w" || k === "e") { draft.d = { q: 0, w: 1, e: 2 }[k]; draft.x = false; paint(); }
  else if (k === "x") { draft.x = !draft.x; paint(); }
  else if (k === "enter") { e.preventDefault(); confirm(); }
  else if (k === "arrowleft") go(idx - 1);
  else if (k === "arrowright") go(idx + 1);
  else if (k === "g") $("guideBtn").onclick();
});
$("export").onclick = () => {
  const rows = ["codigo,madurez,defecto,etiqueta,repeticion,sug_madurez,sug_defecto"];
  ITEMS.forEach(it => {
    const l = labels[id(it)];
    const lab = l ? derive(l.m, l.d, l.x) : "";
    rows.push([it.c, l && !l.x ? l.m : "", l && !l.x ? l.d : "", lab || "", it.r, it.s ? it.s.m : "", it.s ? it.s.d : ""].join(","));
  });
  const blob = new Blob(["﻿" + rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = `reetiquetado_${EVAL}.csv`; a.click();
};
$("importBtn").onclick = () => $("import").click();
$("import").onchange = async e => {
  const lines = (await e.target.files[0].text()).replace(/^﻿/, "").split(/\r?\n/).slice(1);
  lines.forEach(line => {
    const [c, m, d, lab, r] = line.split(/[;,]/).map(s => (s || "").trim());
    if (!c) return;
    const key = c.toUpperCase() + (r === "1" ? "#r" : "");
    if (lab === "excluir") labels[key] = { m: null, d: null, x: true };
    else if (m && d) labels[key] = { m: +m, d: +d, x: false };
  });
  save(); render();
};
window.addEventListener("beforeunload", save);
render();
</script>
</body>
</html>
"""

"""Revisión de consistencia temporal: las rondas de un mismo tomate, una al lado de la otra.

    tomate sequence-page    → data/etiquetado/revisar_secuencias.html (+ secuencias.json)
    tomate merge-sequences  --csv secuencias_ev1.csv

Un defecto no desaparece y la madurez no retrocede. Si las etiquetas de un tomate dicen lo
contrario (p. ej. defecto leve en la ronda 2 y ninguno en la 3), al menos una está mal. Se
muestran juntas las rondas de esos tomates para volver a etiquetarlas viendo la secuencia.

Sesgos que se controlan:
    - La página NO muestra las etiquetas anteriores ni la salida de ningún modelo: se etiqueta
      de nuevo, a ciegas.
    - Se mezclan tomates consistentes (controles) sin decir cuáles son: miden cuánto cambia
      una etiqueta solo por mirarla de nuevo junto a sus otras rondas.
    - La selección sale de las etiquetas, nunca de las predicciones: la evaluación posterior de
      M0 y M1 no queda sesgada a favor de ningún modelo.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .labeling import EXCLUDE
from .organize import read_table_any
from .relabel import DEFECTO, MADUREZ, _relabel_cfg, derive_label, merge_relabel
from .utils import LOG, write_json


def _table(cfg) -> pd.DataFrame:
    """madurez.csv (escrito por merge-relabel) con valores numéricos; sin las capturas excluidas."""
    path = Path(cfg.ingest.labeling_dir) / "madurez.csv"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}: primero une el reetiquetado (tomate merge-relabel).")
    t = read_table_any(path)
    t["codigo"] = t["codigo"].str.upper()
    for col in ("k", "madurez", "defecto"):
        t[col] = pd.to_numeric(t[col], errors="coerce")
    return t[t["madurez"].notna() & t["defecto"].notna()].astype({"k": int, "madurez": int, "defecto": int})


def contradictions(table: pd.DataFrame) -> dict[str, list[str]]:
    """Tomates cuya madurez o defecto baja respecto de una ronda anterior. {tomate: [motivos]}."""
    out: dict[str, list[str]] = {}
    for tid, g in table.sort_values("k").groupby("tomate_id"):
        reasons = []
        best_m = best_d = None
        for r in g.itertuples():
            if best_m is not None and r.madurez < best_m:
                reasons.append(f"madurez baja en la ronda {r.k + 1}")
            if best_d is not None and r.defecto < best_d:
                reasons.append(f"defecto baja en la ronda {r.k + 1}")
            best_m = r.madurez if best_m is None else max(best_m, r.madurez)
            best_d = r.defecto if best_d is None else max(best_d, r.defecto)
        if reasons:
            out[tid] = reasons
    return out


def _seq_cfg(cfg) -> dict:
    sc = dict(cfg.get("secuencias", {}) or {})
    return {"controles": int(sc.get("controles", 10)), "semilla": int(sc.get("semilla", 7)),
            "base": sc.get("base", "data/entrada/reetiquetado_ev1.csv")}


def build_sequence_page(cfg, evaluator: str = "ev1") -> dict:
    out = Path(cfg.ingest.labeling_dir)
    sc = _seq_cfg(cfg)
    table = _table(cfg)
    bad = contradictions(table)
    rounds = sorted(table["k"].unique())
    multi = table.groupby("tomate_id")["k"].nunique()
    consistent = sorted(t for t in multi[multi >= 2].index if t not in bad)
    rng = np.random.default_rng(sc["semilla"])
    controls = sorted(rng.choice(consistent, size=min(sc["controles"], len(consistent)), replace=False)) if consistent else []
    tomatoes = sorted(bad) + list(controls)
    order = [tomatoes[i] for i in rng.permutation(len(tomatoes))]

    by = {(r.tomate_id, r.k): r.codigo for r in table.itertuples()}
    items = [[{"k": int(k), "c": by.get((t, k))} for k in rounds] for t in order]
    for seq in items:
        for r in seq:
            if r["c"]:
                r["a"], r["b"] = f"imagenes/{r['c']}_A.jpg", f"imagenes/{r['c']}_B.jpg"
    selection = {
        "evaluador": evaluator,
        "tomates": [{"tomate_id": t, "tipo": "contradictorio" if t in bad else "control",
                     "motivos": bad.get(t, []), "codigos": [r["c"] for r in seq if r["c"]]}
                    for t, seq in zip(order, items)],
        "etiquetas_antes": {r.codigo: {"madurez": int(r.madurez), "defecto": int(r.defecto)}
                            for r in table[table["tomate_id"].isin(tomatoes)].itertuples()},
    }
    write_json(selection, out / "secuencias.json")
    key = hashlib.sha1(json.dumps(items).encode()).hexdigest()[:8]
    html = (_TEMPLATE
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__MADUREZ__", json.dumps(MADUREZ, ensure_ascii=False))
            .replace("__DEFECTO__", json.dumps(DEFECTO, ensure_ascii=False))
            .replace("__MUSO__", str(_relabel_cfg(cfg)["madurez_uso_prioritario"]))
            .replace("__EVAL__", evaluator)
            .replace("__KEY__", f"tomate-secuencias-{evaluator}-{key}"))
    page = out / f"revisar_secuencias_{evaluator}.html"
    page.write_text(html, encoding="utf-8")
    n_caps = sum(1 for seq in items for r in seq if r["c"])
    LOG.info("Página de secuencias: %s (%d tomates contradictorios + %d controles, %d capturas)",
             page, len(bad), len(controls), n_caps)
    return {"pagina": page, "contradictorios": len(bad), "controles": len(controls), "capturas": n_caps}


def monotone_fit(human: list[int], auto: list[int | None], values: list[int], w_auto: float = 0.5) -> list[int]:
    """Secuencia no decreciente más cercana a las etiquetas humanas (programación dinámica).

    Costo por ronda = |v − humano| + w_auto · |v − medición automática|. Con w_auto < 1, la medición
    solo decide cuando hay empate entre corregir una ronda u otra; si aun así hay empate, gana la
    secuencia más cercana al máximo acumulado de lo etiquetado (el defecto visto se conserva)."""
    cummax = np.maximum.accumulate(human)
    eps = 1e-3
    n, vals = len(human), sorted(values)
    cost = [[0.0] * len(vals) for _ in range(n)]
    back = [[0] * len(vals) for _ in range(n)]
    for i in range(n):
        for j, v in enumerate(vals):
            local = abs(v - human[i]) + (w_auto * abs(v - auto[i]) if auto[i] is not None else 0.0) + eps * abs(v - cummax[i])
            if i == 0:
                cost[i][j] = local
            else:
                prev = min(range(j + 1), key=lambda p: cost[i - 1][p])  # solo valores ≤ v: no decreciente
                cost[i][j], back[i][j] = cost[i - 1][prev] + local, prev
    j = min(range(len(vals)), key=lambda p: cost[n - 1][p])
    out = [0] * n
    for i in range(n - 1, -1, -1):
        out[i] = vals[j]
        j = back[i][j]
    return out


def resolve_automatic(cfg, base: str | Path | None = None, w_auto: float = 0.5) -> dict:
    """Resuelve sin intervención los tomates contradictorios y une el resultado (merge_sequences).

    Usa solo las etiquetas y las mediciones automáticas por foto (sugerencias.csv: color medido y
    detector de podredumbre entrenado con datos públicos), nunca M0, M1 ni el clasificador de calidad."""
    out = Path(cfg.ingest.labeling_dir)
    if not (out / "secuencias.json").exists():
        build_sequence_page(cfg)
    table = _table(cfg)
    bad = contradictions(table)
    sug_path = out / "sugerencias.csv"
    sug = read_table_any(sug_path) if sug_path.exists() else pd.DataFrame(columns=["codigo", "estadio_sug", "defecto_sug"])
    sug["codigo"] = sug["codigo"].str.upper()
    auto = {r.codigo: (int(float(r.estadio_sug)), int(float(r.defecto_sug))) for r in sug.itertuples()
            if str(r.estadio_sug) != "" and str(r.defecto_sug) != ""}
    rows = []
    for tid in sorted(bad):
        g = table[table["tomate_id"] == tid].sort_values("k")
        codes = list(g["codigo"])
        am = [auto[c][0] if c in auto else None for c in codes]
        ad = [auto[c][1] if c in auto else None for c in codes]
        m = monotone_fit(list(g["madurez"]), am, [1, 2, 3, 4], w_auto)
        d = monotone_fit(list(g["defecto"]), ad, [0, 1, 2], w_auto)
        rows += [{"codigo": c, "ronda": int(k) + 1, "madurez": mi, "defecto": di, "etiqueta": ""}
                 for c, k, mi, di in zip(codes, g["k"], m, d)]
    csv = out / "secuencias_auto.csv"
    pd.DataFrame(rows, columns=["codigo", "ronda", "madurez", "defecto", "etiqueta"]).to_csv(csv, index=False, encoding="utf-8-sig")
    LOG.info("Resolución automática de %d tomates contradictorios → %s", len(bad), csv)
    return merge_sequences(cfg, csv, base, method=f"automatico (w_auto={w_auto})")


def merge_sequences(cfg, csv_path: str | Path, base: str | Path | None = None, method: str = "manual") -> dict:
    """Reemplaza, en la primera pasada del reetiquetado, las capturas revisadas en secuencia y
    vuelve a unir todo con merge_relabel (madurez.csv, manifiesto). Las repeticiones ocultas no
    se tocan. El κ intra-evaluador de antes de esta revisión queda en reetiquetado_inicial.json."""
    out = Path(cfg.ingest.labeling_dir)
    sel_path = out / "secuencias.json"
    if not sel_path.exists():
        raise FileNotFoundError(f"No existe {sel_path}: primero genera la página (tomate sequence-page).")
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    base = Path(base or _seq_cfg(cfg)["base"])
    muso = _relabel_cfg(cfg)["madurez_uso_prioritario"]
    shown = {c for t in sel["tomates"] for c in t["codigos"]}

    rev = read_table_any(csv_path)
    need = {"codigo", "madurez", "defecto", "etiqueta"}
    if not need <= set(rev.columns):
        raise ValueError(f"{csv_path} debe tener las columnas {', '.join(sorted(need))}.")
    problems, new = [], {}
    for i, r in rev.iterrows():
        code = r["codigo"].upper()
        if not code:
            continue
        if code not in shown:
            problems.append(f"fila {i + 2}: el código {code} no está en la página de secuencias.")
            continue
        if str(r["etiqueta"]).strip().lower() == EXCLUDE:
            new[code] = (None, None, EXCLUDE)
            continue
        if not r["madurez"] and not r["defecto"]:
            continue
        try:
            m, d = int(r["madurez"]), int(r["defecto"])
        except ValueError:
            problems.append(f"fila {i + 2}: madurez '{r['madurez']}' o defecto '{r['defecto']}' no son números.")
            continue
        if m not in (1, 2, 3, 4) or d not in (0, 1, 2):
            problems.append(f"fila {i + 2}: madurez debe ser 1-4 y defecto 0-2.")
            continue
        new[code] = (m, d, derive_label(m, d, muso))
    if problems:
        raise ValueError("No se unió la revisión de secuencias:\n- " + "\n- ".join(problems))

    b = read_table_any(base)
    b["codigo"] = b["codigo"].str.upper()
    first = b["repeticion"].astype(str).str.strip() != "1"
    for i in b.index[first & b["codigo"].isin(new)]:
        m, d, lab = new[b.at[i, "codigo"]]
        b.loc[i, ["madurez", "defecto", "etiqueta"]] = ["" if m is None else str(m), "" if d is None else str(d), lab]
    combined = out / f"reetiquetado_{sel['evaluador']}_secuencias.csv"
    b.to_csv(combined, index=False, encoding="utf-8-sig")

    before_json, initial_json = out / "reetiquetado.json", out / "reetiquetado_inicial.json"
    if before_json.exists() and not initial_json.exists():
        initial_json.write_text(before_json.read_text(encoding="utf-8"), encoding="utf-8")
    merged = merge_relabel(cfg, combined)

    before = sel["etiquetas_antes"]
    after = _table(cfg)
    still = contradictions(after)
    summary = {}
    for kind in ("contradictorio", "control"):
        group = [t for t in sel["tomates"] if t["tipo"] == kind]
        codes = [c for t in group for c in t["codigos"] if c in new and c in before]
        def changed(c, field):
            m, d, _ = new[c]
            value = {"madurez": m, "defecto": d}[field]
            return value is not None and value != before[c][field]
        def cls(m, d):
            return derive_label(m, d, muso)
        summary[kind] = {
            "tomates": len(group),
            "capturas_revisadas": len(codes),
            "cambia_madurez": sum(changed(c, "madurez") for c in codes),
            "cambia_defecto": sum(changed(c, "defecto") for c in codes),
            "cambia_clase": sum(new[c][2] != cls(before[c]["madurez"], before[c]["defecto"]) for c in codes),
            "excluidas": sum(new[c][2] == EXCLUDE for c in codes),
            "siguen_contradictorios": sum(t["tomate_id"] in still for t in group),
        }
    result = {"metodo": method, "revision": summary, "contradictorios_en_todo_el_lote": len(still),
              "csv_combinado": str(combined), "reetiquetado": merged["distribucion"]}
    write_json(result, out / "consistencia.json")
    LOG.info("Secuencias: contradictorios %s | controles %s | quedan %d tomates contradictorios en el lote",
             summary["contradictorio"], summary["control"], len(still))
    return result


# ------------------------------------------------------------------------------- página HTML
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Revisión por secuencias · __EVAL__</title>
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
  button:disabled { opacity:.45; cursor:not-allowed; }
  main { padding:12px 18px; max-width:1700px; margin:0 auto; }
  .meta { display:flex; justify-content:space-between; color:var(--muted); font-size:14px; margin-bottom:8px; gap:10px; flex-wrap:wrap; }
  #rounds { display:grid; gap:12px; }
  .round { background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px; display:flex; flex-direction:column; gap:6px; }
  .round h2 { font-size:15px; margin:0; display:flex; justify-content:space-between; align-items:center; }
  .round img { width:100%; height:26vh; object-fit:contain; cursor:zoom-in; background:#fafafa; border-radius:4px; }
  .round .none { height:52vh; display:flex; align-items:center; justify-content:center; color:var(--muted); border:1px dashed var(--line); border-radius:4px; }
  .grp { display:grid; gap:4px; }
  .grp.m { grid-template-columns:repeat(4,1fr); } .grp.d { grid-template-columns:repeat(3,1fr); }
  .grp span { grid-column:1/-1; font-size:13px; color:var(--muted); font-weight:600; }
  .opt { padding:5px 4px; font-size:13px; line-height:1.2; border-width:2px; }
  .opt.sel { background:var(--accent); border-color:var(--accent); color:#fff; }
  .opt.x { border-style:dashed; font-size:12px; }
  .opt.x.sel { background:#6b6b66; border-color:#6b6b66; }
  .pill { padding:3px 10px; border-radius:14px; font-weight:700; color:#fff; background:#999; font-size:13px; }
  .pill.optima { background:var(--ok); } .pill.uso_prioritario { background:var(--mid); } .pill.no_apta { background:var(--bad); }
  .pill.excluir { background:#6b6b66; }
  .warn { margin-top:10px; padding:8px 12px; border-radius:8px; background:#fff4e0; border:1px solid var(--mid); display:none; font-size:14px; }
  .actions { margin-top:10px; display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  .confirm { background:var(--accent); color:#fff; border-color:var(--accent); font-weight:700; padding:8px 18px; }
  .hint { color:var(--muted); font-size:13px; margin-top:10px; line-height:1.5; }
  .done { background:#e8f5ee; border:1px solid var(--ok); padding:10px 14px; border-radius:8px; margin-bottom:10px; display:none; }
  #zoom { position:fixed; inset:0; background:rgba(0,0,0,.85); display:none; align-items:center; justify-content:center; z-index:5; cursor:zoom-out; }
  #zoom img { max-width:96vw; max-height:96vh; }
  @media (max-width:900px) { #rounds { grid-template-columns:1fr !important; } }
</style>
</head>
<body>
<header>
  <h1>Revisión por secuencias · <span>__EVAL__</span></h1>
  <div class="bar"><div id="bar"></div></div>
  <span id="count"></span>
  <button id="export" title="Descarga el CSV con tus etiquetas">Exportar CSV</button>
  <button id="importBtn" title="Recupera el avance desde un CSV exportado">Importar CSV</button>
  <input type="file" id="import" accept=".csv,text/csv" hidden>
</header>
<main>
  <div class="done" id="done">Revisaste todos los tomates. Pulsa <b>Exportar CSV</b> y copia el archivo en data/entrada.</div>
  <div class="meta"><span id="pos"></span><span>Etiqueta cada ronda: madurez y defectos (docs/07). La clase sale sola.</span></div>
  <div id="rounds"></div>
  <div class="warn" id="warn"></div>
  <div class="actions">
    <button class="confirm" id="confirm">Confirmar tomate y seguir (Enter)</button>
    <button id="prev">← Anterior</button><button id="next">Siguiente →</button>
    <button id="pending">Siguiente sin revisar</button>
  </div>
  <p class="hint">Son las fotos del <b>mismo tomate</b> en rondas sucesivas. Etiqueta cada ronda mirando también las otras:
  <b>un defecto no desaparece y la madurez no retrocede</b>. Si dos rondas se contradicen, decide cuál foto muestra mejor
  el tomate (un reflejo de luz no es una mancha; una mancha que se ve en la ronda siguiente probablemente ya estaba).
  Si una foto no sirve, marca «Imagen no válida». No se muestran las etiquetas anteriores a propósito.
  Clic en una foto para ampliarla. El avance se guarda en este navegador; exporta el CSV al terminar cada sesión.</p>
</main>
<div id="zoom"><img alt=""></div>
<script>
const ITEMS = __ITEMS__, MAD = __MADUREZ__, DEF = __DEFECTO__;
const MUSO = __MUSO__, KEY = "__KEY__", EVAL = "__EVAL__";
const NAMES = { optima: "Óptima", uso_prioritario: "Uso prioritario", no_apta: "No apta", excluir: "Imagen no válida" };
let st = { labels: {}, done: {} };
try { st = Object.assign(st, JSON.parse(localStorage.getItem(KEY) || "{}")); } catch (e) {}
let idx = Math.max(0, ITEMS.findIndex((_, i) => !st.done[i]));
const $ = x => document.getElementById(x);

function derive(l) {
  if (!l) return null;
  if (l.x) return "excluir";
  if (l.m == null || l.d == null) return null;
  if (l.d >= 2) return "no_apta";
  if (l.d === 1 || l.m >= MUSO) return "uso_prioritario";
  return "optima";
}
function save() { localStorage.setItem(KEY, JSON.stringify(st)); }
function withPhoto(seq) { return seq.filter(r => r.c); }
function complete(i) { return withPhoto(ITEMS[i]).every(r => derive(st.labels[r.c])); }
function nDone() { return ITEMS.filter((_, i) => st.done[i]).length; }

function set(code, kind, v) {
  const l = st.labels[code] || { m: null, d: null, x: false };
  if (kind === "x") l.x = !l.x; else { l[kind] = v; l.x = false; }
  st.labels[code] = l; save(); paint();
}
function zoom(src) { $("zoom").querySelector("img").src = src; $("zoom").style.display = "flex"; }
$("zoom").onclick = () => { $("zoom").style.display = "none"; };

function render() {
  const seq = ITEMS[idx];
  const box = $("rounds");
  box.style.gridTemplateColumns = `repeat(${seq.length}, 1fr)`;
  box.innerHTML = "";
  seq.forEach(r => {
    const col = document.createElement("div");
    col.className = "round";
    if (!r.c) {
      col.innerHTML = `<h2>Ronda ${r.k + 1}</h2><div class="none">Sin foto válida en esta ronda</div>`;
      box.appendChild(col); return;
    }
    col.innerHTML = `<h2>Ronda ${r.k + 1} <span class="pill" data-pill="${r.c}">—</span></h2>
      <img src="${r.a}" alt="Vista A, ronda ${r.k + 1}"><img src="${r.b}" alt="Vista B, ronda ${r.k + 1}">`;
    col.querySelectorAll("img").forEach(im => { im.onclick = () => zoom(im.src); });
    const gm = document.createElement("div"); gm.className = "grp m"; gm.innerHTML = "<span>Madurez</span>";
    MAD.forEach(o => {
      const b = document.createElement("button"); b.className = "opt"; b.dataset.c = r.c; b.dataset.k = "m"; b.dataset.v = o.v;
      b.textContent = `${o.v} · ${o.t}`; b.title = o.s; b.onclick = () => set(r.c, "m", o.v); gm.appendChild(b);
    });
    const gd = document.createElement("div"); gd.className = "grp d"; gd.innerHTML = "<span>Defectos</span>";
    DEF.forEach(o => {
      const b = document.createElement("button"); b.className = "opt"; b.dataset.c = r.c; b.dataset.k = "d"; b.dataset.v = o.v;
      b.textContent = o.t; b.title = o.s; b.onclick = () => set(r.c, "d", o.v); gd.appendChild(b);
    });
    const x = document.createElement("button"); x.className = "opt x"; x.dataset.c = r.c; x.dataset.k = "x";
    x.textContent = "Imagen no válida"; x.onclick = () => set(r.c, "x"); gd.appendChild(x);
    col.appendChild(gm); col.appendChild(gd); box.appendChild(col);
  });
  const done = nDone();
  $("pos").textContent = `Tomate ${idx + 1} de ${ITEMS.length}` + (st.done[idx] ? " · revisado" : "");
  $("count").textContent = `${done} / ${ITEMS.length}`;
  $("bar").style.width = (100 * done / ITEMS.length) + "%";
  $("done").style.display = done === ITEMS.length ? "block" : "none";
  paint();
  const nxt = ITEMS[idx + 1];
  if (nxt) withPhoto(nxt).forEach(r => { new Image().src = r.a; new Image().src = r.b; });
}
function paint() {
  document.querySelectorAll(".opt").forEach(b => {
    const l = st.labels[b.dataset.c];
    const on = b.dataset.k === "x" ? !!(l && l.x) : !!(l && !l.x && l[b.dataset.k] === +b.dataset.v);
    b.classList.toggle("sel", on);
  });
  document.querySelectorAll("[data-pill]").forEach(p => {
    const lab = derive(st.labels[p.dataset.pill]);
    p.className = "pill " + (lab || ""); p.textContent = lab ? NAMES[lab] : "—";
  });
  // aviso (no obliga): la secuencia que se está marcando retrocede
  const msgs = [];
  let bm = null, bd = null;
  withPhoto(ITEMS[idx]).forEach(r => {
    const l = st.labels[r.c];
    if (!l || l.x) return;
    if (l.m != null && bm != null && l.m < bm) msgs.push(`la madurez baja en la ronda ${r.k + 1}`);
    if (l.d != null && bd != null && l.d < bd) msgs.push(`el defecto desaparece o baja en la ronda ${r.k + 1}`);
    if (l.m != null) bm = bm == null ? l.m : Math.max(bm, l.m);
    if (l.d != null) bd = bd == null ? l.d : Math.max(bd, l.d);
  });
  $("warn").style.display = msgs.length ? "block" : "none";
  $("warn").innerHTML = msgs.length ? `<b>Revisa:</b> ${msgs.join("; ")}. Si de verdad se ve así en las fotos, puedes confirmar igual.` : "";
  $("confirm").disabled = !complete(idx);
}
function go(i) { idx = Math.min(ITEMS.length - 1, Math.max(0, i)); render(); }
function nextPending() {
  for (let s = 1; s <= ITEMS.length; s++) { const j = (idx + s) % ITEMS.length; if (!st.done[j]) return go(j); }
  render();
}
function confirm() { if (!complete(idx)) return; st.done[idx] = true; save(); nextPending(); }
$("confirm").onclick = confirm;
$("prev").onclick = () => go(idx - 1);
$("next").onclick = () => go(idx + 1);
$("pending").onclick = nextPending;
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "Escape") $("zoom").style.display = "none";
  else if (e.key === "Enter") { e.preventDefault(); confirm(); }
  else if (e.key === "ArrowLeft") go(idx - 1);
  else if (e.key === "ArrowRight") go(idx + 1);
});
$("export").onclick = () => {
  const rows = ["codigo,ronda,madurez,defecto,etiqueta"];
  ITEMS.forEach((seq, i) => {
    if (!st.done[i]) return;
    withPhoto(seq).forEach(r => {
      const l = st.labels[r.c], lab = derive(l);
      rows.push([r.c, r.k + 1, l && !l.x ? l.m : "", l && !l.x ? l.d : "", lab || ""].join(","));
    });
  });
  const blob = new Blob(["﻿" + rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = `secuencias_${EVAL}.csv`; a.click();
};
$("importBtn").onclick = () => $("import").click();
$("import").onchange = async e => {
  const lines = (await e.target.files[0].text()).replace(/^﻿/, "").split(/\r?\n/).slice(1);
  lines.forEach(line => {
    const [c, , m, d, lab] = line.split(/[;,]/).map(s => (s || "").trim());
    if (!c) return;
    const code = c.toUpperCase();
    if (lab === "excluir") st.labels[code] = { m: null, d: null, x: true };
    else if (m && d) st.labels[code] = { m: +m, d: +d, x: false };
  });
  ITEMS.forEach((_, i) => { if (complete(i)) st.done[i] = true; });
  save(); render();
};
window.addEventListener("beforeunload", save);
render();
</script>
</body>
</html>
"""

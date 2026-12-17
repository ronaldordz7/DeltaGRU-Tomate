"""Figuras y cifras del capítulo 6 de la tesis (lote piloto), reproducibles.

    .venv/bin/python scripts/figuras_tesis.py            → outputs/tesis/figuras/*.png + outputs/tesis/cifras.json

Fuentes: configs/piloto.yaml (dataset validado), data/etiquetado/ (madurez y defectos, mediciones de
color), data/raw/ y data/crops/ (imágenes) y outputs/piloto_v4_mask_cv/ (validación cruzada oficial).
Las figuras no llevan título dentro de la imagen: el número y el título van en el documento (APA 7).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from PIL import Image

from tomate.config import load_config
from tomate.dataset import IMAGENET_MEAN, IMAGENET_STD, SequenceAugment, crop_path
from tomate.eda.image_stats import image_stats
from tomate.ink import hide_numbers
from tomate.manifest import validate_dataset
from tomate.models import build_temporal
from tomate.segment import SaturationSegmenter, crop_to_mask

RUN = Path("outputs/piloto_v4_mask_cv")
OUT = Path("outputs/tesis")
FIG = OUT / "figuras"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # ranuras categóricas 1-3 (validadas)
MODEL_COLOR = {"M0": ORANGE, "M1": BLUE}
CLASS_NAMES = {"optima": "Óptima", "uso_prioritario": "Uso prioritario", "no_apta": "No apta"}
WIDTH = 6.3  # pulgadas (ancho útil de la página)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


class _CommaFormatter(ScalarFormatter):
    """Coma decimal en los ejes (convención del texto de la tesis)."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(_CommaFormatter())
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    return str(FIG / name)


def panel_label(ax, s):
    ax.text(0.0, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, va="bottom")


# --------------------------------------------------------------------------------- datos base
def load():
    cfg = load_config("configs/piloto.yaml")
    v = validate_dataset(cfg)
    caps = v.captures
    lab = pd.read_csv("data/etiquetado/madurez.csv")
    lab = lab[lab["madurez"].notna()].astype({"k": int, "madurez": int, "defecto": int})
    man = pd.read_csv(cfg.paths.manifest, dtype=str, keep_default_na=False)
    return cfg, v, caps, lab, man


def dataset_numbers(v, caps, lab, man):
    rounds = caps.groupby("k").agg(capturas=("tomate_id", "size"), tomates=("tomate_id", "nunique"))
    per_tomato = caps.groupby("tomate_id")["k"].nunique()
    excl = man["etiqueta"].str.strip().str.lower().eq("excluir").sum()
    cls_round = lab.pivot_table(index="k", columns="etiqueta", values="codigo", aggfunc="count", fill_value=0)
    mad = lab.groupby("madurez").size().to_dict()
    dfc = lab.groupby("defecto").size().to_dict()
    w = lab.pivot_table(index="tomate_id", columns="k", values="etiqueta", aggfunc="first")
    trans = {}
    for a, b in ((0, 1), (1, 2)):
        pair = w[[a, b]].dropna()
        trans[f"{a}->{b}"] = pd.crosstab(pair[a], pair[b]).to_dict()
    return {
        "imagenes_totales": int(v.report.n_images), "imagenes_excluidas": int(excl),
        "tomates": int(v.report.n_tomatoes), "capturas_validas": int(len(caps)),
        "capturas_por_ronda": {int(k): int(r.capturas) for k, r in rounds.iterrows()},
        "tomates_por_n_rondas": {int(k): int(c) for k, c in per_tomato.value_counts().sort_index().items()},
        "muestras_utiles": int(v.samples["muestras_utiles"].sum()),
        "hallazgos": json.loads((RUN / "dataset" / "validacion.json").read_text())["hallazgos_por_codigo"],
        "categoria_por_ronda_3clases": {int(k): {c: int(n) for c, n in r.items()} for k, r in cls_round.iterrows()},
        "categoria_2clases": {int(c): int(n) for c, n in caps["label"].value_counts().sort_index().items()},
        "madurez": {int(k): int(n) for k, n in mad.items()}, "defecto": {int(k): int(n) for k, n in dfc.items()},
        "transiciones": trans,
    }


# ------------------------------------------------------------------------------- figuras EDA
def fig_stages(cfg, caps):
    """Etapas del procesamiento de una captura: foto → máscara → recorte → aumento → entrada normalizada."""
    r = caps[(caps["tomate_id"] == "T001") & (caps["k"] == 0)].iloc[0]
    raw = Image.open(Path(cfg.paths.raw_dir) / r["path_A"]).convert("RGB")
    seg = SaturationSegmenter()
    mask = seg.mask(raw)
    crop = crop_to_mask(raw, mask, 224, cfg.segment.margin, "gray")
    rng_params = {"hflip": True, "vflip": False, "angle": 12.0, "brightness": 1.08, "contrast": 0.93}
    aug = SequenceAugment.apply(crop, rng_params)
    x = (np.asarray(aug, float) / 255 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    shown = (x - x.min()) / (x.max() - x.min())
    labeled = hide_numbers(raw)
    panels = [
        ("(a) Original", np.asarray(raw)),
        ("(b) Máscara", mask),
        ("(c) Recorte", np.asarray(crop)),
        ("(d) Aumento", np.asarray(aug)),
        ("(e) Normalizada", shown),
        ("(f) Número tapado", np.asarray(labeled)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.6))
    for ax, (t, im) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(t, fontsize=8, color=INK, loc="left")
        ax.axis("off")
    fig.tight_layout(h_pad=1.2)
    return save(fig, "fig_etapas_procesamiento.png"), {"tomate": "T001", "ronda": 1, "vista": "A",
                                                       "fraccion_mascara": float(mask.mean())}


def image_quality(cfg, man):
    rows = []
    for _, m in man.iterrows():
        p = Path(cfg.paths.raw_dir) / m["archivo"]
        if p.exists():
            s = image_stats(p)
            s["excluida"] = m["etiqueta"].strip().lower() == "excluir"
            rows.append(s)
    return pd.DataFrame(rows)


def fig_quality(q):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    for ax, key, xl, lab in ((axes[0], "brillo", "Brillo medio (V de HSV, 0-255)", "(a)"),
                             (axes[1], "nitidez", "Nitidez (varianza del laplaciano)", "(b)")):
        col = key
        ok, ex = q.loc[~q["excluida"], col], q.loc[q["excluida"], col]
        bins = np.histogram_bin_edges(q[col].clip(upper=q[col].quantile(0.99)), 20)
        ax.hist([ok, ex], bins=bins, stacked=True, color=[BLUE, ORANGE], edgecolor="white", linewidth=0.6)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel("Imágenes", fontsize=8)
        ax.grid(axis="x", visible=False)
        panel_label(ax, lab)
    axes[0].legend(["Válidas", "Excluidas"], frameon=False, fontsize=8)
    fig.tight_layout()
    return save(fig, "fig_calidad_imagen.png")


def fig_categories(lab):
    order = ["optima", "uso_prioritario", "no_apta"]
    colors = [BLUE, ORANGE, AQUA]
    t = lab.pivot_table(index="k", columns="etiqueta", values="codigo", aggfunc="count", fill_value=0)[order]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    x = np.arange(len(t))
    wbar = 0.26
    for i, (c, col) in enumerate(zip(order, colors)):
        bars = ax.bar(x + (i - 1) * wbar, t[c], wbar - 0.03, color=col, label=CLASS_NAMES[c])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, int(b.get_height()), ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [f"Ronda {k + 1}" for k in t.index])
    ax.set_ylabel("Capturas", fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.15))
    fig.tight_layout()
    return save(fig, "fig_categorias_ronda.png")


def fig_color(lab):
    sug = pd.read_csv("data/etiquetado/sugerencias.csv", dtype={"codigo": str})
    d = lab.merge(sug, on="codigo")
    d["hue"] = d[["hue_A", "hue_B"]].mean(axis=1)
    d["rojo"] = d[["frac_rojo_A", "frac_rojo_B"]].mean(axis=1) * 100
    names = {1: "1 · Verde o\npintón", 2: "2 · Rojo claro /\nanaranjado", 3: "3 · Rojo firme", 4: "4 · Sobremaduro"}
    levels = [m for m in sorted(d["madurez"].unique())]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
    for ax, col, yl, lab_ in ((axes[0], "hue", "Ángulo de tono h° (CIELAB)", "(a)"),
                              (axes[1], "rojo", "Superficie roja (%)", "(b)")):
        data = [d.loc[d["madurez"] == m, col].dropna() for m in levels]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops={"color": INK, "linewidth": 1.4},
                        boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE}, whiskerprops={"color": BLUE},
                        capprops={"color": BLUE}, flierprops={"marker": "o", "markersize": 3, "markerfacecolor": BLUE,
                                                              "markeredgecolor": "white"})
        ax.set_xticks(range(1, len(levels) + 1), [names[m] + f"\n(n = {len(x)})" for m, x in zip(levels, data)], fontsize=7)
        ax.set_ylabel(yl, fontsize=8)
        ax.grid(axis="x", visible=False)
        panel_label(ax, lab_)
    fig.tight_layout()
    stats = d.groupby("madurez")[["hue", "rojo"]].median().round(1).to_dict()
    from scipy.stats import spearmanr
    rho, p = spearmanr(d["madurez"], d["hue"])
    return save(fig, "fig_color_madurez.png"), {"mediana_por_madurez": stats, "spearman_hue": [float(rho), float(p)],
                                                "n": int(len(d))}


# ------------------------------------------------------------------------- entrenamiento y evaluación
def histories():
    rows = []
    for f in sorted(RUN.glob("pliegue*/models/*_history.json")):
        mode, seed = f.stem.replace("_history", "").split("_seed")
        for h in json.loads(f.read_text()):
            rows.append({"pliegue": int(f.parent.parent.name[-1]), "model": mode, "seed": int(seed), **h})
    return pd.DataFrame(rows)


def fig_curves(h):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    for ax, col, yl, lab in ((axes[0], "train_loss", "Pérdida de entrenamiento", "(a)"),
                             (axes[1], "val_f1_macro", "F1 macro de validación", "(b)")):
        for mode in ("M0", "M1"):
            g = h[h["model"] == mode].groupby("epoch")[col]
            m, n = g.mean(), g.size()
            m = m[n == n.max()]  # solo épocas con las 25 corridas (la detención temprana acorta algunas)
            ax.plot(m.index, m.values, color=MODEL_COLOR[mode], lw=2)
            # en la pérdida las dos curvas terminan juntas: se separan las etiquetas en vertical
            dy = (5 if mode == "M0" else -5) if col == "train_loss" else 0
            ax.annotate(mode, (m.index[-1], m.values[-1]), xytext=(4, dy), textcoords="offset points",
                        color=INK, fontsize=8, fontweight="bold", va="center")
        ax.set_xlabel("Época", fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        panel_label(ax, lab)
    fig.tight_layout()
    best = h.loc[h.groupby(["pliegue", "model", "seed"])["val_f1_macro"].idxmax()]
    summary = best.groupby("model").agg(epoca_mejor_media=("epoch", "mean"), f1_val_mejor_media=("val_f1_macro", "mean"))
    epochs = h.groupby(["pliegue", "model", "seed"])["epoch"].max().groupby("model").mean()
    return save(fig, "fig_curvas_entrenamiento.png"), {
        m: {"epoca_mejor_media": round(float(summary.at[m, "epoca_mejor_media"]), 1),
            "f1_val_mejor_media": round(float(summary.at[m, "f1_val_mejor_media"]), 3),
            "epocas_entrenadas_media": round(float(epochs[m]), 1), "corridas": int(h[h.model == m].groupby(["pliegue", "seed"]).ngroups)}
        for m in ("M0", "M1")}


def fig_confusion(cfg):
    mt = json.loads((RUN / "metrics" / "metrics_test.json").read_text())
    names = ["Óptima", "Usar pronto"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
    out = {}
    for ax, mode, lab in ((axes[0], "M0", "(a) M0, modelo de referencia"), (axes[1], "M1", "(b) M1, modelo temporal")):
        cm = np.array(mt["summary"][mode]["confusion_matrix_sum"], float)
        out[mode] = cm.astype(int).tolist()
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(cm[i, j])}\n({cmn[i, j]:.0%})", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], names, fontsize=8)
        ax.set_yticks([0, 1], names, fontsize=8)
        ax.set_xlabel("Categoría predicha (ronda siguiente)", fontsize=8)
        ax.set_ylabel("Categoría real", fontsize=8)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(lab, fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    return save(fig, "fig_matrices_confusion.png"), out


def fig_review(cfg):
    """Cobertura frente a exactitud y F1 (curva exploratoria sobre la prueba) y, marcado con una estrella,
    el resultado con el umbral elegido en validación (el que se informa). Sin título: va en el documento (APA)."""
    from matplotlib.ticker import FuncFormatter

    mt = json.loads((RUN / "metrics" / "metrics_test.json").read_text())
    rv = json.loads((RUN / "metrics" / "revisar_validacion.json").read_text())
    sel, triv = mt["revisar"], mt["revisar"]["_referencia_trivial"]
    comma = lambda d: FuncFormatter(lambda v, _: f"{v:.{d}f}".replace(".", ","))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
    for ax, key, yl, lab, scale, d, tx in ((axes[0], "accuracy", "Exactitud (%)", "(a)", 100, 0, 0.99),
                                           (axes[1], "f1_macro", "F1-score macro", "(b)", 1, 2, 0.01)):
        for mode in ("M0", "M1"):
            pts = sorted(sel[mode]["umbrales"], key=lambda u: -u["cobertura"])
            x = [100 * u["cobertura"] for u in pts]
            y = [scale * u[key] for u in pts]
            ax.plot(x, y, color=MODEL_COLOR[mode], lw=1.6, marker="o", ms=3.5, mec="white", mew=0.8)
            v = _validated(rv, mode)
            if v:
                ax.plot(100 * v["cobertura"], scale * v[key], marker="*", ms=11, color=MODEL_COLOR[mode],
                        mec="white", mew=0.8, zorder=5)
            ax.annotate(mode, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", color=INK,
                        fontsize=8, fontweight="bold", va="center")
        ax.axhline(scale * triv[key], color=INK2, lw=0.9, ls="--")
        ax.text(tx, scale * triv[key], "Referencia trivial", transform=ax.get_yaxis_transform(), ha="right" if tx > 0.5 else "left",
                va="bottom", fontsize=7, color=INK2)
        ax.invert_xaxis()
        ax.set_xlabel("Casos que responde el modelo (%)", fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.yaxis.set_major_formatter(comma(d))
        panel_label(ax, lab)
    star = plt.Line2D([], [], marker="*", ls="", color=INK2, ms=9, label="Resultado con el umbral elegido en validación")
    curve = plt.Line2D([], [], marker="o", color=INK2, ms=3.5, lw=1.6, label="Curva exploratoria sobre la prueba")
    fig.legend(handles=[curve, star], loc="upper center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return save(fig, "fig_opcion_revisar.png")


def _validated(rv, mode):
    """Resultado agrupado con el umbral de validación de cada pliegue (revisar_validacion.json)."""
    m = rv.get(mode) or rv.get("modelos", {}).get(mode)
    if not m:
        return None
    m = m.get("agrupado", m)
    return m if {"cobertura", "accuracy", "f1_macro"} <= set(m) else None


def model_sizes(cfg):
    out = {}
    for mode in ("M0", "M1"):
        m = build_temporal(cfg, mode, feat_dim=1280)
        out[mode] = {"entrada_gru": int(m.gru_input_dim),
                     "parametros_temporales": int(sum(p.numel() for p in m.parameters())),
                     "parametros_gru": int(sum(p.numel() for p in m.gru.parameters()))}
    return out


def results():
    mt = json.loads((RUN / "metrics" / "metrics_test.json").read_text())
    st = json.loads((RUN / "metrics" / "stats.json").read_text())
    rv = json.loads((RUN / "metrics" / "revisar_validacion.json").read_text())
    folds = {}
    for i in range(5):
        f = json.loads((RUN / f"pliegue{i}" / "metrics" / "metrics_test.json").read_text())["summary"]
        s = json.loads((RUN / f"pliegue{i}" / "dataset" / "muestras_por_conjunto.json").read_text())
        folds[i] = {"muestras": {k: v["muestras"] for k, v in s.items()}, "tomates": {k: v["tomates"] for k, v in s.items()},
                    "f1": {m: round(f[m]["f1_macro"]["mean"], 3) for m in ("M0", "M1")}}
    probes = [json.loads((RUN / f"pliegue{i}" / "metrics" / "linear_probe.json").read_text()) for i in range(5)]
    return {"resumen": {m: {k: v for k, v in mt["summary"][m].items() if isinstance(v, dict)} | {
                "n_tomatoes": mt["summary"][m]["n_tomatoes"]} for m in ("M0", "M1")},
            "per_seed": mt["per_seed"], "hipotesis": st["hypothesis_test"], "revisar_validacion": rv,
            "revisar_curva": mt["revisar"], "pliegues": folds,
            "linear_probe": {w: [round(p[w]["f1_macro"], 3) for p in probes] for w in probes[0]}}


EVIDENCIA = [("T053", "A"), ("T053", "B"), ("T005", "A"), ("T005", "B")]  # deterioro visible / se mantiene óptimo


def fig_evidence(lab):
    """Anexo de evidencias: fotografías originales de dos tomates en las tres rondas (vistas A y B)."""
    raw = Path("data/raw")
    cat = {(r.tomate_id, int(r.k)): r.etiqueta for r in lab.itertuples()} if "etiqueta" in lab else {}
    fig, axes = plt.subplots(len(EVIDENCIA), 3, figsize=(WIDTH, 8.6))
    for i, (t, vista) in enumerate(EVIDENCIA):
        files = sorted((raw / t).glob(f"{t}_{vista}_*.jpg"))
        for k in range(3):
            ax = axes[i, k]
            ax.axis("off")
            if k < len(files):
                im = Image.open(files[k]).convert("RGB")
                im.thumbnail((900, 1200))
                ax.imshow(im)
            c = CLASS_NAMES.get(cat.get((t, k), ""), "")
            ax.set_title(f"Ronda {k + 1}" + (f" · {c}" if c else ""), fontsize=7.5, color=INK, pad=3)
            if k == 0:
                ax.text(-0.06, 0.5, f"{t} · vista {vista}", transform=ax.transAxes, rotation=90, va="center",
                        ha="right", fontsize=8, fontweight="bold", color=INK)
    fig.tight_layout(w_pad=0.6, h_pad=0.9)
    return save(fig, "fig_evidencia_rondas.png")


def fig_crisp_dm():
    """Ciclo CRISP-DM (Chapman et al., 2000) con las fases ejecutadas en el estudio resaltadas."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fases = ["1. Comprensión\ndel negocio", "2. Comprensión\nde los datos", "3. Preparación\nde los datos",
             "4. Modelado", "5. Evaluación", "6. Despliegue"]
    ang = np.deg2rad([90, 30, -30, -90, -150, 150])
    R = 1.0
    fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 4.4))
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.45, 1.45); ax.set_aspect("equal"); ax.axis("off")
    pos = [(R * np.cos(a) * 1.25, R * np.sin(a)) for a in ang]
    for j, ((x, y), f) in enumerate(zip(pos, fases)):
        done = j < 5
        ax.add_patch(FancyBboxPatch((x - 0.42, y - 0.17), 0.84, 0.34, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc="#dcebfb" if done else "white", ec=BLUE if done else INK2, lw=1.2,
                                    ls="-" if done else "--"))
        ax.text(x, y, f, ha="center", va="center", fontsize=7.5, color=INK)
    for j in range(6):
        (x0, y0), (x1, y1) = pos[j], pos[(j + 1) % 6]
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), shrinkA=26, shrinkB=26, arrowstyle="-|>", mutation_scale=9,
                                     color=INK2, lw=1, connectionstyle="arc3,rad=-0.18"))
    # iteraciones realizadas: evaluación -> preparación (reetiquetado) y comprensión de datos <-> preparación
    ax.add_patch(FancyArrowPatch(pos[4], pos[2], shrinkA=30, shrinkB=30, arrowstyle="-|>", mutation_scale=9,
                                 color=ORANGE, lw=1.2, connectionstyle="arc3,rad=0.25"))
    ax.text(0.05, -0.33, "Iteración:\nreetiquetado", ha="center", va="center", fontsize=6.5, color=ORANGE)
    ax.add_patch(FancyBboxPatch((-0.3, -0.06), 0.6, 0.3, boxstyle="round,pad=0.02", fc="#f4f4f4", ec=INK2, lw=0.8))
    ax.text(0, 0.09, "Datos", ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
    ax.plot([], [], marker="s", ls="", ms=8, mfc="#dcebfb", mec=BLUE, label="Fase ejecutada")
    ax.plot([], [], marker="s", ls="", ms=8, mfc="white", mec=INK2, label="Fase fuera del alcance de esta etapa")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=7, frameon=False)
    return save(fig, "fig_crisp_dm.png")


def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, v, caps, lab, man = load()
    cifras = {"dataset": dataset_numbers(v, caps, lab, man)}
    cifras["figuras"] = {}
    cifras["figuras"]["etapas"], cifras["ejemplo_etapas"] = fig_stages(cfg, caps)
    q = image_quality(cfg, man)
    q.to_csv(OUT / "calidad_imagen.csv", index=False)
    num = q.select_dtypes("number").columns
    cifras["calidad_imagen"] = {"validas": q.loc[~q["excluida"], num].describe().round(2).to_dict(),
                                "excluidas": q.loc[q["excluida"], num].describe().round(2).to_dict()}
    cifras["figuras"]["calidad"] = fig_quality(q)
    cifras["figuras"]["categorias"] = fig_categories(lab)
    cifras["figuras"]["color"], cifras["color_madurez"] = fig_color(lab)
    h = histories()
    cifras["figuras"]["curvas"], cifras["entrenamiento"] = fig_curves(h)
    cifras["figuras"]["confusion"], cifras["confusion"] = fig_confusion(cfg)
    cifras["figuras"]["revisar"] = fig_review(cfg)
    cifras["figuras"]["evidencia"] = fig_evidence(lab)
    cifras["figuras"]["crisp_dm"] = fig_crisp_dm()
    cifras["modelos"] = model_sizes(cfg)
    cifras["resultados"] = results()
    seg = json.loads((Path("outputs/piloto_v4_mask_cv/pliegue0/dataset") / "segmentacion.json").read_text()) \
        if (Path("outputs/piloto_v4_mask_cv/pliegue0/dataset") / "segmentacion.json").exists() else None
    cifras["segmentacion"] = seg
    (OUT / "cifras.json").write_text(json.dumps(cifras, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: cifras[k] for k in ("dataset", "entrenamiento", "modelos", "color_madurez")}, indent=1,
                     ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

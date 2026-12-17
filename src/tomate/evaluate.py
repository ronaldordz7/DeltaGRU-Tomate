"""Métricas de la variable dependiente (sección 3.3, ecuaciones 7-13).

F1-macro (indicador principal), exactitud, precisión macro, recall macro, matriz de confusión
y MAE de los días restantes (solo sobre días OBSERVADOS, es decir, tomates no censurados).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from .utils import run_dir, write_json


def classification_metrics(y_true, y_pred, n_classes: int = 3) -> dict:
    labels = list(range(n_classes))
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "f1_per_class": f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def mae_days(df: pd.DataFrame) -> dict:
    obs = df[~df["censored"].astype(bool) & df["days_true"].notna()]
    allv = df[df["days_true"].notna()]
    return {
        "mae_days_observed": float(np.mean(np.abs(obs["days_true"] - obs["days_pred"]))) if len(obs) else None,
        "mae_days_incl_estimated": float(np.mean(np.abs(allv["days_true"] - allv["days_pred"]))) if len(allv) else None,
        "n_observed": int(len(obs)),
    }


REVIEW_DEFAULT = {"umbral": 0.65, "umbrales": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75]}


def _review_cfg(cfg) -> dict:
    rc = dict((cfg.get("eval", {}) or {}).get("revisar", {}) or {})
    return {"umbral": float(rc.get("umbral", REVIEW_DEFAULT["umbral"])),
            "umbrales": [float(t) for t in rc.get("umbrales", REVIEW_DEFAULT["umbrales"])],
            "cobertura_min": float(rc.get("cobertura_min", 0.5))}


def choose_threshold(val_preds: pd.DataFrame, n_classes: int, thresholds: list[float], min_coverage: float) -> dict[str, float]:
    """Umbral por modelo elegido SOLO con validación: el de mayor F1-macro entre los que responden al
    menos `min_coverage` de los casos (empate: el más bajo, que responde más)."""
    chosen = {}
    for mode, part in val_preds.groupby("model"):
        e = seed_ensemble(part, n_classes)
        y, yp, conf = e["y_true"].to_numpy(int), e["y_pred"].to_numpy(int), e["confianza"].to_numpy()
        best = (-1.0, min(thresholds))
        for t in sorted(thresholds):
            keep = conf >= t
            if keep.mean() < min_coverage or not keep.any():
                continue
            f1 = f1_score(y[keep], yp[keep], average="macro", labels=list(range(n_classes)), zero_division=0)
            if f1 > best[0] + 1e-12:
                best = (f1, t)
        chosen[mode] = float(best[1])
    return chosen


def apply_threshold(test_preds: pd.DataFrame, n_classes: int, chosen: dict[str, float]) -> pd.DataFrame:
    rows = []
    for mode, part in test_preds.groupby("model"):
        e = seed_ensemble(part, n_classes).assign(model=mode, umbral=chosen[mode])
        e["responde"] = e["confianza"] >= e["umbral"]
        rows.append(e)
    return pd.concat(rows, ignore_index=True)


def summarize_validated_review(decisions: pd.DataFrame, n_classes: int) -> dict:
    """Métricas agrupadas de la opción «revisar» con umbrales elegidos en validación (pliegue a pliegue)."""
    out = {}
    for mode, d in decisions.groupby("model"):
        k = d["responde"].to_numpy()
        y, yp = d["y_true"].to_numpy(int), d["y_pred"].to_numpy(int)
        out[mode] = {"n": int(len(d)), "cobertura": float(k.mean()), "n_respondidos": int(k.sum()),
                     "umbrales_por_pliegue": d.groupby("pliegue")["umbral"].first().tolist() if "pliegue" in d else None,
                     **(_scores(y[k], yp[k], n_classes) if k.any() else {})}
    return out


def seed_ensemble(part: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    """Promedia las probabilidades de las semillas por muestra: el modelo que se usaría en el restaurante."""
    pcols = [f"p{c}" for c in range(n_classes)]
    g = part.groupby(["tomate_id", "k"], as_index=False).agg(y_true=("y_true", "first"), **{c: (c, "mean") for c in pcols})
    probs = g[pcols].to_numpy()
    g["y_pred"] = probs.argmax(1)
    g["confianza"] = probs.max(1)
    return g


def _scores(y, p, n_classes: int) -> dict:
    labels = list(range(n_classes))
    return {"accuracy": float(accuracy_score(y, p)),
            "f1_macro": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
            "recall_macro": float(recall_score(y, p, average="macro", labels=labels, zero_division=0)),
            "por_clase_cubiertas": np.bincount(np.asarray(y, int), minlength=n_classes).tolist()}


def selective_metrics(preds: pd.DataFrame, n_classes: int, thresholds: list[float]) -> dict:
    """Opción «revisar»: el modelo responde solo si su confianza (probabilidad máxima del ensamble de
    semillas) es ≥ umbral; si no, la salida es «revisar» y decide una persona.

    Por umbral: cobertura (fracción de casos que responde) y métricas SOLO sobre los casos respondidos.
    Incluye la referencia trivial «siempre la clase más frecuente», que debe superarse."""
    out = {}
    for mode, part in preds.groupby("model"):
        e = seed_ensemble(part, n_classes)
        y, yp, conf = e["y_true"].to_numpy(int), e["y_pred"].to_numpy(int), e["confianza"].to_numpy()
        rows = []
        for t in thresholds:
            keep = conf >= t
            row = {"umbral": t, "cobertura": float(keep.mean()), "n_respondidos": int(keep.sum()), "n_revisar": int((~keep).sum())}
            if keep.sum():
                row |= _scores(y[keep], yp[keep], n_classes)
            rows.append(row)
        out[mode] = {"n": int(len(e)), "sin_revisar": _scores(y, yp, n_classes), "umbrales": rows}
    y_all = seed_ensemble(preds[preds["model"] == sorted(out)[0]], n_classes)["y_true"].to_numpy(int)
    majority = int(np.bincount(y_all, minlength=n_classes).argmax())
    out["_referencia_trivial"] = {"clase": majority, **_scores(y_all, np.full_like(y_all, majority), n_classes)}
    return out


def plot_selective(cfg, sel: dict, path: str | Path, chosen: float, subtitle: bool = True) -> None:
    """Cobertura (eje x) frente a exactitud y F1-macro de los casos respondidos, M0 y M1 (estilo dataviz)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"M0": "#f47230", "M1": "#257de0"}  # ranuras categóricas 2 y 1 (validadas)
    ref = sel["_referencia_trivial"]
    modes = [m for m in sorted(sel) if not m.startswith("_")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for ax, key, title in ((axes[0], "accuracy", "Exactitud de los casos respondidos"),
                           (axes[1], "f1_macro", "F1-macro de los casos respondidos")):
        for mode in modes:
            pts = [(r["cobertura"] * 100, r[key], r["umbral"]) for r in sel[mode]["umbrales"] if key in r]
            xs, ys, ts = zip(*pts)
            ax.plot(xs, ys, color=colors.get(mode, ink), lw=2, marker="o", ms=5, mec="white", mew=1.2, zorder=3)
            ax.annotate(mode, (xs[0], ys[0]), xytext=(6, 0), textcoords="offset points", va="center",
                        color=ink, fontsize=9, fontweight="bold")
            for x, yv, t in zip(xs, ys, ts):
                if abs(t - chosen) < 1e-9:
                    ax.annotate(f"{yv:.0%}" if key == "accuracy" else f"{yv:.2f}", (x, yv), xytext=(0, 8),
                                textcoords="offset points", ha="center", color=ink, fontsize=8)
        ax.axhline(ref[key], color=ink2, lw=1, ls="--", zorder=1)
        ax.annotate("siempre «%s»" % cfg.data.classes[ref["clase"]], (0.01, ref[key]), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", color=ink2, fontsize=8)
        ax.set_title(title, color=ink, fontsize=10, loc="left")
        ax.set_xlabel("Casos que responde el modelo (%) · el resto: «revisar»", color=ink2, fontsize=8)
        lowest = min(r["cobertura"] for m in modes for r in sel[m]["umbrales"]) * 100
        ax.set_xlim(102, max(0, lowest - 4))
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=8, length=0)
        if key == "accuracy":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    if subtitle:
        fig.suptitle("Opción «revisar»: curva sobre la prueba, todos los umbrales (exploratoria)", color=ink2, fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_predictions(cfg, preds: pd.DataFrame, split: str = "test") -> dict:
    """Métricas por modelo y semilla, y su media ± desviación estándar entre semillas."""
    n_classes = len(cfg.data.classes)
    part = preds[preds["split"] == split]
    per_seed, summary = [], {}
    for (mode, seed), g in part.groupby(["model", "seed"]):
        m = classification_metrics(g["y_true"], g["y_pred"], n_classes) | mae_days(g)
        per_seed.append({"model": mode, "seed": int(seed), **m})
    per_seed_df = pd.DataFrame(per_seed)
    scalar = ["f1_macro", "accuracy", "precision_macro", "recall_macro", "mae_days_observed", "mae_days_incl_estimated"]
    for mode, g in per_seed_df.groupby("model"):
        summary[mode] = {
            m: {"mean": float(g[m].astype(float).mean()), "std": float(g[m].astype(float).std(ddof=1)) if len(g) > 1 else 0.0}
            for m in scalar
            if g[m].notna().any()
        }
        summary[mode]["confusion_matrix_sum"] = np.sum(np.stack(g["confusion_matrix"].map(np.array)), axis=0).tolist()
        summary[mode]["n_seeds"] = int(len(g))
        summary[mode]["n_samples_per_seed"] = int(len(part[(part["model"] == mode)]) / max(len(g), 1))
        summary[mode]["n_tomatoes"] = int(part[part["model"] == mode]["tomate_id"].nunique())
    rc = _review_cfg(cfg)
    thresholds = sorted(set(rc["umbrales"]) | {rc["umbral"]})
    sel = selective_metrics(part, n_classes, thresholds)
    sel["_umbral_elegido"] = rc["umbral"]
    out = {"split": split, "summary": summary, "per_seed": per_seed, "revisar": sel}
    write_json(out, run_dir(cfg) / "metrics" / f"metrics_{split}.json")
    plot_confusion(cfg, summary, run_dir(cfg) / "figures" / f"confusion_{split}.png")
    plot_selective(cfg, sel, run_dir(cfg) / "figures" / f"revisar_{split}.png", rc["umbral"])
    return out


def plot_confusion(cfg, summary: dict, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(cfg.data.classes)
    modes = sorted(summary)
    fig, axes = plt.subplots(1, len(modes), figsize=(4.2 * len(modes), 3.8))
    axes = np.atleast_1d(axes)
    for ax, mode in zip(axes, modes):
        cm = np.array(summary[mode]["confusion_matrix_sum"], dtype=float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{int(cm[i, j])}\n{cmn[i, j]:.0%}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_xlabel("Predicha (t+24)")
        ax.set_ylabel("Real (t+24)")
        ax.set_title(f"{mode} (suma de {summary[mode]['n_seeds']} semillas)", fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

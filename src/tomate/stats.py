"""Contraste de la hipótesis y concordancia entre evaluadores.

- bootstrap_delta_f1: ΔF1 = F1-macro(M1) − F1-macro(M0) con remuestreo PAREADO por tomate
  (supuesto d, sección 4.1). En cada réplica se remuestrean tomates de prueba con reemplazo
  y se calcula ΔF1 promediando las semillas. IC percentil y p unilateral (H1: ΔF1 > 0).
- cohen_kappa: concordancia entre los dos evaluadores (κ simple y ponderado cuadrático, ordinal).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from .utils import run_dir, write_json


def _f1(y_true, y_pred, n_classes):
    return f1_score(y_true, y_pred, average="macro", labels=list(range(n_classes)), zero_division=0)


def _f1_from_cm(cm: np.ndarray) -> np.ndarray:
    """F1-macro desde matrices de confusión [..., C, C] (filas = real). Igual que sklearn con zero_division=0."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    fp = cm.sum(-2) - tp
    fn = cm.sum(-1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1.mean(-1)


def bootstrap_delta_f1(
    preds: pd.DataFrame,
    n_classes: int = 3,
    n_iter: int = 10000,
    ci: float = 0.95,
    seed: int = 0,
    model_a: str = "M1",
    model_b: str = "M0",
    split: str = "test",
) -> dict:
    part = preds[preds["split"] == split]
    seeds = sorted(set(part[part["model"] == model_a]["seed"]) & set(part[part["model"] == model_b]["seed"]))
    tomatoes = np.array(sorted(part["tomate_id"].unique()))
    t_index = {t: i for i, t in enumerate(tomatoes)}
    # Matriz de confusión por (modelo, semilla, tomate): cm[m, s, t] de C×C.
    modes = (model_a, model_b)
    cm = np.zeros((2, len(seeds), len(tomatoes), n_classes, n_classes), dtype=np.int64)
    for mi, mode in enumerate(modes):
        for si, s in enumerate(seeds):
            g = part[(part["model"] == mode) & (part["seed"] == s)]
            ti = g["tomate_id"].map(t_index).values
            np.add.at(cm[mi, si], (ti, g["y_true"].values.astype(int), g["y_pred"].values.astype(int)), 1)

    def delta(counts: np.ndarray) -> float:
        """counts[t] = veces que se eligió el tomate t en la réplica."""
        total = np.einsum("t,mstij->msij", counts, cm)  # [2, S, C, C]
        f1 = _f1_from_cm(total)  # [2, S]
        return float(np.mean(f1[0] - f1[1]))

    observed = delta(np.ones(len(tomatoes)))
    rng = np.random.default_rng(seed)
    boots = np.array([
        delta(np.bincount(rng.integers(0, len(tomatoes), len(tomatoes)), minlength=len(tomatoes)))
        for _ in range(n_iter)
    ])
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    return {
        "comparison": f"{model_a} - {model_b}",
        "delta_f1_macro": observed,
        "ci_level": ci,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_one_sided": float((np.sum(boots <= 0) + 1) / (n_iter + 1)),
        "n_tomatoes": int(len(tomatoes)),
        "n_seeds": len(seeds),
        "n_iter": n_iter,
        "supports_h1": bool(lo > 0),
    }


def cohen_kappa(captures: pd.DataFrame) -> dict:
    both = captures[["label_ev1", "label_ev2"]].dropna()
    if both.empty:
        return {"kappa": None, "kappa_quadratic": None, "n": 0}
    a, b = both["label_ev1"].astype(int), both["label_ev2"].astype(int)
    return {
        "kappa": float(cohen_kappa_score(a, b)),
        "kappa_quadratic": float(cohen_kappa_score(a, b, weights="quadratic")),
        "agreement": float((a == b).mean()),
        "n": int(len(both)),
    }


def run_stats(cfg, preds: pd.DataFrame, captures: pd.DataFrame) -> dict:
    out = {
        "hypothesis_test": bootstrap_delta_f1(
            preds, len(cfg.data.classes), cfg.eval.bootstrap_iters, cfg.eval.ci, cfg.seed
        ),
        "inter_rater": cohen_kappa(captures),
    }
    write_json(out, run_dir(cfg) / "metrics" / "stats.json")
    return out

"""Construcción de muestras longitudinales y de los días restantes de aptitud.

Una muestra en el instante t (captura k) usa:
    - las capturas k−2, k−1, k   (t−48, t−24, t)          -> secuencia de la GRU
    - la captura 0               (ingreso, z0)             -> cambio desde el ingreso Δz⁽⁰⁾
    - la etiqueta de la captura k+1 (t+24)                -> objetivo de clasificación
    - los días restantes de aptitud en k                  -> objetivo de regresión (ecuación 12)
Las ventanas con capturas faltantes se excluyen (supuesto b, sección 4.1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

UNFIT = 2  # índice de la categoría "no_apta"


def _first_unfit(labels_by_k: dict[int, int], unfit_by_k: dict[int, bool] | None = None) -> int | None:
    """Primera captura «no apta». Con `unfit_by_k` (columna `unfit` de build_captures) vale también
    cuando el clasificador agrupa «no apta» con otra clase (piloto de dos clases)."""
    for k in sorted(labels_by_k):
        if (unfit_by_k[k] if unfit_by_k is not None else labels_by_k[k] >= UNFIT):
            return k
    return None


def _unfit_map(g: pd.DataFrame) -> dict[int, bool] | None:
    return dict(zip(g["k"], g["unfit"].astype(bool))) if "unfit" in g else None


def _median_gap_to_unfit(captures: pd.DataFrame, reference_ids: set[str]) -> dict[int, float]:
    """Para cada categoría L < no_apta: mediana de días entre la primera captura con L y la primera no_apta,
    calculada sobre tomates de referencia (entrenamiento) que sí llegaron a no_apta."""
    gaps: dict[int, list[int]] = {}
    for tid, g in captures[captures["tomate_id"].isin(reference_ids)].groupby("tomate_id"):
        lab = dict(zip(g["k"], g["label"]))
        unfit = _unfit_map(g)
        k_unfit = _first_unfit(lab, unfit)
        if k_unfit is None:
            continue
        for level in range(UNFIT):
            ks = [k for k, v in lab.items() if v == level and k < k_unfit and not (unfit or {}).get(k, False)]
            if ks:
                gaps.setdefault(level, []).append(k_unfit - min(ks))
    return {level: float(np.median(v)) for level, v in gaps.items()}


def add_days_remaining(
    captures: pd.DataFrame,
    strategy: str = "estimate",
    reference_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Agrega las columnas `days_remaining` y `censored`.

    - Tomate seguido hasta no_apta: d = max(k_unfit − k, 0) (observado).
    - Tomate usado antes de deteriorarse (censurado):
        strategy="mask"     -> NaN (se excluye de la pérdida L1 y del MAE)
        strategy="estimate" -> (k_último − k) + mediana de días que tardaron los tomates de referencia
                               en pasar de su última categoría observada a no_apta (sección 2.5).
    """
    out = captures.copy()
    out["days_remaining"] = np.nan
    out["censored"] = False
    ref = set(reference_ids) if reference_ids is not None else set(out["tomate_id"])
    gaps = _median_gap_to_unfit(out, ref) if strategy == "estimate" else {}

    for tid, g in out.groupby("tomate_id"):
        lab = dict(zip(g["k"], g["label"]))
        k_unfit = _first_unfit(lab, _unfit_map(g))
        if k_unfit is not None:
            out.loc[g.index, "days_remaining"] = np.maximum(k_unfit - g["k"].values, 0)
            continue
        out.loc[g.index, "censored"] = True
        if strategy == "estimate":
            k_last = int(g["k"].max())
            gap = gaps.get(int(lab[k_last]))
            if gap is not None:
                out.loc[g.index, "days_remaining"] = (k_last - g["k"].values) + gap
    return out


def build_windows(captures: pd.DataFrame, window: int = 3, horizon: int = 1, require_label: bool = True) -> pd.DataFrame:
    """Devuelve una fila por muestra con los índices (filas de `captures`) que la componen."""
    rows = []
    for tid, g in captures.groupby("tomate_id"):
        by_k = {int(k): idx for k, idx in zip(g["k"], g.index)}
        if 0 not in by_k:
            continue
        for k in sorted(by_k):
            seq_k = list(range(k - window + 1, k + 1))
            if seq_k[0] < 0 or any(s not in by_k for s in seq_k):
                continue
            target = k + horizon
            has_target = target in by_k
            if require_label and not has_target:
                continue
            row = {
                "tomate_id": tid,
                "k": k,
                "seq_idx": [by_k[s] for s in seq_k],
                "entry_idx": by_k[0],
                "y": int(captures.at[by_k[target], "label"]) if has_target else -1,
                "days": float(captures.at[by_k[k], "days_remaining"]) if "days_remaining" in captures else np.nan,
                "censored": bool(captures.at[by_k[k], "censored"]) if "censored" in captures else False,
            }
            rows.append(row)
    cols = ["tomate_id", "k", "seq_idx", "entry_idx", "y", "days", "censored"]
    return pd.DataFrame(rows, columns=cols)

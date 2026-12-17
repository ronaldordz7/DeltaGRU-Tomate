"""Partición entrenamiento / validación / prueba POR TOMATE (evita la fuga de información).

Ningún tomate aparece en más de un conjunto. La partición se estratifica por la peor
categoría que alcanzó cada tomate, para que los tres conjuntos tengan tomates que llegaron
a "no_apta" y tomates que no.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def split_by_tomato(
    captures: pd.DataFrame,
    fractions: dict[str, float],
    seed: int = 0,
) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    stratum = captures.groupby("tomate_id")["label"].max()
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    total = sum(fractions.values())
    f_val = fractions["val"] / total
    f_test = fractions["test"] / total
    for _, ids in stratum.groupby(stratum):
        ids = list(ids.index)
        rng.shuffle(ids)
        n = len(ids)
        n_test = int(round(n * f_test))
        n_val = int(round(n * f_val))
        if n >= 3:  # al menos un tomate por conjunto cuando el estrato lo permite
            n_test = max(n_test, 1)
            n_val = max(n_val, 1)
        out["test"] += ids[:n_test]
        out["val"] += ids[n_test : n_test + n_val]
        out["train"] += ids[n_test + n_val :]
    return {k: sorted(v) for k, v in out.items()}


def check_disjoint(split: dict[str, list[str]]) -> None:
    sets = {k: set(v) for k, v in split.items()}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            inter = sets[a] & sets[b]
            if inter:
                raise AssertionError(f"Fuga de información: tomates en {a} y {b}: {sorted(inter)}")


def kfold_by_tomato(captures: pd.DataFrame, k: int = 5, seed: int = 0) -> list[list[str]]:
    """K pliegues disjuntos de tomates, estratificados igual que split_by_tomato.

    Dentro de cada estrato los tomates se reparten en rueda; el contador sigue entre estratos
    para que los pliegues queden de tamaños parecidos.
    """
    if k < 2:
        raise ValueError("La validación cruzada necesita al menos 2 pliegues.")
    rng = np.random.default_rng(seed)
    stratum = captures.groupby("tomate_id")["label"].max()
    folds: list[list[str]] = [[] for _ in range(k)]
    pos = 0
    for _, ids in stratum.groupby(stratum):
        ids = list(ids.index)
        rng.shuffle(ids)
        for tid in ids:
            folds[pos % k].append(tid)
            pos += 1
    return [sorted(f) for f in folds]


def fold_split(folds: list[list[str]], i: int) -> dict[str, list[str]]:
    """Pliegue i como prueba, el siguiente como validación (parada temprana) y el resto como entrenamiento."""
    k = len(folds)
    val = (i + 1) % k
    train = [t for j, f in enumerate(folds) if j not in (i, val) for t in f]
    return {"train": sorted(train), "val": list(folds[val]), "test": list(folds[i])}

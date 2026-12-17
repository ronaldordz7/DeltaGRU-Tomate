"""Opción «revisar» de M0/M1: cobertura, umbral elegido en validación y referencia trivial (evaluate.py)."""

import numpy as np
import pandas as pd

from tomate.evaluate import apply_threshold, choose_threshold, seed_ensemble, selective_metrics, summarize_validated_review


def _preds(model, p1, y, seeds=(0, 1)):
    rows = []
    for s in seeds:
        for i, (p, t) in enumerate(zip(p1, y)):
            rows.append({"model": model, "seed": s, "tomate_id": f"T{i:03d}", "k": 1, "y_true": t, "p0": 1 - p, "p1": p})
    return pd.DataFrame(rows)


def test_seed_ensemble_averages_probabilities():
    df = pd.concat([_preds("M1", [0.9], [1], seeds=(0,)), _preds("M1", [0.3], [1], seeds=(1,))])
    e = seed_ensemble(df, 2)
    assert np.isclose(e.loc[0, "p1"], 0.6) and e.loc[0, "y_pred"] == 1 and np.isclose(e.loc[0, "confianza"], 0.6)


def test_selective_metrics_coverage_and_trivial_reference():
    y = [1, 1, 1, 1, 0, 0]
    p = [0.95, 0.9, 0.55, 0.45, 0.1, 0.52]  # los dudosos (0.55, 0.45, 0.52) tienen errores
    sel = selective_metrics(_preds("M1", p, y), 2, [0.5, 0.7])
    lo, hi = sel["M1"]["umbrales"]
    assert lo["cobertura"] == 1.0 and np.isclose(lo["accuracy"], 4 / 6)
    assert np.isclose(hi["cobertura"], 0.5) and hi["accuracy"] == 1.0 and hi["n_revisar"] == 3
    assert sel["_referencia_trivial"]["clase"] == 1 and np.isclose(sel["_referencia_trivial"]["accuracy"], 4 / 6)


def test_threshold_is_chosen_on_validation_only():
    val = _preds("M1", [0.95, 0.9, 0.55, 0.45, 0.1, 0.52], [1, 1, 1, 1, 0, 0])
    chosen = choose_threshold(val, 2, [0.5, 0.6, 0.7, 0.99], min_coverage=0.5)
    assert chosen["M1"] == 0.6  # 0.6 ya responde solo los seguros (F1 = 1) con 50 % de cobertura; 0.99 cubre < 50 %
    test = _preds("M1", [0.8, 0.58, 0.2], [1, 0, 0])
    dec = apply_threshold(test, 2, chosen).assign(pliegue=0)
    assert dec["responde"].tolist() == [True, False, True]
    s = summarize_validated_review(dec, 2)["M1"]
    assert s["n_respondidos"] == 2 and s["accuracy"] == 1.0 and s["umbrales_por_pliegue"] == [0.6]

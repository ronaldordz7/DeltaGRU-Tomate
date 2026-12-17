"""Simulación contrafactual de la política FEFO dinámica (sección 3.3, ecuación 14).

Se reproducen los ingresos y la cantidad de tomates usados cada día (práctica real) y solo se
cambia la regla que decide CUÁLES se usan:
    real    lo que realmente ocurrió (fecha_uso / fecha_descarte en tomatoes.csv)
    peps    primero en entrar, primero en salir
    fefo_M1 primero el de menor número de días restantes predichos por M1 (promedio de semillas)
    fefo_M0 igual con M0 (comparación)
    oraculo FEFO con el día real de deterioro (cota superior, no alcanzable)

Merma = tomates que llegan a "no_apta" antes de ser usados.
Reducción potencial (%) = (M_real − M_FEFO) / M_real × 100        (ecuación 14)
Supuestos (sección 2.5 y 4.1 g): la cocina sigue la recomendación todos los días y la cantidad
diaria usada es la misma que en la práctica real.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import run_dir, write_json


def _tomato_calendar(captures: pd.DataFrame, tomatoes: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Por tomate: día de ingreso, día de deterioro (observado o estimado), uso y descarte reales."""
    rows = []
    info = tomatoes.set_index("tomate_id")
    for tid in ids:
        g = captures[captures["tomate_id"] == tid].sort_values("k")
        if g.empty:
            continue
        day0 = g["fecha_hora"].iloc[0].normalize()
        unfit = g[g["label"] >= 2]
        if len(unfit):
            unfit_day = unfit["fecha_hora"].iloc[0].normalize()
        elif pd.notna(g["days_remaining"].iloc[0]):
            unfit_day = day0 + pd.Timedelta(days=float(np.round(g["days_remaining"].iloc[0])))
        else:
            unfit_day = pd.NaT
        rec = info.loc[tid] if tid in info.index else {}
        entry = pd.to_datetime(rec.get("fecha_ingreso")) if len(rec) else pd.NaT
        rows.append({
            "tomate_id": tid,
            "entry_day": (entry.normalize() if pd.notna(entry) else day0),
            "first_capture_day": day0,
            "unfit_day": unfit_day,
            "used_day": pd.to_datetime(rec.get("fecha_uso")).normalize() if len(rec) and pd.notna(rec.get("fecha_uso")) else pd.NaT,
            "discard_day": pd.to_datetime(rec.get("fecha_descarte")).normalize() if len(rec) and pd.notna(rec.get("fecha_descarte")) else pd.NaT,
        })
    return pd.DataFrame(rows)


def simulate(cal: pd.DataFrame, demand: pd.Series, score_fn) -> dict:
    """Simulación diaria. score_fn(tomate_id, día) -> menor = se usa antes."""
    end = pd.Series([cal["unfit_day"].max(), demand.index.max()]).max()  # ignora NaT
    days = pd.date_range(cal["entry_day"].min(), end, freq="D")
    by_entry = cal.groupby("entry_day")["tomate_id"].apply(list).to_dict()
    unfit = cal.set_index("tomate_id")["unfit_day"].to_dict()
    inventory: set[str] = set()
    waste, used, unmet = [], [], 0
    for day in days:
        inventory |= set(by_entry.get(day, []))
        spoiled = {t for t in inventory if pd.notna(unfit[t]) and unfit[t] <= day}
        waste += sorted(spoiled)
        inventory -= spoiled
        n = int(demand.get(day, 0))
        if n:
            chosen = sorted(inventory, key=lambda t: (score_fn(t, day), t))[:n]
            unmet += n - len(chosen)
            used += chosen
            inventory -= set(chosen)
    return {"merma": len(waste), "usados": len(used), "demanda_no_cubierta": unmet, "tomates_merma": waste}


def _prediction_lookup(fefo_preds: pd.DataFrame, captures: pd.DataFrame, mode: str):
    """d̂ promedio de semillas por (tomate, k) y la fecha de esa captura."""
    p = fefo_preds[fefo_preds["model"] == mode].groupby(["tomate_id", "k"])["days_pred"].mean().reset_index()
    dates = captures[["tomate_id", "k", "fecha_hora"]]
    p = p.merge(dates, on=["tomate_id", "k"], how="left")
    p["day"] = p["fecha_hora"].dt.normalize()
    return {tid: g.sort_values("day")[["day", "days_pred"]].values for tid, g in p.groupby("tomate_id")}


def run_fefo(cfg, captures: pd.DataFrame, tomatoes: pd.DataFrame, fefo_preds: pd.DataFrame, split: dict) -> dict:
    test_ids = split["test"]
    cal = _tomato_calendar(captures, tomatoes, test_ids)
    demand = cal.dropna(subset=["used_day"]).groupby("used_day").size()
    if demand.empty:
        result = {"error": "tomatoes.csv no tiene fecha_uso para los tomates de prueba: no se puede simular la demanda."}
        write_json(result, run_dir(cfg) / "metrics" / "fefo.json")
        return result

    # Respaldo cuando aún no hay predicción (primeras 2 capturas): vida útil mediana de ENTRENAMIENTO − edad.
    tr = captures[captures["tomate_id"].isin(split["train"])]
    shelf = tr[tr["k"] == 0]["days_remaining"].dropna()
    median_shelf = float(shelf.median()) if len(shelf) else 7.0
    entry = cal.set_index("tomate_id")["entry_day"].to_dict()
    unfit = cal.set_index("tomate_id")["unfit_day"].to_dict()

    def age(t, day):
        return (day - entry[t]).days

    def fefo_score(lookup):
        def score(t, day):
            hist = lookup.get(t)
            if hist is not None:
                past = hist[hist[:, 0] <= day]
                if len(past):
                    last_day, d_hat = past[-1]
                    return float(d_hat) - (day - last_day).days
            return median_shelf - age(t, day)
        return score

    real_waste = int(cal["discard_day"].notna().sum())
    results = {
        "n_tomates_prueba": int(len(cal)),
        "demanda_total": int(demand.sum()),
        "vida_util_mediana_entrenamiento_dias": median_shelf,
        "politicas": {
            "real": {"merma": real_waste},
            "peps": simulate(cal, demand, lambda t, day: -age(t, day)),
            "oraculo": simulate(cal, demand, lambda t, day: (unfit[t] - day).days if pd.notna(unfit[t]) else 1e9),
        },
    }
    for mode in cfg.train.models:
        results["politicas"][f"fefo_{mode}"] = simulate(cal, demand, fefo_score(_prediction_lookup(fefo_preds, captures, mode)))
    m_real = real_waste
    for name, r in results["politicas"].items():
        r["reduccion_potencial_pct"] = (100.0 * (m_real - r["merma"]) / m_real) if m_real else None
    write_json(results, run_dir(cfg) / "metrics" / "fefo.json")
    return results

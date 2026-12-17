"""Construcción de capturas, ventanas, días restantes y partición por tomate."""

import numpy as np
import pandas as pd
import pytest

from tomate.manifest import build_captures
from tomate.splits import check_disjoint, fold_split, kfold_by_tomato, split_by_tomato
from tomate.windows import add_days_remaining, build_windows

CLASSES = ["optima", "uso_prioritario", "no_apta"]


def _manifest(tid, labels, start="2026-08-01 09:00", skip=(), jitter_h=0.0):
    rows = []
    t0 = pd.Timestamp(start)
    for k, lab in enumerate(labels):
        if k in skip:
            continue
        ts = t0 + pd.Timedelta(hours=24 * k + (jitter_h if k == 1 else 0))
        for v in "AB":
            rows.append({"tomate_id": tid, "fecha_hora": ts, "vista": v, "archivo": f"{tid}/{tid}_{v}_{k}.jpg",
                         "etiqueta_ev1": CLASSES[lab], "etiqueta_ev2": CLASSES[lab], "etiqueta": CLASSES[lab]})
    return rows


def test_captures_and_tolerance():
    m = pd.DataFrame(_manifest("T1", [0, 0, 1, 2], jitter_h=3.0))  # captura 1 fuera de ±2 h
    caps, rep = build_captures(m, CLASSES)
    assert list(caps["k"]) == [0, 2, 3]
    assert any("±2" in w for w in rep.warnings)


def test_missing_view_excludes_capture():
    rows = _manifest("T1", [0, 0, 1])
    rows = [r for r in rows if not (r["archivo"].endswith("_1.jpg") and r["vista"] == "B")]
    caps, _ = build_captures(pd.DataFrame(rows), CLASSES)
    assert list(caps["k"]) == [0, 2]


def _codes(rep):
    return {f.codigo for f in rep.findings}


def _rounds_manifest():
    """Lote piloto: rondas a +0 h, +28 h y +78 h (sin la ronda del tercer día)."""
    rows = []
    for tid, offs in {"T1": [0, 28, 78], "T2": [0.5, 28.3, 78.2], "T3": [28.1, 78.4]}.items():
        for k, h in enumerate(offs):
            ts = pd.Timestamp("2026-12-12 20:56") + pd.Timedelta(hours=h)
            for v in "AB":
                if tid == "T2" and k == 1 and v == "B":
                    continue  # vista faltante
                rows.append({"tomate_id": tid, "fecha_hora": ts, "vista": v, "archivo": f"{tid}_{v}_{k}.jpg",
                             "etiqueta_ev1": None, "etiqueta_ev2": None, "etiqueta": "optima"})
    return pd.DataFrame(rows)


def test_round_index_mode_counts_rounds_not_hours():  # lote piloto: k = n.º de ronda desde el ingreso
    caps, rep = build_captures(_rounds_manifest(), CLASSES, index_mode="ronda")
    assert caps.groupby("tomate_id")["k"].apply(list).to_dict() == {"T1": [0, 1, 2], "T2": [0, 2], "T3": [0, 1]}
    assert "FUERA_DE_HORARIO" not in _codes(rep) and "CAPTURAS_FALTANTES" in _codes(rep)
    w = build_windows(caps, window=2, horizon=1)
    assert list(w["tomate_id"]) == ["T1"] and list(w["k"]) == [1]  # (k0, k1) -> k2


def test_round_mode_counts_from_entry_and_optional_entry():  # ingreso excluido (imagen no válida)
    m = _rounds_manifest()
    m = m[~((m["tomate_id"] == "T1") & m["archivo"].str.endswith("_0.jpg"))]  # T1 pierde su ingreso
    tomatoes = pd.DataFrame({"tomate_id": ["T1", "T2", "T3"],
                             "fecha_ingreso": ["2026-12-12 20:56", "2026-12-12 21:26", "2026-12-14 01:02"]})
    caps, rep = build_captures(m, CLASSES, index_mode="ronda", tomatoes=tomatoes)
    assert caps.groupby("tomate_id")["k"].apply(list).to_dict()["T1"] == [1, 2]  # no se corre al 0
    assert rep.n_errors > 0 and any("T1" in e and "ingreso" in e for e in rep.errors)
    caps, rep = build_captures(m, CLASSES, index_mode="ronda", tomatoes=tomatoes, require_entry=False)
    assert rep.errors == [] and "INGRESO_SIN_CAPTURA" in _codes(rep)
    assert caps.groupby("tomate_id")["k"].apply(list).to_dict()["T3"] == [0, 1]


def test_class_map_groups_categories():  # piloto de dos clases
    m = pd.DataFrame(_manifest("T1", [0, 1, 2]))
    caps, rep = build_captures(m, ["optima", "usar_pronto"],
                               class_map={"uso_prioritario": "usar_pronto", "no_apta": "usar_pronto"})
    assert list(caps["label"]) == [0, 1, 1] and rep.n_errors == 0


def test_single_view_mode_keeps_capture_with_one_view():
    caps, rep = build_captures(_rounds_manifest(), CLASSES, index_mode="ronda", single_view=True)
    t2 = caps[caps["tomate_id"] == "T2"].set_index("k")
    assert list(t2.index) == [0, 1, 2] and t2.loc[1, "path_A"] == t2.loc[1, "path_B"] == "T2_A_1.jpg"
    assert "VISTA_UNICA" in _codes(rep) and "VISTA_FALTANTE" not in _codes(rep)


@pytest.mark.parametrize("jitter_h, kept", [(2.0, True), (-2.0, True), (2.01, False), (-2.5, False)])
def test_tolerance_limit_is_inclusive(jitter_h, kept):  # FR-002: |h − 24k| ≤ 2 h
    caps, rep = build_captures(pd.DataFrame(_manifest("T1", [0, 0, 0], jitter_h=jitter_h)), CLASSES)
    assert (1 in set(caps["k"])) is kept
    assert ("FUERA_DE_HORARIO" in _codes(rep)) is (not kept)


def test_missing_view_is_a_warning_naming_the_tomato():  # FR-003, FR-004
    rows = [r for r in _manifest("T7", [0, 0, 1]) if not (r["archivo"].endswith("_2.jpg") and r["vista"] == "A")]
    caps, rep = build_captures(pd.DataFrame(rows), CLASSES)
    f = [f for f in rep.findings if f.codigo == "VISTA_FALTANTE"]
    assert len(f) == 1 and f[0].severidad == "advertencia" and f[0].tomate_id == "T7"
    assert rep.errors == []


def _one_capture(ev1, ev2, final_a, final_b=None):
    rows = _manifest("T1", [0])
    for r in rows:
        r["etiqueta_ev1"], r["etiqueta_ev2"] = ev1, ev2
        r["etiqueta"] = final_a if r["vista"] == "A" else (final_a if final_b is None else final_b)
    return build_captures(pd.DataFrame(rows), CLASSES)


def test_label_rules_final_consensus_most_deteriorated():  # FR-005
    caps, rep = _one_capture("no_apta", "no_apta", "optima")  # la etiqueta final manda
    assert caps["label"].tolist() == [0] and "DISCREPANCIA_EVALUADORES" not in _codes(rep)
    caps, rep = _one_capture("uso_prioritario", "Uso Prioritario", None)  # consenso (normalizado)
    assert caps["label"].tolist() == [1] and "DISCREPANCIA_EVALUADORES" not in _codes(rep)
    caps, rep = _one_capture("optima", "no_apta", None)  # discrepan -> la más deteriorada
    assert caps["label"].tolist() == [2] and "DISCREPANCIA_EVALUADORES" in _codes(rep)
    caps, rep = _one_capture("optima", "optima", "optima", "uso_prioritario")  # vistas distintas
    assert caps["label"].tolist() == [1] and "VISTAS_DISCREPAN" in _codes(rep)


def test_windows_need_consecutive_captures_and_target():
    caps, _ = build_captures(pd.DataFrame(_manifest("T1", [0, 0, 1, 1, 2, 2])), CLASSES)
    caps = add_days_remaining(caps)
    w = build_windows(caps, window=3, horizon=1)
    # k = 2, 3, 4 tienen (k−2, k−1, k) y k+1
    assert list(w["k"]) == [2, 3, 4]
    assert list(w["y"]) == [1, 2, 2]
    assert list(w["days"]) == [2.0, 1.0, 0.0]  # primera no_apta en k = 4
    gap, _ = build_captures(pd.DataFrame(_manifest("T2", [0, 0, 1, 1, 2, 2], skip=(3,))), CLASSES)
    w2 = build_windows(add_days_remaining(gap), 3, 1)
    assert list(w2["k"]) == []  # k=2 sin target (falta 3); k=4,5 sin secuencia completa


def test_censored_days_mask_and_estimate():
    rows = _manifest("T1", [0, 1, 1, 2]) + _manifest("T2", [0, 1, 1])  # T2 usado antes de deteriorarse
    caps, _ = build_captures(pd.DataFrame(rows), CLASSES)
    masked = add_days_remaining(caps, "mask")
    assert masked[masked["tomate_id"] == "T2"]["days_remaining"].isna().all()
    est = add_days_remaining(caps, "estimate", reference_ids={"T1"})
    # T1 pasa de uso_prioritario (k=1) a no_apta (k=3): 2 días. T2 último k=2 con uso_prioritario -> 0 + 2
    t2 = est[est["tomate_id"] == "T2"].set_index("k")["days_remaining"]
    assert t2[2] == 2.0 and t2[0] == 4.0
    assert est[est["tomate_id"] == "T2"]["censored"].all()


def test_days_remaining_with_two_classes_keeps_unfit():  # piloto de dos clases: MAE de días (OE4)
    rows = _manifest("T1", [0, 1, 1, 2]) + _manifest("T2", [0, 1, 1])
    two = ["optima", "usar_pronto"]
    cmap = {"uso_prioritario": "usar_pronto", "no_apta": "usar_pronto"}
    caps, rep = build_captures(pd.DataFrame(rows), two, class_map=cmap)
    assert rep.n_errors == 0 and set(caps["label"]) == {0, 1}  # «no apta» se agrupó para la categoría…
    assert caps.set_index(["tomate_id", "k"])["unfit"].to_dict() == {  # …pero se conserva para los días
        ("T1", 0): False, ("T1", 1): False, ("T1", 2): False, ("T1", 3): True,
        ("T2", 0): False, ("T2", 1): False, ("T2", 2): False}
    masked = add_days_remaining(caps, "mask")
    t1 = masked[masked["tomate_id"] == "T1"]
    assert list(t1["days_remaining"]) == [3.0, 2.0, 1.0, 0.0] and not t1["censored"].any()
    assert masked[masked["tomate_id"] == "T2"]["days_remaining"].isna().all()
    est = add_days_remaining(caps, "estimate", reference_ids={"T1"})
    t2 = est[est["tomate_id"] == "T2"].set_index("k")["days_remaining"]
    assert t2[2] == 2.0 and t2[0] == 4.0  # mismo resultado que con tres clases
    # con tres clases el resultado no cambia
    caps3, _ = build_captures(pd.DataFrame(rows), CLASSES)
    assert caps3["unfit"].tolist() == (caps3["label"] == 2).tolist()
    pd.testing.assert_series_equal(add_days_remaining(caps3, "mask")["days_remaining"], masked["days_remaining"])


def test_split_by_tomato_is_disjoint_and_complete():
    caps = pd.DataFrame({"tomate_id": [f"T{i}" for i in range(40)], "label": np.arange(40) % 3})
    s = split_by_tomato(caps, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    check_disjoint(s)
    assert sorted(s["train"] + s["val"] + s["test"]) == sorted(caps["tomate_id"])
    with pytest.raises(AssertionError):
        check_disjoint({"train": ["T1"], "val": ["T1"], "test": []})


def test_kfold_by_tomato_each_tomato_tested_once():  # validación cruzada del piloto
    caps = pd.DataFrame({"tomate_id": [f"T{i}" for i in range(23)], "label": np.arange(23) % 2})
    folds = kfold_by_tomato(caps, 5, seed=0)
    assert len(folds) == 5
    assert sorted(sum(folds, [])) == sorted(caps["tomate_id"])  # partición completa, sin repetir
    assert max(map(len, folds)) - min(map(len, folds)) <= 1  # tamaños equilibrados
    for f in folds:  # cada pliegue tiene ambas clases (estratificado)
        assert set(caps.set_index("tomate_id").loc[f, "label"]) == {0, 1}
    tested = []
    for i in range(5):
        s = fold_split(folds, i)
        check_disjoint(s)
        assert sorted(s["train"] + s["val"] + s["test"]) == sorted(caps["tomate_id"])
        tested += s["test"]
    assert sorted(tested) == sorted(caps["tomate_id"])

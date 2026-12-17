"""Etiquetado ciego por dos evaluadores (spec 002: US3, FR-009, FR-010)."""

import re
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from tomate.labeling import build_label_page, merge_labels
from tomate.manifest import validate_dataset
from tomate.organize import organize
from tomate.config import load_config
from tomate.synthetic import generate_photo_batch


def _cfg(tmp_path):
    return load_config(overrides=[
        f"paths.raw_dir={tmp_path}/data/raw",
        f"paths.manifest={tmp_path}/data/manifest.csv",
        f"paths.tomatoes={tmp_path}/data/tomatoes.csv",
        f"paths.outputs_dir={tmp_path}/outputs",
        f"ingest.work_dir={tmp_path}/data/organizacion",
        f"ingest.labeling_dir={tmp_path}/data/etiquetado",
        "run_name=prueba",
    ])

CLASSES = ["optima", "uso_prioritario", "no_apta"]


@pytest.fixture()
def organized(tmp_path):
    cfg = _cfg(tmp_path)
    organize(cfg, generate_photo_batch(tmp_path / "fotos", n_tomatoes=3, n_days=5))
    return cfg


def test_label_page_is_blind_and_reproducible(organized):  # FR-009
    cfg = organized
    p1 = build_label_page(cfg, "ev1")
    html = p1["pagina"].read_text(encoding="utf-8")
    assert not re.search(r"T\d{3}", html)  # sin IDs de tomate
    assert not re.search(r"2026-?12-?\d\d", html)  # sin fechas
    mapping = pd.read_csv(p1["capturas"], dtype=str)
    assert len(mapping) == 3 * 5
    for code in mapping["codigo"]:
        assert code in html
        assert (p1["pagina"].parent / "imagenes" / f"{code}_A.jpg").exists()
    order1 = re.findall(r'"c":\s*"([^"]+)"', html)
    order1b = re.findall(r'"c":\s*"([^"]+)"', build_label_page(cfg, "ev1")["pagina"].read_text(encoding="utf-8"))
    order2 = re.findall(r'"c":\s*"([^"]+)"', build_label_page(cfg, "ev2")["pagina"].read_text(encoding="utf-8"))
    assert order1 == order1b and order1 != order2 and sorted(order1) == sorted(order2)
    assert "localStorage" in html and "etiquetas_ev1.csv" in html


def test_merge_labels_kappa_and_disagreements(organized, tmp_path):  # FR-010
    cfg = organized
    page = build_label_page(cfg, "ev1")
    mapping = pd.read_csv(page["capturas"], dtype=str).sort_values("codigo").reset_index(drop=True)
    n = len(mapping)
    ev1 = [CLASSES[i % 3] for i in range(n)]
    ev2 = list(ev1)
    for i in (0, 4, 7):  # desacuerdos conocidos
        ev2[i] = CLASSES[(CLASSES.index(ev1[i]) + 1) % 3]
    f1, f2 = tmp_path / "e1.csv", tmp_path / "e2.csv"
    pd.DataFrame({"codigo": mapping["codigo"], "etiqueta": ev1}).to_csv(f1, index=False)
    pd.DataFrame({"codigo": mapping["codigo"], "etiqueta": ev2}).to_csv(f2, sep=";", index=False)  # guardado por Excel

    res = merge_labels(cfg, f1, f2)
    assert res["kappa"] == pytest.approx(cohen_kappa_score(ev1, ev2))
    assert res["kappa_ponderado"] == pytest.approx(cohen_kappa_score(
        [CLASSES.index(x) for x in ev1], [CLASSES.index(x) for x in ev2], weights="quadratic"))
    dis = pd.read_csv(res["desacuerdos"], dtype=str)
    assert sorted(dis["codigo"]) == sorted(mapping.loc[[0, 4, 7], "codigo"])

    m = pd.read_csv(cfg.paths.manifest, dtype=str)
    assert m["etiqueta_ev1"].notna().all() and m["etiqueta_ev2"].notna().all()
    assert m["etiqueta"].isna().sum() == 2 * 3  # las dos vistas de cada desacuerdo quedan sin final
    assert validate_dataset(cfg).report.errors == []  # con etiquetas: 001 decide la más deteriorada

    dis["etiqueta_consenso"] = "no_apta"
    dis.to_csv(res["desacuerdos"], index=False)
    merge_labels(cfg, f1, f2, consensus=res["desacuerdos"])
    assert pd.read_csv(cfg.paths.manifest, dtype=str)["etiqueta"].notna().all()


def test_single_evaluator_revision_and_exclusion(organized, tmp_path):  # un solo evaluador + revisión
    cfg = organized
    mapping = pd.read_csv(build_label_page(cfg, "ev1")["capturas"], dtype=str).sort_values("codigo")
    codes = list(mapping["codigo"])
    first = tmp_path / "ev1.csv"
    pd.DataFrame({"codigo": codes, "etiqueta": ["no_apta"] * 3 + ["optima"] * (len(codes) - 3)}).to_csv(first, index=False)
    # página de revisión con solo las 3 «no apta»
    sel = tmp_path / "sel.csv"
    pd.DataFrame({"codigo": codes[:3]}).to_csv(sel, index=False)
    rev_page = build_label_page(cfg, "ev1_revision", codes=sel)
    assert rev_page["n"] == 3 and "excluir" in rev_page["pagina"].read_text(encoding="utf-8")
    rev = tmp_path / "rev.csv"
    pd.DataFrame({"codigo": codes[:3], "etiqueta": ["excluir", "no_apta", ""]}).to_csv(rev, index=False)

    res = merge_labels(cfg, [first, rev], None)  # la revisión reemplaza a la primera pasada
    assert res["etiquetadas_ev2"] == 0 and res["interpretacion"].startswith("no calculable")
    m = pd.read_csv(cfg.paths.manifest, dtype=str, keep_default_na=False)
    by_code = mapping.set_index("codigo")
    lab = dict(zip(m["archivo"], m["etiqueta"]))
    assert lab[by_code.loc[codes[0], "path_a"]] == "excluir"
    assert lab[by_code.loc[codes[1], "path_a"]] == "no_apta" and lab[by_code.loc[codes[2], "path_a"]] == "no_apta"
    v = validate_dataset(cfg)
    assert v.report.errors == [] or all(f.codigo == "INGRESO_SIN_CAPTURA" for f in v.report.errors)
    assert "IMAGEN_EXCLUIDA" in {f.codigo for f in v.report.findings}
    assert len(v.captures) == len(codes) - 1


def test_ink_mask_removes_blue_number_and_keeps_tomato(tmp_path):  # ciego al número del tomate
    from PIL import Image, ImageDraw

    from tomate.labeling import mask_ink
    im = Image.new("RGB", (200, 200), (235, 235, 232))
    d = ImageDraw.Draw(im)
    d.ellipse([50, 30, 150, 130], fill=(200, 40, 30))  # tomate
    d.line([(80, 160), (120, 185)], fill=(40, 90, 200), width=5)  # número en tinta azul
    out = mask_ink(im)
    px = out.convert("HSV").load()
    blue = sum(1 for x in range(200) for y in range(150, 200) if 130 <= px[x, y][0] <= 200 and px[x, y][1] > 70)
    assert blue == 0
    assert out.getpixel((100, 80)) == (200, 40, 30)


def test_merge_rejects_invalid_labels_and_codes(organized, tmp_path):
    cfg = organized
    mapping = pd.read_csv(build_label_page(cfg, "ev1")["capturas"], dtype=str)
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"codigo": list(mapping["codigo"][:2]) + ["ZZZZZZ"], "etiqueta": ["optima", "madura", "optima"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="madura|ZZZZZZ"):
        merge_labels(cfg, bad, bad)


def test_relabel_rule_page_and_merge_with_hidden_repeats(organized, tmp_path):  # reetiquetado (docs/07)
    import json as _json

    from tomate.relabel import build_relabel_page, derive_label, merge_relabel

    assert [derive_label(3, 0), derive_label(4, 0), derive_label(2, 1), derive_label(3, 2)] == \
        ["optima", "uso_prioritario", "uso_prioritario", "no_apta"]
    cfg = organized
    cfg["relabel"] = {"repeticion": 0.4, "distancia_min": 3}
    mapping = pd.read_csv(build_label_page(cfg, "ev1")["capturas"], dtype=str)
    sug = pd.DataFrame({"codigo": mapping["codigo"], "estadio_sug": 3, "defecto_sug": 0, "frac_rojo_A": 0.9, "p_podrido": 0.1})
    res = build_relabel_page(cfg, "ev1", suggestions=sug)
    html = res["pagina"].read_text(encoding="utf-8")
    assert not re.search(r"T\d{3}", html) and not re.search(r"2026-?12-?\d\d", html)  # ciego
    items = _json.loads(re.search(r"const ITEMS = (\[.*?\]), MAD", html, re.S).group(1))
    reps = [it for it in items if it["r"]]
    assert len(reps) == res["repeticiones"] == round(0.4 * len(mapping))
    assert all(it["s"] is None for it in reps) and all(it["s"] for it in items if not it["r"])  # repetición sin sugerencia
    for it in reps:  # la repetición va después del original
        first = next(i for i, x in enumerate(items) if x["c"] == it["c"] and not x["r"])
        assert items.index(it) >= first + 3

    rows = []
    for i, it in enumerate(items):
        m, d = (4, 0) if it["r"] and i % 2 else (3, 0)  # algunas repeticiones discrepan
        rows.append({"codigo": it["c"], "madurez": m, "defecto": d, "etiqueta": "", "repeticion": it["r"],
                     "sug_madurez": "" if it["r"] else 3, "sug_defecto": "" if it["r"] else 0})
    rows[0].update(madurez="", defecto="", etiqueta="excluir")
    f = tmp_path / "re.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    out = merge_relabel(cfg, f)
    assert out["capturas_etiquetadas"] == len(mapping)
    assert out["acuerdo_con_sugerencias"]["con_sugerencia_igual_madurez"] == 1.0
    assert out["intra_evaluador"]["repeticiones"] == len(reps)
    man = pd.read_csv(cfg.paths.manifest, dtype=str, keep_default_na=False)
    assert set(man["etiqueta"]) <= {"optima", "uso_prioritario", "excluir"}
    tab = pd.read_csv(Path(cfg.ingest.labeling_dir) / "madurez.csv", dtype=str)
    assert {"tomate_id", "k", "madurez", "defecto", "etiqueta"} <= set(tab.columns)


def test_sequence_review_finds_contradictions_blind_and_merges(organized, tmp_path):  # consistencia temporal (docs/07)
    import json as _json

    from tomate.consistency import build_sequence_page, contradictions, merge_sequences
    from tomate.relabel import merge_relabel

    cfg = organized
    cfg["relabel"] = {"repeticion": 0.0}
    cfg["secuencias"] = {"controles": 1}
    mapping = pd.read_csv(build_label_page(cfg, "ev1")["capturas"], dtype=str)
    mapping["k"] = mapping["k"].astype(int)
    tids = sorted(mapping["tomate_id"].unique())
    bad_tid = tids[0]

    def first_pass(r):  # el tomate bad_tid tiene un defecto que «desaparece» en k=2 y madurez que baja en k=3
        if r.tomate_id == bad_tid:
            return {1: (3, 1), 2: (3, 0), 3: (2, 1)}.get(r.k, (3, 0) if r.k == 0 else (3, 1))
        return (2, 0) if r.k < 2 else (3, 0)

    rows = [{"codigo": r.codigo, "madurez": first_pass(r)[0], "defecto": first_pass(r)[1], "etiqueta": "",
             "repeticion": 0, "sug_madurez": "", "sug_defecto": ""} for r in mapping.itertuples()]
    base = tmp_path / "reetiquetado_ev1.csv"
    pd.DataFrame(rows).to_csv(base, index=False)
    merge_relabel(cfg, base)

    tab = pd.read_csv(Path(cfg.ingest.labeling_dir) / "madurez.csv")
    assert set(contradictions(tab)) == {bad_tid}
    res = build_sequence_page(cfg, "ev1")
    assert (res["contradictorios"], res["controles"]) == (1, 1)
    html = res["pagina"].read_text(encoding="utf-8")
    assert not re.search(r"T\d{3}", html) and not re.search(r"2026-?12-?\d\d", html)  # ciego
    items = _json.loads(re.search(r"const ITEMS = (\[.*?\]), MAD", html, re.S).group(1))
    assert len(items) == 2 and all(set(r) <= {"k", "c", "a", "b"} for seq in items for r in seq)  # sin etiquetas previas

    sel = _json.loads((Path(cfg.ingest.labeling_dir) / "secuencias.json").read_text(encoding="utf-8"))
    review = []
    for t in sel["tomates"]:
        for code in t["codigos"]:
            k = int(mapping.set_index("codigo").at[code, "k"])
            m, d = (3, 0 if k == 0 else 1) if t["tipo"] == "contradictorio" else ((2, 0) if k < 2 else (3, 0))
            review.append({"codigo": code, "ronda": k + 1, "madurez": m, "defecto": d, "etiqueta": ""})
    rev = tmp_path / "secuencias_ev1.csv"
    pd.DataFrame(review).to_csv(rev, index=False)
    out = merge_sequences(cfg, rev, base)
    assert out["contradictorios_en_todo_el_lote"] == 0
    assert out["revision"]["contradictorio"]["siguen_contradictorios"] == 0
    assert out["revision"]["contradictorio"]["cambia_defecto"] == 1 and out["revision"]["control"]["cambia_clase"] == 0
    after = pd.read_csv(Path(cfg.ingest.labeling_dir) / "madurez.csv")
    assert contradictions(after) == {}
    assert set(after.loc[(after["tomate_id"] == bad_tid) & (after["k"] >= 1), "etiqueta"]) == {"uso_prioritario"}

    bad = tmp_path / "malo.csv"
    pd.DataFrame([{"codigo": "ZZZZZZ", "ronda": 1, "madurez": 3, "defecto": 0, "etiqueta": ""}]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="ZZZZZZ"):
        merge_sequences(cfg, bad, base)


def test_monotone_fit_minimal_change_and_tiebreaks():  # resolución automática de contradicciones
    from tomate.consistency import monotone_fit

    D = [0, 1, 2]
    assert monotone_fit([0, 1, 1], [None] * 3, D) == [0, 1, 1]  # ya consistente: no cambia
    assert monotone_fit([1, 0], [1, 1], D) == [1, 1]  # la medición dice que el defecto sigue
    assert monotone_fit([1, 0], [0, 0], D) == [0, 0]  # la medición dice que nunca hubo defecto
    assert monotone_fit([1, 0], [None, None], D) == [1, 1]  # empate total: se conserva el defecto visto
    assert monotone_fit([0, 1, 0], [0, 0, 0], D) == [0, 0, 0]
    assert monotone_fit([3, 2, 3], [3, 3, 3], [1, 2, 3, 4]) == [3, 3, 3]  # un solo retroceso se corrige
    out = monotone_fit([2, 0, 2, 1, 2], [None] * 5, D)
    assert all(a <= b for a, b in zip(out, out[1:])) and sum(x != y for x, y in zip(out, [2, 0, 2, 1, 2])) == 2

"""Validación del dataset entregado (US1: FR-001, FR-002, FR-004, FR-006, FR-007, FR-009; SC-001)."""

import hashlib
import json
import shutil

import pandas as pd
import pytest

from tomate.config import load_config
from tomate.manifest import build_captures, samples_report, validate_dataset
from tomate.synthetic import generate, inject_errors
from tomate.validation_report import write_validation_report

CLASSES = ["optima", "uso_prioritario", "no_apta"]


def _cfg(data_dir, out_dir):
    return load_config(overrides=[
        f"paths.manifest={data_dir}/manifest.csv",
        f"paths.tomatoes={data_dir}/tomatoes.csv",
        f"paths.raw_dir={data_dir}/raw",
        f"paths.outputs_dir={out_dir}",
        "run_name=prueba",
    ])


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    data = tmp_path_factory.mktemp("sembrado")
    expected = inject_errors(data, n_tomatoes=20, seed=0)
    return data, expected


def _has(report, codigo, severidad, tomate_id=None):
    return any(f.codigo == codigo and f.severidad == severidad and (tomate_id is None or f.tomate_id == tomate_id)
               for f in report.findings)


def test_seeded_errors_are_all_detected_with_their_severity(seeded, tmp_path):  # SC-001, FR-004
    data, expected = seeded
    v = validate_dataset(_cfg(data, tmp_path))
    assert len(expected) == 6
    missing = [e for e in expected if not _has(v.report, e["codigo"], e["severidad"], e["tomate_id"])]
    assert missing == []
    assert v.report.n_errors >= 3


def test_clean_synthetic_dataset_has_no_errors(tmp_path):  # FR-004
    generate(tmp_path / "data", n_tomatoes=8, seed=1)
    v = validate_dataset(_cfg(tmp_path / "data", tmp_path / "out"))
    assert v.report.errors == []
    assert v.samples["muestras_utiles"].sum() > 0


def test_missing_columns_are_named_and_compliant_tables_accepted(tmp_path):  # FR-001
    generate(tmp_path / "data", n_tomatoes=3, seed=2)
    ok = validate_dataset(_cfg(tmp_path / "data", tmp_path / "out"))
    assert not _has(ok.report, "COLUMNAS_FALTANTES", "error")
    m = pd.read_csv(tmp_path / "data" / "manifest.csv")
    m.drop(columns=["vista", "etiqueta"]).to_csv(tmp_path / "data" / "manifest.csv", index=False)
    v = validate_dataset(_cfg(tmp_path / "data", tmp_path / "out"))
    err = [f for f in v.report.findings if f.codigo == "COLUMNAS_FALTANTES"]
    assert err and err[0].severidad == "error"
    assert "vista" in err[0].mensaje and "etiqueta" in err[0].mensaje
    m.head(0).to_csv(tmp_path / "data" / "manifest.csv", index=False)  # solo encabezado
    v = validate_dataset(_cfg(tmp_path / "data", tmp_path / "out"))
    assert _has(v.report, "TABLA_VACIA", "error")


def test_duplicate_photo_same_tomato_view_day_is_a_warning(tmp_path):  # caso borde
    data = tmp_path / "data"
    generate(data, n_tomatoes=3, seed=3)
    m = pd.read_csv(data / "manifest.csv")
    row = m.iloc[[0]].copy()
    shutil.copy(data / "raw" / row["archivo"].iloc[0], data / "raw" / "copia.jpg")
    row["archivo"] = "copia.jpg"
    pd.concat([m, row]).to_csv(data / "manifest.csv", index=False)
    v = validate_dataset(_cfg(data, tmp_path / "out"))
    assert _has(v.report, "IMAGEN_DUPLICADA", "advertencia", row["tomate_id"].iloc[0])
    assert v.report.errors == []


def _digest(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def test_validation_does_not_modify_originals(seeded, tmp_path):  # FR-007
    data, _ = seeded
    before = _digest(data)
    v = validate_dataset(_cfg(data, tmp_path))
    write_validation_report(v, tmp_path / "reporte")
    assert _digest(data) == before


def _rows(tid, n_days, skip=(), start="2026-08-01 09:00"):
    t0 = pd.Timestamp(start)
    return [{"tomate_id": tid, "fecha_hora": t0 + pd.Timedelta(days=k), "vista": v, "archivo": f"{tid}_{v}_{k}.jpg",
             "etiqueta_ev1": "optima", "etiqueta_ev2": "optima", "etiqueta": "optima"}
            for k in range(n_days) if k not in skip for v in "AB"]


def test_lost_samples_are_exact_with_a_missing_day():  # FR-006
    caps, _ = build_captures(pd.DataFrame(_rows("T1", 8, skip=(3,)) + _rows("T2", 5)), CLASSES)
    s = samples_report(caps, window=3, horizon=1).set_index("tomate_id")
    # T1: k = 0,1,2,4,5,6,7 -> solo k = 6 (4,5,6 -> 7) es útil; sin el hueco aportaría 8 − 3 = 5
    assert (s.loc["T1", "muestras_utiles"], s.loc["T1", "muestras_perdidas"]) == (1, 4)
    assert (s.loc["T2", "muestras_utiles"], s.loc["T2", "muestras_perdidas"]) == (2, 0)


def test_first_photo_on_other_day_than_entry_is_an_error():  # FR-002, FR-004
    tomatoes = pd.DataFrame({"tomate_id": ["T1", "T2"], "lote": "", "variedad": "",
                             "fecha_ingreso": pd.to_datetime(["2026-07-31 08:00", "2026-08-01 08:00"]),
                             "fecha_uso": pd.NaT, "fecha_descarte": pd.NaT})
    caps, rep = build_captures(pd.DataFrame(_rows("T1", 5) + _rows("T2", 5)), CLASSES, tomatoes=tomatoes)
    assert _has(rep, "INGRESO_SIN_CAPTURA", "error", "T1")
    assert not _has(rep, "INGRESO_SIN_CAPTURA", "error", "T2")


def test_report_is_written_in_md_pdf_json(seeded, tmp_path):  # FR-009
    data, _ = seeded
    v = validate_dataset(_cfg(data, tmp_path))
    paths = write_validation_report(v, tmp_path / "reporte")
    assert {p.name for p in paths} == {"validacion.md", "validacion.pdf", "validacion.json"}
    md = (tmp_path / "reporte" / "validacion.md").read_text(encoding="utf-8")
    for section in ["Resumen", "Errores", "Advertencias", "Distribución de categorías", "Muestras por tomate"]:
        assert section in md, section
    summary = json.loads((tmp_path / "reporte" / "validacion.json").read_text(encoding="utf-8"))
    assert {"n_errores", "n_advertencias", "muestras_utiles", "muestras_perdidas"} <= set(summary)
    assert summary["n_errores"] == v.report.n_errors > 0
    assert (tmp_path / "reporte" / "validacion.pdf").stat().st_size > 1000

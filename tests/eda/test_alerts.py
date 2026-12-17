"""Reglas de alerta en el límite de su umbral (FR-018; data-model.md, Alerta)."""

import pytest

from tomate.eda import alerts as al

FIELDS = ("codigo", "nivel", "mensaje", "valor", "umbral", "recomendacion")


def _check(alert, codigo):
    assert alert is not None
    assert alert.codigo == codigo
    assert alert.nivel in {"alta", "media", "info"}
    for f in FIELDS:
        assert getattr(alert, f) not in (None, ""), f
    assert set(alert.to_dict()) == set(FIELDS)


def test_clase_minoritaria():
    out = al.clase_minoritaria({"optima": 0.60, "uso_prioritario": 0.301, "no_apta": 0.099}, 0.10)
    assert len(out) == 1
    _check(out[0], "CLASE_MINORITARIA")
    assert "no_apta" in out[0].mensaje and "9,9 %" in out[0].mensaje
    assert al.clase_minoritaria({"optima": 0.5, "no_apta": 0.10}, 0.10) == []


def test_kappa_bajo():
    _check(al.kappa_bajo(0.609, 0.61), "KAPPA_BAJO")
    assert al.kappa_bajo(0.61, 0.61) is None
    assert al.kappa_bajo(None, 0.61) is None  # sin doble etiquetado no hay κ


def test_exclusion_alta():
    _check(al.exclusion_alta(0.201, 0.20), "EXCLUSION_ALTA")
    assert al.exclusion_alta(0.20, 0.20) is None


def test_tomate_sin_muestras():
    a = al.tomate_sin_muestras(["T002", "T010"], 20)
    _check(a, "TOMATE_SIN_MUESTRAS")
    assert "T002" in a.mensaje and a.valor == 2
    assert al.tomate_sin_muestras([], 20) is None


def test_transicion_mejora():
    _check(al.transicion_mejora(1), "TRANSICION_MEJORA")
    assert al.transicion_mejora(0) is None


def test_meta_tomates():
    a = al.meta_tomates(84, 85)
    _check(a, "META_TOMATES")
    assert a.nivel == "info"
    assert al.meta_tomates(85, 85) is None


def test_sin_licencia():
    _check(al.sin_licencia("ds", None), "SIN_LICENCIA")
    _check(al.sin_licencia("ds", {"nombre": "ds", "licencia": ""}), "SIN_LICENCIA")
    assert al.sin_licencia("ds", {"licencia": "CC BY 4.0"}) is None


def test_duplicados():
    _check(al.duplicados("ds", 1, 500), "DUPLICADOS")
    assert al.duplicados("ds", 0, 500) is None


def test_thresholds_read_from_config():
    from tomate.config import load_config

    th = al.thresholds(load_config())
    assert th == pytest.approx({"min_class_fraction": 0.10, "min_kappa": 0.61, "max_excluded_fraction": 0.20,
                                "target_tomatoes": 85, "target_images": 1200})

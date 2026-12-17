"""Estadísticas de imagen: CIELAB, nitidez, exposición y dHash (FR-011, FR-015, FR-024; research R3–R5)."""

import numpy as np
import pytest
from PIL import Image, ImageFilter

from tomate.eda import image_stats as st
from tomate.synthetic import _draw_tomato


def test_srgb_to_lab_reference_colors():  # research R3
    lab = st.srgb_to_lab(np.array([[255, 255, 255], [255, 0, 0]], dtype=np.uint8))
    assert lab[0] == pytest.approx([100.0, 0.0, 0.0], abs=0.05)
    assert lab[1] == pytest.approx([53.24, 80.09, 67.20], abs=0.05)


def _noise(seed=0, size=256):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8))


def test_sharpness_drops_when_blurred():  # FR-011, research R4
    img = _noise()
    assert st.sharpness(img.filter(ImageFilter.GaussianBlur(3))) < st.sharpness(img) / 10


def test_brightness_and_exposure_clipping():  # FR-011, research R4
    black = Image.new("RGB", (64, 64), (0, 0, 0))
    gray = Image.new("RGB", (64, 64), (128, 128, 128))
    assert st.exposure_clipping(black) == pytest.approx(1.0)
    assert st.exposure_clipping(gray) == pytest.approx(0.0)
    assert st.brightness(gray) == pytest.approx(128, abs=1)


def test_dhash_identical_and_different_images():  # FR-024, research R5
    a, b = _noise(0), _noise(1)
    assert st.hamming(st.dhash(a), st.dhash(a)) == 0
    assert st.hamming(st.dhash(a), st.dhash(b)) > 4
    # casi duplicado: la misma foto reducida (una imagen con estructura, no ruido puro)
    tomato = _draw_tomato(0.5, np.zeros((0, 4)), np.random.default_rng(0), 256, 0.0)
    assert st.hamming(st.dhash(tomato), st.dhash(tomato.resize((180, 180)))) <= 4


def test_fruit_color_uses_mask_and_detects_ripeness():  # FR-015, research R3
    rng = np.random.default_rng(0)
    spots = np.zeros((0, 4))
    fresh = st.fruit_color_stats(_draw_tomato(0.0, spots, rng, 256, 0.0))
    rotten = st.fruit_color_stats(_draw_tomato(1.0, spots, rng, 256, 0.0))
    assert fresh["L"] < 70  # el fondo claro (L* ≈ 90) quedó fuera de la máscara
    assert fresh["a"] > rotten["a"] > 0
    assert fresh["a_b"] > rotten["a_b"]
    assert 0.0 < fresh["mask_fraction"] < 1.0


def test_image_table_one_row_per_path(tmp_path):  # FR-011
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.jpg"
        _noise(i, 600).save(p)
        paths.append(p)
    df = st.image_table(paths)
    assert len(df) == 3
    assert {"archivo", "ancho", "alto", "nitidez", "brillo", "exposicion", "L", "a", "b", "a_b", "tono", "dhash"} <= set(df.columns)
    assert (df["ancho"] == 600).all()

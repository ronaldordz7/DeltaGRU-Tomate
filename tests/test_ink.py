"""Número escrito al pie del tomate: detección, tapado y separación de cifras; sugerencias de color."""

import numpy as np
from PIL import Image, ImageDraw

from tomate.ink import digit_crops, hide_numbers, ink_mask, main_number_box, number_regions
from tomate.prelabel import color_stage, defect_level, srgb_to_lab


def _scene(faint_halo=True):
    im = Image.new("RGB", (600, 600), (232, 232, 228))
    d = ImageDraw.Draw(im)
    d.ellipse([200, 80, 400, 300], fill=(200, 40, 30))  # tomate
    d.rectangle([20, 20, 120, 120], fill=(40, 60, 170))  # mancha azul sólida (tela): no es tinta
    for x0 in (250, 320):  # «11» en tinta azul, con borde tenue
        if faint_halo:
            d.line([(x0, 380), (x0 + 10, 450)], fill=(170, 185, 225), width=14)
        d.line([(x0, 380), (x0 + 10, 450)], fill=(40, 90, 200), width=6)
    return im


def test_ink_mask_keeps_thin_strokes_and_drops_solid_blobs():
    m = ink_mask(_scene())
    assert m[380:450, 250:340].sum() > 200  # trazos del número
    assert m[20:120, 20:120].sum() == 0  # mancha sólida descartada por grosor


def test_number_box_is_the_one_at_the_foot_of_the_tomato():
    im = _scene()
    boxes = number_regions(im)
    assert len(boxes) == 1  # las dos cifras forman un solo número
    tomato = np.zeros((600, 600), bool)
    tomato[80:300, 200:400] = True
    b = main_number_box(im, tomato)
    assert b.y0 > 300 and 240 <= b.x0 <= 260


def test_hide_numbers_removes_core_and_faint_halo_and_keeps_tomato():
    out = hide_numbers(_scene())
    arr = np.asarray(out).astype(int)
    zone = arr[370:460, 240:345]
    assert (zone[..., 2] - zone[..., 0]).max() < 15  # sin rastro azulado del número
    assert tuple(arr[190, 300]) == (200, 40, 30)  # tomate intacto


def test_digit_crops_separate_digits_and_split_touching_ones():
    m = np.zeros((60, 120), bool)
    m[10:50, 20:25] = True
    m[10:50, 80:85] = True
    assert len(digit_crops(m)) == 2
    touching = np.zeros((40, 100), bool)  # «00» pegados: más ancho que alto
    touching[5:35, 5:50] = True
    touching[5:35, 50:95] = True
    touching[15:25, 15:40] = False
    touching[15:25, 60:85] = False
    touching[15:25, 48:52] = False
    crops = digit_crops(touching)
    assert len(crops) == 2 and crops[0].shape == (28, 28)


def test_color_stage_and_defect_thresholds():
    assert abs(srgb_to_lab(np.array([[255, 255, 255]]))[0, 0] - 100) < 0.1
    green = np.tile([[60, 150, 50]], (500, 1))
    red = np.tile([[200, 30, 25]], (500, 1))
    orange = np.tile([[230, 120, 40]], (500, 1))
    assert color_stage(green)["estadio"] == 1
    assert color_stage(red)["estadio"] == 3
    assert color_stage(orange)["estadio"] == 2
    assert [defect_level(p) for p in (0.1, 0.7, 0.97)] == [0, 1, 2]


def test_reading_sequence_check_flags_out_of_order_numbers():  # números de tomates vecinos al fondo
    from tomate.digits import sequence_check

    rows = [{"dia": "d1", "numero": n, "revisar": "no"} for n in ["1", "1", "64", "2", "35", "2", "3", "?", ""]]
    out = sequence_check(rows)
    assert [r["numero"] for r in out] == ["1", "1", "?", "2", "?", "2", "3", "?", ""]  # un error alto no bloquea los siguientes
    assert out[2]["revisar"] == out[4]["revisar"] == "sí"

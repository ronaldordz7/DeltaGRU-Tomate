"""Estadísticas de imagen: nitidez, brillo, exposición, color CIELAB y dHash (research R3–R5).

Todas las medidas se calculan sobre la imagen reducida a 512 px de lado mayor, para que sean
rápidas (1200 imágenes en menos de un minuto) y comparables entre cámaras de distinta resolución.

- Nitidez: varianza del Laplaciano en escala de grises (más alta = más nítida).
- Brillo: media del canal V de HSV (0–255).
- Exposición: fracción de píxeles recortados (V < 5 o V > 250).
- Color del fruto: L*, a*, b* (CIELAB, D65), índice a*/b* y tono medio, solo dentro de la máscara
  del fruto (umbral de Otsu sobre la saturación, `segment.SaturationSegmenter`).
- dHash: huella de 64 bits; distancia de Hamming 0 = duplicado exacto, ≤ 4 = casi duplicado.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..segment import SaturationSegmenter

MAX_SIDE = 512
CLIP_LOW, CLIP_HIGH = 5, 250

# sRGB (D65) -> XYZ, IEC 61966-2-1
_M = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def _open(img: Image.Image | str | Path) -> Image.Image:
    if isinstance(img, (str, Path)):
        with Image.open(img) as im:
            img = im.convert("RGB")
    return img.convert("RGB")


def reduce(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    img = img.convert("RGB")
    if max(img.size) <= max_side:
        return img
    out = img.copy()
    out.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    return out


def _gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float64)


def sharpness(img: Image.Image) -> float:
    """Varianza del Laplaciano (núcleo de 4 vecinos) sobre la imagen reducida."""
    g = _gray(reduce(img))
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def _value(img: Image.Image) -> np.ndarray:
    return np.asarray(reduce(img).convert("HSV"))[..., 2]


def brightness(img: Image.Image) -> float:
    return float(_value(img).mean())


def exposure_clipping(img: Image.Image) -> float:
    v = _value(img)
    return float(((v < CLIP_LOW) | (v > CLIP_HIGH)).mean())


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convierte valores sRGB de 8 bits (…, 3) a CIELAB (…, 3) con iluminante D65."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def fruit_color_stats(img: Image.Image, segmenter=None) -> dict:
    """Color medio del fruto. Si no se encuentra el fruto, usa toda la imagen y mask_fraction = NaN."""
    small = reduce(img)
    seg = segmenter or SaturationSegmenter()
    mask = seg.mask(small)
    rgb = np.asarray(small)
    found = mask is not None
    pixels = rgb[mask] if found else rgb.reshape(-1, 3)
    lab = srgb_to_lab(pixels)
    L, a, b = (float(v) for v in lab.mean(axis=0))
    hue = np.asarray(small.convert("HSV"))[..., 0]
    hue = (hue[mask] if found else hue.ravel()).astype(np.float64) / 256 * 2 * math.pi
    tone = math.degrees(math.atan2(np.sin(hue).mean(), np.cos(hue).mean())) % 360
    return {
        "L": L,
        "a": a,
        "b": b,
        "a_b": a / b if abs(b) > 1e-6 else float("nan"),
        "tono": tone,
        "mask_fraction": float(mask.mean()) if found else float("nan"),
    }


def dhash(img: Image.Image, size: int = 8) -> int:
    """Difference hash de size×size bits (64 por defecto)."""
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if x else "0" for x in bits), 2)


def hamming(h1: int | str, h2: int | str) -> int:
    h1 = int(h1, 16) if isinstance(h1, str) else h1
    h2 = int(h2, 16) if isinstance(h2, str) else h2
    return int(bin(h1 ^ h2).count("1"))


def image_stats(img: Image.Image | str | Path) -> dict:
    img = _open(img)
    small = reduce(img)
    stats = {
        "ancho": img.width,
        "alto": img.height,
        "nitidez": sharpness(small),
        "brillo": brightness(small),
        "exposicion": exposure_clipping(small),
    }
    color = fruit_color_stats(small)
    stats.update({k: color[k] for k in ("L", "a", "b", "a_b", "tono")})
    stats["fruto"] = color["mask_fraction"]
    stats["dhash"] = f"{dhash(small):016x}"
    return stats


def image_table(paths, root: str | Path | None = None, progress: bool = False) -> pd.DataFrame:
    """Una fila por imagen. `paths` son relativas a `root` si se da (p. ej. paths.raw_dir)."""
    rows = []
    iterator = paths
    if progress:
        from tqdm import tqdm

        iterator = tqdm(paths, desc="estadísticas de imagen")
    for p in iterator:
        full = Path(root) / p if root is not None else Path(p)
        rows.append({"archivo": str(p), **image_stats(full)})
    return pd.DataFrame(rows)


def mad_outliers(values: pd.Series, k: float = 3.0) -> pd.Series:
    """True si el valor está fuera de mediana ± k·MAD (MAD escalada a σ normal)."""
    med = values.median()
    mad = 1.4826 * (values - med).abs().median()
    if not mad or np.isnan(mad):
        return pd.Series(False, index=values.index)
    return (values - med).abs() > k * mad

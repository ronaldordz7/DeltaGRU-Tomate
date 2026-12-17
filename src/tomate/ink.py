"""El número escrito con tinta azul al pie de cada tomate: detectarlo, taparlo y leerlo.

    ink_mask(img)          → máscara de los trazos de tinta (histéresis: trazo tenue unido a un núcleo seguro)
    number_regions(img)    → cajas de los números (trazos cercanos agrupados), de mayor a menor
    hide_numbers(img)      → copia con los números tapados por el fondo de alrededor (etiquetado ciego)
    main_number_box(img)   → la caja del número que está al pie del tomate principal
    number_digits(img)     → las cifras del número (28×28, estilo MNIST) para el lector de digits.py

Tinta: tono azul-violeta (escala PIL 0-255: ≈ 135-200) y trazo delgado. El soporte
verde azulado y el tomate (rojo) quedan fuera del rango de tono.
"""

from __future__ import annotations


from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

CORE = {"h": (140, 195), "s": 70, "v": 40}  # tinta segura (centro del trazo)
WEAK = {"h": (135, 200), "s": 25, "v": 60}  # borde tenue del trazo, solo si toca un núcleo


def _hsv(img: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = np.asarray(img.convert("RGB").convert("HSV")).astype(int)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def stroke_half_width(size: int) -> float:
    """Medio grosor máximo de un trazo de plumón, en píxeles, para una foto de lado mayor `size`."""
    return max(5.0, 0.013 * size)


def ink_mask(img: Image.Image, min_core: int | None = None, max_half_width: float | None = None) -> np.ndarray:
    """Trazos de tinta: núcleo seguro más su borde tenue CERCANO, y solo trazos DELGADOS.

    El borde tenue se acepta solo a pocos píxeles de un núcleo: así las sombras azuladas del papel
    no se pegan al número. Las manchas sólidas de tono azul (soporte verde azulado, telas) se
    descartan por grosor: su distancia máxima al borde supera la de un trazo de plumón."""
    h, s, v = _hsv(img)
    core = (h >= CORE["h"][0]) & (h <= CORE["h"][1]) & (s > CORE["s"]) & (v > CORE["v"])
    weak = (h >= WEAK["h"][0]) & (h <= WEAK["h"][1]) & (s > WEAK["s"]) & (v > WEAK["v"])
    if not core.any():
        return core
    near = ndi.binary_dilation(core, iterations=max(2, max(img.size) // 250))
    weak = (weak & near) | core
    lab, n = ndi.label(weak)
    if n == 0:
        return np.zeros_like(core)
    idx = np.arange(1, n + 1)
    min_core = min_core if min_core is not None else max(8, (max(img.size) // 220) ** 2)
    max_hw = max_half_width if max_half_width is not None else stroke_half_width(max(img.size))
    core_count = ndi.sum(core, lab, idx)
    thickness = ndi.maximum(ndi.distance_transform_edt(weak), lab, idx)
    keep = np.zeros(n + 1, bool)
    keep[1:] = (core_count >= min_core) & (thickness <= max_hw)
    return keep[lab]


@dataclass
class Box:
    x0: int
    y0: int
    x1: int
    y1: int
    pixels: int

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    def grow(self, f: float, w: int, h: int) -> "Box":
        dx, dy = int((self.x1 - self.x0) * f) + 4, int((self.y1 - self.y0) * f) + 4
        return Box(max(0, self.x0 - dx), max(0, self.y0 - dy), min(w, self.x1 + dx), min(h, self.y1 + dy), self.pixels)


def number_regions(img: Image.Image, mask: np.ndarray | None = None) -> list[Box]:
    """Trazos cercanos (las cifras de un mismo número) agrupados en una caja."""
    mask = ink_mask(img) if mask is None else mask
    if not mask.any():
        return []
    gap = max(5, int(max(img.size) * 0.05))  # cifras de un número: separadas hasta ~10 % del lado
    lab, n = ndi.label(ndi.binary_dilation(mask, iterations=gap))
    boxes = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        part = mask[sl] & (lab[sl] == i)
        ys, xs = np.nonzero(part)
        if len(ys) < 20:
            continue
        y0, x0 = sl[0].start + ys.min(), sl[1].start + xs.min()
        boxes.append(Box(int(x0), int(y0), int(sl[1].start + xs.max() + 1), int(sl[0].start + ys.max() + 1), int(len(ys))))
    return sorted(boxes, key=lambda b: -b.pixels)


def hide_numbers(img: Image.Image) -> Image.Image:
    """Tapa los números con el fondo de alrededor (etiquetado ciego).

    Se tapa el trazo detectado y, en una zona amplia alrededor de cada número, todo píxel
    azulado (más azul que rojo): el borde tenue del trazo tiene saturación muy baja y el núcleo
    detectado puede ser mucho menor que el número. El relleno es por inpainting (OpenCV, Telea),
    que propaga el papel desde el borde; sin OpenCV, convolución normalizada. El rojo del tomate
    no se toca.
    """
    rgb = img.convert("RGB")
    mask = ink_mask(rgb)
    if not mask.any():
        return rgb
    w, hgt = rgb.size
    side = max(w, hgt)
    arr = np.asarray(rgb)
    h, s, v = _hsv(rgb)
    r_, g_, b_ = (arr[..., i].astype(int) for i in range(3))
    # tinta: el azul supera al rojo Y al verde (el soporte verde azulado tiene verde ≥ azul)
    bluish = (((h >= 140) & (h <= 205) & (s > 15)) | (b_ - r_ > 6)) & (b_ > g_ + 2)
    cover = mask.copy()
    for b in number_regions(rgb, mask):
        cx, cy = b.center
        half = max(0.045 * side, (b.x1 - b.x0), (b.y1 - b.y0))
        x0, x1 = int(max(0, cx - 1.2 * half)), int(min(w, cx + 1.2 * half))
        y0, y1 = int(max(0, cy - 1.2 * half)), int(min(hgt, cy + 1.2 * half))
        cover[y0:y1, x0:x1] |= bluish[y0:y1, x0:x1]
    cover = ndi.binary_dilation(cover, iterations=max(2, side // 250))
    tomato = ((h < 20) | (h > 235)) & (s > 90) & (v > 50)
    cover &= ~tomato | mask
    try:
        import cv2

        out = cv2.inpaint(np.ascontiguousarray(arr[..., ::-1]), cover.astype(np.uint8) * 255, max(3, side // 150),
                          cv2.INPAINT_TELEA)[..., ::-1]
        return Image.fromarray(np.ascontiguousarray(out))
    except ImportError:  # pragma: no cover - OpenCV viene con ultralytics
        pass
    valid = (~cover).astype(np.float32)
    a = arr.astype(np.float32)
    radius = max(8, side // 30)

    def blur(x: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)

    weight = blur((valid * 255).astype(np.uint8)) / 255.0
    fill = np.stack([blur((a[..., c] * valid).astype(np.uint8)) for c in range(3)], -1) / np.maximum(weight[..., None], 1e-3)
    fill = np.where(weight[..., None] > 0.02, fill, np.median(a[valid > 0], axis=0) if valid.any() else 200)
    return Image.fromarray(np.where(cover[..., None], np.clip(fill, 0, 255), a).astype(np.uint8))


def main_number_box(img: Image.Image, tomato_mask: np.ndarray | None = None) -> Box | None:
    """El número al pie del tomate principal: la caja más cercana al borde inferior del tomate.
    Sin máscara del tomate, la caja con más tinta."""
    boxes = number_regions(img)
    if not boxes:
        return None
    if tomato_mask is None or not tomato_mask.any():
        return boxes[0]
    ys, xs = np.nonzero(tomato_mask)
    foot = (float(xs.mean()), float(ys.max()))
    size = max(img.size)

    def score(b: Box) -> float:
        cx, cy = b.center
        below = 0 if cy >= foot[1] - 0.05 * size else 0.5 * size  # preferir lo que está debajo
        return np.hypot(cx - foot[0], cy - foot[1]) + below - 0.2 * np.sqrt(b.pixels)

    return min(boxes, key=score)



def stroke_mask(img: Image.Image, box: Box) -> np.ndarray:
    """Máscara de los trazos dentro de la caja (ampliada), con el grosor de trazo de la foto completa."""
    w, h = img.size
    g = box.grow(0.25, w, h)
    sub = img.crop((g.x0, g.y0, g.x1, g.y1))
    return ink_mask(sub, min_core=4, max_half_width=stroke_half_width(max(w, h)))


def stroke_image(img: Image.Image, box: Box, height: int = 96) -> Image.Image:
    """Trazos del número en negro sobre blanco (sin el fondo): para revisar a ojo."""
    m = ndi.binary_dilation(stroke_mask(img, box), iterations=1)
    out = Image.fromarray(np.where(m, 0, 255).astype(np.uint8)).convert("RGB")
    scale = height / max(1, out.height)
    out = out.resize((max(8, int(out.width * scale)), height), Image.BILINEAR)
    pad = Image.new("RGB", (out.width + height, int(height * 1.5)), "white")
    pad.paste(out, (height // 2, height // 4))
    return pad


def _to_mnist(part: np.ndarray) -> np.ndarray:
    """Cifra binaria → 28×28 como MNIST: trazo blanco sobre negro, caja de 20 px centrada por masa."""
    ys, xs = np.nonzero(part)
    part = part[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.uint8) * 255
    hh, ww = part.shape
    s = 20.0 / max(hh, ww)
    im = Image.fromarray(part).resize((max(1, round(ww * s)), max(1, round(hh * s))), Image.BILINEAR)
    canvas = np.zeros((28, 28), np.float32)
    a = np.asarray(im, np.float32) / 255.0
    y0, x0 = (28 - a.shape[0]) // 2, (28 - a.shape[1]) // 2
    canvas[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    cy, cx = ndi.center_of_mass(canvas) if canvas.sum() else (14, 14)
    return ndi.shift(canvas, (14 - cy, 14 - cx), order=1, mode="constant")


def digit_crops(mask: np.ndarray, max_digits: int = 3) -> list[np.ndarray]:
    """Separa las cifras (de izquierda a derecha). Trazos que se solapan en horizontal son la
    misma cifra (el «4», el «5» o el «7» de dos trazos)."""
    if not mask.any():
        return []
    m = mask
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    total = m.sum()
    parts = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        px = int((lab[sl] == i).sum())
        if px >= 0.04 * total:
            parts.append([sl[1].start, sl[1].stop, [i]])
    parts.sort(key=lambda p: p[0])
    merged: list[list] = []
    for p in parts:
        if merged:
            q = merged[-1]
            overlap = min(q[1], p[1]) - max(q[0], p[0])
            if overlap > 0.4 * min(q[1] - q[0], p[1] - p[0]):
                q[1], q[2] = max(q[1], p[1]), q[2] + p[2]
                continue
        merged.append(p)
    if len(merged) > max_digits:
        return []
    digits = [np.isin(lab, p[2]) for p in merged]
    if len(digits) == 1:
        digits = _split_touching(digits[0])
    return [_to_mnist(d) for d in digits]


def _split_touching(part: np.ndarray, wide: float = 1.15) -> list[np.ndarray]:
    """Dos cifras pegadas (un solo trazo más ancho que alto): se cortan por la columna con menos
    tinta en el tercio central."""
    ys, xs = np.nonzero(part)
    x0, x1, hh = xs.min(), xs.max() + 1, ys.max() - ys.min() + 1
    if (x1 - x0) < wide * hh:
        return [part]
    prof = part[:, x0:x1].sum(0)
    lo, hi = int(0.3 * len(prof)), int(0.7 * len(prof))
    cut = x0 + lo + int(np.argmin(prof[lo:hi]))
    left, right = part.copy(), part.copy()
    left[:, cut:] = False
    right[:, :cut] = False
    return [p for p in (left, right) if p.any()]


def number_digits(img: Image.Image, tomato_mask: np.ndarray | None = None) -> tuple[list[np.ndarray], Box | None]:
    box = main_number_box(img, tomato_mask)
    if box is None:
        return [], None
    return digit_crops(stroke_mask(img, box)), box

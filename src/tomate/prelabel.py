"""Pre-etiquetado asistido: SUGERENCIAS de madurez y defecto para acelerar el reetiquetado.

Las sugerencias NO son etiquetas: la página de reetiquetado las muestra marcadas y la persona
las confirma o corrige (etiquetado asistido con verificación humana, docs/07_guia_etiquetado.md).

Madurez (escala de 4 niveles de docs/07; se sugieren los niveles 1-3):
    se mide sobre los píxeles del tomate en el recorte (fondo gris neutro), tras corregir el
    balance de blancos con los píxeles neutros de la foto original. «Con color» = a* > umbral
    (deja de ser verde); «rojo» = ángulo de tono h_ab menor que un umbral. Los umbrales son
    aproximados y se ajustan en `relabel.color` de la configuración.

Defecto: probabilidad de «podrido» de una regresión logística sobre las características del
    extractor preentrenado con el dataset público (Fresh/Rotten). Hay cambio de dominio: es solo
    una pista para ordenar la revisión, no un detector validado en Los Betos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .dataset import crop_path

DEFAULT_COLOR = {"a_color": 5.0, "hue_rojo": 50.0, "frac_color_min": 0.60, "frac_rojo_firme": 0.70}
DEFAULT_DEFECT = {"leve": 0.60, "grave": 0.95}


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb: [..., 3] en 0-255 → CIELAB (D65)."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def white_balance_gains(raw: Image.Image) -> np.ndarray:
    """Ganancias por canal con los píxeles casi neutros y claros de la foto (papel, mesa clara)."""
    im = raw.convert("RGB")
    im.thumbnail((400, 400))
    arr = np.asarray(im).reshape(-1, 3).astype(np.float64)
    mx, mn = arr.max(1), arr.min(1)
    neutral = (mx > 110) & ((mx - mn) / np.maximum(mx, 1) < 0.15)
    if neutral.sum() < 200:
        return np.ones(3)
    mean = arr[neutral].mean(0)
    gains = mean.mean() / np.maximum(mean, 1)
    return np.clip(gains, 0.7, 1.4)


def tomato_pixels(crop: Image.Image, gains: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(crop.convert("RGB")).reshape(-1, 3).astype(np.float64)
    keep = np.abs(arr - 128).sum(1) > 6  # el fondo del recorte es gris 128 exacto
    px = arr[keep] if keep.sum() > 100 else arr
    if gains is not None:
        px = np.clip(px * gains, 0, 255)
    return px


def color_stage(px: np.ndarray, params: dict | None = None) -> dict:
    """Madurez sugerida (escala de docs/07): 1 verde-pintón, 2 rojo claro / anaranjado, 3 rojo firme.

    El nivel 4 (rojo oscuro / sobremaduro) no se sugiere: sin tarjeta de color de referencia el
    color solo no lo distingue de forma fiable; lo marca la persona.
    """
    p = DEFAULT_COLOR | (params or {})
    lab = srgb_to_lab(px)
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    hue = np.degrees(np.arctan2(b, a)) % 360
    colored = a > p["a_color"]
    frac_color = float(colored.mean())
    frac_red = float((colored & (hue < p["hue_rojo"])).mean())
    if frac_color < p["frac_color_min"]:
        stage = 1
    elif frac_red < p["frac_rojo_firme"]:
        stage = 2
    else:
        stage = 3
    sel = colored if colored.any() else np.ones(len(px), bool)
    return {"estadio": stage, "frac_color": frac_color, "frac_rojo": frac_red,
            "L": float(np.median(L[sel])), "croma": float(np.median(np.hypot(a, b)[sel])),
            "hue": float(np.median(hue[sel]))}


def defect_level(p_rotten: float, params: dict | None = None) -> int:
    p = DEFAULT_DEFECT | (params or {})
    return 2 if p_rotten >= p["grave"] else 1 if p_rotten >= p["leve"] else 0


def rotten_probabilities(cfg, image_paths: list[Path]) -> np.ndarray:
    """P(podrido) por imagen: logística ajustada a las características del dataset público."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader

    from .models import Backbone
    from .pretrain_backbone import _PathDataset, scan_public
    from .utils import get_device

    device = get_device()
    ckpt = cfg.backbone.tomato_checkpoint if Path(cfg.backbone.tomato_checkpoint).exists() else None
    bb = Backbone(cfg.backbone.name, cfg.backbone.pretrained, ckpt).to(device).eval()

    @torch.no_grad()
    def feats(paths):
        out = []
        for x, _ in DataLoader(_PathDataset(paths, [0] * len(paths), 224), batch_size=64):
            out.append(bb(x.to(device)).float().cpu().numpy())
        return np.concatenate(out)

    pub = scan_public(cfg.paths.public_dir)
    if pub.empty:
        raise FileNotFoundError(f"No hay imágenes públicas en {cfg.paths.public_dir} (`tomate download-public`).")
    y = pub["cls"].str.lower().str.contains("rotten|podrid").astype(int).values
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
    clf.fit(feats(list(pub["path"])), y)
    return clf.predict_proba(feats([str(p) for p in image_paths]))[:, 1]


def prelabel_captures(cfg, caps: pd.DataFrame) -> pd.DataFrame:
    """caps: codigo, path_A, path_B → sugerencias por captura (peor de las dos vistas)."""
    rc = dict(cfg.get("relabel", {}) or {})
    color_p, defect_p = rc.get("color"), rc.get("defecto")
    raw = Path(cfg.paths.raw_dir)
    rows, crops = [], []
    for c in caps.itertuples():
        views = {}
        for v in ("A", "B"):
            rel = getattr(c, f"path_{v}")
            cp = crop_path(cfg.paths.crops_dir, rel)
            crops.append(cp)
            with Image.open(raw / rel) as r:
                gains = white_balance_gains(r)
            with Image.open(cp) as im:
                views[v] = color_stage(tomato_pixels(im, gains), color_p)
        best = max(views.values(), key=lambda d: d["estadio"])  # la vista más madura manda
        rows.append({"codigo": c.codigo, "estadio_sug": best["estadio"],
                     **{f"{k}_{v}": d[k] for v, d in views.items() for k in ("frac_color", "frac_rojo", "L", "croma", "hue")}})
    out = pd.DataFrame(rows)
    p = rotten_probabilities(cfg, crops).reshape(len(caps), 2)
    out["p_podrido"] = p.max(1)
    out["defecto_sug"] = [defect_level(x, defect_p) for x in out["p_podrido"]]
    return out

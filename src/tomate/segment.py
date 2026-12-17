"""Recorte de la región de interés (el tomate) antes de extraer características (Tabla 7).

Métodos (configs/default.yaml -> segment.method):
    sam3       SAM 3 (Meta, 2025) con el texto "tomato": ya sabe reconocer tomates sin entrenar.
    yolo       Cualquier modelo YOLO-seg/detección de Ultralytics entrenado en tomates.
    saturation Umbral de Otsu sobre la saturación HSV: sirve con fondo neutro controlado y sin GPU.
    none       Sin segmentación: solo redimensiona la imagen completa.

Para cada imagen se guarda un recorte cuadrado de image_size×image_size en data/crops/,
con el fondo fuera de la máscara en gris neutro (segment.background = gray).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .dataset import crop_path
from .utils import LOG

GRAY = 128


class Segmenter:
    """Interfaz: devuelve una máscara booleana HxW del tomate principal (o None si no lo encuentra)."""

    def mask(self, img: Image.Image) -> np.ndarray | None:  # pragma: no cover - interfaz
        raise NotImplementedError


class NoSegmenter(Segmenter):
    def mask(self, img):
        return np.ones((img.height, img.width), dtype=bool)


class SaturationSegmenter(Segmenter):
    """El tomate (rojo/naranja/verde saturado) contrasta con un fondo blanco/gris de baja saturación."""

    def mask(self, img):
        """Saturación > Otsu, sin tonos azules (tinta, telas); se conserva solo la región principal
        (mayor área ponderada por cercanía al centro, como en SAM 3) con sus huecos rellenos (cáliz)."""
        from scipy import ndimage

        hsv = np.asarray(img.convert("HSV"))
        h, s = hsv[..., 0], hsv[..., 1].astype(np.uint8)
        thr = _otsu(s)
        # Sin tonos azules (tinta, telas). Los amarillos no se quitan: el brillo y el cáliz del tomate
        # son amarillentos. La madera tiene el mismo tono que el tomate: solo la separa la forma.
        m = (s > thr) & ~((h >= 130) & (h <= 200))
        if m.mean() <= 0.01:
            return None
        r = max(1, min(img.size) // 200)
        m = ndimage.binary_opening(m, iterations=r)
        labels, n = ndimage.label(m)
        if n == 0:
            return None
        sizes = ndimage.sum(m, labels, range(1, n + 1))
        keep = [i + 1 for i in np.argsort(sizes)[::-1][:8] if sizes[i] >= 0.002 * m.size]  # candidatos grandes
        if not keep:
            return None
        cands = [ndimage.binary_fill_holes(labels == i) for i in keep]
        return _pick_main(cands, roundness=True)


class UltralyticsSegmenter(Segmenter):
    """SAM 3 (texto) o YOLO (clases). Elige la instancia más grande y cercana al centro."""

    def __init__(self, method: str, weights: str, text_prompt: str = "tomato", conf: float = 0.25):
        try:
            import ultralytics  # noqa: F401
        except ImportError as exc:
            raise ImportError("Instala el extra de segmentación: pip install -e '.[segment]'") from exc
        if not Path(weights).exists():
            raise FileNotFoundError(
                f"No se encontraron los pesos {weights}. Ver weights/README.md para descargarlos."
            )
        self.method = method
        self.text = text_prompt
        if method == "sam3":
            from ultralytics.models.sam import SAM3SemanticPredictor

            overrides = dict(conf=conf, task="segment", mode="predict", model=weights, half=True, save=False, verbose=False)
            self.predictor = SAM3SemanticPredictor(overrides=overrides)
        else:
            from ultralytics import YOLO

            self.model = YOLO(weights)
            self.conf = conf

    def mask(self, img):
        arr = np.asarray(img.convert("RGB"))[..., ::-1].copy()  # Ultralytics espera BGR
        if self.method == "sam3":
            self.predictor.set_image(arr)
            results = self.predictor(text=[self.text])
        else:
            results = self.model.predict(arr, conf=self.conf, verbose=False)
        if not results:
            return None
        r = results[0]
        if getattr(r, "masks", None) is not None and r.masks is not None and len(r.masks):
            masks = r.masks.data.cpu().numpy() > 0.5
            masks = [np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 0 for m in masks]
        elif getattr(r, "boxes", None) is not None and len(r.boxes):
            masks = []
            for x1, y1, x2, y2 in r.boxes.xyxy.cpu().numpy().astype(int):
                m = np.zeros((img.height, img.width), dtype=bool)
                m[y1:y2, x1:x2] = True
                masks.append(m)
        else:
            return None
        return _pick_main(masks)


def _pick_main(masks: list[np.ndarray], roundness: bool = False) -> np.ndarray:
    """Instancia principal: mayor área ponderada por cercanía al centro (una fruta por foto).

    roundness=True también pondera cuánto llena la región la elipse de su caja (≈ 0,8-1 en un
    tomate; bajo en tablas o bordes alargados y diagonales), elevado al cuadrado."""
    h, w = masks[0].shape
    best, best_score = None, -1.0
    for m in masks:
        area = m.sum()
        if area == 0:
            continue
        ys, xs = np.nonzero(m)
        dist = np.hypot(ys.mean() / h - 0.5, xs.mean() / w - 0.5)
        score = area * (1.0 - dist)
        if roundness:
            bh, bw = np.ptp(ys) + 1, np.ptp(xs) + 1
            fill = min(1.0, area / (np.pi / 4 * bh * bw))
            aspect = min(bh, bw) / max(bh, bw)
            score *= (fill * aspect) ** 2
        if score > best_score:
            best, best_score = m, score
    return best


def _otsu(values: np.ndarray) -> int:
    hist = np.bincount(values.ravel(), minlength=256).astype(float)
    total = hist.sum()
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * np.arange(256)) / total
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.nanargmax(sigma_b))


def crop_to_mask(img: Image.Image, mask: np.ndarray | None, size: int, margin: float, background: str) -> Image.Image:
    """Recorte cuadrado alrededor de la máscara con margen; fondo gris opcional."""
    if mask is None or not mask.any():
        mask = np.ones((img.height, img.width), dtype=bool)
    arr = np.asarray(img.convert("RGB")).copy()
    if background == "gray":
        arr[~mask] = GRAY
    ys, xs = np.nonzero(mask)
    # Percentiles en vez de mín/máx: robusto ante píxeles sueltos de la máscara.
    y1, y2 = np.percentile(ys, [0.5, 99.5]).astype(int)
    x1, x2 = np.percentile(xs, [0.5, 99.5]).astype(int)
    cy, cx = (y1 + y2) / 2, (x1 + x2) / 2
    side = max(y2 - y1, x2 - x1) * (1 + 2 * margin)
    half = side / 2
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    # El cuadrado puede salirse de la imagen: se rellena con gris en vez de negro.
    out = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (GRAY, GRAY, GRAY))
    clip = (max(box[0], 0), max(box[1], 0), min(box[2], img.width), min(box[3], img.height))
    out.paste(Image.fromarray(arr).crop(clip), (clip[0] - box[0], clip[1] - box[1]))
    return out.resize((size, size), Image.BILINEAR)


def build_segmenter(cfg) -> Segmenter:
    s = cfg.segment
    if s.method == "none":
        return NoSegmenter()
    if s.method == "saturation":
        return SaturationSegmenter()
    if s.method == "sam3":
        return UltralyticsSegmenter("sam3", s.sam3_weights, s.text_prompt)
    if s.method == "yolo":
        return UltralyticsSegmenter("yolo", s.yolo_weights)
    raise ValueError(f"segment.method desconocido: {s.method}")


def segment_dataset(cfg, files: list[str], overwrite: bool = False) -> dict:
    """Genera data/crops/ para todos los archivos del manifiesto. Devuelve un resumen."""
    seg = build_segmenter(cfg)
    s = cfg.segment
    raw_dir, crops_dir = Path(cfg.paths.raw_dir), Path(cfg.paths.crops_dir)
    n_done = n_skip = n_fail = 0
    failed = []
    for archivo in tqdm(files, desc=f"Segmentando ({s.method})"):
        out = crop_path(crops_dir, archivo)
        if out.exists() and not overwrite:
            n_skip += 1
            continue
        img = Image.open(raw_dir / archivo).convert("RGB")
        mask = seg.mask(img)
        if mask is None:
            n_fail += 1
            failed.append(archivo)
        out.parent.mkdir(parents=True, exist_ok=True)
        crop_to_mask(img, mask, s.image_size, s.margin, s.background if mask is not None else "keep").save(out)
        n_done += 1
    if failed:
        LOG.warning("No se detectó tomate en %d imágenes (se guardó la imagen completa): %s", n_fail, failed[:10])
    return {"procesadas": n_done, "omitidas_ya_existian": n_skip, "sin_deteccion": n_fail, "archivos_sin_deteccion": failed}


def preview_grid(cfg, files: list[str], out_path: str | Path, n: int = 20) -> None:
    """Lámina con pares (original | recorte) para inspección visual."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = files[:n]
    if not files:
        return
    fig, axes = plt.subplots(len(files), 2, figsize=(4, 2 * len(files)))
    axes = np.atleast_2d(axes)
    for ax, archivo in zip(axes, files):
        ax[0].imshow(Image.open(Path(cfg.paths.raw_dir) / archivo))
        ax[1].imshow(Image.open(crop_path(cfg.paths.crops_dir, archivo)))
        ax[0].set_title(Path(archivo).name, fontsize=6)
        for a in ax:
            a.axis("off")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

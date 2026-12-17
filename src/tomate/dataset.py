"""Datasets de PyTorch.

- SingleImageDataset   : una imagen (vista A o B) con la categoría de SU captura -> ajuste de la EfficientNet.
- SequenceDataset      : secuencia de imágenes (t−48, t−24, t) + ingreso -> ajuste conjunto.
- FeatureSequenceDataset: lo mismo pero con características ya extraídas -> entrenamiento rápido de M0/M1.

Preprocesamiento (sección 5.7): 224×224 y normalización con media/desviación de ImageNet.
El aumento de datos se aplica SOLO en entrenamiento y con los mismos parámetros para todas
las imágenes de una misma secuencia.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_path(crops_dir: str | Path, archivo: str) -> Path:
    """Ruta del recorte generado por `tomate segment` para una imagen del manifiesto."""
    return Path(crops_dir) / Path(archivo).with_suffix(".png")


class SequenceAugment:
    """Parámetros aleatorios sorteados UNA vez y aplicados a todas las imágenes de la muestra."""

    def __init__(self, max_rotation: float = 15.0, brightness: float = 0.10, contrast: float = 0.10):
        self.max_rotation = max_rotation
        self.brightness = brightness
        self.contrast = contrast

    def sample(self) -> dict:
        return {
            "hflip": random.random() < 0.5,
            "vflip": random.random() < 0.5,
            "angle": random.uniform(-self.max_rotation, self.max_rotation),
            "brightness": random.uniform(1 - self.brightness, 1 + self.brightness),
            "contrast": random.uniform(1 - self.contrast, 1 + self.contrast),
        }

    @staticmethod
    def apply(img: Image.Image, p: dict) -> Image.Image:
        if p["hflip"]:
            img = TF.hflip(img)
        if p["vflip"]:
            img = TF.vflip(img)
        img = TF.rotate(img, p["angle"], fill=[128, 128, 128])
        img = TF.adjust_brightness(img, p["brightness"])
        img = TF.adjust_contrast(img, p["contrast"])
        return img


def load_image(path: str | Path, size: int, params: dict | None = None) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    if params is not None:
        img = SequenceAugment.apply(img, params)
    t = TF.to_tensor(img)
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


class SingleImageDataset(Dataset):
    def __init__(self, captures: pd.DataFrame, crops_dir: str | Path, size: int = 224, augment: bool = False):
        self.items = []
        for _, row in captures.iterrows():
            for view in ("A", "B"):
                self.items.append((crop_path(crops_dir, row[f"path_{view}"]), int(row["label"])))
        self.size = size
        self.aug = SequenceAugment() if augment else None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        params = self.aug.sample() if self.aug else None
        return load_image(path, self.size, params), label


class SequenceDataset(Dataset):
    def __init__(
        self,
        windows: pd.DataFrame,
        captures: pd.DataFrame,
        crops_dir: str | Path,
        size: int = 224,
        augment: bool = False,
    ):
        self.windows = windows.reset_index(drop=True)
        self.captures = captures
        self.crops_dir = crops_dir
        self.size = size
        self.aug = SequenceAugment() if augment else None

    def __len__(self) -> int:
        return len(self.windows)

    def _capture_images(self, idx: int, params) -> torch.Tensor:
        row = self.captures.loc[idx]
        return torch.stack(
            [load_image(crop_path(self.crops_dir, row[f"path_{v}"]), self.size, params) for v in ("A", "B")]
        )

    def __getitem__(self, i: int):
        w = self.windows.loc[i]
        params = self.aug.sample() if self.aug else None
        seq = torch.stack([self._capture_images(idx, params) for idx in w["seq_idx"]])
        entry = self._capture_images(w["entry_idx"], params)
        return _targets(seq, entry, w)


class FeatureSequenceDataset(Dataset):
    """`features`: tensor [N_capturas, 2, F] alineado con el índice de `captures`."""

    def __init__(self, windows: pd.DataFrame, features: torch.Tensor):
        self.windows = windows.reset_index(drop=True)
        self.features = features

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        w = self.windows.loc[i]
        seq = self.features[list(w["seq_idx"])]
        entry = self.features[w["entry_idx"]]
        return _targets(seq, entry, w)


def _targets(seq: torch.Tensor, entry: torch.Tensor, w) -> dict:
    days = float(w["days"])
    return {
        "x": seq,
        "x0": entry,
        "y": torch.tensor(int(w["y"]), dtype=torch.long),
        "days": torch.tensor(0.0 if np.isnan(days) else days, dtype=torch.float32),
        "days_mask": torch.tensor(0.0 if np.isnan(days) else 1.0, dtype=torch.float32),
    }

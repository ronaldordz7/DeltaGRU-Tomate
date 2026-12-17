"""Etapas del extractor de características (EfficientNet-B0).

Etapa A  pretrain_public    ImageNet -> datasets públicos de tomate (fresco/podrido, madurez).
                             Enseña al backbone qué es un tomate y cómo se ve su deterioro.
                             Salida: weights/backbone_tomato.pt
Etapa B  finetune_backbone  Ajuste con imágenes INDIVIDUALES de Los Betos (solo tomates de entrenamiento),
                             descongelando los 2 últimos bloques (sección 5.7 y Tabla 9).
                             Salida: outputs/<run>/backbone/backbone_finetuned.pt
         extract_features   Vector de 1280 por imagen (vistas A y B de cada captura) para entrenar M0/M1.
         linear_probe       Compara ImageNet vs backbone de tomate con una regresión logística
                             (justificación del preentrenamiento intermedio).
"""

from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .dataset import SequenceAugment, SingleImageDataset, crop_path, load_image
from .models import Backbone
from .utils import LOG, get_device, run_dir, set_seed, write_json

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_DIRS = {"train", "val", "valid", "validation", "test"}


# --------------------------------------------------------------------------- datos públicos
def scan_public(public_dir: str | Path) -> pd.DataFrame:
    """Imágenes en formato carpeta/clase. La clase es la ruta de la carpeta padre sin
    los nombres de partición (train/val/test), p. ej. 'tomato_quality/rotten'."""
    root = Path(public_dir)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        parts = [x for x in p.parent.relative_to(root).parts if x.lower() not in SPLIT_DIRS]
        rows.append({"path": str(p), "cls": "/".join(parts)})
    return pd.DataFrame(rows, columns=["path", "cls"])


class _PathDataset(Dataset):
    def __init__(self, paths, labels, size=224, augment=False):
        self.paths, self.labels, self.size = list(paths), list(labels), size
        self.aug = SequenceAugment() if augment else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        params = self.aug.sample() if self.aug else None
        return load_image(self.paths[i], self.size, params), self.labels[i]


# --------------------------------------------------------------------------- bucle genérico
def _class_weights(labels, n_classes, device):
    counts = np.bincount(np.asarray(labels), minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32, device=device)


def train_image_classifier(
    backbone: Backbone,
    n_classes: int,
    train_ds,
    val_ds,
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    num_workers: int = 4,
    amp: bool = True,
    class_weights: bool = True,
) -> tuple[Backbone, list[dict]]:
    """Entrena backbone + capa lineal; detención temprana con F1-macro de validación."""
    device = get_device()
    head = nn.Linear(backbone.feat_dim, n_classes)
    model = nn.Sequential(backbone, head).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    labels = [y for _, y in train_ds.items] if hasattr(train_ds, "items") else list(train_ds.labels)
    loss_fn = nn.CrossEntropyLoss(weight=_class_weights(labels, n_classes, device) if class_weights else None)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    tl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=len(train_ds) > batch_size)
    vl = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers)

    best_f1, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for x, y in tqdm(tl, desc=f"época {epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
        y_true, y_pred = _predict(model, vl, device, amp)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        history.append({"epoch": epoch, "train_loss": total / len(train_ds), "val_f1_macro": f1, "val_acc": acc})
        LOG.info("época %d | pérdida %.4f | val F1-macro %.4f | val acc %.4f", epoch, total / len(train_ds), f1, acc)
        if f1 > best_f1:
            best_f1, best_state, wait = f1, copy.deepcopy(backbone.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                LOG.info("Detención temprana en la época %d (mejor F1-macro %.4f)", epoch, best_f1)
                break
    backbone.load_state_dict(best_state)
    return backbone, history


@torch.no_grad()
def _predict(model, loader, device, amp):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x.to(device))
        ys.append(y.numpy())
        ps.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


# --------------------------------------------------------------------------- etapa A
def pretrain_public(cfg) -> dict:
    set_seed(cfg.seed)
    df = scan_public(cfg.paths.public_dir)
    if df.empty:
        raise FileNotFoundError(f"No hay imágenes en {cfg.paths.public_dir}. Ejecuta primero `tomate download-public`.")
    classes = sorted(df["cls"].unique())
    LOG.info("Datasets públicos: %d imágenes, %d clases: %s", len(df), len(classes), classes)
    df["y"] = df["cls"].map({c: i for i, c in enumerate(classes)})
    rng = np.random.default_rng(cfg.seed)
    is_val = rng.random(len(df)) < cfg.public_pretrain.val_fraction
    p = cfg.public_pretrain
    backbone = Backbone(cfg.backbone.name, cfg.backbone.pretrained)
    backbone.set_trainable_blocks(None)  # todo entrenable con tasa baja
    train_ds = _PathDataset(df.loc[~is_val, "path"], df.loc[~is_val, "y"], cfg.segment.image_size, augment=True)
    val_ds = _PathDataset(df.loc[is_val, "path"], df.loc[is_val, "y"], cfg.segment.image_size)
    backbone, history = train_image_classifier(
        backbone, len(classes), train_ds, val_ds, p.lr, p.batch_size, p.max_epochs, p.patience,
        cfg.train.num_workers, cfg.train.amp,
    )
    out = Path(cfg.backbone.tomato_checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(backbone.net.state_dict(), out)
    info = {"checkpoint": str(out), "classes": classes, "n_images": len(df), "n_val": int(is_val.sum()), "history": history}
    write_json(info, out.with_suffix(".json"))
    LOG.info("Backbone de tomate guardado en %s", out)
    return info


# --------------------------------------------------------------------------- etapa B
def finetune_backbone(cfg, captures: pd.DataFrame, split: dict) -> Path:
    set_seed(cfg.seed)
    f = cfg.backbone.finetune
    backbone = Backbone(cfg.backbone.name, cfg.backbone.pretrained, cfg.backbone.tomato_checkpoint)
    backbone.set_trainable_blocks(cfg.backbone.trainable_blocks)
    tr = captures[captures["tomate_id"].isin(split["train"])]
    va = captures[captures["tomate_id"].isin(split["val"])]
    size = cfg.segment.image_size
    train_ds = SingleImageDataset(tr, cfg.paths.crops_dir, size, augment=True)
    val_ds = SingleImageDataset(va, cfg.paths.crops_dir, size)
    backbone, history = train_image_classifier(
        backbone, len(cfg.data.classes), train_ds, val_ds, f.lr, f.batch_size, f.max_epochs, f.patience,
        cfg.train.num_workers, cfg.train.amp, cfg.train.class_weighted_ce,
    )
    out = run_dir(cfg) / "backbone" / "backbone_finetuned.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(backbone.net.state_dict(), out)
    write_json({"history": history}, out.with_suffix(".json"))
    return out


# --------------------------------------------------------------------------- características
@torch.no_grad()
def extract_features(cfg, captures: pd.DataFrame, checkpoint: str | Path | None) -> torch.Tensor:
    """Tensor [N_capturas, 2, 1280] (vista A, vista B) alineado con captures.index."""
    device = get_device()
    backbone = Backbone(cfg.backbone.name, cfg.backbone.pretrained, checkpoint).to(device).eval()
    size = cfg.segment.image_size
    paths = [crop_path(cfg.paths.crops_dir, row[f"path_{v}"]) for _, row in captures.iterrows() for v in ("A", "B")]
    ds = _PathDataset(paths, [0] * len(paths), size)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=cfg.train.num_workers)
    feats = []
    for x, _ in tqdm(loader, desc="Extrayendo características"):
        with torch.autocast(device.type, enabled=cfg.train.amp and device.type == "cuda"):
            feats.append(backbone(x.to(device)).float().cpu())
    return torch.cat(feats).reshape(len(captures), 2, -1)


def linear_probe(cfg, captures: pd.DataFrame, split: dict) -> dict:
    """F1-macro de una regresión logística sobre la categoría ACTUAL de cada captura,
    con características de (a) ImageNet y (b) el backbone preentrenado en tomates."""
    results = {}
    candidates = {"imagenet": None}
    if Path(cfg.backbone.tomato_checkpoint).exists():
        candidates["tomate_publico"] = cfg.backbone.tomato_checkpoint
    tr = captures["tomate_id"].isin(split["train"]).values
    va = captures["tomate_id"].isin(split["val"]).values
    y = captures["label"].values
    for name, ckpt in candidates.items():
        feats = extract_features(cfg, captures, ckpt).flatten(1).numpy()
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(feats[tr], y[tr])
        pred = clf.predict(feats[va])
        results[name] = {
            "f1_macro": float(f1_score(y[va], pred, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y[va], pred)),
        }
        LOG.info("Linear probe %-15s F1-macro %.4f", name, results[name]["f1_macro"])
    write_json(results, run_dir(cfg) / "metrics" / "linear_probe.json")
    return results


# --------------------------------------------------------------------------- descarga
def download_public(cfg, dataset: str = "Project-AgML/tomato_quality_classification") -> Path:
    """Descarga un dataset de clasificación de Hugging Face y lo guarda como carpeta/clase."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Instala el extra: pip install -e '.[public]'") from exc
    name = dataset.split("/")[-1]
    root = Path(cfg.paths.public_dir) / name
    ds = load_dataset(dataset)
    for split_name, part in ds.items():
        img_col = next(c for c, f in part.features.items() if f.__class__.__name__ == "Image")
        lab_col = next((c for c, f in part.features.items() if f.__class__.__name__ == "ClassLabel"), None)
        names = part.features[lab_col].names if lab_col else None
        for i, ex in enumerate(tqdm(part, desc=f"{name}/{split_name}")):
            label = names[ex[lab_col]] if names else "sin_clase"
            out = root / split_name / str(label) / f"{i:06d}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            ex[img_col].convert("RGB").save(out, quality=95)
    LOG.info("Dataset guardado en %s", root)
    return root

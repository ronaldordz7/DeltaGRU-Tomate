"""Entrenamiento del modelo de referencia (M0) y del propuesto (M1).

Ambos usan los mismos datos, la misma partición por tomate, el mismo backbone ajustado,
los mismos hiperparámetros y las mismas semillas (variable independiente: solo el vector
de entrada de la GRU).

Pérdida = entropía cruzada ponderada por clase + λ · L1(días restantes)   (Tabla 9)
Optimizador Adam: 1e-4 para la EfficientNet (solo en ajuste conjunto), 1e-3 para el resto.
Detención temprana según el F1-macro de validación.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from .dataset import FeatureSequenceDataset, SequenceDataset
from .models import Backbone, SequenceModel, build_temporal
from .utils import LOG, get_device, run_dir, set_seed, write_json


def _loaders(cfg, windows: pd.DataFrame, captures, features, shuffle: bool, augment: bool):
    if features is not None:
        ds = FeatureSequenceDataset(windows, features)
        workers = 0
    else:
        ds = SequenceDataset(windows, captures, cfg.paths.crops_dir, cfg.segment.image_size, augment=augment)
        workers = cfg.train.num_workers
    return DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=shuffle, num_workers=workers)


def _build_model(cfg, mode: str, features, backbone_ckpt):
    if features is not None:
        return build_temporal(cfg, mode, feat_dim=features.shape[-1])
    backbone = Backbone(cfg.backbone.name, cfg.backbone.pretrained, backbone_ckpt)
    backbone.set_trainable_blocks(cfg.backbone.trainable_blocks)
    return SequenceModel(backbone, build_temporal(cfg, mode, feat_dim=backbone.feat_dim))


def _optimizer(cfg, model):
    t = cfg.train
    if isinstance(model, SequenceModel):
        groups = [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": t.lr_backbone},
            {"params": model.temporal.parameters(), "lr": t.lr_head},
        ]
        return torch.optim.Adam(groups)
    return torch.optim.Adam(model.parameters(), lr=t.lr_head)


def _class_weights(y: np.ndarray, n_classes: int, device) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32, device=device)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.sum() == 0:
        return pred.sum() * 0.0
    return (torch.abs(pred - target) * mask).sum() / mask.sum()


@torch.no_grad()
def predict(model, loader, device, amp: bool) -> dict[str, np.ndarray]:
    model.eval()
    out = {"probs": [], "days_pred": []}
    for b in loader:
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits, days = model(b["x"].to(device), b["x0"].to(device))
        out["probs"].append(torch.softmax(logits.float(), 1).cpu().numpy())
        out["days_pred"].append(days.float().cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros((0,)) for k, v in out.items()}


def _prediction_frame(windows: pd.DataFrame, pred: dict, mode: str, seed: int, split_name: str) -> pd.DataFrame:
    df = windows[["tomate_id", "k", "y", "days", "censored"]].reset_index(drop=True).copy()
    df = df.rename(columns={"y": "y_true", "days": "days_true"})
    probs = pred["probs"]
    for c in range(probs.shape[1]):
        df[f"p{c}"] = probs[:, c]
    df["y_pred"] = probs.argmax(1)
    df["days_pred"] = np.maximum(pred["days_pred"], 0.0)
    df.insert(0, "split", split_name)
    df.insert(0, "seed", seed)
    df.insert(0, "model", mode)
    return df


def train_one(cfg, mode: str, seed: int, windows: dict[str, pd.DataFrame], captures, features, backbone_ckpt):
    """Entrena una configuración (M0 o M1) con una semilla. Devuelve (modelo, historial)."""
    set_seed(seed)
    device = get_device()
    t = cfg.train
    amp = t.amp
    model = _build_model(cfg, mode, features, backbone_ckpt).to(device)
    opt = _optimizer(cfg, model)
    n_classes = len(cfg.data.classes)
    weights = _class_weights(windows["train"]["y"].values, n_classes, device) if t.class_weighted_ce else None
    ce = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    train_loader = _loaders(cfg, windows["train"], captures, features, shuffle=True, augment=True)
    val_loader = _loaders(cfg, windows["val"], captures, features, shuffle=False, augment=False)

    best_f1, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(1, t.max_epochs + 1):
        model.train()
        tot = n = 0
        for b in train_loader:
            x, x0, y = b["x"].to(device), b["x0"].to(device), b["y"].to(device)
            d, dm = b["days"].to(device), b["days_mask"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                logits, d_hat = model(x, x0)
            loss = ce(logits.float(), y) + t.lambda_reg * masked_l1(d_hat.float(), d, dm)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        pv = predict(model, val_loader, device, amp)
        f1 = f1_score(windows["val"]["y"].values, pv["probs"].argmax(1), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_f1_macro": float(f1)})
        if f1 > best_f1:
            best_f1, best_state, wait = f1, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= t.patience:
                break
    model.load_state_dict(best_state)
    LOG.info("%s semilla %d: mejor F1-macro de validación %.4f (época %d)", mode, seed, best_f1,
             max(history, key=lambda h: h["val_f1_macro"])["epoch"])
    return model, history


def train_all(
    cfg,
    captures: pd.DataFrame,
    windows: dict[str, pd.DataFrame],
    fefo_windows: pd.DataFrame | None,
    features: torch.Tensor | None,
    backbone_ckpt=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entrena todos los modelos × semillas. Guarda pesos, historiales y predicciones."""
    out_dir = run_dir(cfg)
    device = get_device()
    preds, fefo_preds = [], []
    for mode in cfg.train.models:
        for seed in cfg.train.seeds:
            model, history = train_one(cfg, mode, seed, windows, captures, features, backbone_ckpt)
            (out_dir / "models").mkdir(exist_ok=True)
            torch.save(model.state_dict(), out_dir / "models" / f"{mode}_seed{seed}.pt")
            write_json(history, out_dir / "models" / f"{mode}_seed{seed}_history.json")
            for split_name in ("val", "test"):
                loader = _loaders(cfg, windows[split_name], captures, features, False, False)
                preds.append(_prediction_frame(windows[split_name], predict(model, loader, device, cfg.train.amp), mode, seed, split_name))
            if fefo_windows is not None and len(fefo_windows):
                loader = _loaders(cfg, fefo_windows, captures, features, False, False)
                fefo_preds.append(_prediction_frame(fefo_windows, predict(model, loader, device, cfg.train.amp), mode, seed, "test"))
    pred_df = pd.concat(preds, ignore_index=True)
    fefo_df = pd.concat(fefo_preds, ignore_index=True) if fefo_preds else pd.DataFrame()
    (out_dir / "predictions").mkdir(exist_ok=True)
    pred_df.to_csv(out_dir / "predictions" / "predictions.csv", index=False)
    if len(fefo_df):
        fefo_df.to_csv(out_dir / "predictions" / "predictions_fefo.csv", index=False)
    return pred_df, fefo_df

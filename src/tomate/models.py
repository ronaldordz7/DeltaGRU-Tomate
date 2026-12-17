"""Arquitecturas del estudio (sección 6.1, Tabla 9).

    imágenes A,B en t−48, t−24, t (+ ingreso)
        │  EfficientNet-B0 con pesos compartidos entre vistas e instantes   -> F (1280)
        ▼
    ViewFusion: concat(F_A, F_B) (2560) -> Linear -> z_t (d = 128)          ecuación (1)
        ▼
    M0: x_t = z_t                                 (128)
    M1: x_t = [z_t ; Δz_t ; Δz_t⁽⁰⁾]               (384)                     ecuaciones (2)-(4)
        ▼
    GRU 1 capa, 64 unidades                                                 ecuación (5)
        ├── Dropout(0,3) + Linear(64→3) -> softmax  (categoría en t+24)     ecuación (6)
        └── Linear(64→1)                            (días restantes)        ecuación (12)

La ÚNICA diferencia entre M0 y M1 es el contenido del vector de entrada de la GRU.
"""

from __future__ import annotations

from pathlib import Path

import timm
import torch
from torch import nn

from .utils import LOG

MODES = ("M0", "M1")


class Backbone(nn.Module):
    """EfficientNet-B0 (timm) sin clasificador: imagen 224×224 -> vector de 1280."""

    def __init__(self, name: str = "efficientnet_b0", pretrained: bool = True, checkpoint: str | Path | None = None):
        super().__init__()
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=0)
        self.feat_dim = self.net.num_features
        if checkpoint and Path(checkpoint).exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            missing, unexpected = self.net.load_state_dict(state, strict=False)
            LOG.info("Backbone cargado desde %s (faltan %d, sobran %d claves)", checkpoint, len(missing), len(unexpected))
        elif checkpoint:
            LOG.info("No existe %s: se usan los pesos de ImageNet", checkpoint)

    def set_trainable_blocks(self, n_blocks: int | None) -> None:
        """Congela todo salvo los últimos `n_blocks` bloques (+ conv_head y bn2). None = todo entrenable."""
        if n_blocks is None:
            for p in self.net.parameters():
                p.requires_grad = True
            return
        for p in self.net.parameters():
            p.requires_grad = False
        trainable = list(self.net.blocks[-n_blocks:]) if n_blocks > 0 else []
        trainable += [getattr(self.net, "conv_head", None), getattr(self.net, "bn2", None)]
        for module in trainable:
            if module is not None:
                for p in module.parameters():
                    p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ViewFusion(nn.Module):
    """Ecuación (1): z_t = Fusión(F_A,t, F_B,t) = Linear(concat(F_A, F_B))."""

    def __init__(self, feat_dim: int = 1280, d: int = 128):
        super().__init__()
        self.proj = nn.Linear(2 * feat_dim, d)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        # f: [..., 2, feat_dim]  ->  [..., d]
        return self.proj(f.flatten(-2))


def change_features(z: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
    """Ecuaciones (2)-(4).  z: [B, T, d], z0: [B, d]  ->  x: [B, T, 3d]
    Δz_t = z_t − z_(t−1) (0 en la primera captura de la secuencia);  Δz_t⁽⁰⁾ = z_t − z_0."""
    dz = torch.zeros_like(z)
    dz[:, 1:] = z[:, 1:] - z[:, :-1]
    dz0 = z - z0.unsqueeze(1)
    return torch.cat([z, dz, dz0], dim=-1)


class TemporalModel(nn.Module):
    """Parte temporal (fusión + cambio + GRU + 2 salidas) sobre características ya extraídas."""

    def __init__(
        self,
        mode: str = "M1",
        feat_dim: int = 1280,
        fusion_dim: int = 128,
        gru_hidden: int = 64,
        gru_layers: int = 1,
        dropout: float = 0.3,
        n_classes: int = 3,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode debe ser uno de {MODES}")
        self.mode = mode
        self.fusion = ViewFusion(feat_dim, fusion_dim)
        in_dim = fusion_dim * (3 if mode == "M1" else 1)
        self.gru = nn.GRU(in_dim, gru_hidden, num_layers=gru_layers, batch_first=True)
        self.cls_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(gru_hidden, n_classes))
        self.reg_head = nn.Linear(gru_hidden, 1)

    @property
    def gru_input_dim(self) -> int:
        return self.gru.input_size

    def forward(self, feats: torch.Tensor, feats0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """feats: [B, T, 2, F] (vistas A, B en t−48, t−24, t);  feats0: [B, 2, F] (ingreso).
        Devuelve (logits [B, C], días [B])."""
        z = self.fusion(feats)
        if self.mode == "M1":
            x = change_features(z, self.fusion(feats0))
        else:
            x = z
        _, h = self.gru(x)
        h_t = h[-1]
        return self.cls_head(h_t), self.reg_head(h_t).squeeze(-1)


class SequenceModel(nn.Module):
    """Modelo completo de extremo a extremo (imágenes -> predicción), para el ajuste conjunto."""

    def __init__(self, backbone: Backbone, temporal: TemporalModel):
        super().__init__()
        self.backbone = backbone
        self.temporal = temporal

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B, ..., 3, H, W] -> [B, ..., F]
        lead = images.shape[:-3]
        f = self.backbone(images.reshape(-1, *images.shape[-3:]))
        return f.reshape(*lead, -1)

    def forward(self, images: torch.Tensor, images0: torch.Tensor):
        """images: [B, T, 2, 3, H, W];  images0: [B, 2, 3, H, W]."""
        return self.temporal(self.encode(images), self.encode(images0))


def build_temporal(cfg, mode: str, feat_dim: int | None = None) -> TemporalModel:
    t = cfg.temporal
    return TemporalModel(
        mode=mode,
        feat_dim=feat_dim or cfg.backbone.feat_dim,
        fusion_dim=t.fusion_dim,
        gru_hidden=t.gru_hidden,
        gru_layers=t.gru_layers,
        dropout=t.dropout,
        n_classes=len(cfg.data.classes),
    )

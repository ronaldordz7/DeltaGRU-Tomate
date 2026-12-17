"""Lectura automática del número escrito al pie del tomate (clasificador de cifras propio).

    1. ink.number_digits: detecta el número junto al tomate y separa sus cifras (28×28, estilo MNIST).
    2. DigitNet: CNN pequeña preentrenada con MNIST (dígitos manuscritos, público) y ajustada con
       las cifras del propio lote (el número verificado de cada foto organizada en data/raw/).
    3. read_number: número = cifras leídas; confianza = producto de las probabilidades.

Se evalúa con validación cruzada por tomate (ninguna foto de un tomate de prueba se usa al
entrenar): `tomate digits --evaluar`. El modelo final se guarda en weights/digitos.pt.
La lectura es una PROPUESTA para el inventario: las de baja confianza se revisan a mano.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .ink import number_digits
from .utils import LOG, get_device, set_seed


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.1),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def load_mnist(root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    from torchvision.datasets import MNIST

    ds = MNIST(str(root), train=True, download=True)
    return ds.data.numpy().astype(np.float32) / 255.0, ds.targets.numpy()


def _augment(x: torch.Tensor) -> torch.Tensor:
    """Rotación ±15°, escala 0,85-1,15, cizalla y desplazamiento leves (en GPU, por lote)."""
    n = x.shape[0]
    ang = (torch.rand(n, device=x.device) - 0.5) * np.radians(30)
    sc = 0.85 + 0.3 * torch.rand(n, device=x.device)
    sh = (torch.rand(n, device=x.device) - 0.5) * 0.3
    tx, ty = [(torch.rand(n, device=x.device) - 0.5) * 0.15 for _ in range(2)]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin + sh, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
    return nn.functional.grid_sample(x, grid, align_corners=False)


def train_digit_model(own_x: np.ndarray | None, own_y: np.ndarray | None, mnist: tuple[np.ndarray, np.ndarray],
                      epochs: int = 4, own_weight: int = 20, seed: int = 0) -> DigitNet:
    """MNIST + cifras propias (repetidas `own_weight` veces para que pesen frente a 60 000 de MNIST)."""
    set_seed(seed)
    device = get_device()
    xs, ys = [mnist[0]], [mnist[1]]
    if own_x is not None and len(own_x):
        xs += [own_x] * own_weight
        ys += [own_y] * own_weight
    x = torch.from_numpy(np.concatenate(xs)).float().unsqueeze(1)
    y = torch.from_numpy(np.concatenate(ys)).long()
    model = DigitNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * len(loader))
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = nn.functional.cross_entropy(model(_augment(xb)), yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict_digits(model: DigitNet, digits: list[np.ndarray]) -> tuple[list[int], list[float]]:
    if not digits:
        return [], []
    dev = next(model.parameters()).device
    p = torch.softmax(model(torch.from_numpy(np.stack(digits)).float().unsqueeze(1).to(dev)), 1).cpu().numpy()
    return p.argmax(1).tolist(), p.max(1).tolist()


def read_number(model: DigitNet, img: Image.Image, tomato_mask: np.ndarray | None = None, max_number: int = 999) -> dict:
    digits, box = number_digits(img, tomato_mask)
    d, conf = predict_digits(model, digits)
    if not d:
        return {"numero": None, "confianza": 0.0, "cifras": 0, "caja": None if box is None else [box.x0, box.y0, box.x1, box.y1]}
    n = int("".join(map(str, d)))
    ok = 0 < n <= max_number
    return {"numero": n if ok else None, "confianza": float(np.prod(conf)) if ok else 0.0, "cifras": len(d),
            "caja": [box.x0, box.y0, box.x1, box.y1]}


# ---------------------------------------------------------------------------------- datos propios
def _load(path: Path, max_side: int = 1100) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        return im


def collect_own_digits(raw_dir: str | Path, segmenter) -> pd.DataFrame:
    """Cifras de las fotos organizadas (data/raw/Txxx/...): el número verdadero es el del tomate.

    Una foto aporta cifras solo si se separaron tantas como tiene su número (si no, la
    correspondencia cifra-etiqueta es dudosa). Devuelve una fila por foto con sus cifras."""
    rows = []
    for p in sorted(Path(raw_dir).rglob("*.jpg")):
        truth = int(p.parent.name.lstrip("T"))
        im = _load(p)
        digits, box = number_digits(im, segmenter.mask(im))
        rows.append({"archivo": str(p), "tomate_id": p.parent.name, "verdad": truth, "vista": p.stem.split("_")[1],
                     "digits": digits, "usable": len(digits) == len(str(truth))})
    return pd.DataFrame(rows)


def _stack(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for r in df[df["usable"]].itertuples():
        for dgt, ch in zip(r.digits, str(r.verdad)):
            xs.append(dgt)
            ys.append(int(ch))
    return (np.stack(xs).astype(np.float32), np.array(ys)) if xs else (np.zeros((0, 28, 28), np.float32), np.zeros(0, int))


def _read_all(model: DigitNet, df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in df.itertuples():
        d, conf = predict_digits(model, r.digits)
        n = int("".join(map(str, d))) if d else None
        out.append({"archivo": r.archivo, "tomate_id": r.tomate_id, "vista": r.vista, "verdad": r.verdad,
                    "numero": n, "confianza": float(np.prod(conf)) if d else 0.0})
    return pd.DataFrame(out)


def cross_validate(df: pd.DataFrame, mnist, folds: int = 5, seed: int = 0, epochs: int = 4,
                   own_weight: int = 20) -> pd.DataFrame:
    """Lectura de cada foto con un modelo que no vio ninguna foto de ese tomate."""
    tomatoes = np.array(sorted(df["tomate_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(tomatoes)
    preds = []
    for f in range(folds):
        test = set(tomatoes[f::folds])
        tr = df[~df["tomate_id"].isin(test)]
        x, y = _stack(tr)
        model = train_digit_model(x, y, mnist, epochs=epochs, own_weight=own_weight, seed=seed + f)
        preds.append(_read_all(model, df[df["tomate_id"].isin(test)]).assign(pliegue=f))
        LOG.info("Pliegue %d/%d: %d cifras propias de entrenamiento", f + 1, folds, len(y))
    return pd.concat(preds, ignore_index=True)


def summarize(pred: pd.DataFrame, thresholds=(0.0, 0.5, 0.8, 0.9, 0.95)) -> dict:
    pred = pred.assign(ok=pred["numero"] == pred["verdad"])
    out = {}
    for v in ("A", "B"):
        s = pred[pred["vista"] == v]
        out[v] = {"fotos": int(len(s)), "con_lectura": float(s["numero"].notna().mean()), "acierto": float(s["ok"].mean()),
                  "por_umbral": {str(t): {"cobertura": float((s["confianza"] >= t).mean()),
                                          "acierto": float(s.loc[s["confianza"] >= t, "ok"].mean()) if (s["confianza"] >= t).any() else None}
                                 for t in thresholds}}
    return out


# ------------------------------------------------------------------------------ uso en el pipeline
def train_and_save(cfg, evaluate: bool = True, epochs: int = 8, own_weight: int = 150) -> dict:
    """Entrena con MNIST + las cifras de data/raw y guarda weights/digitos.pt (y su evaluación)."""
    from .segment import SaturationSegmenter
    from .utils import write_json

    dc = dict(cfg.get("digits", {}) or {})
    weights = Path(dc.get("weights", "weights/digitos.pt"))
    mnist = load_mnist(dc.get("mnist_dir", "data/public/mnist"))
    df = collect_own_digits(cfg.paths.raw_dir, SaturationSegmenter())
    info = {"fotos": int(len(df)), "fotos_con_cifras_separadas": int(df["usable"].sum()), "epocas": epochs, "peso_propias": own_weight}
    if evaluate:
        info["validacion_cruzada_por_tomate"] = summarize(cross_validate(df, mnist, epochs=epochs, own_weight=own_weight))
    x, y = _stack(df)
    model = train_digit_model(x, y, mnist, epochs=epochs, own_weight=own_weight, seed=cfg.seed)
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights)
    write_json(info, weights.with_suffix(".json"))
    LOG.info("Lector de números guardado en %s (%d cifras propias)", weights, len(y))
    return info


def load_model(path: str | Path) -> DigitNet:
    model = DigitNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(get_device()).eval()


def sequence_check(rows: list[dict], max_jump: int = 3) -> list[dict]:
    """Las fotos llegan en orden de tomate: dentro de un día, las lecturas aceptadas deben ir en
    orden no decreciente. Se conserva la subsecuencia no decreciente más larga (con saltos de a lo
    sumo  entre lecturas consecutivas) y el resto pasa a «?»: suele ser el número de un
    tomate vecino que se ve al fondo."""
    by_day: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r["numero"].isdigit():
            by_day.setdefault(r["dia"], []).append(i)
    for idx in by_day.values():
        vals = [int(rows[i]["numero"]) for i in idx]
        best, prev = [1] * len(vals), [-1] * len(vals)
        for j in range(len(vals)):
            for k in range(j):
                if vals[k] <= vals[j] <= vals[k] + max_jump and best[k] + 1 > best[j]:
                    best[j], prev[j] = best[k] + 1, k
        keep, j = set(), int(np.argmax(best)) if vals else -1
        while j >= 0:
            keep.add(j)
            j = prev[j]
        for j, i in enumerate(idx):
            if j not in keep:
                rows[i]["numero"], rows[i]["revisar"] = "?", "sí"
    return rows


def propose_readings(cfg, inventory: str | Path | None = None, threshold: float | None = None) -> Path:
    """Propuesta de lecturas.csv para un lote nuevo (orden, dia, archivo, numero, confianza, revisar).

    numero vacío  = no se detectó tinta (suele ser la vista B, con el número detrás del tomate);
    numero «?»    = hay tinta pero la lectura es dudosa (confianza < umbral): revisar a mano.
    Revisada, se usa para completar el tomate_id del inventario."""
    from .organize import read_table_any
    from .segment import SaturationSegmenter

    dc = dict(cfg.get("digits", {}) or {})
    threshold = float(dc.get("umbral", 0.8)) if threshold is None else threshold
    weights = Path(dc.get("weights", "weights/digitos.pt"))
    if not weights.exists():
        raise FileNotFoundError(f"No existe {weights}: ejecuta primero `tomate leer-numeros --entrenar`.")
    work = Path(cfg.ingest.work_dir)
    inv = read_table_any(inventory or work / "inventario.csv")
    model, seg = load_model(weights), SaturationSegmenter()
    rows = []
    for r in inv.itertuples():
        im = _load(Path(r.archivo_origen))
        res = read_number(model, im, seg.mask(im), int(dc.get("max_numero", 999)))
        if res["caja"] is None:
            num, check = "", "no"
        elif res["numero"] is not None and res["confianza"] >= threshold:
            num, check = str(res["numero"]), "no"
        else:
            num, check = "?", "sí"
        rows.append({"orden": r.orden, "dia": r.dia, "archivo": Path(r.archivo_origen).name, "numero": num,
                     "lectura": "" if res["numero"] is None else res["numero"], "confianza": round(res["confianza"], 3),
                     "revisar": check})
    rows = sequence_check(rows, int(dc.get("salto_max", 3)))
    out = work / "lecturas_propuestas.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    n_check = sum(r["revisar"] == "sí" for r in rows)
    LOG.info("Lecturas propuestas: %s (%d fotos; %d para revisar a mano)", out, len(rows), n_check)
    return out

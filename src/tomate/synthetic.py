"""Dataset SINTÉTICO con el mismo formato que el real, para probar el pipeline sin las fotos.

Cada tomate tiene un nivel de deterioro s que crece a un ritmo propio (r por día):
    s_k = s_0 + r · k        categoría: s < 0,45 óptima | s < 0,75 uso prioritario | si no, no apta
Como el ritmo r varía entre tomates, dos tomates que hoy se ven iguales pueden estar en
categorías distintas mañana: justo el caso en que los cambios visuales (Δz) deberían ayudar a M1.

Los resultados con estos datos NO son resultados de la tesis: solo verifican que el código funciona.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

FRESH = np.array([205, 35, 28], dtype=float)
ROTTEN = np.array([105, 62, 32], dtype=float)
THRESHOLDS = (0.45, 0.75)
CLASSES = ["optima", "uso_prioritario", "no_apta"]


def _label(s: float) -> int:
    return int(s >= THRESHOLDS[0]) + int(s >= THRESHOLDS[1])


def _draw_tomato(s: float, spots: np.ndarray, rng: np.random.Generator, size: int, hue_shift: float) -> Image.Image:
    bg = np.clip(225 + rng.integers(-6, 6, (size, size, 1)), 0, 255).repeat(3, axis=2).astype(np.uint8)
    img = Image.fromarray(bg)
    d = ImageDraw.Draw(img)
    c = size / 2 + rng.normal(0, 6, 2)
    rx, ry = size * 0.33 * (1 - 0.06 * s), size * 0.30 * (1 - 0.08 * s)  # pierde turgencia
    color = (1 - s) * FRESH + s * ROTTEN
    color = np.clip(color + np.array([hue_shift, 0, 0]), 0, 255)
    d.ellipse([c[0] - rx, c[1] - ry, c[0] + rx, c[1] + ry], fill=tuple(int(v) for v in color))
    # Brillo (se pierde con la senescencia)
    gloss = int(255 * max(0.0, 0.6 - s))
    if gloss > 20:
        g = (int(min(255, color[0] + gloss * 0.5)), int(min(255, color[1] + gloss * 0.6)), int(min(255, color[2] + gloss * 0.6)))
        d.ellipse([c[0] - rx * 0.45, c[1] - ry * 0.65, c[0] - rx * 0.1, c[1] - ry * 0.35], fill=g)
    # Pedúnculo
    d.ellipse([c[0] - 8, c[1] - ry - 4, c[0] + 8, c[1] - ry + 10], fill=(60, 110, 40))
    # Manchas: aparecen cuando s supera su umbral y crecen con s (persisten entre días)
    for ux, uy, thr, rad in spots:
        if s > thr:
            r = rad * (1 + 3 * (s - thr))
            x, y = c[0] + ux * rx * 0.8, c[1] + uy * ry * 0.8
            d.ellipse([x - r, y - r, x + r, y + r], fill=(70, 45, 25))
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    return img


def generate(
    out_dir: str | Path,
    n_tomatoes: int = 60,
    max_days: int = 10,
    used_fraction: float = 0.3,
    size: int = 256,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    raw = out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp("2026-08-01 09:00")
    images, tomatoes = [], []
    for i in range(n_tomatoes):
        tid = f"T{i + 1:03d}"
        s0 = rng.uniform(0.0, 0.25)
        r = rng.uniform(0.07, 0.22)
        entry = start + pd.Timedelta(days=int(rng.integers(0, 12)))
        spots = {v: np.column_stack([rng.uniform(-1, 1, 12), rng.uniform(-1, 1, 12),
                                     np.sort(rng.uniform(0.35, 1.0, 12)), rng.uniform(2, 5, 12)]) for v in "AB"}
        hue = {"A": 0.0, "B": rng.normal(0, 5)}
        s_path = [s0 + r * k + rng.normal(0, 0.015) for k in range(max_days)]
        labels = [_label(s) for s in s_path]
        k_unfit = next((k for k, lab in enumerate(labels) if lab == 2), max_days - 1)
        used = rng.random() < used_fraction and k_unfit >= 4
        k_last = int(rng.integers(3, k_unfit)) if used else k_unfit
        for k in range(k_last + 1):
            ts = entry + pd.Timedelta(hours=24 * k + rng.uniform(-1.0, 1.0))
            lab = labels[k]
            lab2 = lab if rng.random() > 0.08 else int(np.clip(lab + rng.choice([-1, 1]), 0, 2))
            for view in "AB":
                name = f"{tid}/{tid}_{view}_{ts:%Y%m%d-%H%M}.jpg"
                (raw / tid).mkdir(exist_ok=True)
                _draw_tomato(min(s_path[k], 1.0), spots[view], rng, size, hue[view]).save(raw / name, quality=92)
                images.append({
                    "tomate_id": tid, "fecha_hora": ts.strftime("%Y-%m-%d %H:%M"), "vista": view, "archivo": name,
                    "etiqueta_ev1": CLASSES[lab], "etiqueta_ev2": CLASSES[lab2], "etiqueta": CLASSES[lab],
                })
        last_ts = entry + pd.Timedelta(days=k_last)
        tomatoes.append({
            "tomate_id": tid, "lote": f"L{(entry - start).days // 3 + 1:02d}", "variedad": "sintetica",
            "fecha_ingreso": entry.strftime("%Y-%m-%d %H:%M"),
            "fecha_uso": last_ts.strftime("%Y-%m-%d") if used else "",
            "fecha_descarte": "" if used else last_ts.strftime("%Y-%m-%d"),
        })
    pd.DataFrame(images).to_csv(out_dir / "manifest.csv", index=False)
    pd.DataFrame(tomatoes).to_csv(out_dir / "tomatoes.csv", index=False)
    return {"tomates": n_tomatoes, "imagenes": len(images), "carpeta": str(out_dir)}


# ---------------------------------------------------------------------------------------------
# Datos de prueba para la validación y el EDA (spec 001)
# ---------------------------------------------------------------------------------------------
def inject_errors(out_dir: str | Path, n_tomatoes: int = 20, seed: int = 0) -> list[dict]:
    """Genera un dataset sintético en `out_dir` y siembra los 6 errores de research R10.

    Cada error va en un tomate distinto (de los que tienen ≥ 5 capturas). Devuelve la lista de lo
    que la validación debe encontrar: código, severidad y tomate (data-model.md).
    """
    out_dir = Path(out_dir)
    generate(out_dir, n_tomatoes=n_tomatoes, seed=seed)
    m = pd.read_csv(out_dir / "manifest.csv", dtype=str, keep_default_na=False)
    m["_k"] = m.groupby("tomate_id")["fecha_hora"].rank(method="dense").astype(int) - 1
    n_caps = m.groupby("tomate_id")["_k"].max().sort_values(ascending=False, kind="stable")
    ids = list(n_caps[n_caps >= 4].index)
    if len(ids) < 6:
        raise ValueError("El dataset sintético no tiene 6 tomates con ≥ 5 capturas; aumenta n_tomatoes.")
    t = dict(zip(["vista", "horario", "etiqueta", "dia", "ingreso", "archivo"], ids[:6]))

    def rows(tid, k, view=None):
        sel = (m["tomate_id"] == tid) & (m["_k"] == k)
        return sel & (m["vista"] == view) if view else sel

    m = m[~rows(t["vista"], 2, "B")]                                          # 1. falta la vista B
    late = rows(t["horario"], 3, "A")                                         # 2. foto a +5 h
    m.loc[late, "fecha_hora"] = (pd.to_datetime(m.loc[late, "fecha_hora"]) + pd.Timedelta(hours=5)).dt.strftime("%Y-%m-%d %H:%M")
    m.loc[rows(t["etiqueta"], 1, "A"), "etiqueta"] = "madura"                 # 3. etiqueta inválida
    m = m[~rows(t["dia"], 2)]                                                 # 4. día saltado
    m = m[~rows(t["ingreso"], 0)]                                             # 5. sin captura de ingreso
    m.loc[rows(t["archivo"], 1, "B"), "archivo"] = f"{t['archivo']}/no_existe.jpg"  # 6. archivo inexistente
    m.drop(columns="_k").to_csv(out_dir / "manifest.csv", index=False)

    return [
        {"codigo": "VISTA_FALTANTE", "severidad": "advertencia", "tomate_id": t["vista"]},
        {"codigo": "FUERA_DE_HORARIO", "severidad": "advertencia", "tomate_id": t["horario"]},
        {"codigo": "ETIQUETA_INVALIDA", "severidad": "error", "tomate_id": t["etiqueta"]},
        {"codigo": "CAPTURAS_FALTANTES", "severidad": "advertencia", "tomate_id": t["dia"]},
        {"codigo": "INGRESO_SIN_CAPTURA", "severidad": "error", "tomate_id": t["ingreso"]},
        {"codigo": "ARCHIVO_INEXISTENTE", "severidad": "error", "tomate_id": t["archivo"]},
    ]


def generate_photo_batch(out_dir: str | Path, n_tomatoes: int = 3, n_days: int = 5,
                         seed: int = 0) -> Path:
    """Lote SINTÉTICO de fotos sin organizar más su inventario.csv (tomate_id, vista, fecha_hora,
    archivo_origen), listo para `tomate organize`. Devuelve la ruta del inventario."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp("2026-12-01 09:00")
    rows, n = [], 0
    for i in range(1, n_tomatoes + 1):
        spots = np.column_stack([rng.uniform(-1, 1, 8), rng.uniform(-1, 1, 8), np.sort(rng.uniform(0.35, 1.0, 8)),
                                 rng.uniform(2, 5, 8)])
        rate = rng.uniform(0.08, 0.2)
        for d in range(n_days):
            t = start + pd.Timedelta(days=d, minutes=3 * i)
            for view in "AB":
                n += 1
                name = out_dir / f"foto_{n:04d}.jpg"
                _draw_tomato(min(0.05 + rate * d, 1.0), spots, rng, 320, 0.0 if view == "A" else 4.0).save(name, quality=90)
                rows.append({"tomate_id": f"T{i:03d}", "vista": view, "fecha_hora": f"{t:%Y-%m-%d %H:%M}",
                             "archivo_origen": name.as_posix()})
    inv = out_dir / "inventario.csv"
    pd.DataFrame(rows).to_csv(inv, index=False)
    return inv


def generate_public(
    out_dir: str | Path,
    name: str = "sintetico_publico",
    n_per_class: int = 20,
    n_duplicates: int = 2,
    with_source: bool = True,
    seed: int = 0,
) -> dict:
    """Dataset público SINTÉTICO en formato carpeta/clase: <name>/train/{fresh,rotten}/*.jpg.

    Siembra `n_duplicates` copias exactas de imágenes de `fresh` (en val/) para probar la detección
    de duplicados (FR-024) y escribe `source.json` si `with_source` (contracts/input-data.md).
    """
    rng = np.random.default_rng(seed)
    root = Path(out_dir) / name
    spots = np.column_stack([rng.uniform(-1, 1, 12), rng.uniform(-1, 1, 12),
                             np.sort(rng.uniform(0.35, 1.0, 12)), rng.uniform(2, 5, 12)])
    files = {}
    for cls, (lo, hi) in {"fresh": (0.0, 0.35), "rotten": (0.8, 1.0)}.items():
        folder = root / "train" / cls
        folder.mkdir(parents=True, exist_ok=True)
        files[cls] = []
        for i in range(n_per_class):
            size = int(rng.choice([224, 256, 320]))
            img = _draw_tomato(float(rng.uniform(lo, hi)), spots, rng, size, float(rng.normal(0, 5)))
            path = folder / f"{cls}_{i:03d}.jpg"
            img.save(path, quality=92)
            files[cls].append(path)
    dup_dir = root / "val" / "fresh"
    dup_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_duplicates):
        (dup_dir / f"copia_{i:03d}.jpg").write_bytes(files["fresh"][i].read_bytes())
    if with_source:
        source = {
            "nombre": name,
            "url": "https://example.org/dataset-sintetico",
            "licencia": "CC0 1.0 (sintético)",
            "cita": "Datos sintéticos generados por tomate.synthetic (solo para pruebas).",
            "fecha_descarga": "2026-12-16",
        }
        (root / "source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"carpeta": str(root), "clases": {c: len(v) for c, v in files.items()}, "duplicados": n_duplicates}

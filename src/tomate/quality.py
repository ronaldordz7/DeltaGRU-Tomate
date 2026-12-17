"""Clasificador de la calidad ACTUAL de un tomate a partir de sus fotos (componente del producto).

    tomate calidad --evaluar           validación cruzada por tomate → outputs/calidad/REPORTE.md
    tomate calidad --entrenar          modelo final con todas las capturas → weights/calidad.joblib
    tomate calidad --predecir CARPETA  clasifica fotos nuevas → <CARPETA>/calidad_predicciones.csv

Modelo: extractor DINOv2 (ViT-B/14, preentrenado de forma autosupervisada, congelado) sobre el
recorte del tomate a 448 px, promedio de las vistas A y B con volteo horizontal, y regresión
logística con clases balanceadas. Se comparó en el piloto con EfficientNet-B0, CLIP, ConvNeXt,
ajuste fino multitarea con el dataset público y mayor resolución: todos quedan en F1 ≈ 0,73-0,74
(docs/08_clasificador_calidad.md); este es el mejor y el más simple.

Abstención: si la probabilidad no es clara (entre 1 − umbral y umbral), la salida es «revisar»
en vez de adivinar. El reporte da el acierto según la cobertura para elegir el umbral.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .utils import LOG, write_json

REVIEW = "revisar"


def _qcfg(cfg) -> dict:
    q = dict(cfg.get("calidad", {}) or {})
    return {"backbone": q.get("backbone", "vit_base_patch14_dinov2.lvd142m"), "size": int(q.get("size", 448)),
            "crops_dir": q.get("crops_dir", "data/crops448"), "C": float(q.get("C", 0.003)),
            "umbral": float(q.get("umbral", 0.7)), "weights": q.get("weights", "weights/calidad.joblib"),
            "out_dir": q.get("out_dir", "outputs/calidad"), "folds": int(q.get("folds", 5)), "reps": int(q.get("reps", 5))}


# ------------------------------------------------------------------------- partes sin red neuronal
def make_classifier(C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))


def decide(prob: np.ndarray, classes: list[str], threshold: float) -> list[str]:
    """prob = P(clase 1). Clase 1 si prob ≥ umbral, clase 0 si prob ≤ 1 − umbral; si no, «revisar»."""
    out = []
    for p in np.asarray(prob, float):
        out.append(classes[1] if p >= threshold else classes[0] if p <= 1 - threshold else REVIEW)
    return out


def cv_probabilities(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float, folds: int = 5, reps: int = 5) -> np.ndarray:
    """Probabilidad fuera de pliegue (ningún tomate de prueba se usa al entrenar), media de `reps` particiones."""
    from sklearn.model_selection import StratifiedGroupKFold

    prob = np.zeros((reps, len(y)))
    for r in range(reps):
        for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=r).split(X, y, groups):
            prob[r, te] = make_classifier(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return prob


def selective_curve(y: np.ndarray, prob: np.ndarray, thresholds=np.round(np.arange(0.5, 0.96, 0.05), 2)) -> pd.DataFrame:
    """Cobertura y acierto si solo se decide cuando la probabilidad supera el umbral."""
    rows = []
    for t in thresholds:
        sure = (prob >= t) | (prob <= 1 - t)
        pred = (prob >= 0.5).astype(int)
        rows.append({"umbral": float(t), "cobertura": float(sure.mean()),
                     "acierto": float((pred[sure] == y[sure]).mean()) if sure.any() else float("nan"), "n": int(sure.sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- características
class FeatureExtractor:
    def __init__(self, name: str, size: int):
        import timm
        import torch

        from .utils import get_device

        self.torch, self.device = torch, get_device()
        kw = {"img_size": size} if "dinov2" in name or "vit" in name else {}
        self.model = timm.create_model(name, pretrained=True, num_classes=0, **kw).to(self.device).eval()
        dc = timm.data.resolve_data_config({"input_size": (3, size, size), "crop_pct": 1.0}, model=self.model)
        self.tf = timm.data.create_transform(**dc)

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        """Un vector por grupo de imágenes (vistas de una captura): media con volteo horizontal."""
        x = [self.tf(im.convert("RGB")) for im in images] + [self.tf(im.convert("RGB").transpose(Image.FLIP_LEFT_RIGHT)) for im in images]
        with self.torch.no_grad():
            f = self.model(self.torch.stack(x).to(self.device)).float().cpu().numpy()
        return f.mean(0)


def _captures(cfg) -> pd.DataFrame:
    from .manifest import validate_dataset

    v = validate_dataset(cfg)
    if not v.ok:
        raise ValueError(f"El dataset tiene {v.report.n_errors} errores de validación (ver `tomate validate`).")
    c = v.captures
    return c[c["label"].notna()].reset_index(drop=True)


def capture_features(cfg, caps: pd.DataFrame) -> np.ndarray:
    from .dataset import crop_path

    q = _qcfg(cfg)
    missing = [p for _, r in caps.iterrows() for v in "AB" if not crop_path(q["crops_dir"], r[f"path_{v}"]).exists()]
    if missing:
        raise FileNotFoundError(f"Faltan {len(missing)} recortes en {q['crops_dir']}: ejecuta "
                                f"`tomate segment --set segment.image_size={q['size']} paths.crops_dir={q['crops_dir']}`.")
    fx = FeatureExtractor(q["backbone"], q["size"])
    return np.stack([fx([Image.open(crop_path(q["crops_dir"], r[f"path_{v}"])) for v in "AB"]) for _, r in caps.iterrows()])


# ---------------------------------------------------------------------------------- evaluación
def _attributes(cfg, caps: pd.DataFrame) -> pd.DataFrame:
    from .labeling import capture_code

    path = Path(cfg.ingest.labeling_dir) / "madurez.csv"
    caps = caps.assign(codigo=[capture_code(t, k) for t, k in zip(caps["tomate_id"], caps["k"])])
    if path.exists():
        mad = pd.read_csv(path, dtype=str, encoding="utf-8-sig").set_index("codigo")
        caps["madurez"], caps["defecto"] = caps["codigo"].map(mad["madurez"]), caps["codigo"].map(mad["defecto"])
    return caps


def _plot_curve(curve: pd.DataFrame, threshold: float, ceiling: float | None, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, ink, muted, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ax.plot(100 * curve["cobertura"], 100 * curve["acierto"], color=blue, lw=2, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    sel = curve.iloc[(curve["umbral"] - threshold).abs().argmin()]
    ax.annotate(f"umbral {sel['umbral']:.2f}: decide en el {100 * sel['cobertura']:.0f} %,\nacierta el {100 * sel['acierto']:.0f} %",
                (100 * sel["cobertura"], 100 * sel["acierto"]), xytext=(12, 8), textcoords="offset points", color=ink, fontsize=8.5)
    full = curve.iloc[0]
    ax.annotate(f"sin abstención: {100 * full['acierto']:.0f} %", (100 * full["cobertura"], 100 * full["acierto"]),
                xytext=(-8, -16), textcoords="offset points", ha="right", color=ink, fontsize=8.5)
    if ceiling is not None:
        ax.axhline(100 * ceiling, color=muted, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(2, 100 * ceiling + 0.8, f"consistencia de la persona que etiqueta ({100 * ceiling:.1f} %)", color=muted, fontsize=8)
    ax.set_xlim(0, 104)
    ax.set_ylim(min(60, 100 * curve["acierto"].min() - 5), 100)
    ax.set_xlabel("Capturas con decisión (cobertura, %)", color=ink)
    ax.set_ylabel("Acierto en las decididas (%)", color=ink)
    ax.grid(True, color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def intra_rater_ceiling(cfg, class_map: dict | None) -> float | None:
    """Acuerdo de la persona consigo misma (repeticiones del reetiquetado) en las clases del modelo."""
    from .organize import read_table_any

    exports = sorted(Path(cfg.ingest.entrada_dir).glob("reetiquetado_*.csv"))
    if not exports:
        return None
    d = read_table_any(exports[-1])
    cmap = class_map or {}
    f, r = d[d["repeticion"] == "0"].set_index("codigo"), d[d["repeticion"] == "1"].set_index("codigo")
    pairs = [(cmap.get(f.at[c, "etiqueta"], f.at[c, "etiqueta"]), cmap.get(r.at[c, "etiqueta"], r.at[c, "etiqueta"]))
             for c in r.index if c in f.index and "excluir" not in (f.at[c, "etiqueta"], r.at[c, "etiqueta"])]
    return float(np.mean([a == b for a, b in pairs])) if pairs else None


def evaluate(cfg) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    q = _qcfg(cfg)
    out = Path(q["out_dir"])
    caps = _captures(cfg)
    classes = list(cfg.data.classes)
    y, groups = caps["label"].astype(int).values, caps["tomate_id"].values
    X = capture_features(cfg, caps)
    probs = cv_probabilities(X, y, groups, q["C"], q["folds"], q["reps"])
    per_rep = [(accuracy_score(y, (p >= 0.5).astype(int)), f1_score(y, (p >= 0.5).astype(int), average="macro")) for p in probs]
    prob = probs.mean(0)
    pred = (prob >= 0.5).astype(int)
    curve = selective_curve(y, prob)
    ceiling = intra_rater_ceiling(cfg, dict(cfg.data.get("class_map", {}) or {}))
    caps = _attributes(cfg, caps).assign(prob=prob, pred=pred, acierto=pred == y,
                                         decision=decide(prob, classes, q["umbral"]))
    by_attr = None
    if "defecto" in caps:
        by_attr = (caps.groupby(["defecto", "madurez"]).agg(n=("acierto", "size"), acierto=("acierto", "mean"))
                   .reset_index().to_dict("records"))
    sure = caps["decision"] != REVIEW
    res = {
        "capturas": int(len(y)), "tomates": int(len(set(groups))), "clases": classes,
        "distribucion": {classes[i]: int(n) for i, n in enumerate(np.bincount(y, minlength=len(classes)))},
        "modelo": {k: q[k] for k in ("backbone", "size", "C")},
        "validacion": f"{q['folds']} pliegues agrupados por tomate × {q['reps']} repeticiones",
        "exactitud": {"media": float(np.mean([a for a, _ in per_rep])), "de": float(np.std([a for a, _ in per_rep]))},
        "f1_macro": {"media": float(np.mean([f for _, f in per_rep])), "de": float(np.std([f for _, f in per_rep]))},
        "matriz_confusion": confusion_matrix(y, pred).tolist(),
        "umbral": q["umbral"],
        "con_abstencion": {"cobertura": float(sure.mean()), "acierto": float(caps.loc[sure, "acierto"].mean()) if sure.any() else None},
        "techo_intra_evaluador": ceiling,
        "curva": curve.to_dict("records"),
        "por_atributo": by_attr,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(res, out / "metricas.json")
    caps.drop(columns=["path_A", "path_B"], errors="ignore").to_csv(out / "predicciones_cv.csv", index=False)
    _plot_curve(curve, q["umbral"], ceiling, out / "cobertura_acierto.png")
    _write_report(res, out / "REPORTE.md")
    LOG.info("Calidad actual: exactitud %.3f, F1 %.3f | umbral %.2f: decide %.0f %%, acierta %.1f %% | reporte %s",
             res["exactitud"]["media"], res["f1_macro"]["media"], q["umbral"], 100 * res["con_abstencion"]["cobertura"],
             100 * (res["con_abstencion"]["acierto"] or 0), out / "REPORTE.md")
    return res


def _write_report(r: dict, path: Path) -> None:
    c0, c1 = r["clases"]
    cm = r["matriz_confusion"]
    lines = [
        "# Clasificador de la calidad actual", "",
        f"> {r['capturas']} capturas etiquetadas de {r['tomates']} tomates (vistas A y B). Validación: {r['validacion']}: "
        "ninguna foto de un tomate de prueba se usa al entrenar. Lote piloto: no son resultados finales de la tesis.", "",
        "## 1. Desempeño", "",
        "| Métrica | Valor |", "|---|---|",
        f"| Exactitud | **{r['exactitud']['media']:.3f}** ± {r['exactitud']['de']:.3f} |",
        f"| F1-macro | **{r['f1_macro']['media']:.3f}** ± {r['f1_macro']['de']:.3f} |",
        f"| Con abstención (umbral {r['umbral']:.2f}) | decide en el **{100 * r['con_abstencion']['cobertura']:.0f} %** "
        f"de las capturas y acierta el **{100 * (r['con_abstencion']['acierto'] or 0):.1f} %** |",
    ]
    if r["techo_intra_evaluador"] is not None:
        lines.append(f"| Techo: acuerdo de la persona consigo misma | {100 * r['techo_intra_evaluador']:.1f} % |")
    lines += ["", f"Distribución: {r['distribucion']}. Modelo: `{r['modelo']['backbone']}` a {r['modelo']['size']} px, "
              f"regresión logística (C = {r['modelo']['C']}).", "",
              "| real \\ predicha | " + c0 + " | " + c1 + " |", "|---|---|---|",
              f"| {c0} | {cm[0][0]} | {cm[0][1]} |", f"| {c1} | {cm[1][0]} | {cm[1][1]} |", "",
              "## 2. Acierto según cobertura", "",
              "Con abstención, las capturas dudosas salen como «revisar» y las mira una persona.", "",
              "![Cobertura y acierto](cobertura_acierto.png)", "",
              "| Umbral | Cobertura | Acierto | Capturas |", "|---|---|---|---|"]
    lines += [f"| {x['umbral']:.2f} | {100 * x['cobertura']:.0f} % | {100 * x['acierto']:.1f} % | {x['n']} |" for x in r["curva"]]
    if r["por_atributo"]:
        lines += ["", "## 3. Dónde se equivoca (según los atributos etiquetados)", "",
                  "| Defecto | Madurez | Capturas | Acierto |", "|---|---|---|---|"]
        lines += [f"| {a['defecto']} | {a['madurez']} | {a['n']} | {100 * a['acierto']:.0f} % |" for a in r["por_atributo"]]
        lines += ["", "Defecto 0 = ninguno, 1 = leve, 2 = grave; madurez 1-4 (docs/07_guia_etiquetado.md)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------ entrenar y usar
def train(cfg) -> Path:
    import joblib

    q = _qcfg(cfg)
    caps = _captures(cfg)
    X = capture_features(cfg, caps)
    clf = make_classifier(q["C"]).fit(X, caps["label"].astype(int).values)
    path = Path(q["weights"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "classes": list(cfg.data.classes), "backbone": q["backbone"], "size": q["size"],
                 "umbral": q["umbral"], "n_capturas": int(len(caps))}, path)
    LOG.info("Clasificador de calidad guardado en %s (%d capturas)", path, len(caps))
    return path


def predict_folder(cfg, folder: str | Path) -> Path:
    """Clasifica cada foto de la carpeta: recorte del tomate (segmentación de la configuración) →
    características → probabilidad → clase o «revisar»."""
    import joblib

    from .segment import build_segmenter, crop_to_mask

    q = _qcfg(cfg)
    m = joblib.load(q["weights"])
    fx = FeatureExtractor(m["backbone"], m["size"])
    seg = build_segmenter(cfg)
    rows = []
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    for p in files:
        with Image.open(p) as im:
            im = im.convert("RGB")
            crop = crop_to_mask(im, seg.mask(im), m["size"], cfg.segment.margin, cfg.segment.get("background", "gray"))
        prob = float(m["clf"].predict_proba(fx([crop])[None])[0, 1])
        rows.append({"archivo": p.name, f"p_{m['classes'][1]}": round(prob, 3), "clase": decide([prob], m["classes"], m["umbral"])[0]})
    out = Path(folder) / "calidad_predicciones.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    LOG.info("Predicciones: %s (%d fotos)", out, len(rows))
    return out

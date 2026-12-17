"""Orquestación del experimento completo (sección 5.7).

    validate -> segment -> finetune -> probe -> features -> train -> evaluate -> stats -> fefo -> report

Todo se guarda en outputs/<run_name>/ (ver docs/04_ejecucion.md).
La partición por tomate se crea UNA vez y se reutiliza (outputs/<run_name>/splits.json).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from . import evaluate, fefo, report, stats
from .config import save_config
from .manifest import Validation, load_tables, validate_dataset
from .pretrain_backbone import extract_features, finetune_backbone, linear_probe
from .segment import preview_grid, segment_dataset
from .splits import check_disjoint, fold_split, kfold_by_tomato, split_by_tomato
from .train import train_all
from .utils import LOG, read_json, run_dir, write_json
from .validation_report import write_validation_report
from .windows import add_days_remaining, build_windows

STEPS = ["validate", "segment", "finetune", "probe", "features", "train", "evaluate", "stats", "fefo", "report"]


@dataclass
class Prepared:
    captures: pd.DataFrame
    tomatoes: pd.DataFrame
    split: dict
    windows: dict
    fefo_windows: pd.DataFrame


def get_split(cfg, captures: pd.DataFrame) -> dict:
    path = run_dir(cfg) / "splits.json"
    if path.exists():
        split = read_json(path)
        LOG.info("Partición por tomate reutilizada desde %s", path)
    else:
        split = split_by_tomato(captures, dict(cfg.data.split), cfg.seed)
        write_json(split, path)
        LOG.info("Partición creada: %s", {k: len(v) for k, v in split.items()})
    check_disjoint(split)
    return split


def validate_and_report(cfg) -> Validation:
    """Valida el dataset y escribe outputs/<run>/dataset/validacion.{md,pdf,json} (spec 001, US1)."""
    v = validate_dataset(cfg)
    rep = v.report
    for f in rep.findings:
        if f.severidad == "error":
            LOG.error(f.mensaje)
    if rep.n_warnings:
        LOG.warning("%d advertencias (detalle en el reporte de validación)", rep.n_warnings)
    paths = write_validation_report(v, run_dir(cfg) / "dataset")
    LOG.info("%d errores, %d advertencias, %d muestras útiles. Reporte: %s", rep.n_errors, rep.n_warnings,
             int(v.samples["muestras_utiles"].sum()) if len(v.samples) else 0, paths[1])
    return v


def prepare(cfg) -> Prepared:
    v = validate_and_report(cfg)
    captures, tomatoes = v.captures, v.tomatoes
    out = run_dir(cfg)
    if not v.ok:
        raise ValueError(f"El dataset tiene {v.report.n_errors} errores: ver {out / 'dataset' / 'validacion.pdf'}")
    split = get_split(cfg, captures)
    captures = add_days_remaining(captures, cfg.data.censored_strategy, set(split["train"]))
    captures.to_csv(out / "dataset" / "capturas.csv", index=False)
    all_w = build_windows(captures, cfg.data.window, cfg.data.horizon, require_label=True)
    windows = {name: all_w[all_w["tomate_id"].isin(ids)].reset_index(drop=True) for name, ids in split.items()}
    fefo_w = build_windows(captures, cfg.data.window, cfg.data.horizon, require_label=False)
    fefo_w = fefo_w[fefo_w["tomate_id"].isin(split["test"])].reset_index(drop=True)
    summary = {name: {"tomates": len(split[name]), "muestras": len(w)} for name, w in windows.items()}
    write_json(summary, out / "dataset" / "muestras_por_conjunto.json")
    LOG.info("Muestras por conjunto: %s", summary)
    for name, w in windows.items():
        if w.empty:
            raise ValueError(f"El conjunto {name} no tiene muestras: se necesitan ≥4 capturas consecutivas por tomate.")
    return Prepared(captures, tomatoes, split, windows, fefo_w)


def run(cfg, steps: list[str] | None = None) -> None:
    steps = steps or STEPS
    out = run_dir(cfg)
    save_config(cfg.to_dict(), out / "config_usada.yaml")
    if "segment" in steps:
        manifest, _ = load_tables(cfg.paths.manifest, cfg.paths.tomatoes)
        files = list(dict.fromkeys(manifest["archivo"]))
        summary = segment_dataset(cfg, files)
        write_json(summary, out / "dataset" / "segmentacion.json")
        preview_grid(cfg, files[:: max(1, len(files) // 20)], out / "figures" / "segmentacion_muestras.png")

    p = prepare(cfg)
    ft_ckpt = out / "backbone" / "backbone_finetuned.pt"
    if "finetune" in steps:
        ft_ckpt = finetune_backbone(cfg, p.captures, p.split)
    if "probe" in steps:
        linear_probe(cfg, p.captures, p.split)

    feats_path = out / "features" / "features.pt"
    features = None
    if cfg.train.freeze_backbone:
        if "features" in steps or not feats_path.exists():
            features = extract_features(cfg, p.captures, ft_ckpt if Path(ft_ckpt).exists() else cfg.backbone.tomato_checkpoint)
            feats_path.parent.mkdir(exist_ok=True)
            torch.save(features, feats_path)
        else:
            features = torch.load(feats_path, weights_only=True)

    pred_path = out / "predictions" / "predictions.csv"
    fefo_path = out / "predictions" / "predictions_fefo.csv"
    if "train" in steps:
        preds, fefo_preds = train_all(cfg, p.captures, p.windows, p.fefo_windows, features, ft_ckpt)
    else:
        preds = pd.read_csv(pred_path, dtype={"tomate_id": str}) if pred_path.exists() else None
        fefo_preds = pd.read_csv(fefo_path, dtype={"tomate_id": str}) if fefo_path.exists() else pd.DataFrame()

    if preds is None:
        LOG.warning("No hay predicciones: ejecuta el paso 'train'.")
        return
    if "evaluate" in steps:
        evaluate.evaluate_predictions(cfg, preds, "val")
        evaluate.evaluate_predictions(cfg, preds, "test")
    if "stats" in steps:
        stats.run_stats(cfg, preds, p.captures)
    if "fefo" in steps and cfg.fefo.enabled and len(fefo_preds):
        fefo.run_fefo(cfg, p.captures, p.tomatoes, fefo_preds, p.split)
    if "report" in steps:
        path = report.write_report(cfg)
        LOG.info("Reporte: %s", path)


CV_STEPS = ["finetune", "probe", "features", "train", "evaluate", "stats", "report"]


def run_cv(cfg, k: int = 5, steps: list[str] | None = None) -> Path:
    """Validación cruzada por tomate: cada tomate pasa una vez por el conjunto de prueba.

    Cada pliegue es un experimento completo en outputs/<run_name>_cv/pliegue<i>/ (el extractor se
    reajusta solo con los tomates de entrenamiento de ese pliegue: no hay fuga). Al final se juntan
    las predicciones de prueba de los k pliegues y se calculan las métricas y el bootstrap sobre
    todos los tomates, en outputs/<run_name>_cv/.
    """
    steps = steps or CV_STEPS
    base = copy.deepcopy(cfg)
    base["run_name"] = f"{cfg.run_name}_cv"
    out = run_dir(base)
    save_config(base.to_dict(), out / "config_usada.yaml")
    v = validate_and_report(base)
    if not v.ok:
        raise ValueError(f"El dataset tiene {v.report.n_errors} errores: ver {out / 'dataset' / 'validacion.pdf'}")
    folds = kfold_by_tomato(v.captures, k, cfg.seed)
    write_json({f"pliegue{i}": f for i, f in enumerate(folds)}, out / "pliegues.json")

    preds, decisions = [], []
    n_classes = len(cfg.data.classes)
    rc = evaluate._review_cfg(cfg)
    for i in range(k):
        fc = copy.deepcopy(cfg)
        fc["run_name"] = f"{cfg.run_name}_cv/pliegue{i}"
        write_json(fold_split(folds, i), run_dir(fc) / "splits.json")  # get_split la reutiliza
        LOG.info("===== Pliegue %d/%d =====", i + 1, k)
        run(fc, steps)
        p = pd.read_csv(run_dir(fc) / "predictions" / "predictions.csv", dtype={"tomate_id": str})
        preds.append(p[p["split"] == "test"].assign(pliegue=i))
        # opción «revisar»: el umbral se elige con la validación del pliegue y se aplica a su prueba
        chosen = evaluate.choose_threshold(p[p["split"] == "val"], n_classes, rc["umbrales"], rc["cobertura_min"])
        decisions.append(evaluate.apply_threshold(p[p["split"] == "test"], n_classes, chosen).assign(pliegue=i))

    pooled = pd.concat(preds, ignore_index=True)
    (out / "predictions").mkdir(exist_ok=True)
    pooled.to_csv(out / "predictions" / "predictions_test_cv.csv", index=False)
    dec = pd.concat(decisions, ignore_index=True)
    dec.to_csv(out / "predictions" / "revisar_test_cv.csv", index=False)
    write_json(evaluate.summarize_validated_review(dec, n_classes), out / "metrics" / "revisar_validacion.json")
    evaluate.evaluate_predictions(base, pooled, "test")
    stats.run_stats(base, pooled, v.captures)
    path = report.write_cv_report(base, k)
    LOG.info("Reporte de la validación cruzada: %s", path)
    return path

"""Reporte en Markdown con las tablas y figuras listas para el capítulo 6 de la tesis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import read_json, run_dir


def _fmt(x, pct: bool = False, nd: int = 3) -> str:
    if x is None:
        return "—"
    return f"{100 * x:.1f} %" if pct else f"{x:.{nd}f}"


def _ms(d: dict, key: str, nd: int = 3) -> str:
    v = d.get(key)
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}" if v else "—"


def write_report(cfg) -> Path:
    out = run_dir(cfg)
    lines = [f"# Reporte del experimento `{cfg.run_name}`", ""]
    lines += ["> Generado automáticamente por `tomate run`. Los valores son media ± desviación estándar entre semillas.", ""]
    w, hz = int(cfg.data.window), int(cfg.data.horizon)
    if cfg.data.get("capture_index", "horas") == "ronda":
        lines += ["> **Lote piloto**: k = número de ronda (sin hora de captura); los desvíos del protocolo están en "
                  "`config_usada.yaml`. No son resultados de la tesis.", ""]
        window_txt = f"{w} rondas → la {'siguiente' if hz == 1 else f'{hz}.ª siguiente'}"
    else:
        step = int(cfg.data.capture_interval_h)
        seq = ", ".join("t" if i == 0 else f"t−{i * step}" for i in reversed(range(w)))
        window_txt = f"{seq} → t+{hz * step}"

    samples = out / "dataset" / "muestras_por_conjunto.json"
    if samples.exists():
        s = read_json(samples)
        lines += ["## 1. Conjunto de datos", "", f"| Conjunto | Tomates | Muestras (ventanas {window_txt}) |", "|---|---|---|"]
        lines += [f"| {k} | {v['tomates']} | {v['muestras']} |" for k, v in s.items()]
        lines += ["", "Detalle de la validación: [dataset/validacion.md](dataset/validacion.md)", ""]

    st = out / "metrics" / "stats.json"
    if st.exists():
        k = read_json(st)["inter_rater"]
        if k.get("n"):
            lines += [
                "### Concordancia entre evaluadores",
                "",
                f"κ de Cohen = **{_fmt(k['kappa'])}**, κ ponderado cuadrático = {_fmt(k['kappa_quadratic'])}, "
                f"acuerdo = {_fmt(k['agreement'], pct=True)} (n = {k['n']} imágenes).",
                "",
            ]

    probe = out / "metrics" / "linear_probe.json"
    if probe.exists():
        pr = read_json(probe)
        lines += ["## 2. Preentrenamiento del extractor (linear probe, validación)", "", "| Pesos | F1-macro | Exactitud |", "|---|---|---|"]
        lines += [f"| {k} | {_fmt(v['f1_macro'])} | {_fmt(v['accuracy'])} |" for k, v in pr.items()]
        lines += [""]

    mt = out / "metrics" / "metrics_test.json"
    if mt.exists():
        m = read_json(mt)["summary"]
        lines += [
            "## 3. Desempeño en el conjunto de prueba",
            "",
            "| Métrica | " + " | ".join(sorted(m)) + " |",
            "|---|" + "---|" * len(m),
        ]
        for key, name in [
            ("f1_macro", "**F1-score macro** (indicador principal)"),
            ("accuracy", "Exactitud"),
            ("precision_macro", "Precisión macro"),
            ("recall_macro", "Recall macro"),
            ("mae_days_observed", "MAE días restantes (observados)"),
            ("mae_days_incl_estimated", "MAE días restantes (incl. estimados)"),
        ]:
            lines.append(f"| {name} | " + " | ".join(_ms(m[mode], key) for mode in sorted(m)) + " |")
        lines += ["", "![Matrices de confusión](figures/confusion_test.png)", ""]

    if st.exists():
        h = read_json(st)["hypothesis_test"]
        lines += [
            "## 4. Contraste de la hipótesis",
            "",
            f"ΔF1-macro ({h['comparison']}) = **{h['delta_f1_macro']:+.4f}**, "
            f"IC {int(100 * h['ci_level'])} % [{h['ci_low']:+.4f}; {h['ci_high']:+.4f}], "
            f"p unilateral = {h['p_one_sided']:.4f} (bootstrap pareado por tomate, {h['n_iter']} réplicas, "
            f"{h['n_tomatoes']} tomates de prueba, {h['n_seeds']} semillas).",
            "",
            "**Se acepta H1** (el IC excluye 0)." if h["supports_h1"] else "**No hay evidencia suficiente para aceptar H1** (el IC incluye 0).",
            "",
        ]

    ff = out / "metrics" / "fefo.json"
    if ff.exists():
        f = read_json(ff)
        if "politicas" in f:
            lines += [
                "## 5. Simulación FEFO (potencial de reducción de merma)",
                "",
                f"Tomates de prueba: {f['n_tomates_prueba']}; demanda total simulada: {f['demanda_total']}.",
                "",
                "| Política | Merma (tomates) | Reducción potencial vs. real |",
                "|---|---|---|",
            ]
            for name, r in f["politicas"].items():
                red = r.get("reduccion_potencial_pct")
                lines.append(f"| {name} | {r['merma']} | {'—' if red is None else f'{red:.1f} %'} |")
            lines += ["", "`oraculo` usa el día real de deterioro: es una cota superior, no una política alcanzable.", ""]
        else:
            lines += ["## 5. Simulación FEFO", "", f"No se pudo simular: {f.get('error')}", ""]

    path = out / "REPORTE.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _mae_section(cfg, out: Path, models: list[str]) -> list[str]:
    """Días restantes de aptitud (ecuación 12, OE4): MAE sobre los tomates con días OBSERVADOS."""
    mt = read_json(out / "metrics" / "metrics_test.json")
    m, per_seed = mt["summary"], mt.get("per_seed", [])
    if not any("mae_days_observed" in m[mo] for mo in models):
        return ["### Días restantes de aptitud", "",
                "No hay tomates con días restantes observados (ninguno llegó a «no apta»): el MAE no se puede calcular.", ""]
    unit = "rondas" if cfg.data.get("capture_index", "horas") == "ronda" else "días"
    n_obs = {mo: max((r.get("n_observed", 0) for r in per_seed if r["model"] == mo), default=0) for mo in models}
    lines = [f"### Días restantes de aptitud (MAE, en {unit})", "",
             "| Métrica | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    rows = [("mae_days_observed", f"**MAE (observados)** ({unit})")]
    if cfg.data.get("censored_strategy", "estimate") == "estimate":
        rows.append(("mae_days_incl_estimated", f"MAE incluidos estimados ({unit})"))
    for key, name in rows:
        lines.append(f"| {name} | " + " | ".join(_ms(m[mo], key) if key in m[mo] else "—" for mo in models) + " |")
    lines.append("| Tomates con días observados | " + " | ".join(str(n_obs[mo]) for mo in models) + " |")
    ref = _mae_reference(out)
    if ref is not None:
        lines.append(f"| Referencia trivial: decir siempre {ref[1]:g} | " + " | ".join(f"{ref[0]:.3f}" for _ in models) + " |")
    lines += ["",
              "Días observados: tomates que llegaron a «no apta» (días = capturas que faltaban hasta la primera «no apta»). "
              "Los demás están censurados"
              + (": su valor estimado (mediana de los tomates de entrenamiento) solo entra en la segunda fila."
                 if len(rows) > 1 else " y no entran en el entrenamiento ni en el MAE (censored_strategy: mask).")
              + " Un MAE menor es mejor. La referencia trivial usa la mediana de los días observados de la propia prueba "
              "(favorable a la referencia): un modelo útil debe quedar por debajo."]
    if unit == "rondas":
        lines += ["", "> **Piloto:** la unidad es la ronda, no el día: las rondas no están separadas por 24 h."]
    return lines + [""]


def _mae_reference(out: Path) -> tuple[float, float] | None:
    """MAE de predecir siempre la mediana de los días observados (una fila por tomate y captura)."""
    f = out / "predictions" / "predictions_test_cv.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f)
    obs = p[~p["censored"].astype(bool) & p["days_true"].notna()].drop_duplicates(["tomate_id", "k"])
    if obs.empty:
        return None
    med = float(obs["days_true"].median())
    return float((obs["days_true"] - med).abs().mean()), med


def _pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f} %"


def _review_section(cfg, out: Path, models: list[str]) -> list[str]:
    """Sección 5: opción «revisar» (umbral elegido en validación + curva completa + referencia trivial)."""
    mt = read_json(out / "metrics" / "metrics_test.json")
    sel = mt.get("revisar")
    val_path = out / "metrics" / "revisar_validacion.json"
    if not sel:
        return []
    ref = sel["_referencia_trivial"]
    name = cfg.data.classes[ref["clase"]]
    lines = ["## 5. Opción «revisar» (el modelo responde solo cuando está seguro)", "",
             "Si la confianza del modelo (probabilidad máxima, promedio de las semillas) es menor que el umbral, la salida "
             "es «revisar» y decide una persona. Las métricas se calculan **solo sobre los casos que el modelo responde**; "
             "por eso siempre se informan junto con la cobertura.", "",
             f"**Referencia trivial:** decir siempre «{name}» sin mirar las fotos da exactitud {_pct(ref['accuracy'])} "
             f"y F1-macro {ref['f1_macro']:.3f}. Una exactitud por debajo de ese valor no aporta nada.", ""]
    if val_path.exists():
        v = read_json(val_path)
        lines += ["### 5.1 Umbral elegido en validación (resultado a informar)", "",
                  "Cada pliegue elige su umbral con **sus datos de validación** (máximo F1-macro entre los umbrales que "
                  f"responden al menos el {_pct(_review_min(cfg))} de los casos) y lo aplica a su prueba. La prueba no "
                  "interviene en la elección.", "",
                  "| | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        for key, label in (("cobertura", "Casos que responde"), ("accuracy", "**Exactitud** (respondidos)"),
                           ("f1_macro", "**F1-macro** (respondidos)"), ("recall_macro", "Recall macro (respondidos)")):
            vals = [v[mo].get(key) for mo in models]
            lines.append(f"| {label} | " + " | ".join(_pct(x) if key in ("cobertura", "accuracy") else
                                                   ("—" if x is None else f"{x:.3f}") for x in vals) + " |")
        lines.append("| Respondidos / total | " + " | ".join(f"{v[mo]['n_respondidos']} / {v[mo]['n']}" for mo in models) + " |")
        lines.append("| Umbral por pliegue | " + " | ".join(", ".join(f"{t:.2f}" for t in v[mo]["umbrales_por_pliegue"] or [])
                                                        for mo in models) + " |")
        lines += [""]
    lines += ["### 5.2 Curva completa (exploratoria: todos los umbrales sobre la prueba)", "",
              "| Umbral | " + " | ".join(f"{mo}: responde · exactitud · F1" for mo in models) + " |", "|---|" + "---|" * len(models)]
    for i, r in enumerate(sel[models[0]]["umbrales"]):
        cells = []
        for mo in models:
            q = sel[mo]["umbrales"][i]
            cells.append(f"{_pct(q['cobertura'])} · {_pct(q.get('accuracy'))} · "
                         + ("—" if "f1_macro" not in q else f"{q['f1_macro']:.3f}"))
        lines.append(f"| {r['umbral']:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "Elegir un umbral mirando esta tabla sobrestima el resultado: para la tesis vale la sección 5.1.", "",
              "![Cobertura frente a acierto](figures/revisar_test.png)", ""]
    return lines


def _review_min(cfg) -> float:
    from .evaluate import _review_cfg

    return _review_cfg(cfg)["cobertura_min"]


def write_cv_report(cfg, k: int) -> Path:
    """Reporte de la validación cruzada por tomate (outputs/<run_name>/REPORTE_CV.md)."""
    out = run_dir(cfg)
    lines = [f"# Validación cruzada por tomate `{cfg.run_name}` ({k} pliegues)", ""]
    lines += ["> Cada tomate está en el conjunto de prueba de exactamente un pliegue; el extractor y los modelos se "
              "reentrenan en cada pliegue solo con sus tomates de entrenamiento. Métricas «agrupadas»: las "
              "predicciones de prueba de los k pliegues juntas (media ± d. e. entre semillas).", ""]
    if cfg.data.get("capture_index", "horas") == "ronda":
        lines += ["> **Lote piloto**: k = número de ronda; ver `config_usada.yaml`. No son resultados de la tesis.", ""]

    rows, probes = [], []
    for i in range(k):
        fd = out / f"pliegue{i}"
        s = read_json(fd / "dataset" / "muestras_por_conjunto.json")
        m = read_json(fd / "metrics" / "metrics_test.json")["summary"]
        rows.append((i, s, m))
        if (fd / "metrics" / "linear_probe.json").exists():
            probes.append(read_json(fd / "metrics" / "linear_probe.json"))
    models = sorted(rows[0][2])

    lines += ["## 1. Pliegues", "", "| Pliegue | Tomates train/val/test | Muestras train/val/test | "
              + " | ".join(f"F1 {mo}" for mo in models) + " |", "|---|---|---|" + "---|" * len(models)]
    for i, s, m in rows:
        t = "/".join(str(s[x]["tomates"]) for x in ("train", "val", "test"))
        n = "/".join(str(s[x]["muestras"]) for x in ("train", "val", "test"))
        lines.append(f"| {i} | {t} | {n} | " + " | ".join(_ms(m[mo], "f1_macro") for mo in models) + " |")
    per_fold = {mo: [r[2][mo]["f1_macro"]["mean"] for r in rows] for mo in models}
    lines.append("| **media ± d. e. entre pliegues** | | | "
                 + " | ".join(f"**{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}**" for v in per_fold.values()) + " |")
    lines += [""]

    if probes:
        lines += ["## 2. Linear probe del extractor (validación, media entre pliegues)", "", "| Pesos | F1-macro |", "|---|---|"]
        for w in probes[0]:
            vals = [p[w]["f1_macro"] for p in probes]
            lines.append(f"| {w} | {np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f} |")
        lines += [""]

    m = read_json(out / "metrics" / "metrics_test.json")["summary"]
    lines += ["## 3. Desempeño agrupado (todas las predicciones de prueba)", "",
              "| Métrica | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for key, name in [("f1_macro", "**F1-score macro**"), ("accuracy", "Exactitud"),
                      ("precision_macro", "Precisión macro"), ("recall_macro", "Recall macro")]:
        lines.append(f"| {name} | " + " | ".join(_ms(m[mo], key) for mo in models) + " |")
    lines.append("| Tomates / muestras por semilla | "
                 + " | ".join(f"{m[mo]['n_tomatoes']} / {m[mo]['n_samples_per_seed']}" for mo in models) + " |")
    lines += ["", "![Matrices de confusión](figures/confusion_test.png)", ""]
    lines += _mae_section(cfg, out, models)

    h = read_json(out / "metrics" / "stats.json")["hypothesis_test"]
    lines += [
        "## 4. Contraste de la hipótesis (agrupado)", "",
        f"ΔF1-macro ({h['comparison']}) = **{h['delta_f1_macro']:+.4f}**, "
        f"IC {int(100 * h['ci_level'])} % [{h['ci_low']:+.4f}; {h['ci_high']:+.4f}], "
        f"p unilateral = {h['p_one_sided']:.4f} (bootstrap pareado por tomate, {h['n_iter']} réplicas, "
        f"{h['n_tomatoes']} tomates, {h['n_seeds']} semillas).", "",
        "**Se acepta H1** (el IC excluye 0)." if h["supports_h1"] else "**No hay evidencia suficiente para aceptar H1** (el IC incluye 0).",
        "",
    ]
    lines += _review_section(cfg, out, models)
    path = out / "REPORTE_CV.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path

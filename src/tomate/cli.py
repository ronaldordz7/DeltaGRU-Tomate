"""Interfaz de línea de comandos:  tomate <comando> [--config archivo.yaml] [--set clave=valor ...]

Comandos
    synthetic        genera un dataset sintético para probar el pipeline
    organize         copia las fotos del inventario a data/raw/ y genera manifest.csv y tomatoes.csv
    label-page       genera las páginas de etiquetado ciego de los dos evaluadores
    merge-labels     une las etiquetas de los evaluadores al manifiesto y calcula κ
    relabel-page     página de reetiquetado por madurez y defectos (con sugerencias y repeticiones)
    merge-relabel    une el reetiquetado (clase derivada) al manifiesto y calcula κ intra-evaluador
    sequence-page    página para revisar juntas las rondas de los tomates con etiquetas contradictorias
    merge-sequences  une esa revisión (reemplaza la primera pasada de esas capturas) al manifiesto
    leer-numeros     lee el número escrito al pie del tomate (propuesta de lecturas.csv)
    validate         valida manifest.csv / tomatoes.csv y escribe el reporte de validación
    download-public  descarga un dataset público de tomates de Hugging Face
    pretrain-public  Etapa A: ajusta la EfficientNet-B0 con los datasets públicos de tomate
    segment          recorta el tomate de cada foto (SAM 3 / YOLO / saturación)
    run              experimento completo o pasos elegidos con --steps
    cv               validación cruzada por tomate (k pliegues; cada tomate se prueba una vez)
    calidad          clasificador de la calidad actual: --evaluar, --entrenar o --predecir CARPETA
    report           regenera outputs/<run>/REPORTE.md
"""

from __future__ import annotations

import argparse
import sys

from .config import load_config
from .utils import LOG, setup_logging, write_json


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="YAML de configuración (por defecto configs/default.yaml)")
    p.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="CLAVE=VALOR",
                   help="sobrescribe valores, p. ej. --set train.max_epochs=5 run_name=prueba")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tomate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("synthetic", help="genera un dataset sintético")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n-tomatoes", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)

    for name, help_ in [
        ("validate", "valida el dataset"),
        ("pretrain-public", "Etapa A: preentrenamiento con tomates públicos"),
        ("segment", "recorta el tomate de cada foto"),
        ("report", "regenera el reporte"),
    ]:
        _common(sub.add_parser(name, help=help_))

    p = sub.add_parser("organize", help="organiza el inventario revisado en data/raw/")
    _common(p)
    p.add_argument("--inventario", default=None, help="por defecto <ingest.work_dir>/inventario.csv")

    p = sub.add_parser("label-page", help="páginas de etiquetado ciego")
    _common(p)
    p.add_argument("--evaluador", nargs="*", default=["ev1", "ev2"])
    p.add_argument("--codigos", default=None, help="CSV con la columna codigo: página solo con esas capturas (revisión)")

    p = sub.add_parser("merge-labels", help="une las etiquetas de los evaluadores")
    _common(p)
    p.add_argument("--ev1", required=True, nargs="+",
                   help="CSV exportado por el evaluador 1 (varios: primera pasada y revisiones, en ese orden)")
    p.add_argument("--ev2", default=None, nargs="+",
                   help="CSV del evaluador 2; si se omite, un solo evaluador (κ no calculable)")
    p.add_argument("--consenso", default=None, help="desacuerdos.csv con la columna etiqueta_consenso completa")

    p = sub.add_parser("relabel-page", help="página de reetiquetado por madurez y defectos")
    _common(p)
    p.add_argument("--evaluador", default="ev1")
    p.add_argument("--recalcular-sugerencias", action="store_true", help="vuelve a calcular sugerencias.csv")
    p.add_argument("--sin-sugerencias", action="store_true", help="página sin valores sugeridos")

    p = sub.add_parser("merge-relabel", help="une el reetiquetado al manifiesto")
    _common(p)
    p.add_argument("--csv", required=True, help="CSV exportado por la página de reetiquetado")

    p = sub.add_parser("sequence-page", help="revisión de las rondas de un tomate, una al lado de la otra")
    _common(p)
    p.add_argument("--evaluador", default="ev1")

    p = sub.add_parser("merge-sequences", help="une la revisión por secuencias")
    _common(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv", help="CSV exportado por la página de secuencias")
    g.add_argument("--auto", action="store_true",
                   help="resuelve sin intervención: secuencia sin retrocesos más cercana a las etiquetas")
    p.add_argument("--base", default=None, help="reetiquetado original (por defecto data/entrada/reetiquetado_ev1.csv)")

    p = sub.add_parser("leer-numeros", help="lee el número escrito al pie de cada tomate")
    _common(p)
    p.add_argument("--entrenar", action="store_true", help="entrena el lector con MNIST + las fotos de data/raw")
    p.add_argument("--sin-evaluar", action="store_true", help="con --entrenar: omite la validación cruzada")
    p.add_argument("--inventario", default=None, help="por defecto <ingest.work_dir>/inventario.csv")

    p = sub.add_parser("download-public", help="descarga un dataset de Hugging Face")
    _common(p)
    p.add_argument("--dataset", default="Project-AgML/tomato_quality_classification")

    p = sub.add_parser("run", help="experimento completo")
    _common(p)
    from .pipeline import STEPS

    p.add_argument("--steps", nargs="*", default=None, choices=STEPS, help=f"pasos a ejecutar (por defecto todos: {STEPS})")

    p = sub.add_parser("calidad", help="clasificador de la calidad actual")
    _common(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--evaluar", action="store_true", help="validación cruzada por tomate y reporte")
    g.add_argument("--entrenar", action="store_true", help="modelo final con todas las capturas")
    g.add_argument("--predecir", metavar="CARPETA", help="clasifica las fotos de la carpeta")

    p = sub.add_parser("cv", help="validación cruzada por tomate")
    _common(p)
    p.add_argument("--pliegues", type=int, default=5, help="número de pliegues (por defecto 5)")

    args = parser.parse_args(argv)
    setup_logging()

    if args.cmd == "synthetic":
        from .synthetic import generate

        LOG.info("Dataset sintético: %s", generate(args.out, args.n_tomatoes, seed=args.seed))
        return

    cfg = load_config(args.config, args.overrides)
    if args.cmd in ("organize", "label-page", "merge-labels", "relabel-page", "merge-relabel",
                    "sequence-page", "merge-sequences", "leer-numeros"):
        try:
            _data_command(cfg, args)
        except (ValueError, FileNotFoundError) as exc:  # mensajes pensados para el usuario
            LOG.error("%s", exc)
            sys.exit(1)
        return
    if args.cmd == "validate":
        from .pipeline import validate_and_report

        v = validate_and_report(cfg)
        if not v.ok:
            sys.exit(1)  # contracts/cli.md: 1 si hay errores (las advertencias no cambian el código)
    elif args.cmd == "download-public":
        from .pretrain_backbone import download_public

        download_public(cfg, args.dataset)
    elif args.cmd == "pretrain-public":
        from .pretrain_backbone import pretrain_public

        pretrain_public(cfg)
    elif args.cmd == "segment":
        from .pipeline import run

        run(cfg, ["segment", "validate"])
    elif args.cmd == "run":
        from .pipeline import run

        run(cfg, args.steps)
    elif args.cmd == "calidad":
        from . import quality

        if args.evaluar:
            quality.evaluate(cfg)
        elif args.entrenar:
            quality.train(cfg)
        else:
            quality.predict_folder(cfg, args.predecir)
    elif args.cmd == "cv":
        from .pipeline import run_cv

        run_cv(cfg, args.pliegues)
    elif args.cmd == "report":
        from .report import write_report

        LOG.info("Reporte: %s", write_report(cfg))


def _data_command(cfg, args) -> None:
    """Organización y etiquetado del dataset."""
    if args.cmd == "organize":
        from .organize import organize

        if not organize(cfg, args.inventario)["ok"]:
            sys.exit(1)
    elif args.cmd == "label-page":
        from .labeling import build_label_page

        for ev in args.evaluador:
            build_label_page(cfg, ev, codes=args.codigos)
    elif args.cmd == "merge-labels":
        from .labeling import merge_labels

        merge_labels(cfg, args.ev1, args.ev2, args.consenso)
    elif args.cmd == "relabel-page":
        from .relabel import build_relabel_page

        build_relabel_page(cfg, args.evaluador, suggestions=None if args.sin_sugerencias else "auto",
                           recompute=args.recalcular_sugerencias)
    elif args.cmd == "merge-relabel":
        from .relabel import merge_relabel

        merge_relabel(cfg, args.csv)
    elif args.cmd == "sequence-page":
        from .consistency import build_sequence_page

        build_sequence_page(cfg, args.evaluador)
    elif args.cmd == "merge-sequences":
        from .consistency import merge_sequences, resolve_automatic

        if args.auto:
            resolve_automatic(cfg, args.base)
        else:
            merge_sequences(cfg, args.csv, args.base)
    elif args.cmd == "leer-numeros":
        from . import digits

        if args.entrenar:
            digits.train_and_save(cfg, evaluate=not args.sin_evaluar)
        else:
            digits.propose_readings(cfg, args.inventario)


if __name__ == "__main__":
    main()

"""Alertas automáticas de los anexos (FR-018; data-model.md, Alerta).

Cada regla recibe la cifra que vigila y su umbral (de `cfg.eda`, ver `thresholds`) y devuelve una
`Alert` o `None` si no se dispara. El texto usa coma decimal, como el resto de la tesis.

| Código               | Se dispara si                                   | Nivel |
|----------------------|-------------------------------------------------|-------|
| CLASE_MINORITARIA    | una categoría tiene < min_class_fraction        | alta  |
| KAPPA_BAJO           | κ ponderado < min_kappa                         | alta  |
| EXCLUSION_ALTA       | fracción de imágenes excluidas > máx.           | media |
| TOMATE_SIN_MUESTRAS  | algún tomate aporta 0 muestras                  | media |
| TRANSICION_MEJORA    | hay transiciones a una categoría mejor          | media |
| META_TOMATES         | tomates < target_tomatoes                       | info  |
| SIN_LICENCIA         | un dataset público no declara su licencia       | alta  |
| DUPLICADOS           | un dataset público tiene pares duplicados       | media |
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Alert:
    codigo: str
    nivel: str  # alta | media | info
    mensaje: str
    valor: float | int | str
    umbral: float | int | str
    recomendacion: str

    def to_dict(self) -> dict:
        return asdict(self)


def pct(x: float, digits: int = 1) -> str:
    """0.062 -> '6,2 %'"""
    return f"{100 * x:.{digits}f}".replace(".", ",") + " %"


def num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def thresholds(cfg) -> dict:
    e = cfg.eda
    return {k: e[k] for k in ("min_class_fraction", "min_kappa", "max_excluded_fraction", "target_tomatoes", "target_images")}


def clase_minoritaria(fractions: dict[str, float], umbral: float) -> list[Alert]:
    out = []
    for name, frac in fractions.items():
        if frac < umbral:
            out.append(Alert(
                "CLASE_MINORITARIA", "alta",
                f"La clase {name} tiene el {pct(frac)} de las capturas (umbral {pct(umbral, 0)}).",
                round(float(frac), 4), umbral,
                f"Seguir más tomates hasta que lleguen a {name} o usar pesos por clase; "
                "el F1-macro será inestable con tan pocos casos.",
            ))
    return out


def kappa_bajo(kappa: float | None, umbral: float) -> Alert | None:
    if kappa is None or kappa != kappa or kappa >= umbral:
        return None
    return Alert(
        "KAPPA_BAJO", "alta",
        f"La concordancia entre evaluadores es κ = {num(kappa)} (umbral {num(umbral)}).",
        round(float(kappa), 4), umbral,
        "Repasar la guía de etiquetado con ambos evaluadores y reetiquetar una muestra de control.",
    )


def exclusion_alta(fraccion: float, umbral: float) -> Alert | None:
    if fraccion <= umbral:
        return None
    return Alert(
        "EXCLUSION_ALTA", "media",
        f"Se excluyó el {pct(fraccion)} de las imágenes (umbral {pct(umbral, 0)}).",
        round(float(fraccion), 4), umbral,
        "Revisar el horario de captura (±2 h) y que siempre se tomen las dos vistas.",
    )


def tomate_sin_muestras(ids: list[str], n_tomatoes: int) -> Alert | None:
    if not ids:
        return None
    shown = ", ".join(ids[:10]) + (f" y {len(ids) - 10} más" if len(ids) > 10 else "")
    return Alert(
        "TOMATE_SIN_MUESTRAS", "media",
        f"{len(ids)} de {n_tomatoes} tomates no aportan muestras (menos de 4 capturas seguidas): {shown}.",
        len(ids), 0,
        "Seguir cada tomate al menos 4 días consecutivos, sin saltar capturas.",
    )


def transicion_mejora(n: int) -> Alert | None:
    if n <= 0:
        return None
    return Alert(
        "TRANSICION_MEJORA", "media",
        f"Hay {n} transiciones a una categoría mejor de un día al siguiente (posible error de etiquetado).",
        int(n), 0,
        "Revisar esas etiquetas con los evaluadores; no se corrigen de forma automática.",
    )


def meta_tomates(n: int, meta: int) -> Alert | None:
    if n >= meta:
        return None
    return Alert(
        "META_TOMATES", "info",
        f"Se tienen {n} de {meta} tomates previstos ({pct(n / meta if meta else 0, 0)}).",
        int(n), int(meta),
        "Continuar la grabación; priorizar tomates nuevos seguidos hasta no_apta.",
    )


def sin_licencia(dataset: str, source: dict | None) -> Alert | None:
    if source and str(source.get("licencia", "")).strip():
        return None
    motivo = "no tiene source.json" if not source else "no declara la licencia en source.json"
    return Alert(
        "SIN_LICENCIA", "alta",
        f"El dataset {dataset} {motivo}.",
        "sin licencia", "licencia declarada",
        "Completar source.json con la licencia de la ficha del dataset antes de usarlo y citarlo.",
    )


def duplicados(dataset: str, n_pares: int, n_imagenes: int) -> Alert | None:
    if n_pares <= 0:
        return None
    return Alert(
        "DUPLICADOS", "media",
        f"El dataset {dataset} tiene {n_pares} pares de imágenes duplicadas o casi duplicadas "
        f"(de {n_imagenes} imágenes).",
        int(n_pares), 0,
        "Quitar los duplicados o mantenerlos en la misma partición para no inflar la validación.",
    )

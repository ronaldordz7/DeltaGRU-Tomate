"""Estilo común de las figuras y guardado determinista (research R9).

Todas las figuras de los anexos usan el mismo tamaño, fuente y paleta, y se guardan a 300 ppp
sin metadatos variables, para que regenerar el informe produzca archivos idénticos (FR-022).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Paleta de Okabe e Ito (2008): distinguible con daltonismo y en escala de grises.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
CLASS_COLORS = {"optima": "#009E73", "uso_prioritario": "#E69F00", "no_apta": "#D55E00", "usar_pronto": "#E69F00"}
CLASS_NAMES = {"optima": "Óptima", "uso_prioritario": "Uso prioritario", "no_apta": "No apta", "usar_pronto": "Usar pronto"}

WIDTH_IN = 6.3  # ancho útil de una página A4 con márgenes de 2,5 cm
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    "legend.frameon": False,
    "figure.dpi": 100,
    "savefig.bbox": "tight",
    "svg.hashsalt": "tomate",
}


def apply_style() -> None:
    plt.rcParams.update(STYLE)


def new_figure(width: float = WIDTH_IN, height: float = 3.4, nrows: int = 1, ncols: int = 1, **kwargs):
    """Crea una figura con el estilo de los anexos. Devuelve (fig, ax) como plt.subplots."""
    apply_style()
    return plt.subplots(nrows, ncols, figsize=(width, height), **kwargs)


def save_figure(fig, path: str | Path, dpi: int = 300) -> Path:
    """Guarda la figura en PNG sin metadatos de software ni fecha y la cierra."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, metadata={"Software": None})
    plt.close(fig)
    return path

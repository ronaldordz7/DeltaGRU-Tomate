"""Documento de anexo: numeración y equivalencia Markdown/PDF (FR-019, FR-020, SC-003; research R1, R9)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from tomate.eda.document import AnnexDocument, Figure, Table  # noqa: E402
from tomate.eda.figures import new_figure, save_figure  # noqa: E402

pypdf = pytest.importorskip("pypdf")

SYMBOLS = "κ ponderado, Δz, ±2 h, a*/b* y evaluación con tildes"


def _figure(path):
    fig, ax = new_figure()
    ax.plot([0, 1, 2], [1, 3, 2])
    ax.set_title("Prueba ±")
    save_figure(fig, path)
    return path


def _doc(tmp_path, letter="A"):
    doc = AnnexDocument(letter, f"Anexo {letter}. Prueba")
    doc.heading(1, f"{letter}.1 Sección")
    doc.paragraph(f"Texto con {SYMBOLS}.")
    t1 = doc.table("Conteos por categoría", pd.DataFrame({"Categoría": ["óptima", "no apta"], "n": [3, 1]}),
                   note=f"Incluye {SYMBOLS}.")
    f1 = doc.figure("Desfase horario", _figure(tmp_path / "f1.png"), note="La franja marca ±2 h.")
    t2 = doc.table("Concordancia", pd.DataFrame({"κ": [0.71]}), note="Landis y Koch (1977).")
    return doc, t1, f1, t2


def test_numbering_has_separate_counters_per_annex(tmp_path):  # FR-019, SC-003
    doc, t1, f1, t2 = _doc(tmp_path)
    assert (t1.id, f1.id, t2.id) == ("A1", "A1", "A2")
    assert isinstance(t1, Table) and isinstance(f1, Figure)
    other, tb1, fb1, _ = _doc(tmp_path, "B")
    assert (tb1.id, fb1.id) == ("B1", "B1")


def test_markdown_format_title_above_note_below(tmp_path):  # FR-019, contracts/eda-outputs.md
    doc, *_ = _doc(tmp_path)
    md_path = tmp_path / "anexo.md"
    doc.write_markdown(md_path)
    md = md_path.read_text(encoding="utf-8")
    assert "**Tabla A1.** Conteos por categoría." in md
    assert "**Figura A1.** Desfase horario." in md
    assert "![Figura A1](f1.png)" in md  # ruta relativa al anexo
    assert md.index("**Tabla A1.**") < md.index("| Categoría | n |") < md.index(f"*Nota.* Incluye {SYMBOLS}.")
    assert "Fuente: elaboración propia." in md


def test_pdf_has_same_titles_notes_and_symbols(tmp_path):  # FR-020, SC-003
    doc, *_ = _doc(tmp_path)
    pdf_path = tmp_path / "anexo.pdf"
    doc.write_pdf(pdf_path)
    text = " ".join(p.extract_text() for p in pypdf.PdfReader(pdf_path).pages)
    text = " ".join(text.split())
    for expected in ["Tabla A1.", "Conteos por categoría", "Figura A1.", "Desfase horario",
                     "Tabla A2.", "κ", "Δz", "±2 h", "a*/b*", "evaluación", "óptima",
                     "Fuente: elaboración propia"]:
        assert expected in text, expected


def test_save_figure_is_deterministic(tmp_path):  # FR-022, research R9
    a = _figure(tmp_path / "a.png").read_bytes()
    b = _figure(tmp_path / "b.png").read_bytes()
    assert a == b
    plt.close("all")

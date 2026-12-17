"""Documento de anexo: bloques numerados y renderizado a Markdown y PDF (research R1).

Un anexo se arma UNA vez como lista de bloques y se escribe dos veces (Markdown y PDF), para que
ambos formatos tengan las mismas cifras, tablas y numeración (FR-019, FR-020, SC-003).

    doc = AnnexDocument("A", "Anexo A. Análisis exploratorio del dataset de Los Betos")
    doc.heading(1, "A.1 Descripción")
    doc.paragraph("...")
    t = doc.table("Capturas por tomate", df, note="...")        # t.id == "A1"
    f = doc.figure("Desfase horario", "figuras/A01.png", note="...")  # f.id == "A1"
    doc.write_markdown("anexo.md"); doc.write_pdf("anexo.pdf")

Formato de tesis: el título va arriba («**Tabla A1.** Título.») y la nota y la fuente abajo
(«*Nota.* … Fuente: elaboración propia.»). Figuras y tablas llevan contadores separados.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_SOURCE = "elaboración propia"


# --------------------------------------------------------------------------------------------
# Bloques
# --------------------------------------------------------------------------------------------
@dataclass
class Heading:
    level: int
    text: str


@dataclass
class Paragraph:
    text: str


@dataclass
class Table:
    id: str
    title: str
    data: pd.DataFrame
    note: str = ""
    source: str = DEFAULT_SOURCE
    name: str = ""  # nombre del CSV en tablas/ (p. ej. "A01_capturas_por_tomate")


@dataclass
class Figure:
    id: str
    title: str
    path: Path
    note: str = ""
    source: str = DEFAULT_SOURCE


@dataclass
class AlertList:
    alerts: list = field(default_factory=list)  # objetos con to_dict() (ver eda/alerts.py)


Block = Heading | Paragraph | Table | Figure | AlertList


def _slug(text: str, max_len: int = 40) -> str:
    table = str.maketrans("áéíóúüñÁÉÍÓÚÜÑ", "aeiouunAEIOUUN")
    s = re.sub(r"[^a-z0-9]+", "_", text.translate(table).lower()).strip("_")
    return s[:max_len].rstrip("_") or "sin_titulo"


def format_value(value: Any) -> str:
    """Formato de las celdas: coma decimal (español), enteros sin decimales, vacíos como «—»."""
    if isinstance(value, (bool, np.bool_)):
        return "sí" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isnan(value):
            return "—"
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        digits = 3 if abs(value) < 1 else 2 if abs(value) < 100 else 1
        return f"{value:.{digits}f}".replace(".", ",")
    if value is None or value is pd.NA or value is pd.NaT:
        return "—"
    return str(value)


def _caption_note(block: Table | Figure) -> str:
    note = block.note.strip()
    if note and not note.endswith("."):
        note += "."
    source = f"Fuente: {block.source}."
    return f"{note} {source}" if note else source


def _title(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "?", "!")) else text + "."


# --------------------------------------------------------------------------------------------
# Documento
# --------------------------------------------------------------------------------------------
class AnnexDocument:
    """Anexo de la tesis identificado por una letra (A, B, …) con numeración automática."""

    def __init__(self, letter: str, title: str):
        self.letter = letter
        self.title = title
        self.blocks: list[Block] = []
        self._n_tables = 0
        self._n_figures = 0

    # --- construcción -----------------------------------------------------------------------
    def heading(self, level: int, text: str) -> Heading:
        block = Heading(level, text)
        self.blocks.append(block)
        return block

    def paragraph(self, text: str) -> Paragraph:
        block = Paragraph(text)
        self.blocks.append(block)
        return block

    def table(self, title: str, data: pd.DataFrame, note: str = "", source: str = DEFAULT_SOURCE,
              name: str | None = None) -> Table:
        self._n_tables += 1
        tid = f"{self.letter}{self._n_tables}"
        name = name or f"{self.letter}{self._n_tables:02d}_{_slug(title)}"
        block = Table(tid, title, data.reset_index(drop=True), note, source, name)
        self.blocks.append(block)
        return block

    def figure(self, title: str, path: str | Path, note: str = "", source: str = DEFAULT_SOURCE) -> Figure:
        self._n_figures += 1
        block = Figure(f"{self.letter}{self._n_figures}", title, Path(path), note, source)
        self.blocks.append(block)
        return block

    def next_figure_name(self, title: str) -> str:
        """Nombre de archivo de la próxima figura, p. ej. «A03_desfase_horario.png»."""
        return f"{self.letter}{self._n_figures + 1:02d}_{_slug(title)}.png"

    def alerts(self, alerts: list) -> AlertList:
        block = AlertList(list(alerts))
        self.blocks.append(block)
        return block

    @property
    def tables(self) -> list[Table]:
        return [b for b in self.blocks if isinstance(b, Table)]

    @property
    def figures(self) -> list[Figure]:
        return [b for b in self.blocks if isinstance(b, Figure)]

    # --- Markdown ---------------------------------------------------------------------------
    def to_markdown(self, base_dir: str | Path | None = None) -> str:
        base = Path(base_dir) if base_dir is not None else None
        out = [f"# {self.title}", ""]
        for b in self.blocks:
            if isinstance(b, Heading):
                out += ["#" * (b.level + 1) + " " + b.text, ""]
            elif isinstance(b, Paragraph):
                out += [b.text, ""]
            elif isinstance(b, Table):
                out += [f"**Tabla {b.id}.** {_title(b.title)}", "", *_markdown_table(b.data), "",
                        f"*Nota.* {_caption_note(b)}", ""]
            elif isinstance(b, Figure):
                rel = os.path.relpath(b.path, base) if base is not None else str(b.path)
                rel = Path(rel).as_posix()
                out += [f"**Figura {b.id}.** {_title(b.title)}", "", f"![Figura {b.id}]({rel})", "",
                        f"*Nota.* {_caption_note(b)}", ""]
            elif isinstance(b, AlertList):
                out += _markdown_alerts(b.alerts) + [""]
        return "\n".join(out).rstrip() + "\n"

    def write_markdown(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown(path.parent), encoding="utf-8")
        return path

    def write_tables(self, directory: str | Path) -> list[Path]:
        """Guarda cada tabla como CSV (UTF-8 con BOM, para abrirla en Excel)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for t in self.tables:
            p = directory / f"{t.name}.csv"
            t.data.to_csv(p, index=False, encoding="utf-8-sig")
            paths.append(p)
        return paths

    # --- PDF --------------------------------------------------------------------------------
    def write_pdf(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_pdf(self, path)
        return path


def _markdown_table(df: pd.DataFrame) -> list[str]:
    def cell(v: Any) -> str:
        return format_value(v).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(cell(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return [header, sep, *rows]


ALERT_LEVEL = {"alta": "Alta", "media": "Media", "info": "Informativa"}


def _alert_parts(a) -> dict:
    d = a.to_dict() if hasattr(a, "to_dict") else dict(a)
    d["nivel_txt"] = ALERT_LEVEL.get(d["nivel"], d["nivel"])
    return d


def _markdown_alerts(alerts: list) -> list[str]:
    if not alerts:
        return ["No se generaron alertas."]
    out = []
    for a in alerts:
        d = _alert_parts(a)
        out.append(f"- **{d['codigo']}** (prioridad {d['nivel_txt'].lower()}): {d['mensaje']} "
                   f"*Recomendación:* {d['recomendacion']}")
    return out


# --------------------------------------------------------------------------------------------
# Renderizado PDF con ReportLab (Platypus)
# --------------------------------------------------------------------------------------------
_FONTS_READY = False
FONT = "DejaVuSans"


def _register_fonts() -> None:
    """DejaVu Sans viene con matplotlib y cubre tildes y símbolos (κ, Δ, ±)."""
    global _FONTS_READY
    if _FONTS_READY:
        return
    import matplotlib
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    variants = {"": (0, 0), "-Bold": (1, 0), "-Oblique": (0, 1), "-BoldOblique": (1, 1)}
    for suffix, (bold, italic) in variants.items():
        pdfmetrics.registerFont(TTFont(FONT + suffix, str(ttf / f"DejaVuSans{suffix}.ttf")))
        addMapping(FONT, bold, italic, FONT + suffix)
    _FONTS_READY = True


def _md_inline(text: str) -> str:
    """Escapa el texto para ReportLab y traduce **negrita** y *cursiva* de una línea."""
    s = escape(text, quote=False)
    s = re.sub(r"`(.+?)`", r"\1", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*/])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return s


def _column_widths(df: pd.DataFrame, width: float, size: float = 8, pad: float = 14) -> list[float]:
    # pad: 6 pt de relleno a cada lado de la celda (valor por defecto de ReportLab) + 2 pt de holgura
    """Anchos de columna medidos con la fuente: ninguna palabra se parte y el espacio sobrante
    se reparte entre las columnas de texto largo (algoritmo habitual de tablas HTML)."""
    from reportlab.pdfbase.pdfmetrics import stringWidth

    if df.columns.empty:
        return [width]
    natural, minimum = [], []
    for col in df.columns:
        cells = [format_value(v) for v in df[col].head(300)]
        head_words = str(col).split() or [""]
        words = [w for c in cells for w in c.split()] or [""]
        min_w = max(max(stringWidth(w, FONT + "-Bold", size) for w in head_words),
                    max(stringWidth(w, FONT, size) for w in words)) + pad
        nat_w = max(stringWidth(str(col), FONT + "-Bold", size),
                    max((stringWidth(c, FONT, size) for c in cells), default=0)) + pad
        minimum.append(min(min_w, width * 0.5))
        natural.append(max(nat_w, minimum[-1]))
    if sum(natural) <= width:  # todo cabe en una línea: se agranda en proporción
        return [width * n / sum(natural) for n in natural]
    spare = max(width - sum(minimum), 0)
    extra = [n - m for n, m in zip(natural, minimum)]
    total_extra = sum(extra) or 1
    return [m + spare * e / total_extra for m, e in zip(minimum, extra)]


def _render_pdf(doc: AnnexDocument, path: Path) -> None:
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm, inch
    from reportlab.platypus import (
        Image,
        KeepTogether,
        SimpleDocTemplate,
        Spacer,
    )
    from reportlab.platypus import Paragraph as P
    from reportlab.platypus import Table as T
    from reportlab.platypus import TableStyle

    _register_fonts()
    margin = 2.5 * cm
    width = A4[0] - 2 * margin
    max_img_h = (A4[1] - 2 * margin) * 0.62

    base = ParagraphStyle("base", fontName=FONT, fontSize=10, leading=14, alignment=TA_LEFT, spaceAfter=6)
    styles = {
        "title": ParagraphStyle("title", parent=base, fontName=FONT + "-Bold", fontSize=15, leading=19, spaceAfter=12),
        1: ParagraphStyle("h1", parent=base, fontName=FONT + "-Bold", fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=6, keepWithNext=1),
        2: ParagraphStyle("h2", parent=base, fontName=FONT + "-Bold", fontSize=11, leading=14, spaceBefore=8, spaceAfter=4, keepWithNext=1),
        3: ParagraphStyle("h3", parent=base, fontName=FONT + "-BoldOblique", fontSize=10, leading=13, spaceBefore=6, spaceAfter=3, keepWithNext=1),
        "caption": ParagraphStyle("caption", parent=base, spaceBefore=6, spaceAfter=3),
        "note": ParagraphStyle("note", parent=base, fontSize=8.5, leading=11, spaceBefore=3, spaceAfter=10),
        "cell": ParagraphStyle("cell", parent=base, fontSize=8, leading=10, spaceAfter=0),
        "head": ParagraphStyle("head", parent=base, fontName=FONT + "-Bold", fontSize=8, leading=10, spaceAfter=0),
        "alert": ParagraphStyle("alert", parent=base, leftIndent=12, bulletIndent=2),
    }

    story: list = [P(_md_inline(doc.title), styles["title"])]
    for b in doc.blocks:
        if isinstance(b, Heading):
            story.append(P(_md_inline(b.text), styles[min(max(b.level, 1), 3)]))
        elif isinstance(b, Paragraph):
            story.append(P(_md_inline(b.text), base))
        elif isinstance(b, Table):
            caption = P(f"<b>Tabla {b.id}.</b> {_md_inline(_title(b.title))}", styles["caption"])
            data = [[P(_md_inline(format_value(c)), styles["head"]) for c in b.data.columns]]
            data += [[P(_md_inline(format_value(v)), styles["cell"]) for v in row] for row in b.data.itertuples(index=False)]
            table = T(data, colWidths=_column_widths(b.data, width), repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]))
            note = P(f"<i>Nota.</i> {_md_inline(_caption_note(b))}", styles["note"])
            if len(b.data) <= 25:  # tabla corta: título, tabla y nota en la misma página
                story.append(KeepTogether([caption, table, note]))
            else:  # tabla larga: se parte entre páginas repitiendo el encabezado
                story += [caption, table, note]
        elif isinstance(b, Figure):
            caption = P(f"<b>Figura {b.id}.</b> {_md_inline(_title(b.title))}", styles["caption"])
            with PILImage.open(b.path) as im:
                px_w, px_h = im.size
                dpi = (im.info.get("dpi") or (300, 300))[0] or 300
            w = min(width, px_w / dpi * inch)
            h = w * px_h / px_w
            if h > max_img_h:
                h, w = max_img_h, max_img_h * px_w / px_h
            img = Image(str(b.path), width=w, height=h, hAlign="LEFT")
            note = P(f"<i>Nota.</i> {_md_inline(_caption_note(b))}", styles["note"])
            story.append(KeepTogether([caption, img, note]))
        elif isinstance(b, AlertList):
            if not b.alerts:
                story.append(P("No se generaron alertas.", base))
            for a in b.alerts:
                d = _alert_parts(a)
                story.append(P(f"<b>{escape(d['codigo'])}</b> (prioridad {d['nivel_txt'].lower()}): "
                               f"{_md_inline(d['mensaje'])} <i>Recomendación:</i> {_md_inline(d['recomendacion'])}",
                               styles["alert"], bulletText="•"))
        if not isinstance(b, Heading):  # el título queda pegado (keepWithNext) a lo que sigue
            story.append(Spacer(1, 2))

    def _page_number(canvas, document):
        canvas.saveState()
        canvas.setFont(FONT, 8)
        label = f"{doc.letter}-{document.page}" if doc.letter else str(document.page)
        canvas.drawRightString(A4[0] - margin, 1.3 * cm, label)
        canvas.restoreState()

    pdf = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=margin, rightMargin=margin, topMargin=margin,
                            bottomMargin=margin, title=doc.title, author="Tesis UPAO 2026", invariant=True)
    pdf.build(story, onFirstPage=_page_number, onLaterPages=_page_number)

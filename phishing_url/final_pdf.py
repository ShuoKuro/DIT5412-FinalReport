from __future__ import annotations

import base64
import io
import textwrap
from pathlib import Path
from typing import Union
from xml.sax.saxutils import escape

import fitz
import nbformat
from bs4 import BeautifulSoup
from markdown import markdown
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#287D8E")
LIGHT = colors.HexColor("#F3F6F9")
CODE_BACKGROUND = colors.HexColor("#F6F8FA")
CODE_BORDER = colors.HexColor("#D8E1E8")


def _wrap_code_source(source: str, width: int = 88) -> str:
    wrapped_lines = []
    for line in source.expandtabs(4).splitlines():
        if len(line) <= width:
            wrapped_lines.append(line)
            continue
        indentation = line[: len(line) - len(line.lstrip())]
        wrapped_lines.extend(
            textwrap.wrap(
                line,
                width=width,
                subsequent_indent=indentation + "    ",
                break_long_words=True,
                break_on_hyphens=False,
            )
        )
    return "\n".join(wrapped_lines)


class CodeBlock(Preformatted):
    def __init__(self, source: str, style: ParagraphStyle):
        super().__init__(_wrap_code_source(source), style)
        self.padding = 6

    def wrap(self, available_width: float, available_height: float):
        self.width = available_width
        self.height = self.style.leading * len(self.lines) + 2 * self.padding
        return self.width, self.height

    def split(self, available_width: float, available_height: float):
        lines_that_fit = int(
            (available_height - 2 * self.padding) // self.style.leading
        )
        if lines_that_fit <= 0:
            return []
        first = "\n".join(self.lines[:lines_that_fit])
        second = "\n".join(self.lines[lines_that_fit:])
        return [CodeBlock(first, self.style), CodeBlock(second, self.style)]

    def draw(self):
        canvas = self.canv
        canvas.saveState()
        canvas.setFillColor(CODE_BACKGROUND)
        canvas.setStrokeColor(CODE_BORDER)
        canvas.setLineWidth(0.45)
        canvas.rect(0, 0, self.width, self.height, stroke=1, fill=1)
        canvas.setStrokeColor(BLUE)
        canvas.setLineWidth(1.6)
        canvas.line(0, 0, 0, self.height)
        canvas.setFillColor(self.style.textColor)
        text = canvas.beginText(
            self.padding + 2,
            self.height - self.padding - self.style.fontSize,
        )
        text.setFont(self.style.fontName, self.style.fontSize, self.style.leading)
        for line in self.lines:
            text.textLine(line)
        canvas.drawText(text)
        canvas.restoreState()


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=NAVY,
            spaceAfter=14,
        ),
        "h2": ParagraphStyle(
            "ReportH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=17,
            textColor=NAVY,
            spaceBefore=12,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "ReportH3",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=BLUE,
            spaceBefore=9,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.3,
            alignment=TA_JUSTIFY,
            spaceAfter=8,
            splitLongWords=True,
        ),
        "bullet": ParagraphStyle(
            "ReportBullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13,
            leftIndent=14,
            firstLineIndent=-8,
            spaceAfter=5,
        ),
        "code": ParagraphStyle(
            "ReportCode",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7,
            leading=9,
            textColor=colors.HexColor("#24292F"),
            spaceBefore=3,
            spaceAfter=9,
        ),
        "code_header": ParagraphStyle(
            "ReportCodeHeader",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=BLUE,
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "table": ParagraphStyle(
            "ReportTable",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7,
            leading=8.5,
            splitLongWords=True,
        ),
        "table_header": ParagraphStyle(
            "ReportTableHeader",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7,
            leading=8.5,
            textColor=colors.white,
            splitLongWords=True,
        ),
        "caption": ParagraphStyle(
            "ReportTableCaption",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10.5,
            textColor=NAVY,
            spaceAfter=4,
            keepWithNext=True,
        ),
    }


def _inline_html(element) -> str:
    html = element.decode_contents()
    replacements = {
        "<strong>": "<b>",
        "</strong>": "</b>",
        "<em>": "<i>",
        "</em>": "</i>",
        "<code>": '<font name="Courier">',
        "</code>": "</font>",
    }
    for old, new in replacements.items():
        html = html.replace(old, new)
    soup = BeautifulSoup(html, "html.parser")
    for link in soup.find_all("a"):
        link.unwrap()
    return str(soup)


def _markdown_flowables(text: str, styles: dict) -> list:
    rendered = markdown(text, extensions=["extra"])
    soup = BeautifulSoup(rendered, "html.parser")
    flowables = []
    for element in soup.find_all(recursive=False):
        if element.name in {"h1", "h2", "h3", "h4"}:
            style = styles["title"] if element.name == "h1" else styles["h2"] if element.name in {"h2", "h3"} else styles["h3"]
            flowables.append(CondPageBreak(55))
            flowables.append(Paragraph(_inline_html(element), style))
        elif element.name == "p":
            flowables.append(Paragraph(_inline_html(element), styles["body"]))
        elif element.name in {"ul", "ol"}:
            for index, item in enumerate(element.find_all("li", recursive=False), start=1):
                bullet = "•" if element.name == "ul" else "{}.".format(index)
                flowables.append(
                    Paragraph(_inline_html(item), styles["bullet"], bulletText=bullet)
                )
        elif element.name == "blockquote":
            flowables.append(Paragraph(_inline_html(element), styles["body"]))
    return flowables


def _table_flowables(html: str, available_width: float, styles: dict) -> list:
    soup = BeautifulSoup(html, "html.parser")
    source_table = soup.find("table")
    caption = source_table.find("caption")
    rows = []
    header_flags = []
    for row in source_table.find_all("tr"):
        cells = row.find_all(["th", "td"], recursive=False)
        rows.append([cell.get_text(" ", strip=True) for cell in cells])
        header_flags.append(row.find_parent("thead") is not None)
    if not rows:
        raise ValueError("HTML output did not contain a readable table.")
    column_count = max(len(row) for row in rows)
    rows = [row + [""] * (column_count - len(row)) for row in rows]
    weights = []
    for column in range(column_count):
        longest = max(len(row[column]) for row in rows)
        weights.append(float(min(max(longest + 2, 7), 30)))
    weight_total = sum(weights)
    widths = [available_width * weight / weight_total for weight in weights]
    font_size = 6.2 if column_count > 9 else 7
    body_style = ParagraphStyle("table_body_dynamic", parent=styles["table"], fontSize=font_size, leading=font_size + 1.5)
    header_style = ParagraphStyle("table_header_dynamic", parent=styles["table_header"], fontSize=font_size, leading=font_size + 1.5)
    data = []
    for row_index, row in enumerate(rows):
        is_header = header_flags[row_index] if row_index < len(header_flags) else row_index == 0
        data.append([
            Paragraph(escape(value), header_style if is_header else body_style)
            for value in row
        ])
    table = Table(data, colWidths=widths, repeatRows=1 if any(header_flags) else 0, hAlign="LEFT", splitByRow=1)
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#AAB4C0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    if any(header_flags):
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ]
        )
    table.setStyle(TableStyle(commands))
    content = []
    if caption is not None and caption.get_text(" ", strip=True):
        content.append(Paragraph(escape(caption.get_text(" ", strip=True)), styles["caption"]))
    content.append(table)
    data_row_count = len(rows) - int(any(header_flags))
    if data_row_count <= 22:
        return [Spacer(1, 5), KeepTogether(content), Spacer(1, 11)]
    return [Spacer(1, 5), *content, Spacer(1, 11)]


def _image_flowable(encoded: str, available_width: float) -> Image:
    content = base64.b64decode(encoded)
    with PILImage.open(io.BytesIO(content)) as image:
        width, height = image.size
    scale = min(available_width / width, 610 / height)
    result = Image(io.BytesIO(content), width=width * scale, height=height * scale)
    result.hAlign = "CENTER"
    return result


def _output_flowables(output: dict, available_width: float, styles: dict) -> list:
    if output.get("output_type") == "error":
        raise ValueError("Cannot export a Notebook containing an error output.")
    data = output.get("data", {})
    if "image/png" in data:
        return [Spacer(1, 5), _image_flowable(data["image/png"], available_width), Spacer(1, 10)]
    if "text/html" in data and "<table" in data["text/html"]:
        return _table_flowables(data["text/html"], available_width, styles)
    if output.get("output_type") == "stream":
        return []
    if "text/plain" in data:
        return [Preformatted(data["text/plain"], styles["code"])]
    return []


def _page_decorations(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#5B6672"))
    canvas.drawString(18 * mm, 287 * mm, "PhiUSIIL Phishing URL Detection — Integrated Report")
    canvas.drawRightString(192 * mm, 10 * mm, "Page {}".format(document.page))
    canvas.restoreState()


def export_notebook_pdf(
    notebook_path: Union[str, Path],
    pdf_path: Union[str, Path],
) -> int:
    notebook_path = Path(notebook_path).resolve()
    pdf_path = Path(pdf_path).resolve()
    notebook = nbformat.read(str(notebook_path), as_version=4)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=17 * mm,
        rightMargin=17 * mm,
        topMargin=18 * mm,
        bottomMargin=16 * mm,
        title="Phishing URL Detection: Integrated Analytical Report",
        author="DIT5412",
        subject="Full audit, EDA, K-means, and supervised classification",
    )
    styles = _styles()
    flowables = []
    code_cell_number = 0
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            flowables.extend(_markdown_flowables(cell.source, styles))
        elif cell.cell_type == "code":
            code_cell_number += 1
            flowables.append(
                Paragraph(
                    "Python Code Cell {}".format(code_cell_number),
                    styles["code_header"],
                )
            )
            flowables.append(CodeBlock(cell.source, styles["code"]))
            for output in cell.get("outputs", []):
                flowables.extend(_output_flowables(output, document.width, styles))
    if not flowables:
        raise ValueError("The executed Notebook has no exportable content.")
    document.build(flowables, onFirstPage=_page_decorations, onLaterPages=_page_decorations)
    with fitz.open(pdf_path) as pdf:
        return len(pdf)

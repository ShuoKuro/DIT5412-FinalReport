from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

NAVY = RGBColor(23, 54, 93)
BLUE = RGBColor(40, 125, 142)
RED = RGBColor(155, 44, 53)
DARK = RGBColor(35, 43, 52)
MUTED = RGBColor(91, 102, 114)
LIGHT = RGBColor(244, 247, 250)
WHITE = RGBColor(255, 255, 255)
BORDER = RGBColor(216, 226, 236)
DIVIDER = RGBColor(220, 227, 234)
DARK_CARD = RGBColor(33, 68, 112)
DARK_LABEL = RGBColor(214, 226, 238)
SKY = RGBColor(168, 216, 224)
HIGHLIGHT = RGBColor(230, 244, 246)
WARNING_FILL = RGBColor(253, 242, 242)
FONT = "Arial"


def new_presentation() -> Presentation:
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    presentation.core_properties.title = "Phishing URL Detection"
    presentation.core_properties.subject = (
        "Integrated audit, EDA, K-means, and supervised models"
    )
    presentation.core_properties.author = "DIT5412"
    return presentation


def _format_paragraph(
    paragraph,
    size: float,
    color: RGBColor,
    bold: bool = False,
    alignment=PP_ALIGN.LEFT,
) -> None:
    paragraph.font.name = FONT
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    paragraph.alignment = alignment


def add_slide(
    presentation: Presentation,
    title: str,
    number: int,
    total_slides: int = 19,
):
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = WHITE
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, presentation.slide_width, Inches(0.16)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    title_box = slide.shapes.add_textbox(
        Inches(0.55), Inches(0.34), Inches(12.23), Inches(0.58)
    )
    title_box.text_frame.margin_left = 0
    title_box.text_frame.margin_right = 0
    title_box.text_frame.margin_top = 0
    title_box.text_frame.margin_bottom = 0
    paragraph = title_box.text_frame.paragraphs[0]
    paragraph.text = title
    _format_paragraph(paragraph, 28, NAVY, bold=True)

    divider = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.55),
        Inches(7.02),
        Inches(12.23),
        Inches(0.015),
    )
    divider.fill.solid()
    divider.fill.fore_color.rgb = DIVIDER
    divider.line.fill.background()

    left_footer = slide.shapes.add_textbox(
        Inches(0.55), Inches(7.08), Inches(9.5), Inches(0.28)
    )
    left_frame = left_footer.text_frame
    left_frame.margin_left = 0
    left_frame.margin_right = 0
    left_frame.margin_top = 0
    left_frame.margin_bottom = 0
    left_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    left = left_frame.paragraphs[0]
    left.text = "DIT5412 — Data Science  |  Phishing URL Detection"
    _format_paragraph(left, 9.5, MUTED)

    right_footer = slide.shapes.add_textbox(
        Inches(11.4), Inches(7.08), Inches(1.38), Inches(0.28)
    )
    right_frame = right_footer.text_frame
    right_frame.margin_left = 0
    right_frame.margin_right = 0
    right_frame.margin_top = 0
    right_frame.margin_bottom = 0
    right_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    right = right_frame.paragraphs[0]
    right.text = "{} / {}".format(number, total_slides)
    _format_paragraph(right, 9.5, MUTED, alignment=PP_ALIGN.RIGHT)
    return slide


def add_cover_slide(presentation: Presentation):
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = NAVY
    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), presentation.slide_height
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = BLUE
    accent.line.fill.background()
    return slide


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    size: float = 18,
    color=DARK,
    bold: bool = False,
    alignment=PP_ALIGN.LEFT,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    _format_paragraph(paragraph, size, color, bold, alignment)
    return box


def add_bullets(
    slide,
    items: list,
    x: float,
    y: float,
    w: float,
    h: float,
    size: float = 18,
    color=DARK,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = Inches(0.06)
    frame.margin_top = 0
    frame.margin_bottom = 0
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = "• " + item
        _format_paragraph(paragraph, size, color)
        paragraph.space_after = Pt(9)
        paragraph.line_spacing = 1.05
    return box


def add_callout(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    fill=LIGHT,
    color=NAVY,
    size: float = 16,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = BORDER
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = Inches(0.14)
    frame.margin_right = Inches(0.14)
    frame.margin_top = Inches(0.08)
    frame.margin_bottom = Inches(0.08)
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    _format_paragraph(paragraph, size, color, bold=True, alignment=PP_ALIGN.CENTER)
    return shape


def add_kpi_card(
    slide,
    value: str,
    label: str,
    x: float,
    y: float,
    w: float,
    h: float,
    accent=BLUE,
    dark_bg: bool = False,
    value_size: float = 28,
    label_size: float = 13,
):
    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.07)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(x),
        Inches(y + 0.07),
        Inches(w),
        Inches(h - 0.07),
    )
    card.fill.solid()
    card.fill.fore_color.rgb = DARK_CARD if dark_bg else LIGHT
    card.line.color.rgb = BORDER
    frame = card.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = Inches(0.12)
    frame.margin_right = Inches(0.12)
    frame.margin_top = Inches(0.04)
    frame.margin_bottom = Inches(0.04)
    value_paragraph = frame.paragraphs[0]
    value_paragraph.text = str(value)
    _format_paragraph(
        value_paragraph,
        value_size,
        WHITE if dark_bg else accent,
        bold=True,
        alignment=PP_ALIGN.CENTER,
    )
    value_paragraph.space_after = Pt(3)
    label_paragraph = frame.add_paragraph()
    label_paragraph.text = label
    _format_paragraph(
        label_paragraph,
        label_size,
        DARK_LABEL if dark_bg else DARK,
        alignment=PP_ALIGN.CENTER,
    )
    return card


def add_info_card(
    slide,
    heading: str,
    body_lines: list,
    x: float,
    y: float,
    w: float,
    h: float,
    accent=BLUE,
    fill=LIGHT,
    heading_size: float = 15,
    body_size: float = 13.5,
):
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    card = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(x + 0.08),
        Inches(y),
        Inches(w - 0.08),
        Inches(h),
    )
    card.fill.solid()
    card.fill.fore_color.rgb = fill
    card.line.color.rgb = BORDER
    frame = card.text_frame
    frame.word_wrap = True
    frame.margin_left = Inches(0.18)
    frame.margin_right = Inches(0.16)
    frame.margin_top = Inches(0.12)
    frame.margin_bottom = Inches(0.1)
    heading_paragraph = frame.paragraphs[0]
    heading_paragraph.text = heading
    _format_paragraph(heading_paragraph, heading_size, accent, bold=True)
    heading_paragraph.space_after = Pt(6)
    for line in body_lines:
        paragraph = frame.add_paragraph()
        paragraph.text = line
        _format_paragraph(paragraph, body_size, DARK)
        paragraph.space_after = Pt(5)
        paragraph.line_spacing = 1.05
    return card


def add_banner(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    fill=NAVY,
    color=WHITE,
    size: float = 14.5,
    bold: bool = True,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = Inches(0.16)
    frame.margin_right = Inches(0.16)
    frame.margin_top = Inches(0.05)
    frame.margin_bottom = Inches(0.05)
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    _format_paragraph(paragraph, size, color, bold, PP_ALIGN.CENTER)
    paragraph.line_spacing = 1.0
    return shape


def add_image_contain(
    slide, path: Path, x: float, y: float, w: float, h: float
):
    path = Path(path)
    with Image.open(path) as image:
        pixel_width, pixel_height = image.size
    scale = min(w / pixel_width, h / pixel_height)
    width = pixel_width * scale
    height = pixel_height * scale
    left = x + (w - width) / 2
    top = y + (h - height) / 2
    return slide.shapes.add_picture(
        str(path), Inches(left), Inches(top), width=Inches(width), height=Inches(height)
    )


def add_table(
    slide,
    frame: pd.DataFrame,
    x: float,
    y: float,
    w: float,
    h: float,
    font_size: float = 13,
    left_cols: set | None = None,
    highlight_rows: set | None = None,
):
    left_cols = left_cols or set()
    highlight_rows = highlight_rows or set()
    rows, columns = len(frame) + 1, len(frame.columns)
    table = slide.shapes.add_table(
        rows, columns, Inches(x), Inches(y), Inches(w), Inches(h)
    ).table
    weights = [min(max(len(str(column)) + 2, 8), 24) for column in frame.columns]
    for row in frame.itertuples(index=False, name=None):
        for index, value in enumerate(row):
            weights[index] = min(max(weights[index], len(str(value)) + 2), 24)
    total = sum(weights)
    for index, weight in enumerate(weights):
        table.columns[index].width = Inches(w * weight / total)
    values = [frame.columns.tolist()] + frame.astype(str).values.tolist()
    for row_index, row in enumerate(values):
        highlighted = row_index - 1 in highlight_rows if row_index else False
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.text = str(value)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text_frame.word_wrap = True
            cell.fill.solid()
            if row_index == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlighted:
                cell.fill.fore_color.rgb = HIGHLIGHT
            else:
                cell.fill.fore_color.rgb = WHITE if row_index % 2 else LIGHT
            for paragraph in cell.text_frame.paragraphs:
                _format_paragraph(
                    paragraph,
                    font_size,
                    WHITE if row_index == 0 else NAVY if highlighted else DARK,
                    bold=row_index == 0 or highlighted,
                    alignment=(
                        PP_ALIGN.LEFT
                        if column_index in left_cols
                        else PP_ALIGN.CENTER
                    ),
                )
    return table


def add_process_boxes(
    slide,
    steps: list,
    x: float,
    y: float,
    total_width: float,
    height: float,
    size: float = 13,
):
    arrow_width = 0.34
    box_width = (total_width - arrow_width * (len(steps) - 1)) / len(steps)
    for index, step in enumerate(steps):
        left = x + index * (box_width + arrow_width)
        add_callout(
            slide,
            step,
            left,
            y,
            box_width,
            height,
            fill=LIGHT,
            color=NAVY,
            size=size,
        )
        if index < len(steps) - 1:
            add_text(
                slide,
                "→",
                left + box_width,
                y + height * 0.24,
                arrow_width,
                height * 0.5,
                size=20,
                color=BLUE,
                bold=True,
                alignment=PP_ALIGN.CENTER,
            )


def validate_presentation(presentation: Presentation) -> None:
    if len(presentation.slides) > 20:
        raise ValueError("Presentation exceeds 20 slides.")
    tolerance = 1000
    for slide_index, slide in enumerate(presentation.slides, start=1):
        shapes = list(slide.shapes)
        for shape in shapes:
            if shape.left < 0 or shape.top < 0:
                raise ValueError("Negative shape position on slide {}".format(slide_index))
            if shape.left + shape.width > presentation.slide_width + tolerance:
                raise ValueError("Shape exceeds slide width on slide {}".format(slide_index))
            if shape.top + shape.height > presentation.slide_height + tolerance:
                raise ValueError("Shape exceeds slide height on slide {}".format(slide_index))
        for first_index, first in enumerate(shapes):
            for second in shapes[first_index + 1:]:
                overlap_width = min(
                    first.left + first.width, second.left + second.width
                ) - max(first.left, second.left)
                overlap_height = min(
                    first.top + first.height, second.top + second.height
                ) - max(first.top, second.top)
                if overlap_width > tolerance and overlap_height > tolerance:
                    raise ValueError(
                        "Shapes overlap on slide {}: {} and {}".format(
                            slide_index, first.name, second.name
                        )
                    )

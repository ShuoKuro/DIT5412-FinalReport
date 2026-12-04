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
RED = RGBColor(193, 73, 83)
DARK = RGBColor(35, 43, 52)
MUTED = RGBColor(91, 102, 114)
LIGHT = RGBColor(243, 246, 249)
WHITE = RGBColor(255, 255, 255)


def new_presentation() -> Presentation:
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    presentation.core_properties.title = "Phishing URL Detection"
    presentation.core_properties.subject = "Integrated audit, EDA, K-means, and supervised models"
    presentation.core_properties.author = "DIT5412"
    return presentation


def add_slide(presentation: Presentation, title: str, number: int):
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = WHITE
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, presentation.slide_width, Inches(0.16))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    title_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.34), Inches(12.2), Inches(0.58))
    paragraph = title_box.text_frame.paragraphs[0]
    paragraph.text = title
    paragraph.font.name = "Aptos Display"
    paragraph.font.size = Pt(28)
    paragraph.font.bold = True
    paragraph.font.color.rgb = NAVY
    footer = slide.shapes.add_textbox(Inches(0.55), Inches(7.13), Inches(12.2), Inches(0.22))
    left = footer.text_frame.paragraphs[0]
    left.text = "DIT5412  |  Frozen PhiUSIIL analysis"
    left.font.size = Pt(9)
    left.font.color.rgb = MUTED
    right = footer.text_frame.add_paragraph()
    right.text = str(number)
    right.alignment = PP_ALIGN.RIGHT
    right.font.size = Pt(9)
    right.font.color.rgb = MUTED
    return slide


def add_text(slide, text: str, x: float, y: float, w: float, h: float, size: int = 18, color=DARK, bold: bool = False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    return box


def add_bullets(slide, items: list, x: float, y: float, w: float, h: float, size: int = 18, color=DARK):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_right = Inches(0.06)
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = "• " + item
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = color
        paragraph.space_after = Pt(10)
    return box


def add_callout(slide, text: str, x: float, y: float, w: float, h: float, fill=LIGHT, color=NAVY, size: int = 16):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = BLUE
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = Inches(0.14)
    frame.margin_right = Inches(0.14)
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = True
    paragraph.font.color.rgb = color
    paragraph.alignment = PP_ALIGN.CENTER
    return shape


def add_image_contain(slide, path: Path, x: float, y: float, w: float, h: float):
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


def add_table(slide, frame: pd.DataFrame, x: float, y: float, w: float, h: float, font_size: int = 12):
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
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.text = str(value)
            cell.margin_left = Inches(0.04)
            cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if row_index == 0 else WHITE if row_index % 2 else LIGHT
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = Pt(font_size)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = WHITE if row_index == 0 else DARK
                paragraph.alignment = PP_ALIGN.CENTER
    return table


def add_process_boxes(slide, steps: list, x: float, y: float, total_width: float, height: float, size: int = 13):
    arrow_width = 0.34
    box_width = (total_width - arrow_width * (len(steps) - 1)) / len(steps)
    for index, step in enumerate(steps):
        left = x + index * (box_width + arrow_width)
        add_callout(slide, step, left, y, box_width, height, fill=LIGHT, color=NAVY, size=size)
        if index < len(steps) - 1:
            add_text(slide, "→", left + box_width, y + height * 0.24, arrow_width, height * 0.5, size=20, color=BLUE, bold=True)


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

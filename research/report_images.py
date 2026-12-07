"""
Картинки с результатами сравнения в research/results/ (в репозиторий не попадают):
- frames.jpg — миниатюры всех кадров с рамками и итогом каждого детектора;
- detections.jpg — вырезки всех найденных рамок каждого детектора, чтобы видеть,
  что именно принято за человека (стволы деревьев и т.п.).
"""
import dataclasses
import pathlib
import typing

import cv2
import numpy
from PIL import Image, ImageDraw, ImageFont

from research.dataset import RESEARCH_DIR
from research.detectors import Box, Detector
from research.evaluation import EvaluatedFrame

RESULTS_DIR: typing.Final = RESEARCH_DIR / 'results'

_FONT_PATH: typing.Final = r'C:\Windows\Fonts\arial.ttf'
_FONT_SIZE: typing.Final = 24
_TITLE_FONT_SIZE: typing.Final = 34
_JPEG_QUALITY: typing.Final = 88

# цвета RGB (картинки собираются в Pillow)
_COLOR_CORRECT: typing.Final = (40, 200, 40)
_COLOR_ERROR: typing.Final = (255, 50, 50)
_COLOR_TEXT: typing.Final = (255, 255, 255)
_COLOR_BACKGROUND: typing.Final = (30, 30, 30)

# сетка миниатюр кадров
_THUMB_SIZE: typing.Final = (640, 360)
_THUMB_COLUMNS: typing.Final = 2
_CAPTION_HEIGHT: typing.Final = 110
# высота строки подписи под миниатюрой
_CAPTION_LINE_HEIGHT: typing.Final = 32
_GAP: typing.Final = 8
# ячейка сетки: миниатюра, подпись под ней и промежуток до следующей
_THUMB_CELL_WIDTH: typing.Final = _THUMB_SIZE[0] + _GAP
_THUMB_CELL_HEIGHT: typing.Final = _THUMB_SIZE[1] + _CAPTION_HEIGHT + _GAP
# шапка над сеткой с легендой
_HEADER_HEIGHT: typing.Final = 110
_SHEET_WIDTH: typing.Final = _THUMB_COLUMNS * _THUMB_CELL_WIDTH + _GAP
# сколько оценок рамок показывать в подписи под миниатюрой
_CAPTION_SCORES: typing.Final = 4

# вырезки рамок: по _CROP_COLUMNS в ряд, каждая вписывается в ячейку _CROP_CELL_SIZE
_CROP_COLUMNS: typing.Final = 5
_CROP_CELL_SIZE: typing.Final = (500, 750)
_CROP_CAPTION_HEIGHT: typing.Final = 44
# поле вокруг рамки при вырезке, доля размера рамки
_CROP_MARGIN: typing.Final = 0.15


@dataclasses.dataclass(frozen=True, slots=True)
class ReportPaths:
    """Пути к сохранённым картинкам."""
    frames: pathlib.Path
    detections: pathlib.Path


@dataclasses.dataclass(frozen=True, slots=True)
class Crop:
    """Вырезка рамки, готовая к вставке в ячейку, с подписью и её цветом."""
    image: Image.Image
    caption: str
    color: tuple[int, int, int]


@dataclasses.dataclass(frozen=True, slots=True)
class FoundBox:
    """Найденная рамка вместе с кадром, на котором она найдена."""
    evaluated_frame: EvaluatedFrame
    box: Box


@dataclasses.dataclass(frozen=True, slots=True)
class CropSection:
    """Раздел картинки с вырезками: заголовок (имя детектора) и его вырезки."""
    title: str
    crops: list[Crop]


def to_pil(image: numpy.ndarray) -> Image.Image:
    """Картинка OpenCV (BGR) -> Pillow (RGB)."""
    return Image.fromarray(numpy.ascontiguousarray(image[:, :, ::-1]))


def rows_count(items_count: int, columns: int) -> int:
    """Сколько строк сетки займут items_count элементов по columns в ряд."""
    return (items_count + columns - 1) // columns


def draw_frames_sheet(frames: list[EvaluatedFrame], detectors: list[Detector],
                      font: ImageFont.FreeTypeFont) -> Image.Image:
    """Сетка миниатюр кадров: рамки детекторов на кадре, под кадром разметка и итог каждого детектора."""
    rows = rows_count(len(frames), _THUMB_COLUMNS)
    sheet_height = _HEADER_HEIGHT + rows * _THUMB_CELL_HEIGHT + _GAP
    sheet = Image.new('RGB', (_SHEET_WIDTH, sheet_height), _COLOR_BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw_legend(draw, len(frames), detectors, font)
    for index, evaluated_frame in enumerate(frames):
        # кадры идут по строкам: слева направо, потом на следующую строку
        column = index % _THUMB_COLUMNS
        row = index // _THUMB_COLUMNS
        x = _GAP + column * _THUMB_CELL_WIDTH
        y = _HEADER_HEIGHT + row * _THUMB_CELL_HEIGHT
        draw_frame_cell(sheet, draw, x, y, evaluated_frame, detectors, font)
    return sheet


def draw_legend(draw: ImageDraw.ImageDraw, frames_count: int, detectors: list[Detector],
                font: ImageFont.FreeTypeFont):
    """Шапка над сеткой: число кадров и что означают цвета рамок и подписей."""
    legend_parts: list[str] = []
    for detector in detectors:
        legend_parts.append(f'{detector.name} — рамка {detector.color_name}')
    legend = '   '.join(legend_parts)
    text = (f'Кадров: {frames_count}.   {legend}.   Белая — область с человеком.\n'
            f'Зелёный — верно, красный — ошибка.')
    draw.text((_GAP, 15), text, font=font, fill=_COLOR_TEXT, spacing=12)


def draw_frame_cell(sheet: Image.Image, draw: ImageDraw.ImageDraw, x: int, y: int,
                    evaluated_frame: EvaluatedFrame, detectors: list[Detector], font: ImageFont.FreeTypeFont):
    """Ячейка сетки с левым верхним углом в (x, y): миниатюра кадра, а под ней подпись."""
    thumbnail = make_thumbnail(evaluated_frame, detectors)
    sheet.paste(thumbnail, (x, y))
    # кадр, на котором хоть один детектор ошибся, обводится красным
    if not frame_is_correct(evaluated_frame, detectors):
        draw.rectangle((x - 3, y - 3, x + _THUMB_SIZE[0] + 2, y + _THUMB_SIZE[1] + 2), outline=_COLOR_ERROR, width=3)
    caption_y = y + _THUMB_SIZE[1] + 6
    draw_frame_caption(draw, x, caption_y, evaluated_frame, detectors, font)


def make_thumbnail(evaluated_frame: EvaluatedFrame, detectors: list[Detector]) -> Image.Image:
    """Уменьшенный кадр: белым — размеченная область с человеком, цветом детектора — его рамки."""
    image = evaluated_frame.frame.image
    thumbnail = to_pil(cv2.resize(image, _THUMB_SIZE, interpolation=cv2.INTER_AREA))
    draw = ImageDraw.Draw(thumbnail)
    # во сколько раз миниатюра меньше кадра: на него умножаются координаты рамок
    coef = _THUMB_SIZE[0] / image.shape[1]

    area = evaluated_frame.frame.label.area
    if area is not None:
        draw.rectangle((area.x1 * coef, area.y1 * coef, area.x2 * coef, area.y2 * coef), outline=_COLOR_TEXT, width=1)

    for detector in detectors:
        for box in evaluated_frame.results[detector.name].boxes:
            draw.rectangle((box.x1 * coef, box.y1 * coef, box.x2 * coef, box.y2 * coef),
                           outline=detector.color, width=3)
    return thumbnail


def draw_frame_caption(draw: ImageDraw.ImageDraw, x: int, y: int, evaluated_frame: EvaluatedFrame,
                       detectors: list[Detector], font: ImageFont.FreeTypeFont):
    """Подпись под миниатюрой с (x, y): имя кадра и разметка, ниже по строке на каждый детектор."""
    frame = evaluated_frame.frame
    draw.text((x, y), f'{frame.frame_id}   разметка: {frame.label.label.text}', font=font, fill=_COLOR_TEXT)
    for line, detector in enumerate(detectors, start=1):
        color = _COLOR_CORRECT if evaluated_frame.is_correct(detector.name) else _COLOR_ERROR
        line_y = y + line * _CAPTION_LINE_HEIGHT
        draw.text((x, line_y), detector_caption(evaluated_frame, detector), font=font, fill=color)


def detector_caption(evaluated_frame: EvaluatedFrame, detector: Detector) -> str:
    """Строка подписи про детектор: его итог на кадре и лучшие оценки его рамок."""
    boxes = evaluated_frame.results[detector.name].boxes
    result = f'{detector.name}: {evaluated_frame.outcome(detector.name).text}'
    if boxes:
        scores: list[float] = []
        for box in boxes:
            scores.append(box.score)
        scores.sort(reverse=True)
        score_texts: list[str] = []
        for score in scores[:_CAPTION_SCORES]:
            score_texts.append(f'{score:.2f}')
        if len(scores) > _CAPTION_SCORES:
            score_texts.append('…')
        result += '   (' + ', '.join(score_texts) + ')'
    return result


def frame_is_correct(evaluated_frame: EvaluatedFrame, detectors: list[Detector]) -> bool:
    """Все детекторы ответили на кадре верно."""
    result = True
    for detector in detectors:
        if not evaluated_frame.is_correct(detector.name):
            result = False
    return result


def make_crop(evaluated_frame: EvaluatedFrame, box: Box) -> Crop:
    """Вырезка рамки с небольшим полем вокруг, вписанная в ячейку. Подпись — оценка рамки."""
    image = evaluated_frame.frame.image
    height, width = image.shape[:2]
    margin_x = round((box.x2 - box.x1) * _CROP_MARGIN)
    margin_y = round((box.y2 - box.y1) * _CROP_MARGIN)
    x1, y1 = max(0, box.x1 - margin_x), max(0, box.y1 - margin_y)
    x2, y2 = min(width, box.x2 + margin_x), min(height, box.y2 + margin_y)
    part = to_pil(image[y1:y2, x1:x2])
    scale = min(_CROP_CELL_SIZE[0] / part.width, _CROP_CELL_SIZE[1] / part.height)
    part = part.resize((max(1, round(part.width * scale)), max(1, round(part.height * scale))))
    # зелёный — рамка внутри размеченной области с человеком, красный — ложная
    color = _COLOR_CORRECT if evaluated_frame.box_is_correct(box) else _COLOR_ERROR
    return Crop(part, f'{box.score:.2f}', color)


def crop_section(frames: list[EvaluatedFrame], detector: Detector) -> CropSection:
    """
    Вырезки всех рамок детектора: сначала ложные (на кадре без людей или вне размеченной области),
    потом верные; внутри — по убыванию оценки.
    """
    wrong: list[FoundBox] = []
    correct: list[FoundBox] = []
    for evaluated_frame in frames:
        for box in evaluated_frame.results[detector.name].boxes:
            found = FoundBox(evaluated_frame, box)
            if evaluated_frame.box_is_correct(box):
                correct.append(found)
            else:
                wrong.append(found)
    wrong.sort(key=found_box_score, reverse=True)
    correct.sort(key=found_box_score, reverse=True)

    crops: list[Crop] = []
    for found in wrong + correct:
        crops.append(make_crop(found.evaluated_frame, found.box))
    return CropSection(detector.name, crops)


def found_box_score(found: FoundBox) -> float:
    """Ключ сортировки найденных рамок: оценка рамки."""
    return found.box.score


def draw_crops_sheet(frames: list[EvaluatedFrame], detectors: list[Detector],
                     title_font: ImageFont.FreeTypeFont) -> Image.Image:
    """Вырезки всех найденных рамок по _CROP_COLUMNS в ряд, отдельный раздел на каждый детектор."""
    cell_width = _CROP_CELL_SIZE[0] + _GAP
    cell_height = _CROP_CELL_SIZE[1] + _CROP_CAPTION_HEIGHT + _GAP
    title_height = 70
    sheet_width = _CROP_COLUMNS * cell_width + _GAP
    sections: list[CropSection] = []
    sheet_height = _GAP
    for detector in detectors:
        section = crop_section(frames, detector)
        sections.append(section)
        sheet_height += title_height + rows_count(len(section.crops), _CROP_COLUMNS) * cell_height + _GAP * 4

    sheet = Image.new('RGB', (sheet_width, sheet_height), _COLOR_BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    y = _GAP
    for section in sections:
        draw.text((_GAP, y + 10), section.title, font=title_font, fill=_COLOR_TEXT)
        y += title_height
        for index, crop in enumerate(section.crops):
            # вырезка по центру ячейки снизу, подпись под ней
            x = _GAP + (index % _CROP_COLUMNS) * cell_width
            cell_y = y + (index // _CROP_COLUMNS) * cell_height
            sheet.paste(crop.image, (x + (_CROP_CELL_SIZE[0] - crop.image.width) // 2,
                                     cell_y + _CROP_CELL_SIZE[1] - crop.image.height))
            draw.text((x + _CROP_CELL_SIZE[0] // 2, cell_y + _CROP_CELL_SIZE[1] + 6), crop.caption,
                      font=title_font, fill=crop.color, anchor='mt')
        y += rows_count(len(section.crops), _CROP_COLUMNS) * cell_height + _GAP * 4
    return sheet


def save_report_images(frames: list[EvaluatedFrame], detectors: list[Detector]) -> ReportPaths:
    """Рисует обе картинки и сохраняет их в RESULTS_DIR."""
    RESULTS_DIR.mkdir(exist_ok=True)
    font = ImageFont.truetype(_FONT_PATH, _FONT_SIZE)
    title_font = ImageFont.truetype(_FONT_PATH, _TITLE_FONT_SIZE)
    result = ReportPaths(RESULTS_DIR / 'frames.jpg', RESULTS_DIR / 'detections.jpg')
    draw_frames_sheet(frames, detectors, font).save(result.frames, quality=_JPEG_QUALITY)
    draw_crops_sheet(frames, detectors, title_font).save(result.detections, quality=_JPEG_QUALITY)
    return result

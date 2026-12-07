#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Сравнение поиска людей прежним HOG и нынешним YOLOX-s на размеченных кадрах камер.

Данные лежат рядом в репозитории: кадры research/frames/*.jpg (1920x1080, Git LFS)
и разметка research/labels.csv (person — на кадре есть человек, no_person — нет).
Кадры, по которым при разметке нельзя было решить, есть ли человек, в выборку не вошли.

Каждый кадр проверяется обоими детекторами. Кадр оценивается целиком, а не по рамкам:
программа тоже решает по кадру, попадёт ли он в файл с найденными объектами.
Ошибка — ложное срабатывание (нашёл человека на кадре без людей) или пропуск
(не нашёл на кадре с человеком).

Результат в research/results/ (в репозиторий не попадает):
- frames.jpg — миниатюры всех кадров с рамками и итогом каждого детектора;
- detections.jpg — вырезки всех найденных рамок каждого детектора, чтобы видеть,
  что именно принято за человека (стволы деревьев и т.п.).
В конце печатается число ошибок и верных ответов каждого детектора.

Запуск из корня проекта: venv\\Scripts\\python -m research.compare_detectors
"""
import csv
import dataclasses
import pathlib
import time
import typing

import cv2
import numpy
from PIL import Image, ImageDraw, ImageFont

from source.person_detection_model import PERSON_SCORE_THRESHOLD, person_model_path
from source.utils.yolox_onnx_detector import COCO_CLASS_NAMES, YoloxOnnxDetector

RESEARCH_DIR: typing.Final = pathlib.Path(__file__).parent
FRAMES_DIR: typing.Final = RESEARCH_DIR / 'frames'
LABELS_PATH: typing.Final = RESEARCH_DIR / 'labels.csv'
RESULTS_DIR: typing.Final = RESEARCH_DIR / 'results'

LABEL_PERSON: typing.Final = 'person'
LABEL_NO_PERSON: typing.Final = 'no_person'
_LABEL_NAMES: typing.Final = {LABEL_PERSON: 'есть человек', LABEL_NO_PERSON: 'нет человека'}

_FONT_PATH: typing.Final = r'C:\Windows\Fonts\arial.ttf'

# цвета RGB (картинки собираются в Pillow)
_COLOR_CORRECT: typing.Final = (40, 200, 40)
_COLOR_ERROR: typing.Final = (255, 50, 50)
_COLOR_TEXT: typing.Final = (255, 255, 255)
_COLOR_BACKGROUND: typing.Final = (30, 30, 30)

# сетка миниатюр кадров
_THUMB_SIZE: typing.Final = (640, 360)
_THUMB_COLUMNS: typing.Final = 6
_CAPTION_HEIGHT: typing.Final = 110
_GAP: typing.Final = 8

# вырезки рамок: по _CROP_COLUMNS в ряд, каждая вписывается в ячейку _CROP_CELL_SIZE
_CROP_COLUMNS: typing.Final = 5
_CROP_CELL_SIZE: typing.Final = (500, 750)
_CROP_CAPTION_HEIGHT: typing.Final = 44
# поле вокруг рамки при вырезке, доля размера рамки
_CROP_MARGIN: typing.Final = 0.15
_SHEET_WIDTH: typing.Final = _THUMB_COLUMNS * (_THUMB_SIZE[0] + _GAP) + _GAP


@dataclasses.dataclass(frozen=True, slots=True)
class Box:
    """Рамка найденного человека в координатах кадра и оценка уверенности."""
    x1: int
    y1: int
    x2: int
    y2: int
    score: float


class Detector(typing.Protocol):
    name: str
    # цвет рамок детектора на миниатюрах (RGB) и его название для легенды
    color: tuple[int, int, int]
    color_name: str

    def detect(self, frame: numpy.ndarray) -> list[Box]: ...


class HogDetector:
    """
    Прежний поиск людей программы (до перехода на YOLOX-s): cv2.HOGDescriptor
    с встроенной моделью пешеходов, кадр сжимается до 768x432, winStride=(8, 8),
    человеком считается рамка с весом выше 0.7.
    """

    name = 'HOG'
    color = (255, 0, 255)
    color_name = 'пурпурная'

    _WIDTH = 768
    _HEIGHT = 432
    _THRESHOLD = 0.7

    def __init__(self):
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: numpy.ndarray) -> list[Box]:
        coef = frame.shape[1] / self._WIDTH
        small = cv2.resize(frame, (self._WIDTH, self._HEIGHT))
        boxes, weights = self._hog.detectMultiScale(small, hitThreshold=0, winStride=(8, 8))
        result = [
            Box(round(x * coef), round(y * coef), round((x + w) * coef), round((y + h) * coef), float(weight))
            for (x, y, w, h), weight in zip(boxes, numpy.ravel(weights))
            if weight > self._THRESHOLD
        ]
        return result


class YoloxPersonDetector:
    """
    YOLOX-s так, как он работает в программе: та же модель models/yolox_s.onnx и тот же порог.
    Ищется только человек: разметка кадров — про людей, животные здесь не оцениваются.
    """

    name = 'YOLOX-s'
    color = (0, 220, 255)
    color_name = 'голубая'

    def __init__(self):
        person_class_id = COCO_CLASS_NAMES.index('person')
        self._detector = YoloxOnnxDetector(person_model_path(), frozenset({person_class_id}), PERSON_SCORE_THRESHOLD)

    def detect(self, frame: numpy.ndarray) -> list[Box]:
        result = [Box(d.x1, d.y1, d.x2, d.y2, d.score) for d in self._detector.detect(frame)]
        return result


@dataclasses.dataclass(frozen=True, slots=True)
class FrameResult:
    """Итог одного детектора на одном кадре."""
    boxes: list[Box]
    seconds: float

    @property
    def found(self) -> bool:
        return bool(self.boxes)


@dataclasses.dataclass(frozen=True, slots=True)
class LabeledFrame:
    frame_id: str
    label: str
    image: numpy.ndarray
    # имя детектора -> итог
    results: dict[str, FrameResult]

    def is_correct(self, detector_name: str) -> bool:
        return self.results[detector_name].found == (self.label == LABEL_PERSON)


def read_labels() -> dict[str, str]:
    """frame_id -> метка из labels.csv."""
    with open(LABELS_PATH, encoding='utf-8', newline='') as file:
        result = {row['frame_id']: row['label'] for row in csv.DictReader(file)}
    unknown = {label for label in result.values()} - set(_LABEL_NAMES)
    assert not unknown, f'неизвестные метки в {LABELS_PATH}: {unknown}'
    return result


def load_image(path: pathlib.Path) -> numpy.ndarray:
    """cv2.imread не открывает пути с кириллицей на Windows, поэтому читаем байты сами."""
    image = cv2.imdecode(numpy.frombuffer(path.read_bytes(), dtype=numpy.uint8), cv2.IMREAD_COLOR)
    assert image is not None, f'не читается кадр {path} (не скачан из Git LFS? нужен git lfs pull)'
    return image


def to_pil(image: numpy.ndarray) -> Image.Image:
    return Image.fromarray(numpy.ascontiguousarray(image[:, :, ::-1]))


def save_jpeg(image: Image.Image, path: pathlib.Path):
    image.save(path, quality=88)


def run_detectors(detectors: list[Detector]) -> list[LabeledFrame]:
    labels = read_labels()
    result: list[LabeledFrame] = []
    for number, (frame_id, label) in enumerate(sorted(labels.items()), start=1):
        image = load_image(FRAMES_DIR / f'{frame_id}.jpg')
        results: dict[str, FrameResult] = {}
        for detector in detectors:
            start = time.perf_counter()
            boxes = detector.detect(image)
            results[detector.name] = FrameResult(boxes, time.perf_counter() - start)
        result.append(LabeledFrame(frame_id, label, image, results))
        print(f'\r{number}/{len(labels)}', end='', flush=True)
    print()
    return result


def outcome_text(frame: LabeledFrame, detector_name: str) -> str:
    """Итог детектора на кадре словами: верно / ложное срабатывание / пропуск."""
    text = 'верно'
    if not frame.is_correct(detector_name):
        text = 'ошибка: ложное срабатывание' if frame.results[detector_name].found else 'ошибка: пропуск'
    return text


def draw_frames_sheet(frames: list[LabeledFrame], detectors: list[Detector], font: ImageFont.FreeTypeFont,
                      title_font: ImageFont.FreeTypeFont) -> Image.Image:
    """Сетка миниатюр кадров: рамки детекторов на кадре, под кадром разметка и итог каждого детектора."""
    cell_width = _THUMB_SIZE[0] + _GAP
    cell_height = _THUMB_SIZE[1] + _CAPTION_HEIGHT + _GAP
    header_height = 70
    rows = (len(frames) + _THUMB_COLUMNS - 1) // _THUMB_COLUMNS
    sheet = Image.new('RGB', (_SHEET_WIDTH, header_height + rows * cell_height + _GAP), _COLOR_BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    legend = '   '.join(f'{d.name} — рамка {d.color_name}' for d in detectors)
    draw.text((_GAP, 15), f'Кадров: {len(frames)}.   {legend}.   '
                          f'Зелёный — верно, красный — ошибка.', font=title_font, fill=_COLOR_TEXT)

    coef = _THUMB_SIZE[0] / frames[0].image.shape[1] if frames else 1.0
    for index, frame in enumerate(frames):
        x = _GAP + (index % _THUMB_COLUMNS) * cell_width
        y = header_height + (index // _THUMB_COLUMNS) * cell_height
        thumb = to_pil(cv2.resize(frame.image, _THUMB_SIZE, interpolation=cv2.INTER_AREA))
        thumb_draw = ImageDraw.Draw(thumb)
        for detector in detectors:
            for box in frame.results[detector.name].boxes:
                thumb_draw.rectangle(
                    (box.x1 * coef, box.y1 * coef, box.x2 * coef, box.y2 * coef), outline=detector.color, width=3)
        sheet.paste(thumb, (x, y))
        # кадр, на котором хоть один детектор ошибся, обводится красным
        if not all(frame.is_correct(d.name) for d in detectors):
            draw.rectangle((x - 3, y - 3, x + _THUMB_SIZE[0] + 2, y + _THUMB_SIZE[1] + 2),
                           outline=_COLOR_ERROR, width=3)

        text_y = y + _THUMB_SIZE[1] + 6
        draw.text((x, text_y), f'{frame.frame_id}   разметка: {_LABEL_NAMES[frame.label]}',
                  font=font, fill=_COLOR_TEXT)
        for line, detector in enumerate(detectors, start=1):
            color = _COLOR_CORRECT if frame.is_correct(detector.name) else _COLOR_ERROR
            boxes = frame.results[detector.name].boxes
            scores = ', '.join(f'{b.score:.2f}' for b in sorted(boxes, key=lambda b: -b.score)[:4])
            suffix = f'   ({scores}{", …" if len(boxes) > 4 else ""})' if boxes else ''
            draw.text((x, text_y + line * 32), f'{detector.name}: {outcome_text(frame, detector.name)}{suffix}',
                      font=font, fill=color)
    return sheet


@dataclasses.dataclass(frozen=True, slots=True)
class Crop:
    image: Image.Image
    caption: str
    color: tuple[int, int, int]


def make_crop(frame: LabeledFrame, box: Box) -> Crop:
    """Вырезка рамки с небольшим полем вокруг, вписанная в ячейку. Подпись — оценка рамки."""
    height, width = frame.image.shape[:2]
    margin_x = round((box.x2 - box.x1) * _CROP_MARGIN)
    margin_y = round((box.y2 - box.y1) * _CROP_MARGIN)
    x1, y1 = max(0, box.x1 - margin_x), max(0, box.y1 - margin_y)
    x2, y2 = min(width, box.x2 + margin_x), min(height, box.y2 + margin_y)
    part = to_pil(frame.image[y1:y2, x1:x2])
    scale = min(_CROP_CELL_SIZE[0] / part.width, _CROP_CELL_SIZE[1] / part.height)
    part = part.resize((max(1, round(part.width * scale)), max(1, round(part.height * scale))))
    # красный — рамка на кадре без людей (заведомо ложная), зелёный — на кадре с человеком
    color = _COLOR_ERROR if frame.label == LABEL_NO_PERSON else _COLOR_CORRECT
    return Crop(part, f'{box.score:.2f}', color)


def draw_crops_sheet(frames: list[LabeledFrame], detectors: list[Detector],
                     title_font: ImageFont.FreeTypeFont) -> Image.Image:
    """
    Вырезки всех найденных рамок по _CROP_COLUMNS в ряд, отдельный раздел на каждый детектор.
    Сначала рамки с кадров без людей (заведомо ложные), потом с кадров с человеком; внутри — по убыванию оценки.
    На кадре с человеком рамка может быть и ложной (дерево рядом с прохожим): это видно по вырезке.
    """
    cell_width = _CROP_CELL_SIZE[0] + _GAP
    cell_height = _CROP_CELL_SIZE[1] + _CROP_CAPTION_HEIGHT + _GAP
    title_height = 70
    sheet_width = _CROP_COLUMNS * cell_width + _GAP
    sections: list[tuple[str, list[Crop]]] = []
    sheet_height = _GAP
    for detector in detectors:
        items = [
            (frame.label == LABEL_PERSON, -box.score, make_crop(frame, box))
            for frame in frames for box in frame.results[detector.name].boxes
        ]
        items.sort(key=lambda item: item[:2])
        crops = [crop for _, _, crop in items]
        sections.append((detector.name, crops))
        sheet_height += title_height + (len(crops) + _CROP_COLUMNS - 1) // _CROP_COLUMNS * cell_height + _GAP * 4

    sheet = Image.new('RGB', (sheet_width, sheet_height), _COLOR_BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    y = _GAP
    for title, crops in sections:
        draw.text((_GAP, y + 10), title, font=title_font, fill=_COLOR_TEXT)
        y += title_height
        for index, crop in enumerate(crops):
            # вырезка по центру ячейки снизу, подпись под ней
            x = _GAP + (index % _CROP_COLUMNS) * cell_width
            cell_y = y + (index // _CROP_COLUMNS) * cell_height
            sheet.paste(crop.image, (x + (_CROP_CELL_SIZE[0] - crop.image.width) // 2,
                                     cell_y + _CROP_CELL_SIZE[1] - crop.image.height))
            draw.text((x + _CROP_CELL_SIZE[0] // 2, cell_y + _CROP_CELL_SIZE[1] + 6), crop.caption,
                      font=title_font, fill=crop.color, anchor='mt')
        y += (len(crops) + _CROP_COLUMNS - 1) // _CROP_COLUMNS * cell_height + _GAP * 4
    return sheet


def print_summary(frames: list[LabeledFrame], detectors: list[Detector]):
    with_person = sum(1 for f in frames if f.label == LABEL_PERSON)
    print(f'кадров: {len(frames)} (с человеком {with_person}, без людей {len(frames) - with_person})')
    for detector in detectors:
        errors = [f for f in frames if not f.is_correct(detector.name)]
        false_alarms = sum(1 for f in errors if f.label == LABEL_NO_PERSON)
        misses = len(errors) - false_alarms
        mean_ms = 1000 * numpy.mean([f.results[detector.name].seconds for f in frames])
        print(f'{detector.name:<8} ошибок {len(errors):>3} / правильно {len(frames) - len(errors):>3}'
              f'   (ложных срабатываний {false_alarms}, пропусков {misses}; {mean_ms:.0f} мс/кадр)')


def main():
    detectors: list[Detector] = [HogDetector(), YoloxPersonDetector()]
    frames = run_detectors(detectors)
    RESULTS_DIR.mkdir(exist_ok=True)
    font = ImageFont.truetype(_FONT_PATH, 24)
    title_font = ImageFont.truetype(_FONT_PATH, 34)
    frames_path = RESULTS_DIR / 'frames.jpg'
    crops_path = RESULTS_DIR / 'detections.jpg'
    save_jpeg(draw_frames_sheet(frames, detectors, font, title_font), frames_path)
    save_jpeg(draw_crops_sheet(frames, detectors, title_font), crops_path)
    print(f'кадры: {frames_path}')
    print(f'рамки: {crops_path}')
    print()
    print_summary(frames, detectors)


if __name__ == '__main__':
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Общее для исследовательских скриптов: пути, чтение кадров, файлы выборки и меток, надписи на кадре."""
import csv
import dataclasses
import pathlib
import typing

import cv2
import numpy
from PIL import Image, ImageDraw, ImageFont

from source.video_decoder import create_key_frame_reader

# записи камер: <RAW_DIR>/cam/<камера>/<файл>.h264
RAW_DIR = pathlib.Path(r'D:\Data\Анализ Камер\Raw_example')
# рабочий каталог исследования вне репозитория: модель, результаты прогона, кадры, видео
WORK_DIR = pathlib.Path(r'D:\Data\Анализ Камер\research')
MODEL_PATH = WORK_DIR / 'models' / 'yolox_s.onnx'
DETECTIONS_PATH = WORK_DIR / 'detections.json'
FRAMES_DIR = WORK_DIR / 'frames'
COMPARISON_VIDEO_PATH = WORK_DIR / 'comparison.mkv'

# выборка и метки небольшие, хранятся в репозитории рядом со скриптами
RESEARCH_DIR = pathlib.Path(__file__).parent
SAMPLE_PATH = RESEARCH_DIR / 'sample.csv'
LABELS_PATH = RESEARCH_DIR / 'labels.csv'

# как в боевых конфигах: каждый второй ключевой кадр (раз в 4 с), размер 1920x1080
KEY_FRAME_STEP = 2
FRAME_SIZE = (1920, 1080)

LABEL_PERSON = 'person'
LABEL_NO_PERSON = 'no_person'
LABEL_UNCLEAR = 'unclear'

_FONT_PATH = r'C:\Windows\Fonts\arial.ttf'


@dataclasses.dataclass
class SampleFrame:
    """Кадр выборки. Однозначно задаётся камерой, файлом и номером среди прочитанных кадров."""
    frame_id: str
    camera: str
    file: str
    index: int
    group: str


def make_frame_id(camera: str, file: str, index: int) -> str:
    return f'{camera}_{pathlib.Path(file).stem}_{index:05d}'


def video_files() -> list[tuple[str, pathlib.Path]]:
    """(камера, файл) всех записей по порядку."""
    result = [
        (camera_dir.name, path)
        for camera_dir in sorted((RAW_DIR / 'cam').iterdir()) if camera_dir.is_dir()
        for path in sorted(camera_dir.glob('*.h264'))
    ]
    return result


def read_frames(path: pathlib.Path) -> typing.Iterator[tuple[int, numpy.ndarray]]:
    """(номер, кадр) так же, как их читает программа."""
    with create_key_frame_reader(str(path), KEY_FRAME_STEP, FRAME_SIZE) as reader:
        index = 0
        frame = reader.read()
        while frame is not None:
            yield index, frame
            index += 1
            frame = reader.read()


def frame_path(frame_id: str) -> pathlib.Path:
    return FRAMES_DIR / f'{frame_id}.jpg'


def save_frame(frame_id: str, frame: numpy.ndarray):
    """cv2.imwrite не работает с кириллицей в пути на Windows, поэтому кодируем в память и пишем сами."""
    ok, data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    frame_path(frame_id).write_bytes(data.tobytes())


def load_frame(frame_id: str) -> numpy.ndarray:
    """Пара к save_frame: cv2.imread тоже не открывает пути с кириллицей."""
    data = numpy.frombuffer(frame_path(frame_id).read_bytes(), dtype=numpy.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def read_sample() -> list[SampleFrame]:
    with open(SAMPLE_PATH, encoding='utf-8', newline='') as file:
        result = [
            SampleFrame(row['frame_id'], row['camera'], row['file'], int(row['index']), row['group'])
            for row in csv.DictReader(file)
        ]
    return result


def write_sample(sample: list[SampleFrame]):
    with open(SAMPLE_PATH, 'w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['frame_id', 'camera', 'file', 'index', 'group'])
        for item in sample:
            writer.writerow([item.frame_id, item.camera, item.file, item.index, item.group])


def read_labels() -> dict[str, str]:
    """frame_id -> метка; если файла нет, пустой словарь."""
    result: dict[str, str] = {}
    if LABELS_PATH.exists():
        with open(LABELS_PATH, encoding='utf-8', newline='') as file:
            result = {row['frame_id']: row['label'] for row in csv.DictReader(file)}
    return result


def write_labels(labels: dict[str, str]):
    with open(LABELS_PATH, 'w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['frame_id', 'label'])
        for frame_id in sorted(labels):
            writer.writerow([frame_id, labels[frame_id]])


def draw_texts(
        frame: numpy.ndarray,
        texts: typing.Sequence[tuple[int, int, str, tuple[int, int, int]]],
        size: int = 40,
) -> numpy.ndarray:
    """
    Пишет на кадре BGR строки (x, y, текст, цвет BGR) на чёрной подложке.
    OpenCV кириллицу не выводит, поэтому через Pillow. Возвращает новый кадр.
    """
    font = ImageFont.truetype(_FONT_PATH, size)
    image = Image.fromarray(frame[:, :, ::-1])
    draw = ImageDraw.Draw(image)
    for x, y, text, (b, g, r) in texts:
        left, top, right, bottom = draw.textbbox((x, y), text, font=font)
        draw.rectangle((left - 8, top - 6, right + 8, bottom + 6), fill=(0, 0, 0))
        draw.text((x, y), text, font=font, fill=(r, g, b))
    return numpy.ascontiguousarray(numpy.asarray(image)[:, :, ::-1])

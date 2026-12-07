"""
Размеченные кадры камер: картинки research/frames/*.jpg (1920x1080, Git LFS) и разметка research/labels.csv.

В labels.csv у каждого кадра метка person (на кадре есть человек) или no_person (людей нет),
а у кадра с человеком ещё область person_area «x1 y1 x2 y2» — прямоугольник с запасом, в котором находятся люди.
Кадры, по которым при разметке нельзя было решить, есть ли человек, в выборку не вошли.
"""
import csv
import dataclasses
import enum
import pathlib
import typing

import cv2
import numpy

RESEARCH_DIR: typing.Final = pathlib.Path(__file__).parent
FRAMES_DIR: typing.Final = RESEARCH_DIR / 'frames'
LABELS_PATH: typing.Final = RESEARCH_DIR / 'labels.csv'


class Label(enum.StrEnum):
    """Метка кадра в labels.csv."""
    PERSON = 'person'
    NO_PERSON = 'no_person'

    @property
    def text(self) -> str:
        """Метка словами для подписи."""
        return _LABEL_TEXTS[self]


_LABEL_TEXTS: typing.Final = {Label.PERSON: 'есть', Label.NO_PERSON: 'нет'}


@dataclasses.dataclass(frozen=True, slots=True)
class Area:
    """Размеченная область кадра, в которой находятся люди (с запасом)."""
    x1: int
    y1: int
    x2: int
    y2: int


@dataclasses.dataclass(frozen=True, slots=True)
class FrameLabel:
    """Ручная разметка кадра: метка и, для кадра с человеком, область, где он находится."""
    label: Label
    area: Area | None


@dataclasses.dataclass(frozen=True, slots=True)
class DatasetFrame:
    """Размеченный кадр: имя файла без расширения, разметка и картинка (BGR)."""
    frame_id: str
    label: FrameLabel
    image: numpy.ndarray


def parse_area(text: str) -> Area | None:
    """Область из строки «x1 y1 x2 y2»; пустая строка — области нет."""
    result = None
    if text.strip():
        x1, y1, x2, y2 = (int(value) for value in text.split())
        assert x1 < x2 and y1 < y2, f'неверная область: {text}'
        result = Area(x1, y1, x2, y2)
    return result


def parse_label(frame_id: str, label_text: str, area_text: str) -> FrameLabel:
    """Разметка кадра из строки labels.csv. Область задаётся у кадров с человеком и только у них."""
    assert label_text in Label, f'{frame_id}: неизвестная метка {label_text}'
    label = Label(label_text)
    area = parse_area(area_text)
    has_area = area is not None
    is_person = label == Label.PERSON
    assert has_area == is_person, f'{frame_id}: область person_area задаётся у кадров с человеком и только у них'
    return FrameLabel(label, area)


def read_labels() -> dict[str, FrameLabel]:
    """frame_id -> разметка из labels.csv."""
    result: dict[str, FrameLabel] = {}
    with open(LABELS_PATH, encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            frame_id = row['frame_id']
            result[frame_id] = parse_label(frame_id, row['label'], row['person_area'])
    return result


def load_image(path: pathlib.Path) -> numpy.ndarray:
    """cv2.imread не открывает пути с кириллицей на Windows, поэтому читаем байты сами."""
    data = numpy.frombuffer(path.read_bytes(), dtype=numpy.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert image is not None, f'не читается кадр {path} (не скачан из Git LFS? нужен git lfs pull)'
    return image


def load_dataset() -> list[DatasetFrame]:
    """Все размеченные кадры с картинками, по порядку frame_id."""
    labels = read_labels()
    result: list[DatasetFrame] = []
    for frame_id in sorted(labels):
        image = load_image(FRAMES_DIR / f'{frame_id}.jpg')
        result.append(DatasetFrame(frame_id, labels[frame_id], image))
    return result

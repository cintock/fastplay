"""
Прогон детекторов по размеченным кадрам и оценка ответов.

Ответ детектора на кадре верный, если:
- на кадре без людей не найдено ни одной рамки;
- на кадре с человеком найдена хотя бы одна рамка и все рамки лежат строго внутри области person_area.
Ошибки: ложное срабатывание (рамка на кадре без людей), пропуск (на кадре с человеком рамок нет),
рамка мимо (на кадре с человеком есть рамка, вылезающая за область, например на дереве).
"""
import collections
import dataclasses
import enum
import time

import numpy

from research.dataset import Area, DatasetFrame, Label
from research.detectors import Box, Detector


class Outcome(enum.Enum):
    """Итог детектора на кадре; значение — текст для подписей и сводки."""
    CORRECT = 'верно'
    FALSE_ALARM = 'ложное срабатывание'
    MISS = 'пропуск'
    OUTSIDE = 'рамка мимо'

    @property
    def text(self) -> str:
        """Итог словами для подписи под кадром."""
        return self.value if self is Outcome.CORRECT else f'ошибка: {self.value}'


@dataclasses.dataclass(frozen=True, slots=True)
class FrameResult:
    """Ответ одного детектора на одном кадре и время поиска."""
    boxes: list[Box]
    seconds: float


@dataclasses.dataclass(frozen=True, slots=True)
class EvaluatedFrame:
    """Размеченный кадр и ответы всех детекторов на нём."""
    frame: DatasetFrame
    # имя детектора -> ответ
    results: dict[str, FrameResult]

    def box_is_correct(self, box: Box) -> bool:
        """Рамка верная, если на кадре есть человек и она лежит строго внутри размеченной области."""
        area = self.frame.label.area
        return area is not None and area_contains(area, box)

    def outcome(self, detector_name: str) -> Outcome:
        """Итог детектора на кадре."""
        boxes = self.results[detector_name].boxes
        result = Outcome.CORRECT
        if self.frame.label.label == Label.NO_PERSON:
            if boxes:
                result = Outcome.FALSE_ALARM
        elif not boxes:
            result = Outcome.MISS
        elif not all(self.box_is_correct(box) for box in boxes):
            result = Outcome.OUTSIDE
        return result

    def is_correct(self, detector_name: str) -> bool:
        return self.outcome(detector_name) == Outcome.CORRECT


def area_contains(area: Area, box: Box) -> bool:
    """Рамка лежит строго внутри области."""
    return area.x1 < box.x1 and area.y1 < box.y1 and box.x2 < area.x2 and box.y2 < area.y2


def run_detectors(frames: list[DatasetFrame], detectors: list[Detector]) -> list[EvaluatedFrame]:
    """Прогоняет каждый детектор по каждому кадру, засекая время; печатает ход работы."""
    result: list[EvaluatedFrame] = []
    for number, frame in enumerate(frames, start=1):
        results: dict[str, FrameResult] = {}
        for detector in detectors:
            start = time.perf_counter()
            boxes = detector.detect(frame.image)
            results[detector.name] = FrameResult(boxes, time.perf_counter() - start)
        result.append(EvaluatedFrame(frame, results))
        print(f'\r{number}/{len(frames)}', end='', flush=True)
    print()
    return result


def print_summary(frames: list[EvaluatedFrame], detectors: list[Detector]):
    """Печатает число кадров и итог каждого детектора: ошибки по видам и среднее время на кадр."""
    with_person = sum(1 for f in frames if f.frame.label.label == Label.PERSON)
    print(f'кадров: {len(frames)} (с человеком {with_person}, без людей {len(frames) - with_person})')
    for detector in detectors:
        outcomes = collections.Counter(f.outcome(detector.name) for f in frames)
        errors = len(frames) - outcomes[Outcome.CORRECT]
        mean_ms = 1000 * numpy.mean([f.results[detector.name].seconds for f in frames])
        print(f'{detector.name:<8} ошибок {errors:>3} / правильно {outcomes[Outcome.CORRECT]:>3}'
              f'   (ложных срабатываний {outcomes[Outcome.FALSE_ALARM]}, пропусков {outcomes[Outcome.MISS]}, '
              f'рамок мимо {outcomes[Outcome.OUTSIDE]}; {mean_ms:.0f} мс/кадр)')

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
        result = False
        if area is not None:
            result = area_contains(area, box)
        return result

    def outcome(self, detector_name: str) -> Outcome:
        """Итог детектора на кадре."""
        boxes = self.results[detector_name].boxes
        result = Outcome.CORRECT
        if self.frame.label.label == Label.NO_PERSON:
            if boxes:
                result = Outcome.FALSE_ALARM
        elif not boxes:
            result = Outcome.MISS
        else:
            for box in boxes:
                if not self.box_is_correct(box):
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
    frames_count = len(frames)
    for number, frame in enumerate(frames, start=1):
        results: dict[str, FrameResult] = {}
        for detector in detectors:
            start = time.perf_counter()
            boxes = detector.detect(frame.image)
            results[detector.name] = FrameResult(boxes, time.perf_counter() - start)
        result.append(EvaluatedFrame(frame, results))
        print(f'\r{number}/{frames_count}', end='', flush=True)
    print()
    return result


def print_summary(frames: list[EvaluatedFrame], detectors: list[Detector]):
    """Печатает число кадров и итог каждого детектора: ошибки по видам и среднее время на кадр."""
    frames_count = len(frames)
    with_person = 0
    for evaluated_frame in frames:
        if evaluated_frame.frame.label.label == Label.PERSON:
            with_person += 1
    without_person = frames_count - with_person
    print(f'кадров: {frames_count} (с человеком {with_person}, без людей {without_person})')

    for detector in detectors:
        # сколько раз встретился каждый итог и сколько всего секунд ушло на поиск
        outcomes: collections.Counter[Outcome] = collections.Counter()
        total_seconds = 0.0
        for evaluated_frame in frames:
            outcomes[evaluated_frame.outcome(detector.name)] += 1
            total_seconds += evaluated_frame.results[detector.name].seconds
        correct = outcomes[Outcome.CORRECT]
        false_alarms = outcomes[Outcome.FALSE_ALARM]
        misses = outcomes[Outcome.MISS]
        outside = outcomes[Outcome.OUTSIDE]
        errors = frames_count - correct
        mean_ms = 1000 * total_seconds / frames_count
        print(f'{detector.name:<8} ошибок {errors:>3} / правильно {correct:>3}'
              f'   (ложных срабатываний {false_alarms}, пропусков {misses}, '
              f'рамок мимо {outside}; {mean_ms:.0f} мс/кадр)')

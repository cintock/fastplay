"""Сравниваемые детекторы людей: прежний HOG программы и нынешний YOLOX-s, с общим интерфейсом Detector."""
import dataclasses
import typing

import cv2
import numpy

from source.person_detection_model import PERSON_SCORE_THRESHOLD, person_model_path
from source.utils.yolox_onnx_detector import COCO_CLASS_NAMES, YoloxOnnxDetector


@dataclasses.dataclass(frozen=True, slots=True)
class Box:
    """Рамка найденного человека в координатах кадра и оценка уверенности."""
    x1: int
    y1: int
    x2: int
    y2: int
    score: float


class Detector(typing.Protocol):
    """Интерфейс детектора людей. Детекторы наследуют его явно."""
    name: str
    # цвет рамок детектора на миниатюрах (RGB) и его название для легенды
    color: tuple[int, int, int]
    color_name: str

    def detect(self, frame: numpy.ndarray) -> list[Box]: ...


class HogDetector(Detector):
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
        # рамки и веса идут парами: вес weights[i] у рамки boxes[i];
        # веса приходят столбцом (N, 1), вытягиваем в строку
        weights = numpy.ravel(weights)
        objects_count = len(boxes)
        weights_count = len(weights)
        assert weights_count == objects_count, f'рамок {objects_count}, а весов {weights_count}'
        result: list[Box] = []
        for index in range(objects_count):
            weight = weights[index]
            if weight > self._THRESHOLD:
                x, y, w, h = boxes[index]
                result.append(Box(round(x * coef), round(y * coef), round((x + w) * coef), round((y + h) * coef),
                                  float(weight)))
        return result


class YoloxPersonDetector(Detector):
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
        result: list[Box] = []
        for detection in self._detector.detect(frame):
            result.append(Box(detection.x1, detection.y1, detection.x2, detection.y2, detection.score))
        return result

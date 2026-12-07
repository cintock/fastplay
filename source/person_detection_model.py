#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Модель, которой ищутся люди на кадрах: YOLOX-s (Megvii, лицензия Apache 2.0) в формате ONNX.

Выбрана вместо прежнего HOG (cv2.HOGDescriptor) по сравнению на записях камер (каталог research/):
HOG принимал стволы деревьев за людей и отправлял в файл с людьми больше половины кадров,
YOLOX-s — около 4%. Модель идёт в комплекте с программой: models/yolox_s.onnx.
"""
import pathlib
import typing

from source.app_errors import DetectorError
from source.utils.runtime import app_files_dir
from source.utils.yolox_onnx_detector import COCO_CLASS_NAMES, OnnxModelError, YoloxOnnxDetector

# Искомые классы COCO (названия как в COCO_CLASS_NAMES): человек и животные,
# которые могут оказаться у камер. Экзотические животные COCO (слон, медведь, зебра,
# жираф) не ищутся: их здесь не бывает, а ложные срабатывания от них возможны.
# В файл с распознаванием попадают кадры, на которых найден объект любого из этих классов.
# Каждому классу задан цвет рамки на кадре (BGR).
_DETECTED_CLASSES: typing.Final[dict[str, tuple[int, int, int]]] = {
    'person': (255, 255, 0),    # человек — голубой
    'bird':   (0, 255, 255),    # птица — жёлтый
    'cat':    (255, 0, 255),    # кошка — пурпурный
    'dog':    (0, 128, 255),    # собака — оранжевый
    'horse':  (0, 255, 0),      # лошадь — зелёный
    'sheep':  (255, 255, 255),  # овца — белый
    'cow':    (203, 192, 255),  # корова — розовый
}

# цвет рамки (BGR) по номеру класса COCO; опечатка в названии даёт ValueError при загрузке модуля
CLASS_COLORS: typing.Final[dict[int, tuple[int, int, int]]] = {
    COCO_CLASS_NAMES.index(name): color for name, color in _DETECTED_CLASSES.items()
}

# номера искомых классов COCO
DETECTED_CLASS_IDS: typing.Final = frozenset(CLASS_COLORS)

# Порог уверенности: на записях камер при 0.6 дерево попадало в файл с людьми
# примерно на 3 кадрах за 8 часов, а прохожие терялись редко. Выше — меньше ложных
# срабатываний, но больше пропущенных дальних людей. Согласован с пользователем.
PERSON_SCORE_THRESHOLD: typing.Final = 0.6


def person_model_path() -> pathlib.Path:
    """Путь к модели: models/ в корне проекта или среди файлов собранной программы."""
    return app_files_dir() / 'models' / 'yolox_s.onnx'


def create_person_detector() -> YoloxOnnxDetector:
    """Загружает модель поиска людей."""
    try:
        return YoloxOnnxDetector(person_model_path(), DETECTED_CLASS_IDS, PERSON_SCORE_THRESHOLD)
    except OnnxModelError as error:
        raise DetectorError(f'не загружается модель поиска людей: {error}') from error


def check_detector():
    """Проверяет до начала обработки, что модель поиска людей на месте и загружается."""
    create_person_detector()

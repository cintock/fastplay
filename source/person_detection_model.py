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
from source.utils.yolox_onnx_detector import OnnxModelError, YoloxOnnxDetector

# класс «человек» в наборе классов COCO, на котором обучена модель
_PERSON_CLASS_ID: typing.Final = 0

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
        return YoloxOnnxDetector(person_model_path(), _PERSON_CLASS_ID, PERSON_SCORE_THRESHOLD)
    except OnnxModelError as error:
        raise DetectorError(f'не загружается модель поиска людей: {error}') from error


def check_detector():
    """Проверяет до начала обработки, что модель поиска людей на месте и загружается."""
    create_person_detector()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Поиск объектов на кадре моделью YOLOX в формате ONNX (onnxruntime, процессор).

Универсальная утилита: о задачах и кодах завершения не знает, об ошибках загрузки
модели сообщает OnnxModelError.

Рассчитана на модели из официального релиза YOLOX (Megvii, Apache 2.0): квадратный вход,
классы COCO, выход — сырые предсказания сетки. Предобработка и раскодирование выхода
как в demo/ONNXRuntime/onnx_inference.py репозитория YOLOX: уменьшение с сохранением
пропорций, дополнение серым (114) справа и снизу, BGR без нормализации.
"""
import dataclasses
import pathlib
import typing

import cv2
import numpy
import onnxruntime


# Названия 80 классов COCO по порядку номеров, на которых обучены модели YOLOX
COCO_CLASS_NAMES: typing.Final = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush',
)


class OnnxModelError(Exception):
    """Модель не найдена или не загружается."""


@dataclasses.dataclass(frozen=True)
class Detection:
    """
    Найденный объект: рамка (x1, y1, x2, y2) в координатах исходного кадра,
    оценка уверенности 0..1 и номер класса COCO (0 — человек).
    """
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    class_id: int


class YoloxOnnxDetector:
    """Ищет на кадре BGR объекты заданных классов COCO с оценкой выше порога."""

    _STRIDES = (8, 16, 32)
    _NMS_THRESHOLD = 0.45
    # уровень журнала onnxruntime: 3 — только ошибки
    _LOG_SEVERITY_ERROR = 3

    def __init__(self, model_path: pathlib.Path, class_ids: frozenset[int], score_threshold: float):
        """
        :param model_path: файл модели .onnx
        :param class_ids: номера искомых классов COCO (0 — человек), хотя бы один
        :param score_threshold: объекты с оценкой не выше порога не возвращаются
        """
        assert class_ids, 'не задано ни одного класса'
        assert all(0 <= class_id < len(COCO_CLASS_NAMES) for class_id in class_ids)
        assert 0.0 < score_threshold < 1.0
        if not model_path.is_file():
            raise OnnxModelError(f'файл модели не найден: {model_path}')
        options = onnxruntime.SessionOptions()
        options.log_severity_level = self._LOG_SEVERITY_ERROR
        try:
            self._session = onnxruntime.InferenceSession(
                str(model_path), options, providers=['CPUExecutionProvider'])
        except Exception as error:
            # onnxruntime бросает свои исключения разных типов без общего предка
            raise OnnxModelError(f'модель не загружается ({model_path}): {error}') from error
        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        # вход модели: (1, 3, высота, ширина), у моделей YOLOX он квадратный
        self._input_size = int(model_input.shape[2])
        # искомые классы по возрастанию: столбец i оценок соответствует классу self._class_ids[i]
        self._class_ids = numpy.array(sorted(class_ids))
        self._score_threshold = score_threshold
        self._grids, self._expanded_strides = self._make_grids()

    def _make_grids(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Координаты ячеек сетки и их шаг для раскодирования выхода модели."""
        grids = []
        strides = []
        for stride in self._STRIDES:
            size = self._input_size // stride
            xv, yv = numpy.meshgrid(numpy.arange(size), numpy.arange(size))
            grids.append(numpy.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(numpy.full((size * size, 1), stride))
        return numpy.concatenate(grids).astype(numpy.float32), numpy.concatenate(strides).astype(numpy.float32)

    def detect(self, frame: numpy.ndarray) -> list[Detection]:
        """
        :param frame: кадр BGR (высота, ширина, 3), uint8
        :return: найденные объекты, после подавления пересекающихся рамок (NMS)
        """
        ratio = min(self._input_size / frame.shape[0], self._input_size / frame.shape[1])
        resized = cv2.resize(
            frame, (round(frame.shape[1] * ratio), round(frame.shape[0] * ratio)), interpolation=cv2.INTER_LINEAR)
        padded = numpy.full((self._input_size, self._input_size, 3), 114, dtype=numpy.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        blob = numpy.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=numpy.float32)

        output = self._session.run(None, {self._input_name: blob})[0][0]
        centers = (output[:, :2] + self._grids) * self._expanded_strides
        sizes = numpy.exp(output[:, 2:4]) * self._expanded_strides
        # оценка объекта = уверенность, что в ячейке объект, умноженная на вероятность класса;
        # для каждой ячейки берётся самый вероятный из искомых классов
        class_scores = output[:, 4:5] * output[:, 5 + self._class_ids]
        best = numpy.argmax(class_scores, axis=1)
        scores = class_scores[numpy.arange(len(best)), best]
        class_ids = self._class_ids[best]

        keep = scores > self._score_threshold
        centers, sizes, scores, class_ids = centers[keep], sizes[keep], scores[keep], class_ids[keep]
        # рамки (x, y, ширина, высота) в координатах исходного кадра
        boxes = numpy.concatenate((centers - sizes / 2, sizes), axis=1) / ratio
        # пересекающиеся рамки подавляются только внутри одного класса
        indices = cv2.dnn.NMSBoxesBatched(
            boxes.tolist(), scores.tolist(), class_ids.tolist(), self._score_threshold, self._NMS_THRESHOLD)
        height, width = frame.shape[:2]
        # рамка у края может немного выходить за кадр: обрезаем по его границам
        result = [
            Detection(
                min(max(round(boxes[i, 0]), 0), width), min(max(round(boxes[i, 1]), 0), height),
                min(max(round(boxes[i, 0] + boxes[i, 2]), 0), width),
                min(max(round(boxes[i, 1] + boxes[i, 3]), 0), height),
                float(scores[i]),
                int(class_ids[i]),
            )
            for i in numpy.ravel(indices)
        ]
        return result

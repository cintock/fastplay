#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Детекторы людей для сравнения: HOG (как сейчас в программе) и YOLOX-s (ONNX через onnxruntime).

Оба получают кадр BGR 1920x1080 и возвращают рамки в координатах этого кадра
с оценкой уверенности. Порог отсечения применяет вызывающий код, чтобы его
можно было подбирать без повторного прогона.
"""
import dataclasses
import pathlib

import cv2
import numpy
import onnxruntime


@dataclasses.dataclass
class Detection:
    """Найденный человек: рамка (x1, y1, x2, y2) в координатах исходного кадра и оценка."""
    x1: int
    y1: int
    x2: int
    y2: int
    score: float


class HogDetector:
    """
    Повторяет поиск из source/object_detector.py: кадр сжимается до 768x432,
    detectMultiScale с hitThreshold=0 и winStride=(8, 8). Порог 0.7 программы здесь не применяется.
    """

    PRODUCTION_THRESHOLD = 0.7

    _WIDTH = 768
    _HEIGHT = 432

    def __init__(self):
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: numpy.ndarray) -> list[Detection]:
        coef = frame.shape[1] / self._WIDTH
        small = cv2.resize(frame, (self._WIDTH, self._HEIGHT))
        boxes, weights = self._hog.detectMultiScale(small, hitThreshold=0, winStride=(8, 8))
        result = [
            Detection(
                round(x * coef), round(y * coef), round((x + w) * coef), round((y + h) * coef),
                float(weight),
            )
            for (x, y, w, h), weight in zip(boxes, numpy.ravel(weights))
        ]
        return result


class YoloxDetector:
    """
    YOLOX-s из официального релиза Megvii (0.1.1rc0, вход 640x640, классы COCO).

    Предобработка как в demo/ONNXRuntime/onnx_inference.py репозитория YOLOX:
    уменьшение с сохранением пропорций, дополнение серым (114) справа и снизу, BGR без нормализации.
    Выход модели — сырые предсказания сетки, их раскодирование тоже оттуда.
    """

    _INPUT_SIZE = 640
    _STRIDES = (8, 16, 32)
    _PERSON_CLASS = 0
    # ниже этой оценки рамки не сохраняем вовсе
    _MIN_SCORE = 0.1
    _NMS_THRESHOLD = 0.45

    def __init__(self, model_path: pathlib.Path):
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self._session = onnxruntime.InferenceSession(
            str(model_path), options, providers=['CPUExecutionProvider'])
        self._input_name = self._session.get_inputs()[0].name
        self._grids, self._expanded_strides = self._make_grids()

    def _make_grids(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        grids = []
        strides = []
        for stride in self._STRIDES:
            size = self._INPUT_SIZE // stride
            xv, yv = numpy.meshgrid(numpy.arange(size), numpy.arange(size))
            grids.append(numpy.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(numpy.full((size * size, 1), stride))
        return numpy.concatenate(grids).astype(numpy.float32), numpy.concatenate(strides).astype(numpy.float32)

    def detect(self, frame: numpy.ndarray) -> list[Detection]:
        ratio = min(self._INPUT_SIZE / frame.shape[0], self._INPUT_SIZE / frame.shape[1])
        resized = cv2.resize(
            frame, (round(frame.shape[1] * ratio), round(frame.shape[0] * ratio)), interpolation=cv2.INTER_LINEAR)
        padded = numpy.full((self._INPUT_SIZE, self._INPUT_SIZE, 3), 114, dtype=numpy.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        blob = numpy.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=numpy.float32)

        output = self._session.run(None, {self._input_name: blob})[0][0]
        centers = (output[:, :2] + self._grids) * self._expanded_strides
        sizes = numpy.exp(output[:, 2:4]) * self._expanded_strides
        scores = output[:, 4] * output[:, 5 + self._PERSON_CLASS]

        keep = scores >= self._MIN_SCORE
        centers, sizes, scores = centers[keep], sizes[keep], scores[keep]
        # рамки в координатах исходного кадра: (x, y, w, h) для NMS
        boxes = numpy.concatenate((centers - sizes / 2, sizes), axis=1) / ratio
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self._MIN_SCORE, self._NMS_THRESHOLD)
        result = [
            Detection(
                round(boxes[i, 0]), round(boxes[i, 1]),
                round(boxes[i, 0] + boxes[i, 2]), round(boxes[i, 1] + boxes[i, 3]),
                float(scores[i]),
            )
            for i in numpy.ravel(indices)
        ]
        return result

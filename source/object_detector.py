#!/usr/bin/env python
# -*- coding: utf-8 -*-
import typing

import cv2
import numpy

from source.person_detection_model import CLASS_COLORS, create_person_detector
from source.utils.ffmpeg_video_writer import FfmpegVideoWriter
from source.utils.preview_window import show_preview
from source.utils.yolox_onnx_detector import COCO_CLASS_NAMES, YoloxOnnxDetector
from source.video_encoder import create_video_writer


class ObjectDetector:
    # какую часть выходного кадра будет занимать изображение
    _IMAGE_COEF_FULL_FRAME = 0.9

    _NUMPY_ARR_WIDTH_INDEX = 1
    _NUMPY_ARR_HEIGHT_INDEX = 0

    def __init__(self, show_windows: bool):
        """:param show_windows: показывать окна с кадрами, на которых найдены люди"""
        assert isinstance(show_windows, bool)
        self._show_windows = show_windows

        # ширина и высота только изображения (на полном выходном кадре)
        self._output_only_image_width: typing.Optional[int] = None
        self._output_only_image_height: typing.Optional[int] = None

        # ширина области с левой стороны от изображения на полном выходном кадре
        self._left_shift_width: typing.Optional[int] = None

        # высота верхней панели на полном выходном кадре (расстояние до изображения сверху)
        self._top_panel_height: typing.Optional[int] = None

        # объект, который ищет людей на кадре
        self._detector: typing.Optional[YoloxOnnxDetector] = None

        # имя выходного видеофайла
        self._output_filename: typing.Optional[str] = None

        # объект, записывающий в выходной видеофайл
        self._out_video: typing.Optional[FfmpegVideoWriter] = None

        # высота и ширина полного выходного кадра, а также высота и
        # ширина входного изображения (они принимаются одинаковыми)
        self._full_frame_width: typing.Optional[int] = None
        self._full_frame_height: typing.Optional[int] = None

    def set_output_filename(self, name: str):
        assert isinstance(name, str)
        self._output_filename = name

    def begin_detection(self, frame_width: int, frame_height: int):
        """
        Перед началом распознавания нужно указать ширину и высоту входного кадра.
        Эта высота и ширина также будет высотой и шириной полного выходного кадра
        :param frame_width:
        :param frame_height:
        :return:
        """
        assert isinstance(frame_width, int)
        assert isinstance(frame_height, int)

        if self._output_filename is None:
            raise Exception('Output filename is not defined')

        self._full_frame_width = frame_width
        self._full_frame_height = frame_height
        self._out_video = create_video_writer(
            self._output_filename, 2.0, (self._full_frame_width, self._full_frame_height))

        self._output_only_image_height = round(self._full_frame_height * self._IMAGE_COEF_FULL_FRAME)
        self._output_only_image_width = round(self._full_frame_width * self._IMAGE_COEF_FULL_FRAME)
        left_right_side_width = self._full_frame_width - self._output_only_image_width

        self._top_panel_height: int = self._full_frame_height - self._output_only_image_height
        self._left_shift_width: int = round(float(left_right_side_width) / 2.0)

        self._detector = create_person_detector()

    def process_frame(self, input_frame: numpy.ndarray):
        """
        Распознать кадр, и поместить результат распознавания (если есть объекты) в результирующий видеофайл.
        :param input_frame: трехмерный массив, представляющий двумерный кадр (высота, ширина, цвет в BGR)
        """
        assert len(input_frame.shape) == 3
        if (
            input_frame.shape[self._NUMPY_ARR_WIDTH_INDEX] != self._full_frame_width or
            input_frame.shape[self._NUMPY_ARR_HEIGHT_INDEX] != self._full_frame_height
        ):
            raise Exception('Размер обрабатываемого кадра не соответствует')

        # рамки найденных объектов в координатах входного кадра, уже с оценкой выше порога
        detections = self._detector.detect(input_frame)

        output_frame = numpy.zeros(shape=input_frame.shape, dtype=input_frame.dtype)
        output_frame_image = cv2.resize(
            input_frame,
            (self._output_only_image_width, self._output_only_image_height),
        )

        # поместим на результирующий кадр уменьшенное изображение
        output_frame[
            # верхняя панель занимает место сверху, поэтому отступаем от нее
            self._top_panel_height:self._full_frame_height,

            # левая область и правая область обрамляют изображение посередине
            self._left_shift_width:self._full_frame_width - self._left_shift_width
        ] = output_frame_image

        for detection in detections:
            # переход от координат исходного изображения к координатам выходного кадра
            x1, y1 = self._coord_image_to_full_frame(detection.x1, detection.y1)
            x2, y2 = self._coord_image_to_full_frame(detection.x2, detection.y2)
            class_name = self._class_name(detection.class_id)
            label = f'{class_name} {detection.score:.2f}'
            self._draw_object_zone(output_frame, label, x1, y1, x2, y2, CLASS_COLORS[detection.class_id])

        # кадр попадает в выходной файл, если на нём найден хотя бы один объект
        if detections:
            if self._show_windows:
                show_preview('detection', output_frame)
            self._out_video.write(output_frame)

    def end_detection(self):
        self._out_video.release()

    @staticmethod
    def _class_name(class_id: int) -> str:
        """Название класса COCO, для неизвестного кода — сам код."""
        name = str(class_id)
        if 0 <= class_id < len(COCO_CLASS_NAMES):
            name = COCO_CLASS_NAMES[class_id]
        return name

    def _coord_image_to_full_frame(self, x: int, y: int) -> typing.Tuple[int, int]:
        """
        Переход от координат исходного изображения к координатам выходного кадра.
        :param x: значение x
        :param y: значение y
        :return: (x, y)
        """
        x_full = round((x * self._IMAGE_COEF_FULL_FRAME) + self._left_shift_width)
        y_full = round((y * self._IMAGE_COEF_FULL_FRAME) + self._top_panel_height)
        return x_full, y_full

    def _draw_rectangle(
        self,
        frame: numpy.ndarray,
        x1: int,
        y1: int,
        width: int,
        height: int,
        color: tuple = (255, 255, 0),
    ):
        assert isinstance(x1, int)
        assert isinstance(y1, int)
        assert isinstance(width, int)
        assert isinstance(height, int)
        x2 = x1 + width
        y2 = y1 + height
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

    def _draw_object_zone(
            self,
            frame: numpy.ndarray,
            label: typing.Optional[str],
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            color: tuple = (255, 255, 0)
    ):
        assert isinstance(frame, numpy.ndarray)
        assert isinstance(label, str) or label is None
        assert isinstance(x1, int)
        assert isinstance(y1, int)
        assert isinstance(x2, int)
        assert isinstance(y2, int)
        assert x1 <= x2
        assert y1 <= y2

        w = x2 - x1
        h = y2 - y1
        self._draw_rectangle(frame, x1, y1, w, h, color)

        if label is not None:
            text_x1 = x1
            text_y1 = y1 - 10
            self._print_text(frame, text_x1, text_y1, label, color)

    def _print_text(self, frame: numpy.ndarray, x: int, y: int, text: str, color: tuple = (0, 0, 255)):
        assert isinstance(frame, numpy.ndarray)
        assert isinstance(x, int)
        assert isinstance(y, int)
        assert isinstance(text, str)

        (width, height), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            thickness=2
        )
        # надпись у правого края сдвигаем влево, чтобы она не выходила за кадр
        x = max(min(x, frame.shape[self._NUMPY_ARR_WIDTH_INDEX] - width - 7), 7)
        x2 = x + width
        y2 = y - height

        cv2.rectangle(
            frame,
            (x - 7, y + 4),
            (x2 + 7, y2 - 4),
            color=(0, 0, 0),
            thickness=-1
        )

        cv2.putText(
            frame,
            text,
            (x, y),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            color=color,
            thickness=2
        )

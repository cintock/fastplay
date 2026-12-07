#!/usr/bin/env python
# -*- coding: utf-8 -*-
import cv2
import numpy

# Наибольший размер окна просмотра: два окна рядом помещаются на экран Full HD (1920x1080)
PREVIEW_MAX_WIDTH = 960
PREVIEW_MAX_HEIGHT = 540


def show_preview(
        window_name: str,
        frame: numpy.ndarray,
        max_width: int = PREVIEW_MAX_WIDTH,
        max_height: int = PREVIEW_MAX_HEIGHT,
) -> None:
    """
    Показывает кадр в окне, уменьшив его с сохранением пропорций, чтобы он поместился
    в max_width x max_height. Маленький кадр показывается как есть, без увеличения.
    Сам кадр не изменяется.
    """
    assert isinstance(window_name, str)
    assert isinstance(frame, numpy.ndarray)
    assert max_width > 0 and max_height > 0
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height)
    shown = frame
    if scale < 1.0:
        shown = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    cv2.imshow(window_name, shown)

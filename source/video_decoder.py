#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Чтение входных видео камер (пара к video_encoder.py).

ffmpeg декодирует только ключевые кадры и отдаёт каждый N-й из них, уже приведённый
к размеру выходного видео. Остальные кадры не декодируются вовсе: по замерам на записях
камер обработка от этого примерно в 3 раза быстрее, чем при чтении всех кадров через OpenCV.
Ключевой кадр к тому же всегда целый, без артефактов, которые бывают на промежуточных кадрах.
"""
import typing

from source.app_errors import EncoderError
from source.utils.ffmpeg_video_reader import FfmpegVideoReader
from source.utils.ffmpeg_video_writer import FfmpegError
from source.video_encoder import ffmpeg_path


def create_key_frame_reader(
        filename: str,
        key_frame_step: int,
        frame_size: typing.Tuple[int, int],
) -> FfmpegVideoReader:
    """
    Открывает чтение входного видео: каждый key_frame_step-й ключевой кадр размера frame_size.
    """
    assert key_frame_step >= 1
    try:
        return FfmpegVideoReader(
            ffmpeg_path(), filename, frame_size,
            # декодировать только ключевые кадры
            input_args=('-skip_frame', 'nokey'),
            # из них брать каждый N-й (n — номер кадра среди декодированных, запятая экранируется)
            filters=(f'select=not(mod(n\\,{key_frame_step}))',),
        )
    except FfmpegError as error:
        raise EncoderError(str(error)) from error

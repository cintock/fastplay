#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Кодирование выходных видео программы (склейка и файл с найденными людьми).

Кодек выбран по замерам на боевых записях: x264, CRF 32, preset slow. По сравнению
с прежней записью через OpenCV (OpenH264) файлы примерно в 9 раз меньше при почти
неотличимом на глаз качестве. ffmpeg идёт в комплекте с программой: ffmpeg/ffmpeg.exe.
"""
import os.path
import subprocess
import sys
import typing

from source.app_errors import EncoderError
from source.utils.ffmpeg_video_writer import FfmpegError, FfmpegVideoWriter

# параметры кодирования, согласованы с пользователем, в конфиг не выносятся
_X264_OUTPUT_ARGS: typing.Final = (
    '-c:v', 'libx264',
    '-preset', 'slow',
    '-crf', '32',
    # 4:2:0 — формат, который открывает любой плеер
    '-pix_fmt', 'yuv420p',
)


def ffmpeg_path() -> str:
    """
    Путь к ffmpeg.exe. При запуске из исходников он лежит в ffmpeg/ в корне проекта,
    в собранной программе — в ffmpeg/ среди её файлов (PyInstaller кладёт их в sys._MEIPASS).
    """
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_dir = getattr(sys, '_MEIPASS', project_dir)
    return os.path.join(base_dir, 'ffmpeg', 'ffmpeg.exe')


def check_encoder():
    """Проверяет до начала обработки, что ffmpeg на месте и запускается."""
    path = ffmpeg_path()
    if not os.path.isfile(path):
        raise EncoderError(f'не найден ffmpeg, которым кодируются выходные видео: {path}')
    try:
        subprocess.run([path, '-hide_banner', '-version'], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        raise EncoderError(f'ffmpeg не запускается ({path}): {error}') from error


def create_video_writer(filename: str, fps: float, frame_size: typing.Tuple[int, int]) -> FfmpegVideoWriter:
    """Открывает запись выходного видео выбранным кодеком."""
    try:
        return FfmpegVideoWriter(ffmpeg_path(), filename, fps, frame_size, _X264_OUTPUT_ARGS)
    except FfmpegError as error:
        raise EncoderError(str(error)) from error

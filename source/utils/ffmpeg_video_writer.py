#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Запись видео через внешний ffmpeg: кадры передаются ему по stdin, кодирует он сам.

Универсальная утилита: о задачах и кодах завершения не знает, об ошибках сообщает FfmpegError.
"""
import pathlib
import subprocess
import tempfile
import typing

import numpy


class FfmpegError(Exception):
    """ffmpeg не запустился, упал при записи или завершился с ошибкой."""


class FfmpegVideoWriter:
    """
    Записывает кадры OpenCV (BGR, uint8) в видеофайл с помощью ffmpeg.

    Кодек и его параметры задаёт вызывающий код через output_args, например
    ['-c:v', 'libx264', '-crf', '32']. Файл нужно закрыть через release()
    или использовать объект как контекстный менеджер (with).
    """

    # сколько последних символов вывода ffmpeg показывать в тексте ошибки
    _ERROR_TAIL_LENGTH = 2000

    def __init__(
            self,
            ffmpeg_path: pathlib.Path,
            filename: str,
            fps: float,
            frame_size: typing.Tuple[int, int],
            output_args: typing.Sequence[str],
    ):
        """
        :param ffmpeg_path: путь к ffmpeg.exe
        :param filename: имя выходного файла (перезаписывается, если есть)
        :param fps: частота кадров выходного видео
        :param frame_size: (ширина, высота) кадров, которые будут переданы в write()
        :param output_args: параметры кодирования ffmpeg для выходного файла
        """
        self._filename = filename
        self._frame_width, self._frame_height = frame_size
        command = [
            ffmpeg_path, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
            # вход: сырые кадры в формате OpenCV
            '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', f'{self._frame_width}x{self._frame_height}', '-r', str(fps),
            '-i', 'pipe:0',
            *output_args,
            filename,
        ]
        # вывод ошибок ffmpeg пишем во временный файл, а не в канал: если канал никто не читает,
        # он переполняется и ffmpeg (а за ним и мы) зависает
        self._log = tempfile.TemporaryFile()
        try:
            self._process: typing.Optional[subprocess.Popen] = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log)
        except OSError as error:
            self._log.close()
            raise FfmpegError(f'не удалось запустить ffmpeg ({ffmpeg_path}): {error}') from error

    def is_opened(self) -> bool:
        return self._process is not None

    def write(self, frame: numpy.ndarray):
        """Добавляет кадр в видео. Размер кадра должен совпадать с frame_size."""
        assert self._process is not None, 'запись уже закрыта'
        assert frame.dtype == numpy.uint8
        expected_shape = (self._frame_height, self._frame_width, 3)
        assert frame.shape == expected_shape, f'размер кадра {frame.shape} не совпадает с ожидаемым {expected_shape}'
        try:
            self._process.stdin.write(frame.tobytes())
        except OSError as error:
            # ffmpeg закрыл канал: значит, он завершился, причина — в его выводе
            self._process.kill()
            self._process.wait()
            self._process = None
            raise FfmpegError(self._error_message(f'ffmpeg прервал запись: {error}')) from error

    def release(self):
        """Завершает запись. Повторный вызов ничего не делает."""
        if self._process is not None:
            process = self._process
            self._process = None
            try:
                process.stdin.close()
            except OSError:
                # канал уже закрыт со стороны ffmpeg, код возврата ниже покажет, что случилось
                pass
            return_code = process.wait()
            if return_code != 0:
                raise FfmpegError(self._error_message(f'ffmpeg завершился с кодом {return_code}'))
            self._log.close()

    def _error_message(self, reason: str) -> str:
        self._log.seek(0)
        log = self._log.read().decode('utf-8', errors='replace').strip()
        self._log.close()
        if len(log) > self._ERROR_TAIL_LENGTH:
            log = '...' + log[-self._ERROR_TAIL_LENGTH:]
        result = f'{reason} при записи "{self._filename}"'
        if log:
            result += f':\n{log}'
        return result

    def __enter__(self) -> 'FfmpegVideoWriter':
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

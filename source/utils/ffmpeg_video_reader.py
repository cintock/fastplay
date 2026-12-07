#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Чтение видео через внешний ffmpeg: он декодирует файл и отдаёт кадры по stdout.

Пара к FfmpegVideoWriter. Универсальная утилита: о задачах и кодах завершения
не знает, об ошибках сообщает FfmpegError.
"""
import pathlib
import subprocess
import tempfile
import typing

import numpy

from source.utils.ffmpeg_video_writer import FfmpegError


class FfmpegVideoReader:
    """
    Читает кадры видеофайла в формате OpenCV (BGR, uint8) с помощью ffmpeg.

    Кадры приводятся к размеру frame_size. Что именно декодировать и какие кадры отдавать,
    задаёт вызывающий код: input_args ставятся перед входным файлом (например,
    ['-skip_frame', 'nokey'] — декодировать только ключевые кадры), filters — фильтры
    ffmpeg, применяемые до масштабирования (например, ['select=not(mod(n\\,2))']).
    Файл нужно закрыть через release() или использовать объект как контекстный менеджер (with).
    """

    # сколько последних символов вывода ffmpeg показывать в тексте ошибки
    _ERROR_TAIL_LENGTH = 2000

    def __init__(
            self,
            ffmpeg_path: pathlib.Path,
            filename: str,
            frame_size: typing.Tuple[int, int],
            input_args: typing.Sequence[str] = (),
            filters: typing.Sequence[str] = (),
    ):
        """
        :param ffmpeg_path: путь к ffmpeg.exe
        :param filename: имя входного файла
        :param frame_size: (ширина, высота), к которым приводятся кадры
        :param input_args: параметры ffmpeg для входного файла (ставятся перед -i)
        :param filters: фильтры ffmpeg, применяемые к кадрам до масштабирования
        """
        self._filename = filename
        self._frame_width, self._frame_height = frame_size
        self._frame_bytes = self._frame_width * self._frame_height * 3
        # ffmpeg закрыл вывод: все кадры прочитаны
        self._end_reached = False
        video_filter = ','.join([*filters, f'scale={self._frame_width}:{self._frame_height}'])
        command = [
            ffmpeg_path, '-hide_banner', '-loglevel', 'error', '-nostdin',
            *input_args,
            '-i', filename,
            '-an', '-vf', video_filter,
            # кадры отдаём как есть: без дублирования и выбрасывания ради постоянной частоты кадров
            '-fps_mode', 'passthrough',
            # выход: сырые кадры в формате OpenCV
            '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            'pipe:1',
        ]
        # вывод ошибок ffmpeg пишем во временный файл, а не в канал: если канал никто не читает,
        # он переполняется и ffmpeg (а за ним и мы) зависает
        self._log = tempfile.TemporaryFile()
        try:
            self._process: typing.Optional[subprocess.Popen] = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self._log)
        except OSError as error:
            self._log.close()
            raise FfmpegError(f'не удалось запустить ffmpeg ({ffmpeg_path}): {error}') from error

    def is_opened(self) -> bool:
        return self._process is not None

    def read(self) -> typing.Optional[numpy.ndarray]:
        """
        Следующий кадр, или None, если кадры кончились. Неполный последний кадр
        (ffmpeg оборвал вывод) тоже считается концом файла.
        Каждый раз возвращается новый массив, его можно менять (например, рисовать на нём).
        """
        assert self._process is not None, 'чтение уже закрыто'
        frame = numpy.empty((self._frame_height, self._frame_width, 3), dtype=numpy.uint8)
        received = self._read_into(memoryview(frame).cast('B'))
        self._end_reached = received < self._frame_bytes
        return None if self._end_reached else frame

    def _read_into(self, buffer: memoryview) -> int:
        """Заполняет buffer из канала; возвращает число байт, меньше размера — только если ffmpeg закрыл вывод."""
        received = 0
        count = -1
        while received < len(buffer) and count != 0:
            count = self._process.stdout.readinto(buffer[received:])
            received += count
        return received

    def release(self):
        """
        Завершает чтение. Если кадры прочитаны не до конца, ffmpeg останавливается.
        Повторный вызов ничего не делает.
        """
        if self._process is not None:
            process = self._process
            self._process = None
            if not self._end_reached:
                # кадры дочитаны не все: ffmpeg больше не нужен, его код возврата не важен
                process.kill()
            process.stdout.close()
            return_code = process.wait()
            if self._end_reached and return_code != 0:
                raise FfmpegError(self._error_message(f'ffmpeg завершился с кодом {return_code}'))
            self._log.close()

    def _error_message(self, reason: str) -> str:
        self._log.seek(0)
        log = self._log.read().decode('utf-8', errors='replace').strip()
        self._log.close()
        if len(log) > self._ERROR_TAIL_LENGTH:
            log = '...' + log[-self._ERROR_TAIL_LENGTH:]
        result = f'{reason} при чтении "{self._filename}"'
        if log:
            result += f':\n{log}'
        return result

    def __enter__(self) -> 'FfmpegVideoReader':
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

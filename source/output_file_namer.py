#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Имена выходных файлов задачи: склейки (ускоренное воспроизведение) и файла с найденными объектами.

Вид имён:
    fp-2026-11-15-r01-cam2-fast.mkv         склейка
    fp-2026-11-15-r01-cam2-detection.mkv    найденные объекты
где дата — начало записи, r01 — номер версии, cam2 — имя камеры из конфига.

Номер версии есть всегда, чтобы формат имени был фиксированный. Если хотя бы одно имя группы
уже занято, берётся следующий номер: r02, r03 и т.д. Номер общий для группы, а стоит он сразу
после даты: при сортировке по имени файлы одного запуска идут подряд.
"""
import datetime
import typing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class OutputFileGroup:
    """Группа выходных файлов одного запуска задачи: у всех файлов общий номер версии."""
    fast: Path
    detection: Path


class OutputFileNamer:
    _PREFIX: typing.Final = 'fp'
    _DATE_FORMAT: typing.Final = '%Y-%m-%d'
    _FAST_SUFFIX: typing.Final = 'fast'
    _DETECTION_SUFFIX: typing.Final = 'detection'
    # формат выходных видео фиксированный (см. video_encoder.py), ffmpeg определяет его по расширению
    _EXTENSION: typing.Final = '.mkv'

    def __init__(self, output_dir: Path, camera_name: str, record_date: datetime.date):
        """
        :param output_dir: папка, куда пишутся выходные файлы
        :param camera_name: имя камеры, входит в имя файла (например, cam2)
        :param record_date: дата начала записи, входит в имя файла
        """
        assert isinstance(output_dir, Path)
        assert isinstance(camera_name, str)
        assert isinstance(record_date, datetime.date)
        self._output_dir = output_dir
        self._camera_name = camera_name
        self._record_date = record_date

    def choose(self) -> OutputFileGroup:
        """
        Первая группа имён, у которой свободны все файлы: r01, r02 и т.д.
        Файлы не создаются: имя займёт сама запись видео.
        """
        revision = 1
        file_group = self._file_group(revision)
        while not self._is_free(file_group):
            revision += 1
            file_group = self._file_group(revision)
        return file_group

    def _file_group(self, revision: int) -> OutputFileGroup:
        """Группа выходных файлов (склейка и найденные объекты) для версии revision."""
        assert isinstance(revision, int) and revision >= 1
        return OutputFileGroup(
            fast=self._path(self._FAST_SUFFIX, revision),
            detection=self._path(self._DETECTION_SUFFIX, revision),
        )

    def _path(self, kind_suffix: str, revision: int) -> Path:
        # номер версии сразу после даты: при сортировке по имени файлы одного запуска идут подряд
        parts = [
            self._PREFIX,
            self._record_date.strftime(self._DATE_FORMAT),
            f'r{revision:02d}',
            self._camera_name,
            kind_suffix,
        ]
        return self._output_dir / ('-'.join(parts) + self._EXTENSION)

    @staticmethod
    def _is_free(file_group: OutputFileGroup) -> bool:
        return not file_group.fast.exists() and not file_group.detection.exists()

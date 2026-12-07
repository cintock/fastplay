#!/usr/bin/env python
# -*- coding: utf-8 -*-
import datetime
from pathlib import Path
from typing import Optional, List

from source.output_file_namer import OutputFileNamer
from source.utils.frozen import Frozen


class TaskDescription(Frozen):
    def __init__(self):
        super().__init__()
        self._input_files: List[str] = []
        # папка для выходных файлов, имена файлов подбирает OutputFileNamer
        self._output_dir: Optional[str] = None
        # имя камеры, входит в имена выходных файлов
        self._camera_name: Optional[str] = None
        # искать ли объекты (людей) и писать ли файл с найденными
        self._object_detection: bool = False
        # дата начала записи, входит в имена выходных файлов
        self._record_start_date: Optional[datetime.date] = None
        self._output_video_width: int = 960
        self._output_video_height: int = 540
        # в склейку берётся каждый N-й ключевой кадр входного видео (обязательный параметр конфига)
        self._key_frame_step: Optional[int] = None
        self.freeze()

    @property
    def input_files(self) -> List[str]:
        return self._input_files

    @input_files.setter
    def input_files(self, value: List[str]):
        assert isinstance(value, list)
        assert all([isinstance(name, str) for name in value])
        self._input_files = value

    @property
    def output_dir(self) -> Optional[str]:
        return self._output_dir

    @output_dir.setter
    def output_dir(self, value: str):
        assert isinstance(value, str)
        self._output_dir = value

    @property
    def camera_name(self) -> Optional[str]:
        return self._camera_name

    @camera_name.setter
    def camera_name(self, value: str):
        assert isinstance(value, str)
        self._camera_name = value

    @property
    def object_detection(self) -> bool:
        return self._object_detection

    @object_detection.setter
    def object_detection(self, value: bool):
        assert isinstance(value, bool)
        self._object_detection = value

    @property
    def record_start_date(self) -> Optional[datetime.date]:
        return self._record_start_date

    @record_start_date.setter
    def record_start_date(self, value: datetime.date):
        assert isinstance(value, datetime.date)
        self._record_start_date = value

    @property
    def output_video_width(self) -> int:
        return self._output_video_width

    @output_video_width.setter
    def output_video_width(self, value: int):
        assert isinstance(value, int)
        self._output_video_width = value

    @property
    def output_video_height(self) -> int:
        return self._output_video_height

    @output_video_height.setter
    def output_video_height(self, value: int):
        assert isinstance(value, int)
        self._output_video_height = value

    @property
    def key_frame_step(self) -> Optional[int]:
        return self._key_frame_step

    @key_frame_step.setter
    def key_frame_step(self, value: int):
        assert isinstance(value, int)
        assert value >= 1
        self._key_frame_step = value

    def output_file_namer(self) -> OutputFileNamer:
        """Именователь выходных файлов задачи. Задача должна быть заполнена (имя камеры и дата)."""
        assert self._output_dir is not None
        assert self._camera_name is not None
        assert self._record_start_date is not None
        return OutputFileNamer(Path(self._output_dir), self._camera_name, self._record_start_date)

    def check(self) -> bool:
        result = self._output_dir is not None and Path(self._output_dir).is_dir()
        result = result and self._camera_name is not None
        result = result and self._record_start_date is not None
        result = result and self._key_frame_step is not None
        return result

    def __str__(self) -> str:
        names_text = ''
        if self._output_dir is not None and self._camera_name is not None and self._record_start_date is not None:
            file_group = self.output_file_namer().choose()
            names_text = f'    Имя файла склейки, если запустить сейчас: "{file_group.fast}"\n'
            if self._object_detection:
                names_text += \
                    f'    Имя файла с распознаванием объектов, если запустить сейчас: "{file_group.detection}"\n'
        input_files_count = len(self._input_files)
        object_detection_text = 'Да' if self._object_detection else 'Нет'
        return \
            f'--- Описание задачи ---\n' \
            f'    Количество входных файлов: {input_files_count}\n' \
            f'    Папка для выходных файлов: "{self._output_dir}"\n' \
            f'    Имя камеры: "{self._camera_name}"\n' \
            f'    Дата начала записи: {self._record_start_date}\n' \
            f'    Распознавание объектов: {object_detection_text}\n' \
            f'{names_text}' \
            f'    Ширина выходного видео: {self._output_video_width}\n' \
            f'    Высота выходного видео: {self._output_video_height}\n' \
            f'    Брать каждый {self._key_frame_step}-й ключевой кадр\n' \
            f'--- конец ---'

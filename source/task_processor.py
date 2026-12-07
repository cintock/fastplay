#!/usr/bin/env python
# -*- coding: utf-8 -*-
import typing

import cv2

from source.app_errors import EncoderError
from source.person_detector_frame_postprocessor import PersonDetectorFramePostprocessor
from source.task.task_description import TaskDescription
from source.utils.ffmpeg_video_writer import FfmpegError
from source.video_concatenator import VideoConcatenator
from source.video_decoder import create_key_frame_reader
from source.video_encoder import create_video_writer


class TaskProcessor:
    def __init__(self, show_windows: bool):
        """
        :param show_windows: показывать окна с обрабатываемыми кадрами. Без окон обработку
            нельзя прервать клавишей Esc, зато она не тратит время на вывод картинки.
        """
        assert isinstance(show_windows, bool)
        self._is_exit_requested: bool = False
        self._show_windows = show_windows

    def process_task(self, task_description: TaskDescription):
        assert isinstance(task_description, TaskDescription)
        try:
            self._process_task(task_description)
        except FfmpegError as error:
            # ошибка записи могла случиться и в склейке, и в файле с найденными людьми
            raise EncoderError(str(error)) from error

    def _process_task(self, task_description: TaskDescription):
        output_video_resolution = (task_description.output_video_width, task_description.output_video_height)
        # имена подбираются перед самой записью: так учтены и файлы, записанные предыдущими задачами этого запуска
        file_group = task_description.output_file_namer().choose()
        print(f'Файл склейки: {file_group.fast}')
        object_detection_filename: typing.Optional[str] = None
        if task_description.object_detection:
            object_detection_filename = str(file_group.detection)
            print(f'Файл с распознаванием объектов: {object_detection_filename}')
        output_video = create_video_writer(
            str(file_group.fast),
            30.0,
            output_video_resolution
        )
        try:
            concatenator = VideoConcatenator(
                output_video,
                task_description.output_video_width,
                task_description.output_video_height,
                self._show_windows,
            )
            with PersonDetectorFramePostprocessor(object_detection_filename, self._show_windows) as person_detector:
                if person_detector.is_enabled():
                    concatenator.add_post_processor(person_detector)
                for file in task_description.input_files:
                    self._append_file(concatenator, file, task_description.key_frame_step, output_video_resolution)
                    if concatenator.is_exit_requested():
                        self._is_exit_requested = True
                        break
        finally:
            output_video.release()
            if self._show_windows:
                cv2.destroyAllWindows()

    @staticmethod
    def _append_file(
            concatenator: VideoConcatenator,
            file: str,
            key_frame_step: int,
            frame_size: typing.Tuple[int, int],
    ):
        """Добавляет в склейку кадры одного входного файла."""
        print('process: {0}'.format(file))
        input_video = create_key_frame_reader(file, key_frame_step, frame_size)
        try:
            concatenator.append_video(input_video)
            print('avg frame time: ', concatenator.get_avg_frame_time())
            concatenator.reset_avg_frame_time()
        finally:
            try:
                input_video.release()
            except FfmpegError as error:
                # испорченный входной файл не должен останавливать обработку остальных:
                # всё, что из него удалось прочитать, уже в склейке
                print(f'Предупреждение: {error}')

    def is_exit_requested(self) -> bool:
        return self._is_exit_requested

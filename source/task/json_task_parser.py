#!/usr/bin/env python
# -*- coding: utf-8 -*-
import datetime
import os.path
import typing
from dataclasses import dataclass

from source.app_errors import ConfigError
from source.task.task_description import TaskDescription
from source.utils.json_object import JsonFieldError, JsonObject
from source.video_files_searcher import VideoFilesSearcher


class JsonTaskParserException(ConfigError):
    """Ошибка разбора файла с настройками (код завершения как у ConfigError)."""


@dataclass(frozen=True, slots=True)
class InputFiles:
    """Входные файлы задачи и дата начала их записи."""
    files: typing.List[str]
    record_start_date: datetime.date


class JsonTaskParser:
    def __init__(self):
        pass

    def tasks_from_json(self, text: str) -> typing.List[TaskDescription]:
        text = self._delete_comments(text)
        try:
            root = JsonObject.from_text(text)
            tasks = root.required('tasks', list)
        except JsonFieldError as error:
            raise JsonTaskParserException(f'файл с настройками: {error}') from error

        tasks_description = []
        for task_number, task in enumerate(tasks, start=1):
            try:
                task_description = self.task_from_dict(task)
            except (JsonTaskParserException, JsonFieldError) as error:
                raise JsonTaskParserException(f'задача №{task_number}: {error}') from error
            if task_description is not None:
                tasks_description.append(task_description)
        return tasks_description

    def task_from_dict(self, task_dict: dict) -> typing.Optional[TaskDescription]:
        """
        Разобрать одну задачу.
        Ошибки сообщает через JsonTaskParserException или JsonFieldError.
        """
        task_json = JsonObject.from_value(task_dict, 'описание задачи')
        object_type = task_json.optional('type', str)
        if object_type != 'process_video_task':
            raise JsonTaskParserException(f'ожидался тип process_video_task, получен "{object_type}"')

        task = TaskDescription()
        input_files = self._get_input_files(task_json)
        task.input_files = input_files.files
        task.record_start_date = input_files.record_start_date
        task.output_dir = task_json.required('output_dir', str)
        task.camera_name = task_json.required('camera_name', str)
        task.object_detection = task_json.optional('object_detection', bool, task.object_detection)

        task.output_video_width = task_json.optional('output_video_width', int, task.output_video_width)
        task.output_video_height = task_json.optional('output_video_height', int, task.output_video_height)
        key_frame_step = task_json.required('key_frame_step', int)
        if key_frame_step < 1:
            raise JsonTaskParserException(
                f'параметр key_frame_step должен быть не меньше 1, получено {key_frame_step}')
        task.key_frame_step = key_frame_step

        return task

    def _get_input_files(self, task_json: JsonObject) -> InputFiles:
        """
        Входные файлы задачи и дата начала записи.
        У поисковика дата начала записи — начало интервала поиска, у списка файлов — дата запуска.
        """
        input_files = task_json.optional('input_files', list)
        video_searcher = task_json.optional_object('video_searcher')
        if input_files is not None:
            for input_file in input_files:
                if not isinstance(input_file, str):
                    raise JsonTaskParserException('входные файлы (input_files) должны быть строками')
                if not os.path.isfile(input_file):
                    raise JsonTaskParserException('входной файл не найден: "{0}"'.format(input_file))
            print('Использован список входных файлов')
            input_files = input_files
            record_start_date = datetime.date.today()
        else:
            if video_searcher is None:
                raise JsonTaskParserException(
                    'список файлов должен быть задан либо'
                    ' списком (input_files), либо поисковиком (video_searcher)')
            searcher = VideoFilesSearcher()
            searcher.video_length_hours = video_searcher.required('video_length_hours', int)
            searcher.video_length_minutes = video_searcher.required('video_length_minutes', int)
            searcher.prefix_pattern = video_searcher.optional('prefix_pattern', str, '')
            searcher.suffix_pattern = video_searcher.optional('suffix_pattern', str, '')
            searcher.strftime_pattern = video_searcher.required('strftime_pattern', str)
            reference_date_str = video_searcher.optional('reference_date', str)
            if reference_date_str is None:
                searcher.reference_date = None
            else:
                try:
                    searcher.reference_date = datetime.datetime.strptime(reference_date_str, '%Y-%m-%d %H:%M')
                except ValueError:
                    raise JsonTaskParserException(
                        f'параметр reference_date должен быть в формате "ГГГГ-ММ-ДД ЧЧ:ММ", '
                        f'получено "{reference_date_str}"')
                print('Дата начала отсчета: {0}'.format(searcher.reference_date))
            searcher.reference_date_delta_hours = video_searcher.required('reference_date_delta_hours', int)
            searcher.reference_date_delta_minutes = video_searcher.required('reference_date_delta_minutes', int)
            search_dir = video_searcher.required('dir', str)
            if not os.path.isdir(search_dir):
                raise JsonTaskParserException(f'папка с видео (параметр dir) не найдена: "{search_dir}"')
            record_start_date = searcher.get_begin_date().date()
            input_files = searcher.search_video_files(search_dir)
            print('Заданы настройки поисковика:')
            print(searcher)
            input_files_count = len(input_files)
            print(f'Поисковик нашел следующие видео ({input_files_count}) по критериям:')
            print('--- начало ---')
            for input_file in input_files:
                print(input_file)
            print('--- конец ---')
        return InputFiles(files=input_files, record_start_date=record_start_date)

    @staticmethod
    def _delete_comments(text: str) -> str:
        lines = text.splitlines()
        return '\n'.join([line for line in lines if not line.startswith('--')])

#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import os.path
import sys
import typing

from source.app_errors import (
    AppError, CommandLineError, ConfigError, ConfigNotFoundError, ConfigNotSpecifiedError,
    InvalidTaskError, ProcessingInterruptedError,
)
from source.task.json_task_parser import JsonTaskParser
from source.task.task_description import TaskDescription
from source.task_processor import TaskProcessor


class ArgumentParser(argparse.ArgumentParser):
    """
    argparse при ошибке в аргументах сам завершает процесс с кодом 2
    (а он у нас означает "файл не найден"). Вместо этого бросаем своё исключение.
    """
    def error(self, message: str) -> typing.NoReturn:
        raise CommandLineError(f'{message}\n{self.format_usage().rstrip()}')


def parse_arguments() -> argparse.Namespace:
    argument_parser = ArgumentParser(
        description='Склейка видео с камер в ускоренный ролик и поиск людей на видео')
    argument_parser.add_argument('json_config_filename', nargs='?',
                                 help='файл с настройками задач (JSON в кодировке UTF-8)')
    argument_parser.add_argument('--only_info', '-i', action='store_true',
                                 help='только показать задачи и найденные файлы, без обработки')
    args = argument_parser.parse_args()
    if not args.json_config_filename:
        raise ConfigNotSpecifiedError(
            'не указан файл с настройками.\n'
            'Пример запуска: process_video_task.py tasks.json\n'
            'Только проверить настройки без обработки: process_video_task.py tasks.json -i')
    return args


def read_config(json_config_filename: str) -> str:
    if not os.path.isfile(json_config_filename):
        raise ConfigNotFoundError(f'файл с настройками не найден: {json_config_filename}')
    # utf-8-sig: читает и обычный UTF-8, и UTF-8 с BOM (так сохраняет Блокнот)
    try:
        with open(json_config_filename, 'r', encoding='utf-8-sig') as file:
            return file.read()
    except UnicodeDecodeError:
        raise ConfigError(f'файл с настройками "{json_config_filename}" должен быть в кодировке UTF-8')


def check_tasks(tasks: typing.List[TaskDescription]):
    incorrect_tasks = [task for task in tasks if not task.check()]
    for task in incorrect_tasks:
        print('Не могу обработать задачу. Задача не корректная: {0}'.format(task))
    if incorrect_tasks:
        raise InvalidTaskError(
            f'некорректных задач: {len(incorrect_tasks)} из {len(tasks)}, обработка не запускалась')


def process_tasks(tasks: typing.List[TaskDescription]):
    is_interrupted = False
    task_processor = TaskProcessor()
    for task in tasks:
        task_processor.process_task(task)
        if task_processor.is_exit_requested():
            raise ProcessingInterruptedError('обработка прервана пользователем')


def main() -> int:
    exit_code = 0
    try:
        args = parse_arguments()
        print(f'Получен файл с настройками: {args.json_config_filename}')
        tasks = JsonTaskParser().tasks_from_json(read_config(args.json_config_filename))
        for task in tasks:
            print(task)
        check_tasks(tasks)
        if not args.only_info:
            process_tasks(tasks)
    except AppError as error:
        print(f'Ошибка: {error}')
        exit_code = error.exit_code
    return exit_code


if __name__ == '__main__':
    sys.exit(main())

    # searcher = VideoFilesSearcher()
    # searcher.strftime_pattern = '%Y%m%d%H'
    # searcher.suffix_pattern = '*.h264'
    # searcher.reference_date_delta_hours = 25
    # searcher.reference_date_delta_minutes = 2
    # searcher.video_length_hours = 24
    # searcher.video_length_minutes = 0
    #
    # cam2_task = TaskDescription()
    # cam2_task.input_files = searcher.search_video_files(r'T:\Record\cam vet 2\1')
    # cam2_task.output_video_width = 1920
    # cam2_task.output_video_height = 1080
    # cam2_task.skipped_frames_count = 120
    # cam2_task.output_concatenation_filename = r'T:\CamRecordAnalysis\cam2.mkv'
    #
    # cam3_task = TaskDescription()
    # cam3_task.input_files = searcher.search_video_files(r'T:\Record\ip cam vet 3\1')
    # cam3_task.output_video_width = 1920
    # cam3_task.output_video_height = 1080
    # cam3_task.skipped_frames_count = 120
    # cam3_task.output_concatenation_filename = r'T:\CamRecordAnalysis\cam3.mkv'
    #
    # processed_tasks = [cam2_task, cam3_task]
    #



#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Шаги запуска приложения: разбор командной строки, чтение конфига, проверка и обработка задач.

Вызываются из run() в main.py. Об ошибках сообщают исключениями-наследниками AppError.
"""
import argparse
import os.path
import typing

from source.app_errors import (
    CommandLineError, ConfigError, ConfigNotFoundError, ConfigNotSpecifiedError,
    InvalidTaskError, ProcessingInterruptedError,
)
from source.task.task_description import TaskDescription
from source.task_processor import TaskProcessor


class ArgumentParser(argparse.ArgumentParser):
    """
    argparse при ошибке в аргументах сам завершает процесс с кодом 2
    (а он у нас означает "файл не найден"). Вместо этого бросаем своё исключение.
    """
    def error(self, message: str) -> typing.NoReturn:
        usage = self.format_usage().rstrip()
        raise CommandLineError(f'{message}\n{usage}')


def parse_arguments() -> argparse.Namespace:
    argument_parser = ArgumentParser(
        description='Склейка видео с камер в ускоренный ролик и поиск людей на видео')
    argument_parser.add_argument('json_config_filename', nargs='?',
                                 help='файл с настройками задач (JSON в кодировке UTF-8)')
    argument_parser.add_argument('--only_info', '-i', action='store_true',
                                 help='только показать задачи и найденные файлы, без обработки')
    argument_parser.add_argument('--show_windows', '-w', action='store_true',
                                 help='показывать окна с обрабатываемыми кадрами и найденными людьми '
                                      '(Esc в окне прерывает обработку, пробел - переход к следующему файлу)')
    # не action='version': тот сам завершает процесс, а выход из программы у нас один (main.py)
    argument_parser.add_argument('--version', '-V', action='store_true',
                                 help='показать версию программы и завершить работу')
    args = argument_parser.parse_args()
    # для --version файл с настройками не нужен
    if not args.version:
        if not args.json_config_filename:
            # prog — имя, под которым запущена программа (main.py или exe), его и показываем в примере
            program_name = argument_parser.prog
            raise ConfigNotSpecifiedError(
                'не указан файл с настройками.\n'
                f'Пример запуска: {program_name} tasks.json\n'
                f'Только проверить настройки без обработки: {program_name} tasks.json -i')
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
        incorrect_count = len(incorrect_tasks)
        tasks_count = len(tasks)
        raise InvalidTaskError(f'некорректных задач: {incorrect_count} из {tasks_count}, обработка не запускалась')


def process_tasks(tasks: typing.List[TaskDescription], show_windows: bool):
    is_interrupted = False
    task_processor = TaskProcessor(show_windows)
    for task in tasks:
        task_processor.process_task(task)
        if task_processor.is_exit_requested():
            raise ProcessingInterruptedError('обработка прервана пользователем')

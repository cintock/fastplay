#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Точка входа программы: склейка видео с камер в ускоренный ролик и поиск людей на видео.

Запуск: python main.py <конфиг.json> [-i]
Версия: python main.py --version
"""
import argparse
import sys

from source.app_errors import AppError
from source.application import check_tasks, parse_arguments, process_tasks, read_config
from source.person_detection_model import check_detector
from source.task.json_task_parser import JsonTaskParser
from source.version import version_text
from source.video_encoder import check_encoder


def run():
    """Выполняет работу программы. Об ошибках сообщает исключениями-наследниками AppError."""
    # версию печатаем при каждом запуске: по выводу планировщика видно, какая сборка работала
    print(version_text())
    args = parse_arguments()
    if not args.version:
        run_tasks(args)


def run_tasks(args: argparse.Namespace):
    """Читает задачи из файла с настройками, проверяет их и обрабатывает (с -i только показывает)."""
    print(f'Получен файл с настройками: {args.json_config_filename}')
    tasks = JsonTaskParser().tasks_from_json(read_config(args.json_config_filename))
    for task in tasks:
        print(task)
    check_tasks(tasks)
    # проверяем ffmpeg до обработки: так ошибку видно и в режиме -i, и до создания выходных файлов
    check_encoder()
    # и модель поиска людей: без неё обработка упала бы на первой задаче с файлом людей
    check_detector()
    if not args.only_info:
        process_tasks(tasks, args.show_windows)


def main() -> int:
    """Запускает приложение и возвращает код завершения процесса."""
    exit_code = 0
    try:
        run()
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

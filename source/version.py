#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Версия программы и сведения о сборке.

VERSION — единственное место, где задаётся версия: её берут и программа, и сборка
(свойства exe, имя архива). Сведения о сборке (дата, коммит) пишет process_video_task.spec
в файл BUILD_INFO_FILENAME среди файлов собранной программы. При запуске из исходников его нет.
"""
import json
import typing

from source.utils.runtime import app_files_dir, is_running_from_build

VERSION: typing.Final = '1.5.0'

PROGRAM_NAME: typing.Final = 'fastplay'

# имя файла со сведениями о сборке; кладётся в корень файлов программы (app_files_dir())
BUILD_INFO_FILENAME: typing.Final = 'build_info.json'


def _build_description() -> str:
    """Описание сборки для строки версии: дата и коммит, либо отметка о запуске из исходников."""
    description = 'запуск из исходников'
    if is_running_from_build():
        build_info_path = app_files_dir() / BUILD_INFO_FILENAME
        try:
            build_info = json.loads(build_info_path.read_text(encoding='utf-8'))
            build_date = build_info['build_date']
            commit = build_info['commit']
            description = f'сборка от {build_date}, коммит {commit}'
        except (OSError, ValueError, KeyError, TypeError):
            # без сведений о сборке программа работает как обычно, версию всё равно покажем
            description = 'сведения о сборке не найдены'
    return description


def version_text() -> str:
    """Строка версии для вывода пользователю, например «fastplay 1.4.0 (сборка от ..., коммит ...)»."""
    build_description = _build_description()
    return f'{PROGRAM_NAME} {VERSION} ({build_description})'

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Сведения о том, как запущена программа: из исходников или из собранного exe.
"""
import pathlib
import sys


def is_running_from_build() -> bool:
    """
    True, если программа запущена из сборки (exe PyInstaller), False — если из исходников.
    PyInstaller при запуске собранной программы выставляет атрибут sys.frozen.
    """
    return getattr(sys, 'frozen', False) is True


def app_files_dir() -> pathlib.Path:
    """
    Папка, относительно которой лежат файлы программы (например, ffmpeg/ffmpeg.exe).
    В сборке это папка с её файлами (PyInstaller передаёт её в sys._MEIPASS),
    при запуске из исходников — корень проекта.
    """
    if is_running_from_build():
        files_dir = pathlib.Path(sys._MEIPASS)
    else:
        # этот файл лежит в <корень проекта>/source/utils/
        files_dir = pathlib.Path(__file__).resolve().parents[2]
    return files_dir

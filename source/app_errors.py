#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ошибки приложения. Каждая ошибка знает свой код завершения процесса (EXIT_CODE),
код зашит в класс и не настраивается. Коды проверяет планировщик, поэтому
менять существующие коды нельзя, новые ошибки получают новые коды.
"""


class AppError(Exception):
    """Базовая ошибка приложения, приводящая к завершению с ненулевым кодом."""
    EXIT_CODE: int = 10

    @property
    def exit_code(self) -> int:
        return self.EXIT_CODE


class ConfigNotSpecifiedError(AppError):
    """Не указан файл с настройками в командной строке."""
    EXIT_CODE = 1


class ConfigNotFoundError(AppError):
    """Файл с настройками не найден."""
    EXIT_CODE = 2


class ConfigError(AppError):
    """Файл с настройками найден, но его нельзя прочитать или разобрать."""
    EXIT_CODE = 3


class ProcessingInterruptedError(AppError):
    """Обработка видео прервана пользователем."""
    EXIT_CODE = 4


class InvalidTaskError(AppError):
    """Одна или несколько задач не прошли проверку, обработка не запускалась."""
    EXIT_CODE = 5


class CommandLineError(AppError):
    """Неверные аргументы командной строки (неизвестный ключ и т.п.)."""
    EXIT_CODE = 6


class EncoderError(AppError):
    """ffmpeg, которым кодируются выходные видео, не найден, не запускается или упал при записи."""
    EXIT_CODE = 7


class DetectorError(AppError):
    """Модель поиска людей не найдена или не загружается."""
    EXIT_CODE = 8

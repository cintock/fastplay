#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Чтение значений из JSON с проверкой наличия и типа.

Модуль ничего не знает о задачах и настройках приложения: он только разбирает
JSON и сообщает об ошибках через JsonFieldError. Переводом этих ошибок
в ошибки приложения занимается вызывающий код.
"""
import json
from typing import Any


class JsonFieldError(ValueError):
    """JSON некорректен, значение не задано или имеет неверный тип."""


class JsonObject:
    """
    Обёртка над словарём, полученным из JSON-объекта {...}.

    Пример:
        root = JsonObject.from_text('{"width": 1920, "name": "cam2"}')
        width = root.required('width', int)        # 1920, тип для PyCharm: int
        name = root.optional('name', str)          # "cam2", тип: str | None
        height = root.optional('height', int, 540) # 540 (значение по умолчанию)
    """

    # названия типов JSON для сообщений об ошибках
    _TYPE_NAMES: dict[type, str] = {
        bool: 'true или false',
        int: 'целое число',
        str: 'строка',
        list: 'список',
        dict: 'объект {...}',
    }

    def __init__(self, data: dict[str, Any]):
        assert isinstance(data, dict)
        self._data = data

    @classmethod
    def from_text(cls, text: str) -> 'JsonObject':
        """Разобрать текст JSON. В корне документа должен быть объект {...}."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise JsonFieldError(
                f'некорректный JSON: {error.msg} (строка {error.lineno}, позиция {error.colno})') from error
        return cls.from_value(data, 'корень JSON')

    @classmethod
    def from_value(cls, value: Any, description: str) -> 'JsonObject':
        """Обернуть значение, которое должно быть объектом {...}; description - что это, для сообщения."""
        if not isinstance(value, dict):
            value_text = cls._to_text(value)
            raise JsonFieldError(f'{description}: ожидался объект {{...}}, получено {value_text}')
        return cls(value)

    def required[T](self, key: str, expected_type: type[T]) -> T:
        """Обязательный параметр: должен быть задан и иметь тип expected_type."""
        if key not in self._data:
            raise JsonFieldError(f'не задан обязательный параметр {key}')
        return self._checked_type(self._data[key], key, expected_type)

    def optional[T](self, key: str, expected_type: type[T], default: T | None = None) -> T | None:
        """Необязательный параметр: если не задан (или null), возвращается default."""
        value = self._data.get(key)
        return default if value is None else self._checked_type(value, key, expected_type)

    def optional_object(self, key: str) -> 'JsonObject | None':
        """Необязательный вложенный объект {...}."""
        value = self.optional(key, dict)
        return None if value is None else JsonObject(value)

    @classmethod
    def _checked_type[T](cls, value: Any, key: str, expected_type: type[T]) -> T:
        # bool в Python - подкласс int, но true/false вместо числа - это ошибка в JSON
        if not isinstance(value, expected_type) or (expected_type is int and isinstance(value, bool)):
            type_name = cls._TYPE_NAMES.get(expected_type, expected_type.__name__)
            value_text = cls._to_text(value)
            raise JsonFieldError(f'параметр {key} должен быть: {type_name}, получено {value_text}')
        return value

    @staticmethod
    def _to_text(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

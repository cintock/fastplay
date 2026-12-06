#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Шаг 2. Ручная разметка кадров выборки: есть на кадре человек или нет.

Кадр показывается без рамок детекторов, чтобы они не подсказывали ответ.
Клавиши: 1 — есть человек, 0 — нет, 2 — непонятно (в подсчёт не идёт),
Backspace — к предыдущему кадру, Esc или закрытие окна — выход.
Метки сохраняются в research/labels.csv после каждого нажатия; при повторном запуске
разметка продолжается с первого неразмеченного кадра.

Запуск из корня проекта: venv\\Scripts\\python -m research.label_frames
"""
import cv2

from research.common import (
    LABEL_NO_PERSON, LABEL_PERSON, LABEL_UNCLEAR, draw_texts, load_frame, read_labels, read_sample,
    write_labels,
)

_WINDOW = 'razmetka'
_KEYS = {ord('1'): LABEL_PERSON, ord('0'): LABEL_NO_PERSON, ord('2'): LABEL_UNCLEAR}
_KEY_BACKSPACE = 8
_KEY_ESC = 27
_LABEL_NAMES = {LABEL_PERSON: 'есть человек', LABEL_NO_PERSON: 'нет человека', LABEL_UNCLEAR: 'непонятно'}


def wait_key() -> int:
    """Код нажатой клавиши; Esc, если окно закрыли."""
    key = -1
    while key == -1:
        key = cv2.waitKey(100)
        if cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            key = _KEY_ESC
    return key & 0xFF


def main():
    sample = read_sample()
    labels = read_labels()
    unlabeled = [i for i, item in enumerate(sample) if item.frame_id not in labels]
    position = unlabeled[0] if unlabeled else 0

    cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(_WINDOW, 1280, 720)
    running = True
    while running and position < len(sample):
        item = sample[position]
        current = _LABEL_NAMES.get(labels.get(item.frame_id, ''), 'не размечен')
        frame = draw_texts(load_frame(item.frame_id), [
            (20, 1030, f'{position + 1}/{len(sample)}  [{current}]   '
                       f'1 — есть человек, 0 — нет, 2 — непонятно, Backspace — назад, Esc — выход',
             (255, 255, 255)),
        ], size=30)
        cv2.imshow(_WINDOW, frame)
        key = wait_key()
        if key == _KEY_ESC:
            running = False
        elif key == _KEY_BACKSPACE:
            position = max(0, position - 1)
        elif key in _KEYS:
            labels[item.frame_id] = _KEYS[key]
            write_labels(labels)
            position += 1
    cv2.destroyAllWindows()

    done = sum(1 for item in sample if item.frame_id in labels)
    print(f'размечено {done} из {len(sample)}')


if __name__ == '__main__':
    main()

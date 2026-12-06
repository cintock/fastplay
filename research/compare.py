#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Шаг 3. Сравнение HOG и YOLOX-s по размеченной выборке.

Печатает по каждому детектору ложные срабатывания и пропуски (по группам выборки и всего),
долю кадров всей записи, которые попали бы в файл с людьми, и среднее время на кадр.
Пишет видео comparison.mkv в рабочий каталог: размеченные кадры по 1 в секунду, на каждом
надписи с итогом для каждого детектора и их рамки. Зелёный — верно, красный — ложное
срабатывание, жёлтый — пропуск.

Запуск из корня проекта: venv\\Scripts\\python -m research.compare [--yolox-threshold 0.5]
"""
import argparse
import collections
import json

import cv2
import numpy

from research.common import (
    COMPARISON_VIDEO_PATH, DETECTIONS_PATH, FRAME_SIZE, LABEL_NO_PERSON, LABEL_PERSON, draw_texts,
    load_frame, read_labels, read_sample,
)
from research.detectors import HogDetector
from source.video_encoder import create_video_writer

RESULT_CORRECT = 'верно'
RESULT_FALSE = 'ложное срабатывание'
RESULT_MISS = 'пропуск'

# цвета BGR
_COLORS = {RESULT_CORRECT: (0, 200, 0), RESULT_FALSE: (0, 0, 255), RESULT_MISS: (0, 255, 255)}
_LABEL_NAMES = {LABEL_PERSON: 'есть человек', LABEL_NO_PERSON: 'нет человека'}


def outcome(found: bool, label: str) -> str:
    results = {(True, LABEL_PERSON): RESULT_CORRECT, (True, LABEL_NO_PERSON): RESULT_FALSE,
               (False, LABEL_PERSON): RESULT_MISS, (False, LABEL_NO_PERSON): RESULT_CORRECT}
    return results[(found, label)]


def print_table(rows: list[tuple[str, str, str, str]], counts: dict, detectors: list[str]):
    header = f'{"группа":<12}{"кадров":>8}' + ''.join(f'{d + " ложн.":>14}{d + " проп.":>14}' for d in detectors)
    print(header)
    groups = sorted({row[1] for row in rows}) + ['всего']
    for group in groups:
        line = f'{group:<12}{counts[group]["n"]:>8}'
        for detector in detectors:
            line += f'{counts[group][detector, RESULT_FALSE]:>14}{counts[group][detector, RESULT_MISS]:>14}'
        print(line)


def main():
    parser = argparse.ArgumentParser(description='Сравнение HOG и YOLOX-s по размеченной выборке')
    parser.add_argument('--hog-threshold', type=float, default=HogDetector.PRODUCTION_THRESHOLD)
    parser.add_argument('--yolox-threshold', type=float, default=0.5)
    parser.add_argument('--no-video', action='store_true', help='только таблица, без видео')
    args = parser.parse_args()
    thresholds = {'HOG': args.hog_threshold, 'YOLOX-s': args.yolox_threshold}
    keys = {'HOG': 'hog', 'YOLOX-s': 'yolox'}
    detectors = list(thresholds)

    records = {r['frame_id']: r for r in json.loads(DETECTIONS_PATH.read_text(encoding='utf-8'))}
    labels = read_labels()
    sample = [item for item in read_sample() if labels.get(item.frame_id) in (LABEL_PERSON, LABEL_NO_PERSON)]

    def found_boxes(record: dict, detector: str) -> list[dict]:
        return [d for d in record[keys[detector]] if d['score'] > thresholds[detector]]

    # (frame_id, группа, итог HOG, итог YOLOX-s)
    rows = []
    counts: dict = collections.defaultdict(collections.Counter)
    for item in sample:
        record = records[item.frame_id]
        label = labels[item.frame_id]
        results = [outcome(bool(found_boxes(record, d)), label) for d in detectors]
        rows.append((item.frame_id, item.group, *results))
        for group in (item.group, 'всего'):
            counts[group]['n'] += 1
            for detector, result in zip(detectors, results):
                counts[group][detector, result] += 1

    print(f'пороги: HOG > {args.hog_threshold}, YOLOX-s > {args.yolox_threshold}')
    print(f'размечено (без «непонятно»): {len(sample)}, из них с человеком: '
          f'{sum(1 for i in sample if labels[i.frame_id] == LABEL_PERSON)}')
    print()
    print_table(rows, counts, detectors)
    print()
    print('по всей записи (все кадры, не только выборка):')
    for detector in detectors:
        fired = sum(1 for r in records.values() if found_boxes(r, detector))
        mean_time = numpy.mean([r[keys[detector] + '_time'] for r in records.values()])
        print(f'  {detector}: в файл с людьми попало бы {fired} из {len(records)} кадров '
              f'({100 * fired / len(records):.1f}%), среднее время {mean_time * 1000:.0f} мс/кадр')

    if not args.no_video:
        writer = create_video_writer(str(COMPARISON_VIDEO_PATH), 1.0, FRAME_SIZE)
        for frame_id, group, *results in rows:
            frame = load_frame(frame_id)
            texts = []
            for line, (detector, result) in enumerate(zip(detectors, results)):
                color = _COLORS[result]
                texts.append((20, 130 + line * 60, f'{detector}: {result}', color))
                for box in found_boxes(records[frame_id], detector):
                    cv2.rectangle(frame, (box['x1'], box['y1']), (box['x2'], box['y2']), color, 4)
                    texts.append((box['x1'], max(0, box['y1'] - 40), f'{detector} {box["score"]:.2f}', color))
            texts.append((20, 1030, f'{frame_id}   разметка: {_LABEL_NAMES[labels[frame_id]]}   группа: {group}',
                          (255, 255, 255)))
            writer.write(draw_texts(frame, texts, size=32))
        writer.release()
        print(f'\nвидео: {COMPARISON_VIDEO_PATH}')


if __name__ == '__main__':
    main()

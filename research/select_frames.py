#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Шаг 1. Прогон HOG и YOLOX-s по всем кадрам Raw_example и отбор выборки для разметки.

1. Каждый кадр (как его читает программа) обрабатывают оба детектора, рамки и время
   сохраняются в detections.json рабочего каталога. Если файл уже есть, прогон пропускается.
2. Кадры делятся на 4 группы по тому, кто нашёл человека, из каждой случайно берётся
   до GROUP_SIZE кадров. Список пишется в research/sample.csv, сами кадры — JPEG в рабочий каталог.

Запуск из корня проекта: venv\\Scripts\\python -m research.select_frames
"""
import collections
import dataclasses
import json
import random
import time

from research.common import (
    DETECTIONS_PATH, FRAMES_DIR, MODEL_PATH, SampleFrame, make_frame_id, read_frames, save_frame,
    video_files, write_sample,
)
from research.detectors import HogDetector, YoloxDetector

GROUP_SIZE = 25
# порог YOLOX-s для отбора; в сравнении его можно менять
YOLOX_THRESHOLD = 0.5
RANDOM_SEED = 2026

GROUP_BOTH = 'both'
GROUP_HOG_ONLY = 'hog_only'
GROUP_YOLOX_ONLY = 'yolox_only'
GROUP_NONE = 'none'


def run_detectors() -> list[dict]:
    hog = HogDetector()
    yolox = YoloxDetector(MODEL_PATH)
    result = []
    started = time.perf_counter()
    for camera, path in video_files():
        print(f'{camera}/{path.name}', flush=True)
        for index, frame in read_frames(path):
            begin = time.perf_counter()
            hog_found = hog.detect(frame)
            middle = time.perf_counter()
            yolox_found = yolox.detect(frame)
            end = time.perf_counter()
            result.append({
                'frame_id': make_frame_id(camera, path.name, index),
                'camera': camera, 'file': path.name, 'index': index,
                'hog': [dataclasses.asdict(d) for d in hog_found], 'hog_time': middle - begin,
                'yolox': [dataclasses.asdict(d) for d in yolox_found], 'yolox_time': end - middle,
            })
            if len(result) % 200 == 0:
                print(f'  кадров: {len(result)}, прошло {time.perf_counter() - started:.0f} с', flush=True)
    return result


def group_of(record: dict) -> str:
    hog = any(d['score'] > HogDetector.PRODUCTION_THRESHOLD for d in record['hog'])
    yolox = any(d['score'] >= YOLOX_THRESHOLD for d in record['yolox'])
    groups = {(True, True): GROUP_BOTH, (True, False): GROUP_HOG_ONLY,
              (False, True): GROUP_YOLOX_ONLY, (False, False): GROUP_NONE}
    return groups[(hog, yolox)]


def select(records: list[dict]) -> list[SampleFrame]:
    by_group: dict[str, list[dict]] = collections.defaultdict(list)
    for record in records:
        by_group[group_of(record)].append(record)
    rng = random.Random(RANDOM_SEED)
    sample = []
    for group in (GROUP_BOTH, GROUP_HOG_ONLY, GROUP_YOLOX_ONLY, GROUP_NONE):
        candidates = by_group[group]
        chosen = rng.sample(candidates, min(GROUP_SIZE, len(candidates)))
        print(f'группа {group}: всего {len(candidates)}, взято {len(chosen)}')
        sample += [SampleFrame(r['frame_id'], r['camera'], r['file'], r['index'], group) for r in chosen]
    sample.sort(key=lambda item: item.frame_id)
    return sample


def save_frames(sample: list[SampleFrame]):
    """Перечитывает видео и сохраняет кадры выборки (читаются только файлы, где они есть)."""
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    wanted = {item.frame_id for item in sample}
    files = {(item.camera, item.file) for item in sample}
    for camera, path in video_files():
        if (camera, path.name) in files:
            for index, frame in read_frames(path):
                frame_id = make_frame_id(camera, path.name, index)
                if frame_id in wanted:
                    save_frame(frame_id, frame)


def main():
    if DETECTIONS_PATH.exists():
        print(f'прогон уже сделан, беру {DETECTIONS_PATH}')
        records = json.loads(DETECTIONS_PATH.read_text(encoding='utf-8'))
    else:
        records = run_detectors()
        DETECTIONS_PATH.write_text(json.dumps(records), encoding='utf-8')
    print(f'кадров всего: {len(records)}')
    sample = select(records)
    write_sample(sample)
    save_frames(sample)
    print(f'выборка: {len(sample)} кадров, кадры в {FRAMES_DIR}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Точка входа исследования: сравнение прежнего HOG и YOLOX-s в поиске людей на размеченных кадрах (пакет research).
В программу и сборку не входит. Описание — research/README.md.

Запуск из корня проекта: venv\\Scripts\\python research_main.py
"""
import sys

from research.dataset import load_dataset
from research.detectors import Detector, HogDetector, YoloxPersonDetector
from research.evaluation import print_summary, run_detectors
from research.report_images import save_report_images


def compare_detectors():
    """Прогоняет оба детектора по размеченным кадрам, сохраняет картинки в research/results/ и печатает итог."""
    detectors: list[Detector] = [HogDetector(), YoloxPersonDetector()]
    dataset_frames = load_dataset()
    evaluated_frames = run_detectors(dataset_frames, detectors)
    report_paths = save_report_images(evaluated_frames, detectors)
    print(f'кадры: {report_paths.frames_filename}')
    print(f'рамки: {report_paths.detections_filename}')
    print()
    print_summary(evaluated_frames, detectors)


def main() -> int:
    """Запускает сравнение детекторов и возвращает код завершения процесса."""
    compare_detectors()
    return 0


if __name__ == '__main__':
    sys.exit(main())

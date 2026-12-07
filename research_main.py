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
    frames = run_detectors(load_dataset(), detectors)
    paths = save_report_images(frames, detectors)
    print(f'кадры: {paths.frames}')
    print(f'рамки: {paths.detections}')
    print()
    print_summary(frames, detectors)


def main() -> int:
    """Запускает сравнение детекторов и возвращает код завершения процесса."""
    compare_detectors()
    return 0


if __name__ == '__main__':
    sys.exit(main())

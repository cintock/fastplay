# Исследование: замена HOG на YOLOX-s для поиска людей

HOG (`cv2.HOGDescriptor`, сейчас в `source/object_detector.py`) постоянно принимает стволы деревьев
за людей. Здесь он сравнивается с YOLOX-s (Megvii, Apache 2.0, ONNX через onnxruntime на процессоре)
на записях из `D:\Data\Анализ Камер\Raw_example`. В программу эти скрипты не входят.

## Подготовка

```
venv\Scripts\python -m pip install -r research\requirements.txt
```

Модель `yolox_s.onnx` из официального релиза
https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0 кладётся в
`D:\Data\Анализ Камер\research\models\` (в репозиторий не добавляется).
Размер 35 858 002 байт, SHA-256 `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`
(на VirusTotal 0 срабатываний).

## Шаги (запуск из корня проекта)

1. `venv\Scripts\python -m research.select_frames` — оба детектора по всем кадрам (около 25 минут),
   результат в `detections.json` рабочего каталога. Затем отбор до 25 кадров из каждой группы:
   нашли оба / только HOG / только YOLOX-s / никто. Список в `research/sample.csv`, кадры JPEG
   в `D:\Data\Анализ Камер\research\frames\`.
2. `venv\Scripts\python -m research.label_frames` — ручная разметка: `1` есть человек, `0` нет,
   `2` непонятно, `Backspace` назад, `Esc` выход. Метки в `research/labels.csv`.
3. `venv\Scripts\python -m research.compare` — таблица ложных срабатываний и пропусков,
   доля кадров записи, попавших бы в файл с людьми, время на кадр и видео
   `D:\Data\Анализ Камер\research\comparison.mkv`. Порог YOLOX-s: `--yolox-threshold 0.5`.

Кадры читаются так же, как в программе: каждый второй ключевой кадр, 1920x1080.
Оценивается весь кадр (есть человек или нет), а не отдельные рамки: программа тоже решает
по кадру, попадёт ли он в файл с людьми.

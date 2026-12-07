#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Сборка программы в exe (PyInstaller) и архив для установки на рабочую машину.

Запуск: venv\\Scripts\\python build.py (или build.bat двойным щелчком).

Шаги:
1. Проверки до сборки: запуск из venv проекта, ffmpeg.exe настоящий (а не указатель Git LFS),
   модель поиска людей та самая (SHA-256).
2. Сборка по process_video_task.spec.
3. Проверка собранного exe: версия и коды завершения.
4. Архив dist/process_video_task-<версия>.zip и файл с его SHA-256.

Это отдельная от программы утилита со своей точкой входа и своими кодами завершения:
0 — сборка готова, 1 — ошибка сборки.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import typing

from source.version import VERSION

PROJECT_DIR: typing.Final = os.path.dirname(os.path.abspath(__file__))
SPEC_FILE: typing.Final = os.path.join(PROJECT_DIR, 'process_video_task.spec')
EXE_NAME: typing.Final = 'process_video_task'
DIST_DIR: typing.Final = os.path.join(PROJECT_DIR, 'dist')
APP_DIR: typing.Final = os.path.join(DIST_DIR, EXE_NAME)
EXE_PATH: typing.Final = os.path.join(APP_DIR, f'{EXE_NAME}.exe')
FFMPEG_PATH: typing.Final = os.path.join(PROJECT_DIR, 'ffmpeg', 'ffmpeg.exe')

# SHA-256 ffmpeg.exe из репозитория (сборка 9.0.2 essentials с gyan.dev), см. AGENTS.md.
# При замене ffmpeg.exe обновить здесь и в AGENTS.md.
FFMPEG_SHA256: typing.Final = '3256173f3f8bffd7df12227c68adf68025edb1832273a9530688a7bb1ed8edec'

# модель поиска людей YOLOX-s из официального релиза Megvii 0.1.1rc0, см. AGENTS.md.
# При замене модели обновить здесь и в AGENTS.md.
MODEL_PATH: typing.Final = os.path.join(PROJECT_DIR, 'models', 'yolox_s.onnx')
MODEL_SHA256: typing.Final = 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063'

# указатель Git LFS — текстовый файл около 130 байт; настоящий ffmpeg.exe весит ~100 МБ
_LFS_POINTER_MAX_SIZE: typing.Final = 1024

# коды завершения программы, которые проверяются на собранном exe (см. source/app_errors.py)
_EXIT_SUCCESS: typing.Final = 0
_EXIT_CONFIG_NOT_SPECIFIED: typing.Final = 1


class BuildError(Exception):
    """Сборка не удалась. Сообщение — понятный пользователю текст."""


def file_sha256(path: str) -> str:
    sha256 = hashlib.sha256()
    with open(path, 'rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def check_venv():
    """Собираем только из venv проекта: там закреплённые версии из requirements-build.txt."""
    venv_dir = os.path.join(PROJECT_DIR, 'venv')
    if not (os.path.isdir(venv_dir) and os.path.samefile(sys.prefix, venv_dir)):
        raise BuildError(f'сборка запускается из виртуального окружения проекта: '
                         f'venv\\Scripts\\python build.py (сейчас Python из {sys.prefix})')


def check_ffmpeg():
    """ffmpeg.exe на месте и это тот самый файл, а не указатель Git LFS."""
    if not os.path.isfile(FFMPEG_PATH):
        raise BuildError(f'не найден {FFMPEG_PATH}')
    if os.path.getsize(FFMPEG_PATH) <= _LFS_POINTER_MAX_SIZE:
        raise BuildError(f'{FFMPEG_PATH} — указатель Git LFS, а не сам exe. '
                         'Скачайте файл: git lfs pull')
    actual_sha256 = file_sha256(FFMPEG_PATH)
    if actual_sha256 != FFMPEG_SHA256:
        raise BuildError(f'SHA-256 {FFMPEG_PATH} не совпадает с ожидаемым:\n'
                         f'    ожидался {FFMPEG_SHA256}\n'
                         f'    получен  {actual_sha256}')


def check_model():
    """Модель поиска людей на месте и это тот самый файл."""
    if not os.path.isfile(MODEL_PATH):
        raise BuildError(f'не найден {MODEL_PATH}')
    actual_sha256 = file_sha256(MODEL_PATH)
    if actual_sha256 != MODEL_SHA256:
        raise BuildError(f'SHA-256 {MODEL_PATH} не совпадает с ожидаемым:\n'
                         f'    ожидался {MODEL_SHA256}\n'
                         f'    получен  {actual_sha256}')


def run_pyinstaller():
    print(f'Сборка {EXE_NAME} {VERSION}...')
    result = subprocess.run([sys.executable, '-m', 'PyInstaller', '--clean', '--noconfirm', SPEC_FILE],
                            cwd=PROJECT_DIR)
    if result.returncode != 0:
        raise BuildError(f'PyInstaller завершился с кодом {result.returncode}')


def run_exe(args: typing.List[str]) -> subprocess.CompletedProcess:
    return subprocess.run([EXE_PATH, *args], capture_output=True, text=True, encoding='cp1251',
                          errors='replace', timeout=120)


def expect_exit_code(args: typing.List[str], expected_code: int) -> str:
    """Запускает собранный exe и проверяет код завершения. Возвращает его вывод."""
    result = run_exe(args)
    output = result.stdout + result.stderr
    if result.returncode != expected_code:
        raise BuildError(f'собранный exe с аргументами {args} завершился с кодом {result.returncode}, '
                         f'ожидался {expected_code}. Вывод:\n{output}')
    return output


def check_built_exe():
    """Быстрая проверка собранного exe, без обработки видео."""
    print('Проверка собранного exe...')
    version_output = expect_exit_code(['--version'], _EXIT_SUCCESS)
    if VERSION not in version_output:
        raise BuildError(f'--version не показал версию {VERSION}. Вывод:\n{version_output}')
    version_line = version_output.strip()
    print(f'    {version_line}')
    expect_exit_code([], _EXIT_CONFIG_NOT_SPECIFIED)
    print('    коды завершения в порядке')


def make_archive() -> str:
    """Упаковывает папку программы в zip с версией в имени и пишет рядом его SHA-256."""
    archive_base = os.path.join(DIST_DIR, f'{EXE_NAME}-{VERSION}')
    archive_path = shutil.make_archive(archive_base, 'zip', root_dir=DIST_DIR, base_dir=EXE_NAME)
    archive_sha256 = file_sha256(archive_path)
    # формат как у sha256sum: проверить можно и им, и сравнив с Get-FileHash
    with open(f'{archive_path}.sha256', 'w', encoding='utf-8') as file:
        archive_name = os.path.basename(archive_path)
        file.write(f'{archive_sha256} *{archive_name}\n')
    print(f'Архив: {archive_path}\nSHA-256: {archive_sha256}')
    return archive_path


def build():
    check_venv()
    check_ffmpeg()
    check_model()
    run_pyinstaller()
    check_built_exe()
    make_archive()


def main() -> int:
    """Собирает программу и возвращает код завершения процесса."""
    exit_code = 0
    try:
        build()
        print('Сборка готова.')
    except BuildError as error:
        print(f'Ошибка сборки: {error}')
        exit_code = 1
    return exit_code


if __name__ == '__main__':
    sys.exit(main())

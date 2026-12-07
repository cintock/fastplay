# -*- mode: python ; coding: utf-8 -*-
"""
Настройки сборки PyInstaller. Собирать через build.bat (или build.py): он ещё проверяет
ffmpeg.exe до сборки и сам собранный exe после неё.

Сборка onedir: папка dist/process_video_task с exe и его файлами. Имя exe прежнее,
чтобы не менять задания планировщика.
"""
import datetime
import json
import os
import subprocess
import sys

from PyInstaller.utils.win32 import versioninfo

# SPECPATH — папка этого файла, его задаёт PyInstaller; через неё берём версию из исходников
sys.path.insert(0, SPECPATH)
from source.version import BUILD_INFO_FILENAME, PROGRAM_NAME, VERSION

EXE_NAME = 'process_video_task'


def git_commit() -> str:
    """Короткий хеш текущего коммита, а если git недоступен — «неизвестен»."""
    try:
        result = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=SPECPATH,
                                capture_output=True, text=True, check=True)
        commit = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = 'неизвестен'
    return commit


def write_build_info() -> str:
    """Пишет сведения о сборке (их показывает --version) во временную папку сборки и возвращает путь."""
    os.makedirs(workpath, exist_ok=True)
    path = os.path.join(workpath, BUILD_INFO_FILENAME)
    build_info = {
        'version': VERSION,
        'build_date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
        'commit': git_commit(),
    }
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(build_info, file, ensure_ascii=False, indent=4)
    return path


def windows_version_info() -> versioninfo.VSVersionInfo:
    """Версия для свойств exe в Проводнике (вкладка «Подробно»)."""
    numbers = tuple(int(part) for part in VERSION.split('.')) + (0,)
    strings = [
        versioninfo.StringStruct('ProductName', PROGRAM_NAME),
        versioninfo.StringStruct('FileDescription', 'Склейка видео с камер в ускоренный ролик и поиск людей на видео'),
        versioninfo.StringStruct('FileVersion', VERSION),
        versioninfo.StringStruct('ProductVersion', VERSION),
        versioninfo.StringStruct('InternalName', EXE_NAME),
        versioninfo.StringStruct('OriginalFilename', f'{EXE_NAME}.exe'),
    ]
    return versioninfo.VSVersionInfo(
        ffi=versioninfo.FixedFileInfo(filevers=numbers, prodvers=numbers),
        kids=[
            # 0419 — русский язык, 04B0 (1200) — кодировка Unicode
            versioninfo.StringFileInfo([versioninfo.StringTable('041904B0', strings)]),
            versioninfo.VarFileInfo([versioninfo.VarStruct('Translation', [0x0419, 1200])]),
        ],
    )


a = Analysis(
    ['main.py'],
    pathex=[SPECPATH],
    binaries=[('ffmpeg/ffmpeg.exe', 'ffmpeg')],
    datas=[
        ('ffmpeg/LICENSE.txt', 'ffmpeg'),
        # модель поиска людей и её лицензия (Apache 2.0 требует прикладывать текст)
        ('models/yolox_s.onnx', 'models'),
        ('models/YOLOX_LICENSE.txt', 'models'),
        (write_build_info(), '.'),
    ],
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=EXE_NAME,
    # консоль нужна: программа пишет ход обработки, его видно при запуске из планировщика
    console=True,
    # UPX не используем: сжатые им exe и DLL чаще ловят ложные срабатывания антивирусов,
    # а DLL OpenCV после него бывают нерабочими
    upx=False,
    version=windows_version_info(),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    upx=False,
    name=EXE_NAME,
)

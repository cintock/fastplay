@echo off
rem Сборка exe и архива для установки. Вся логика в build.py, здесь запуск двойным щелчком.
cd /d "%~dp0"
venv\Scripts\python build.py
pause

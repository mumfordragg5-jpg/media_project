@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYE=D:\work_file\media_project\MoneyPrinterTurbo\.venv\Scripts\python.exe"

:again
set "ANIMAL="
set /p "ANIMAL=Animal name (e.g. CAT): "
if not defined ANIMAL exit /b 0

"%PYE%" "%~dp0scripts\make_animal_video.py" "%ANIMAL%"
echo.
echo ============================================
echo Done. Another animal, or just close this window.
echo ============================================
goto again

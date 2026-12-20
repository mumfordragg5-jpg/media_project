@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYE=D:\work_file\media_project\MoneyPrinterTurbo\.venv\Scripts\python.exe"

if not "%~1"=="" (
    "%PYE%" "%~dp0scripts\make_animal_video.py" %*
    exit /b %errorlevel%
)

:again
set "INPUT="
echo.
echo Examples:
echo   cat                                  (zh: 5 facts, en: deep 1 fact)
echo   cat --deep                           (zh + en: deep 1 fact)
echo   cat --deep --topic "why cats purr"   (deep with specific angle)
echo   cat --classic                        (zh + en: 5 facts)
echo.
set /p "INPUT=Animal and options (Enter to exit): "
if not defined INPUT exit /b 0

"%PYE%" "%~dp0scripts\make_animal_video.py" %INPUT%
echo.
echo ============================================
echo Done. Another animal, or just close this window.
echo ============================================
goto again

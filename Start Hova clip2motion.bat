@echo off
setlocal
cd /d "%~dp0"
title Hova clip2motion
if exist ".ready" goto run
echo First run: setting up. This downloads about 500 MB and only happens once.
where uv >nul 2>nul && (set "UV=uv") || (set "UV=%~dp0uv\uv.exe")
if "%UV%"=="uv" goto have
if exist "%UV%" goto have
set "UV_INSTALL_DIR=%~dp0uv"
set "UV_NO_MODIFY_PATH=1"
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex" || goto fail
:have
"%UV%" venv --python 3.11 --clear venv || goto fail
"%UV%" pip install --python venv\Scripts\python.exe "numpy>=1.26,<2" "mediapipe==0.10.21" imageio-ffmpeg || goto fail
"%UV%" pip install --python venv\Scripts\python.exe --no-deps ".\Mocapy" || goto fail
echo ok> .ready
:run
venv\Scripts\python.exe server.py
pause
exit /b
:fail
echo.
echo Setup did not finish. Check the internet connection, then open this file again.
pause

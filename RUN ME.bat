@echo off
cd /d "%~dp0"
title Five tests with the AI models on this laptop
echo Asks the AI models on this laptop. This takes a few hours. You can close it any time, it goes on from there when you start it again.
echo.
where uv >nul 2>nul
if errorlevel 1 (
  python -m pip install -q -r requirements.txt
  python run_all.py
) else (
  uv run --no-project --python 3.12 --with numpy --with scikit-learn python run_all.py
)
echo.
pause

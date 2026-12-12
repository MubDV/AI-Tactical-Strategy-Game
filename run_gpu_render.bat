@echo off
cd /d "%~dp0"
echo Installing what the GPU render needs (first time only)...
python -m pip install -q -r tactical_game\ui\gpu_render\requirements.txt
if errorlevel 1 (
  echo Could not install. Copy the error above and send it.
  pause
  exit /b 1
)
python -m tactical_game.ui.gpu_render
pause

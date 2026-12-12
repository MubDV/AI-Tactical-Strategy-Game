@echo off
cd /d "%~dp0"
echo Installing what the test needs (first time only)...
python -m pip install -q -r gpu_test\requirements.txt
if errorlevel 1 (
  echo Could not install. Copy the error above and send it.
  pause
  exit /b 1
)
python -m gpu_test
pause

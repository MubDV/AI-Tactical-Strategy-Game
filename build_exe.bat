@echo off
rem Builds dist\AITacticalGame.exe (one file, no console window). Run on Windows from this folder.
cd /d "%~dp0"
python -m pip install --upgrade pygame numpy pyinstaller
if errorlevel 1 goto fail
python -m PyInstaller --noconfirm --clean packaging\tactical_game.spec
if errorlevel 1 goto fail
echo.
echo Done: dist\AITacticalGame.exe
pause
exit /b 0
:fail
echo Build failed.
pause
exit /b 1

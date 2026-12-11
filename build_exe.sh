#!/bin/sh
# Builds dist/AITacticalGame for the machine this runs on (Linux or macOS). Windows: use build_exe.bat.
cd "$(dirname "$0")" || exit 1
python3 -m pip install --upgrade pygame numpy pyinstaller || exit 1
python3 -m PyInstaller --noconfirm --clean packaging/tactical_game.spec || exit 1
echo "Done: dist/AITacticalGame"

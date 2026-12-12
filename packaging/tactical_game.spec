# PyInstaller recipe for the game:   pyinstaller packaging/tactical_game.spec
# Result: dist/GroundZero (Windows: dist/GroundZero.exe), one file, no console window.
import os

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
NAME = "GroundZero"                      # change the file name here

a = Analysis(
    [os.path.join(ROOT, "run.py")],
    pathex=[ROOT],
    datas=[(os.path.join(ROOT, "tactical_game", "ui", "assets"), os.path.join("tactical_game", "ui", "assets"))],
    hiddenimports=["numpy"],                 # numpy is only needed for the view change (V)
    excludes=["pandas", "matplotlib", "pytest", "tkinter", "scipy", "pkg_resources", "setuptools"],   # the AI scripts use these, the game does not
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name=NAME, console=False, upx=False,
          icon=os.path.join(ROOT, "packaging", "icon.ico"))

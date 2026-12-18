# -*- mode: python -*-
"""Standalone assistant. It must outlive replacement of the installed directory."""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH).resolve().parent
a = Analysis(
    [str(root / "scripts/maintenance-entry.py")],
    pathex=[str(root / "src"), str(root / "src/vastarmorai-mcp-materials/src")],
    datas=copy_metadata("vastarmorai") + copy_metadata("vastarmorai-mcp-materials"),
    excludes=["PySide6", "pytest", "_pytest", "tkinter"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="vastarmorai-maintenance",
    icon=str(root / "assets/vastarmorai.ico") if sys.platform == "win32" else None,
    upx=False,
    console=False,
)

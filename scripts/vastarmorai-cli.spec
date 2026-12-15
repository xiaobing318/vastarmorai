# -*- mode: python -*-
"""Native onedir bundle. Editable deployment files are added by build-portable-package.py."""

import sys
from importlib.metadata import version
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata


root = Path(SPECPATH).resolve().parent
platform_name = "windows" if sys.platform == "win32" else "linux"
datas = collect_data_files("vastarmorai_mcp_materials")
datas += collect_data_files("vastarmorai_mcp_websearch")
datas += copy_metadata("vastarmorai", recursive=True)
datas += [
    (str(root / "ui/admin/dist"), "admin-ui"),
    (str(root / "ui/chat/dist"), "chat-ui"),
    (str(root / "vastarmorai.schema.json"), "."),
    (str(root / "src/vastarmorai-mcp-websearch/vastarmorai-mcp-websearch.schema.json"), "."),
    (
        str(root / "src/vastarmorai-mcp-materials" / "vastarmorai-mcp-materials.schema.json"),
        ".",
    ),
]

a = Analysis(
    [str(root / "scripts/portable-cli-entry.py")],
    pathex=[str(root / "src"), str(root / "src/vastarmorai-mcp-materials/src"),
            str(root / "src/vastarmorai-mcp-websearch/src")],
    binaries=[],
    datas=datas,
    # tzdata's hook includes both the IANA database and its importable packages.
    hiddenimports=["tzdata"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "_pytest", "tkinter"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="vastarmorai-cli",
    icon=str(root / "assets" / "vastarmorai.ico") if platform_name == "windows" else None,
    contents_directory="_internal",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=f"vastarmorai-{version('vastarmorai')}-{platform_name}-x86_64",
)

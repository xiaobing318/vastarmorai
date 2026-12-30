# -*- mode: python -*-
"""Share one read-only tree between the console and the windowed entry points."""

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
    (str(root / "assets/vastarmorai.ico"), "assets"),
    (str(root / "scripts/update.schema.json"), "."),
    (str(root / "ui/admin/dist"), "admin-ui"),
    (str(root / "ui/chat/dist"), "chat-ui"),
    (str(root / "vastarmorai.schema.json"), "."),
    (str(root / "configure/embedding.schema.json"), "."),
    (str(root / "src/vastarmorai-mcp-websearch/vastarmorai-mcp-websearch.schema.json"), "."),
    (
        str(root / "src/vastarmorai-mcp-materials" / "vastarmorai-mcp-materials.schema.json"),
        ".",
    ),
]

def freeze(entry, name, console):
    graph = Analysis(
        [str(root / "scripts" / entry)],
        pathex=[str(root / "src"), str(root / "src/vastarmorai-mcp-materials/src"),
                str(root / "src/vastarmorai-mcp-websearch/src")],
        binaries=[],
        datas=datas if console else [],
        hiddenimports=["tzdata"],
        excludes=["pytest", "_pytest", "tkinter"],
    )
    executable = EXE(
        PYZ(graph.pure), graph.scripts, [],
        exclude_binaries=True,
        name=name,
        icon=str(root / "assets/vastarmorai.ico") if platform_name == "windows" else None,
        contents_directory="_internal",
        upx=False,
        console=console,
    )
    return executable, graph.binaries, graph.datas


cli = freeze("cli-entry.py", "vastarmorai-cli", True)
gui = freeze("desktop-entry.py", "vastarmorai-gui", False)
coll = COLLECT(
    *cli,
    *gui,
    upx=False,
    name=f"vastarmorai-{version('vastarmorai')}-{platform_name}-x86_64",
)

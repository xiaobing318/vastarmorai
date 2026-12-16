"""Keep the source entry point usable without the optional desktop build group."""

from __future__ import annotations

import os
import sys

BACKGROUND = "#f8faf8"


def main(argv: list[str] | None = None) -> int:
    try:
        from .desktop_window import run
    except ImportError as exc:
        if not (exc.name or "").startswith(("PySide6", "shiboken6")):
            raise
        message = (
            "无法加载桌面组件 PySide6，请修复安装。"
            if getattr(sys, "frozen", False) else
            "无法加载 PySide6。请在构建配置的 dependencyGroups 中包含 build，"
            "然后重新运行 vastarmorai-dev.ps1 或 vastarmorai-dev.sh 的 --Setup 操作。"
        )
        if sys.stderr is not None:
            print(message, file=sys.stderr)
        elif os.name == "nt":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, "vastarmorai", 0x10)
        return 1
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

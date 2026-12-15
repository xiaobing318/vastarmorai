"""Windowed desktop entry point for the frozen application."""

import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from vastarmorai_service_manager.lifecycle_gate import _staged, bootstrap

    try:
        bootstrap()
    except (RuntimeError, OSError, ValueError) as exc:
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, str(exc), "vastarmorai", 0x10)
        else:
            import html
            import subprocess
            from contextlib import suppress

            from vastarmorai_service_manager.maintenance_system import child_environment

            print(f"vastarmorai: {exc}", file=sys.stderr)
            if _staged() is None:
                message = html.escape(str(exc)) + "\n请等待安装维护结束后重试。若仍失败，请管理员修复或重新安装当前版本。"
                with suppress(OSError, subprocess.SubprocessError):
                    subprocess.run(
                        ["/usr/bin/notify-send", "--urgency=critical", "--", "vastarmorai", message],
                        env=child_environment(), stdin=subprocess.DEVNULL, timeout=2,
                    )
        raise SystemExit(1) from None

    from vastarmorai_service_manager.desktop import main

    raise SystemExit(main())

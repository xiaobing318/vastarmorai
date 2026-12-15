"""Start vastarmorai-cli after PyInstaller has dispatched multiprocessing workers."""

import multiprocessing
import sys


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from vastarmorai_service_manager.lifecycle_gate import bootstrap

    try:
        bootstrap()
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"vastarmorai: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

    from vastarmorai_service_manager.cli import main

    raise SystemExit(main())

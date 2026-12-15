"""Start vastarmorai-cli after PyInstaller has dispatched multiprocessing workers."""

import multiprocessing


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from vastarmorai_service_manager.cli import main

    raise SystemExit(main())

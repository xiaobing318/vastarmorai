"""Invoke the shared toolchain with the managed base interpreter in isolated mode."""

from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.toolchain import main

    raise SystemExit(main())

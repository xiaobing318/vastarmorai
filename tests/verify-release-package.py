"""Run the developer entry's full native release verification in isolation."""
import argparse
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.package_validation import verify_package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--Package", type=Path, required=True)
    parser.add_argument("--Sha256", required=True)
    parser.add_argument("--Tag")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    verify_package(args.Package, args.Sha256, args.Tag)

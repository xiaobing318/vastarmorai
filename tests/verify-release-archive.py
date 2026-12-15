"""Run the developer entry's full native release verification in isolation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.archive_validation import verify_archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--Archive", type=Path, required=True)
    parser.add_argument("--Sha256", required=True)
    parser.add_argument("--Tag")
    args = parser.parse_args()
    verify_archive(args.Archive, args.Sha256, args.Tag)

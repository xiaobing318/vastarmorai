"""Bind CI artifacts to the tested checkout and verify them again in the trusted job."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


SUFFIX = {"windows": "zip", "linux": "tar.gz"}


def check(condition: object, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def manifest(directory: Path, platform: str, tag: str, commit: str) -> dict[str, str]:
    check(re.fullmatch(r"vastarmorai-v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag),
          "Invalid release version")
    check(re.fullmatch("[0-9a-f]{40}", commit), "Invalid release commit")
    name = f"vastarmorai-{tag.removeprefix('vastarmorai-v')}-{platform}-x86_64.{SUFFIX[platform]}"
    archive = directory / name
    check(not archive.is_symlink() and archive.is_file() and archive.stat().st_size > 0,
          f"Missing or invalid {platform} archive")
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"tag": tag, "commit": commit, "platform": platform, "filename": name, "sha256": digest,
            "run": os.environ["GITHUB_RUN_ID"], "attempt": os.environ["GITHUB_RUN_ATTEMPT"]}


def write_record(archive: Path, tag: str, commit: str, expected: str) -> None:
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    check(commit == actual, "Build checkout does not match the resolved commit")
    platform = "windows" if os.name == "nt" else "linux"
    record = manifest(archive.parent, platform, tag, commit)
    check(archive.name == record["filename"] and expected == record["sha256"],
          "Archive changed after verification")
    (archive.parent / "verification.json").write_text(json.dumps(record) + "\n", encoding="utf-8")


def validate_downloads(directory: Path, tag: str, commit: str) -> None:
    # The release job never imports, extracts or executes any downloaded content.
    check({p.name for p in directory.iterdir()} == set(SUFFIX), "Expected one artifact per platform")
    for platform in SUFFIX:
        folder = directory / platform
        record_file = folder / "verification.json"
        check(not folder.is_symlink() and not record_file.is_symlink(), "Unexpected artifact link")
        record = manifest(folder, platform, tag, commit)
        check({p.name for p in folder.iterdir()} == {"verification.json", record["filename"]},
              f"Unexpected {platform} artifact contents")
        check(json.loads(record_file.read_bytes()) == record, f"Mismatched {platform} verification record")


if __name__ == "__main__":
    action, path, tag, commit, *hashes = sys.argv[1:]
    if action == "record":
        write_record(Path(path), tag, commit, *hashes)
    elif action == "verify" and not hashes:
        validate_downloads(Path(path), tag, commit)
    else:
        raise SystemExit("Invalid release artifact operation")

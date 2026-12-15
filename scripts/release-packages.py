"""Bind CI artifacts to the tested checkout and verify them again in the trusted job."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


SUFFIX = {"windows": "msi", "linux": "deb"}


def check(condition: object, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def manifest(directory: Path, platform: str, tag: str, commit: str) -> dict[str, str]:
    check(re.fullmatch(r"vastarmorai-v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag),
          "Invalid release version")
    check(re.fullmatch("[0-9a-f]{40}", commit), "Invalid release commit")
    name = f"vastarmorai-{tag.removeprefix('vastarmorai-v')}-{platform}-x86_64.{SUFFIX[platform]}"
    package = directory / name
    check(not package.is_symlink() and package.is_file() and package.stat().st_size > 0,
          f"Missing or invalid {platform} package")
    with package.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"tag": tag, "commit": commit, "platform": platform, "filename": name, "sha256": digest,
            "run": os.environ["GITHUB_RUN_ID"], "attempt": os.environ["GITHUB_RUN_ATTEMPT"]}


def write_record(package: Path, tag: str, commit: str, expected: str) -> None:
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    check(commit == actual, "Build checkout does not match the resolved commit")
    platform = "windows" if os.name == "nt" else "linux"
    record = manifest(package.parent, platform, tag, commit)
    check(package.name == record["filename"] and expected == record["sha256"],
          "Package changed after verification")
    (package.parent / "verification.json").write_text(json.dumps(record) + "\n", encoding="utf-8")


def validate_downloads(directory: Path, tag: str, commit: str, stage: Path | None = None) -> None:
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
        if stage is not None:
            # zstd skips symlinks. Verify the private copy that will be patched and uploaded.
            name = record["filename"]
            with (folder / name).open("rb") as source, (stage / name).open("xb") as target:
                shutil.copyfileobj(source, target, 1024**2)
            check(manifest(stage, platform, tag, commit) == record, f"Changed {platform} package during staging")


def checksums(directory: Path) -> dict[str, str]:
    files = {}
    for path in sorted(directory.iterdir()):
        check(not path.is_symlink() and path.is_file() and re.fullmatch(r"[A-Za-z0-9_.-]+", path.name),
              "Unexpected release entry")
        with path.open("rb") as source:
            files[path.name] = hashlib.file_digest(source, "sha256").hexdigest()
    return files


def binding(files: dict[str, str], tag: str, commit: str) -> str:
    record = {"files": files, "tag": tag, "commit": commit,
              "run": os.environ["GITHUB_RUN_ID"], "attempt": os.environ["GITHUB_RUN_ATTEMPT"]}
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def prepare(directory: Path, tag: str, commit: str, stage: Path) -> None:
    """Only the read-only job runs the delta tool or reads previous installers."""
    stage.mkdir()
    validate_downloads(directory, tag, commit, stage)
    subprocess.run([sys.executable, "-I", "-B", Path(__file__).with_name("build-delta.py"),
                    "--directory", stage, "--version", tag.removeprefix("vastarmorai-v"),
                    "--github-previous"], check=True)
    files = checksums(stage)
    payload = "".join(f"{digest}  {name}\n" for name, digest in files.items()).encode()
    (stage / "SHA256SUMS").write_bytes(payload)
    files["SHA256SUMS"] = hashlib.sha256(payload).hexdigest()
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"release_sha256={binding(files, tag, commit)}", file=output)


def verify(directory: Path, tag: str, commit: str) -> None:
    files = checksums(directory)
    check(binding(files, tag, commit) == os.environ["RELEASE_SHA256"],
          "Release does not match the assets verified by the read-only job")
    for name, digest in files.items():
        print(f"{digest}  {name}")


def unique(fields: list[tuple]) -> dict:
    data = dict(fields)
    check(len(fields) == len(data), "Duplicate update fields")
    return data


def obsolete(directory: Path, tag: str, release_id: str) -> None:
    """Only the prior verified index may authorize removal of obsolete draft deltas."""
    api = f"repos/{os.environ['GITHUB_REPOSITORY']}/releases"
    pages = json.loads(subprocess.check_output([
        "gh", "api", "--paginate", "--slurp", f"{api}/{release_id}/assets?per_page=100",
    ], timeout=60))
    assets = unique([(row["name"], row) for page in pages for row in page])
    extra = assets.keys() - {p.name for p in directory.iterdir()}
    if not extra:
        return

    def metadata(name: str) -> bytes:
        item = assets.get(name)
        check(item and item["state"] == "uploaded" and 0 < item["size"] <= 65536 and type(item["id"]) is int,
              "Cannot verify previous draft metadata")
        body = subprocess.check_output(["gh", "api", "-H", "Accept: application/octet-stream",
                                        f"{api}/assets/{item['id']}"], timeout=60)
        check(len(body) == item["size"] and "sha256:" + hashlib.sha256(body).hexdigest() == item["digest"],
              "Previous draft metadata changed")
        return body

    raw = metadata("update.json")
    lines = metadata("SHA256SUMS").decode("ascii").splitlines()
    sums = unique([(name, digest) for digest, name in (line.split("  ") for line in lines)])
    index = json.loads(raw, object_pairs_hook=unique)
    version = tag.removeprefix("vastarmorai-v")
    check(sums.get("update.json") == hashlib.sha256(raw).hexdigest() and index["formatVersion"] == 1
          and index["product"] == "vastarmorai" and index["version"] == version
          and index["packages"].keys() == SUFFIX.keys(), "Unexpected previous draft index")
    stale = {}
    for platform, suffix in SUFFIX.items():
        item = index["packages"][platform]
        name = f"vastarmorai-{version}-{platform}-x86_64.{suffix}"
        check(item["filename"] == name and item["architecture"] == "x86_64" and item["sha256"] == sums.get(name),
              "Unexpected previous draft package")
        if "delta" not in item:
            continue
        delta = item["delta"]
        base = delta["baseVersion"]
        name = f"vastarmorai-{base}-to-{version}-{platform}-x86_64.delta.zst"
        if name not in extra:
            continue
        asset = assets[name]
        check(re.fullmatch(r"(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){2}", base)
              and (0, 12, 0) <= tuple(map(int, base.split("."))) < tuple(map(int, version.split(".")))
              and delta["filename"] == name and type(asset["id"]) is int and asset["id"] > 0
              and asset["state"] == "uploaded" and asset["size"] == delta["size"]
              and re.fullmatch("[0-9a-f]{64}", delta["sha256"]) and sums.get(name) == delta["sha256"]
              and asset["digest"] == "sha256:" + delta["sha256"], "Unverified obsolete draft asset")
        stale[name] = asset["id"]
    check(stale.keys() == extra, "Unexpected draft assets, refusing to change the release")
    # Recheck the entire set before each deletion, including after an interrupted retry.
    print(next(iter(stale.values())))


if __name__ == "__main__":
    action, path, tag, *args = sys.argv[1:]
    if action == "record" and len(args) == 2:
        write_record(Path(path), tag, *args)
    elif action == "prepare" and len(args) == 2:
        prepare(Path(path), tag, args[0], Path(args[1]))
    elif action == "verify" and len(args) == 1:
        verify(Path(path), tag, args[0])
    elif action == "obsolete" and len(args) == 1:
        obsolete(Path(path), tag, args[0])
    else:
        raise SystemExit("Invalid release artifact operation")

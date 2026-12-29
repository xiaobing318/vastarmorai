"""Resolve an existing release ref without running any code from its target."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path


STABLE = r"(?:0|[1-9][0-9]{0,4})"
TAG = re.compile(rf"vastarmorai-v{STABLE}\.{STABLE}\.{STABLE}")
SHA = re.compile("[0-9a-f]{40}")


def require(condition: object, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def api(path: str, *, raw: bool = False) -> bytes:
    command = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    if raw:
        command.extend(["-H", "Accept: application/vnd.github.raw+json"])
    return subprocess.check_output(command)


def resolve_tag(tag: str) -> tuple[str, str]:
    require(TAG.fullmatch(tag), "Expected vastarmorai-vX.Y.Z without leading zeros")
    version = tuple(int(x) for x in tag.removeprefix("vastarmorai-v").split("."))
    require(version >= (0, 23, 0), "This workflow requires vastarmorai-v0.23.0 or newer for rebuilds")
    require(all(n <= limit for n, limit in zip(version, (255, 255, 65535))),
            "Release must be a native installer version supported by Windows Installer")
    ref = json.loads(api(f"git/ref/tags/{tag}"))
    require(ref["ref"] == f"refs/tags/{tag}", "Unexpected release ref")
    obj = ref["object"]
    original = obj["sha"]
    # Keep the outer object too. Replacing an annotation on the same commit moves the ref.
    seen = set()
    while obj["type"] == "tag":
        sha = obj["sha"]
        require(SHA.fullmatch(sha) and sha not in seen, "Invalid annotated tag")
        seen.add(sha)
        obj = json.loads(api(f"git/tags/{sha}"))["object"]
    require(obj["type"] == "commit" and SHA.fullmatch(obj["sha"]), "Tag does not name a commit")
    return original, obj["sha"]


def resolve_event() -> None:
    event = os.environ["GITHUB_EVENT_NAME"]
    ref = os.environ["GITHUB_REF"]
    commit = os.environ["GITHUB_SHA"]
    require(SHA.fullmatch(commit), "Invalid event commit")
    trusted = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tag, original = "", ""
    manual = event == "workflow_dispatch"
    if manual or ref.startswith("refs/tags/"):
        if manual:
            require(ref == "refs/heads/main", "Dispatch releases only from main")
            tag = os.environ["INPUT_TAG"]
        else:
            require(event == "push", "Unexpected tag event")
            payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
            require(payload.get("deleted") is False, "A deleted tag cannot be released")
            tag = ref.removeprefix("refs/tags/")
        original, target = resolve_tag(tag)
        if not manual:
            require(commit in (original, target) and payload["after"] in (original, target),
                    "Release tag differs from the push event")
        commit = target
        project = tomllib.loads(api(f"contents/pyproject.toml?ref={commit}", raw=True).decode())
        require(tag == "vastarmorai-v" + project["project"]["version"], "Tag does not match project version")
    else:
        require(event == "pull_request" or (event == "push" and ref == "refs/heads/main"),
                "Unexpected CI event")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as out:
        for key, value in (("tag", tag), ("object", original), ("commit", commit), ("trusted", trusted)):
            print(f"{key}={value}", file=out)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        resolve_event()
    else:
        tag, original, commit = sys.argv[1:]
        require(resolve_tag(tag) == (original, commit), "Release tag changed during validation")

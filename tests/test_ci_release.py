"""Exercise the Linux publisher with a local fake gh, without network access."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TAG = "vastarmorai-v0.11.0"
COMMIT = "c" * 40
OBJECT = "a" * 40
LINUX = pytest.mark.skipif(sys.platform != "linux", reason="Release job runs on Ubuntu")


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ci_uses_pinned_actions_and_both_developer_entries():
    workflow = (ROOT / ".github/workflows/vastarmorai.yml").read_text(encoding="utf-8")
    for line in workflow.splitlines():
        if "uses:" in line:
            revision = line.partition("@")[2].split()[0]
            assert len(revision) == 40 and int(revision, 16)
    assert "workflow_dispatch:" in workflow and "needs: [resolve, build]" in workflow
    assert "sparse-checkout" not in workflow and "working-directory: vastarmorai" not in workflow
    assert workflow.count("contents: write") == 1
    assert "BUILT_ARCHIVE_SHA256: ${{ steps.package.outputs.archive_sha256 }}" in workflow
    assert workflow.index("id: package") < workflow.index("--Build --SkipSync") < workflow.index("id: verify")
    assert "needs.resolve.outputs.trusted" in workflow and "needs.resolve.outputs.commit" in workflow
    assert "RUN_LARGE_ARCHIVE_TEST: '1'" in workflow and "--SkipBrowser" not in workflow
    for suffix in ("sh", "ps1"):
        for action in ("Setup", "Check", "BuildUi", "Test", "Build --SkipSync"):
            assert f"vastarmorai-dev.{suffix} --{action}" in workflow


@pytest.mark.parametrize("bad_tag", [
    "", "v0.11.0", "vastarmorai-v00.11.0", "vastarmorai-v0.011.0", "vastarmorai-v0.11.0-rc1",
    "vastarmorai-v0.11.01", "vastarmorai-v1.2.3\n", "vastarmorai-v1.2.3;echo bad", "refs/heads/main",
])
def test_invalid_tags_do_not_contact_github(monkeypatch, bad_tag):
    target = load("release-target")
    monkeypatch.setattr(target, "api", lambda *args: pytest.fail("contacted GitHub"))
    with pytest.raises(SystemExit):
        target.resolve_tag(bad_tag)


@pytest.fixture
def event(monkeypatch, tmp_path):
    target = load("release-target")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_SHA", "d" * 40)
    monkeypatch.setenv("INPUT_TAG", TAG)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(tmp_path / "event"))
    monkeypatch.setattr(target.subprocess, "check_output", lambda *args, **kw: "e" * 40)
    responses = {
        f"git/ref/tags/{TAG}": {"ref": f"refs/tags/{TAG}", "object": {"type": "tag", "sha": OBJECT}},
        f"git/tags/{OBJECT}": {"object": {"type": "commit", "sha": COMMIT}},
        f"contents/pyproject.toml?ref={COMMIT}": b'[project]\nversion = "0.11.0"',
    }
    monkeypatch.setattr(target, "api", lambda path, raw=False: responses[path] if raw else json.dumps(responses[path]))
    return target, responses


def test_manual_release_builds_tag_instead_of_main(tmp_path, event):
    target, _ = event
    target.resolve_event()
    assert (tmp_path / "output").read_text().splitlines() == [
        f"tag={TAG}", f"object={OBJECT}", f"commit={COMMIT}", "trusted=" + "e" * 40,
    ]


def test_tag_push_handles_lightweight_and_deleted_tags(tmp_path, event, monkeypatch):
    target, responses = event
    responses[f"git/ref/tags/{TAG}"]["object"] = {"type": "commit", "sha": COMMIT}
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", "refs/tags/" + TAG)
    monkeypatch.setenv("GITHUB_SHA", COMMIT)
    (tmp_path / "event").write_text(json.dumps({"deleted": True}))
    with pytest.raises(SystemExit, match="deleted"):
        target.resolve_event()
    (tmp_path / "event").write_text(json.dumps({"deleted": False, "after": "f" * 40}))
    with pytest.raises(SystemExit, match="differs"):
        target.resolve_event()
    (tmp_path / "event").write_text(json.dumps({"deleted": False, "after": COMMIT}))
    target.resolve_event()
    assert f"object={COMMIT}" in (tmp_path / "output").read_text()


def test_manual_release_rejects_branch_and_version_mismatch(tmp_path, event, monkeypatch):
    target, responses = event
    monkeypatch.setenv("GITHUB_REF", "refs/heads/topic")
    with pytest.raises(SystemExit, match="only from main"):
        target.resolve_event()
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    responses[f"contents/pyproject.toml?ref={COMMIT}"] = b'[project]\nversion = "0.12.0"'
    with pytest.raises(SystemExit, match="project version"):
        target.resolve_event()
    assert not (tmp_path / "output").exists()


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    packages = load("release-packages")
    directory = tmp_path / "verified artifacts"
    for platform, suffix in packages.SUFFIX.items():
        bundle = directory / platform
        bundle.mkdir(parents=True)
        archive = bundle / f"vastarmorai-0.11.0-{platform}-x86_64.{suffix}"
        archive.write_bytes(platform.encode())
        record = packages.manifest(bundle, platform, TAG, COMMIT)
        (bundle / "verification.json").write_text(json.dumps(record))
    return directory


@pytest.mark.parametrize("invalid", ["run", "attempt", "tag", "commit", "platform", "filename", "sha256", "data"])
def test_download_provenance_and_content_must_match(artifacts, invalid):
    packages = load("release-packages")
    packages.validate_downloads(artifacts, TAG, COMMIT)
    path = artifacts / "linux" / "verification.json"
    record = json.loads(path.read_bytes())
    if invalid == "data":
        (path.parent / record["filename"]).write_bytes(b"altered")
    else:
        record[invalid] = "other"
        path.write_text(json.dumps(record))
    with pytest.raises(SystemExit):
        packages.validate_downloads(artifacts, TAG, COMMIT)


FAKE_GH = '''#!/usr/bin/env python3
import hashlib, json, os, sys
from pathlib import Path

state = Path(os.environ["FAKE_GH_STATE"])
data = json.loads(state.read_bytes())
args = sys.argv[1:]
tag = data["tag"]
if args[0] == "api":
    endpoint = args[1] if args[1] != "--paginate" else args[2]
    if "/git/ref/tags/" in endpoint:
        if data["missing"]:
            sys.exit(1)
        print(json.dumps({"ref":"refs/tags/" + tag, "object":{"type":"tag", "sha":data["object"]}}))
    elif "/git/tags/" in endpoint:
        print(json.dumps({"object":{"type":"commit", "sha":data["commit"]}}))
    elif endpoint == "graphql":
        if data["draft"] is not None:
            print("123")
    elif "/assets?" in endpoint:
        for name, digest in data["assets"].items():
            print(digest, name, sep="  ")
    elif endpoint.endswith("/releases/123"):
        draft = str(data["draft"]).lower()
        print(draft + ("/false/" if "prerelease" in args[-1] else "/") + tag)
    else:
        raise AssertionError(args)
elif args[:2] == ["release", "create"]:
    assert args[2] == tag and "--verify-tag" in args and "--draft" in args
    data["draft"] = True
    data["writes"].append("create")
elif args[:2] == ["release", "upload"]:
    name = args[3]
    assert data["draft"] and args[2] == tag and "--clobber" in args
    data["assets"][name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    data["writes"].append("upload")
    if data.get("move_during_upload"):
        data["object"] = "f" * 40
elif args[:2] == ["release", "edit"]:
    assert data["draft"] and args[2] == tag and "--draft=false" in args
    data["draft"] = False
    data["writes"].append("edit")
else:
    raise AssertionError(args)
state.write_text(json.dumps(data))
'''


@pytest.fixture
def publish(artifacts, tmp_path):
    state = tmp_path / "state.json"
    gh = tmp_path / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    env = {"PATH": str(tmp_path) + os.pathsep + os.environ["PATH"], "TMPDIR": str(tmp_path),
           "FAKE_GH_STATE": str(state), "GITHUB_REPOSITORY": "test/project",
           "GITHUB_RUN_ID": "42", "GITHUB_RUN_ATTEMPT": "2", "PYTHONDONTWRITEBYTECODE": "1"}

    def run(success=True, **changes):
        initial = {"tag": TAG, "object": OBJECT, "commit": COMMIT, "missing": False,
                   "draft": None, "assets": {}, "writes": []}
        state.write_text(json.dumps({**initial, **changes}))
        before = set(tmp_path.iterdir())
        result = subprocess.run(["bash", SCRIPTS / "publish-github-release.sh", TAG, OBJECT, COMMIT, artifacts],
                                env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert (result.returncode == 0) == success, result.stderr
        assert set(tmp_path.iterdir()) == before
        return json.loads(state.read_bytes())

    return run


@LINUX
def test_publish_retry_and_conflict(publish):
    first = publish()
    assert first["writes"] == ["create", "upload", "upload", "upload", "edit"]
    assert first["draft"] is False
    assets = first["assets"]
    assert len(assets) == 3 and "SHA256SUMS" in assets
    assert publish(draft=False, assets=assets)["writes"] == []
    assets["SHA256SUMS"] = hashlib.sha256(b"incomplete").hexdigest()
    assert publish(False, draft=False, assets=assets)["writes"] == []
    assert publish(draft=True, assets=assets)["writes"] == ["upload", "edit"]


@LINUX
def test_missing_or_moved_tag_prevents_publication(publish):
    assert publish(False, missing=True)["writes"] == []
    assert publish(False, commit="d" * 40)["writes"] == []
    assert publish(False, object="f" * 40)["writes"] == []
    result = publish(False, move_during_upload=True)
    assert result["draft"] and result["writes"] == ["create", "upload"]


@pytest.mark.parametrize("windows", [True, False])
@pytest.mark.parametrize("tagged", [True, False])
def test_native_verification_before_live_test_and_recording(tmp_path, monkeypatch, windows, tagged):
    """Exercise each CI dispatch without invoking a browser or installing tools."""
    driver = load("verify-ci-package")
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "WINDOWS", windows)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("RELEASE_TAG", TAG if tagged else "")
    monkeypatch.setenv("SOURCE_COMMIT", COMMIT)
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.11.0"\n')
    (tmp_path / "dist").mkdir()
    suffix = "windows-x86_64.zip" if windows else "linux-x86_64.tar.gz"
    archive = tmp_path / "dist" / ("vastarmorai-0.11.0-" + suffix)
    archive.write_bytes(b"artifact")
    monkeypatch.setenv("BUILT_ARCHIVE_SHA256", hashlib.sha256(b"artifact").hexdigest())
    calls = []

    def run(command, cwd, check):
        assert cwd == tmp_path and check
        calls.append(command)

    monkeypatch.setattr(driver.subprocess, "run", run)
    driver.main()
    command = calls[0]
    assert command[0] == ("powershell.exe" if windows else "bash")
    start = command.index("--VerifyArchive")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert command[start + 1:] == ["--Archive", str(archive), "--Sha256", digest] + (["--Tag", TAG] if tagged else [])
    if tagged:
        assert len(calls) == 3
        assert "tests/run-live-session-stack.py" in calls[1]
        assert Path(calls[1][calls[1].index("--launcher") + 1]).name == (
            "vastarmorai-cli.exe" if windows else "vastarmorai-cli"
        )
        assert calls[1][-1] == "tests/check-live-session-browser.py"
        assert calls[2][-5:] == ["record", str(archive), TAG, COMMIT, digest]
        assert (tmp_path / "output").read_text().strip() == f"archive={archive.name}"
    else:
        assert len(calls) == 1 and not (tmp_path / "output").exists()


@pytest.mark.parametrize("digest", [None, "", "z" * 64, "a" * 63, hashlib.sha256(b"staged").hexdigest()])
def test_missing_digest_or_replaced_package_blocks_native_execution(tmp_path, monkeypatch, digest):
    driver = load("verify-ci-package")
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "WINDOWS", False)
    monkeypatch.setenv("RELEASE_TAG", TAG)
    monkeypatch.setenv("SOURCE_COMMIT", COMMIT)
    if digest is None:
        monkeypatch.delenv("BUILT_ARCHIVE_SHA256", raising=False)
    else:
        monkeypatch.setenv("BUILT_ARCHIVE_SHA256", digest)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.11.0"\n')
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "vastarmorai-0.11.0-linux-x86_64.tar.gz").write_bytes(b"replaced")
    monkeypatch.setattr(driver.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected execution"))
    with pytest.raises(SystemExit, match="archive digest|Archive changed"):
        driver.main()

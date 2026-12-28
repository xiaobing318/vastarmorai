"""Exercise the Linux publisher with a local fake gh, without network access."""
from contextlib import contextmanager, nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TAG = "vastarmorai-v0.23.0"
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
    assert workflow.startswith("name: vastarmorai\n")
    assert "dotnet tool install wix --tool-path $tools --version 7.0.1" in workflow
    assert workflow.count("bash scripts/prepare-ci-zstd.sh") == 2
    assert "dist/${{ steps.verify.outputs.package }}" in workflow
    assert "workflow_dispatch:" in workflow and "needs: [resolve, build]" in workflow
    assert "0.23.0" in workflow.split("permissions:", 1)[0]
    assert "sparse-checkout" not in workflow and "working-directory: vastarmorai" not in workflow
    assert workflow.count("contents: write") == 1
    prepare, release = workflow.split("\n  release:\n")
    assert "contents: write" not in prepare and "release-packages.py prepare" in prepare
    assert "needs: [resolve, prepare]" in release and "needs.prepare.outputs.release_sha256" in release
    assert "zstd" not in release and "verified/" not in release and "release-packages.py prepare" not in release
    assert "BUILT_PACKAGE_SHA256: ${{ steps.package.outputs.package_sha256 }}" in workflow
    assert workflow.index("id: package") < workflow.index("--Build --SkipSync") < workflow.index("id: verify")
    assert "needs.resolve.outputs.trusted" in workflow and "needs.resolve.outputs.commit" in workflow
    assert "RUN_LARGE_ARCHIVE_TEST: '1'" in workflow and "--SkipBrowser" not in workflow
    for suffix in ("sh", "ps1"):
        for action in ("Setup", "Check", "BuildUi", "Test", "Build --SkipSync"):
            assert f"vastarmorai-dev.{suffix} --{action}" in workflow


def test_native_materials_exchange_is_required_before_release():
    workflow = (ROOT / ".github/workflows/vastarmorai.yml").read_text(encoding="utf-8")
    build, jobs = workflow.split("\n  materials-exchange:\n")
    exchange, prepare = jobs.split("\n  prepare:\n")
    assert "tests/materials_exchange.py create" in build
    assert "needs.resolve.outputs.materials" not in workflow
    assert "startsWith(steps.target.outputs.tag" not in workflow
    # Every build, including a pull request, must send and receive both exports.
    producer = build[build.index("      - name: Generate synthetic"):]
    for line in (producer + exchange).splitlines():
        if line.strip().startswith("if:"):
            assert line.strip() in {
                "if: always()", "if: runner.os == 'Windows'", "if: runner.os == 'Linux'",
                "if: always() && runner.os == 'Linux'",
            }
    assert "needs: [resolve, build]" in exchange
    assert "runner: windows-2025\n            producer: linux" in exchange
    assert "runner: ubuntu-26.04\n            producer: windows" in exchange
    files = [line.strip().split("/")[-1] for line in build.splitlines()
             if line.strip().startswith("${{ runner.temp }}/materials-exchange/")]
    assert files == ["edition.sqlite3", "materials.sqlite3", "exchange.json"]
    assert "ref: ${{ needs.resolve.outputs.commit }}" in exchange
    assert "run: &build-native" in build and "run: &prepare-project" in build
    assert exchange.index("run: *prepare-project") < exchange.index("run: *build-native") < exchange.index(
        "BUILT_PACKAGE_SHA256: ${{ steps.package.outputs.package_sha256 }}") < exchange.index("tests/materials_exchange.py verify")
    assert "run: *clean-exchange" in exchange and "run: *remove-chrome-profile" in exchange
    assert "actions/upload-artifact" not in exchange and "verified-" not in exchange
    assert "needs: [resolve, build, materials-exchange]" in prepare


def test_materials_exchange_validates_commit_origin_checksum_and_mcp(tmp_path, monkeypatch, capsys):
    from tests import materials_exchange as exchange
    from vastarmorai_service_manager import cli

    folder = tmp_path / "exchange"
    exchange.create(folder, COMMIT)
    assert {file.name for file in folder.iterdir()} == {"exchange.json", "materials.sqlite3", "edition.sqlite3"}
    root = tmp_path / "consumer"
    root.mkdir()
    monkeypatch.setenv("VASTARMORAI_HOME", str(root / "迁入库"))
    calls = []

    def invoke(args, *, refused=False):
        calls.append((args[0], "--Replace" in args))
        assert cli.main(args) == int(refused)
        out, err = capsys.readouterr()
        return err if refused else out

    exchange._verify_files(folder, exchange._PLATFORM, COMMIT)
    exchange._exercise(folder, root, invoke)
    assert calls == [("--Initialize", False), ("--ImportMaterials", False),
                     ("--ImportMaterials", False), ("--ImportMaterials", True)]
    with pytest.raises(ValueError, match="mismatch"):
        exchange.verify(folder, exchange._PLATFORM, "b" * 40)
    with pytest.raises(ValueError, match="mismatch"):
        exchange.verify(folder, "other", COMMIT)
    extra = folder / "unexpected.txt"
    extra.touch()
    with pytest.raises(ValueError, match="mismatch"):
        exchange.verify(folder, exchange._PLATFORM, COMMIT)
    extra.unlink()
    for name in ("edition.sqlite3", "materials.sqlite3"):
        path = folder / name
        data = path.read_bytes()
        path.write_bytes(data + b"changed")
        with pytest.raises(ValueError, match="mismatch"):
            exchange.verify(folder, exchange._PLATFORM, COMMIT)
        path.write_bytes(data)


@LINUX
def test_ci_uses_generic_amd64_zstd_even_with_shadowing_binary(tmp_path):
    from scripts.installer_tools import LINUX_SHA256

    for name, body in (("sudo", 'echo "$@" >> "$RUNNER_TEMP/apt.log"'), ("zstd", "exit 42")):
        program = tmp_path / name
        program.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        program.chmod(0o755)
    path_file = tmp_path / "actions path"
    env = dict(os.environ, RUNNER_TEMP=str(tmp_path), GITHUB_PATH=str(path_file),
               PATH=f"{tmp_path}:/usr/bin")
    subprocess.run(["bash", SCRIPTS / "prepare-ci-zstd.sh"], env=env, check=True)
    commands = (tmp_path / "apt.log").read_text().splitlines()
    assert len(commands) == 2 and all("APT::Architecture-Variants=amd64v1" in cmd for cmd in commands)
    assert "--reinstall zstd=1.5.7+*" in commands[1]
    tools = Path(path_file.read_text().strip())
    assert tools.is_relative_to(tmp_path)
    assert hashlib.sha256((tools / "zstd").read_bytes()).hexdigest() in LINUX_SHA256
    env["PATH"] = str(tools) + ":" + env["PATH"]
    assert b"v1.5.7," in subprocess.check_output(["zstd", "--version"], env=env, stderr=subprocess.STDOUT)


@pytest.mark.parametrize("abort", [False, True])
def test_browser_workspace_is_owned_and_reclaimed(tmp_path, monkeypatch, abort):
    from scripts.chrome import chrome_workspace

    monkeypatch.setenv("VASTARMORAI_BROWSER_TMPDIR", str(tmp_path))
    with pytest.raises(InterruptedError) if abort else nullcontext():
        with chrome_workspace() as env:
            profile = Path(env["TMPDIR"])
            assert profile.parent == tmp_path and profile.is_dir()
            assert env["TMP"] == env["TEMP"] == env["VASTARMORAI_BROWSER_TMPDIR"] == str(profile)
            (profile / "SingletonSocket").touch()
            if abort:
                raise InterruptedError
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bad_tag", [
    "vastarmorai-v0.11.0", "vastarmorai-v256.0.0", "vastarmorai-v0.256.0", "vastarmorai-v1.2.65536",
    "", "v0.12.0", "vastarmorai-v00.12.0", "vastarmorai-v0.011.0", "vastarmorai-v0.12.0-rc1",
    "vastarmorai-v0.12.01", "vastarmorai-v1.2.3\n", "vastarmorai-v1.2.3;echo bad", "refs/heads/main",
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
        f"contents/pyproject.toml?ref={COMMIT}": b'[project]\nversion = "0.23.0"',
    }
    monkeypatch.setattr(target, "api", lambda path, raw=False: responses[path] if raw else json.dumps(responses[path]))
    return target, responses


@pytest.mark.parametrize("tag", ["vastarmorai-v0.12.0", "vastarmorai-v0.22.65535"])
@pytest.mark.parametrize("trigger", ["workflow_dispatch", "push"])
def test_legacy_rebuild_stops_before_tag_lookup(tmp_path, event, monkeypatch, trigger, tag):
    target, _ = event
    monkeypatch.setattr(target, "api", lambda *a, **kw: pytest.fail("contacted GitHub"))
    monkeypatch.setenv("GITHUB_EVENT_NAME", trigger)
    monkeypatch.setenv("INPUT_TAG", tag)
    if trigger == "push":
        monkeypatch.setenv("GITHUB_REF", "refs/tags/" + tag)
        (tmp_path / "event").write_text(json.dumps({"deleted": False, "after": COMMIT}))
    with pytest.raises(SystemExit, match=r"0\.23\.0"):
        target.resolve_event()
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("trigger,ref", [("pull_request", "refs/pull/42/merge"), ("push", "refs/heads/main")])
def test_untagged_build_uses_event_commit(tmp_path, event, monkeypatch, trigger, ref):
    target, _ = event
    monkeypatch.setenv("GITHUB_EVENT_NAME", trigger)
    monkeypatch.setenv("GITHUB_REF", ref)
    target.resolve_event()
    assert (tmp_path / "output").read_text().splitlines() == [
        "tag=", "object=", "commit=" + "d" * 40, "trusted=" + "e" * 40,
    ]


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
    responses[f"contents/pyproject.toml?ref={COMMIT}"] = b'[project]\nversion = "0.23.1"'
    with pytest.raises(SystemExit, match="project version"):
        target.resolve_event()
    assert not (tmp_path / "output").exists()


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    packages = load("release-packages")
    version = TAG.removeprefix("vastarmorai-v")
    directory = tmp_path / "verified artifacts"
    for platform, suffix in packages.SUFFIX.items():
        bundle = directory / platform
        bundle.mkdir(parents=True)
        package = bundle / f"vastarmorai-{version}-{platform}-x86_64.{suffix}"
        package.write_bytes(platform.encode() * 4096 + version.encode())
        record = packages.manifest(bundle, platform, "vastarmorai-v" + version, COMMIT)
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


def test_package_cannot_change_during_release_staging(artifacts, tmp_path, monkeypatch):
    packages = load("release-packages")
    stage = tmp_path / "staged"
    stage.mkdir()
    monkeypatch.setattr(packages.shutil, "copyfileobj", lambda source, target, limit: target.write(b"changed"))
    with pytest.raises(SystemExit, match="during staging"):
        packages.validate_downloads(artifacts, TAG, COMMIT, stage)


@LINUX
def test_release_rejects_links_and_unverified_files(artifacts):
    packages = load("release-packages")
    folder = artifacts / "linux"
    package, = folder.glob("*.deb")
    source = artifacts.parent / "external.deb"
    package.rename(source)
    package.symlink_to(source)
    with pytest.raises(SystemExit, match="invalid linux package"):
        packages.validate_downloads(artifacts, TAG, COMMIT)
    package.unlink()
    source.rename(package)
    (folder / "update.json").write_bytes(b"untrusted")
    with pytest.raises(SystemExit, match="artifact contents"):
        packages.validate_downloads(artifacts, TAG, COMMIT)


FAKE_GH = '''#!/usr/bin/env python3
import hashlib, json, os, sys
from pathlib import Path

state = Path(os.environ["FAKE_GH_STATE"])
data = json.loads(state.read_bytes())
args = sys.argv[1:]
tag = data["tag"]
if args[0] == "api":
    endpoint = next(value for value in args[1:] if value == "graphql" or value.startswith("repos/"))
    if "/git/ref/tags/" in endpoint:
        if data["missing"]:
            sys.exit(1)
        print(json.dumps({"ref":"refs/tags/" + tag, "object":{"type":"tag", "sha":data["object"]}}))
    elif "/git/tags/" in endpoint:
        print(json.dumps({"object":{"type":"commit", "sha":data["commit"]}}))
    elif endpoint == "graphql":
        if data["draft"] is not None:
            print("123")
    elif "/releases?" in endpoint:
        assert "RELEASE_SHA256" not in os.environ
        assert "--paginate" in args and "--slurp" in args
        if not data.get("previous"):
            print(json.dumps([[]]))
            sys.exit(0)
        previous = []
        for index, (platform, suffix) in enumerate((("linux", "deb"), ("windows", "msi"))):
            payload = platform.encode() * 4096 + b"0.12.0"
            previous.append({"id": index + 1, "name": f"vastarmorai-0.12.0-{platform}-x86_64.{suffix}",
                             "state": "uploaded", "size": len(payload),
                             "digest": "sha256:" + hashlib.sha256(payload).hexdigest()})
        print(json.dumps([[{"tag_name": "vastarmorai-v0.12.0", "draft": False,
                            "prerelease": False, "assets": previous}]]))
    elif "/releases/assets/" in endpoint:
        asset_id = int(endpoint.split("/")[-1])
        if asset_id <= 2:
            assert "RELEASE_SHA256" not in os.environ
            platform = {1: b"linux", 2: b"windows"}[asset_id]
            sys.stdout.buffer.write(b"corrupt" if data.get("corrupt") else platform * 4096 + b"0.12.0")
        else:
            name = sorted(data["assets"])[asset_id - 100]
            if "DELETE" in args:
                assert data["draft"] and name.endswith(".delta.zst")
                del data["assets"][name]
                data["writes"].append("delete")
            else:
                assert name in {"update.json", "SHA256SUMS"}
                sys.stdout.buffer.write(data["metadata"][name].encode())
    elif "/assets?" in endpoint:
        if "--slurp" in args:
            print(json.dumps([[{"name": name, "digest": "sha256:" + data["assets"][name], "id": i,
                                "size": data["sizes"].get(name, 0), "state": "uploaded"}
                               for i, name in enumerate(sorted(data["assets"]), 100)]]))
        else:
            for name, digest in data["assets"].items():
                print(digest, name, sep="  ")
    elif endpoint.endswith("/releases/123"):
        draft = str(data["draft"]).lower()
        print(draft + ("/false/" if "prerelease" in args[-1] else "/") + tag)
    else:
        raise AssertionError(args)
elif args[:2] == ["release", "create"]:
    assert args[2] == tag and "--verify-tag" in args and "--draft" in args
    assert args[args.index("--title") + 1] == "vastarmorai " + tag.removeprefix("vastarmorai-v")
    assert "同源摘要" in args[args.index("--notes") + 1]
    data["draft"] = True
    data["writes"].append("create")
elif args[:2] == ["release", "upload"]:
    name = args[3]
    assert data["draft"] and args[2] == tag and "--clobber" in args
    data["assets"][name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    data["sizes"][name] = Path(name).stat().st_size
    if name in {"SHA256SUMS", "update.json"}:
        data["metadata"][name] = Path(name).read_text()
    if name == "SHA256SUMS":
        data["checksums"] = {file: digest for digest, file in
                             (line.split("  ") for line in Path(name).read_text().splitlines())}
    if name == "update.json":
        data["manifest"] = json.loads(Path(name).read_bytes())
    data["writes"].append("upload")
    if data.get("move_during_upload"):
        data["object"] = "f" * 40
elif args[:2] == ["release", "edit"]:
    assert data["draft"] and args[2] == tag and "--draft=false" in args and "--latest=false" in args
    data["draft"] = False
    data["writes"].append("edit")
else:
    raise AssertionError(args)
state.write_text(json.dumps(data))
'''


@pytest.fixture
def publish(artifacts, tmp_path):
    tag = json.loads((artifacts / "linux" / "verification.json").read_bytes())["tag"]
    state = tmp_path / "state.json"
    gh = tmp_path / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    env = {"PATH": str(tmp_path) + os.pathsep + os.environ["PATH"], "TMPDIR": str(tmp_path),
           "FAKE_GH_STATE": str(state), "GITHUB_REPOSITORY": "test/project",
           "GITHUB_RUN_ID": "42", "GITHUB_RUN_ATTEMPT": "2", "PYTHONDONTWRITEBYTECODE": "1"}

    def run(success=True, *, tamper=None, **changes):
        initial = {"tag": tag, "object": OBJECT, "commit": COMMIT, "missing": False,
                   "draft": None, "assets": {}, "writes": [], "sizes": {}, "metadata": {}}
        state.write_text(json.dumps({**initial, **changes}))
        before = set(tmp_path.iterdir())
        with tempfile.TemporaryDirectory(dir=tmp_path) as temporary:
            stage = Path(temporary) / "release"
            output = Path(temporary) / "output"
            subprocess.run([sys.executable, "-I", "-B", SCRIPTS / "release-packages.py", "prepare",
                            artifacts, tag, COMMIT, stage], check=True, cwd=tmp_path,
                           env={**env, "GITHUB_OUTPUT": str(output)}, timeout=60)
            digest = output.read_text().strip().removeprefix("release_sha256=")
            if tamper:
                tamper(stage)
            result = subprocess.run(["bash", SCRIPTS / "publish-github-release.sh", tag, OBJECT, COMMIT, stage],
                                    env={**env, "RELEASE_SHA256": digest},
                                    cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert (result.returncode == 0) == success, result.stderr
        assert set(tmp_path.iterdir()) == before
        return json.loads(state.read_bytes())

    return run


@LINUX
def test_publish_retry_and_conflict(publish):
    first = publish()
    assert first["writes"] == ["create", "upload", "upload", "upload", "upload", "edit"]
    assert first["draft"] is False
    assets = first["assets"]
    assert set(assets) == {
        "vastarmorai-0.23.0-windows-x86_64.msi", "vastarmorai-0.23.0-linux-x86_64.deb",
        "SHA256SUMS", "update.json",
    }
    assert first["checksums"] == {k: v for k, v in assets.items() if k != "SHA256SUMS"}
    assert publish(draft=False, assets=assets)["writes"] == []
    assets["SHA256SUMS"] = hashlib.sha256(b"incomplete").hexdigest()
    assert publish(False, draft=False, assets=assets)["writes"] == []
    assert publish(draft=True, assets=assets)["writes"] == ["upload", "edit"]


@LINUX
@pytest.mark.parametrize("corrupt", [False, True])
def test_incremental_release_covers_verified_assets_only(publish, corrupt):
    result = publish(previous=True, corrupt=corrupt)
    assets = result["assets"]
    assert result["checksums"] == {k: v for k, v in assets.items() if k != "SHA256SUMS"}
    assert result["manifest"]["version"] == "0.23.0"
    assert set(result["manifest"]["packages"]) == {"windows", "linux"}
    assert len(assets) == (4 if corrupt else 6)
    for platform, item in result["manifest"]["packages"].items():
        assert assets[item["filename"]] == item["sha256"]
        if corrupt:
            assert "delta" not in item
        else:
            delta = item["delta"]
            assert delta["filename"] == f"vastarmorai-0.12.0-to-0.23.0-{platform}-x86_64.delta.zst"
            assert assets[delta["filename"]] == delta["sha256"]


@LINUX
def test_draft_retry_removes_only_proven_obsolete_deltas(publish):
    first = publish(previous=True)
    previous = {key: first[key] for key in ("assets", "sizes", "metadata", "previous")}
    assert len(first["assets"]) == 6
    retry = publish(draft=True, corrupt=True, **previous)
    assert retry["writes"] == ["delete", "delete", "upload", "upload", "edit"]
    assert len(retry["assets"]) == 4
    assert not any(name.endswith(".delta.zst") for name in retry["assets"])

    for changed in ("unknown.txt", "update.json", "SHA256SUMS", next(n for n in first["assets"] if n.endswith(".zst"))):
        modified = {**previous, "assets": {**first["assets"], changed: "0" * 64}}
        result = publish(False, draft=True, corrupt=True, **modified)
        assert result["writes"] == [] and result["assets"] == modified["assets"]


@LINUX
def test_extra_asset_blocks_changes_to_incomplete_draft(publish):
    assets = {"notes.md": "0" * 64}
    result = publish(False, draft=True, assets=assets)
    assert result["writes"] == [] and result["assets"] == assets


@LINUX
def test_tampered_read_only_job_artifact_blocks_all_writes(publish):
    def tamper(stage):
        file, = stage.glob("*.msi")
        file.write_bytes(b"changed")
        (stage / "SHA256SUMS").write_text(hashlib.sha256(b"changed").hexdigest() + "  " + file.name)

    assert publish(False, tamper=tamper)["writes"] == []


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
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.23.0"\n')
    (tmp_path / "dist").mkdir()
    suffix = "windows-x86_64.msi" if windows else "linux-x86_64.deb"
    package = tmp_path / "dist" / ("vastarmorai-0.23.0-" + suffix)
    package.write_bytes(b"artifact")
    monkeypatch.setenv("BUILT_PACKAGE_SHA256", hashlib.sha256(b"artifact").hexdigest())
    calls = []

    staging = tmp_path / "extracted"

    @contextmanager
    def verified_bundle(path, sha256, tag):
        assert path == package and sha256 == hashlib.sha256(b"artifact").hexdigest() and tag == (TAG if tagged else None)
        assert len(calls) == 1
        staging.mkdir()
        try:
            yield staging
        finally:
            staging.rmdir()

    monkeypatch.setitem(sys.modules, "scripts.package_validation", SimpleNamespace(verified_bundle=verified_bundle))

    def run(command, cwd, check, env=None):
        assert cwd == tmp_path and check
        converters = "tests/test_conversion_sandbox.py" in command
        assert staging.is_dir() == (converters or "tests/run-live-session-stack.py" in command)
        if converters:
            assert env["VASTARMORAI_TEST_CONVERTERS"] == str(staging / "converters")
        calls.append(command)

    monkeypatch.setattr(driver.subprocess, "run", run)
    driver.main()
    command = calls[0]
    assert command[0] == ("powershell.exe" if windows else "bash")
    start = command.index("--VerifyPackage")
    digest = hashlib.sha256(package.read_bytes()).hexdigest()
    assert command[start + 1:] == ["--Package", str(package), "--Sha256", digest] + (["--Tag", TAG] if tagged else [])
    assert len(calls) == (4 if tagged else 3)
    assert "tests/test_conversion_sandbox.py" in calls[1]
    assert "tests/run-live-session-stack.py" in calls[2]
    assert not staging.exists()
    assert Path(calls[2][calls[2].index("--launcher") + 1]) == staging / (
        "vastarmorai-cli.exe" if windows else "vastarmorai-cli"
    )
    assert calls[2][-4:] == [sys.executable, "-I", "-B", "tests/check-live-session-browser.py"]
    if tagged:
        assert calls[3][-5:] == ["record", str(package), TAG, COMMIT, digest]
        assert (tmp_path / "output").read_text().strip() == f"package={package.name}"
    else:
        assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("digest", [None, "", "z" * 64, "a" * 63, hashlib.sha256(b"staged").hexdigest()])
def test_missing_digest_or_replaced_package_blocks_native_execution(tmp_path, monkeypatch, digest):
    driver = load("verify-ci-package")
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "WINDOWS", False)
    monkeypatch.setenv("RELEASE_TAG", TAG)
    monkeypatch.setenv("SOURCE_COMMIT", COMMIT)
    if digest is None:
        monkeypatch.delenv("BUILT_PACKAGE_SHA256", raising=False)
    else:
        monkeypatch.setenv("BUILT_PACKAGE_SHA256", digest)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.23.0"\n')
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "vastarmorai-0.23.0-linux-x86_64.deb").write_bytes(b"replaced")
    monkeypatch.setattr(driver.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected execution"))
    with pytest.raises(SystemExit, match="package digest|Package changed"):
        driver.main()

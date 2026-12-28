"""Set VASTARMORAI_TEST_CONVERTERS to a packaged tools directory to require native tests."""

from __future__ import annotations

from base64 import b64decode
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as C
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from zipfile import ZipFile

import psutil
import pytest

from vastarmorai_service_manager.materials_sync import conversion_sandbox as sandbox
from vastarmorai_service_manager.materials_sync.conversion_sandbox import ConversionError, run_converter

if sys.platform == "linux":
    from vastarmorai_service_manager.materials_sync import conversion_sandbox_linux as platform
elif sys.platform == "win32":
    from vastarmorai_service_manager.materials_sync import conversion_sandbox_windows as platform
else:
    pytest.skip("Ubuntu and Windows only", allow_module_level=True)

_PDF = ["--convert-to", "pdf:impress_pdf_Export", "--outdir", "{outdir}", "{input}"]
_GIF = b64decode("R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==")
_BUNDLE = os.getenv("VASTARMORAI_TEST_CONVERTERS")
_PROBE = bool(_BUNDLE) or os.getenv("VASTARMORAI_TEST_SANDBOX") == "1"
_probe = pytest.mark.skipif(not _PROBE, reason="requires a native C compiler")
_native = pytest.mark.skipif(not _BUNDLE, reason="requires packaged converters")


def _tool(directory: Path, tool="ffprobe") -> Path:
    job = sandbox.Job(tool, directory, (), ".gif", None, 1024, 0, None)
    path = directory / job.executable
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def _probe_status(code):
    stage, error = divmod(code, 65536)
    names = {1: "GetEnvironmentVariableW(TMPDIR)", 40: "profile TEMP marker", 41: "job TEMP marker",
             3: "GetEnvironmentVariableW(TEMP)", 4: "GetEnvironmentVariableW(TMP)", 5: "GetTempPathW",
             6: "unexpected TEMP", 7: "unexpected TMP", 8: "unexpected GetTempPathW",
             45: "HOME", 46: "LOCALAPPDATA", 47: "profile suffix", 60: "list user directory",
             61: "create in user directory", 62: "read user file", 63: "write user file"}
    group, op = divmod(stage, 10)
    operations = ("GetFileAttributesW", "SetCurrentDirectoryW", "CreateFileW", "WriteFile",
                  "SetFilePointer", "ReadFile", "CloseHandle", "DeleteFileW")
    if group in (1, 2, 3) and op < len(operations):
        names[stage] = ("output", "TMPDIR", "TEMP")[group - 1] + " " + operations[op]
    return f"probe stage {stage} {names.get(stage, 'unknown')} Win32 {error}"


def _convert(tools, **changes):
    options = dict(tool="ffprobe", source=_GIF, args=["{input}"], suffix=".gif", tools=tools)
    options.update(changes)
    try:
        return run_converter(**options)
    except ConversionError as exc:
        if _PROBE:
            # Preserve stage and numeric errors even for expected failures. Avoid
            # printing the command line, user paths, original data or environment.
            cause = exc.__context__ or exc
            stages = [f"{frame.name}:{frame.lineno}" for frame in traceback.extract_tb(cause.__traceback__)
                      if Path(frame.filename).stem.startswith("conversion_sandbox")]
            notes = [*getattr(exc, "__notes__", ())]
            if isinstance(cause, OSError):
                notes.extend(getattr(cause, "__notes__", ()))
            if sys.platform == "win32" and options["args"][-1:] in (["probe"], ["private-access"]):
                for note in tuple(notes):
                    if note.startswith("ffprobe exit ") and (code := int(note.split()[-1])) >= 65536:
                        notes.append(_probe_status(code))
            print("conversion", options["tool"], exc.reason, *stages, *notes)
        raise


@pytest.mark.parametrize("options", [
    {"tool": "sh"}, {"suffix": "/../secret"}, {"suffix": ".gif:secret"}, {"max_output": 0},
    {"max_output": 256 << 20}, {"timeout": float("nan")}, {"output": "../input.pdf"},
    {"tool": "soffice", "output": None}, {"args": ["-i", "a\0b"]},
])
def test_reject_unsafe_requests_without_starting_a_process(tmp_path, options):
    with pytest.raises(ConversionError) as failure:
        _convert(tmp_path, **options)
    assert failure.value.reason == "invalid"


def test_missing_or_unusable_sandbox_does_not_fall_back(tmp_path, monkeypatch):
    with pytest.raises(ConversionError) as failure:
        _convert(tmp_path)
    assert failure.value.reason == "unavailable"

    def unavailable(*args):
        raise OSError(str(tmp_path / "secret"))

    _tool(tmp_path)
    monkeypatch.setattr(platform, "prepare", unavailable)
    with pytest.raises(ConversionError) as failure:
        _convert(tmp_path)
    assert failure.value.reason == "unavailable"
    assert str(tmp_path) not in str(failure.value)
    with pytest.raises(CancelledError):
        _convert(tmp_path, cancelled=lambda: True)


def test_reject_oversized_and_aliased_input_before_launch(tmp_path, monkeypatch):
    _tool(tmp_path)
    monkeypatch.setattr(platform, "prepare", lambda *args: pytest.fail("started a converter"))
    original = tmp_path / "original"
    with original.open("wb") as stream:
        stream.truncate((32 << 20) + 1)
    with pytest.raises(ConversionError) as failure:
        _convert(tmp_path, source=original)
    assert failure.value.reason == "limit"
    original.write_bytes(_GIF)
    alias = tmp_path / "alias"
    os.link(original, alias)
    with pytest.raises(ConversionError):
        _convert(tmp_path, source=alias)


def test_single_lease_is_cancellable_and_released(tmp_path):
    _tool(tmp_path)
    job = sandbox.Job("ffprobe", tmp_path, (), ".gif", None, 1, time.monotonic() + 5, None)
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as worker:
        with platform.lease(job):
            future = worker.submit(_convert, tmp_path, cancelled=stop.is_set)
            time.sleep(0.06)
            assert not future.done()
            stop.set()
            with pytest.raises(CancelledError):
                future.result(timeout=3)
        with platform.lease(job):
            pass


@pytest.mark.parametrize("case", ["restart", "repeat", "hardlink", "extra", "large", "missing"])
def test_office_uses_one_disposable_profile_and_checks_outputs(tmp_path, monkeypatch, case):
    _tool(tmp_path, "soffice")
    seen = []
    profile = []
    canary = tmp_path / "private"
    canary.write_bytes(b"secret")

    @contextmanager
    def prepare(job, root, data):
        out = root / "out"
        out.mkdir()

        @contextmanager
        def launch(stdout):
            args = job.arguments(root / "input.pptx", out, root)
            profile.append(args[0])
            seen.append(root)
            if case in ("restart", "repeat") and (len(seen) == 1 or case == "repeat"):
                yield lambda: 81
                return
            target = out / "input.pdf"
            if case == "hardlink":
                os.link(canary, target)
            elif case != "missing":
                target.write_bytes(b"PDF" if case != "large" else bytes(33))
            if case == "extra":
                (out / "private.txt").write_bytes(b"extra")
            yield lambda: 0

        yield launch

    monkeypatch.setattr(platform, "prepare", prepare)
    options = dict(tool="soffice", suffix=".pptx", args=_PDF, output="input.pdf", max_output=32)
    if case == "restart":
        assert _convert(tmp_path, **options) == b"PDF"
        assert profile[0] == profile[1] and profile[0].startswith("-env:UserInstallation=file:")
    else:
        with pytest.raises(ConversionError):
            _convert(tmp_path, **options)
    assert len(seen) == (2 if case in ("restart", "repeat") else 1)
    assert all(not root.exists() for root in seen)
    assert canary.read_bytes() == b"secret"


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    tools = tmp_path_factory.mktemp("native") / "converters"
    program = _tool(tools)
    source = Path(__file__).with_name("conversion_sandbox_probe.c")
    compiler = shutil.which("gcc") or shutil.which("clang")
    if sys.platform == "win32":
        gcc = Path(os.environ.get("MSYS2_ROOT", r"C:\msys64")) / "ucrt64/bin/gcc.exe"
        if gcc.is_file():
            compiler = str(gcc)
    assert compiler, "a C compiler is required for the opt-in native security checks"
    command = [compiler, str(source), "-o", str(program)]
    if sys.platform == "win32":
        command.extend(("-lws2_32", "-ladvapi32"))
        if "gcc" in Path(compiler).name.lower():
            command.append("-municode")
    env = os.environ.copy()
    env["PATH"] = str(Path(compiler).parent) + os.pathsep + env["PATH"]
    subprocess.run(command, check=True, cwd=tools, env=env)
    return tools


@pytest.fixture
def profile_cleanup(monkeypatch):
    profiles = []
    if sys.platform == "win32":
        stage = platform._stage

        def observe(job, root, data, sid, profile):
            profiles.append(profile)
            executable, args, env = stage(job, root, data, sid, profile)
            suffix = Path(profile.name) / "AC" / "Temp"
            local = root / "home" / "AppData" / "Local" / "Packages" / suffix
            native = profile / "AC" / "Temp"
            assert local.is_dir() and native.is_dir()
            assert Path(env["TEMP"]) == Path(env["TMP"]) == local
            env["VAI_PROBE_LOCAL_TEMP"] = str(local)
            env["VAI_PROBE_PROFILE_TEMP"] = str(native)
            env["VAI_PROBE_PACKAGE_SUFFIX"] = "\\" + str(suffix)
            return executable, args, env

        monkeypatch.setattr(platform, "_stage", observe)
    yield
    assert len(profiles) == len(set(profiles))
    for profile in profiles:
        with pytest.raises(FileNotFoundError):
            profile.lstat()


@_probe
@pytest.mark.usefixtures("profile_cleanup")
@pytest.mark.parametrize("all_packages", [False, True] if sys.platform == "win32" else [False])
def test_real_process_can_only_read_staged_data_and_cannot_connect(probe, tmp_path, monkeypatch, all_packages):
    _check_isolation(probe, tmp_path, monkeypatch, all_packages)


def _check_isolation(probe, tmp_path, monkeypatch, all_packages):
    directory = tmp_path / "canary"
    directory.mkdir()
    if all_packages:
        temporary = tmp_path / "临时 目录"
        temporary.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(temporary))
        # A normal AppContainer can read this file. LPAC must still be denied.
        owner = platform._token_info(platform.HANDLE(-1), 1)
        platform._access(directory, platform._sid_text(platform._PTR.from_buffer(owner)), "S-1-15-2-1")
    secret = directory / "private.txt"
    secret.write_bytes(b"secret")
    source = tmp_path / "original.gif"
    source.write_bytes(b"x")
    monkeypatch.setenv("VAI_PROBE_SECRET", "secret")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        args = ["{outdir}", "{input}", str(secret), str(listener.getsockname()[1]), "probe"]
        try:
            assert _convert(probe, source=source, args=args) == b"isolated"
        except ConversionError:
            if sys.platform == "win32":
                print(_convert(probe, args=["locations"]).decode("ascii"))
            raise
    if all_packages:
        assert not list(temporary.iterdir())
    assert secret.read_bytes() == b"secret"
    assert source.read_bytes() == b"x"


@_probe
@pytest.mark.usefixtures("profile_cleanup")
def test_real_startup_refuses_an_incomplete_sandbox(probe, monkeypatch, tmp_path):
    reached = []
    if sys.platform == "linux":
        monkeypatch.setattr(platform, "_LIBS", tmp_path)
    else:
        def reject_token(*args):
            reached.append(True)
            raise OSError("injected token verification failure")

        monkeypatch.setattr(platform, "_verify", reject_token)
    with pytest.raises(ConversionError) as failure:
        _convert(probe, args=["sleep"], timeout=5)
    assert failure.value.reason == "unavailable"
    if sys.platform == "win32":
        assert reached


@_probe
@pytest.mark.usefixtures("profile_cleanup")
def test_real_limits_cancellation_and_cleanup(probe):
    temporary = Path(tempfile.gettempdir())
    before = set(temporary.glob("vai-convert-*"))
    with pytest.raises(ConversionError) as failure:
        _convert(probe, args=["flood"], max_output=128, timeout=5)
    assert failure.value.reason == "limit"
    with pytest.raises(ConversionError) as failure:
        _convert(probe, args=["sleep"], timeout=0.2)
    assert failure.value.reason == "timeout"
    children = set()

    def cancel():
        for process in psutil.Process().children(recursive=True):
            try:
                if process.name().lower().startswith("ffprobe"):
                    children.add(process)
            except psutil.NoSuchProcess:
                pass
        return bool(children)

    with pytest.raises(CancelledError):
        _convert(probe, args=["sleep"], timeout=5, cancelled=cancel)
    assert children
    _, alive = psutil.wait_procs(children, timeout=3)
    assert not alive
    assert set(temporary.glob("vai-convert-*")) == before


@_native
def test_packaged_ffprobe_and_ffmpeg():
    tools = Path(_BUNDLE)
    args = ["-v", "error", "-of", "json", "-show_streams", "{input}"]
    row = json.loads(_convert(tools, args=args))["streams"][0]
    assert (row["codec_name"], row["width"], row["height"]) == ("gif", 1, 1)
    args = ["-v", "error", "-i", "{input}", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"]
    assert _convert(tools, tool="ffmpeg", args=args).startswith(b"\x89PNG\r\n\x1a\n")


@contextmanager
def _compatibility_probe(monkeypatch, policy):
    """Select one fixed Windows test policy before creating the suspended process."""
    if policy == "AppContainer":
        attributes, verify = platform._attributes, platform._verify

        def standard(stack, items):
            # Keep the handle list, zero-capability container and job. The
            # ordinary AppContainer includes the ALL APPLICATION PACKAGES group.
            assert {key for key, _ in items} == {0x20002, 0x20009, 0x2000D, 0x2000F}
            return attributes(stack, [(key, value) for key, value in items if key != 0x2000F])

        def verify_standard(process, capabilities, job):
            assert capabilities.count == 0
            verify(process, capabilities, job, all_packages=True)

        with monkeypatch.context() as patch:
            patch.setattr(platform, "_attributes", standard)
            patch.setattr(platform, "_verify", verify_standard)
            yield
        return
    assert policy in ("lpacRegistryRead", "registryRead")
    ptr, dword = platform._PTR, platform.DWORD
    derive = platform._api(C.WinDLL("kernelbase", use_last_error=True), "DeriveCapabilitySidsFromName",
                           platform.BOOL, platform.LPCWSTR, ptr, ptr, ptr, ptr)
    groups, caps = C.POINTER(ptr)(), C.POINTER(ptr)()
    n_groups, n_caps = dword(), dword()
    platform._require(derive(policy, C.byref(groups), C.byref(n_groups),
                             C.byref(caps), C.byref(n_caps)), "DeriveCapabilitySidsFromName")
    try:
        assert n_caps.value == 1
        grant = platform._Group(caps[0], 4)  # SE_GROUP_ENABLED
        with monkeypatch.context() as patch:
            patch.setattr(platform, "_capabilities",
                          lambda sid: platform._Capabilities(sid, C.addressof(grant), 1, 0))
            yield
    finally:
        for array, size in ((groups, n_groups), (caps, n_caps)):
            for index in range(size.value):
                platform._free(array[index])
            platform._free(array)


def _system_libraries(probe):
    # The actual conversion below is the pass/fail criterion. Some Windows
    # images resolve imports via KnownDLLs or side-by-side assemblies.
    manifest = (b'<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">'
                b'<trustInfo xmlns="urn:schemas-microsoft-com:asm.v3"><security><requestedPrivileges>'
                b'<requestedExecutionLevel level="asInvoker" uiAccess="false"/>'
                b'</requestedPrivileges></security></trustInfo></assembly>')
    status = _convert(probe, args=["{input}", "system-libraries"],
                      source=manifest, suffix=".manifest").decode("ascii")
    print(status)
    assert "system libraries checked=40 " in status
    return "probe manifest=0" in status and "mpr.dll " not in status


def _check_private_directory(probe):
    # Create a unique synthetic fixture with normal inherited profile ACLs.
    # Never open an existing document, list a real directory or edit its ACL.
    profile = sandbox.checked_path(Path.home())
    assert profile == Path(os.environ["VASTARMORAI_HOME"]) / "profile"
    profile.mkdir(exist_ok=True)  # The isolated pytest profile starts empty.
    directory = profile / (".vai-private-test-" + uuid.uuid4().hex)
    directory.mkdir()
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete_on_close=False) as file:
            file.write(b"private")
            file.close()
            result = _convert(probe, args=[str(directory), file.name, "private-access"])
            assert result == b"denied"
    finally:
        directory.rmdir()


@contextmanager
def _checked_policy(probe, monkeypatch, tmp_path, policy):
    print("testing", policy)
    with monkeypatch.context() as patch, _compatibility_probe(patch, policy):
        _check_private_directory(probe)
        folder = tmp_path / policy
        folder.mkdir()
        with patch.context() as control:
            _check_isolation(probe, folder, control, policy != "AppContainer")
        print("profile, external file and network denied")
        yield _system_libraries(probe)


@_probe
@pytest.mark.usefixtures("profile_cleanup")
@pytest.mark.skipif(sys.platform != "win32", reason="Tests Windows runtime loader")
def test_windows_system_libraries(probe, monkeypatch, tmp_path):
    _system_libraries(probe)
    for policy in ("AppContainer", "lpacRegistryRead", "registryRead"):
        with _checked_policy(probe, monkeypatch, tmp_path, policy):
            pass


def _office_loader_report(probe, monkeypatch, tmp_path):
    _system_libraries(probe)
    stage = platform._stage

    def inspect(job, root, data, sid, profile):
        office = replace(job, tool="soffice", tools=Path(_BUNDLE).absolute())
        executable, _, env = stage(office, root, data, sid, profile)
        diagnostic = executable.with_name("office-probe.exe")
        # New file in the disposable read-only program directory, inheriting
        # exactly the same package ACE as soffice.bin. Never edit the bundle.
        with (job.tools / job.executable).open("rb") as src, diagnostic.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        return diagnostic, ["program-libraries"], env

    with monkeypatch.context() as patch:
        patch.setattr(platform, "_stage", inspect)
        print(_convert(probe, args=["program-libraries"], timeout=120).decode("ascii"))
    for policy in ("AppContainer", "lpacRegistryRead", "registryRead"):
        with _checked_policy(probe, monkeypatch, tmp_path, policy) as ready:
            if policy != "AppContainer" and not ready:
                continue
            try:
                data = _convert(Path(_BUNDLE), tool="soffice", args=_PDF, output="input.pdf",
                                source=_presentation(), suffix=".pptx", timeout=120)
            except ConversionError:
                print(policy, "Impress failed")
                with monkeypatch.context() as patch:
                    patch.setattr(platform, "_stage", inspect)
                    print(_convert(probe, args=["program-libraries"], timeout=120).decode("ascii"))
            else:
                print(policy, "PDF", data.startswith(b"%PDF-"), "Latin", b"LiberationSans" in data,
                      "CJK", b"NotoSansCJKsc" in data, "picture", b"/Subtype/Image" in data.replace(b" ", b""))


def _presentation() -> bytes:
    """One slide with explicit Latin/CJK fonts and a linked in-package image."""
    target = BytesIO()
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006/relationships"
    drawing = "http://schemas.openxmlformats.org/drawingml/2006/main"
    presentation = "http://schemas.openxmlformats.org/presentationml/2006/main"
    types = "application/vnd.openxmlformats-officedocument.presentationml"

    def relationship(kind, path):
        return (f'<Relationships xmlns="{package}"><Relationship Id="rId1" Type="{office}/{kind}" '
                f'Target="{path}"/></Relationships>')

    with ZipFile(target, "w") as archive:
        archive.writestr("[Content_Types].xml", f"""
            <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
              <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
              <Default Extension="gif" ContentType="image/gif"/>
              <Override PartName="/ppt/presentation.xml" ContentType="{types}.presentation.main+xml"/>
              <Override PartName="/ppt/slides/slide1.xml" ContentType="{types}.slide+xml"/>
            </Types>""")
        archive.writestr("_rels/.rels", relationship("officeDocument", "ppt/presentation.xml"))
        archive.writestr("ppt/presentation.xml", f"""
            <p:presentation xmlns:p="{presentation}" xmlns:r="{office}">
              <p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>
              <p:sldSz cx="9144000" cy="6858000"/>
            </p:presentation>""")
        archive.writestr("ppt/_rels/presentation.xml.rels", relationship("slide", "slides/slide1.xml"))
        archive.writestr("ppt/slides/_rels/slide1.xml.rels", relationship("image", "../media/image.gif"))
        archive.writestr("ppt/media/image.gif", _GIF)
        archive.writestr("ppt/slides/slide1.xml", f"""
            <p:sld xmlns:p="{presentation}" xmlns:r="{office}" xmlns:a="{drawing}">
              <p:cSld><p:spTree>
                <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
                <p:grpSpPr/>
                <p:sp>
                  <p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
                  <p:spPr><a:xfrm><a:off x="100000" y="200000"/><a:ext cx="6000000" cy="1200000"/></a:xfrm>
                    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                  </p:spPr>
                  <p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r>
                    <a:rPr lang="zh-CN" sz="2400"><a:latin typeface="Liberation Sans"/>
                      <a:ea typeface="Noto Sans CJK SC"/></a:rPr>
                    <a:t>中文 Example</a:t>
                  </a:r></a:p></p:txBody>
                </p:sp>
                <p:pic>
                  <p:nvPicPr><p:cNvPr id="3" name="Picture"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
                  <p:blipFill><a:blip r:embed="rId1"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
                  <p:spPr><a:xfrm><a:off x="100000" y="2200000"/><a:ext cx="300000" cy="300000"/></a:xfrm>
                    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                  </p:spPr>
                </p:pic>
              </p:spTree></p:cSld>
            </p:sld>""")
    return target.getvalue()


@_native
@pytest.mark.usefixtures("profile_cleanup")
def test_packaged_impress_renders_bilingual_pptx_and_picture(probe, monkeypatch, tmp_path):
    try:
        data = _convert(Path(_BUNDLE), tool="soffice", args=_PDF, output="input.pdf",
                        source=_presentation(), suffix=".pptx", timeout=120)
    except ConversionError:
        if sys.platform == "win32":
            _office_loader_report(probe, monkeypatch, tmp_path)
        raise
    assert data.startswith(b"%PDF-")
    assert b"LiberationSans" in data and b"NotoSansCJKsc" in data
    assert b"/Subtype/Image" in data.replace(b" ", b"")


@_native
def test_packaged_media_inputs_match_their_visible_sources():
    from PySide6.QtGui import QImage
    from tests import scenario_fixtures as fixtures
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments

    # The same synthetic media exercise the compiled tools in the installed package
    # and in the isolated preflight. Compare images before invoking any model.
    tools = Path(_BUNDLE)
    corpus = {case.key: case for case in fixtures.cases(502)}
    slides = corpus["pptx"]
    params = {k: {"type": "boolean", "value": "false"} for k in ("ExportHiddenSlides", "ExportNotesPages")}
    args = ["--convert-to", "pdf:impress_pdf_Export:" + json.dumps(params), "--outdir", "{outdir}", "{input}"]
    pdf = _convert(tools, tool="soffice", args=args, output="input.pdf", suffix=".pptx", source=slides.data)
    rendered = list(iter_fragments("slides.pdf", pdf))
    assert len(rendered) == 3 and all(page["image"] for page in rendered)
    text = ["".join(page["text"].split()) for page in rendered]
    assert not any(marker in page for marker in slides.forbidden for page in text)
    assert "".join(slides.facts[-1].original.split()) in text[-1]

    for key, codec in (("gif", "gif"), ("mp4", "h264"), ("webm", "vp9")):
        case = corpus[key]
        kwargs = dict(source=case.data, suffix=Path(case.name).suffix)
        args = ["-v", "error", "-show_entries", "stream=codec_name:frame=best_effort_timestamp_time",
                "-of", "json", "{input}"]
        info = json.loads(_convert(tools, args=args, **kwargs))
        assert [s["codec_name"] for s in info["streams"]] == [codec]
        assert len(info["frames"]) == len(case.frame_ms)
        for item in case.facts:
            index = item.frame - 1
            assert round(float(info["frames"][index]["best_effort_timestamp_time"]) * 1000) == sum(case.frame_ms[:index])
            args = ["-v", "error", "-xerror", "-i", "{input}", "-vf", rf"select=eq(n\,{index})",
                    "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"]
            frame = QImage.fromData(_convert(tools, tool="ffmpeg", args=args, **kwargs))
            reference = QImage.fromData(fixtures.reference_frame(key, item.frame, 502))
            assert not frame.isNull() and frame.size() == reference.size()
            # Allow chroma subsampling and lossy codec rounding, never a different scene.
            errors = [abs(v - w) for x in range(0, frame.width(), 7) for y in range(0, frame.height(), 7)
                      for v, w in zip(frame.pixelColor(x, y).getRgb()[:3], reference.pixelColor(x, y).getRgb()[:3])]
            assert sum(errors) / len(errors) < 6

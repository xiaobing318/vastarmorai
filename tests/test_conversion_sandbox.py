"""Set VASTARMORAI_TEST_CONVERTERS to a packaged tools directory to require native tests."""

from __future__ import annotations

from base64 import b64decode
from collections import Counter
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
             50: "CreateActCtxW", 51: "LoadLibraryExW(MPR)", 52: "office result",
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
            if sys.platform == "win32" and options["args"][-1:] in (["probe"], ["office-probe"]):
                for note in tuple(notes):
                    if note.startswith(("ffprobe exit ", "soffice exit ")) and (code := int(note.split()[-1])) >= 65536:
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
        command.append("-lws2_32")
        if "gcc" in Path(compiler).name.lower():
            command.append("-municode")
    env = os.environ.copy()
    env["PATH"] = str(Path(compiler).parent) + os.pathsep + env["PATH"]
    subprocess.run(command, check=True, cwd=tools, env=env)
    if sys.platform == "win32":
        shutil.copyfile(program, _tool(tools, "soffice"))
    return tools


def _office_probe(tools, *, args, **options):
    return _convert(tools, tool="soffice", args=[*args, "{output}", "office-probe"],
                    output="input.pdf", **options)


@pytest.fixture
def profile_cleanup(monkeypatch):
    profiles = []
    if sys.platform == "win32":
        stage = platform._stage

        def observe(job, root, data, sid, profile):
            profiles.append(profile)
            office_probe = job.tool == "soffice"
            request = replace(job, args=tuple(_PDF), suffix=".pptx") if office_probe else job
            executable, args, env = stage(request, root, data, sid, profile)
            if office_probe:
                assert executable.name == "vai-impress.exe" and not args
                assert env["LOK_ALLOWED_EXTREF_PATHS"] and not any(env["LOK_ALLOWED_EXTREF_PATHS"].split(":"))
                assert env["SAL_LOK_OPTIONS"] == "unipoll"
                security = root / "home/profile/user/registrymodifications.xcu"
                assert security.read_bytes() == platform._OFFICE_SECURITY
                # Only the compiled C fixture accepts diagnostic arguments.
                args = job.arguments(root / "input.pptx", root / "out", root / "home")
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


def _check_isolation(probe, tmp_path, monkeypatch, all_packages, *, office=False):
    convert = _office_probe if office else _convert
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
            assert convert(probe, source=source, args=args) == b"isolated"
        except ConversionError:
            if sys.platform == "win32":
                print(convert(probe, args=["locations"]).decode("ascii"))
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
        def reject_token(*args, **kwargs):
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
            result = _office_probe(probe, args=[str(directory), file.name, "private-access"])
            assert result == b"denied"
    finally:
        directory.rmdir()


@_probe
@pytest.mark.usefixtures("profile_cleanup")
@pytest.mark.skipif(sys.platform != "win32", reason="Tests Windows runtime loader")
def test_windows_system_libraries(probe, monkeypatch, tmp_path):
    _check_private_directory(probe)
    _check_isolation(probe, tmp_path, monkeypatch, False, office=True)
    manifest = (b'<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">'
                b'<trustInfo xmlns="urn:schemas-microsoft-com:asm.v3"><security><requestedPrivileges>'
                b'<requestedExecutionLevel level="asInvoker" uiAccess="false"/>'
                b'</requestedPrivileges></security></trustInfo></assembly>')
    assert _office_probe(probe, args=["{input}", "system-libraries"],
                         source=manifest, suffix=".manifest") == b"loaded"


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


def _office_waits(process):
    """Classify waits and windows of the synthetic test process only."""
    api = platform._api
    ptr, dword = platform._PTR, platform.DWORD
    user = C.WinDLL("user32", use_last_error=True)
    adv = platform._SECURITY
    callback = C.WINFUNCTYPE(platform.BOOL, ptr, C.c_ssize_t)
    enumerate_windows = api(user, "EnumThreadWindows", platform.BOOL, dword, callback, C.c_ssize_t)
    owner = api(user, "GetWindowThreadProcessId", dword, ptr, ptr)
    get_class = api(user, "GetClassNameW", C.c_int, ptr, platform.LPWSTR, C.c_int)
    windows, waits = Counter(), Counter()

    @callback
    def classify(window, _):
        pid = dword()
        owner(window, C.byref(pid))
        if pid.value == process.pid:
            name = C.create_unicode_buffer(128)
            get_class(window, name, len(name))
            known = {"#32770", "SALFRAME", "SALSUBFRAME", "SALCOMMWND", "SALTMPRFRM",
                     "OLEMAINTHREADWNDCLASS", "IME", "MSCTFIME UI", "TOOLTIPS_CLASS32"}
            cls = name.value.upper()
            windows[cls if cls in known else "other"] += 1
        return True

    class Node(C.Structure):
        # WAITCHAIN_NODE_INFO on x64. Leave the object name and thread data opaque.
        _fields_ = [("kind", dword), ("status", dword), ("detail", C.c_uint64 * 34)]

    kinds = ("?", "critical", "message", "mutex", "alpc", "com", "thread-wait",
             "process-wait", "thread", "activation", "unknown", "socket", "smb")
    query = api(adv, "GetThreadWaitChain", platform.BOOL, ptr, C.c_size_t, dword, dword, ptr, ptr, ptr)
    session = api(adv, "OpenThreadWaitChainSession", ptr, dword, ptr)(0, None)
    try:
        for thread in process.threads()[:24]:
            enumerate_windows(thread.id, classify, 0)
            nodes, count, cycle = (Node * 16)(), dword(16), platform.BOOL()
            # No out-of-process traversal, COM callbacks or object names.
            if session and query(session, 0, 0, thread.id, C.byref(count), nodes, C.byref(cycle)):
                chain = tuple((kinds[n.kind] if n.kind < len(kinds) else "?", n.status)
                              for n in nodes[:count.value])
                waits[(bool(cycle.value), chain)] += 1
            else:
                waits[("unavailable", C.get_last_error())] += 1
    finally:
        if session:
            api(adv, "CloseThreadWaitChainSession", None, ptr)(session)
    print("Impress window classes", dict(windows), "wait chains", dict(waits))


def _observe_office_startup(monkeypatch):
    """Observe only the synthetic slide. Keep paths, log lines and window text private."""
    prepare, poll = platform.prepare, platform._poll
    started = time.monotonic()
    thresholds = [25, 10, 3, 1]

    def trace_poll(job, handle):
        result = poll(job, handle)
        elapsed = time.monotonic() - started
        if result is not None:
            print("Impress exit", result, "after", round(elapsed, 2))
        elif thresholds and elapsed >= thresholds[-1]:
            thresholds.pop()
            try:
                pid = platform._api(platform._KERNEL, "GetProcessId", platform.DWORD, platform.HANDLE)(handle)
                process = psutil.Process(pid)
                cpu, io = process.cpu_times(), process.io_counters()
                print("Impress seconds", round(elapsed, 2), "threads", process.num_threads(),
                      "CPU", round(cpu.user + cpu.system, 2), "read/write", io.read_bytes, io.write_bytes)
                if elapsed >= 10 and len(thresholds) == 1:
                    _office_waits(process)
            except (OSError, psutil.Error):
                pass
        return result

    @contextmanager
    def trace_prepare(job, root, data):
        try:
            with prepare(job, root, data) as launch:
                yield launch
        finally:
            # The child has exited or has been reaped by the Job. Never report
            # arbitrary converter output or document contents.
            names = ("start", "load runtime", "initialize kit", "run loop", "register callback",
                     "load presentation", "verify type",
                     "export PDF", "close document", "close kit", "finished")
            try:
                markers = sandbox._read(root / "home" / "impress.stage", 18)
                stages = bytes(v for v in markers if v < 100)
                events = {109: "start", 110: "progress", 111: "finish", 120: "password",
                          121: "edit-password", 122: "error", 140: "signature", 146: "dialog"}
                if len(stages) < len(names) and stages == bytes(range(1, len(stages) + 1)):
                    print("Impress last stage", names[len(stages)], "PDF", (root / "out/input.pdf").is_file(),
                          "callbacks", [events[v] for v in markers if v in events])
            except (ValueError, OSError):
                print("Impress stage unavailable")

    monkeypatch.setattr(platform, "_poll", trace_poll)
    monkeypatch.setattr(platform, "prepare", trace_prepare)


@pytest.mark.skipif(sys.platform != "win32", reason="Tests Windows Impress bridge")
def test_windows_impress_rejects_changed_filters_and_input(tmp_path):
    request = sandbox.Job("soffice", tmp_path, tuple(_PDF), ".pptx", "input.pdf", 128, 0, None)
    platform._validate_impress(request)
    for bad in (replace(request, suffix=".pptm"), replace(request, args=("--accept=pipe",)),
                replace(request, args=(*request.args[:-1], "another.pptx")),
                replace(request, args=("--convert-to", "pdf:impress_pdf_Export:{}", *request.args[2:]))):
        with pytest.raises(ConversionError):
            platform._validate_impress(bad)


@_native
def test_packaged_impress_renders_bilingual_pptx_and_picture(monkeypatch):
    if sys.platform == "win32":
        _observe_office_startup(monkeypatch)
    data = _convert(Path(_BUNDLE), tool="soffice", args=_PDF, output="input.pdf",
                    source=_presentation(), suffix=".pptx", timeout=35)
    assert data.startswith(b"%PDF-")
    assert b"LiberationSans" in data and b"NotoSansCJKsc" in data
    assert b"/Subtype/Image" in data.replace(b" ", b"")


def _last_line(pdf):
    """Check the actual position of each glyph in the two widely separated text boxes.

    Windows may emit one PDF text run per fallback font. The extraction order of
    those runs can differ from their horizontal order on the rendered page.
    """
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtPdf import QPdfDocument

    source = QBuffer()
    source.setData(pdf)
    assert source.open(QIODevice.OpenModeFlag.ReadOnly)
    document = QPdfDocument()
    try:
        document.load(source)
        page = document.pageCount() - 1
        size = document.pagePointSize(page)
        glyphs = []
        for index in range(document.getAllText(page).endIndex()):
            selected = document.getSelectionAtIndex(page, index, 1)
            if not selected.text().strip():
                continue
            box = selected.boundingRectangle()
            assert box.isValid() and box.left() >= 0 and box.right() <= size.width()
            assert box.top() >= 0 and box.bottom() <= size.height()
            glyphs.append((box.center().x(), box.center().y(), selected.text()))
        baseline = max(y for _, y, _ in glyphs)
        body = sorted((x, char) for x, y, char in glyphs if baseline - y < size.height() / 20)
        assert len({x for x, _ in body}) == len(body)
        return "".join(char for _, char in body)
    finally:
        document.close()
        source.close()


@_native
def test_packaged_impress_omits_hidden_slides_and_notes(monkeypatch):
    from tests import scenario_fixtures as fixtures
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments

    if sys.platform == "win32":
        _observe_office_startup(monkeypatch)
    slides = next(case for case in fixtures.cases(502) if case.key == "pptx")
    params = {k: {"type": "boolean", "value": "false"} for k in ("ExportHiddenSlides", "ExportNotesPages")}
    args = ["--convert-to", "pdf:impress_pdf_Export:" + json.dumps(params), "--outdir", "{outdir}", "{input}"]
    pdf = _convert(Path(_BUNDLE), tool="soffice", args=args, output="input.pdf", suffix=".pptx",
                   source=slides.data, timeout=35)
    rendered = list(iter_fragments("slides.pdf", pdf))
    assert len(rendered) == 3 and all(page["image"] for page in rendered)
    text = ["".join(page["text"].split()) for page in rendered]
    assert not any(marker in page for marker in slides.forbidden for page in text)
    assert _last_line(pdf) == "".join(slides.facts[-1].original.split())


@_native
def test_packaged_media_inputs_match_their_visible_sources():
    from PySide6.QtGui import QImage
    from tests import scenario_fixtures as fixtures

    # Exercise the compiled tools before invoking any model.
    tools = Path(_BUNDLE)
    corpus = {case.key: case for case in fixtures.cases(502)}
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

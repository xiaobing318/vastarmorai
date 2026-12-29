"""Exercise converter acquisition and extraction without fetching or launching tools."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import PurePosixPath
import re
import subprocess
import tarfile
from types import SimpleNamespace
import urllib.error

import pytest

from scripts import converter_bundle as bundle
from scripts import converter_msi


def test_pins_cover_both_platforms_and_the_same_fonts():
    linux, windows = (bundle._pins(platform) for platform in ("linux", "windows"))
    shared = {"ffmpeg", "zlib", "fonts-crosextra-carlito", "fonts-liberation", "fonts-noto-cjk"}
    assert linux.keys() == shared | {"libreoffice-linux"}
    assert windows.keys() == shared | {"libreoffice-windows", "libreofficekit-dev"}
    assert all(linux[name] == windows[name] for name in shared)
    assert linux["libreoffice-linux"]["version"] == windows["libreoffice-windows"]["version"]
    for pin in (linux | windows).values():
        assert pin["size"] > 0 and pin["version"] and pin["license"]
        assert pin["url"].startswith("https://")
        assert re.fullmatch("[0-9a-f]{64}", pin["sha256"])
    assert windows["libreoffice-windows"]["vcRuntime"]["files"].keys() == converter_msi.RUNTIME_DLLS
    sdk = windows["libreofficekit-dev"]
    assert sdk["version"].split(":")[1].split("-")[0] == windows["libreoffice-windows"]["version"]
    assert sdk["archive"].startswith("https://snapshot.ubuntu.com/ubuntu/")
    assert all(re.fullmatch("[0-9a-f]{64}", digest) for digest in sdk["files"].values())
    with pytest.raises(ValueError):
        bundle._pins("other")


def test_download_atomicity_offline_and_digest_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "CACHE", tmp_path)
    payload = b"package"
    pin = {"url": "https://example.invalid/archive.deb", "size": len(payload),
           "sha256": hashlib.sha256(payload).hexdigest()}
    visited = []
    response = payload

    def download(url, timeout):
        visited.append(url)
        return BytesIO(response)

    monkeypatch.setattr(bundle.urllib.request, "build_opener", lambda *_: SimpleNamespace(open=download))
    with pytest.raises(ValueError, match="offline"):
        bundle._acquire(pin, True)
    path = bundle._acquire(pin, False)
    assert path.read_bytes() == payload
    assert bundle._acquire(pin, True) == bundle._acquire(pin, False) == path
    assert visited == [pin["url"]]
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        bundle._acquire(pin, True)
    for response in (b"invalid", b"longer than expected"):
        with pytest.raises(ValueError):
            bundle._acquire(pin, False)
        assert path.read_bytes() == b"corrupt"
        assert list(path.parent.iterdir()) == [path]
    with pytest.raises(urllib.error.URLError):
        bundle._HTTPSOnly().redirect_request(None, None, 302, "", {}, "http://example.invalid/")


def test_alternate_archive_must_match_the_same_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "CACHE", tmp_path)
    pin = {"url": "https://example.invalid/release.tar.gz", "archive": "https://mirror.invalid/source.tar.gz",
           "size": 4, "sha256": hashlib.sha256(b"good").hexdigest()}
    mirror = b"fail"
    def download(url, timeout):
        return BytesIO(mirror if url == pin["archive"] else b"bad")
    monkeypatch.setattr(bundle.urllib.request, "build_opener", lambda *_: SimpleNamespace(open=download))
    with pytest.raises(ValueError, match="SHA-256"):
        bundle._acquire(pin, False)
    mirror = b"good"
    assert bundle._acquire(pin, False).read_bytes() == mirror


def _deb_archive(files: dict[str, bytes]) -> BytesIO:
    data = BytesIO()
    with tarfile.open(fileobj=data, mode="w:zst") as archive:
        for path, payload in files.items():
            item = tarfile.TarInfo(path)
            item.size = len(payload)
            archive.addfile(item, BytesIO(payload))
        link = tarfile.TarInfo("usr/share/fonts/private.ttf")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        archive.addfile(link)
    content = bytearray(b"!<arch>\n")
    for name, body in [("control.tar", b"abc"), ("data.tar.zst", data.getvalue())]:
        content += f"{name:<48}{len(body):<10}`\n".encode() + body + b"\n" * (len(body) % 2)
    return BytesIO(content)


def test_deb_selects_only_fonts_and_their_license(tmp_path):
    archive = _deb_archive({
        "./usr/share/doc/fonts-example/copyright": b"license",
        "./usr/share/fonts/opentype/Foo.ttc": b"font",
        "usr/bin/inject.ttf": b"wrong directory",
        "usr/share/fonts/ignored.py": b"ignored",
    })
    bundle._deb(archive, tmp_path, "fonts-example")
    files = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert files == {"licenses/fonts-example.txt": b"license", "libreoffice/share/fonts/truetype/Foo.ttc": b"font"}


def test_sdk_extracts_only_public_bridge_headers_and_notice(tmp_path):
    names = bundle._pins("windows")["libreofficekit-dev"]["files"].keys()
    files = {"usr/include/" + name: b"header" for name in names if name.endswith(".h")}
    files.update({"usr/share/doc/libreofficekit-dev/copyright": b"license",
                  "usr/include/LibreOfficeKit/LibreOfficeKit.hxx": b"unused",
                  "usr/include/windows.h": b"shadow", "usr/share/fonts/surprise.ttf": b"ignored"})
    bundle._deb(_deb_archive(files), tmp_path, "libreofficekit-dev")
    assert {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()} == {
        "licenses/LibreOfficeKit/LibreOfficeKit.h", "licenses/LibreOfficeKit/LibreOfficeKitTypes.h",
        "licenses/LibreOfficeKit/LibreOfficeKitEnums.h", "licenses/LibreOfficeKit/LibreOfficeKitInit.h",
        "licenses/libreofficekit-dev.txt",
    }


def test_bridge_build_is_bound_to_headers_source_and_compiler(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "CACHE", tmp_path / "cache")
    compiler = tmp_path / "gcc.exe"
    compiler.write_bytes(b"compiler")
    monkeypatch.setattr(bundle, "_mingw", lambda: compiler)
    source = tmp_path / "impress_windows.c"
    source.write_bytes(b"bridge")
    monkeypatch.setattr(bundle, "BRIDGE_SOURCE", source)
    builds = []

    def compile_bridge(command, *, cwd, **kwargs):
        builds.append(command)
        assert command[0] == compiler and "-ladvapi32" in command and "-municode" in command
        assert (cwd / source.name).read_bytes() == source.read_bytes()
        command[command.index("-o") + 1].write_bytes(b"compiled")

    monkeypatch.setattr(bundle.subprocess, "run", compile_bridge)
    assets = bundle._pins("windows")["libreofficekit-dev"]["files"]
    digests = {name: hashlib.sha256(b"SDK").hexdigest() for name in assets}
    root = tmp_path / "staged"
    (root / "libreoffice/program").mkdir(parents=True)
    for name in assets:
        path = root / "licenses" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"SDK")

    def build(expected_calls):
        bundle._windows_impress(root, digests)
        assert (root / "libreoffice/program/vai-impress.exe").read_bytes() == b"compiled"
        assert (root / "licenses/impress_windows.c").read_bytes() == source.read_bytes()
        assert len(builds) == expected_calls

    build(1)
    build(1)
    next(bundle.CACHE.glob("compiled/*/vai-impress.exe")).write_bytes(b"tampered")
    build(2)
    source.write_bytes(b"new source")
    build(3)
    compiler.write_bytes(b"new compiler")
    build(4)
    (root / "licenses/LibreOfficeKit/LibreOfficeKit.h").write_bytes(b"bad")
    with pytest.raises(ValueError, match="LibreOfficeKit"):
        bundle._windows_impress(root, digests)
    assert len(builds) == 4


def test_updated_manifest_cannot_authorize_a_substituted_sdk_header(tmp_path, monkeypatch):
    pins = bundle._pins("windows")
    monkeypatch.setattr(bundle, "_pins", lambda platform: pins)
    for name in pins["libreofficekit-dev"]["files"]:
        path = tmp_path / "licenses" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"authenticated")
        pins["libreofficekit-dev"]["files"][name] = bundle._digest(path)
    (tmp_path / "licenses/impress_windows.c").write_bytes(bundle.BRIDGE_SOURCE.read_bytes())
    header = tmp_path / "licenses/LibreOfficeKit/LibreOfficeKit.h"
    header.write_bytes(b"tampered")
    (tmp_path / "manifest.json").write_text(json.dumps(bundle._manifest(tmp_path, "windows")))
    with pytest.raises(ValueError, match="LibreOfficeKit"):
        bundle.verify_converters(tmp_path, "windows")


@pytest.mark.parametrize("path", ("../escape.ttf", "/etc/file.ttf", "C:/escape.ttf", "usr/share/fonts/a:b.ttf"))
def test_deb_rejects_unsafe_paths(tmp_path, path):
    with pytest.raises(ValueError, match="Unsafe"):
        bundle._deb(_deb_archive({path: b""}), tmp_path, "fonts-example")
    assert not list(tmp_path.iterdir())


def test_x64_runtime_is_selected_by_source_id_before_destination_collision():
    tables = {
        "Directory": [["runtime", "TARGETDIR", "System64"], ["main", "INSTALLLOCATION", "."],
                      ["bin", "main", "PROGRA~1|program:unpacked"]],
        "Component": [["x64", "", "runtime"], ["arm64", "", "runtime"], ["office", "", "bin"]],
        "File": [["vc_amd64.key", "x64", "MSVCP1~1.DLL|msvcp140.dll"],
                 ["vc_arm64.key", "arm64", "msvcp140.dll"], ["soffice.bin", "office", "soffice.bin"]],
    }
    assert list(converter_msi._paths(tables)) == [
        ("vc_amd64.key", PurePosixPath("program/msvcp140.dll")),
        ("soffice.bin", PurePosixPath("program/soffice.bin")),
    ]
    tables["Directory"][-1][-1] = "../untrusted"
    with pytest.raises(ValueError, match="Unsafe"):
        list(converter_msi._paths(tables))


def test_office_filter_preserves_impress_and_licenses_without_scripting():
    for path in ("LICENSE", "license.txt", "NOTICE", "presets/config/autotbl.fmt",
                 "program/soffice.bin", "program/mergedlo.dll", "program/libsdlo.so",
                 "share/registry/impress.xcd", "share/registry/res/fcfg_langpack_en-US.xcd"):
        assert bundle._office_file(PurePosixPath(path))
    for path in ("program/python312.dll", "program/python-core/lib/unsafe.py",
                 "program/spsupp_x86.dll", "share/basic/Standard/Module1.xba", "share/extensions/example"):
        assert not bundle._office_file(PurePosixPath(path))


def test_cached_compile_requires_matching_inputs_and_verified_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "CACHE", tmp_path / "cache")
    sources = {"ffmpeg": tmp_path / "ffmpeg-1.tar.xz", "zlib": tmp_path / "zlib-1.tar.gz"}
    for name, path in sources.items():
        with tarfile.open(path, "w") as archive:
            folder = tarfile.TarInfo(name + "-1")
            folder.type = tarfile.DIRTYPE
            archive.addfile(folder)
    builds = []

    def compiler(command, *, cwd, **kwargs):
        builds.append(command)
        for filename in ("ffmpeg", "ffprobe", "LICENSE.md", "COPYING.LGPLv2.1"):
            (cwd / "ffmpeg-1" / filename).write_bytes(b"compiled")
        (cwd / "zlib-1/LICENSE").write_bytes(b"license")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(bundle.subprocess, "run", compiler)
    for n in range(3):
        root = tmp_path / str(n)
        (root / "licenses").mkdir(parents=True)
        bundle._ffmpeg(sources, root, "linux")
        assert (root / "bin/ffprobe").read_bytes() == b"compiled"
        assert (root / "licenses/ffmpeg-1.tar.xz").read_bytes() == sources["ffmpeg"].read_bytes()
        if n == 1:
            assert len(builds) == 1
            next(bundle.CACHE.glob("compiled/*/ffprobe")).write_bytes(b"tampered")
    assert len(builds) == 2


def test_mismatched_manifest_and_preexisting_destination_are_rejected(tmp_path):
    binary = tmp_path / "converter"
    binary.write_bytes(b"original")
    (tmp_path / "manifest.json").write_text(json.dumps(bundle._manifest(tmp_path, "linux")))
    binary.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        bundle.verify_converters(tmp_path, "linux")
    with pytest.raises(FileExistsError):
        bundle.stage_converters(tmp_path, platform="linux", offline=True)
    assert binary.read_bytes() == b"changed"


def test_office_probe_failure_cleans_staging_without_compiling_media(tmp_path, monkeypatch):
    pins = {"libreoffice-windows": {}, "libreofficekit-dev": {"files": {}}}
    monkeypatch.setattr(bundle, "_pins", lambda target: pins)
    (tmp_path / "office.msi").touch()
    monkeypatch.setattr(bundle, "_acquire", lambda pin, offline: tmp_path / "office.msi")
    monkeypatch.setattr(bundle, "_windows_office", lambda path, root, scratch: (root / "office").touch())
    monkeypatch.setattr(bundle, "_deb", lambda stream, root, name: (root / name).touch())
    monkeypatch.setattr(bundle, "_windows_impress", lambda root, digests: (root / "vai-impress.exe").touch())
    monkeypatch.setattr(bundle, "_ffmpeg", lambda *args: pytest.fail("early probe failed"))

    def probe(root):
        assert (root / "office").is_file()
        assert (root / "libreofficekit-dev").is_file()
        assert (root / "vai-impress.exe").is_file()
        raise RuntimeError("sandbox unavailable")

    with pytest.raises(RuntimeError, match="sandbox unavailable"):
        bundle.stage_converters(tmp_path / "release", platform="windows", check_office=probe)
    assert list(tmp_path.iterdir()) == [tmp_path / "office.msi"]

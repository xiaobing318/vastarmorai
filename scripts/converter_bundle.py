"""Stage the private x86-64 document and video tools for native installers."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import ntpath
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import BinaryIO
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from scripts.converter_msi import RUNTIME_DLLS, office_files

CACHE = ROOT / ".build-tools/converters"
LOCK = Path(__file__).with_name("converter-dependencies.lock.json")
BUILD_SCRIPT = Path(__file__).with_name("converter_ffmpeg.sh")
BRIDGE_SOURCE = Path(__file__).with_name("impress_windows.c")
BRIDGE = "vai-impress.exe"
SDK = "libreofficekit-dev"
SDK_HEADERS = {"LibreOfficeKit.h", "LibreOfficeKitTypes.h", "LibreOfficeKitEnums.h", "LibreOfficeKitInit.h"}
NOTICE = ROOT / "docs/converter-dependencies.md"
FONTS = PurePosixPath("share/fonts/truetype")
# These modules include Draw, Impress and the PowerPoint import / PDF export filters.
DEBS = {
    "libreoffice26.2", "libreoffice26.2-ure", "libreoffice26.2-en-us",
    "libreoffice26.2-impress", "libreoffice26.2-draw", "libobasis26.2-core",
    "libobasis26.2-en-us", "libobasis26.2-images", "libobasis26.2-impress",
    "libobasis26.2-draw", "libobasis26.2-graphicfilter", "libobasis26.2-ooofonts",
}
FONTCONFIG = """<?xml version="1.0"?>
<fontconfig>
  <dir prefix="relative">libreoffice/share/fonts/truetype</dir>
  <cachedir prefix="xdg">fontconfig</cachedir>
  <alias><family>Calibri</family><prefer><family>Carlito</family></prefer></alias>
  <alias><family>Arial</family><prefer><family>Liberation Sans</family></prefer></alias>
  <alias><family>Times New Roman</family><prefer><family>Liberation Serif</family></prefer></alias>
  <alias><family>serif</family><prefer><family>Liberation Serif</family><family>Noto Serif CJK SC</family></prefer></alias>
  <alias><family>sans-serif</family><prefer><family>Liberation Sans</family><family>Noto Sans CJK SC</family></prefer></alias>
  <alias><family>monospace</family><prefer><family>Liberation Mono</family><family>Noto Sans Mono CJK SC</family></prefer></alias>
</fontconfig>
"""


def _office_file(path: PurePosixPath) -> bool:
    """Keep the headless runtime without desktop launchers, scripts or extension packs."""
    parts = path.parts
    if len(parts) == 1:
        return path.stem.upper() in {"LICENSE", "NOTICE", "CREDITS"}
    if path == PurePosixPath("presets/config/autotbl.fmt"):
        return True  # A fresh profile needs the presets directory.
    if parts[0] == "program":
        if len(parts) > 2:
            return (parts[1] in {"types", "services"}
                    or parts[1] == "resource" and parts[2] in {"common", "en_US", "zh_CN"})
        name = path.name.lower()
        if name.startswith(("libavmedia", "libofficebean", "officebean", "python", "pyuno",
                            "policy.", "cli_", "spsupp_", "so_activex", "vba", "updchk", "update")):
            return False
        return (name in {"soffice.bin", "soffice.exe", "soffice.com"}
                or name.endswith(("rc", ".ini", ".rdb", ".so", ".dll", ".manifest"))
                or ".so." in name)
    if parts[0] == "share":
        if parts[1] == "registry":
            if len(parts) > 3:
                return path.name.endswith(("en-US.xcd", "zh-CN.xcd"))
            return path.stem in {"Langpack-en-US", "Langpack-zh-CN", "main", "cjk_zh-CN",
                                 "impress", "draw", "graphicfilter"}
        if path.name.startswith("images_"):
            return path.name == "images_colibre.zip"
        return (parts[1] in {"config", "filter", "dtd", "liblangtag", "fingerprint",
                             "numbertext", "palette", "skia", "themes", "theme_definitions", "psprint"}
                or path == FONTS / "opens___.ttf")
    return False


def _deb(stream: BinaryIO, destination: Path, package: str | None = None) -> None:
    """Read the ar data member of an authenticated DEB, including on Windows."""
    if stream.read(8) != b"!<arch>\n":
        raise ValueError("Expected a DEB archive")
    while header := stream.read(60):
        if header[58:] != b"`\n":
            raise ValueError("Malformed DEB member")
        if header.startswith(b"data.tar."):
            break
        size = int(header[48:58])
        stream.read(size + size % 2)
    else:
        raise ValueError("No DEB data archive")
    with tarfile.open(fileobj=stream, mode="r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if path.is_absolute() or any(part == ".." or ":" in part or ntpath.isreserved(part) or "\\" in part
                                         for part in path.parts):
                raise ValueError(f"Unsafe DEB file name: {member.name!r}")
            office = destination / "libreoffice"
            if package and path == PurePosixPath("usr/share/doc", package, "copyright"):
                output = destination / "licenses" / f"{package}.txt"
            elif package == SDK:
                if path.parent != PurePosixPath("usr/include/LibreOfficeKit") or path.name not in SDK_HEADERS:
                    continue
                output = destination / "licenses/LibreOfficeKit" / path.name
            elif package:
                if not path.is_relative_to("usr/share/fonts") or path.suffix not in {".ttc", ".ttf"}:
                    continue
                output = office / FONTS / path.name
            else:
                if not path.is_relative_to("opt/libreoffice26.2"):
                    continue
                relative = path.relative_to("opt/libreoffice26.2")
                if not _office_file(relative):
                    continue
                output = office / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, output.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)


def _linux_office(package: Path, destination: Path) -> None:
    pending = DEBS.copy()
    with tarfile.open(package, "r|gz") as archive:
        for item in archive:
            name = PurePosixPath(item.name).name.split("_", 1)[0]
            if item.isfile() and name in pending:
                with archive.extractfile(item) as stream:
                    _deb(stream, destination)
                pending.remove(name)
    if pending:
        raise ValueError(f"Missing LibreOffice modules: {sorted(pending)}")
    (destination / "libreoffice/program/soffice.bin").chmod(0o755)
    (destination / "fonts.conf").write_text(FONTCONFIG, encoding="utf-8", newline="\n")


def _windows_office(package: Path, destination: Path, scratch: Path) -> None:
    for source, relative in office_files(package, scratch):
        if _office_file(relative):
            output = destination / "libreoffice" / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, output)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise urllib.error.URLError("Refusing non-HTTPS converter redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _acquire(pin: dict, offline: bool) -> Path:
    """Validate the cache on every use and publish downloads only after verification."""
    path = CACHE / "downloads" / pin["url"].rsplit("/", 1)[1]
    if path.is_symlink() or path.is_junction() or ntpath.isreserved(path.name):
        raise ValueError(f"Unexpected converter archive path: {path}")
    if path.is_file() and path.stat().st_size == pin["size"] and _digest(path) == pin["sha256"]:
        return path
    if offline:
        raise ValueError(f"Missing or corrupt offline converter archive: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_HTTPSOnly())
    error = None
    for url in (pin["url"], pin.get("archive", pin["url"])):
        if not url.startswith("https://"):
            raise ValueError(f"Converter archives require HTTPS: {url}")
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            partial = Path(folder) / path.name
            try:
                with opener.open(url, timeout=120) as response, partial.open("xb") as stream:
                    while chunk := response.read(1024 * 1024):
                        if stream.tell() + len(chunk) > pin["size"]:
                            raise ValueError(f"Oversized converter archive: {path.name}")
                        stream.write(chunk)
            except (OSError, http.client.HTTPException) as exc:
                error = exc
                continue
            if partial.stat().st_size != pin["size"] or _digest(partial) != pin["sha256"]:
                error = ValueError(f"Converter archive failed SHA-256 verification: {path.name}")
                if url == pin["url"] and pin.get("archive") and pin["archive"] != url:
                    continue
                raise error
            partial.replace(path)
            return path
    raise RuntimeError(f"Could not download converter archive: {path.name}") from error


def _cached_digests(cache: Path, files: set[str]) -> dict[str, str] | None:
    cache.mkdir(parents=True, exist_ok=True)
    try:
        digests = json.loads((cache / "digests.json").read_bytes())
        if (isinstance(digests, dict) and digests.keys() == files and
                all(not (cache / name).is_symlink() and _digest(cache / name) == digests[name] for name in files)):
            return digests
    except (OSError, ValueError):
        pass
    return None


def _publish_build(work: Path, cache: Path, files: set[str]) -> dict[str, str]:
    digests = {name: _digest(work / name) for name in files}
    for name in files:
        (work / name).replace(cache / name)
    record = work / "digests.json"
    record.write_text(json.dumps(digests, sort_keys=True), encoding="ascii")
    record.replace(cache / record.name)
    return digests


def _mingw() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("MSYS2_ROOT", r"C:\msys64")) / "ucrt64/bin/gcc.exe"
    compiler = shutil.which("x86_64-w64-mingw32-gcc")
    if not compiler:
        raise FileNotFoundError("Windows cross-build requires x86_64-w64-mingw32-gcc")
    return Path(compiler).absolute()


def _windows_impress(destination: Path, sdk: dict[str, str]) -> None:
    """Build the private batch entry point against the same release's public C headers."""
    licenses = destination / "licenses"
    for name, digest in sdk.items():
        if _digest(licenses / name) != digest:
            raise ValueError(f"Changed LibreOfficeKit input: {name}")
    source = licenses / BRIDGE_SOURCE.name
    shutil.copyfile(BRIDGE_SOURCE, source)
    compiler = _mingw()
    flags = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-municode", "-Wl,--no-insert-timestamp",
             "-I.", source.name, "-ladvapi32"]
    inputs = [flags, _digest(compiler), _digest(source), sdk]
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()
    cache = CACHE / "compiled" / key
    digests = _cached_digests(cache, {BRIDGE})
    if digests is None:
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            work = Path(folder)
            env = dict(os.environ, PATH=str(compiler.parent) + os.pathsep + os.environ.get("PATH", ""))
            subprocess.run([compiler, *flags, "-o", work / BRIDGE], cwd=licenses, env=env,
                           check=True, timeout=120)
            digests = _publish_build(work, cache, {BRIDGE})
    output = destination / "libreoffice/program" / BRIDGE
    shutil.copyfile(cache / BRIDGE, output)
    if _digest(output) != digests[BRIDGE]:
        raise ValueError(f"Corrupt converter build cache: {BRIDGE}")


def _ffmpeg(inputs: dict[str, Path], destination: Path, platform: str) -> None:
    """Reuse a local build only for the same recipe, target and verified source digests."""
    licenses = destination / "licenses"
    script = licenses / BUILD_SCRIPT.name
    shutil.copyfile(BUILD_SCRIPT, script)
    key = hashlib.sha256(platform.encode("ascii") + script.read_bytes())
    for name in ("ffmpeg", "zlib"):
        source = inputs[name]
        shutil.copyfile(source, licenses / source.name)
        key.update(bytes.fromhex(_digest(source)))
    cache = CACHE / "compiled" / key.hexdigest()
    suffix = ".exe" if platform == "windows" else ""
    files = {f"ffmpeg{suffix}", f"ffprobe{suffix}", "COPYING.LGPLv2.1", "FFmpeg-LICENSE.md", "zlib-LICENSE.txt"}
    digests = _cached_digests(cache, files)
    if digests is None:
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            work = Path(folder)
            for name in ("ffmpeg", "zlib"):
                with tarfile.open(inputs[name]) as archive:
                    archive.extractall(work, filter="data")
            shutil.copyfile(script, work / script.name)
            shell = Path("/usr/bin/bash")
            if os.name == "nt":
                shell = Path(os.environ.get("MSYS2_ROOT", r"C:\msys64")) / "usr/bin/bash.exe"
            jobs = str(min(os.process_cpu_count() or 2, 8))
            with (work / "build.log").open("wb") as log:
                result = subprocess.run([shell, "--noprofile", "--norc", script.name, platform, jobs],
                                        cwd=work, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            if result.returncode:
                message = (work / "build.log").read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"FFmpeg build failed\n{message[-3000:]}")
            ffmpeg = work / inputs["ffmpeg"].name.removesuffix(".tar.xz")
            zlib = work / inputs["zlib"].name.removesuffix(".tar.gz")
            (ffmpeg / "LICENSE.md").rename(ffmpeg / "FFmpeg-LICENSE.md")
            (zlib / "LICENSE").rename(ffmpeg / "zlib-LICENSE.txt")
            digests = _publish_build(ffmpeg, cache, files)
    (destination / "bin").mkdir()
    for name in sorted(files):
        binary = name in {f"ffmpeg{suffix}", f"ffprobe{suffix}"}
        output = destination / ("bin" if binary else "licenses") / name
        shutil.copyfile(cache / name, output)
        if _digest(output) != digests[name]:
            raise ValueError(f"Corrupt converter build cache: {name}")
        if binary:
            output.chmod(0o755)


def _pins(platform: str) -> dict:
    if platform not in {"linux", "windows"}:
        raise ValueError(f"Unsupported converter platform: {platform}")
    pins = json.loads(LOCK.read_text(encoding="utf-8"))
    if platform == "linux":
        del pins["libreoffice-windows"], pins[SDK]
    else:
        del pins["libreoffice-linux"]
        sdk_files = {f"LibreOfficeKit/{name}" for name in SDK_HEADERS} | {f"{SDK}.txt"}
        if (pins[SDK]["version"].partition(":")[2].partition("-")[0] != pins["libreoffice-windows"]["version"]
                or pins[SDK]["files"].keys() != sdk_files):
            raise ValueError("Expected matching LibreOfficeKit headers for Windows Impress")
    return pins


def _manifest(root: Path, platform: str) -> dict:
    pins = _pins(platform)
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink() or path.is_junction() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unexpected converter entry: {path}")
        relative = path.relative_to(root).as_posix()
        if path.is_file() and relative != "manifest.json":
            files[relative] = _digest(path)
    return {"schemaVersion": 1, "platform": platform, "architecture": "x86_64",
            "dependencies": pins, "files": files}


def verify_converters(directory: Path, platform: str) -> None:
    """Bind the staged payload to this checkout's lock, notices and complete file inventory."""
    expected = _manifest(directory, platform)
    if json.loads((directory / "manifest.json").read_bytes()) != expected:
        raise ValueError("Converter manifest or file digest mismatch")
    files = expected["files"]
    programs = ["libreoffice/program/soffice.bin"]
    suffix = ".exe" if platform == "windows" else ""
    programs.extend([f"bin/ffmpeg{suffix}", f"bin/ffprobe{suffix}"])
    if platform == "windows":
        programs.extend(["libreoffice/program/soffice.com", "libreoffice/program/soffice.exe",
                         f"libreoffice/program/{BRIDGE}"])
        programs.extend(path for path in files if path.lower().endswith(".dll"))
        sdk = expected["dependencies"][SDK]["files"]
        if (files.get(f"licenses/{BRIDGE_SOURCE.name}") != _digest(BRIDGE_SOURCE)
                or any(files.get(f"licenses/{name}") != digest for name, digest in sdk.items())):
            raise ValueError("Missing or changed LibreOfficeKit source or notice")
        runtime = expected["dependencies"]["libreoffice-windows"]["vcRuntime"]["files"]
        if runtime.keys() != RUNTIME_DLLS or any(
                files.get(f"libreoffice/program/{name}") != digest for name, digest in runtime.items()):
            raise ValueError("Missing or changed x64 Visual C++ runtime")
    for name in programs:
        binary = directory / name
        with binary.open("rb") as stream:
            header = stream.read(64)
            if platform == "windows":
                stream.seek(int.from_bytes(header[60:64], "little"))
                valid = header.startswith(b"MZ") and stream.read(6) == b"PE\0\0\x64\x86"
            else:
                valid = (header.startswith(b"\x7fELF\x02\x01") and header[18:20] == b"\x3e\0"
                         and os.access(binary, os.X_OK))
        if not valid:
            raise ValueError(f"Invalid {platform} x86_64 converter program: {name}")
    required = {
        "libreoffice/share/registry/impress.xcd", "libreoffice/presets/config/autotbl.fmt",
        "licenses/COPYING.LGPLv2.1", "licenses/FFmpeg-LICENSE.md", "licenses/zlib-LICENSE.txt",
        *(f"licenses/{name}.txt" for name in expected["dependencies"] if name.startswith("fonts-")),
        *(f"libreoffice/{FONTS}/{name}" for name in ("LiberationSans-Regular.ttf", "Carlito-Regular.ttf",
                                                   "NotoSansCJK-Regular.ttc", "NotoSerifCJK-Regular.ttc")),
    }
    if platform == "linux":
        required.update({"fonts.conf", "libreoffice/program/libsdlo.so", "libreoffice/program/libmergedlo.so"})
    else:
        required.update({"libreoffice/license.txt", "libreoffice/program/sdlo.dll",
                         "libreoffice/program/mergedlo.dll"})
    if missing := required - files.keys():
        raise ValueError(f"Missing converter components: {sorted(missing)}")
    for name in ("LICENSE", "NOTICE"):
        if not any(PurePosixPath(path).parent == PurePosixPath("libreoffice")
                   and PurePosixPath(path).stem.upper() == name for path in files):
            raise ValueError(f"Missing LibreOffice {name}")
    for name in ("ffmpeg", "zlib"):
        pin = expected["dependencies"][name]
        if files.get("licenses/" + pin["url"].rsplit("/", 1)[1]) != pin["sha256"]:
            raise ValueError(f"Missing or changed converter source: {name}")
    if (files.get("licenses/NOTICE.md") != _digest(NOTICE)
            or files.get(f"licenses/{BUILD_SCRIPT.name}") != _digest(BUILD_SCRIPT)):
        raise ValueError("Converter notices or rebuild recipe differ from this checkout")


def stage_converters(destination: Path, *, platform: str | None = None, offline: bool = False,
                     check_office: Callable[[Path], None] | None = None) -> Path:
    """Publish a complete converter directory after verifying all inputs and outputs."""
    target = platform or ("windows" if os.name == "nt" else sys.platform)
    pins = _pins(target)
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink() or destination.is_junction():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        inputs = dict(zip(pins, pool.map(lambda pin: _acquire(pin, offline), pins.values()), strict=True))
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="converters-") as folder:
        scratch = Path(folder)
        root = scratch / "converters"
        (root / "licenses").mkdir(parents=True)
        if target == "linux":
            _linux_office(inputs["libreoffice-linux"], root)
        else:
            _windows_office(inputs["libreoffice-windows"], root, scratch)
            with inputs[SDK].open("rb") as stream:
                _deb(stream, root, SDK)
            _windows_impress(root, pins[SDK]["files"])
        for name, path in inputs.items():
            if name.startswith("fonts-"):
                with path.open("rb") as stream:
                    _deb(stream, root, name)
        if check_office is not None:
            # Check the native loader and fonts before paying for a full media build.
            check_office(root)
        _ffmpeg(inputs, root, target)
        shutil.copyfile(NOTICE, root / "licenses/NOTICE.md")
        (root / "manifest.json").write_text(json.dumps(_manifest(root, target), indent=2, sort_keys=True) + "\n",
                                             encoding="utf-8", newline="\n")
        verify_converters(root, target)
        root.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new converters directory")
    parser.add_argument("--platform", choices=("linux", "windows"))
    parser.add_argument("--offline", action="store_true", help="accept only verified cached downloads")
    args = parser.parse_args()
    print(stage_converters(args.destination, platform=args.platform, offline=args.offline))

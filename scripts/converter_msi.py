"""Read the pinned LibreOffice MSI as data without running Windows Installer actions."""
from __future__ import annotations

import ctypes
import ntpath
import os
from pathlib import Path, PurePosixPath
import subprocess
from typing import Iterator


_TABLES = ("Directory", "Component", "File")
_CABINET = "libreoffice1.cab"
RUNTIME_DLLS = {"msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
                "vcruntime140.dll", "vcruntime140_1.dll"}
type Tables = dict[str, list[list[str]]]


def _native_tables(package: Path, cabinet: Path) -> Tables:
    """Read the first three columns of each MSI table and its one embedded cabinet."""
    msi = ctypes.WinDLL("msi.dll")
    database = ctypes.c_uint()

    def check(status: int) -> None:
        if status:
            raise ctypes.WinError(status)

    def records(query: str) -> Iterator[ctypes.c_uint]:
        view = ctypes.c_uint()
        check(msi.MsiDatabaseOpenViewW(database, query, ctypes.byref(view)))
        try:
            check(msi.MsiViewExecute(view, 0))
            record = ctypes.c_uint()
            while (status := msi.MsiViewFetch(view, ctypes.byref(record))) != 259:  # ERROR_NO_MORE_ITEMS
                check(status)
                try:
                    yield record
                finally:
                    msi.MsiCloseHandle(record)
        finally:
            msi.MsiCloseHandle(view)

    def field(record: ctypes.c_uint, index: int) -> str:
        text = ctypes.create_unicode_buffer(512)
        size = ctypes.c_uint(len(text))
        check(msi.MsiRecordGetStringW(record, index, text, ctypes.byref(size)))
        return text.value

    check(msi.MsiOpenDatabaseW(str(package), None, ctypes.byref(database)))
    try:
        tables = {table: [[field(record, n) for n in (1, 2, 3)]
                          for record in records(f"SELECT * FROM `{table}`")] for table in _TABLES}
        query = f"SELECT `Data` FROM `_Streams` WHERE `Name` = '{_CABINET}'"
        for record in records(query):
            data = ctypes.create_string_buffer(1024 * 1024)
            with cabinet.open("xb") as stream:
                while True:
                    count = ctypes.c_uint(len(data))
                    check(msi.MsiRecordReadStream(record, 1, data, ctypes.byref(count)))
                    if count.value == 0:
                        break
                    stream.write(data.raw[:count.value])
        return tables
    finally:
        msi.MsiCloseHandle(database)


def _cross_tables(package: Path, cabinet: Path) -> Tables:
    tables = {}
    for table in _TABLES:
        rows = subprocess.check_output(["msiinfo", "export", package, table], timeout=60, encoding="utf-8")
        tables[table] = [row.split("\t")[:3] for row in rows.splitlines()[3:]]
    with cabinet.open("xb") as stream:
        subprocess.run(["msiinfo", "extract", package, _CABINET], stdout=stream, timeout=120, check=True)
    return tables


def _paths(tables: Tables) -> Iterator[tuple[str, PurePosixPath]]:
    def filename(value: str) -> str:
        # MSI names can include short|long and target:source spellings.
        name = value.partition(":")[0].split("|")[-1]
        if not name or name in {".", ".."} or ntpath.isreserved(name) or "/" in name or "\\" in name:
            raise ValueError(f"Unsafe LibreOffice MSI name: {value}")
        return name

    dirs = {key: (parent, name) for key, parent, name in tables["Directory"]}
    components = {key: directory for key, _, directory in tables["Component"]}
    for key, component, raw in tables["File"]:
        name = filename(raw)
        directory = components[component]
        # ARM64 and x64 runtime members share destination names even in the x64 MSI.
        if "_amd64." in key and name in RUNTIME_DLLS:
            yield key, PurePosixPath("program", name)
        elif directory == "FontsFolder" and name == "opens___.ttf":
            yield key, PurePosixPath("share/fonts/truetype", name)
        else:
            parts = [name]
            while directory not in {"INSTALLLOCATION", "TARGETDIR"}:
                directory, folder = dirs[directory]
                if folder != ".":
                    parts.append(filename(folder))
            if directory == "INSTALLLOCATION":
                yield key, PurePosixPath(*reversed(parts))


def office_files(package: Path, scratch: Path) -> Iterator[tuple[Path, PurePosixPath]]:
    cabinet = scratch / _CABINET
    raw = scratch / "raw"
    raw.mkdir()
    if os.name == "nt":
        tables = _native_tables(package, cabinet)
        command = [Path(os.environ["SystemRoot"]) / "System32/expand.exe", "-F:*", cabinet, raw]
    else:
        tables = _cross_tables(package, cabinet)
        command = ["cabextract", "-q", "-d", raw, cabinet]
    subprocess.run(command, cwd=scratch, check=True, timeout=300, stdout=subprocess.DEVNULL)
    for key, relative in _paths(tables):
        if ":" in key or ntpath.isreserved(key) or "/" in key or "\\" in key:
            raise ValueError(f"Unsafe LibreOffice cabinet key: {key}")
        yield raw / key, relative

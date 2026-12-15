"""Verify the Windows launcher embeds every image from the approved ICO."""

import struct
from pathlib import Path

import pefile


def _resource_bytes(pe: pefile.PE, entry) -> bytes:
    languages = entry.directory.entries
    if len(languages) != 1:
        raise ValueError("Expected one language-neutral launcher icon resource")
    location = languages[0].data.struct
    return pe.get_data(location.OffsetToData, location.Size)


def verify_windows_icon(executable: Path, source: Path, *, console: bool = True) -> None:
    ico = source.read_bytes()
    required_sizes = {16, 20, 24, 32, 40, 48, 64, 256}
    reserved, kind, count = struct.unpack_from("<HHH", ico)
    if (reserved, kind, count) != (0, 1, len(required_sizes)):
        raise ValueError("The launcher ICO has an invalid directory or frame count")

    with pefile.PE(str(executable), fast_load=True) as pe:
        if pe.FILE_HEADER.Machine != pefile.MACHINE_TYPE["IMAGE_FILE_MACHINE_AMD64"]:
            raise ValueError("Expected an x86_64 Windows launcher")
        if pe.OPTIONAL_HEADER.Subsystem != (3 if console else 2):
            raise ValueError(f"Wrong PE console or graphical subsystem for {executable.name}")
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]])
        root = getattr(pe, "DIRECTORY_ENTRY_RESOURCE", None)
        resources = {item.id: item.directory.entries for item in root.entries} if root else {}
        groups = resources.get(pefile.RESOURCE_TYPE["RT_GROUP_ICON"], [])
        if len(groups) != 1:
            raise ValueError("Expected one RT_GROUP_ICON in the packaged launcher")
        directory = _resource_bytes(pe, groups[0])
        if directory[:6] != ico[:6] or len(directory) != 6 + count * 14:
            raise ValueError("The packaged launcher icon group differs from the source ICO")
        frames = {
            item.id: _resource_bytes(pe, item) for item in resources.get(pefile.RESOURCE_TYPE["RT_ICON"], [])
        }
        if len(frames) != count:
            raise ValueError("The packaged launcher has an unexpected number of RT_ICON resources")

        sizes = set()
        for ordinal in range(count):
            # ICO and PE entries share 12 metadata bytes, followed by a file offset or a resource ID.
            ico_entry = 6 + ordinal * 16
            pe_entry = 6 + ordinal * 14
            if directory[pe_entry:pe_entry + 12] != ico[ico_entry:ico_entry + 12]:
                raise ValueError(f"Packaged launcher icon metadata differs at frame {ordinal}")
            width, height = ico[ico_entry:ico_entry + 2]
            size = width or 256
            if width != height or size not in required_sizes or size in sizes:
                raise ValueError(f"Unexpected or duplicate launcher icon dimensions at frame {ordinal}")
            sizes.add(size)
            length, offset = struct.unpack_from("<II", ico, ico_entry + 8)
            resource_id, = struct.unpack_from("<H", directory, pe_entry + 12)
            frame = ico[offset:offset + length]
            if not frame or len(frame) != length or frames.get(resource_id) != frame:
                raise ValueError(f"Packaged {size}px launcher icon differs from the source ICO")

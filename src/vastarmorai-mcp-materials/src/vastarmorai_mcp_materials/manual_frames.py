"""Validate the portable, data-only declaration for manual page and video originals."""

from hashlib import sha256
import json
from pathlib import PurePosixPath
import re
import sqlite3


MOTION = frozenset({".gif", ".mp4", ".webm"})
PAGES = frozenset({".pptx", ".pdf"})
_POLICY = {".pdf": "pdf-page-v1", ".pptx": "pptx-visible-v1",
           **dict.fromkeys(MOTION, "display-time-v1")}
_DIGEST = re.compile("[a-f0-9]{64}")
_VERSION = re.compile(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}")


def suffix(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("录入资料名称无效")
    return "" if name.lower().startswith("https://") else PurePosixPath(name).suffix.lower()


def required(item: dict) -> bool:
    return suffix(item.get("name")) in _POLICY


def _number(value, maximum=2**31 - 1, *, minimum=1):
    return type(value) is int and minimum <= value <= maximum


def references(item: dict) -> tuple[tuple[str, str], ...]:
    """Return the exact physical positions in source order, including repeated pixels."""
    ext = suffix(item.get("name"))
    if ext not in _POLICY:
        if "frameSet" in item:
            raise ValueError("此类原件不应有封存画面")
        return ()
    manifest = item.get("frameSet")
    motion = ext in MOTION
    fields = {"source", "policy", "tools", "frames"}
    if motion:
        fields.add("durationUs")
    if (not isinstance(manifest, dict) or manifest.keys() != fields
            or manifest["source"] != item.get("digest") or not isinstance(manifest["source"], str)
            or not _DIGEST.fullmatch(manifest["source"]) or manifest["policy"] != _POLICY[ext]):
        raise ValueError("封存画面缺失，或与原件及转换策略不符")
    tools = manifest["tools"]
    names = {"ffmpeg"} if motion else {"qtPdf", "libreoffice"} if ext == ".pptx" else {"qtPdf"}
    if (not isinstance(tools, dict) or tools.keys() != names
            or not all(isinstance(v, str) and _VERSION.fullmatch(v) for v in tools.values())):
        raise ValueError("封存画面的工具版本无效")
    frames = manifest["frames"]
    if not isinstance(frames, list) or not 1 <= len(frames) <= (8 if motion else 512):
        raise ValueError("封存画面的数量无效")
    still = ext == ".gif" and len(frames) == 1
    if motion and not _number(manifest["durationUs"], 300_000_000):
        raise ValueError("封存画面的时长无效")
    keys = {"location", "digest", "frame", "atUs"} if motion else {"location", "digest", "page"}
    previous, previous_us = 0, -1
    refs = []
    for frame in frames:
        if (not isinstance(frame, dict) or frame.keys() != keys or not isinstance(frame["digest"], str)
                or not _DIGEST.fullmatch(frame["digest"])):
            raise ValueError("封存画面的声明无效")
        number = frame["frame" if motion else "page"]
        if not _number(number) or number <= previous:
            raise ValueError("封存画面的原始序号无效")
        if motion:
            at_us = frame["atUs"]
            if (not _number(at_us, manifest["durationUs"] - 1, minimum=0)
                    or at_us <= previous_us or not previous and (number != 1 or at_us != 0)):
                raise ValueError("封存画面的时间位置无效")
            previous_us = at_us
            kind = "图片" if ext == ".gif" else "视频"
            label = "图片 总览" if still else f"{kind} 第 {number} 帧 总览"
        elif ext == ".pdf":
            if number != previous + 1:
                raise ValueError("封存的 PDF 页码不连续")
            label = f"PDF 第 {number} 页"
        else:
            label = f"幻灯片 {number} 整页"
        if label != frame["location"]:
            raise ValueError("封存画面位置与原始序号不符")
        previous = number
        refs.append((label, frame["digest"]))
    return tuple(refs)


def seal(item: dict) -> str:
    """A positive review binds the complete rendering, separately from original vetoes."""
    if not references(item):
        return ""
    encoded = json.dumps(item["frameSet"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def check(db: sqlite3.Connection, version: int, path: str, item: dict) -> None:
    """Compare the private pair with its exact references without loading any PNGs."""
    expected = dict(references(item))
    for location, digest, present in db.execute(
        "SELECT f.location,f.digest,b.sha256 FROM manual_frames f LEFT JOIN blobs b ON b.sha256=f.digest "
        "AND length(b.data) BETWEEN 1 AND 16777216 "
        "WHERE f.version=? AND f.path=?", (version, path),
    ):
        if present is None or expected.pop(location, None) != digest:
            raise ValueError("录入画面的引用与封存声明不符")
    if expected:
        raise ValueError("录入资料缺少封存画面引用")

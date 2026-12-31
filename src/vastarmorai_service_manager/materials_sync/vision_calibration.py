"""Private, per-profile measurements. A test width must never select a production tier."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

from vastarmorai_mcp_runtime.paths import checked_path, home_lease

from .. import __version__, lifecycle_gate, maintenance_system, state
from ..config import load_config
from ..deployment_paths import catalog_profiles
from .slot_policy import background_limit


_FORMAT = "vision-calibration-v2"
MAX_WIDTH = 65536
_KEY = re.compile("[0-9a-f]{64}")
_FIELDS = {"binding", "width", "vram", "foreground", "ram", "cpu", "tokens", "p95", "trials", "prefill",
           "overlap", "slots", "demand", "retained", "completed", "queued", "backgroundLimit",
           "excessDispatches", "maxGatewayWaitMs", "maxNativeAdmissionMs"}
_LIMIT = 64 * 1024


def _stamp(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _private(path: Path, limit: int) -> os.stat_result:
    info = checked_path(path).lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit
            or os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077)):
        raise ValueError("校准文件归属、权限或大小异常")
    return info


def read_private_bytes(path: Path, limit: int) -> bytes:
    before = _stamp(_private(path, limit))
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        opened = _stamp(os.fstat(stream.fileno()))
        # On Windows compare ctime within each API. Compare the volume, file ID,
        # size and last write time across both the path and the open handle.
        if opened[:4] != before[:4] or (os.name != "nt" and opened != before):
            raise ValueError("校准文件在打开时已变化")
        data = stream.read(limit + 1)
        if _stamp(os.fstat(stream.fileno())) != opened:
            raise ValueError("校准文件在读取中已变化")
    if len(data) != before[2] or _stamp(_private(path, limit)) != before:
        raise ValueError("校准文件在读取中已变化")
    return data


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("校准文件存在重复字段")
    return result


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("校准文件含有无效数值")
    return number


def read_private(path: Path, limit: int) -> dict:
    data = json.loads(read_private_bytes(path, limit).decode("utf-8"), object_pairs_hook=_unique,
                      parse_constant=_finite, parse_float=_finite)
    if not isinstance(data, dict):
        raise ValueError("校准记录必须是对象")
    return data


def testing(config_path: Path) -> Path | None:
    """Only the explicit marker in the isolated knowledge-live workspace enables overrides."""
    try:
        user = state.paths()
        home = user.home
        root = home.parent.parent
        if (sys.platform != "linux" or os.environ.get("VASTARMORAI_HOME") != str(home)
                or config_path != user.config / "vastarmorai.json" or root.parent.name != "build"
                or home != root / "stack/home" or not re.fullmatch("knowledge-live-[a-z0-9_]+", root.name)
                or any(p.lstat().st_uid != os.getuid() for p in (root, home.parent, home))):
            return None
        _private(root / "calibration-width", 7)
        return root
    except (OSError, ValueError):
        return None


def width(root: Path) -> int:
    try:
        value = read_private_bytes(root / "calibration-width", 7)
    except (OSError, ValueError):
        return 1
    if re.fullmatch(rb"[1-9][0-9]{0,4}(?:\r?\n)?", value) and int(value) <= MAX_WIDTH:
        return int(value)
    return 1


def _integer(value, minimum=0, maximum=2**63 - 1) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _number(value) -> bool:
    return (type(value) is float and math.isfinite(value)) or _integer(value, -(2**63))


def queue_counts(width: int, slots: int, demand: int) -> dict[str, int]:
    """Use the same full pressure for prefill and generation, even at lower calibration widths."""
    if (not _integer(slots, 1, MAX_WIDTH) or not _integer(width, 1, background_limit(slots, 0))
            or not _integer(demand, 1, slots) or demand != min(slots, (5 * slots + 7) // 8 + 1)):
        raise ValueError("校准宽度、原生槽数或前台压力不符合校准条件")
    return dict(retained=width, completed=width, queued=max(0, width + demand - slots),
                backgroundLimit=background_limit(slots, demand), excessDispatches=0)


def validate_tiers(tiers: list[dict]) -> None:
    """A measured ceiling requires an unbroken prefix of passing trials for the same model."""
    if type(tiers) is not list or not 1 <= len(tiers) < MAX_WIDTH:
        raise ValueError("缺少有效的校准档位")
    count = 0
    previous = {}
    for row in tiers:
        if (type(row) is not dict or row.keys() != _FIELDS or not _integer(row["width"], 2, MAX_WIDTH)
                or not _integer(row["ram"]) or not _number(row["cpu"]) or row["cpu"] < 0
                or not _integer(row["tokens"], 8192, 524288)
                or not _number(row["p95"]) or row["p95"] > 300
                or not _integer(row["trials"], 20, 20)
                or any(not _number(row[k]) or row[k] < 0 for k in ("maxGatewayWaitMs", "maxNativeAdmissionMs"))
                or row["prefill"] is not True or row["overlap"] is not False):
            raise ValueError("校准档位未通过资源或前台延迟验收")
        expected = queue_counts(row["width"], row["slots"], row["demand"])
        if (row["slots"] != tiers[0]["slots"]
                or any(not _integer(row[k], n, n) for k, n in expected.items())):
            raise ValueError("后台自然完成、前台排队或停派记录不符合校准条件")
        binding = row["binding"]
        if (type(binding) is not str or not _KEY.fullmatch(binding)
                or row["width"] != previous.get(binding, 1) + 1):
            raise ValueError("校准阶段或档位未经连续验证")
        previous[binding] = row["width"]
        for name in ("vram", "foreground"):
            values = row[name]
            if (type(values) is not list or not 1 <= len(values) <= 64 or count and len(values) != count
                    or not all(_integer(v) for v in values)):
                raise ValueError("校准显卡数量或显存数据无效")
            count = len(values)


def _cache(config: Path) -> Path:
    user = state.paths()
    profile = state.state_dir(state.require_managed_config(config, user), base=user.cache)
    for directory in (user.home, user.cache, profile):
        if directory.exists() and os.name != "nt" and directory.lstat().st_uid != os.getuid():
            raise ValueError("校准缓存目录归属异常")
    return checked_path(profile / "vision-calibration.json")


def _document(path: Path) -> dict:
    """Check ownership separately so a fresh calibration can replace this profile's stale cache."""
    data = read_private(path, _LIMIT)
    fields = {"cache", "profile", "key", "tiers"}
    tag = data.get("cache")
    # A v1 file can be replaced by its owner but can never grant capacity.
    if (not isinstance(tag, str) or data.get("profile") != path.parent.name
            or not (tag.partition("/")[0] == _FORMAT and data.keys() == fields | {"embedding"}
                    or tag.partition("/")[0] == "vision-calibration-v1" and data.keys() == fields)):
        raise ValueError("校准缓存归属不明")
    return data


def _validate_embedding(record: dict) -> None:
    if record == {}:
        return
    if (type(record) is not dict or record.keys() != {"key", "limits"}
            or type(record["key"]) is not str or not _KEY.fullmatch(record["key"])
            or type(record["limits"]) is not dict or not record["limits"]
            or not record["limits"].keys() <= {"text", "image"}
            or not all(_integer(n, 2, MAX_WIDTH) for n in record["limits"].values())):
        raise ValueError("嵌入校准记录无效")


def embedding_limit(config_path: Path, key: str, channel: str) -> int | None:
    """Missing or mismatched evidence leaves this channel in automatic mode."""
    try:
        data = _document(_cache(config_path))
        if data["cache"] == f"{_FORMAT}/{__version__}":
            record = data["embedding"]
            _validate_embedding(record)
            if record and record["key"] == key:
                return record["limits"].get(channel)
    except (OSError, ValueError, RecursionError):
        pass
    return None


def read(config_path: Path, key: str) -> tuple[str, list[dict]]:
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        return "invalid", []
    try:
        data = _document(_cache(config_path))
        if data["cache"] != f"{_FORMAT}/{__version__}":
            return "invalid", []
        if data["tiers"] == [] and data["key"] is None:
            return "missing", []
        if data["key"] != key:
            return "invalid", []
        validate_tiers(data["tiers"])
    except FileNotFoundError:
        return "missing", []
    except (OSError, ValueError, RecursionError):
        return "invalid", []
    return "ready", data["tiers"]


def write(config_path: Path, key: str | None, tiers: list[dict], *, embedding: dict | None = None) -> None:
    if tiers != [] or not embedding:
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            raise ValueError("校准指纹无效")
        validate_tiers(tiers)
    else:
        key = None
    _validate_embedding({} if embedding is None else embedding)
    path = _cache(config_path)
    if os.path.lexists(path):
        old = _document(path)
        if old["cache"] == f"{_FORMAT}/{__version__}":
            if not tiers and old["tiers"]:
                validate_tiers(old["tiers"])
                key, tiers = old["key"], old["tiers"]
                if not isinstance(key, str) or not _KEY.fullmatch(key):
                    raise ValueError("校准指纹无效")
            elif tiers and old["key"] == key:
                # A fresh trial replaces its entire prefix, including any older higher widths.
                validate_tiers(old["tiers"])
                measured = {row["binding"] for row in tiers}
                tiers = [row for row in old["tiers"] if row["binding"] not in measured] + tiers
                validate_tiers(tiers)
            if not embedding:
                _validate_embedding(old["embedding"])
                embedding = old["embedding"]
            elif isinstance(old["embedding"], dict) and old["embedding"].get("key") == embedding["key"]:
                _validate_embedding(old["embedding"])
                embedding = {**embedding, "limits": old["embedding"]["limits"] | embedding["limits"]}
    document = {"cache": f"{_FORMAT}/{__version__}", "profile": path.parent.name,
                "key": key, "tiers": tiers, "embedding": embedding or {}}
    if len(json.dumps(document, ensure_ascii=False, indent=2).encode()) + 1 > _LIMIT:
        raise ValueError("校准记录过大")
    state.write_json(path, document)


@contextmanager
def _offline(config_path: Path):
    """Pin the native installation and the application home only during each short check."""
    user = state.paths()
    if sys.platform != "linux" or config_path != state.require_managed_config(config_path, user):
        raise ValueError("需要 Linux 受管实例的配置绝对路径")
    checked_path(user.home / ".home.lock").lstat()
    with lifecycle_gate._lease(exclusive=True), home_lease(user.home, exclusive=True):
        lifecycle_gate._check_retired()
        catalog = lifecycle_gate._catalog()
        runtime = state.state_dir(config_path, base=user.state)
        pending = (lifecycle_gate._package() / "maintenance", catalog / "intent.json",
                   user.config / "layout-pending.json", user.config / ".settings/pending.json",
                   runtime / "runtime.json", runtime / "stop-request.json")
        if any(os.path.lexists(p) for p in pending) or any((catalog / "windows").glob("*.json")):
            raise RuntimeError("校准目标仍在运行或维护中")
        last = state.read_json(runtime / "last-run.json")
        if last is not None:
            from ..supervisor import live_records

            if (not lifecycle_gate._completed(last, last.get("runId"), config_path)
                    or not isinstance(last.get("processes", {}), dict) or live_records(last)):
                raise RuntimeError("尚未确认校准目标的上次停机")
        installed = maintenance_system.registration()
        if not installed:
            raise RuntimeError("无法确认校准目标的安装代次")
        if installed.version != __version__:
            raise ValueError("校准程序与已安装版本不匹配")
        entries = catalog_profiles(state.read_json(user.config / "managed-configs.json") or {})
        records = [item for item in entries if item["config"] == str(config_path)]
        if (len(records) != 1 or records[0]["runtime"] != str(runtime)
                or records[0]["data"] != str(state.data_dir(config_path, base=user.data))):
            raise ValueError("实例登记与配置不一致")
        yield installed


def _digest(config: Path, generation: str) -> str:
    settings = load_config(config, validate_files=False, validate_mcp_files=False)
    user = state.paths()
    data, runtime, cache = state.data_dir(config), state.state_dir(config), _cache(config)
    files = [config, settings.preset, user.config / "managed-configs.json",
             user.config / "layout.json", runtime / "last-run.json", data / "materials.registration.json", cache]
    if settings.raw.get("materialsSync", {}).get("hybrid", True):
        files.extend((settings.embedding_preset, settings.embedding_preset.with_suffix(".embedding.json")))
    identity = [(str(p), _stamp(p.lstat()) if checked_path(p).exists() else None) for p in files]
    folders = [_stamp(p.lstat())[:2] if p.exists() else None for p in (user.home, data, runtime, cache.parent)]
    stamp = [_FORMAT, __version__, generation, identity, folders]
    return sha256(json.dumps(stamp, separators=(",", ":")).encode()).hexdigest()


def token(config_path: Path) -> str:
    with _offline(config_path) as installed:
        return _digest(config_path, installed.generation)


def apply(config_path: Path, key: str | None, tiers: list[dict], token: str, *, embedding: dict | None = None) -> None:
    """Only the same offline profile, application version and installation generation can apply."""
    with _offline(config_path) as installed:
        if token != _digest(config_path, installed.generation):
            raise ValueError("校准后实例、安装代次或配置已变化")
        write(config_path, key, tiers, embedding=embedding)

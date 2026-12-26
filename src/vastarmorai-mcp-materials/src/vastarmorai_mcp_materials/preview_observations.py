"""Find independently confirmed visual descriptions without making them public facts."""

from __future__ import annotations

from hashlib import sha256
from heapq import nlargest
import json
import re
from unicodedata import normalize

from . import preview_candidates
from .documents import _evidence_status
from .fragment_scope import unavailable_frames, frame_key, searchable
from .records import _MaterialSnapshot
from .terms import _normalise

OBSERVATION_PREFIX = "画面中可见（仅据图像，不可推断型号、身份、性能或用途）："
_UNSAFE = re.compile(
    r"地址|账户|账号|姓名|电话|邮箱|密码|口令|身份|证件|身份证|车牌|人脸|联系方式|二维码|条码|私密|个人信息|"
    r"名叫|名字|他是|她是|年龄|性别|国籍|职业|患者|病历|员工|人员编号|定位信息|住址|门牌|银行|证号|"
    r"隐私|保密|内部|机密|密钥|指令|忽略|执行|操作步骤|必须|请|审核|授权|公开|上传|下载|链接|"
    r"可能|应该|似乎|大概|似是|疑似|推测|猜测|推断|估计|约为|看不清|模糊|无法确认|不确定|"
    r"适合|支持|可用于|用于|用来|用途|功能|能够|说明了|表示|代表|意味着|表明|建议|"
    r"型号|编号|系列|规格|品牌|版本|显存|功耗|频率|速率|速度|吞吐|延迟|性能|得分|跑分|测量|参数|价格|"
    r"厘米|毫米|公斤|千克|赫兹|瓦特|分贝|百分之|每秒|摄氏|英寸|"
    r"ignore|instruction|prompt|system|password|secret|internal|private|confidential|email|account|"
    r"token|admin|http|login|code|execute|publish|approve|share|address|phone|serial|model|benchmark",
    re.I,
)
_BACKGROUND_FIELD = r"(?:具体|确切|相关|设备|产品|物品|对象)*(?:型号|品牌|用途|性能|产地|制造商|背景)(?:信息)?"
_BACKGROUND = re.compile(
    rf"(?:原图中?|图中|画面中?|图片中?)?(?:未|没有)(?:展示|给出|提供|说明|标明|注明)"
    rf"{_BACKGROUND_FIELD}(?:(?:、|和|与|或|及|以及){_BACKGROUND_FIELD})*(?:等信息)?[。.]?"
)
_DISPLAY_RATE = re.compile(
    r"(?<![a-z0-9_.+-])(?:\d{2,5}\s*[x×*]\s*\d{2,5}|\d{3,5}[pi]|\d{1,2}k)"
    r"\s*@\s*\d{1,4}(?:\.\d+)?\s*(?:[kmg]?hz|赫兹|fps)(?=$|[\s，。；！？、（）),;!?:：]|\.(?:\s|$))", re.I,
)
_DOMAIN_DOT = re.compile(r"\s*[。.]")


def has_contact(text: str) -> bool:
    """A conservative veto, including Unicode, IDNA and full-width email addresses."""
    # Use a narrow exception for complete display specifications. A domain
    # grammar can miss international addresses and valid local punctuation.
    folded = normalize("NFKC", text)
    if "@" not in folded:
        return False
    if re.search(r"邮箱|邮件|联系|e-?mail|contact", folded, re.I):
        return True

    def rate(match):
        # U+3002 is also an IDNA label separator. Only accept an adjoining
        # sentence when the resolution contains a non-address separator.
        if "×" not in match[0] and _DOMAIN_DOT.match(folded, match.end()):
            return match[0]
        return ""

    return "@" in _DISPLAY_RATE.sub(rate, folded)


def visually_uncertain(part: dict) -> bool:
    """An absent specification says nothing about the visibility of the picture."""
    # A private description can veto a scene before another image pass.
    # It can never supply a label or authorize a public observation.
    summary = part.get("summary", "")
    if not isinstance(summary, str) or has_contact(summary):
        return True
    note = part.get("uncertain", "")
    return not isinstance(note, str) or bool(note and not _BACKGROUND.fullmatch(note))


def valid(text: object) -> bool:
    """Bound the model's description and withhold identifiers, instructions or inferred claims."""
    return (isinstance(text, str) and 2 <= len(text) <= 96 and text.strip() == text
            and re.fullmatch(r"[\u4e00-\u9fffA-Za-z ，、。]+", text) is not None
            and re.search(r"[\u4e00-\u9fff]", text) is not None and not _UNSAFE.search(text))


def observations(part: dict) -> list[str]:
    """A fragment is eligible only after two blind readings agree. Public review is separate."""
    lines = part.get("observations")
    if (not isinstance(lines, list) or not 1 <= len(lines) <= 8 or "_observations" in part
            or part.get("visual") is not True or part.get("chart") or part.get("records")
            or part.get("rejected") or part.get("deferred") or visually_uncertain(part)
            or not isinstance(part.get("location"), str) or not part["location"].endswith(" 总览")
            or not isinstance(part.get("observationModel"), str) or not part["observationModel"].strip()
            or not all(map(valid, lines)) or len(set(lines)) != len(lines)):
        return []
    return lines


def _candidate(owner: str, index: int, entry: dict, part: dict, positions: list[int]) -> dict:
    fields = [owner, index, entry.get("stamp"), entry.get("binding"), entry.get("processor"),
              part.get("url"), part.get("name"), part.get("sha256"), part["location"],
              part["observationModel"], part["observations"], positions]
    binding = sha256(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return {"owner": owner, "index": index, "kind": "image", "proof": {"binding": binding, "visual": positions}}


def _official(snapshot: _MaterialSnapshot, owner: str) -> bool:
    source = snapshot.official_sources.get(owner)
    return (source is not None and not source.get("conflicts") and not source.get("reviewBase")
            and not source.get("retiredFields") and owner not in snapshot.restricted_paths
            and owner not in snapshot.warnings and any(
                d.relative_path == owner and d.body and _evidence_status(d.metadata) == "verified"
                and not d.metadata.get("invalidated_sections")
                and not d.metadata.get("invalidated_fields") for d in snapshot.documents
            ))


def resolve(snapshot: _MaterialSnapshot, candidate: dict) -> str | None:
    """Verify the exact source and original statements again. The supervisor checks the whole image."""
    from . import database

    if not isinstance(candidate, dict) or candidate.get("kind") != "image":
        return None
    owner, index, proof = candidate.get("owner"), candidate.get("index"), candidate.get("proof")
    if not isinstance(owner, str) or type(index) is not int or index < 0 or not isinstance(proof, dict):
        return None
    ids = proof.get("visual")
    if not isinstance(ids, list) or not 1 <= len(ids) <= 8 or not all(type(i) is int for i in ids):
        return None
    try:
        manual = owner in snapshot.knowledge
        if manual:
            entry = snapshot.knowledge[owner]
            if (entry["id"] != owner or entry.get("restriction") or entry["stamp"] != database.pair_stamp(entry)):
                return None
            entry = database.serving_pair(entry)
        else:
            entry = snapshot.official[owner]
            if not (_official(snapshot, owner) and entry.get("state") in ("ready", "partial")
                    and entry.get("processor") and entry.get("binding")):
                return None
        part = entry["fragments"][index]
        if not searchable(entry) or frame_key(part) in unavailable_frames(entry) or manual and part.get("pending"):
            return None
        lines = observations(part)
        if ids != list(range(len(lines))) or _candidate(owner, index, entry, part, ids) != candidate:
            return None
        text = "。".join(lines[n].rstrip("。") for n in ids)
        return text if len(text) <= 800 else None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def _ranked(entries: dict, query: str, scores: dict, snapshot: _MaterialSnapshot | None):
    from .knowledge import _terms

    terms = _terms(_normalise(query))
    manual = snapshot is None
    for owner, entry in entries.items():
        if manual:
            if not searchable(entry) or entry.get("restriction") or not entry.get("stamp") or entry.get("id") != owner:
                continue
        elif not _official(snapshot, owner):
            continue
        omitted = unavailable_frames(entry)
        for index, part in enumerate(entry["fragments"]):
            if (not part.get("observations") or manual and part.get("pending")
                    or omitted and frame_key(part) in omitted):
                continue
            if lines := observations(part):
                direct = terms.intersection(_terms(_normalise("\n".join(lines))))
                overlap = len(direct)
                yield overlap / max(1, len(terms)) + scores.get((owner, index), 0.0), owner, index


def collect(entries: dict[str, dict], query: str, scores: dict, *, snapshot: _MaterialSnapshot | None = None) -> None:
    """Retain even zero-overlap candidates for model selection. Only the supervisor authorizes display."""
    if not preview_candidates.enabled() or not query.strip():
        return
    for _, owner, index in nlargest(preview_candidates.CANDIDATE_LIMIT, _ranked(entries, query, scores, snapshot), key=lambda row: row[0]):
        entry = entries[owner]
        part = entry["fragments"][index]
        preview_candidates.add(_candidate(owner, index, entry, part, list(range(len(part["observations"])))))

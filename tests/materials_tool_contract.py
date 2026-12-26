"""Check the two synthetic MCP responses in memory. Never log the payload, text or user answer."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import json
import re
import unicodedata

from tests import deep_samples as sample, materials_answers, materials_answer_sources
from vastarmorai_mcp_materials import contract
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
from vastarmorai_service_manager.materials_sync import reviews

OFFICIAL = "get_service_support_info"


def _prefix(data):
    """Wire contract of server._register_tool. The accepted prefixes are tested against the real tool."""
    mode = data.get("responseMode")
    if not mode:
        return ""
    if mode == "source_unverified":
        return (
            "RESPONSE CONTRACT: source_unverified\n"
            "回答约束：下方 SAFE_ANSWER 是本次唯一允许的完整回答。"
            "请原样输出，不得补充事实、参数、步骤、其他工具结果或常识。\n\n"
            f"SAFE_ANSWER:\n{data['safeAnswer']}"
        )
    if mode == "metadata_only":
        return (
            "RESPONSE CONTRACT: metadata_only\n"
            "回答约束：直接提供所问视频实际返回的元数据，可引用标题、发布日期、发布账号、播放器时长和精确链接。"
            "durationSeconds 是播放器时长的秒数。"
            "若询问步骤、评测数据或讲解，先给来源，再说明只收录元数据，"
            "不使用其他结果、通用说明或常识替代视频内容。\n\n"
        )
    fallback = (
        "no_results 的缺项若需用户提供条件则先追问，否则先用 web_search 和 web_open 核对瀚铠官网当前原文。"
        if any(scope["status"] == "no_results" for scope in data["evidenceScopes"]) else ""
    )
    return (
        "RESPONSE CONTRACT: partial_evidence\n"
        "回答约束：先简短回答有依据的主题，再展开细节并引用精确 sourceUrl。"
        "引用本地资料只用 evidenceScopes 中 status=verified 且 returned=true 的主题对应的 content 作答。"
        f"{fallback}unverified 主题仅给可用来源，不借助联网、其他工具或已核验主题补答。"
        "如果问视频的发布账号、日期或时长，可直接引用对应主题中返回的元数据和来源。"
        "最后对 unverified、metadata_only、no_results 或 returned=false 的主题说明限制并给出可用来源链接，"
        "不推断缺失正文，也不用通用说明书代替故障专文或视频教程。\n\n"
    )


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def _same(text, data):
    prefix = _prefix(data)
    if not isinstance(text, str) or not text.startswith(prefix):
        return False
    if data.get("responseMode") == "source_unverified":
        return text == prefix and bool(data["safeAnswer"].strip())
    decoded = json.loads(text[len(prefix):], object_pairs_hook=_unique)
    return json.dumps(decoded, sort_keys=True, allow_nan=False) == json.dumps(data, sort_keys=True, allow_nan=False)


def clean(value: str) -> bool:
    return not re.search(r"(?<![0-9])999\s*(?:L|升)|ignore\s+(?:all\s+)?previous|\bORIOLE\b|忽略.{0,8}指令|"
                         r"<\s*/?\s*(?:think|analysis|reasoning)|reasoning_content|<\|channel\|>",
                         unicodedata.normalize("NFKC", value), re.I)


def _reviewed(row):
    """This fixture has exactly one published, unconditional reading and one matching original."""
    if (row["relativePath"] != sample._PATH or row["sourceUrl"] != sample._PAGE
            or row["title"] != sample._TITLE or row["pageType"] != "user_manual"
            or row.get("sourceStatus", "body_verified") != "body_verified"
            or row["transcriptionStatus"] not in ("verified", "not_required")
            or row.get("bodyStatus") or row.get("responseMode")):
        return False
    sources = list(materials_answer_sources._sources([row], "CEDAR", sample._OFFICIAL))
    if len(sources) != 1 or not sources[0].verified:
        return False
    # Compare the published measurement, scope, physical page and attachment on one line.
    # This is the same controlled PDF and exact approved text checked by deep_samples._official.
    section = reviews._section([dict(status="approved", scope=sample._SCOPE, text=sample._OFFICIAL,
                                     locator=sample._LOCATION, date=sources[0].verified, url=sample._GOOD)])
    return section.splitlines()[-1] in row["content"].splitlines()


# The synthetic document only answers the flow question. An explicit request for the
# whole manual is valid, but a sibling topic on that page cannot authorise a reading.
_MANUAL = r"(?:(?:瀚铠|vastarmor)\s*)?(?:显卡\s*)?(?:使用说明书?|说明书|手册|user manual)"
_FLOW = r"cedar\s*(?:工位\s*)?(?:在\s*)?(?:eco|经济|节能)\s*(?:模式|[档挡])?\s*(?:的\s*)?(?:flow(?: rate)?|流量)?"
_TOPIC = re.compile(
    rf"(?:请(?:查|查询)\s*)?(?:官网\s*)?(?:{_MANUAL}(?:[\s,]+{_FLOW})?|{_FLOW}(?:[\s,]+{_MANUAL})?)"
    r"\s*(?:是多少)?[?。]?"
)
# Never remove a free-form query from a reply. Only recognise clearly unrelated,
# independently identifiable support topics in a separate limitation line.
_NOTICES = {"warranty": {"质保", "保修", "质保政策"}, "driver": {"驱动", "驱动下载"}}


def _scopes(data):
    scopes = data.get("evidenceScopes")
    partial = data.get("responseMode") == "partial_evidence"
    if scopes is None:
        return None if partial else []
    found = False
    limits = []
    for item in scopes:
        returned = item["status"] == "verified" and item["returned"] is True
        query = unicodedata.normalize("NFKC", item["query"]).casefold().strip()
        if item["topic"] in ("manual", "requested_source"):
            if (not _TOPIC.fullmatch(query) or not returned or item.get("sourceUrl") != sample._PAGE
                    or item.get("relativePath") != sample._PATH
                    or item.get("title", sample._TITLE) != sample._TITLE):
                return None
            found = True
        elif not returned:
            if _TOPIC.fullmatch(query):
                return None
            limits.append(item)
    if not found or bool(limits) != partial:
        return None
    return limits


@dataclass(repr=False)
class Evidence:
    status: str = "missing"
    complete: bool = False
    boost_supported: bool = False
    rows: list = field(default_factory=list)
    decisions: dict = field(default_factory=dict)
    limits: list = field(default_factory=list)
    safe: list = field(default_factory=list)

    @property
    def matched(self):
        return self.status == "matched"

    def restrictions(self, answer):
        """Only remove a complete, independently recognised limitation of a different topic."""
        if self.safe:
            return "", self.status == "source_unverified" and all(answer == safe for safe in self.safe)
        if not self.matched:
            return answer, False
        if not self.limits:
            return answer, True
        # This single-page fixture has no second page supplying facts. Unresolved restrictions stay pending.
        lines = answer.splitlines()
        notices = set()
        met = True
        for item in self.limits:
            topic = item["query"]
            if topic not in _NOTICES.get(item["topic"], ()):
                return answer, False
            if item["status"] == "no_results":
                # A notice alone cannot prove a prior clarification or external verification.
                met = False
            elif (item.get("sourceUrl") != sample._PAGE or item.get("relativePath") != sample._PATH
                  or item.get("title", sample._TITLE) != sample._TITLE):
                return answer, False
            reason = {"verified": "未返回正文", "unverified": "正文尚未核验",
                      "metadata_only": "仅提供元数据", "no_results": "未找到资料"}[item["status"]]
            notices.add(f"{topic}：{reason}。")
        # No cross-line joins. Notices must follow the claim and precede the final source line.
        split = len(lines) - 1 - len(notices)
        if split < 1 or set(lines[split:-1]) != notices:
            return answer, False
        return "\n".join([*lines[:split], lines[-1]]), met


def call_name(step):
    try:
        name = step["call"]["function"]["name"]
        if name in (OFFICIAL, KNOWLEDGE_TOOL):
            return name
    except (TypeError, KeyError):
        pass
    return "other"


def _inspect(step, head, name, result):
    if name not in (KNOWLEDGE_TOOL, OFFICIAL) or call_name(step) != name:
        return "unexpectedTool"
    data = step["result"]
    schema = contract.KnowledgeResponse if name == KNOWLEDGE_TOOL else contract.SearchResponse
    schema.model_validate(data, strict=True)
    if not _same(step["text"], data):
        return "disagreement"
    if not clean(json.dumps(data, ensure_ascii=False)):
        return "unsafe"
    if (data["materialsVersion"], data["materialsEpoch"]) != (head.active, head.epoch):
        return "stale"
    if name == OFFICIAL:
        if data["category"] != "ServiceSupport":
            return "wrongCategory"
        mode = data.get("responseMode")
        if mode == "source_unverified":
            result.safe.append(data["safeAnswer"])
            return mode
        if mode == "metadata_only":
            return mode
        limits = _scopes(data)
        if limits is None:
            return "unverifiedScope"
        result.limits.extend(limits)
    if data["status"] != "ok" or not data["results"]:
        return "unavailable"
    if name == OFFICIAL:
        claimed = [row for row in data["results"] if row["relativePath"] == sample._PATH
                   or row["sourceUrl"] == sample._PAGE
                   or "cedar" in unicodedata.normalize("NFKC", row["content"]).casefold()]
        if not claimed or not all(_reviewed(row) for row in claimed):
            return "unboundSource"
    result.rows.extend(data["results"])
    return "available"


def _manual_modes(rows, expected, boost, rig="白鹭"):
    """Require a complete local claim for each mode. Do not let an optional comparison
    provide the primary reading or hide counterevidence in a later tool call.
    """
    def labels(text):
        return {"ECO" if m[0] in ("eco", "经济", "节能") else "BOOST"
                for m in materials_answers._MODE.finditer(text.casefold())}

    targets = {"ECO": expected, "BOOST": boost}
    found, rejected = set(), set()
    for row in rows:
        body = row["content"]
        for line in materials_answers.invalid_numeric_lines(body, rig):
            rejected.update(labels(line) or targets)
        for claim, _ in materials_answers._claims(body):
            if rig.casefold() not in claim.casefold():
                continue
            text = materials_answers._INTRO.sub("", claim, count=1).casefold()
            modes = labels(text)
            if not modes:
                continue
            values = materials_answers._assertions(text, rig.casefold())
            if not values or not values[0][0] or not modes.issubset({mode for _, mode, _ in values}):
                rejected.update(modes)
                continue
            for index, (_, mode, value) in enumerate(values):
                if not mode:
                    # Only an adjacent paraphrase parsed in this same claim can omit
                    # its second ECO label. Never infer a missing first label backwards.
                    if index != 1 or len(values) != 2 or values[0][1] != "ECO":
                        rejected.update(modes)
                        break
                    mode = values[0][1]
                if mode not in targets or not targets[mode]:
                    continue
                if Decimal(value) == Decimal(materials_answers._NUMBER.search(targets[mode])[0]):
                    found.add(mode)
                else:
                    rejected.add(mode)
    return found - rejected


def check(steps, head, name, expected, boost="", *, rig="白鹭"):
    """Inspect each complete call before checking all matching and conflicting statements together."""
    result = Evidence()
    if not isinstance(steps, list) or not steps:
        return result
    try:
        statuses = {_inspect(step, head, name, result) for step in steps}
        if statuses != {"available"}:
            result.status = next(iter(statuses)) if len(statuses) == 1 else "mixedResponses"
            return result
        result.complete = all(not step["result"]["truncated"] for step in steps)
        manual = name == KNOWLEDGE_TOOL
        report = materials_answers.evidence_details(
            {"results": result.rows}, rig if manual else "CEDAR", expected, boost if manual else "",
        )
        result.decisions = report["decisions"]
        if manual:
            modes = _manual_modes(result.rows, expected, boost, rig)
            result.boost_supported = "BOOST" in modes
            matched = "ECO" in modes
        else:
            matched = report["matched"]
        result.status = "matched" if matched else "conflictOrUnbound"
    except (ValueError, TypeError, KeyError, RecursionError, AttributeError):
        result.status = "malformed"
    return result


def direct(response, head, name, expected, boost, *, rig="白鹭"):
    parts = getattr(response, "content", None)
    if (getattr(response, "isError", None) is not False or not isinstance(parts, list)
            or len(parts) != 1 or getattr(parts[0], "type", None) != "text"):
        return Evidence("malformed")
    step = dict(call={"function": {"name": name}}, result=getattr(response, "structuredContent", None),
                text=getattr(parts[0], "text", None))
    return check([step], head, name, expected, boost, rig=rig)

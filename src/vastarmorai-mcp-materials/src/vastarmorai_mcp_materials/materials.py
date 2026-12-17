from __future__ import annotations

import math
import os
import re
import stat
import tomllib
import traceback
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from threading import RLock
from typing import Any

from .config import MaterialSettings, material_io_path
from .safety import safety_response
from .support import (
    DOCK, FAULT_TERMS, ROLLBACK_OUTCOME, WARRANTY_TERMS, WEB_FALLBACK,
    apply_customer_guidance, driver_system_labels, driver_systems, needs_driver_symptom, support_intents,
)


CATEGORY_DIRECTORIES = {
    "Products": "Products",
    "ServiceSupport": "ServiceSupport",
    "SocialMedia": "SocialMedia",
    "SalesNetwork": "SalesNetwork",
    "AboutVASTARMOR": "AboutVASTARMOR",
}

_LATIN_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_HAN_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_LABELLED_LIST_ITEM = re.compile(r"^\s*[-*+]\s+([^：:|]{1,40})\s*[：:]\s*(.+?)\s*$")
_MODEL_FIELD_LABELS = frozenset(
    {
        "型号",
        "产品型号",
        "产品编号",
        "产品编码",
        "显卡型号",
        "model",
        "model number",
        "part number",
        "sku",
    }
)
_IDENTITY_FIELD_SUFFIX = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(re.escape(label) for label in sorted(_MODEL_FIELD_LABELS, key=len, reverse=True))
    + r")\s*(?:(?:[:：]|是|为|is\b)\s*)*$"
)
_TABLE_HEADER_LABELS = frozenset(
    {"参数", "字段", "项目", "规格", "规格项目", "官网字段", "页面标注的操作系统", "系列"}
)
_TABLE_HEADER_VALUES = frozenset(
    {"值", "内容", "页面记录", "参数值", "规格值", "官网记录", "核验记录", "官网所列入口", "产品数"}
)
_COLOR_FIELD_LABELS = frozenset({"颜色", "外观颜色", "color", "colour"})
_CAPACITY_FIELD_LABELS = frozenset({"显存大小", "显存容量", "显存配置", "vram", "memory size", "memory capacity"})
_FAN_SIZE_FIELDS = frozenset({"风扇直径", "风扇尺寸"})
_FAN_DIAMETER = re.compile(r"(?<![\d.])(\d{2,3})\s*(?:mm|毫米)的?(?:大?直径)?风扇", re.I)
# Consume specific terms first. For example, a memory clock cannot be evidenced
# by a memory size or the chip's boost clock. Labels use _normalise spelling.
_SPECIFICATION_REQUESTS = (
    # A feature name in promotional copy, the dimensions of the whole card
    # or the recommended PSU do not establish these component measurements.
    (re.compile(r"(?:光追|光线追踪|光线|rt)(?:单元|核心|加速器)(?:数量|个数|数)?"),
     frozenset({"光追单元数量", "光线追踪加速器数量", "光追核心数"})),
    (re.compile(r"(?<![a-z0-9])tbp(?![a-z0-9])"), frozenset({"tbp", "典型板卡功耗"})),
    (re.compile(r"(?<![a-z0-9])tdp(?![a-z0-9])"), frozenset({"tdp", "热设计功耗"})),
    (re.compile(r"(?:整卡|板卡|显卡|典型|满载)?功耗"), frozenset({"功耗", "整卡功耗", "板卡功耗", "典型功耗"})),
    (re.compile(r"风扇(?:直径|尺寸|大小)"), _FAN_SIZE_FIELDS),
    (re.compile(r"风扇(?:个数|数量|数)"), frozenset({"风扇数量", "风扇个数"})),
    (re.compile(r"供电相数|几相供电"), frozenset({"供电相数"})),
    (re.compile(r"显存延迟"), frozenset({"显存延迟"})),
    (re.compile(r"显存接口"), frozenset({"显存接口"})),
    (re.compile(r"流处理器(?:数量|个数|数)?|stream processors?"), frozenset({"流处理器"})),
    (re.compile(r"(?:显存)?位宽"), frozenset({"显存位宽"})),
    (re.compile(r"(?:最大)?(?:显存)?带宽"), frozenset({"最大显存带宽"})),
    (re.compile(r"显存(?:类型|种类)"), frozenset({"显存类型"})),
    (re.compile(r"显存(?:频率|时钟|速率)"), frozenset({"显存频率"})),
    (re.compile(r"显存(?!接口)(?:大小|容量|配置)?|vram"), _CAPACITY_FIELD_LABELS),
    (re.compile(r"核心(?:频率|时钟)"), frozenset({"核心频率"})),
    (re.compile(r"基础频率|基准频率|base clock"), frozenset({"基础频率"})),
    (re.compile(r"游戏频率|game clock"), frozenset({"游戏频率"})),
    (re.compile(r"加速频率|boost(?: clock|频率)?"), frozenset({"加速频率"})),
    (re.compile(r"infinity\s*cache|无限缓存"), frozenset({"infinity cache", "infinitycache"})),
    (re.compile(r"总线(?:标准|接口)?|pci(?:e| express)(?:版本|接口)?"), frozenset({"总线标准"})),
    (re.compile(r"direct\s*x|dx\d+"), frozenset({"directx"})),
    (re.compile(r"双\s*bios"), frozenset({"是否支持双bios"})),
    (re.compile(r"风扇(?:不转|停转|启停|温控启停)|温控启停"), frozenset({"是否支持风扇温控启停"})),
    (re.compile(r"尺寸|长度|宽度|厚度|高度|长宽高|多长"), frozenset({"显卡尺寸", "尺寸"})),
    (re.compile(r"(?:外接)?供电(?:接口|插头)?|几针|pin"), frozenset({"供电接口"})),
    (re.compile(r"(?:建议|推荐)?电源(?:功率)?"), frozenset({"建议电源"})),
    (re.compile(r"(?:视频|显示)?输出(?:接口)?|(?<![a-z0-9])(?:hdmi|displayport|dp)(?![a-z])(?:接口)?"), frozenset({"输出接口"})),
    (re.compile(r"上行接口"), frozenset({"上行接口"})),
    (re.compile(r"[拓扩]展接口"), frozenset({"拓展接口", "扩展接口"})),
    (re.compile(r"支[援持](?:的)?(?:操作)?系统"), frozenset({"支援系统", "支持系统"})),
    (re.compile(r"材质|材料"), frozenset({"材质"})),
    (re.compile(r"(?:外观)?颜色"), _COLOR_FIELD_LABELS),
)
_COMPARISON_WORDS = re.compile(
    r"请问|请帮我|帮我|请|查询|查一下|列出|说明|给出|比较|对比|区别|差异|不同|一样|分别|详细|具体"
    r"|瀚铠|显卡|产品|型号|编号|参数|规格|版本|系列|详情|两款|这两张|两张|这两款|各自|各项"
    r"|是否|支持|有没有|有哪些|有何|是什么|什么|多少|几个|哪个|多大|以及|[的和与及是有吗呢]"
    r"|vastarmor|radeon|amd|egpu dock|gpu|vs|sku"
)
_IDENTITY_MODIFIER_LABEL = re.compile("|".join(
    re.escape(label) for label in sorted(
        _CAPACITY_FIELD_LABELS | _COLOR_FIELD_LABELS | {"显存", "容量"},
        key=lambda label: (-len(label), label),
    )
))
MAX_QUERY_CHARACTERS = 4096
MAX_QUERY_TOKENS = 1024
MAX_QUERY_SEGMENTS = 16
_URL = re.compile(r"https?://[^\s<>\[\]()]+", re.IGNORECASE)
_SKU = re.compile(r"(?<![a-z0-9])(?:ah-[a-z0-9]+(?:-[a-z0-9]+)*|vst\d[a-z0-9]+)(?![a-z0-9])")
_GPU = re.compile(r"(?<![a-z0-9])(rx|rtx|gtx)[\s-]*(\d{3,4})[\s-]*(xtx|xt|gre)?(?![a-z0-9])")
_GPU_WITH_ATTACHED_MODIFIER = re.compile(
    r"(?<![a-z0-9_-])((?:rx|rtx|gtx)[\s-]*\d{3,4}[\s-]*(?:xtx|xt|gre)?"
    r"|[5-9]\d{3}[\s-]*(?:xtx|xt|gre)|r[\s-]*\d{4})"
    r"(?=(?:lp|pro|ultra)?\d{1,3}\s*g(?:b)?(?![a-z0-9])|(?:lp|pro|ultra)(?![a-z0-9]))"
)
_VARIANT_WITH_CAPACITY = re.compile(r"(?<![a-z0-9_-])(lp|pro|ultra)(?=\d{1,3}\s*g(?:b)?(?![a-z0-9]))")
_COMPACT_GPU = re.compile(r"(?<![a-z0-9])([5-9]\d{3})[\s-]*(xtx|xt|gre)(?![a-z0-9])")
_PRO_GPU = re.compile(r"(?<![a-z0-9])r[\s-]*(\d{4})(?![a-z0-9])")
_BOARD_SERIES = re.compile(r"超合金|合金|星空|探索")
_BOARD_EDITION = re.compile(r"升级版|(?<![a-z0-9])(?:lp|pro|ultra)(?![a-z0-9])")
_WINDOWS_PRO = re.compile(r"(?<![a-z0-9_-])(win(?:dows)?(?:\s*(?:10|11))?)\s*pro(?![a-z0-9])")
_ENGLISH_SERIES = re.compile(r"(?<![a-z0-9_-])(super\s*alloy|alloy|starry\s*sky|explorer)(?![a-z0-9_-])")
_SERIES_NAMES = {"superalloy": "超合金", "alloy": "合金", "starrysky": "星空", "explorer": "探索"}
_COLOR = re.compile(r"[白黑红蓝绿银金粉紫]色")
_RELEASE_QUERY = re.compile(
    r"新品|新款|新产品|新发布|(?:最新|最近|近期|新近).{0,12}(?:发布|上市|首发|显卡|产品|新闻)"
    r"|(?:发布|上市|首发).{0,8}(?:显卡|产品)|(?:产品|显卡).{0,8}(?:发布|上市|首发|新闻)"
)
_CAPACITY = re.compile(r"(?<![a-z0-9])(\d{1,3})\s*g(?:b)?(?![a-z0-9]|\s*/\s*[a-z])")
_ALTERNATIVE = re.compile(
    r"(?:以及|和|与|对比|比较|[/、,]|(?<![a-z0-9])vs\.?(?![a-z0-9])"
    r"|(?:另(?:外)?一?|第[二三四五])(?:张|款|个|种)(?:显卡|型号|版本)?(?:是|为|用的?是?)?[:：]?"
    r"|另外|还有|还要|(?:(?<=gb)|(?<=g))\s+(?=\d{1,3}\s*g))\s*"
)
_NEGATED_VARIANT = re.compile(
    r"(?:非|不是|不要|不含|排除|不带|不选|不考虑|不想要|除了?)\s*(?:的|那款|这个)?\s*"
    r"(?:超合金|合金|星空|探索|升级版|[白黑红蓝绿银金粉紫]色|(?:lp|pro|ultra|\d{1,3}\s*gb?)(?![a-z0-9]))"
)
_GPU_OR_NUMBER = re.compile(_GPU.pattern + r"|(?<![a-z0-9_.-])([5-9]\d{3})(?![a-z0-9_-]|\.\d)")
_MEASUREMENT_PREFIX = re.compile(
    r"(?:预算|售价|价格|报价|价位|买成|到手价|花了|花费|人民币|[$¥]|内存|功率|频率|cpu|电源|转速|锐龙|ryzen|ddr\d?)"
    r"\s*(?:为|是|约|在|有|共|[:=])?\s*$"
)
_MEASUREMENT_UNIT = re.compile(
    r"\s*(?:(?:和|与|、|,)\s*\d{4}\s*){0,3}"
    r"(?:预算|价位|元|美元|块钱?|人民币|年|瓦|转|赫兹|毫安|毫米|兆|mhz|ghz|hz|rpm|mt/s|mm|gb|mb|w(?![a-z])|分\b)"
)
_CARD_NOUN = re.compile(r"超合金|合金|星空|探索|显卡|供电|建议电源|电源|显存|驱动|质保|保修|送修|型号|规格|参数")
_ALIASES = {
    "使用说明书": "使用说明",
    "使用手册": "使用说明",
    "说明书": "使用说明",
    "手册": "使用说明",
    "保修": "质保",
}
# One longest-first pass keeps an alias from rewriting the canonical text of
# another alias (for example 使用手册 must not become 使用使用说明).
_ALIAS_PATTERN = re.compile("|".join(re.escape(alias) for alias in sorted(_ALIASES, key=len, reverse=True)))
_VIDEO_METADATA_PAGE_TYPES = frozenset({"technical_support_article", "product_video_entry", "product_review_entry"})
_PUBLISHED_DATE_LINE = re.compile(r"^[ \t]*(?:[-*][ \t]+)?发布日期[ \t]*[：:][ \t]*(\d{4}-\d{2}-\d{2})\b", re.MULTILINE)
_PUBLISHER_LINE = re.compile(r"^[-*][ \t]+发布账号[ \t]*[：:][ \t]*([^\r\n]+)", re.MULTILINE)
_PUBLISHER_BYLINE = re.compile(r"^([^\s，。]{1,64})于 \d{4}-\d{2}-\d{2} 发布《", re.MULTILINE)
_PLAYER_DURATION = re.compile(r"播放器标示(?:的)?时长(?:约为|约|为)?[ \t]*(?:(\d+)[ \t]*分[ \t]*)?(\d+)[ \t]*秒")
_VIDEO_PAGE_QUERY = re.compile(
    r"(?:视频|宣传片).{0,16}(?:时长|多长|多久|几分钟|几秒|谁发|谁(?:发布|上传)|发布者|发布账号)"
    r"|(?:谁(?:发布|上传)|发布者|发布账号|时长).{0,16}(?:视频|宣传片)"
)
# Product leaves end with maintenance records about attachments, image hashes
# and source checks. They stay searchable but are omitted from returned content.
_SCAFFOLDING_SECTIONS = frozenset({"参数附件核验", "介绍图片与核验范围", "来源与检查状态"})
_KEPT_SCAFFOLDING_SUBSECTIONS = frozenset({"网页与附件的差异", "概览字段的记法差异"})
_DRIVER_SECTION = "驱动下载"
_FULL_BODY_TERMS = ("附件", "核验", "校验", "sha")
_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_IMAGE_HASH_LINE = re.compile(r"^\s*原图 SHA-256：")
_INLINE_IMAGE_HASH = re.compile(r"[，,]?\s*原图 SHA-256：`[0-9a-fA-F]+`")
_IMAGE_LINK_LINE = re.compile(r"^\s*\[官网原图\]\([^)\s]*\)(?:\s*·\s*\[核验附件\]\([^)\s]*\))?\s*$")
_CATEGORY_TOOLS = {
    "Products": "get_products_info",
    "ServiceSupport": "get_service_support_info",
    "SocialMedia": "get_social_media_info",
    "SalesNetwork": "get_sales_network_info",
    "AboutVASTARMOR": "get_about_vastarmor_info",
}
_ROUTING_TERMS = (
    ("ServiceSupport", ("驱动", "说明书", "手册", *WARRANTY_TERMS, "故障", "黑屏", "无信号", "花屏", "安装", "壁纸")),
    ("SocialMedia", ("评测", "视频", "新闻", "新品", "发布", "微博", "微信", "热线")),
    ("SalesNetwork", ("购买", "店铺", "京东", "天猫", "经销商", "价格")),
    ("AboutVASTARMOR", ("品牌", "条款", "隐私")),
    ("Products", ("参数", "规格", "尺寸", "长度", "风扇", "启停", "机箱")),
)
_PRICE_TERMS = ("价格", "多少钱", "售价", "报价")


@dataclass(frozen=True, slots=True)
class _ProductTarget:
    text: str
    tokens: frozenset[str]
    skus: frozenset[str]
    gpus: frozenset[str]
    capacities: frozenset[str]
    colors: frozenset[str]
    variants: frozenset[str]


@dataclass(frozen=True, slots=True)
class _Query:
    text: str
    tokens: frozenset[str]
    segments: tuple[str, ...]
    skus: frozenset[str]
    gpus: frozenset[str]
    capacities: frozenset[str]
    colors: frozenset[str]
    intents: tuple[str, ...]
    targets: tuple[_ProductTarget, ...]
    video_requested: bool
    catalog_requested: bool
    workload_memory: bool
    support_scopes: tuple[_Query, ...] = ()


@dataclass(frozen=True, slots=True)
class MaterialDocument:
    title: str
    source_url: str
    category: str
    relative_path: str
    metadata: dict[str, Any]
    body: str
    model_fields: tuple[str, ...]
    specification_fields: tuple[str, ...]
    searchable: str
    normalised_title: str
    normalised_body: str
    normalised_models: tuple[str, ...]
    normalised_specifications: str
    skus: frozenset[str]
    gpus: frozenset[str]
    capacities: frozenset[str]
    colors: frozenset[str]
    video_details: dict[str, str | int] | None
    variants: frozenset[str] = frozenset()
    published_date: str | None = None
    identity_source_urls: tuple[str, ...] = ()
    # Returned content for product leaves. Scoring and identity use body.
    content_body: str = ""
    omitted_sections: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SearchHit:
    document: MaterialDocument
    score: float


@dataclass(frozen=True, slots=True)
class _Evidence:
    query: _Query
    hit: SearchHit | None
    candidate_skus: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MaterialDiagnostic:
    relative_path: str
    error_type: str
    line: int | None = None
    column: int | None = None
    stage: str = "parse_document"
    error_code: str = "invalid_material"
    error_message: str = ""
    traceback_text: str = ""

    def as_log_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "relativePath": self.relative_path,
            "errorType": self.error_type,
            "stage": self.stage,
            "errorCode": self.error_code,
            "errorMessage": self.error_message,
            "traceback": self.traceback_text,
        }
        if self.line is not None:
            record["line"] = self.line
        if self.column is not None:
            record["column"] = self.column
        return record

    def summary(self) -> str:
        location = f" at line {self.line}" if self.line is not None else ""
        if self.column is not None:
            location += f", column {self.column}"
        return f"{self.relative_path}: {self.error_type}{location} [{self.error_code}]"


class _UnterminatedFrontMatterError(ValueError):
    """Identify a known format error with a stable public diagnostic code."""


_FileFingerprint = tuple[str, int, int, int, int]


@dataclass(frozen=True, slots=True)
class _MaterialSnapshot:
    fingerprint: tuple[_FileFingerprint, ...] | None = ()
    documents: tuple[MaterialDocument, ...] = ()
    diagnostics: tuple[MaterialDiagnostic, ...] = ()
    errors: tuple[str, ...] = ()


def _material_diagnostic(
    relative_path: str, error: Exception, *, stage: str | None = None
) -> MaterialDiagnostic:
    line: int | None = None
    column: int | None = None
    error_type = type(error).__name__
    error_stage = "parse_document"
    error_code = "invalid_material"
    if isinstance(error, tomllib.TOMLDecodeError):
        error_stage = "parse_front_matter"
        error_code = "invalid_front_matter"
        # TOML starts after the opening +++ line. Python 3.14 supplies structured positions.
        source_line = getattr(error, "lineno", None)
        source_column = getattr(error, "colno", None)
        if isinstance(source_line, int) and source_line > 0:
            line = source_line + 1
        if isinstance(source_column, int) and source_column > 0:
            column = source_column
    elif isinstance(error, UnicodeDecodeError):
        error_stage = "read_document"
        error_code = "invalid_encoding"
        prefix = error.object[:error.start].decode(error.encoding, errors="replace")
        line = prefix.count("\n") + 1
        column = len(prefix.rsplit("\n", 1)[-1]) + 1
    elif isinstance(error, _UnterminatedFrontMatterError):
        error_type = "ValueError"
        error_stage = "parse_front_matter"
        error_code = "unterminated_front_matter"
        line = 1
    elif isinstance(error, OSError):
        error_stage = "read_document"
        error_code = "material_io_error"
    return MaterialDiagnostic(
        relative_path, error_type, line, column, stage or error_stage, error_code,
        str(error), "".join(traceback.format_exception(error)),
    )


class MaterialIndex:
    def __init__(self, settings: MaterialSettings):
        self.settings = settings
        self.root = settings.root.resolve()
        self._io_root = material_io_path(self.root).resolve()
        self._lock = RLock()
        self._snapshot = _MaterialSnapshot()
        self._scan_diagnostics: list[MaterialDiagnostic] = []

    def _current_snapshot(self) -> _MaterialSnapshot:
        with self._lock:
            self.refresh_if_changed()
            return self._snapshot

    @property
    def errors(self) -> tuple[str, ...]:
        return self._current_snapshot().errors

    @property
    def document_count(self) -> int:
        return len(self._current_snapshot().documents)

    def diagnostic_snapshot(self) -> tuple[int, tuple[MaterialDiagnostic, ...]]:
        """Return consistent diagnostics containing text, never exception objects or frames."""
        snapshot = self._current_snapshot()
        return len(snapshot.documents), snapshot.diagnostics

    def _file_fingerprint(self, path: Path) -> _FileFingerprint:
        stat = path.stat()
        return (
            path.relative_to(self._io_root).as_posix(),
            stat.st_mtime_ns,
            stat.st_size,
            stat.st_ctime_ns,
            stat.st_ino,
        )

    def refresh_if_changed(self) -> bool:
        with self._lock:
            files = self._safe_markdown_files()
            candidates: list[tuple[Path, _FileFingerprint]] = []
            diagnostics = list(self._scan_diagnostics)
            retry_required = bool(diagnostics)
            for path in files:
                try:
                    candidates.append((path, self._file_fingerprint(path)))
                except FileNotFoundError:
                    # Removed files are normal during hot updates, not invalid materials.
                    continue
                except OSError as exc:
                    diagnostics.append(
                        _material_diagnostic(
                            path.relative_to(self._io_root).as_posix(), exc, stage="scan_document"
                        )
                    )
                    retry_required = True
            fingerprint = tuple(signature for _, signature in candidates)
            if not retry_required and fingerprint == self._snapshot.fingerprint:
                return False

            documents: list[MaterialDocument] = []
            for index, (path, signature) in enumerate(candidates):
                try:
                    document, signature = self._read_stable(path, signature)
                    candidates[index] = (path, signature)
                    documents.append(document)
                except FileNotFoundError:
                    retry_required = True
                except (OSError, UnicodeError, ValueError, tomllib.TOMLDecodeError) as exc:
                    relative = path.relative_to(self._io_root).as_posix()
                    diagnostics.append(_material_diagnostic(relative, exc))
                    retry_required = retry_required or isinstance(exc, OSError)
            self._snapshot = _MaterialSnapshot(
                fingerprint=None if retry_required else tuple(signature for _, signature in candidates),
                documents=tuple(_finalise_content_views(_inherit_driver_attributes(documents))),
                diagnostics=tuple(diagnostics),
                errors=tuple(diagnostic.summary() for diagnostic in diagnostics),
            )
            return True

    def _read_stable(
        self, path: Path, signature: _FileFingerprint,
    ) -> tuple[MaterialDocument, _FileFingerprint]:
        """Retry one replacement, including an interrupted front matter write."""
        for _ in range(2):
            if path.resolve(strict=True) != path:
                raise OSError("material path changed after scan")
            try:
                document = self._parse_document(path)
            except (OSError, ValueError):
                after = self._file_fingerprint(path)
                if after == signature:
                    raise
            else:
                after = self._file_fingerprint(path)
                if after == signature:
                    return document, after
            signature = after
        raise OSError("material changed during both reads")

    def search(
        self, category: str, query: str = "", limit: int | None = None, *,
        report: Callable[[tuple[int, tuple[MaterialDiagnostic, ...]]], object] | None = None,
    ) -> dict[str, Any]:
        if category not in CATEGORY_DIRECTORIES:
            raise ValueError(f"Unsupported category: {category}")
        prepared = _prepare_query(query)
        requested_limit = self.settings.default_limit if limit is None else limit
        if isinstance(requested_limit, bool) or not isinstance(requested_limit, int):
            raise ValueError("limit must be an integer")
        if not 1 <= requested_limit <= self.settings.max_limit:
            raise ValueError(f"limit must be between 1 and {self.settings.max_limit}")

        stop = safety_response(category, query)
        if stop is not None:
            return stop
        snapshot = self._current_snapshot()
        if report is not None:
            report((len(snapshot.documents), snapshot.diagnostics))
        normalised_query = prepared.text
        candidates = [document for document in snapshot.documents if document.category == category]
        hits: list[SearchHit]
        evidence: list[_Evidence] = []
        needs_model = False
        release_request = _release_request(prepared)
        releases = category == "SocialMedia" and release_request
        general_catalog = (
            prepared.catalog_requested and not (prepared.skus or prepared.gpus or prepared.intents)
            and _catalog_subject(prepared.text) in {
                "", "资料", "支持资料", "全部资料", "所有资料", "产品", "产品资料",
                "服务支持", "服务支持资料", "社交媒体", "社交媒体资料", "销售网络", "销售网络资料", "品牌资料",
            }
        )
        # An overview lists catalog order, which is not query relevance.
        overview = not normalised_query or general_catalog
        # Search calls are stateless. A change in symptoms after a rollback
        # cannot identify the earlier symptom or the relevant fault article.
        needs_symptom = category == "ServiceSupport" and (
            not prepared.intents and bool(ROLLBACK_OUTCOME.search(normalised_query))
            or prepared.intents == ("driver",) and needs_driver_symptom(normalised_query)
        )
        if needs_symptom:
            hits = []
        elif not overview:
            scopes = (
                prepared.support_scopes if category == "ServiceSupport" and prepared.support_scopes
                else tuple(_target_query(prepared, target) for target in prepared.targets) if len(prepared.targets) > 1
                else (prepared,)
            )
            merged: dict[str, SearchHit] = {}
            for scope in scopes:
                if _missing_model(category, scope):
                    needs_model = True
                    group = []
                else:
                    group = _rank_hits(candidates, scope, releases=releases)
                if len(prepared.targets) > 1 or (scope.gpus or scope.skus) and any(
                    hit.document.metadata.get("page_type") in {"product_detail", "driver_entry"} for hit in group
                ):
                    # Prefer explicit data sheets when the catalogue also matches.
                    group = [hit for hit in group if not _is_catalog(hit.document)] or group
                primary = group[0] if group else None
                if category == "ServiceSupport" and scope.intents == ("driver",) and (scope.skus or scope.gpus) and not scope.catalog_requested:
                    primary = next((hit for hit in group if hit.document.metadata.get("page_type") == "driver_entry"), primary)
                evidence.append(_Evidence(scope, primary, _candidate_skus(scope, group)))
                for hit in group:
                    previous = merged.get(hit.document.relative_path)
                    if previous is None or hit.score > previous.score:
                        merged[hit.document.relative_path] = hit
            hits = list(merged.values())
            if len(scopes) > 1:
                _sort_hits(hits, releases=releases)
            if category == "Products" and re.search(r"电源|供电|功率", normalised_query):
                hits = _prioritise_power_differences(hits)
        else:
            hits = _overview_hits([document for document in candidates if not general_catalog or _is_catalog(document)])

        coverage = [item.hit for item in evidence if item.hit is not None]
        mixed_support_evidence = len(evidence) > 1 and len({
            _evidence_status(hit.document.metadata) == "verified" for hit in coverage
        }) == 2
        if mixed_support_evidence:
            coverage.sort(key=lambda hit: _evidence_status(hit.document.metadata) != "verified")
        # News is ordered by publication date even when the question mentions
        # multiple cards in a different order. Scope order stays as requested.
        selected = hits[:requested_limit] if releases else _select_hits(hits, coverage, prepared, requested_limit)
        remaining = self.settings.total_character_limit
        results: list[dict[str, Any]] = []
        passages: dict[str, str] = {}
        spec_requests = _requested_specs(prepared.text) if category == "Products" else ()
        truncated = len(hits) > len(selected)
        for hit in selected:
            if remaining <= 1:
                truncated = True
                break
            allowance = min(self.settings.per_result_character_limit, remaining)
            document = hit.document
            verified = _evidence_status(document.metadata) == "verified"
            view_body, omitted_sections = _content_view(document, prepared) if verified else ("", ())
            if (
                document.metadata.get("page_type") == "product_detail" and len(view_body) > allowance
                and (any(spec_requests) or prepared.capacities or prepared.colors or any(t.variants for t in prepared.targets))
                and not any(term in prepared.text for term in _FULL_BODY_TERMS)
            ):
                content, was_truncated = _specification_passage(view_body, spec_requests, allowance), True
            else:
                content, was_truncated = _relevant_content(view_body, prepared, allowance)
            if was_truncated:
                passages[document.relative_path] = content
            remaining -= len(content)
            truncated = truncated or was_truncated
            results.append(
                {
                    "title": document.title,
                    "sourceUrl": document.source_url,
                    "relativePath": document.relative_path,
                    "pageType": str(document.metadata.get("page_type", "unknown")),
                    "collectedAt": str(document.metadata.get("collected_at", "unknown")),
                    "verifiedAt": str(document.metadata.get("verified_at", "unknown")),
                    "transcriptionStatus": str(
                        document.metadata.get("transcription_status", "unknown")
                    ),
                    "excerpt": _excerpt(content, query, prepared),
                    "content": content,
                    "score": round(hit.score, 3),
                    "relatedUrls": _string_list(document.metadata.get("related_urls")),
                }
            )
            if document.identity_source_urls:
                results[-1]["identitySourceUrls"] = list(document.identity_source_urls)
            if document.video_details is not None:
                results[-1].update(bodyStatus="metadata_only", **document.video_details)
            if document.published_date:
                results[-1]["publishedDate"] = document.published_date
            for metadata_key, result_key in (
                ("last_checked_at", "lastCheckedAt"),
                ("source_status", "sourceStatus"),
                ("coverage_notes", "coverageNotes"),
                ("image_transcription_status", "imageTranscriptionStatus"),
            ):
                value = document.metadata.get(metadata_key)
                if metadata_key == "coverage_notes":
                    # Maintainers may write one note as a string. The public
                    # field is always a list.
                    if (verified or document.video_details is not None) and isinstance(value, (str, list)):
                        results[-1][result_key] = _string_list(value)
                elif isinstance(value, str):
                    results[-1][result_key] = value
            if omitted_sections:
                results[-1]["omittedSections"] = list(omitted_sections)

        if snapshot.errors:
            status = "partial"
        elif not results:
            status = "no_results"
        else:
            status = "ok"
        response: dict[str, Any] = {
            "answerGuidance": _answer_guidance(
                results, overview=overview, releases=releases, mixed_support_evidence=mixed_support_evidence,
                driver_requested=category == "ServiceSupport" and any(
                    item.hit and "driver" in item.query.intents for item in evidence
                ),
            ),
            "status": status,
            "category": category,
            "query": query,
            "results": results,
            "truncated": truncated,
        }
        missing_fields = _apply_evidence_guidance(response, evidence, passages, spec_requests)
        if prepared.workload_memory:
            response["answerGuidance"] += (
                "工作负载所需的显存不是产品的显存容量版本，应单独说明已核验的设备显存。"
                "仅凭显存大小不能判断 AI 模型能否运行，也不能判断其性能。"
            )
        if needs_model:
            response["clarification"] = "请提供显卡的完整型号或产品编号（SKU），以便找到对应版本。"
            response["answerGuidance"] += "先确认未指定或仅排除某个版本的型号，不能推荐其他型号的驱动或参数。"
            if response.get("responseMode") == "source_unverified":
                response["safeAnswer"] += "\n\n" + response["clarification"]
        if not results:
            if needs_model:
                response["message"] = "缺少可确定的产品型号，请先确认完整型号，不要用其他型号替代。"
            elif needs_symptom:
                response["message"] = "此次追问只说明了驱动变更后的情况，定位排障文章还需要原先的具体症状。"
                response["clarification"] = "显卡具体出现了什么异常？"
            elif category == "ServiceSupport" and prepared.video_requested:
                response["message"] = "没有找到对应的视频资料，不要用通用手册或其他视频替代。"
            elif prepared.skus or prepared.gpus:
                response["message"] = "资料中没有找到与指定型号或产品编号匹配的内容。不要用其他型号替代。"
            else:
                response["message"] = "本分类没有找到匹配的瀚铠资料。"
        if status == "no_results" and not needs_model:
            recovery_hints = (
                ["请从前文补入原先的具体症状，再检索对应排障文章。前文也未说明症状时，先请用户说明。"]
                if needs_symptom else _recovery_hints(category, prepared)
            )
            if recovery_hints:
                response["recoveryHints"] = recovery_hints
        if not overview and not prepared.catalog_requested:
            intents = prepared.intents
            if category == "ServiceSupport" and prepared.support_scopes:
                intents = tuple(dict.fromkeys(intent for scope in prepared.support_scopes for intent in scope.intents))
            apply_customer_guidance(response, prepared.text, intents, releases=release_request)
            # One ambiguous variant does not prevent looking up a different
            # model that was explicitly named but absent from the catalogue.
            missing = missing_fields or any(item.hit is None and not _missing_model(category, item.query) for item in evidence)
            if (missing and not needs_symptom
                    and response.get("responseMode") not in {"source_unverified", "metadata_only"}):
                response["answerGuidance"] = WEB_FALLBACK + response["answerGuidance"]
                if "recoveryHints" in response:
                    response["recoveryHints"].insert(0, WEB_FALLBACK)
                if not results:
                    response["nextStep"] = WEB_FALLBACK + response.get("nextStep", "")
        if snapshot.errors:
            response["warnings"] = list(snapshot.errors[:10])
        return response

    def _safe_markdown_files(self) -> list[Path]:
        self._scan_diagnostics = []
        root = self._io_root
        files: list[Path] = []

        def record(error: OSError, path: Path) -> None:
            if isinstance(error, FileNotFoundError):
                return
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                relative = "."
            self._scan_diagnostics.append(_material_diagnostic(relative, error, stage="scan_document"))

        for category_directory in CATEGORY_DIRECTORIES.values():
            category_root = root / category_directory
            try:
                resolved_root = category_root.resolve(strict=True)
                resolved_root.relative_to(root)
                if not stat.S_ISDIR(resolved_root.stat().st_mode):
                    continue
            except ValueError:
                continue
            except OSError as exc:
                record(exc, category_root)
                continue
            # Path.rglob can silently suppress scan errors. os.walk exposes
            # failures through onerror and does not follow directory symlinks.
            def onerror(error: OSError) -> None:
                record(error, Path(error.filename) if error.filename else category_root)

            for directory, _, names in os.walk(resolved_root, onerror=onerror, followlinks=False):
                for name in names:
                    if not name.lower().endswith(".md"):
                        continue
                    path = Path(directory) / name
                    try:
                        resolved = path.resolve(strict=True)
                        resolved.relative_to(root)
                        if stat.S_ISREG(resolved.stat().st_mode):
                            files.append(resolved)
                    except ValueError:
                        continue
                    except OSError as exc:
                        record(exc, path)
        return sorted(set(files), key=lambda item: item.relative_to(root).as_posix())

    def _parse_document(self, path: Path) -> MaterialDocument:
        relative = path.relative_to(self._io_root).as_posix()
        parts = Path(relative).parts
        if not parts or parts[0] not in CATEGORY_DIRECTORIES:
            raise ValueError("document is outside a supported category directory")

        raw = path.read_text(encoding="utf-8-sig")
        metadata, body = _parse_front_matter(raw)
        title = str(metadata.get("title") or _first_heading(body) or path.stem).strip()
        source_url = str(metadata.get("source_url") or "").strip()
        content_source_url = str(metadata.get("content_source_url") or "").strip()
        if (
            metadata.get("page_type") == "product_review_entry"
            and metadata.get("source_status") == "body_verified"
            and not _is_unverified(metadata)
            and content_source_url.startswith("https://")
            and content_source_url != source_url
        ):
            related_urls = _string_list(metadata.get("related_urls"))
            metadata["related_urls"] = list(dict.fromkeys(filter(None, [source_url, *related_urls])))
            source_url = content_source_url
        video_details = None
        if _is_video_metadata(metadata):
            video_details = _video_page_details(metadata, body)
            body = ""
        model_fields, specification_fields = _extract_explicit_fields(body)
        normalised_title = _search_text(title)
        normalised_body = _search_text(body)
        searchable = f"{normalised_title}\n{normalised_body}"
        # A product leaf can mention another SKU while explaining a conflicting
        # attachment or comparing models. Only its explicit fields identify it.
        if metadata.get("applies_to") == "graphics_cards":
            # Examples and counterexamples do not constrain a general GPU guide.
            identity_text = ""
        else:
            identity_body = "\n".join(model_fields) if metadata.get("page_type") in {"product_detail", "driver_entry"} else body
            identity_text = _normalise(_URL.sub(" ", f"{title}\n{identity_body}"))
        skus, gpus = _identities(identity_text)
        capacity_text = " ".join([normalised_title, *_explicit_field_values(specification_fields, _CAPACITY_FIELD_LABELS)])
        color_text = " ".join(
            [normalised_title, *(value for value in specification_fields if _normalise(value).partition(" ")[0] in _COLOR_FIELD_LABELS)]
        )
        series = _explicit_field_values(specification_fields, frozenset({"所属系列"}))
        return MaterialDocument(
            title=title,
            source_url=source_url,
            category=parts[0],
            relative_path=relative,
            metadata=metadata,
            video_details=video_details,
            published_date=_news_date(metadata, body),
            body=body.strip(),
            model_fields=model_fields,
            specification_fields=specification_fields,
            searchable=searchable,
            normalised_title=normalised_title,
            normalised_body=normalised_body,
            normalised_models=tuple(_search_text(value) for value in model_fields),
            normalised_specifications=_search_text(" ".join(specification_fields)),
            skus=skus,
            gpus=gpus,
            capacities=frozenset(_CAPACITY.findall(_search_text(capacity_text))),
            colors=_colors(_search_text(color_text)),
            variants=_variants(" ".join([normalised_title, *series])),
        )


def _inherit_driver_attributes(documents: list[MaterialDocument]) -> list[MaterialDocument]:
    products: dict[str, list[MaterialDocument]] = {}
    for document in documents:
        if document.metadata.get("page_type") == "product_detail":
            for sku in document.skus:
                products.setdefault(sku, []).append(document)
    enriched: list[MaterialDocument] = []
    for document in documents:
        if document.metadata.get("page_type") == "driver_entry" and document.skus:
            matches = [products.get(sku, []) for sku in document.skus]
            if all(len(match) == 1 for match in matches):
                sources = {match[0].relative_path: match[0] for match in matches}
                # Every SKU on a shared driver card must identify the same leaf.
                if len(sources) == 1:
                    product = next(iter(sources.values()))
                    if _evidence_status(product.metadata) != "verified":
                        enriched.append(document)
                        continue
                    attributes = {
                        name: getattr(product, name)
                        for name in ("capacities", "colors", "gpus")
                        if not getattr(document, name) and getattr(product, name)
                    }
                    if document.variants < product.variants:
                        attributes["variants"] = product.variants
                    if attributes:
                        document = replace(document, **attributes, identity_source_urls=(product.source_url,))
        enriched.append(document)
    return enriched


def _finalise_content_views(documents: list[MaterialDocument]) -> list[MaterialDocument]:
    """Attach the returned content view to product leaves.

    A product page's driver block duplicates the driver cards. It is omitted only
    when every SKU on the page has its own driver card, so a product without a
    card (such as an eGPU dock) keeps the only copy of that record.
    """

    driver_skus = {
        sku for document in documents
        if document.metadata.get("page_type") == "driver_entry"
        for sku in document.skus
    }
    finalised: list[MaterialDocument] = []
    for document in documents:
        if document.metadata.get("page_type") == "product_detail":
            drop_driver = bool(document.skus) and document.skus <= driver_skus
            content_body, omitted = _product_content_view(document.body, drop_driver=drop_driver)
            if content_body != document.body:
                document = replace(document, content_body=content_body, omitted_sections=omitted)
        finalised.append(document)
    return finalised


def _product_content_view(body: str, *, drop_driver: bool) -> tuple[str, tuple[str, ...]]:
    dropped = _SCAFFOLDING_SECTIONS | ({_DRIVER_SECTION} if drop_driver else frozenset())
    kept: list[str] = []
    omitted: list[str] = []
    in_dropped = False
    keep_subsection = False
    for line in body.splitlines():
        heading = _MARKDOWN_HEADING.match(line)
        level = len(heading[1]) if heading else 0
        if heading and level <= 2:
            title = heading[2].strip()
            in_dropped = level == 2 and title in dropped
            keep_subsection = False
            if in_dropped:
                if title not in omitted:
                    omitted.append(title)
                continue
        elif heading and level == 3 and in_dropped:
            # Real caveats, such as a dimension axis order that differs between
            # the page and its attachment, survive inside a dropped record.
            keep_subsection = heading[2].strip() in _KEPT_SCAFFOLDING_SUBSECTIONS
        if in_dropped and not keep_subsection:
            continue
        if _IMAGE_HASH_LINE.match(line) or _IMAGE_LINK_LINE.match(line):
            continue
        # A knowledge sentence can cite its image hash inline. Keep the sentence.
        kept.append(_INLINE_IMAGE_HASH.sub("", line))
    view = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return view, tuple(omitted)


def _content_view(document: MaterialDocument, query: _Query) -> tuple[str, tuple[str, ...]]:
    """Return the body used for content and excerpts and its omitted sections."""
    if not document.content_body or any(term in query.text for term in _FULL_BODY_TERMS):
        return document.body, ()
    return document.content_body, document.omitted_sections


def _string_list(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [text for item in value if (text := str(item)).strip()]
    return []


def _is_unverified(metadata: dict[str, Any]) -> bool:
    """Whether a source cannot supply facts, per the maintenance status definitions.

    metadata_unchanged only means the body was not re-checked this round. It
    keeps an earlier, dated verification. Source-only media are handled separately.
    """
    if metadata.get("source_status") not in ("body_verified", "metadata_unchanged"):
        return True
    if metadata.get("transcription_status") == "source_only":
        return metadata.get("page_type") != "wallpaper" and not _is_video_metadata(metadata)
    if metadata["source_status"] == "metadata_unchanged":
        verified = str(metadata.get("verified_at", ""))
        try:
            if date.fromisoformat(verified).isoformat() != verified:
                return True
        except ValueError:
            return True
    return metadata.get("transcription_status") not in ("verified", "not_required")


def _news_date(metadata: dict[str, Any], body: str) -> str | None:
    if metadata.get("page_type") != "news_article" or _is_unverified(metadata):
        return None
    raw = metadata.get("published_date")
    if not raw and (match := _PUBLISHED_DATE_LINE.search(body)):
        raw = match[1]
    if raw:
        try:
            return date.fromisoformat(str(raw)).isoformat()
        except ValueError:
            pass
    return None


def _is_video_metadata(metadata: dict[str, Any]) -> bool:
    return (
        metadata.get("page_type") in _VIDEO_METADATA_PAGE_TYPES
        and metadata.get("transcription_status") == "source_only"
        and metadata.get("source_status") == "metadata_unchanged"
        and metadata.get("image_transcription_status") == "not_required"
    )


def _video_page_details(metadata: dict[str, Any], body: str) -> dict[str, str | int]:
    """Expose credited page metadata before withholding the untranscribed video body."""
    details: dict[str, str | int] = {}
    if date := metadata.get("published_date"):
        details["publishedDate"] = str(date)
    elif match := _PUBLISHED_DATE_LINE.search(body):
        details["publishedDate"] = match[1]
    publisher = metadata.get("publisher")
    if isinstance(publisher, str) and publisher.strip():
        details["publisher"] = publisher.strip()
    elif match := _PUBLISHER_LINE.search(body) or _PUBLISHER_BYLINE.search(body):
        details["publisher"] = match[1].strip()
    seconds = metadata.get("duration_seconds")
    if type(seconds) is int and seconds > 0:
        details["durationSeconds"] = seconds
    elif match := _PLAYER_DURATION.search(body):
        seconds = int(match[1] or 0) * 60 + int(match[2])
        if seconds > 0:
            details["durationSeconds"] = seconds
    return details


def _evidence_status(metadata: dict[str, Any]) -> str:
    if _is_video_metadata(metadata):
        return "metadata_only"
    return "unverified" if _is_unverified(metadata) else "verified"


def _explicit_field_values(fields: tuple[str, ...], labels: frozenset[str]) -> list[str]:
    values: list[str] = []
    for field in fields:
        normalised = _normalise(field)
        for label in labels:
            if normalised.startswith(label + " "):
                values.append(normalised[len(label) + 1:])
                break
    return values


def _parse_front_matter(raw: str) -> tuple[dict[str, Any], str]:
    if not raw.startswith("+++\n") and not raw.startswith("+++\r\n"):
        return {}, raw
    lines = raw.splitlines(keepends=True)
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "+++"), None)
    if end is None:
        raise _UnterminatedFrontMatterError("unterminated TOML front matter")
    front_matter = "".join(lines[1:end])
    metadata = tomllib.loads(front_matter)
    for key in (
        "title", "source_url", "content_source_url", "page_type", "publisher", "applies_to",
        "transcription_status", "source_status", "image_transcription_status",
    ):
        if key in metadata and not isinstance(metadata[key], str):
            raise ValueError(f"{key} must be a string")
    for key in ("collected_at", "verified_at", "last_checked_at", "published_date"):
        if key in metadata and not isinstance(metadata[key], (str, date)):
            raise ValueError(f"{key} must be a date or string")
    for key in ("coverage_notes", "related_urls"):
        value = metadata.get(key, [])
        if not (isinstance(value, str) or isinstance(value, list) and all(isinstance(item, str) for item in value)):
            raise ValueError(f"{key} must be a string or an array of strings")
    if "duration_seconds" in metadata and type(metadata["duration_seconds"]) is not int:
        raise ValueError("duration_seconds must be an integer")
    return metadata, "".join(lines[end + 1 :])


def _first_heading(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return ""


def _extract_explicit_fields(body: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract maintainable model and specification fields from Markdown leaves.

    Two-column tables and labelled list items represent a single page's explicit
    fields. Wider catalog tables are intentionally ignored so a catalog that
    repeats many products does not outrank the matching leaf document.
    """

    fields: list[tuple[str, str]] = []
    lines = body.splitlines()
    for index, line in enumerate(lines):
        table_cells = _two_column_table_cells(line)
        if table_cells is not None:
            label, value = table_cells
            normalised_label = _normalise(label)
            normalised_value = _normalise(value)
            if (
                not normalised_label
                or not normalised_value
                or _is_table_separator(label)
                or _is_table_separator(value)
                # A row followed by a separator row is a Markdown table header.
                or _is_table_header(lines, index)
                or (
                    normalised_label in _TABLE_HEADER_LABELS
                    and normalised_value in _TABLE_HEADER_VALUES
                )
            ):
                continue
            fields.append((label, value))
            continue

        labelled_item = _LABELLED_LIST_ITEM.match(line)
        if labelled_item:
            fields.append((labelled_item.group(1).strip(), labelled_item.group(2).strip()))

    model_fields: list[str] = []
    specification_fields: list[str] = []
    seen_models: set[str] = set()
    seen_specifications: set[str] = set()
    for label, value in fields:
        specification = f"{label} {value}".strip()
        normalised_specification = _normalise(specification)
        if normalised_specification and normalised_specification not in seen_specifications:
            seen_specifications.add(normalised_specification)
            specification_fields.append(specification)

        if _normalise(label) in _MODEL_FIELD_LABELS:
            normalised_value = _normalise(value)
            if normalised_value and normalised_value not in seen_models:
                seen_models.add(normalised_value)
                model_fields.append(value)

    return tuple(model_fields), tuple(specification_fields)


def _two_column_table_cells(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    cells = [cell.strip() for cell in stripped[1:-1].split("|")]
    if len(cells) != 2:
        return None
    return cells[0], cells[1]


def _is_table_separator(value: str) -> bool:
    return bool(re.fullmatch(r":?-{3,}:?", value.strip()))


def _is_table_header(lines: list[str], index: int) -> bool:
    following = next((line.strip() for line in lines[index + 1:] if line.strip()), "")
    if not following.startswith("|") or not following.endswith("|"):
        return False
    cells = following[1:-1].split("|")
    return all(_is_table_separator(cell) for cell in cells)


def _normalise(value: str) -> str:
    text = value.replace("™", " ").replace("®", " ")
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


def _search_text(value: str) -> str:
    text = _normalise(_URL.sub(" ", value))
    # Insert a boundary only for a complete GPU token followed by a board modifier.
    # The leading guard keeps hyphenated SKU components intact.
    text = _GPU_WITH_ATTACHED_MODIFIER.sub(r"\1 ", text)
    text = _VARIANT_WITH_CAPACITY.sub(r"\1 ", text)
    text = _ENGLISH_SERIES.sub(lambda match: _SERIES_NAMES[match[1].replace(" ", "")], text)
    text = _COMPACT_GPU.sub(
        lambda match: match[0] if re.search(r"(?:rx|rtx|gtx)[\s-]*$", text[:match.start()])
        else f"rx {match[1]} {match[2]}",
        text,
    )
    text = _GPU.sub(lambda match: " ".join(part for part in match.groups() if part), text)
    return _ALIAS_PATTERN.sub(lambda match: _ALIASES[match[0]], text)


def _identities(text: str) -> tuple[frozenset[str], frozenset[str]]:
    skus = frozenset(_SKU.findall(text))
    gpus = {":".join(part or "" for part in match.groups()) for match in _GPU.finditer(text)}
    gpus.update(
        f"rx:{match[1]}:{match[2]}" for match in _COMPACT_GPU.finditer(text)
        if not re.search(r"(?:rx|rtx|gtx)[\s-]*$", text[:match.start()])
    )
    gpus.update(f"pro:r{match[1]}" for match in _PRO_GPU.finditer(text))
    return skus, frozenset(gpus)


def _colors(text: str) -> frozenset[str]:
    return frozenset(_COLOR.findall(text))


def _variants(text: str) -> frozenset[str]:
    return frozenset((*_BOARD_SERIES.findall(text), *_BOARD_EDITION.findall(_SKU.sub(" ", text))))


def _requested_capacities(text: str) -> tuple[frozenset[str], bool]:
    capacities: set[str] = set()
    workload = False
    for match in _CAPACITY.finditer(text):
        before, after = text[max(0, match.start() - 16):match.start()], text[match.end():match.end() + 16]
        # A host RAM label can occur in the same comparison as the board VRAM.
        host_memory = bool(
            re.match(r"\s*(?:的)?(?:系统内存|主内存|内存|ram(?![a-z]))", after)
            or re.search(
                r"(?:(?<!显卡)内存|\bram)\s*(?:大小)?\s*(?:为|有|是)?\s*[:：]?\s*$",
                before,
            )
        )
        if host_memory:
            continue
        explicit_variant = bool(re.match(r"\s*(?:显存)?\s*(?:的)?\s*(?:版|版本|型号)", after))
        usage = bool(
            re.search(r"(?:占用|用量|消耗|需求|需要)[^，。；,;]{0,8}$", before)
            or re.match(r"\s*(?:的)?(?:显存)?(?:用量|占用|需求|消耗)", after)
        )
        if usage and not explicit_variant:
            workload = True
        else:
            capacities.add(match[1])
    return frozenset(capacities), workload


def _variant_comparison(text: str, gpu_end: int) -> tuple[str, ...]:
    """Carry common identifiers across a list such as LP 8GB、16GB 和 32GB."""
    parts = []
    prefix = ""
    start = 0
    for connector in _ALTERNATIVE.finditer(text, gpu_end):
        left = prefix + text[start:connector.start()]
        for field in (_CAPACITY, _COLOR, _BOARD_SERIES, _BOARD_EDITION):
            alternative = field.match(text, connector.end())
            if not alternative:
                continue
            first = field.search(left, gpu_end)
            # LP is a board edition, 星空 a series. They can still be the
            # two alternatives in the same question.
            if first is None and (
                connector[0].strip() not in {",", "、"}
                or re.search(r"对比|比较|区别|差别|哪[款个]", text)
            ):
                if field is _BOARD_EDITION:
                    first = _BOARD_SERIES.search(left, gpu_end)
                elif field is _BOARD_SERIES:
                    first = _BOARD_EDITION.search(left, gpu_end)
            if not first:
                continue
            if field is _CAPACITY and (
                first[1] not in _requested_capacities(left)[0]
                or alternative[1] not in _requested_capacities(text[connector.end():alternative.end() + 16])[0]
            ):
                continue
            parts.append(left)
            prefix = left[:first.start()]
            start = connector.end()
            break
    return (*parts, prefix + text[start:])


def _product_targets(text: str) -> tuple[_ProductTarget, ...]:
    mentions = sorted(
        (match.start(), match.end(), kind, match[0])
        for kind, pattern in (("sku", _SKU), ("gpu", _GPU), ("gpu", _PRO_GPU))
        for match in pattern.finditer(text)
    )
    starts = [0]
    previous_end = 0
    kinds: set[str] = set()
    for start, end, kind, _ in mentions:
        gap = text[previous_end:start]
        # Adjacent GPU and SKU tokens can describe one product. A second GPU,
        # SKU, or explicit comparison separator begins a separately bound group.
        boundary = _target_boundary(gap)
        field = _IDENTITY_FIELD_SUFFIX.search(gap) if kind not in kinds else None
        identity_supplement = field is not None and _identity_prefix(gap[:field.start()])
        if field is not None and not identity_supplement:
            labelled_boundary = _target_boundary(gap[:field.start()])
            if labelled_boundary is not None:
                boundary = labelled_boundary
        if kinds and not identity_supplement and (kind in kinds or boundary is not None):
            starts.append(previous_end + boundary if boundary is not None else start)
            kinds.clear()
        kinds.add(kind)
        previous_end = end
    targets: list[_ProductTarget] = []
    parts = []
    for start, end in zip(starts, [*starts[1:], len(text)], strict=True):
        group = text[start:end]
        gpu = _GPU.search(group) or _PRO_GPU.search(group)
        if gpu and not _SKU.search(group):
            parts.extend(_variant_comparison(group, gpu.end()))
        else:
            parts.append(group)
    for raw in parts:
        part = raw.strip(" ,，、。;；!?！？\r\n与和")
        skus, gpus = _identities(part)
        capacities, _ = _requested_capacities(part)
        colors = _colors(part)
        targets.append(_ProductTarget(part, frozenset(_query_tokens(part)), skus, gpus, capacities, colors, _variants(part)))
    return tuple(targets)


def _identity_prefix(text: str) -> bool:
    """Whether text before a model consists only of its identity modifiers."""
    remainder = _CAPACITY.sub("", text)
    remainder = _BOARD_EDITION.sub("", _BOARD_SERIES.sub("", remainder))
    for color in _colors(remainder):
        remainder = remainder.replace(color, "")
    remainder = _IDENTITY_MODIFIER_LABEL.sub("", remainder)
    # Field formatting belongs to the identity block. Comparison connectors
    # and question delimiters remain significant and must not be consumed.
    remainder = re.sub(r"的|款|版本|版|为|是|[\s,，、:：=]", "", remainder)
    return not remainder


def _target_boundary(gap: str) -> int | None:
    # Question boundaries take precedence over commas separating one product's
    # attributes. A comparison connector can precede several prefix attributes,
    # but must not move a preceding product's second support topic to the next.
    strong = list(re.finditer(r"[;；\n\r。!?！？]", gap))
    start = strong[-1].end() if strong else 0
    following_identity = re.sub(
        r"^\s*(?:另(?:外)?一个问题|问题[一二三四五六七八九十0-9]+)\s*[:：]?\s*",
        "", gap[start:],
    )
    if strong and _identity_prefix(following_identity):
        return start
    for connector in re.finditer(r"以及|[与和]|\bvs\.?\b", gap[start:]):
        end = start + connector.end()
        if _identity_prefix(gap[end:]):
            return end
        # In “Win7 A 驱动和 Win10 B 驱动” the second OS prefixes B.
        prefix = gap[end:]
        for label in driver_system_labels(prefix):
            prefix = prefix.replace(label, " ", 1)
        if _identity_prefix(_DRIVER_VERSION.sub("", prefix)):
            return end
    commas = list(re.finditer(r"[,，、]", gap[start:]))
    if commas:
        return start + commas[-1].end()
    return start if strong else None


def _expand_compared_gpus(text: str) -> str:
    """Carry the RX prefix through a whole comparison list or a named card series."""
    groups: list[list[re.Match[str]]] = []
    for match in _GPU_OR_NUMBER.finditer(text):
        if match[1] in {"rtx", "gtx"}:
            continue
        if not match[1] and (
            _MEASUREMENT_PREFIX.search(text[max(0, match.start() - 16):match.start()])
            or _MEASUREMENT_UNIT.match(text, match.end())
        ):
            continue
        gap = text[groups[-1][-1].end():match.start()] if groups else ""
        # Modifiers such as the 16G in “9070 16G和9070XT” belong to the
        # preceding model. Do not infer a card from a price or unrelated text.
        if not groups or not any(
            _identity_prefix(gap[:connector.start()]) and _identity_prefix(gap[connector.end():])
            for connector in _ALTERNATIVE.finditer(gap)
        ):
            groups.append([])
        groups[-1].append(match)

    expanded = []
    start = 0
    for group in groups:
        before = text[max(0, group[0].start() - 10):group[0].start()].rstrip()
        after = text[group[-1].end():group[-1].end() + 14].lstrip()
        if not (
            any(item[1] == "rx" for item in group)
            or _CARD_NOUN.match(after)
            or re.search(r"(?:瀚铠|显卡|超合金|合金|星空|探索|radeon)$", before)
            or len(group) > 1 and re.match(r"(?:的)?(?:对比|比较|区别|差别|哪个好)", after)
            or group[0][0] == text
        ):
            continue
        for item in group:
            if not item[1]:
                expanded.append(text[start:item.start()] + "rx ")
                start = item.start()
    return "".join(expanded) + text[start:]


def _prepare_query(query: str) -> _Query:
    if not isinstance(query, str):
        raise ValueError("query 必须是字符串")
    if len(query) > MAX_QUERY_CHARACTERS:
        raise ValueError(f"query 最多包含 {MAX_QUERY_CHARACTERS} 个字符（characters），请缩短后重试")
    # Preserve line breaks as clause boundaries before whitespace normalisation.
    text = _search_text(re.sub(r"[\r\n]+", "；", query))
    # Keep the operating system edition from matching or boosting a PRO card.
    text = _WINDOWS_PRO.sub(r"\1", text)
    text = _expand_compared_gpus(text)
    tokens = frozenset(_query_tokens(text))
    if len(tokens) > MAX_QUERY_TOKENS:
        raise ValueError(f"query 最多包含 {MAX_QUERY_TOKENS} 个不同检索词（tokens），请精简关键词后重试")
    segments = _query_segments(query)
    if len(segments) > MAX_QUERY_SEGMENTS:
        raise ValueError(_segment_budget_error())
    # Keep positions for “A 和 B Win10 驱动，A 和 B Win7 驱动”. The second A
    # acquires its own constraints only after the list boundaries are known.
    occurrences = _product_targets(text)
    targets = tuple(dict.fromkeys(occurrences))
    if len(targets) > MAX_QUERY_SEGMENTS:
        raise ValueError(_segment_budget_error())
    skus, gpus = _identities(text)
    capacities, workload = _requested_capacities(text)
    prepared = _Query(text, tokens, segments, skus, gpus, capacities, _colors(text), support_intents(text),
                      targets, _video_requested(text), _catalog_requested(text), workload)
    support_query = replace(prepared, targets=occurrences) if "驱动" in text else prepared
    return replace(prepared, support_scopes=_support_queries(support_query))


def _segment_budget_error() -> str:
    return (
        f"query 最多包含 {MAX_QUERY_SEGMENTS} 个不同的子问题或型号分组（segments），"
        "请拆分为多次检索"
    )


def _query_tokens(query: str) -> set[str]:
    tokens = set(_LATIN_TOKEN.findall(query))
    for run in _HAN_RUN.findall(query):
        if len(run) == 1:
            tokens.add(run)
        else:
            for size in (2, 3):
                if len(run) >= size:
                    tokens.update(run[index : index + size] for index in range(len(run) - size + 1))
    return {token for token in tokens if token}


def _query_segments(query: str) -> tuple[str, ...]:
    segments = tuple(dict.fromkeys(
        segment for value in re.split(r"[\n\r,，。！？!?；;]+", query)
        if (segment := _search_text(value))
    ))
    return segments if len(segments) > 1 else ()


def _is_catalog(document: MaterialDocument) -> bool:
    page_type = str(document.metadata.get("page_type", ""))
    if page_type in {"catalog", "product_series"} or page_type.endswith("_catalog"):
        return True
    # Older collections use index.md inside a specific material section.
    return Path(document.relative_path).name.casefold() == "index.md" and any(
        branch in document.relative_path for branch in ("GraphicsCards/", "DriverDownload/", "TechnicalSupport/", "ProductReviews/", "ProductVideos/")
    )


def _overview_hits(candidates: list[MaterialDocument]) -> list[SearchHit]:
    ordered = sorted(candidates, key=lambda item: (
        not (_is_catalog(item) and len(Path(item.relative_path).parts) == 2),
        not _is_catalog(item), item.relative_path, item.title,
    ))
    representatives: list[MaterialDocument] = []
    remainder: list[MaterialDocument] = []
    branches: set[str] = set()
    for document in ordered:
        parts = Path(document.relative_path).parts
        branch = "/".join(parts[:3] if parts[0] == "Products" and len(parts) > 3 else parts[:2])
        if branch not in branches:
            representatives.append(document)
            branches.add(branch)
        else:
            remainder.append(document)
    return [SearchHit(document, 0.0) for document in [*representatives, *remainder]]


def _video_requested(text: str) -> bool:
    return bool(re.search(
        r"视频(?:教程|讲解|教学|演示|内容|链接|说了什么)|(?:安装|卸载|教程|讲解|教学|演示)视频"
        r"|卸载.*[an]\s*卡篇",
        text,
    ))


def _tutorial_subject(text: str) -> str:
    if "卸载" in text:
        return "uninstall"
    if "安装" in text:
        if "驱动" in text:
            return "install_driver"
        if "显卡" in text:
            return "install_card"
    return ""


def _tutorial_vendor(text: str) -> str:
    if re.search(r"(?<![a-z0-9])(?:n\s*卡|nvidia(?![a-z0-9]))|英伟达", text):
        return "nvidia"
    if re.search(r"(?<![a-z0-9])(?:a\s*卡|amd(?![a-z0-9]))", text):
        return "amd"
    return ""


def _tutorial_scope(query: _Query) -> tuple[str, str]:
    subject = _tutorial_subject(query.text)
    vendor = _tutorial_vendor(query.text) if subject in {"install_driver", "uninstall"} else ""
    if query.video_requested or (
        "uninstall" in query.intents and subject == "uninstall" and vendor and "驱动" in query.text
    ):
        return subject, vendor
    return "", ""


def _catalog_requested(text: str) -> bool:
    return bool(re.search(
        r"(?:目录|(?:资料|文章|教程|视频|产品|驱动|支持)(?:的)?清单|有哪些.*(?:资料|文章|教程))[?？。.!！\s]*$",
        text,
    ))


def _catalog_subject(text: str) -> str:
    subject = re.sub(r"(?:目录|清单)[?？。.!！\s]*$", "", text)
    return re.sub(r"^有哪些", "", subject).strip()


def _independent_support_request(text: str) -> bool:
    marked = bool(re.search(
        r"(?:另外|另)一?[台个]|另外(?:请)?说明|另一个问题|独立的|问题[一二三四五六七八九十0-9]+\s*[：:]",
        text,
    ))
    return (marked or bool(_VIDEO_PAGE_QUERY.search(text))) and not _proposed_fault_cure(text)


def _proposed_fault_cure(text: str) -> bool:
    return bool(re.search(r"(?:重装|重新安装|安装|卸载).{0,12}(?:能|可以|是否|会).{0,8}(?:解决|修复|恢复)", text))


def _support_clause_groups(text: str) -> list[list[str]]:
    clauses = [clause.strip() for clause in re.split(r"[\n\r,，、。！？!?；;]+|以及|[和与]", text) if clause.strip()]
    boundaries = {0, len(clauses)}
    for index, clause in enumerate(clauses):
        if _independent_support_request(clause):
            boundaries.update((index, index + 1))
    positions = sorted(boundaries)
    return [clauses[start:end] for start, end in zip(positions, positions[1:])]


def _target_query(query: _Query, target: _ProductTarget) -> _Query:
    own_intents = support_intents(target.text)
    return replace(
        query, text=target.text, tokens=target.tokens, skus=target.skus, gpus=target.gpus,
        capacities=target.capacities, colors=target.colors, targets=(target,), segments=(),
        intents=own_intents or query.intents, support_scopes=(),
        video_requested=_video_requested(target.text) if own_intents else query.video_requested,
        catalog_requested=_catalog_requested(target.text) if own_intents else query.catalog_requested,
    )


def _support_bases(query: _Query) -> list[tuple[_Query, str]]:
    """Bind shared questions to each consecutive list of boards, including abbreviated variants."""
    if len(query.targets) == 1:
        return [(query, "")]
    bases = [_target_query(query, target) for target in query.targets]
    if "驱动" not in query.text:
        return [(base, "") for base in bases]

    # Use the expanded targets, not the original count of GPU mentions.
    # Questions or OS constraints between boards start an independent list.
    edges = []
    for base in bases:
        mentions = [m for pattern in (_GPU, _PRO_GPU, _SKU) for m in pattern.finditer(base.text)]
        prefix = base.text[:min(m.start() for m in mentions)] if mentions else ""
        suffix = base.text[max(m.end() for m in mentions):] if mentions else base.text
        edges.append((prefix, suffix))
    result = []
    start = 0
    for end in range(1, len(bases) + 1):
        if end < len(bases):
            between = edges[end - 1][1] + " " + edges[end][0]
            if not (driver_systems(between) or _DRIVER_VERSION.search(between) or support_intents(between)):
                continue
        # Both “Win7 下，A 和 B 能用 26.2.2 驱动吗” and the reverse order
        # have conditions on both sides. Preserve other topics for each board.
        common = edges[start][0] + " " + edges[end - 1][1]
        shared = end - start > 1 and (
            "驱动" in common
            or query.intents == ("driver",) and bool(driver_systems(common) or _DRIVER_VERSION.search(common))
        )
        for base in bases[start:end]:
            if shared:
                base = replace(base, text=common, intents=support_intents(common) or base.intents)
            result.append((base, common if shared else ""))
        start = end
    return result


def _split_driver_systems(scope: _Query, shared_conditions: str) -> tuple[_Query, ...]:
    """Keep one model's separately requested systems independently citable."""
    if scope.intents != ("driver",) or scope.video_requested or scope.catalog_requested:
        return (scope,)
    target = scope.targets[0]
    conditions = shared_conditions or target.text
    systems = driver_system_labels(conditions)
    versions = _DRIVER_VERSION.findall(conditions)
    if _NEGATED_VARIANT.search(target.text) or not (systems or versions):
        return (scope,)
    split = len(systems) > 1 and len(versions) in (0, 1, len(systems))
    if not split and not shared_conditions:
        return (scope,)
    # Preserve the original model identity for ranking. Only the label and
    # system/version used to check the matching download row vary here.
    identity = " ".join((
        *(gpu.replace(":", " ").strip() for gpu in sorted(target.gpus)),
        *sorted(target.variants), *(f"{size}g" for size in sorted(target.capacities)),
        *sorted(target.colors), *sorted(target.skus),
    ))
    if not split:
        # Preserve all constraints together when a pairing cannot be inferred.
        label = " ".join((identity, *systems, "驱动", *versions))
        return (replace(scope, targets=(replace(target, text=label),)),)
    parts = []
    for i, system in enumerate(systems):
        version = versions[i] if len(versions) > 1 else versions[0] if versions else ""
        label = f"{identity} {system} 驱动 {version}".strip()
        parts.append(replace(scope, targets=(replace(target, text=label),)))
    return tuple(parts)


def _support_queries(query: _Query) -> tuple[_Query, ...]:
    if not query.intents:
        return ()
    scopes: list[_Query] = []
    expanded: set[tuple] = set()
    seen: set[tuple] = set()
    for base, shared_conditions in _support_bases(query):
        if base.catalog_requested:
            candidates = [base]
        else:
            candidates = []
            has_fault = any(intent in FAULT_TERMS for intent in base.intents)
            for group in _support_clause_groups(base.text):
                group_fault = any(intent in FAULT_TERMS for clause in group for intent in support_intents(clause))
                for clause in group:
                    intents = support_intents(clause, fault_context=has_fault)
                    if group_fault or has_fault and _proposed_fault_cure(clause):
                        # An explicitly separate question keeps its own scope,
                        # while a proposed cure still requires fault evidence.
                        intents = tuple(intent for intent in intents if intent not in {"install", "uninstall"})
                    for intent in intents:
                        candidates.append(replace(
                            base, text=clause, tokens=frozenset(_query_tokens(clause)), intents=(intent,),
                            video_requested=_video_requested(clause), catalog_requested=_catalog_requested(clause),
                            support_scopes=(),
                        ))
            if not candidates:
                candidates = [replace(base, intents=(intent,), support_scopes=()) for intent in base.intents]
        for scope in candidates:
            key = (scope.skus, scope.gpus, scope.capacities, scope.colors, scope.targets[0].variants, scope.intents,
                   scope.video_requested, scope.catalog_requested, _tutorial_scope(scope))
            # Several clauses may describe the same list. Expand that list once,
            # then count distinct, fully bound board/system/version requests.
            driver = "driver" in scope.intents
            conditions = (shared_conditions or scope.targets[0].text) if driver else ""
            if (key, conditions) in expanded:
                continue
            expanded.add((key, conditions))
            for bound in _split_driver_systems(scope, shared_conditions):
                identity = key
                if driver:
                    target = bound.targets[0].text
                    identity += (tuple(driver_systems(target)), tuple(_DRIVER_VERSION.findall(target)))
                if identity in seen:
                    continue
                seen.add(identity)
                scopes.append(bound)
                if len(scopes) > MAX_QUERY_SEGMENTS:
                    raise ValueError(_segment_budget_error())
    return tuple(scopes)


def _release_request(query: _Query) -> bool:
    if query.catalog_requested or re.search(r"视频|宣传片|评测|驱动", query.text):
        return False
    return bool(
        _RELEASE_QUERY.search(query.text)
        or (query.gpus or query.skus) and re.search(r"发布|上市|首发", query.text)
    )


def _sort_hits(hits: list[SearchHit], *, releases: bool) -> None:
    hits.sort(key=lambda hit: (-hit.score, hit.document.title, hit.document.relative_path))
    if releases:
        hits.sort(key=lambda hit: hit.document.published_date or "", reverse=True)


def _missing_model(category: str, query: _Query) -> bool:
    if category == "ServiceSupport" and query.intents == ("driver",):
        if not (query.gpus or query.skus or query.catalog_requested):
            return True
    elif category != "Products" and not (category == "ServiceSupport" and not query.intents):
        return False
    return bool(_NEGATED_VARIANT.search(query.targets[0].text))


def _rank_hits(candidates: list[MaterialDocument], query: _Query, *, releases: bool) -> list[SearchHit]:
    if releases:
        # A general release request need not contain terms from each headline.
        target = query.targets[0]
        hits = [
            SearchHit(doc, _score(doc, query)) for doc in candidates
            if doc.metadata.get("page_type") == "news_article"
            and target.variants <= doc.variants and _matches_target(doc, target)
        ]
    else:
        hits = [SearchHit(document, score) for document in candidates if (score := _score(document, query)) > 0]
    _sort_hits(hits, releases=releases)
    return hits


def _candidate_skus(query: _Query, hits: list[SearchHit]) -> tuple[str, ...]:
    if query.skus or not (query.gpus or query.targets[0].variants):
        return ()
    skus = {
        sku.upper() for hit in hits
        if hit.document.metadata.get("page_type") in {"product_detail", "driver_entry"}
        and _evidence_status(hit.document.metadata) == "verified"
        for sku in hit.document.skus
    }
    return tuple(sorted(skus)) if len(skus) > 1 else ()


def _prioritise_power_differences(hits: list[SearchHit]) -> list[SearchHit]:
    """Expose distinct power and connector requirements before repeated variants."""
    seen = set()
    representatives = []
    remainder = []
    for hit in hits:
        fields = tuple(_explicit_field_values(hit.document.specification_fields, frozenset({"建议电源", "供电接口"})))
        if fields and fields not in seen and _evidence_status(hit.document.metadata) == "verified":
            seen.add(fields)
            representatives.append(hit)
        else:
            remainder.append(hit)
    return representatives + remainder


def _select_hits(
    hits: list[SearchHit], coverage: list[SearchHit], query: _Query, limit: int,
) -> list[SearchHit]:
    if not query.text:
        return hits[:limit]
    selected: list[SearchHit] = []
    seen_paths: set[str] = set()
    for hit in [*coverage, *hits]:
        if hit.document.relative_path in seen_paths:
            continue
        selected.append(hit)
        seen_paths.add(hit.document.relative_path)
        if len(selected) == limit:
            break
    return selected


def _matches_target(document: MaterialDocument, target: _ProductTarget) -> bool:
    if (target.skus and target.gpus or target.variants and (target.skus or target.gpus)) and _is_catalog(document):
        # A catalog lists independent identities. Their presence together does
        # not prove that a requested SKU belongs to the requested GPU family.
        return False
    if target.skus and not target.skus.intersection(document.skus):
        return False
    if target.gpus and not target.gpus.intersection(document.gpus):
        return False
    if document.category == "Products" or document.metadata.get("page_type") == "driver_entry":
        if not target.variants <= document.variants:
            return False
    if target.skus or target.gpus or document.category == "Products" or document.metadata.get("page_type") == "driver_entry":
        if target.capacities and not target.capacities.intersection(document.capacities):
            return False
        if target.colors and not target.colors.intersection(document.colors):
            return False
    return True


def _intent_matches(document: MaterialDocument, intent: str, *, catalog_requested: bool = False) -> bool:
    title = document.normalised_title
    page_type = document.metadata.get("page_type")
    # Older collections can omit the semantic page type.
    path = document.relative_path
    is_manual = page_type == "user_manual" or "UserManual/" in path
    if intent in FAULT_TERMS:
        return any(term in title for term in FAULT_TERMS[intent]) or (
            catalog_requested and _is_catalog(document) and (page_type == "technical_support_catalog" or "TechnicalSupport/" in path)
            and any(term in document.normalised_body for term in FAULT_TERMS[intent])
        )
    if intent == "warranty":
        return page_type == "warranty_policy" or "WarrantyPolicy/" in path or "质保" in title or "三包" in title
    if intent == "manual":
        return is_manual or "使用说明" in title
    if intent == "bracket_install":
        return "支架" in title and "安装" in title
    if intent == "uninstall":
        return "卸载" in title or is_manual
    if intent == "install":
        return "安装" in title or is_manual or "使用说明" in title
    return page_type in {"driver_entry", "driver_catalog"} or "DriverDownload/" in path or "驱动" in title and "下载" in title


def _score(document: MaterialDocument, query: _Query | str) -> float:
    prepared = _prepare_query(query) if isinstance(query, str) else query
    query = prepared.text
    title = document.normalised_title
    body = document.normalised_body
    models = document.normalised_models
    specifications = document.normalised_specifications
    intents = prepared.intents if document.category == "ServiceSupport" else ()
    if document.category == "ServiceSupport" and (
        document.metadata.get("applies_to") == "graphics_cards" or document.metadata.get("page_type") == "warranty_policy"
    ) and any(DOCK.search(target.text) for target in prepared.targets):
        return 0.0
    if prepared.catalog_requested and not _is_catalog(document):
        return 0.0
    if document.category == "SocialMedia" and not prepared.catalog_requested and _VIDEO_PAGE_QUERY.search(query):
        if document.video_details is None and document.metadata.get("page_type") != "product_video_entry":
            return 0.0
    catalog_subject = _catalog_subject(query) if prepared.catalog_requested else ""
    catalog_title_match = bool(
        catalog_subject and len(catalog_subject) >= 2
        and (catalog_subject in title or title in catalog_subject)
    )
    if document.category == "ServiceSupport" and not prepared.catalog_requested:
        if prepared.video_requested and "视频" not in title and not _is_video_metadata(document.metadata):
            return 0.0
        subject, vendor = _tutorial_scope(prepared)
        if subject and _tutorial_subject(title) != subject:
            return 0.0
        if vendor and _tutorial_vendor(title) != vendor:
            return 0.0
    matching_intents = tuple(intent for intent in intents if _intent_matches(document, intent, catalog_requested=prepared.catalog_requested))
    if intents and not matching_intents:
        return 0.0
    # General manuals/policies/troubleshooting articles apply across models.
    # Product-specific sources still have to match the requested identity.
    generic_support = bool(matching_intents) and "driver" not in matching_intents and not document.skus and not document.gpus
    matched_targets = [target for target in prepared.targets if _matches_target(document, target)]
    if not matched_targets and not generic_support:
        return 0.0
    identity_match = any(target.skus or target.gpus for target in matched_targets)
    score = 0.0
    if catalog_title_match:
        score += 900.0 if catalog_subject == title else 600.0
    if query == title:
        score += 900.0
    elif len(title) >= 6 and title in query:
        score += 700.0
    elif query in title:
        score += 60.0
    if query in document.searchable:
        score += 35.0
    if query in body:
        score += 20.0
    for model in models:
        if query == model:
            score += 220.0
        elif len(model) >= 3 and model in query:
            score += 140.0
        elif len(query) >= 3 and query in model:
            score += 100.0
    if query in specifications:
        score += 35.0

    if identity_match:
        score += 180.0 if prepared.skus else 90.0
    if matching_intents:
        score += 300.0 * len(matching_intents)
        if not _is_catalog(document) and document.metadata.get("transcription_status") in {"verified", "not_required"}:
            score += 90.0
        is_manual = document.metadata.get("page_type") == "user_manual" or "UserManual/" in document.relative_path
        if is_manual and any(intent in matching_intents for intent in ("install", "uninstall", "manual")):
            score += 120.0
    if _is_catalog(document) and not prepared.catalog_requested:
        score -= 70.0
    tokens = prepared.tokens
    if not tokens:
        return score
    matched = 0
    for token in tokens:
        title_count = title.count(token)
        body_count = body.count(token)
        model_count = sum(model.count(token) for model in models)
        specification_count = specifications.count(token)
        if title_count or body_count:
            matched += 1
            score += min(title_count, 3) * 8.0
            score += min(model_count, 2) * 24.0
            score += min(specification_count, 3) * 5.5
            score += min(body_count, 8) * 1.5
    coverage = matched / len(tokens)
    if len(tokens) <= 12:
        minimum_coverage = 0.35
        minimum_matches = 1
    else:
        minimum_coverage = max(0.10, 3 / len(tokens))
        minimum_matches = 3
    if not (identity_match or matching_intents or catalog_title_match) and (matched < minimum_matches or coverage < minimum_coverage):
        return 0.0
    score += 25.0 * coverage
    return score + math.log1p(len(body)) * 0.01


def _truncate(value: str, limit: int) -> tuple[str, bool]:
    if len(value) <= limit:
        return value, False
    if limit <= 1:
        return "…"[:limit], True
    return value[: limit - 1].rstrip() + "…", True


def _requested_specs(text: str) -> tuple[frozenset[str], ...]:
    text = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", text)
    for identity in (_SKU, _GPU, _PRO_GPU, _CAPACITY, _BOARD_EDITION, _BOARD_SERIES, _COLOR):
        text = identity.sub(" ", text)
    requests = []
    for pattern, labels in _SPECIFICATION_REQUESTS:
        text, matches = pattern.subn(" ", text)
        if matches:
            requests.append(labels)
    # Unqualified terms need all relevant rows, not an arbitrary single match.
    if "频率" in text:
        requests.extend(frozenset({key}) for key in ("基础频率", "游戏频率", "加速频率", "核心频率", "显存频率"))
        text = text.replace("频率", " ")
    if "接口" in text:
        requests.extend((frozenset({"供电接口", "上行接口"}), frozenset({"输出接口", "拓展接口"})))
        text = text.replace("接口", " ")
    # A truncated page with only a matching model cannot establish an unknown
    # specification. An empty set means no known field can satisfy this part.
    if re.search(r"\w", _COMPARISON_WORDS.sub(" ", text)):
        requests.append(frozenset())
    return tuple(requests)


def _specification_passage(body: str, requests: tuple[frozenset[str], ...], limit: int) -> str:
    """Use complete identity and specification lines, never a series marketing paragraph."""
    priority = frozenset({"title", "产品编号"}).union(*requests)
    labels = priority.union({"所属系列"}, _COLOR_FIELD_LABELS, _CAPACITY_FIELD_LABELS)
    rows: dict[str, str] = {}
    for line in body.splitlines():
        if line.startswith("# "):
            key = "title"
        elif cells := _two_column_table_cells(line):
            key = _normalise(cells[0])
        elif pair := _LABELLED_LIST_ITEM.match(line):
            key = _normalise(pair[1])
        else:
            continue
        if key in labels:
            rows.setdefault(key, line)
    selected: list[str] = []
    for key in sorted(rows, key=lambda key: key not in priority):
        line = rows[key]
        cost = len(line) + (3 if selected else 0)
        if cost + 2 <= limit:
            selected.append(line)
            limit -= cost
    return "\n…\n".join(selected) + "\n…"


def _relevant_content(body: str, query: _Query, limit: int) -> tuple[str, bool]:
    """Return a contiguous passage so truncation retains the answering section."""
    if len(body) <= limit or not query.text or limit < 8:
        return _truncate(body, limit)
    identity_tokens = _query_tokens(" ".join((*query.skus, *query.gpus)).replace(":", " "))
    focus = set(query.tokens - identity_tokens)
    for words, target in (
        (("长度", "长宽高", "尺寸"), "尺寸"),
        (("供电", "电源", "功率"), "电源"),
        (("接口", "输出"), "接口"),
    ):
        if any(word in query.text for word in words):
            focus.add(target)
    lines = body.splitlines(keepends=True)
    offset = 0
    best_score = 0.0
    best_offset = 0
    heading_offset = 0
    best_heading = 0
    for line in lines:
        text = _search_text(line)
        if line.startswith("#"):
            heading_offset = offset
        score = sum(min(text.count(token), 2) for token in focus)
        # A field row with a value is more useful than a section heading alone.
        if line.lstrip().startswith("|") and score:
            score += 0.5
        if score > best_score:
            best_score, best_offset, best_heading = score, offset, heading_offset
        offset += len(line)
    start = max(0, best_offset - min(120, limit // 4))
    if best_offset - best_heading < limit // 3:
        start = best_heading
    if start == 0:
        return _truncate(body, limit)
    # Retain complete context from a line boundary when it fits the passage.
    previous_newline = body.rfind("\n", 0, start)
    if previous_newline >= 0 and start - previous_newline < limit // 4:
        start = previous_newline + 1
    allowance = limit - 2
    passage = body[start : start + allowance].rstrip()
    return "…" + passage + ("…" if start + allowance < len(body) else ""), True


def _excerpt(body: str, query: str, prepared: _Query, limit: int = 360) -> str:
    compact = " ".join(body.split())
    if not compact:
        return ""
    folded = compact.casefold()
    # Prefer the caller's own wording, then the normalised query, then its
    # longest matching token, and only then the start of the content view.
    # Identity tokens come last because a product leaf repeats its own SKU.
    position = -1
    for phrase in (" ".join(query.split()).casefold(), prepared.text):
        if phrase:
            position = folded.find(phrase)
            if position >= 0:
                break
    if position < 0:
        identity_tokens = _query_tokens(" ".join((*prepared.skus, *prepared.gpus)).replace(":", " "))
        tokens = sorted(prepared.tokens, key=lambda token: (token in identity_tokens, -len(token), token))
        position = next((index for token in tokens if (index := folded.find(token)) >= 0), 0)
    start = max(0, position - 80)
    excerpt = compact[start : start + limit]
    if start:
        excerpt = "…" + excerpt
    if start + limit < len(compact):
        excerpt += "…"
    return excerpt


def _answer_guidance(
    results: list[dict[str, Any]], *, overview: bool, releases: bool, mixed_support_evidence: bool, driver_requested: bool,
) -> str:
    guidance: list[str] = []
    if overview:
        guidance.append(
            "这是分类概览，结果按目录顺序排列，不代表与具体问题的相关度。"
            "需要具体事实时请用具体中文关键词和型号再次检索。"
        )
    elif results and releases:
        guidance.append("产品新闻按发布日期从新到旧排列，未知日期置后。")
    elif results and mixed_support_evidence:
        guidance.append("多主题支持查询优先返回已核验的必要主题，结果顺序不代表整体相关度。")
    elif results:
        guidance.append("results[0] 是与 query 最相关的结果。")
    guidance.extend((
        "有可用的已核验正文时，先简短回答用户的问题。非排障类问题可以再展开细节。",
        "排障每轮只问一个关键问题或给一个有依据且可逆的步骤，结合前文避开已试操作。仅在影响建议时提及资料的覆盖范围。",
        "只使用返回且已核验的正文，不补充产品、品牌、安装或故障处理方面的说法。",
        "回答末尾用可点击链接列出实际使用的每条结果的精确 sourceUrl。",
    ))
    if driver_requested:
        guidance.append(
            "回答驱动类结果时，明确写出页面记录的确切驱动版本和该结果的 collectedAt 日期，"
            "说明这是带日期的快照，并另行引导用户到 relatedUrls 中的 AMD 官方驱动页面确认当前版本。"
        )
    if any(result["pageType"] == "technical_support_article" and not _result_unverified(result)
           and result.get("bodyStatus") != "metadata_only" for result in results):
        guidance.append(
            "排障或追问原因时，把操作后的变化作为排查线索。仅在正文给出明确诊断判据、且用户报告满足该判据时才确认原因。"
            "若正文只建议尝试某项操作，症状随后消失只提示该因素可能有关。"
        )
    if any(result.get("identitySourceUrls") for result in results):
        guidance.append(
            "identitySourceUrls 指向通过唯一完整 SKU 匹配补充显存容量、颜色或 GPU 属性的产品页，"
            "它们不能证明驱动程序包本身。"
        )
    if any(_result_unverified(result) for result in results):
        guidance.append(
            "未核验的来源只作原文参考。仅对用户所问且缺少已核验正文的主题说明限制，"
            "引用其精确 sourceUrl 和相关 relatedUrls，"
            "不推断文章中的具体步骤。"
        )
    if any(result.get("bodyStatus") == "metadata_only" for result in results):
        guidance.append(
            "bodyStatus=metadata_only 的视频可直接提供标题、发布日期、发布账号和精确 sourceUrl，"
            "播放器时长以返回的 durationSeconds 为准，单位为秒。仅引用实际返回的字段，不推断步骤、评测数据或视频内容。"
            "发布平台和账号以来源页标注为准。公众号文章里的内嵌播放器不能证明视频另发于微信视频号或其他平台。"
            "若用户询问该视频的内容，先给视频来源，再说明只收录元数据，不用通用资料或其他视频替代。"
        )
    if any(result["pageType"] == "product_video_entry" and result.get("sourceStatus") == "body_verified" for result in results):
        guidance.append(
            "视频页的正文可包括随文活动、图片说明和播放器标注。询问活动时间、奖品等时，直接按随文回答。"
            "若询问片中游戏帧率、画面或解说，而该页文字没有给出所问内容，先给该视频的 sourceUrl，再简要说明。"
            "不要以活动信息代答，也不要把另一篇评测、其他视频或型号规格中的数据归给这段视频。"
        )
    if any(
        result.get("bodyStatus") != "metadata_only"
        and result.get("sourceStatus") != "body_verified"
        for result in results
    ):
        guidance.append(
            "注意区分 lastCheckedAt 与 verifiedAt。元数据检查或访问失败不代表当前来源正文已核验，"
            "说明已知内容时遵循 sourceStatus 和 coverageNotes。"
        )
    omitted = {section for result in results for section in result.get("omittedSections", ())}
    if omitted:
        guidance.append(
            "产品页 content 省略了核验记录类章节（见 omittedSections）。"
            + ("驱动版本请用 get_service_support_info 查询。" if _DRIVER_SECTION in omitted else "")
            + "参数附件的核验细节可在 query 中加入“附件”或“核验”再次检索，原始页面见 sourceUrl。"
        )
    return "".join(guidance)


def _result_unverified(result: dict[str, Any]) -> bool:
    return _is_unverified({
        "transcription_status": result.get("transcriptionStatus"),
        "source_status": result.get("sourceStatus"),
        "verified_at": result.get("verifiedAt"),
        "image_transcription_status": result.get("imageTranscriptionStatus"),
        "page_type": result.get("pageType"),
    })


def _recovery_hints(category: str, prepared: _Query) -> list[str]:
    """Suggest how a model can recover from an empty result set."""
    hints = [
        "换用中文关键词重新检索。涉及型号时使用官网标准写法（例如 RX 9070 XT）或完整产品编号。",
    ]
    if prepared.text:
        hints.append("传空 query 可返回本分类目录，用于核对型号写法和资料范围。")
    for target_category, terms in _ROUTING_TERMS:
        if target_category == category:
            continue
        # Price words get their own hint below, which also names the sales tool.
        matched = list(dict.fromkeys(
            canonical for term in terms
            if term not in _PRICE_TERMS and (canonical := _search_text(term)) in prepared.text
        ))
        if matched:
            hints.append(
                f"query 中的“{'、'.join(matched)}”属于 {_CATEGORY_TOOLS[target_category]} 的范围，请改用该工具检索。"
            )
    if any(term in prepared.text for term in _PRICE_TERMS):
        hints.append(
            "资料不含实时价格、库存和促销信息，只能提供购买渠道和店铺链接。"
            if category == "SalesNetwork"
            else "资料不含实时价格、库存和促销信息。需要购买渠道时可改用 get_sales_network_info。"
        )
    if prepared.skus or prepared.gpus:
        hints.append("确认型号写法无误后仍无结果时，如实说明资料中没有该型号，不要用相近型号替代。")
    else:
        hints.append("调整后仍无结果时，如实说明资料中没有相关内容。")
    return hints


def _source_reference(source: dict[str, Any]) -> str:
    title = str(source.get("title") or "未命名资料")
    details = []
    if date := source.get("publishedDate"):
        details.append(f"发布日期：{date}")
    if publisher := source.get("publisher"):
        details.append(f"发布账号：{publisher}")
    if seconds := source.get("durationSeconds"):
        details.append(f"播放器时长约 {seconds} 秒")
    attribution = f"（{'，'.join(details)}）" if details else ""
    source_urls: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    source_url = str(source.get("sourceUrl") or "").strip()
    if source_url:
        seen_urls.add(source_url)
        source_urls.append(("原始页面", source_url))

    related_urls = source.get("relatedUrls", [])
    if isinstance(related_urls, list):
        for value in related_urls:
            related_url = str(value).strip()
            if related_url and related_url not in seen_urls:
                seen_urls.add(related_url)
                source_urls.append(("相关页面", related_url))

    if not source_urls:
        return f"相关资料：《{title}》{attribution}（暂无可用来源链接）。"
    links = "、".join(f"[{label}]({url})" for label, url in source_urls)
    return f"可先参考《{title}》{attribution}：{links}。"


def _has_specs(fields: tuple[str, ...], requests: tuple[frozenset[str], ...], *,
               document: MaterialDocument, content: str) -> bool:
    # The catalogue often states the finish only in the product heading.
    # Never infer it from a SKU suffix, a related product or an omitted heading.
    return all(
        (labels == _COLOR_FIELD_LABELS and len(_colors(_first_heading(content))) == 1)
        or (labels == _FAN_SIZE_FIELDS and document.metadata.get("image_transcription_status") == "verified"
            and len(set(_FAN_DIAMETER.findall(content))) == 1)
        or any(value not in {"官网该字段留空", "未知", "暂无", "-"} for value in _explicit_field_values(fields, labels))
        for labels in requests
    )


_DRIVER_VERSION = re.compile(r"(?<![\d.])\d{2}\.\d{1,2}\.\d{1,2}(?![\d.])")


def _driver_record_available(body: str, target: str) -> bool:
    """Match system and driver version in the same complete download row."""
    systems = driver_systems(target)
    versions = _DRIVER_VERSION.findall(target)
    if not systems and not versions:
        return True
    records = []
    for line in body.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = line[1:-1].split("|")
        if len(cells) != 5 or cells[2].strip() in {"", "-", "官网该字段留空", "未知", "暂无"}:
            continue
        for system in driver_systems(_normalise(cells[0])):
            records.append((system, set(_DRIVER_VERSION.findall(cells[2]))))
    # An unspecified Windows release can match any Windows row, but never
    # a different operating system.
    for index, (release, bits, platform) in enumerate(systems or [("", "", "")]):
        available = [
            row_versions for (row_release, row_bits, row_platform), row_versions in records
            if (not systems or row_platform == platform)
            and (not release or release == row_release) and (not bits or bits == row_bits)
        ]
        # Pair one version per system in order. A single shared version must
        # instead be present for every requested system.
        requested = {versions[index]} if versions and len(versions) == len(systems) else set(versions)
        if not available or not requested.issubset(set().union(*available)):
            return False
    return True


def _passage_supports(
    query: _Query, document: MaterialDocument, passage: str, spec_requests: tuple[frozenset[str], ...],
) -> bool:
    """Only count a shared source for the identities and topics actually shown."""
    text = _search_text(passage)
    skus, gpus = _identities(text)
    if query.skus & document.skus and not query.skus & skus:
        return False
    if query.gpus & document.gpus and not query.gpus & gpus:
        return False
    if document.metadata.get("page_type") in {"product_detail", "driver_entry"}:
        _, fields = _extract_explicit_fields(passage)
        title = _search_text(_first_heading(passage))
        capacities = " ".join([title, *_explicit_field_values(fields, _CAPACITY_FIELD_LABELS)])
        colors = " ".join([title, *_explicit_field_values(fields, _COLOR_FIELD_LABELS)])
        series = " ".join([title, *_explicit_field_values(fields, frozenset({"所属系列"}))])
        if not query.capacities.issubset(_CAPACITY.findall(capacities)) or not query.colors <= _colors(colors):
            return False
        if not query.targets[0].variants <= _variants(series):
            return False
        if not _has_specs(fields, spec_requests, document=document, content=passage):
            return False
    if document.category == "ServiceSupport":
        for intent in query.intents:
            terms = FAULT_TERMS.get(intent) or {
                "warranty": WARRANTY_TERMS, "manual": ("使用说明",), "driver": ("驱动", "adrenalin"),
                "install": ("安装",), "uninstall": ("卸载",), "bracket_install": ("支架",),
            }.get(intent, ())
            if terms and not any(term in text for term in terms):
                return False
    return bool(text.strip(".… #"))


def _apply_evidence_guidance(
    response: dict[str, Any], required: list[_Evidence], passages: dict[str, str],
    spec_requests: tuple[frozenset[str], ...],
) -> bool:
    """Return whether a verified source itself lacks an explicitly requested fact."""
    # A single missing topic is already described by status=no_results. Several
    # requested topics keep one no_results scope each so none is silently lost.
    if not required or not response["results"] and len(required) < 2:
        return False
    returned = {result["relativePath"] for result in response["results"]}
    has_driver_system = any(
        "driver" in item.query.intents and driver_systems(item.query.targets[0].text) for item in required
    )
    missing_fields = False
    scopes: list[dict[str, Any]] = []
    source_references: dict[str, dict[str, Any]] = {}
    candidates: set[str] = set()
    for item in required:
        query, hit = item.query, item.hit
        scope: dict[str, Any] = {
            "topic": ",".join(query.intents) or "requested_source",
            "query": _truncate(query.targets[0].text if query.gpus or query.skus else query.text, 256)[0],
            "status": "no_results", "returned": False,
        }
        if item.candidate_skus:
            scope["candidateSkus"] = list(item.candidate_skus)
            candidates.update(item.candidate_skus)
        if hit is not None:
            document = hit.document
            status = _evidence_status(document.metadata)
            scope.update(
                status=status, title=document.title, sourceUrl=document.source_url,
                relatedUrls=_string_list(document.metadata.get("related_urls")),
                relativePath=document.relative_path, returned=document.relative_path in returned,
            )
            if status == "verified":
                target = query.targets[0].text
                requests = spec_requests
                page_type = document.metadata.get("page_type")
                passage = passages.get(document.relative_path)
                absent = False
                if page_type == "product_detail" and spec_requests:
                    # A shared suffix covers both cards unless each names
                    # its own field. Unknown words constrain excerpts only.
                    if len(required) > 1:
                        requests = _requested_specs(target) or spec_requests
                    if any(requests):
                        fields = document.specification_fields
                        if document.content_body:
                            fields = _extract_explicit_fields(document.content_body)[1]
                        absent = not _has_specs(
                            fields, tuple(labels for labels in requests if labels),
                            document=document, content=document.content_body or document.body,
                        )
                elif page_type == "driver_entry":
                    # Conditions are already bound to the individual board.
                    # Unknown user input cannot be supplied by another board or by the web.
                    if has_driver_system and not driver_systems(target):
                        scope["returned"] = False
                        if "clarification" not in response:
                            board = document.title.removesuffix("驱动").strip()
                            response["clarification"] = f"请确认 {board} 的操作系统及版本。"
                            response["answerGuidance"] += "系统未说明的型号请先追问，不借用其他型号的系统或推荐下载包。"
                    else:
                        absent = not _driver_record_available(document.body, target)
                        if passage is not None and not _driver_record_available(passage, target):
                            scope["returned"] = False
                if absent:
                    scope["returned"] = False
                    missing_fields = True
                elif scope["returned"] and passage is not None:
                    scope["returned"] = _passage_supports(query, document, passage, requests)
            if document.video_details is not None:
                scope.update(document.video_details)
            if status != "verified":
                source_references[document.relative_path] = scope
        scopes.append(scope)
    if candidates:
        response["candidateSkus"] = sorted(candidates)
    statuses = {scope["status"] for scope in scopes}
    if statuses == {"verified"} and all(scope["returned"] for scope in scopes):
        if len(scopes) > 1:
            response["evidenceScopes"] = scopes
        return False
    response["evidenceScopes"] = scopes
    if not response["results"]:
        return False
    if "verified" in statuses:
        response["responseMode"] = "partial_evidence"
        response["answerGuidance"] += (
            "只依据 evidenceScopes 中 status=verified 且 returned=true 的主题正文作答。"
            "若问视频时长或发布信息，可直接引用对应主题中实际返回的元数据和来源。"
            "先简答这些主题。因截断未返回的主题可单独检索后补充。缺少所问规格或系统版本时，不得用其他字段或系统代替。"
            "再对没有可用正文的主题逐一说明限制，并引用其可用来源。"
            "不要用通用使用说明、其他主题或其他视频替代缺失的故障处理或教程正文。"
        )
    elif "unverified" in statuses:
        response["responseMode"] = "source_unverified"
        response["safeAnswer"] = "\n\n".join([
            *(_source_reference(source) for source in source_references.values()),
            "部分来源仅收录视频元数据，其余来源的正文尚未核验，不能据此引用具体事实、参数或处理步骤。"
            if "metadata_only" in statuses
            else "这些资料的正文尚未核验，暂不能引用其中的具体事实、参数或处理步骤。",
        ])
        response["answerGuidance"] += "只原样输出 safeAnswer，不使用其他结果或常识补充。"
    elif "metadata_only" in statuses:
        response["responseMode"] = "metadata_only"
        response["answerGuidance"] += (
            "只提供相关视频元数据。若用户询问步骤、评测数据或视频讲解，先给来源，再说明不收录视频内容。"
            "不使用其他结果、通用手册或常识补充所问视频的内容。"
        )
    return missing_fields

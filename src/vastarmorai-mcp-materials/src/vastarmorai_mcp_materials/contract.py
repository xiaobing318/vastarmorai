"""Structured output contract shared by every vastarmorai MCP search tool."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeResult(BaseModel):
    """录入资料仅返回可以公开回答的内容。"""

    model_config = ConfigDict(extra="forbid")
    content: str = Field(description="当前可用事实和限定条件。只能根据实际返回的内容作答。")


class KnowledgeResponse(BaseModel):
    """后台录入资料，不提供文件定位信息。"""

    model_config = ConfigDict(extra="forbid")
    category: Literal["Knowledge"]
    source: Literal["后台录入资料"]
    status: Literal["ok", "no_results"]
    materialsVersion: int
    materialsEpoch: int
    results: list[KnowledgeResult]
    truncated: bool
    answerGuidance: str


# Official tools retain their extensible result schema and public links.


class EvidenceScope(BaseModel):
    """多主题或指定来源查询中单个主题的证据状态。"""

    model_config = ConfigDict(extra="allow")

    topic: str = Field(description="主题标识，例如 driver、warranty、drop_driver。")
    query: str
    status: Literal["verified", "unverified", "metadata_only", "no_results"] = Field(
        description="verified 表示正文已核验，unverified 表示正文未核验，metadata_only 表示只收录视频元数据，no_results 表示没有找到资料。",
    )
    returned: bool = Field(
        description="本次是否实际返回了对应目标的资料。引用正文需 status=verified 且 returned=true，不能用同页其他型号或截断丢失的片段代替。",
    )
    candidateSkus: list[str] | None = Field(default=None, description="该目标可选的产品编号，需向用户确认具体版本。")
    title: str | None = None
    sourceUrl: str | None = Field(default=None, description="该主题最佳匹配资料的官网来源链接。")
    publishedDate: str | None = None
    publisher: str | None = None
    durationSeconds: int | None = Field(default=None, gt=0, description="原页播放器标示的时长，单位为秒。")
    relativePath: str | None = None
    relatedUrls: list[str] | None = None


class SearchResultItem(BaseModel):
    """一条检索结果。回答时只使用 content 中的内容，并引用 sourceUrl。"""

    model_config = ConfigDict(extra="allow")

    title: str
    sourceUrl: str = Field(description="资料对应的官网原始页面链接，回答末尾必须原样列出实际使用结果的该链接。")
    relativePath: str = Field(description="用于关联主题与结果的逻辑路径。资料待复核时可能为脱敏标识，不作为事实来源。")
    pageType: str
    column: str | None = Field(default=None, description="官网通用栏目名称，用于区分同名文章和定位所属栏目。")
    columnKind: Literal["list", "page"] | None = Field(
        default=None, description="官网栏目类型。list 是目录，按链接查阅详情。page 是单页，按已核验正文回答。",
    )
    collectedAt: str
    verifiedAt: str
    historicalNoteVerifiedAt: str | None = Field(
        default=None, description="外部店铺或送保表单附注的独立核验日期。引用时标明当日所见，不能用官网入口的新日期代替。",
    )
    transcriptionStatus: str
    excerpt: str = Field(description="用于定位的摘要，不作为事实依据。正文未核验时为空。")
    content: str = Field(description="本次可用的正文片段。正文未核验或只收录视频元数据时为空。")
    score: float
    relatedUrls: list[str]
    identitySourceUrls: list[str] | None = None
    lastCheckedAt: str | None = None
    sourceStatus: str | None = None
    bodyStatus: Literal["metadata_only"] | None = Field(
        default=None, description="metadata_only 时可引用返回的视频元数据，包括标题、日期、发布账号、播放器时长和链接。",
    )
    publishedDate: str | None = Field(default=None, description="新闻、微信图文或视频标注的发布日期，与采集及核验日期分别记录。")
    publishedDateSourceUrl: str | None = Field(
        default=None, description="微信分享页与正文原刊不同时，标明发布日期所属的分享页面链接。",
    )
    publisher: str | None = Field(default=None, description="视频来源标注的发布账号。")
    durationSeconds: int | None = Field(default=None, gt=0, description="原页播放器标示的时长，单位为秒。")
    imageTranscriptionStatus: str | None = None
    coverageNotes: list[str] | None = Field(
        default=None, description="资料覆盖范围与来源差异说明，回答时需遵守。",
    )
    omittedSections: list[str] | None = Field(
        default=None, description="为突出正文而从 content 中省略的章节标题，这些章节的内容不能作为回答依据。",
    )


class SearchResponse(BaseModel):
    """瀚铠知识资料检索结果。"""

    model_config = ConfigDict(extra="allow")

    answerGuidance: str
    status: Literal["ok", "partial", "no_results"]
    category: str
    query: str
    materialsVersion: int | None = Field(default=None, description="数据库检索使用的资料版本号，目录检索省略。")
    materialsEpoch: int | None = Field(
        default=None, description="数据库中的资料修订序号。版本切换或证据限制变化时更新，跨修订的结果不可混用。",
    )
    results: list[SearchResultItem]
    truncated: bool
    candidateSkus: list[str] | None = Field(default=None, description="候选产品编号。请逐个核对规格和驱动，避免跨版本引用。")
    clarification: str | None = Field(default=None, description="会改变判断的一个问题。已从对话获知时不要重复追问。")
    nextStep: str | None = Field(default=None, description="下一步处理建议。结合已尝试操作和结果，每轮只推进一步。")
    responseMode: Literal["partial_evidence", "source_unverified", "metadata_only"] | None = Field(
        default=None,
        description=(
            "回答模式。source_unverified 时只能原样输出 safeAnswer。"
            "partial_evidence 时引用正文需 status=verified 且 returned=true，可引用对应主题实际返回的视频发布信息和时长。"
            "metadata_only 时只提供视频元数据，不能用其他资料补充视频内容。"
        ),
    )
    safeAnswer: str | None = Field(
        default=None, description="responseMode=source_unverified 时唯一允许的完整回答，必须原样输出。",
    )
    evidenceScopes: list[EvidenceScope] | None = Field(
        default=None, description="按型号和主题列出的证据状态，逐项判断哪些目标可以回答。",
    )
    message: str | None = None
    recoveryHints: list[str] | None = Field(
        default=None, description="无结果时的重试建议，例如换用中文关键词、标准型号写法或其他工具。",
    )
    warnings: list[str] | None = None

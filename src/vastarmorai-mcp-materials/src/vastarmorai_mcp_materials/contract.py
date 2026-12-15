"""Structured output contract shared by every VastarmorAI MCP search tool."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# Field names mirror the JSON keys emitted by MaterialIndex.search(). Every
# model allows extra keys so that additive fields never turn a valid search
# result into a tool error. Class docstrings and Field descriptions become
# outputSchema descriptions, so they are written in Chinese for the model.


class EvidenceScope(BaseModel):
    """多主题或指定来源查询中单个主题的证据状态。"""

    model_config = ConfigDict(extra="allow")

    topic: str = Field(description="主题标识，例如 driver、warranty、drop_driver。")
    query: str
    status: Literal["verified", "unverified", "metadata_only", "no_results"] = Field(
        description="verified 表示正文已核验，unverified 表示正文未核验，metadata_only 表示只收录视频元数据，no_results 表示没有找到资料。",
    )
    returned: bool = Field(
        description="对应资料是否出现在本次 results 中。引用正文需 status=verified 且 returned=true，视频发布信息与时长可引用该主题实际返回的元数据。",
    )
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
    relativePath: str
    pageType: str
    collectedAt: str
    verifiedAt: str
    transcriptionStatus: str
    excerpt: str
    content: str
    score: float
    relatedUrls: list[str]
    identitySourceUrls: list[str] | None = None
    lastCheckedAt: str | None = None
    sourceStatus: str | None = None
    bodyStatus: Literal["metadata_only"] | None = Field(
        default=None, description="metadata_only 时可引用返回的视频元数据，包括标题、日期、发布账号、播放器时长和链接。",
    )
    publishedDate: str | None = Field(default=None, description="视频来源的发布日期，不是采集或核验日期。")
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
    results: list[SearchResultItem]
    truncated: bool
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
        default=None, description="按主题列出的证据状态，用于判断哪些主题可以回答。",
    )
    message: str | None = None
    recoveryHints: list[str] | None = Field(
        default=None, description="无结果时的重试建议，例如换用中文关键词、标准型号写法或其他工具。",
    )
    warnings: list[str] | None = None

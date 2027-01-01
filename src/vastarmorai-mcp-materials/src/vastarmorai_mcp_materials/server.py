from __future__ import annotations

import json
import logging
import time
import traceback
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from functools import partial, wraps
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Callable

import anyio
import psutil
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.server import Settings as FastMCPSettings
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.shared.session import RequestResponder
from vastarmorai_mcp_runtime.activity import BusinessActivity
from vastarmorai_mcp_runtime.icons import svg_icon
from vastarmorai_mcp_runtime.sessions import DeletedSessionCleanup as _DeletedSessionCleanup
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, Icon, TextContent, ToolAnnotations
from pydantic import AnyUrl, Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import __version__, knowledge_verify, preview_candidates, preview_client, semantic_activity
from .config import AppConfig
from .contract import KnowledgeResponse, SearchResponse
from .database_index import DatabaseIndex, KnowledgeRevisionChanged
from .materials import MAX_QUERY_CHARACTERS, MaterialDiagnostic, MaterialIndex
from .query_batch import QueryBatches
from .records import _SemanticBudget
from .support import OFFICIAL_PRIORITY, WEB_FALLBACK


TOOL_CATEGORIES = {
    "get_products_info": "Products",
    "get_service_support_info": "ServiceSupport",
    "get_social_media_info": "SocialMedia",
    "get_sales_network_info": "SalesNetwork",
    "get_about_vastarmor_info": "AboutVASTARMOR",
}
KNOWLEDGE_TOOL = "get_knowledge_info"
_KNOWLEDGE_RULES = (
    "查询后台录入的文档、图片、表格和性能测试数据。有关大模型推理、显卡性能实测、并发吞吐、"
    "测试环境和图表的提问及追问，优先用此工具。请结合上下文填写硬件、卡数、模型、量化和测试条件。"
    "询问图片中可见内容时，保留完整的对象、数量和关系。不可根据外观推断型号、身份、性能或用途。"
    "用户明确要求核对原件时，query 必须以“核对原件”开头，以便触发原件核读。"
    "若结果未明确确认本次核读，只说明资料记载的内容，不声称已重新核读。"
    "仅根据本轮返回的 content 回答，注明来自后台录入资料。区分官网信息，不提供文件名、路径、链接或内部标识。"
    "先给结论，再说明测试条件、完整数值、单位和样本限制。仅比较条件一致的记录，区分实测差异与原因。"
    "没有对应条件的数据时说明无法确认，不推测。"
)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Model-facing metadata for one search tool."""

    category: str
    title: str
    description: str
    query_examples: str


_HANDOFF = (
    "需转人工时提供官方入口和可复制的交接摘要，按型号、现象、发生阶段、已试操作及结果、"
    "建议下一步整理，仅采用对话已有信息，未知项注明未提供。"
)

_FRESHNESS = (
    "需要当前信息且无受限回答时，用可用的 web_open 或 web_search 核对官方原文并附实际链接。"
    "离线或有冲突时说明资料日期及限制，保留差异。"
)

# Repeat critical constraints in each tool description for clients that omit
# server instructions when preparing model input.
_TURN_RULE = (
    "资料可能在对话期间更新或撤下。每轮涉及瀚铠资料时，先调用对应资料工具，再用本轮返回的证据回答。"
    "用户追问、补充型号或反馈排查结果时也要重新查询，结合上下文补全检索词。"
    "同一资料库本轮若返回不同 materialsEpoch，重新核对受影响的主题。"
    "官网新增栏目和文章按所属分类检索，独立顶级栏目用 get_about_vastarmor_info。可按栏目名、标题或正文关键词查询。"
    f"{OFFICIAL_PRIORITY}"
)
_ANSWER_RULES = (
    "【回答规则】"
    f"{_TURN_RULE}"
    "有可用的已核验正文时，先简短回答，再展开细节。"
    "本地资料只引用返回且已核验的 content，不补充资料以外的事实、参数或步骤。"
    "最终回答末尾用可点击链接列出实际使用的每条结果的精确 sourceUrl。"
    "responseMode=source_unverified 时，原样输出先列可用来源的 safeAnswer，不结合其他工具结果或常识补充。"
    "有 evidenceScopes 时逐项核对，只依据 status=verified 且 returned=true 的型号和主题正文作答。"
    "所问为视频发布信息或时长时，可直接引用对应主题中实际返回的元数据。"
    "responseMode=partial_evidence 时先回答有依据的主题，再说明各缺失项限制并给出可用来源链接。"
    "bodyStatus=metadata_only 的视频可直接提供返回的标题、发布日期、发布账号、播放器时长和精确链接，"
    "durationSeconds 的单位是秒。不可推断步骤、评测数据或视频内容。"
    f"受限回答优先。缺少用户条件时先追问。其他情况下，{WEB_FALLBACK}"
)

SERVER_INSTRUCTIONS = (
    "本服务检索瀚铠（VASTARMOR）官网知识资料。瀚铠是 VASTARMOR 的中文品牌名，不要编造其他品牌别名。"
    "凡是涉及瀚铠产品、驱动、售后、故障、新闻评测、购买渠道或品牌信息的问题，先调用对应工具，再依据返回内容回答。\n"
    "询问官网客服电话、客服热线或服务热线的号码时，先调用 get_social_media_info，query 填“服务热线”，核对首页页脚的完整号码。"
    "接听时段另用 get_service_support_info 查询“售后咨询时间”。\n"
    f"{_TURN_RULE}\n"
    "工具路由：\n"
    "| 问题类型 | 工具 |\n"
    "| --- | --- |\n"
    "| 型号与系列目录、参数规格、尺寸、接口、电源、显存与颜色版本、型号对比、eGPU Dock 扩展坞 | get_products_info |\n"
    "| 驱动下载与版本、安装卸载、说明书、质保送修与 RMA、掉驱动、无信号、黑屏、花屏（含画面出现色块或彩条）、支架安装、壁纸、智能问答入口 "
    "| get_service_support_info |\n"
    "| 官网首页页脚客服电话、服务热线、产品新闻与新品发布、评测、视频、社群、官方微信微博 | get_social_media_info |\n"
    "| 购买渠道、电商店铺、经销商联系方式 | get_sales_network_info |\n"
    "| 品牌介绍、愿景使命、官网隐私条款与使用条款、独立顶级栏目及其子栏目和文章 | get_about_vastarmor_info |\n"
    "资料不含实时价格、库存和促销信息，新闻中的起售价只代表发布当时的官网说法。"
    "驱动、说明书、质保和故障优先查 get_service_support_info，核对风扇启停等具体规格时查 get_products_info。"
    f"{_FRESHNESS}{_HANDOFF}\n"
    "回答规则：\n"
    "1. 有可用的已核验正文时，先简短回答，再展开细节。故障排查每轮只问一个关键问题或给一步有依据且可逆的操作。"
    "只依据返回且已核验的内容回答，不补充资料以外的事实、参数、安装说明或排障步骤。\n"
    "2. 使用了结果的最终回答，末尾必须有“来源”部分，用可点击链接列出每条所用结果的精确 sourceUrl，不得省略。\n"
    "3. 驱动版本是带日期的页面快照。写明页面记录的版本和 collectedAt 日期，区分瀚铠适用记录和 AMD 发布信息。\n"
    "4. 所问主题缺少已核验正文时，引用可用来源并说明限制，不推断文章中的具体处理步骤。"
    "无关的未核验候选不影响已有依据的回答。\n"
    "5. responseMode=source_unverified 时，safeAnswer 是唯一允许的完整回答，先给可用来源再说明限制。"
    "原样输出，不与其他工具、已有知识或通用建议拼接。\n"
    "6. 有 evidenceScopes 时，只依据 status=verified 且 returned=true 的型号及主题正文作答。"
    "responseMode=partial_evidence 时明确缺失或未返回的对象。"
    "若问视频的发布信息或时长，可直接引用对应主题中实际返回的元数据。"
    "先回答有依据的主题，再对没有可用正文的主题说明限制并给出可用来源。只有来源链接而没有返回正文，不能作为事实依据，"
    "通用说明书也不能证明某个具体故障的解决办法。\n"
    f"7. 除受限回答外，{WEB_FALLBACK}参考 message 和 recoveryHints，不用其他型号替代。\n"
    "8. bodyStatus=metadata_only 表示视频收录来源页元数据。"
    "询问标题、日期、发布账号、播放器时长或链接时直接提供实际返回的字段。"
    "索要视频步骤、评测数据或讲解时，先给来源，再说明不收录这些内容，不拿通用资料替代。"
)

TOOL_SPECS: dict[str, ToolSpec] = {
    "get_products_info": ToolSpec(
        category="Products",
        title="瀚铠产品资料查询",
        description=(
            "检索瀚铠（VASTARMOR）官网产品资料，返回带 sourceUrl 的产品页正文。\n"
            "【覆盖内容】Products 目录。查询示例包括超合金 SuperAlloy、合金 Alloy、星空 StarrySky、探索 Explorer、"
            "Radeon AI PRO（如 AI PRO R9700）和 eGPU Dock。实际收录型号和系列以检索结果为准。"
            "产品页包含完整产品编号（SKU）、官网概览、完整规格（频率、流处理器、显存、尺寸、建议电源、供电与输出接口等）、"
            "已核验的介绍图文字、官网声明和资料下载链接。另有产品总目录和各系列目录。\n"
            "【适合使用】有哪些型号或系列、某型号或 SKU 的参数规格、显卡尺寸长度、接口、电源要求、显存容量与颜色版本、"
            "多个型号的参数对比，风扇温控启停规格。\n"
            "【选型】区分系列、LP、PRO、ULTRA、升级版、显存和颜色。候选有差异时按 candidateSkus 列出已核验差异，"
            "再追问完整型号或编号。不跨型号借用参数，不把目录收录等同于在售。"
            "装机时分别核对尺寸、挡片说明、机箱空间、建议电源与供电接口。"
            "风扇待机停转、负载时转动仅与温控启停设计相符，不能据此断定整套散热系统正常。"
            f"{_FRESHNESS}\n"
            "【不要使用】驱动下载、安装卸载、说明书、质保送修、故障排查、壁纸、智能问答入口，改用 get_service_support_info，"
            "也不要只为确认型号而额外调用本工具。新闻、新品发布、评测、跑分体验、视频、官方微信微博和服务热线，"
            "改用 get_social_media_info。购买渠道、店铺和经销商，改用 get_sales_network_info。"
            "品牌介绍和官网条款，改用 get_about_vastarmor_info。资料不含实时价格、库存和促销信息，不要编造。\n"
            "【query 写法】中文关键词加官网标准型号或完整产品编号，例如“RX 9070 XT 显卡长度”“AH-9060XT16DCBR4N 建议电源”"
            "“AI PRO R9700 显存”“eGPU Dock VST3D01 接口”。RX9070XT、9070XT、RX-9070-XT 等写法等价，完整 SKU 最精确。"
            "显存容量和颜色会作为筛选条件，例如“RX 9060 XT 16GB 白色”。对比可写“RX 9070 XT 与 RX 9060 XT 的区别”。"
            "一个 query 可以包含多个型号或多个子问题。query 传空字符串时返回产品总目录和各系列概览。"
            "指定型号不存在时返回 no_results，不得用相近型号替代。"
            "用户指定参数表、附件或 Excel 时，query 保留“参数表”和已知的完整产品编号，按字段分别查询。"
            "普通查询会省略参数附件核验记录。引用附件新增字段时须注明来自官网参数表。"
        ),
        query_examples="“RX 9070 XT 显卡长度”“AH-9060XT16DCBR4N 建议电源”“RX 9060 XT 16GB 白色”",
    ),
    "get_service_support_info": ToolSpec(
        category="ServiceSupport",
        title="瀚铠服务支持查询（驱动、说明书、质保、故障）",
        description=(
            "检索瀚铠（VASTARMOR）官网服务支持资料。驱动、安装、说明书、质保和故障问题优先且通常只使用本工具。\n"
            "【覆盖内容】ServiceSupport 目录：DriverDownload 驱动卡片（按完整产品编号和操作系统记录官网驱动版本、"
            "更新时间、文件大小和 AMD 官方下载入口）、UserManual 显卡使用说明（安装前准备、卸载旧卡、安装显卡、接口说明、"
            "驱动下载与安装）、WarrantyPolicy 质保政策（质保期限、不在保修范围的情形、送修流程、申请资料和联系方式）、"
            "TechnicalSupport 官方技术文章目录及已核验的正文（掉驱动、黑屏、花屏、支架安装等，"
            "正文未核验的文章只能提供标题和可用来源链接）、"
            "Wallpapers 官网高清壁纸（按分辨率下载）、SmartQA 智能问答入口“智能小瀚”。\n"
            "【适合使用】驱动下载与版本、怎样安装或卸载显卡和驱动、说明书内容、质保多久与怎样送修、送修申请渠道、"
            "掉驱动、黑屏、花屏（包括屏幕出现色块或游戏画面有彩条）、点不亮、卡顿等故障、显卡支架安装、壁纸下载、在线智能问答入口。\n"
            "售后电话的接听时段用本工具查询“售后咨询时间”，不能根据工作日时段推断节假日安排。\n"
            "【不要使用】只问参数规格时改用 get_products_info。官网客服电话号码、新闻、评测、视频、官方微信微博改用 get_social_media_info。"
            "购买渠道和经销商改用 get_sales_network_info。品牌和官网条款改用 get_about_vastarmor_info。"
            "需要查风扇温控启停等具体规格时按完整型号使用 get_products_info。\n"
            "【query 写法】中文关键词，并尽量带上型号或完整产品编号，例如“RX 9070 XT 驱动下载”"
            "“AH-9070XT16TC5BRW7R 驱动”“工包卡保几年”“个人送保 RMA”“如何安装显卡”“掉驱动怎么办”“无信号”“壁纸”。"
            "用户反馈排查结果时再次调用本工具，把前文的故障症状、型号和本次观察一起放入 query。"
            "多个子问题可放在同一个 query 中并用逗号分隔，例如“RX 9070 XT 驱动下载，质保多久，掉驱动怎么办”，"
            "evidenceScopes 会分别给出每个主题的证据状态。query 传空字符串时返回各服务分类目录。\n"
            "【质保送修】核对地区、产品类别、销售时间和故障，区分工包卡、除外情形、审核与维修时长、到货期限、"
            "寄送与寄回费用。扩展坞不套用显卡政策，不把资料适用范围的说明当作官网原文引述。如有冲突保留各自来源。"
            "只给申请指导与官方渠道，不代办、不承诺个案资格、不虚构进度。"
            f"{_HANDOFF}\n"
            "【排障】区分开机无画面、进入系统后异常和游戏高负载故障，结合系统、近期变化及已试结果。"
            "不能由 LP 名称推测供电接口。"
            "驱动回滚后症状消失仅提示版本可能相关，不能据此确认唯一原因或排除硬件问题。"
            "每轮只追问一个影响判断的问题或给一步有资料依据且可逆的检查，不重复已试操作，不臆断故障原因。\n"
            "【驱动版本】核对完整型号与操作系统，驱动卡片是带日期的官网页面快照。回答时写明版本号及 collectedAt 日期，"
            f"以瀚铠官网驱动下载页确认型号适用范围。relatedUrls 中的 AMD 官方页面另列厂商发布信息。{_FRESHNESS}"
        ),
        query_examples="“RX 9070 XT 驱动下载”“质保多久”“掉驱动怎么办”",
    ),
    "get_social_media_info": ToolSpec(
        category="SocialMedia",
        title="瀚铠新闻评测与官方渠道查询",
        description=(
            "查询瀚铠（VASTARMOR）官网客服电话、客服热线、服务热线的号码时先调用本工具，query 填“服务热线”。"
            "接听时段用 get_service_support_info 查询“售后咨询时间”。"
            "只按官网首页页脚核验的完整号码回答，附 sourceUrl。也检索社群媒体和官方联系渠道。\n"
            "【覆盖内容】SocialMedia 目录：ProductNews 官网产品新闻（发布日期、正文和已核验的新闻图片文字）、"
            "ProductReviews 产品评测（图文中的样卡、测试条件、图表与实测数据，以及纯视频的来源信息）、"
            "ProductVideos 产品视频（发布信息、播放器时长和随文活动）、CommunityService 社群服务入口、"
            "OfficialChannels 官网页脚的服务热线、官网地址和官方微信、微博二维码目标。\n"
            "【适合使用】新品发布和产品新闻、某型号的图文评测、测试平台、跑分和游戏帧率，"
            "视频来源、发布账号和时长，官方微信公众号和微博、服务热线、社群入口。\n"
            "【不要使用】驱动、安装、质保和故障问题改用 get_service_support_info，除非用户另外要求媒体报道。"
            "参数规格以 get_products_info 为准，不要用新闻或评测标题代替规格。购买渠道改用 get_sales_network_info。"
            "品牌介绍和官网条款改用 get_about_vastarmor_info。\n"
            "【注意】transcriptionStatus=unverified 的微信评测、视频和社群条目只能提供标题、发布日期和原始链接，"
            "问微信产品评测或产品视频专辑入口时，只复制对应官网导航的完整链接，不推测公众号菜单或专辑 ID。"
            "不得从标题推断评测结论、跑分成绩或视频内容。视频页可收录随文活动和播放器信息，"
            "询问片中表现时只引用该页明确写出的数据。新闻中的性能和价格表述只代表发布当时的官网说法。"
            "新品按 publishedDate 说明收录范围，日期未知的明确注明。区分新闻发布、资料采集、官网收录和在售状态，"
            f"不把最新一篇新闻当作最新产品。{_FRESHNESS}\n"
            "【query 写法】中文关键词加型号，例如“RX 9070 XT 评测”“RX 7650 GRE 发布新闻”“产品视频目录”“服务热线”"
            "“官方微信”。query 传空字符串时返回新闻、评测、视频、社群和官方渠道概览。"
        ),
        query_examples="“服务热线”“客服电话”“RX 9070 XT 评测”“官方微信”",
    ),
    "get_sales_network_info": ToolSpec(
        category="SalesNetwork",
        title="瀚铠购买渠道与经销商查询",
        description=(
            "检索瀚铠（VASTARMOR）官网公布的销售网络。\n"
            "【覆盖内容】SalesNetwork 目录：PartnerStores 合作店铺（官网列出的京东、天猫、拼多多、抖音店铺名称和链接，"
            "以及空链接等来源差异）、DistributorService 经销商服务（按区域和省市列出的联系人和电话）。\n"
            "【适合使用】在哪里买、官方旗舰店、某电商平台的店铺链接、某省市的经销商或代理商联系方式。\n"
            "【不要使用】参数规格改用 get_products_info。售后、质保和送修改用 get_service_support_info。"
            "官方服务热线和微信微博改用 get_social_media_info。品牌介绍和官网条款改用 get_about_vastarmor_info。\n"
            "【注意】资料不含实时价格、库存、促销和店铺实时经营状态。被问到价格时说明资料没有该信息，并提供店铺链接。\n"
            "【query 写法】中文关键词，例如“京东旗舰店”“天猫店铺”“广东经销商电话”“江苏 经销商”。"
            "query 传空字符串时返回店铺和经销商目录。"
        ),
        query_examples="“京东旗舰店”“广东经销商电话”",
    ),
    "get_about_vastarmor_info": ToolSpec(
        category="AboutVASTARMOR",
        title="瀚铠品牌与官网条款查询",
        description=(
            "检索瀚铠（VASTARMOR）品牌介绍和官网条款资料。瀚铠是 VASTARMOR 的中文品牌名。\n"
            "【覆盖内容】AboutVASTARMOR 目录：About 关于瀚铠（品牌介绍、愿景、产品辨识、品牌使命）、BrandVision 品牌愿景、"
            "Terms 官网“隐私条款”和“使用条款”两个页面，Columns 官网独立顶级栏目、子栏目及其文章。\n"
            "【适合使用】瀚铠是什么品牌、品牌愿景与使命、公司背景、官网隐私政策和使用条款的内容。\n"
            "【不要使用】参数规格改用 get_products_info。驱动和售后改用 get_service_support_info。"
            "新闻、评测和官方微信微博改用 get_social_media_info。购买渠道改用 get_sales_network_info。\n"
            "【注意】按返回的已核验正文区分条款主题，不从网址或目录标题推断。引用实际使用的页面链接。"
            "不同页面的内容有差异时分别标明出处。\n"
            "【query 写法】中文关键词，例如“品牌愿景”“品牌使命”“隐私政策”“使用条款”。query 传空字符串时返回本分类目录。"
        ),
        query_examples="“品牌愿景”“隐私政策”“使用条款”",
    ),
}

ICON_PATH = Path(__file__).resolve().parent / "assets" / "icon.svg"
LOGGER = logging.getLogger("vastarmorai.mcp")


class _McpPropagationError(RuntimeError):
    """Add service context while propagating an already reported failure."""


def _guard_cancelled_reply(server: Any) -> None:
    """Keep SDK 1.29's request cancellation local to this Materials instance."""
    dispatch = server._handle_request

    @wraps(dispatch)
    async def handle_request(message: RequestResponder, *args: Any, **kwargs: Any) -> None:
        try:
            await dispatch(message, *args, **kwargs)
        except anyio.get_cancelled_exc_class():
            # The SDK handles client cancellation inside the handler, but leaves
            # the subsequent response write outside that guard. An escaping
            # cancellation stops the entire session task group. Preserve shutdown.
            if not message.cancelled:
                raise

    server._handle_request = handle_request


class _ConfiguredFastMCP(FastMCP):
    """Apply session expiry through the SDK's public manager on every app build."""

    def __init__(
        self, *args: Any, session_idle_timeout_seconds: float,
        database_index: DatabaseIndex | None = None, **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        _guard_cancelled_reply(self._mcp_server)
        self._session_idle_timeout_seconds = session_idle_timeout_seconds
        self._database_index = database_index
        self.search_limiter = anyio.CapacityLimiter(database_index.search_parallel if database_index else 4)
        self.query_batches = QueryBatches(database_index.settings) if database_index else None
        process = psutil.Process()
        self.process_identity = process.pid, process.create_time()

    async def read_resource(self, uri: AnyUrl | str) -> list[ReadResourceContents]:
        # Keep private references out of resource listings and SDK template logs.
        try:
            return [await preview_client.read(str(uri), managed=self._database_index is not None)]
        finally:
            # HTTP connection cleanup can shield cancellation after the SDK has
            # already answered the request. Let it skip a second response.
            await anyio.lowlevel.checkpoint_if_cancelled()

    def streamable_http_app(self) -> Starlette:
        app = super().streamable_http_app()
        self.session_manager.session_idle_timeout = self._session_idle_timeout_seconds
        app.add_middleware(_DeletedSessionCleanup, manager=self.session_manager)
        if self._database_index is not None:
            lifespan = app.router.lifespan_context

            @asynccontextmanager
            async def with_preload(application: Starlette):
                async with lifespan(application) as state, anyio.create_task_group() as group:
                    group.start_soon(_preload, self._database_index, self.search_limiter)
                    try:
                        yield state
                    finally:
                        group.cancel_scope.cancel()

            app.router.lifespan_context = with_preload
        return app


async def _preload(index: DatabaseIndex, limiter: anyio.CapacityLimiter) -> None:
    failed = False
    while True:
        try:
            await anyio.to_thread.run_sync(index.refresh_if_changed)
            # Resize the same limiter so existing borrowers and waiters survive a restart.
            if limiter.total_tokens != index.search_parallel:
                limiter.total_tokens = index.search_parallel
            failed = False
        except Exception as exc:
            if not failed:
                _log_exception("material_index_error", exc, stage="preload", errorCode="material_preload_failed")
            failed = True
        await anyio.sleep(1 if failed else 0.5)


def _log_event(
    event: str, *, level: int = logging.INFO, exc_info: Any = None, **fields: Any
) -> None:
    LOGGER.log(
        level, json.dumps({"event": event, **fields}, ensure_ascii=False, separators=(",", ":")),
        exc_info=exc_info,
    )


def _log_exception(event: str, error: Exception, **fields: Any) -> None:
    """Log an exception chain once, keeping propagation summaries at each stage."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    original: BaseException = error
    while isinstance(original, _McpPropagationError) and original.__cause__ is not None:
        original = original.__cause__
    already_logged = getattr(original, "_vastarmor_traceback_logged", False)
    prior_chain_logged = any(getattr(item, "_vastarmor_traceback_logged", False) for item in chain)
    exc_info = None if already_logged else (type(error), error, error.__traceback__)
    if not already_logged and prior_chain_logged:
        # A new failure during cleanup is not a propagation wrapper. Keep its
        # new frames, but omit the old chain that already has a complete log.
        formatted = traceback.TracebackException.from_exception(error, capture_locals=False)
        current_error: BaseException = error
        current_traceback = formatted
        for _ in range(len(chain)):
            attribute = "__cause__" if current_error.__cause__ is not None else "__context__"
            next_error = getattr(current_error, attribute)
            next_traceback = getattr(current_traceback, attribute)
            if next_error is None or next_traceback is None:
                break
            if getattr(next_error, "_vastarmor_traceback_logged", False):
                setattr(current_traceback, attribute, None)
                break
            current_error, current_traceback = next_error, next_traceback
        fields = {"traceback": "".join(formatted.format()), **fields}
        exc_info = None
    _log_event(
        event, level=logging.ERROR,
        exc_info=exc_info,
        **{"errorType": type(error).__name__, "errorMessage": str(error), **fields},
    )
    if LOGGER.isEnabledFor(logging.ERROR):
        for item in chain:
            item._vastarmor_traceback_logged = True


class _IndexLogObserver:
    """Report changed index diagnostics, including stored exception text."""

    def __init__(self, index: MaterialIndex):
        self.index = index
        self._last_state: tuple[int, tuple[MaterialDiagnostic, ...]] | None = None
        self._lock = Lock()

    def report(self, state: tuple[int, tuple[MaterialDiagnostic, ...]] | None = None) -> tuple[int, int]:
        if state is None:
            state = self.index.diagnostic_snapshot()
        document_count, diagnostics = state
        counts = (document_count, len(diagnostics))
        with self._lock:
            if state != self._last_state:
                self._last_state = state
                _log_event(
                    "material_index", level=logging.WARNING if counts[1] else logging.INFO,
                    documentCount=counts[0], errorCount=counts[1],
                    diagnostics=[diagnostic.as_log_record() for diagnostic in diagnostics],
                )
        return counts

# MCP SDK 1.x leaves this forward reference incomplete on Python 3.14.
# Rebuilding once prevents a noisy settings-source warning without changing behavior.
FastMCPSettings.model_rebuild()


def create_mcp(config: AppConfig) -> tuple[FastMCP, MaterialIndex]:
    index = DatabaseIndex(config.materials) if config.materials.database is not None else MaterialIndex(config.materials)
    observer = _IndexLogObserver(index)
    try:
        observer.report()
    except Exception as exc:
        _log_exception("material_index_error", exc, stage="startup_index",
                       errorCode="material_index_unavailable")
        raise
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
        allowed_origins=list(config.server.allowed_origins),
    )
    mcp = _ConfiguredFastMCP(
        config.server.name,
        database_index=index if isinstance(index, DatabaseIndex) else None,
        session_idle_timeout_seconds=config.server.session_idle_timeout_seconds,
        icons=[_server_icon()],
        instructions=SERVER_INSTRUCTIONS + ("\n" + _KNOWLEDGE_RULES if isinstance(index, DatabaseIndex) else ""),
        host=config.server.host,
        port=config.server.preferred_port,
        streamable_http_path=config.server.mcp_path,
        json_response=False,
        stateless_http=False,
        transport_security=security,
    )
    _set_server_version(mcp)
    search_limiter = mcp.search_limiter
    health_limiter = anyio.CapacityLimiter(1)
    activity = BusinessActivity(role="embedding")

    for name, spec in TOOL_SPECS.items():
        _register_tool(
            mcp,
            name,
            spec.category,
            index,
            spec.description,
            observer,
            activity=activity,
            limiter=search_limiter,
            title=spec.title,
            query_examples=spec.query_examples,
        )
    if isinstance(index, DatabaseIndex):
        _register_tool(mcp, KNOWLEDGE_TOOL, "Knowledge", index, _KNOWLEDGE_RULES,
                       activity=activity, limiter=search_limiter, title="查询录入资料和性能测试")

    # The index worker probes before every dispatch. Do not read SQLite or
    # rescan standalone document trees just to sample in-flight tools.
    @mcp.custom_route(config.server.health_path + "/activity", methods=["GET"], include_in_schema=False)
    async def tool_activity(_: Request) -> JSONResponse:
        snapshot = activity.snapshot()
        if isinstance(index, DatabaseIndex):
            snapshot["officialIndex"] = index.vector_token()
        return JSONResponse(snapshot, headers={"Cache-Control": "no-store"})

    @mcp.custom_route(config.server.health_path, methods=["GET"], include_in_schema=False)
    async def health(_: Request) -> JSONResponse:
        versions = {}
        try:
            if isinstance(index, DatabaseIndex):
                versions = await anyio.to_thread.run_sync(index.health, limiter=health_limiter)
                document_count = versions.pop("documentCount")
                material_error_count = 0
            else:
                document_count, material_error_count = await anyio.to_thread.run_sync(
                    observer.report, limiter=health_limiter,
                )
        except Exception as exc:
            _log_exception("material_index_error", exc, stage="health_index",
                           errorCode="material_index_unavailable")
            return JSONResponse({"status": "unavailable", "error": "material_index_unavailable"}, status_code=503)
        if document_count == 0:
            status = "unavailable"
            status_code = 503
        elif material_error_count or versions and versions["materialsVersion"] is None:
            status = "degraded"
            status_code = 200
        else:
            status = "ok"
            status_code = 200
        return JSONResponse(
            {
                "status": status,
                "name": config.server.name,
                "serverVersion": __version__,
                "protocolVersion": config.protocol_version,
                "documentCount": document_count,
                "materialErrors": material_error_count,
                "businessActivity": activity.snapshot(),
                **versions,
            },
            status_code=status_code,
        )

    return mcp, index


def _set_server_version(mcp: FastMCP) -> None:
    try:
        low_level_server = getattr(mcp, "_mcp_server")
        setattr(low_level_server, "version", __version__)
        initialization_options = low_level_server.create_initialization_options()
        if initialization_options.server_version != __version__:
            raise ValueError("the initialization options did not retain the server version")
    except Exception as error:
        _log_exception("mcp_sdk_error", error, stage="version_contract",
                       errorCode="mcp_sdk_incompatible")
        raise _McpPropagationError(
            "The installed MCP SDK is incompatible with vastarmorai version reporting"
        ) from error


def _server_icon() -> Icon:
    try:
        return svg_icon(ICON_PATH.read_bytes())
    except OSError as exc:
        _log_exception("mcp_asset_error", exc, stage="server_icon",
                       errorCode="server_icon_unavailable")
        raise


def _register_tool(
    mcp: FastMCP,
    name: str,
    category: str,
    index: MaterialIndex,
    description: str,
    observer: _IndexLogObserver | None = None,
    *,
    activity: BusinessActivity | None = None,
    limiter: anyio.CapacityLimiter | None = None,
    title: str | None = None,
    query_examples: str = "",
) -> None:
    if limiter is None:
        limiter = anyio.CapacityLimiter(4)
    if activity is None:
        activity = BusinessActivity(role="embedding")
    max_limit = index.settings.max_limit
    default_limit = index.settings.default_limit
    examples = f"，例如{query_examples}" if query_examples else ""
    knowledge = name == KNOWLEDGE_TOOL and isinstance(index, DatabaseIndex)
    query_description = (
        f"使用中文关键词，涉及具体产品时加上官网标准型号或完整产品编号{examples}。"
        "一个 query 可包含多个型号或子问题，用逗号分隔。传空字符串返回本分类目录概览。"
        f"最多 {MAX_QUERY_CHARACTERS} 个字符。压缩长问题时保留型号、主要现象、发生阶段和已试操作。"
    )
    if knowledge:
        query_description = (
            "资料主题和具体问题，例如“R9700 双卡和三卡推理性能测试”。追问时补全上下文。"
            "要求核对原件时保留“核对原件”前缀，例如“核对原件 R9700 测试环境”。普通查询无需添加。"
            f"空字符串表示概览，最多 {MAX_QUERY_CHARACTERS} 个字符。"
        )
    limit_description = (
        f"返回结果数量，取 1 到 {max_limit} 的整数，省略时默认 {default_limit}。"
        "对比多个型号或一次询问多个主题时可调大，单一问题保持默认。"
    )

    async def search(query: str = "", limit: int | None = None) -> CallToolResult:
        started_ns, sequence = activity.enter()
        unfinished = []
        try:
            if not isinstance(index, DatabaseIndex):
                return await run_search(query, limit)
            if limiter.total_tokens != index.search_parallel:
                limiter.total_tokens = index.search_parallel

            async def current_head():
                try:
                    return await anyio.to_thread.run_sync(index._head, limiter=limiter)
                except Exception:
                    raise ValueError("无法核验资料版本，请稍后重新查询") from None

            # Convert the outer cancellation clock once. A revision retry shares the same budget.
            outer = time.monotonic() + max(0.0, anyio.current_effective_deadline() - anyio.current_time())
            budget = _SemanticBudget(0.450 if knowledge else 0.250, outer=outer)
            head = await current_head()
            for attempt in range(2):
                preview = not attempt and query.strip() and knowledge_verify.configured()
                capture = preview_candidates.capture() if preview else nullcontext()
                try:
                    with (capture as candidates,
                          semantic_activity.capture(activity, mcp.query_batches, budget=budget) as trace):
                        unfinished.append(trace)
                        response = await run_search(query, limit)
                except KnowledgeRevisionChanged:
                    # The index detected the cutover before the final response check.
                    current = await current_head()
                    retry = not attempt and head.revision != current.revision
                    _log_event("mcp_revision_changed", tool=name, attempt=attempt + 1, retry=retry)
                    if not retry:
                        break
                    head = current
                    continue
                if candidates is not None:
                    response.meta = await preview_client.register(
                        index, head, response.structuredContent, candidates, limiter, query=query, limit=limit,
                    )
                    if response.meta and response.structuredContent:
                        text = json.dumps(response.structuredContent, ensure_ascii=False)
                        response.content = [TextContent(type="text", text=text)]

                # A withdrawal during selection invalidates the original text too.
                # Discard both projections and retry once without optional previews.
                result = response.structuredContent or {}
                current = await current_head()
                if (head.revision == current.revision and result.get("materialsVersion") == current.active
                        and result.get("materialsEpoch") == current.epoch):
                    rows = result.get("results", [])
                    _log_event("mcp_semantic", tool=name, activitySequence=sequence, startedNs=started_ns,
                               mcpPid=mcp.process_identity[0], mcpStarted=mcp.process_identity[1],
                               endedNs=time.monotonic_ns(), resultCount=len(rows), **trace.report(rows))
                    unfinished.pop()
                    return response
                head = current
            raise ValueError("资料已变化，请重新查询")
        finally:
            activity.leave()
            for discarded in unfinished:
                if discarded.calls:
                    _log_event("mcp_semantic_discarded", tool=name, activitySequence=sequence, startedNs=started_ns,
                               mcpPid=mcp.process_identity[0], mcpStarted=mcp.process_identity[1],
                               endedNs=time.monotonic_ns(), calls=discarded.calls)
            # The last worker (including a final version check) shields cancellation.
            # Deliver it before the SDK tries to reply again and drops the session.
            await anyio.lowlevel.checkpoint_if_cancelled()

    async def run_search(query: str, limit: int | None) -> CallToolResult:
        started = time.perf_counter()
        try:
            if knowledge:
                result = await anyio.to_thread.run_sync(index.search_knowledge, query, limit, limiter=limiter)
                result = KnowledgeResponse.model_validate(result).model_dump()
            else:
                result = await anyio.to_thread.run_sync(
                    partial(index.search, category, query=query, limit=limit,
                            report=observer.report if observer else None), limiter=limiter,
                )
            if result.get("responseMode") == "source_unverified":
                text = (
                    "RESPONSE CONTRACT: source_unverified\n"
                    "回答约束：下方 SAFE_ANSWER 是本次唯一允许的完整回答。"
                    "请原样输出，不得补充事实、参数、步骤、其他工具结果或常识。\n\n"
                    f"SAFE_ANSWER:\n{result['safeAnswer']}"
                )
            elif result.get("responseMode") == "partial_evidence":
                fallback = (
                    "no_results 的缺项若需用户提供条件则先追问，否则先用 web_search 和 web_open 核对瀚铠官网当前原文。"
                    if any(scope["status"] == "no_results" for scope in result["evidenceScopes"]) else ""
                )
                text = (
                    "RESPONSE CONTRACT: partial_evidence\n"
                    "回答约束：先简短回答有依据的主题，再展开细节并引用精确 sourceUrl。"
                    "引用本地资料只用 evidenceScopes 中 status=verified 且 returned=true 的主题对应的 content 作答。"
                    f"{fallback}unverified 主题仅给可用来源，不借助联网、其他工具或已核验主题补答。"
                    "如果问视频的发布账号、日期或时长，可直接引用对应主题中返回的元数据和来源。"
                    "最后对 unverified、metadata_only、no_results 或 returned=false 的主题说明限制并给出可用来源链接，"
                    "不推断缺失正文，也不用通用说明书代替故障专文或视频教程。\n\n"
                    + json.dumps(result, ensure_ascii=False)
                )
            elif result.get("responseMode") == "metadata_only":
                text = (
                    "RESPONSE CONTRACT: metadata_only\n"
                    "回答约束：直接提供所问视频实际返回的元数据，可引用标题、发布日期、发布账号、播放器时长和精确链接。"
                    "durationSeconds 是播放器时长的秒数。"
                    "若询问步骤、评测数据或讲解，先给来源，再说明只收录元数据，"
                    "不使用其他结果、通用说明或常识替代视频内容。\n\n"
                    + json.dumps(result, ensure_ascii=False)
                )
            else:
                text = json.dumps(result, ensure_ascii=False)
            response = CallToolResult(
                content=[TextContent(type="text", text=text)],
                structuredContent=result,
            )
        except KnowledgeRevisionChanged:
            raise
        except Exception as exc:
            _log_exception(
                "mcp_tool", exc, tool=name, category=category,
                durationMs=round((time.perf_counter() - started) * 1000, 2),
                resultCount=0, status="error", stage="tool_search",
                errorCode="tool_search_failed",
            )
            if knowledge:
                raise ValueError("录入资料暂不可用，请稍后重试") from None
            raise
        _log_event(
            "mcp_tool", tool=name, category=category,
            durationMs=round((time.perf_counter() - started) * 1000, 2),
            resultCount=len(result.get("results", [])), status=result.get("status", "unknown"),
        )
        return response

    search.__name__ = name
    search.__doc__ = description if knowledge else description + "\n" + _ANSWER_RULES
    # This module uses postponed annotations, and the SDK evaluates string
    # annotations against module globals only. Assign real objects so that the
    # per-index limit bound and the descriptions reach the generated schemas.
    search.__annotations__ = {
        "query": Annotated[
            str, Field(max_length=MAX_QUERY_CHARACTERS, description=query_description)
        ],
        "limit": Annotated[
            Annotated[int, Field(ge=1, le=max_limit)] | None,
            Field(description=limit_description),
        ],
        "return": Annotated[CallToolResult, KnowledgeResponse if knowledge else SearchResponse],
    }
    decorated: Callable[..., Any] = mcp.tool(
        name=name,
        title=title,
        description=search.__doc__,
        annotations=ToolAnnotations(
            title=title,
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=True,
    )(search)
    del decorated

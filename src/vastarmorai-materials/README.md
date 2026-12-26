+++
title = "VASTARMOR 网站知识资料"
source_url = "https://www.vastarmor.com/"
section = "Root"
page_type = "catalog"
collected_at = "2026-11-16"
verified_at = "2026-11-20"
language = "zh-CN"
related_urls = []
asset_urls = []
transcription_status = "not_required"
last_checked_at = "2026-11-20"
source_status = "body_verified"
coverage_notes = "本轮核验官网可读 HTML 正文。"
+++

# VASTARMOR 网站知识资料

本资料库以中文官网及其直接关联的官方页面为来源。2026-11-20 复核五个分类，2026-12-17 [抽查部分目录和售后条款](_maintenance/README.md)。事实按型号、主题和原始来源组织，目录核验与正文核验分别记录。

## 分类入口

- [产品资料](Products/index.md) 共 66 个产品详情页，覆盖 68 个产品编号，按完整 SKU 关联参数、介绍和下载来源。
- [服务支持](ServiceSupport/index.md) 收录 65 张驱动卡片，覆盖 67 个显卡编号，另含技术支持目录、说明书、质保、壁纸和智能问答。
- [社交媒体](SocialMedia/index.md)：12 篇官网新闻，45 个评测目录条目和 43 个视频目录条目。
- [销售网络](SalesNetwork/index.md)：11 个店铺入口和 13 行经销商联系方式。
- [关于 VASTARMOR](AboutVASTARMOR/index.md)：品牌介绍、愿景及官网条款正文。

## 检索范围与工具映射

本目录提供首次启动时导入内置资料库的官网资料。内置实例查询当前使用的数据库版本，按原件和位置核对可引用证据。另行上传的资料单独审核，由 `get_knowledge_info` 查询。

自定义目录采用文件检索。MCP 只索引下表五个一级分类目录及其子目录中的 `*.md` 文件。以下内容只作为维护记录或附件保存。

- 本文件和 `_maintenance` 目录。
- `Products/_assets/parameters` 中的 xlsx 参数表和 `Products/_assets/images` 中的产品原图。
- `ServiceSupport/UserManual/assets` 中的说明书图片。

| 一级目录 | 子目录或文件 | MCP 工具 |
| --- | --- | --- |
| `Products` | `GraphicsCards` 下的 SuperAlloy、Alloy、StarrySky、Explorer、Radeon-AI-PRO、eGPU-Dock | `get_products_info` |
| `ServiceSupport` | DriverDownload、TechnicalSupport、UserManual、WarrantyPolicy、Wallpapers、SmartQA | `get_service_support_info` |
| `SocialMedia` | ProductNews、ProductReviews、ProductVideos、CommunityService、`OfficialChannels.md` | `get_social_media_info` |
| `SalesNetwork` | PartnerStores、DistributorService | `get_sales_network_info` |
| `AboutVASTARMOR` | About、BrandVision、Terms | `get_about_vastarmor_info` |

## front matter 字段

被检索的资料以 TOML front matter 开头，前后各用一行 `+++` 包围。MCP 子项目的资料测试 `test_material_corpus.py` 检查下表的必填字段和取值。

| 字段 | 含义 | 必填 | 示例 |
| --- | --- | --- | --- |
| `title` | 页面标题，作为检索结果的 `title` | 是 | `"VASTARMOR eGPU Dock VST3D01"` |
| `source_url` | 官方页面的绝对 URL。采用同篇原刊时，`sourceUrl` 指向实际引用的 `content_source_url` | 是 | `"https://www.vastarmor.com/eGPU-Dock/VST3D01.html"` |
| `section` | 所在一级目录名，必须与文件路径一致 | 是 | `"Products"` |
| `page_type` | 页面类型，取值见下文 | 是 | `"product_detail"` |
| `applies_to` | 显卡通用技术文章、使用说明与质保政策使用 `graphics_cards`。正文举例不会将范围缩小到某一型号，也不能据此推断扩展坞的政策。型号专属资料省略此项 | 否 | `"graphics_cards"` |
| `collected_at` | 采集日期 | 是 | `"2026-11-16"` |
| `verified_at` | 正文核验完成日期，正文未取得时写 `unknown` | 是 | `"2026-11-16"` |
| `last_checked_at` | 该页最近检查日期，有逐篇微信记录时与其 `checked_at` 一致 | 是 | `"2026-11-16"` |
| `source_status` | 来源检查状态，取值见下文 | 是 | `"body_verified"` |
| `language` | 资料语言，固定为 `zh-CN` | 是 | `"zh-CN"` |
| `related_urls` | 相关官网或官方页面，绝对 http(s) URL 数组，可以为空 | 是 | `["https://www.amd.com/zh-hans/support"]` |
| `asset_urls` | 图片、附件等资源，绝对 URL 或相对本文件的本地路径，可以为空 | 是 | `["../../_assets/images/<sha256>.jpg"]` |
| `transcription_status` | 正文转录状态，取值见下文 | 是 | `"not_required"` |
| `coverage_notes` | 核验范围说明，非空字符串或字符串数组，MCP 统一返回数组 | 是 | `["已核验本页 HTML 正文。"]` |
| `image_transcription_status` | 图片文字的转录状态，测试不检查取值 | 否 | `"verified"` |

字段之间还有以下约束：

- `collected_at` 和 `verified_at` 不能晚于 `last_checked_at`。
- `verified_at = "unknown"` 只能用于 `transcription_status` 为 `unverified` 或 `source_only` 的资料。
- `source_status = "body_verified"` 时，`verified_at` 必须等于 `last_checked_at`，`transcription_status` 不能是 `unverified`。
- `source_status` 为 `unavailable` 或 `changed_unverified` 时，`verified_at` 不能等于 `last_checked_at`。
- `asset_urls` 中的本地路径和正文中的本地链接必须指向资料根目录内的现有文件，大小写必须精确，否则 Linux 部署会失效。
- `source_url`、标题、`page_type` 与页面产品编号的组合不能重复。

### 状态取值

`source_status` 的定义见 [`_maintenance/README.md`](_maintenance/README.md)：

| 取值 | 含义 | MCP 处理 |
| --- | --- | --- |
| `body_verified` | 本次检查已核验该文档所述可读正文，图片和附件另列覆盖范围 | 可作为回答依据 |
| `metadata_unchanged` | 目录元数据与旧记录一致，正文未重新核验 | 沿用此前的核验结果，不按未核验处理 |
| `unavailable` | 正文访问失败或页面仅返回访问限制 | 视为未核验 |
| `changed_unverified` | 发现新增或变化，正文尚未取得或完成核验 | 视为未核验 |

缺失或未知的核验状态按未核验处理。未核验条目保留来源链接，MCP 的文本和结构化结果均隐藏正文与摘要。

`transcription_status` 的取值：

| 取值 | 当前用法 | MCP 处理 |
| --- | --- | --- |
| `not_required` | 正文为可直接读取的文字，不需要转录 | 可作为回答依据 |
| `verified` | 正文转录已核验，当前用于图片版使用说明 | 可作为回答依据 |
| `unverified` | 正文未取得或转录未核验，例如微信专辑条目 | 视为未核验 |
| `source_only` | 收录原始入口和可验证的元数据，用于纯视频及壁纸资源 | 不按未核验处理 |

`image_transcription_status` 当前使用 `verified`（图片文字已视觉核验）、`partial`（部分新闻图片只有部分可读）、`unverified`（图片未核验）、`not_required`（目录页，无需图片转录）和 `no_knowledge`（图片已检查，但没有可转录的知识）。MCP 只把它原样返回为 `imageTranscriptionStatus`，不用于判断资料是否未核验。

### page_type 取值

| `page_type` | 所在位置 |
| --- | --- |
| `catalog` | 各一级分类的 `index.md` 和 `Products/GraphicsCards/index.md` |
| `product_series` | `Products/GraphicsCards` 下各系列的 `index.md` |
| `product_detail` | `Products/GraphicsCards` 下各系列的产品页 |
| `driver_catalog`、`driver_entry` | `ServiceSupport/DriverDownload` |
| `technical_support_catalog`、`technical_support_article` | `ServiceSupport/TechnicalSupport` |
| `user_manual` | `ServiceSupport/UserManual` |
| `warranty_policy` | `ServiceSupport/WarrantyPolicy` |
| `wallpaper_catalog`、`wallpaper` | `ServiceSupport/Wallpapers` |
| `smart_qa_entry` | `ServiceSupport/SmartQA` |
| `news_catalog`、`news_article` | `SocialMedia/ProductNews` |
| `product_review_catalog`、`product_review_entry` | `SocialMedia/ProductReviews` |
| `product_video_catalog`、`product_video_entry` | `SocialMedia/ProductVideos` |
| `community_service` | `SocialMedia/CommunityService` |
| `official_channels` | `SocialMedia/OfficialChannels.md` |
| `partner_stores` | `SalesNetwork/PartnerStores` |
| `distributor_contacts` | `SalesNetwork/DistributorService` |
| `about` | `AboutVASTARMOR/About` |
| `brand_vision` | `AboutVASTARMOR/BrandVision` |
| `website_terms` | `AboutVASTARMOR/Terms` |

MCP 对部分类型有专门处理：

- `product_detail` 和 `driver_entry` 只从标题和“产品编号”“型号”等显式字段识别型号，正文中提到的其他 SKU 不会成为该页身份。
- `product_detail` 返回时使用内容视图，省略“参数附件核验”“介绍图片与核验范围”“来源与检查状态”等核验记录。资料文件本身保留这些章节，query 含“附件”“核验”“校验”或“sha”时 MCP 返回完整正文。
- `catalog`、`product_series` 和以 `_catalog` 结尾的目录页在分类概览中优先返回，在普通检索中降低排序。

## 本轮核验范围

官网产品、驱动、新闻、质保、销售和品牌页面的可读 HTML 正文已逐页采集。参数下载附件与介绍图片的核验范围分别记在对应产品及附件清单中。HTML 正文已核验不表示图片中的全部文字也已核验。

微信评测、视频、技术支持三本专辑的分页目录分别完整取得 45、43、11 个条目。评测和视频共用 10 篇文章，三专辑共 89 篇独立文章，另有 1 篇社群文章。90 篇中，44 篇可引用图文，46 篇提供视频页面元数据。可从技术支持正文查找花屏、掉驱动、黑屏和显卡安装的步骤。评测数字见对应文章的测试条件和原始图表。专辑中仅含视频的条目收录标题、发布日期和来源，有可见附文的页面另行记录附文。

驱动字段按官网所列操作系统分别保留。本轮未下载大型驱动安装包，页面版本与包内实际内容并未等同核验。原有 62 个 SKU 的驱动数字版本集合未发现变化，另补入 3 个新 SKU 的驱动卡片。

## 已知来源特性

以下差异来自官网本身，资料按原样保留，不在 Markdown 中改写或互换。MCP 工具描述已向模型说明这些情况。

- [隐私条款](AboutVASTARMOR/Terms/PrivacyClause.md)页面的正文实际是使用条款，[使用条款](AboutVASTARMOR/Terms/UseClause.md)页面的正文实际是隐私政策。两页开头的“来源标题与正文主题差异”章节记录了这一点，回答时按正文主题区分。
- [关于瀚铠](AboutVASTARMOR/About/index.md)与[品牌愿景](AboutVASTARMOR/BrandVision/index.md)除一级标题外正文相同，引用其中一页即可。
- 驱动卡片记录的是瀚铠驱动下载页在采集当日显示的版本、更新时间和文件大小，属于带日期的快照，没有核验安装包。回答时写明版本和采集日期，并引导用户到 AMD 官方支持入口确认当前版本。
- [VST3D01](Products/GraphicsCards/eGPU-Dock/VST3D01.md) 是 eGPU Dock 外置显卡扩展坞，不是显卡。它没有驱动卡片，官网“产品参数”按钮链接为空，没有独立参数附件，参数来自网页规格表。产品页保留了官网驱动区的 AMD 入口，但该区没有说明这是扩展坞的独立驱动。
- [合作店铺](SalesNetwork/PartnerStores/index.md)中有两个拼多多店铺的官网链接 `mall_id` 为空，无法据此定位店铺，资料保留了原始链接。
- 资料不含实时价格、库存和促销信息。新闻中的起售价等表述只代表发布当时的官网说法。

## 维护与来源

- [`_maintenance/source-manifest.json`](_maintenance/source-manifest.json)：本轮来源与资料身份清单。
- [`_maintenance/manual-downloads.json`](_maintenance/manual-downloads.json)：尚需补齐的图文或资源、已有证据和具体缺口。
- [`_maintenance/source-conflicts.json`](_maintenance/source-conflicts.json)：官网内部、目标链接和附件身份的差异。
- [`_maintenance/parameter-source-differences.json`](_maintenance/parameter-source-differences.json)：按产品比对官网网页参数与官方 xlsx 参数附件。文件包含列匹配规则、汇总统计和逐字段比对结果，比对状态包括 `equivalent`、`equivalent_list_punctuation`、`dimension_order_difference` 和 `qualifier_difference`。
- [`_maintenance/README.md`](_maintenance/README.md)：核验状态定义、覆盖统计和证据边界。

维护清单位于分类目录之外，不作为 MCP 回答的事实资料检索。抓取脚本和原始调研缓存位于工作临时目录，不作为长期同步程序交付。

## 图片与附件最终覆盖

图片检查范围为 791 次产品介绍图引用、28 张新闻正文图、1 张双语说明书，以及 19 个首页横幅、标志和二维码 URL（20 次引用）。合计 466 个图片 URL、840 次引用、439 个独立内容，均已实际视觉检查。

- 286 个内容的可读知识已核验，137 个内容无独立可转录知识，16 张新闻包装图片部分可读。16 张均保留实际已读内容和无法辨认的小字或遮挡范围，不是全部未读。
- 66 个产品的 791 次介绍图引用、391 个独立内容全部核验，没有未决产品介绍图。OCR 420 个内容、1003 个帧或分块只作为候选稿，不等同于视觉核验。
- 14 款壁纸的 42 个文件已按像素尺寸复核，按钮标注与文件尺寸的差异见各壁纸页面。独立外观轮播照片、纯壁纸与装饰背景未作为额外产品参数依据，上述数量不表示全站所有图片。照片外观不用于推断电气、性能、系统或接口参数。
- 39 份原始参数表共 482072 字节，按完整 SKU 与单元格核验。另保留 18 张必要产品原图共 17480925 字节及原有 6115855 字节说明书，完整可读图片文字保留来源 URL 与 SHA256。

R9700 显存示例图中的模型标签按原图保留“2503 08”，不按模型常识改为“Q8”。28/27/24/17GB 是图中示例值，未扩展为所有任务的固定显存需求。

新闻包装图中的遮挡和小字、参数附件的型号冲突、失效的驱动入口和缺少编号的店铺链接，分别记录于手动下载清单和来源差异清单。问答可引用同页已核实的内容。

# vastarmorai-mcp-materials 资料服务

## 0. 运行方式

vastarmorai 0.25.0 随附 Materials MCP 0.10.0。资料服务与其他已配置的 MCP 实例、llama-server 和同源网关一起由 vastarmorai 启动和停止。源码版和安装版默认使用同一份 `H/config/vastarmorai.json`，其中 `H` 表示数据根目录。启动器生成本次运行的内部 MCP 配置，无需手工保持两份配置一致。

内置资料服务只读访问当前部署的 `H/data/<配置路径摘要>/materials.sqlite3`。同一配置的多个内置实例共享这份数据库。首次启动从项目随附的核验资料离线初始化，之后由后台管理资料库。显式指定的自定义资料目录和独立启动的 MCP 继续使用目录索引，详见第 2 节。

Linux 独立启动时优先读取 `~/.config/vastarmorai/vastarmorai.conf`，仅在文件不存在时使用环境变量 `VASTARMORAI_HOME` 或平台默认目录。Windows 仍使用环境变量或平台默认目录。

如需使用其他配置，启动和管理命令均加 `--RuntimeConfig FILE`，选择当前根目录中已登记的配置。外部或未登记的文件不能直接使用。要将开发数据与日常数据分开，请先按[环境变量手册](../../docs/environment.md)设置独立的根目录，再初始化配置。

公开 MCP 路径为 `/vastarmorai-mcp-materials/mcp`。浏览器从 [https://chat.vastarmorai.com/](https://chat.vastarmorai.com/) 访问时，托管 MCP 自动使用同源地址，不会请求浏览者自己的 localhost。

`vastarmorai` 源码根目录的开发环境统一使用 `.venv`，Python 为 3.14 系列。MCP 子项目位于 `src/vastarmorai-mcp-materials`，内部 Python 包名为 `vastarmorai_mcp_materials`。安装、运行和打包命令见 [开发指南](../../docs/development.md)。服务启动过程中不安装第三方依赖。

## 1. 工具与回答约束

### 1.1 工具与路由

下表五个工具分别检索官网资料的五个一级分类。使用内置数据库时另有 `get_knowledge_info` 查询后台录入资料，见[录入资料与预览](#18-录入资料与预览)。表中“改用”一列与各工具 description 的【不要使用】段落一致。

| MCP 工具 | 中文 title | 资料目录 | 适合的问题 | 不要使用时改用 |
| --- | --- | --- | --- | --- |
| `get_products_info` | 瀚铠产品资料查询 | `Products`：`GraphicsCards` 下的 SuperAlloy、Alloy、StarrySky、Explorer、Radeon-AI-PRO、eGPU-Dock 系列目录和产品页 | 型号与系列目录、参数规格、尺寸、接口、电源、显存与颜色版本、型号对比、eGPU Dock 扩展坞 VST3D01 | 驱动、说明书、质保、故障、壁纸、智能问答改用 `get_service_support_info`。新闻、评测、视频、微信微博、服务热线改用 `get_social_media_info`。购买渠道改用 `get_sales_network_info`。品牌与条款改用 `get_about_vastarmor_info` |
| `get_service_support_info` | 瀚铠服务支持查询（驱动、说明书、质保、故障） | `ServiceSupport`：DriverDownload、UserManual、WarrantyPolicy、TechnicalSupport、Wallpapers、SmartQA | 驱动下载与版本、安装卸载、说明书、质保送修、掉驱动黑屏花屏等故障、支架安装、壁纸、智能问答入口“智能小瀚” | 只问参数改用 `get_products_info`。新闻、评测、视频、微信微博改用 `get_social_media_info`。购买渠道改用 `get_sales_network_info`。品牌与条款改用 `get_about_vastarmor_info` |
| `get_social_media_info` | 瀚铠新闻评测与官方渠道查询 | `SocialMedia`：ProductNews、ProductReviews、ProductVideos、CommunityService 和 `OfficialChannels.md` | 产品新闻与新品发布、评测和视频链接、社群入口、官方微信微博、服务热线 | 驱动、安装、质保、故障改用 `get_service_support_info`。参数以 `get_products_info` 为准，不用新闻或评测标题代替规格。购买渠道改用 `get_sales_network_info`。品牌与条款改用 `get_about_vastarmor_info` |
| `get_sales_network_info` | 瀚铠购买渠道与经销商查询 | `SalesNetwork`：PartnerStores、DistributorService | 京东、天猫、拼多多、抖音店铺链接，各省市经销商联系方式 | 参数改用 `get_products_info`。售后质保改用 `get_service_support_info`。官方热线和微信微博改用 `get_social_media_info`。品牌与条款改用 `get_about_vastarmor_info` |
| `get_about_vastarmor_info` | 瀚铠品牌与官网条款查询 | `AboutVASTARMOR`：About、BrandVision、Terms | 品牌介绍、愿景与使命、官网隐私条款与使用条款 | 参数改用 `get_products_info`。驱动售后改用 `get_service_support_info`。新闻、评测和微信微博改用 `get_social_media_info`。购买渠道改用 `get_sales_network_info` |

官网新增的公开栏目、子栏目和文章按所属分类进入对应工具。独立顶级栏目及其下级内容由 `get_about_vastarmor_info` 检索。可查询栏目名、文章标题或正文关键词。列表页只说明目录及入口，单页与文章提供已核验正文。资料撤回时，引用该条目的目录也会暂停提供正文。通用栏目不能代替产品详情、驱动下载、质保政策等对应业务页面。

路由时还要注意以下资料特性，工具描述也向模型说明了这些内容：

- 资料不含实时价格、库存和促销信息。被问到价格时只能说明资料没有该信息，并提供店铺链接。新闻中的起售价只代表发布当时的官网说法。
- “显卡坞”“外接显卡盒”等明确指向显卡扩展坞的问法，按扩展坞产品资料核对。保留指定的型号和其他条件，不将显卡驱动或质保条款套用于扩展坞。只说“盒子”无法确定产品类别。
- 客服热线号码只用 `get_social_media_info` 核对官网页脚。询问电话接听时段时，用 `get_service_support_info` 查“售后咨询时间”，核对显卡政策适用范围及完整咨询时间。审核通知时限、节假日安排、门店和经销商的值班时间需另有依据。
- 同时询问咨询时间和送保流程时，检查 `evidenceScopes` 中 `consultation_hours` 和 `warranty` 各自的 `returned`。两者可以引用同一页。若篇幅只够返回完整时段，送保流程仍缺证据，需另问。扩展坞和普通显卡共用客服问题时，请分别写明所问产品，显卡政策不能作为扩展坞的送保依据。
- 同一主题涉及不同联系方时还要核对分项 `query`。例如询问“经销商的工作时间和客服电话，另问官网客服接听时间”，显卡政策只支持官网公布的咨询时段。问门店电话时不提供官网总机。如需同时确认两者，请注明各自的名称。
- 屏幕出现彩块、色块或彩条属于花屏排查线索。回退驱动后症状消失也不能据此确诊。仅提供回退结果时，请补充原始异常现象。
- 驱动卡片是带日期的官网页面快照，回答时写明版本号和 `collectedAt`。需要最新适用记录时核对瀚铠当前驱动页，AMD 页面仅用于补充软件发布信息。
- 正文未核验的技术文章、微信评测和社群条目可提供标题、日期和原始链接。纯视频还可提供来源页标注的发布账号和播放器时长。
- 官网条款的路径、标题和正文主题可能不一致。按已核验正文回答，并附上实际使用的页面地址。

### 1.2 工具元数据

下文第 1.2 至 1.7 节说明官网工具。工具 title、description、参数描述、server instructions，以及结果中的 `answerGuidance`、`message` 和 `recoveryHints` 都是中文。字段名、枚举值以及 `RESPONSE CONTRACT`、`SAFE_ANSWER` 标记保留英文。

- description：开头一句说明用途，随后是【覆盖内容】【适合使用】【不要使用】【query 写法】段落。服务支持工具另有【驱动版本】段落，社交媒体、销售网络和品牌工具另有【注意】段落。末尾统一附加共享的【回答规则】。
- server instructions：说明瀚铠是 VASTARMOR 的中文品牌名，包含按问题类型选择工具的路由表、价格提示和八条常规回答规则。
- annotations：`readOnlyHint=true`、`destructiveHint=false`、`idempotentHint=true`、`openWorldHint=false`，`annotations.title` 与工具 `title` 相同。
- `query`：字符串，默认空字符串，inputSchema 中 `maxLength` 为 4096。中文参数描述带有本工具的 query 示例。
- `limit`：取 1 到 `maxLimit` 的整数或 null，默认 null，即使用 `defaultLimit`。上下限写在 inputSchema 中，描述里的上限和默认值也按当前配置生成。默认配置下 `limit: 0` 或 `limit: 11` 在执行检索前就被拒绝，返回 `isError=true` 的工具错误。
- outputSchema：由 `src/vastarmorai_mcp_materials/contract.py` 中的 `SearchResponse`、`SearchResultItem` 和 `EvidenceScope` 模型生成，三者都允许额外字段。调用时 SDK 用 `SearchResponse` 校验 `structuredContent`，不符合时整次调用变为工具错误。修改 `materials.py` 的返回字段时必须同步修改 `contract.py`。

### 1.3 查询与检索

五个工具都接受 `query` 和可选 `limit`。query 为空，或只请求资料目录（例如“产品目录”）时返回分类概览，结果按目录顺序排列，不代表相关度。默认返回 5 条，最多 10 条，单条正文默认限制 6000 字符，合计默认限制 24000 字符。资料服务项的 `settings` 中的四个限制字段可调整这些值，截断结果通过 `truncated` 标记。

官网 PNG 图表中的核准记录归入原页面对应的分类工具。按显卡、卡数、模型、量化、负载和指标查询。结果以 `sourceUrl` 指向官网页面，在摘录中列出附件序号、原件位置、原生记录号和核验日期。记录号从 1 开始，保留原始顺序，不能按筛选后的列表重新编号。缺少审核依据、记录摘要不符或同条件读数冲突时不采用相应读数。

查询最多包含 4096 个字符、1024 个不同检索词和 16 个去重后的子问题或型号分组。超出字符上限的请求由 inputSchema 拒绝。检索词或分组超限时返回中文错误，括号内保留 `tokens` 或 `segments` 关键词，调用方应精简或拆分 query。同一实例的官网与录入工具共用检索并发额度。受管服务随嵌入模型槽数调整，独立运行或未取得有效槽数时默认同时处理 4 个检索任务。磁盘扫描和评分在工作线程中执行。长文优先返回与问题相关的段落，不能把截断片段视为完整原文。

完整产品编号和显卡型号作为身份约束，支持空格、紧凑和连字符等价写法。型号不存在时不把其他型号作为对应产品返回。检索前统一别名：使用说明书、使用手册、说明书、手册都按“使用说明”处理，保修按“质保”处理。支持问题按驱动、手册、安装、质保和故障主题选择资料，来源地址、资产文件名和采集日期不作为型号匹配依据。

多主题支持查询同时命中已核验和未核验的必要主题时，在应用 `limit` 和正文字符预算前，先安排已核验主题的最佳匹配，再安排未核验主题的最佳匹配。各组保留原有顺序，单主题相关度排序和 `evidenceScopes` 的主题顺序不变。

比较多个产品时，按各自对象核对型号、系列、LP、PRO、ULTRA、升级版、显存容量、颜色和产品编号。模型占用的显存与显卡自身容量分开处理，GB/s 等带宽单位不作为容量。驱动记录缺少身份属性时，仅通过唯一的完整 SKU 从对应产品资料补充，`identitySourceUrls` 返回该属性的产品页来源。这种关联不表示已核验驱动安装包。

带有 `applies_to = "graphics_cards"` 的服务资料面向显卡，避免把通用指南正文里的举例型号当作适用条件。VST3D01 扩展坞的保修范围须向官方确认。查询新品时，社交媒体工具按新闻发布日期从新到旧排列，未知日期排在最后。新闻日期不能证明最新在售状态。

V7 部署配置默认开启 `materialsSync.hybrid`。内置实例使用 `embeddingServer` 指定的本地 GGUF 嵌入模型，默认选用 Qwen3-VL-Embedding-8B 的 Q8_0 权重和投影。`embeddingServer.device` 默认为 `gpu`，主模型就绪后按逐卡显存余量加载全部或部分嵌入层。无法安全分配时回退 CPU，也可直接选择 `cpu`。切换设备或混合检索开关后需重启整套服务。

服务在启动时探测向量维度。更换 INI 时自动读取同名的 `.embedding.json`，按其中的模板编码查询、正文和图片。文字与图片按各自门槛筛选，省略图片门槛时沿用文字门槛。索引就绪后，适用的自然语言查询会融合语义和关键词排名。明确的产品编号、型号、驱动系统、目录和多目标查询保留原有约束。只有核验后可引用的文字和符合条件的画面参与向量索引。官网索引不完整、模型不匹配、服务进程身份变化或请求超时时，回到常规检索。自定义目录仍使用文件检索。详见[混合检索与模型验证](../../docs/materials-retrieval.md)。

只有实际请求嵌入模型时才计入前台嵌入需求。官网语义检索的预算为 250 毫秒，录入资料为 450 毫秒，模型排队、必要的再次查询和评分共用原截止时间。受管 MCP 的 `mcp_semantic` 日志区分跳过、超时、回退及完成评分，并分别记录通过相似度门槛的数量和最终返回条数。

### 1.4 返回字段

`structuredContent` 始终是完整的检索结果对象。顶层字段如下：

| 字段 | 出现条件 | 说明 |
| --- | --- | --- |
| `answerGuidance` | 始终 | 中文回答指引。有可用正文时先简答，再展开细节并附来源。说明概览目录顺序、混合支持查询的已核验证据优先顺序或其他查询的首条匹配。按需提示驱动快照、`identitySourceUrls`、`sourceStatus`、正文限制、省略章节和工作负载显存 |
| `status` | 始终 | 有资料错误时为 `partial`，无错误且有结果时为 `ok`，无错误且无结果时为 `no_results` |
| `category` | 始终 | 工具对应的一级分类，例如 `Products` |
| `query` | 始终 | 调用时传入的原始 query |
| `results` | 始终 | 结果数组，可能为空 |
| `truncated` | 始终 | 有匹配结果因 `limit` 未返回，或正文因单条或合计字符预算被截断时为 `true` |
| `responseMode` | 只有元数据或正文证据不完整且有结果时 | `metadata_only`、`partial_evidence` 或 `source_unverified`，见 1.6 |
| `safeAnswer` | `responseMode=source_unverified` 时 | 唯一允许的完整回答，先列可参考的来源再说明正文限制 |
| `candidateSkus` | 存在需要区分的产品版本时 | 候选产品编号，不能据此断定用户持有某一版本 |
| `clarification` | 需要确认产品编号、操作系统或故障阶段等信息时 | 可追问的一个问题。已从对话获知时不重复追问 |
| `nextStep` | 需要进一步核对资料、指导申请或转人工等情形 | 下一步处理建议，受证据范围约束 |
| `evidenceScopes` | 多目标对比、多主题查询或证据受限时 | 按型号或主题列出的证据状态，字段见下文 |
| `message` | 普通检索结果为空时 | 中文说明。query 指定了型号或产品编号时提示资料中没有匹配内容、不要用其他型号替代，否则提示本分类没有找到匹配资料 |
| `recoveryHints` | 普通检索无结果且允许重试时 | 按顺序列出建议。缺少用户条件时先追问。资料未覆盖时先联网核对官方来源，其他提示可帮助校正关键词、型号写法和工具分类 |
| `materialsVersion` | 使用数据库检索时 | 本次结果使用的资料版本号 |
| `materialsEpoch` | 使用数据库检索时 | 当前资料库的修订序号。切版或证据限制变化时会更新。多次查询的修订不同，应重新查询需要合并的证据 |
| `warnings` | 目录资料错误或官网暂时无法复核时 | 目录诊断最多 10 条，不含内部堆栈。数据库检索只提示本次返回资料的复核限制及上次核验日期 |

`results` 中每条结果的字段如下：

| 字段 | 出现条件 | 说明 |
| --- | --- | --- |
| `title` | 始终 | front matter 的 `title`，缺失时取第一个一级标题或文件名。数据库中已知变化且未核验的来源统一显示为“待核验资料” |
| `sourceUrl` | 始终 | 默认取 front matter 的 `source_url`，已核验的评测原刊例外见 1.6 |
| `relativePath` | 始终 | 资料逻辑路径。待核验的变更可能涉及文件名中的旧产品编号，这类资料返回分类下的 `_restricted/摘要.md` 标识，供结果和主题关联 |
| `pageType` | 始终 | `page_type`，缺失时为 `unknown` |
| `column`、`columnKind` | 已核验的官网通用栏目或文章 | `column` 为栏目名。`site_column` 另有 `columnKind`，`list` 表示列表目录，`page` 表示单页正文。`site_article` 为栏目文章 |
| `collectedAt`、`verifiedAt` | 始终 | 采集和核验日期，缺失时为 `unknown`。内置资料复核通过但正文没有变化时可更新核验日期，保留采集日期 |
| `historicalNoteVerifiedAt` | 已核验店铺或质保资料保留带日期的外部附注时 | 外部店铺或送保表单附注的核验日期。引用时注明当时所见，与官网入口的 `verifiedAt` 分开说明 |
| `transcriptionStatus` | 始终 | `transcription_status`，缺失时为 `unknown` |
| `bodyStatus`、`publishedDate`、`publisher`、`durationSeconds` | 视频仅收录元数据时 | `bodyStatus=metadata_only`，此时 `content` 和 `excerpt` 为空。按来源页记录返回发布日期、发布账号及播放器标示的秒数，缺少的字段省略 |
| `publishedDate`、`publishedDateSourceUrl` | 官网新闻、通用栏目或微信图文有可核验发布日期时 | `publishedDate` 为标注的发布日期。微信分享与原刊不同时，`publishedDateSourceUrl` 标明分享日期的出处，`sourceUrl` 指向实际引用的原刊 |
| `excerpt` | 始终 | 用于定位的约 360 字符的片段，正文未核验时为空 |
| `content` | 始终 | 已核验的正文受单条和合计字符预算限制，正文未核验时为空。长文截取与问题最相关的连续段落，截断处带省略号。产品页使用 1.7 的内容视图 |
| `score` | 始终 | 相关度分数，保留 3 位小数。概览结果为 0 |
| `relatedUrls` | 始终 | `related_urls` 数组，可能为空 |
| `identitySourceUrls` | 驱动卡片从产品页补充属性时 | 通过唯一完整 SKU 补充显存容量、颜色或 GPU 属性的产品页链接，不能证明驱动安装包 |
| `lastCheckedAt`、`sourceStatus`、`imageTranscriptionStatus` | front matter 有对应字段时 | `last_checked_at`、`source_status`、`image_transcription_status` 原值 |
| `coverageNotes` | 已核验正文或仅收录元数据的视频有 `coverage_notes` 时 | 恒为字符串数组。资料中写成单个字符串时转为单元素数组 |
| `omittedSections` | 产品页内容视图省略了章节时 | 被省略的 `##` 章节标题数组，这些章节不能作为回答依据 |

`evidenceScopes` 中每项的字段如下：

| 字段 | 出现条件 | 说明 |
| --- | --- | --- |
| `topic` | 始终 | 主题标识，例如 `driver`、`warranty`、`manual`、`install`、`uninstall`、`bracket_install`、`drop_driver`、`artifacts`、`no_display`、`stutter`、`lighting`。多个主题用逗号连接，没有支持主题时为 `requested_source` |
| `query` | 始终 | 该主题对应的规范化查询文本，最长 256 字符 |
| `status` | 始终 | `verified`、`unverified`、`metadata_only` 或 `no_results` |
| `returned` | 始终 | 对应目标的内容是否实际返回。所问规格留空、没有对应系统的驱动记录、截断后缺少目标片段时为 `false`。来源页出现在 `results` 中只说明找到了该页 |
| `candidateSkus` | 该目标有多种候选版本时 | 与当前目标对应的产品编号 |
| `title`、`sourceUrl`、`relativePath`、`relatedUrls` | 找到匹配资料时 | 该主题最佳匹配资料的信息 |
| `publishedDate`、`publisher`、`durationSeconds` | 最佳匹配是仅收录元数据的视频且相应信息已记录时 | 视频发布日期、发布账号和播放器标示的秒数 |

服务支持类查询按驱动、质保、使用说明、安装和故障等主题逐项评估。比较多款产品时逐项报告证据，即使全部命中也返回 `evidenceScopes`。没有任何结果时，只有两个以上必要主题才返回该字段，每项都是 `no_results`。

### 1.5 RESPONSE CONTRACT 文本格式

工具结果的 `content` 只有一段文本，格式由 `responseMode` 决定：

| 情况 | 文本内容 |
| --- | --- |
| 没有 `responseMode` | 只有结果对象的 JSON |
| `partial_evidence` | 第一行 `RESPONSE CONTRACT: partial_evidence`，第二行要求先简答有依据的主题，再给细节、来源和未覆盖主题的限制，空一行后是完整 JSON |
| `metadata_only` | 第一行 `RESPONSE CONTRACT: metadata_only`，第二行限定回答只能使用视频元数据，空一行后是完整 JSON |
| `source_unverified` | 第一行 `RESPONSE CONTRACT: source_unverified`，第二行是中文回答约束，空一行后是 `SAFE_ANSWER:` 和 `safeAnswer` 原文，不附 JSON |

`source_unverified` 的文本示例：

```text
RESPONSE CONTRACT: source_unverified
回答约束：下方 SAFE_ANSWER 是本次唯一允许的完整回答。请原样输出，不得补充事实、参数、步骤、其他工具结果或常识。

SAFE_ANSWER:
可先参考《显卡故障排查文章》：[原始页面](https://example.com/article)。

这些资料的正文尚未核验，暂不能引用其中的具体事实、参数或处理步骤。
```

所有情况下 `structuredContent` 都包含本次输出字段。自 0.2.0 起，两种通道都隐藏未核验的正文及摘要，包括与已核验资料混合的结果。来源链接和核验状态仍可用。

### 1.6 核验规则与回答约束

每轮重新调用对应工具。追问时可沿用用户已经提供的型号和条件，事实依据取本轮实际返回的内容。先简短回答问题，再展开细节，并附上实际使用的精确来源链接。例如，用户报告屏幕出现色块或游戏画面有彩条时，可检索花屏专文，先给可尝试的排查步骤，再说明适用条件。

**官网当前公开的对应业务页面优先。** 规格以完整 SKU 的产品详情为准，新闻、评测标题和相近型号不能补齐参数。驱动按瀚铠下载页的产品编号和操作系统核对版本、日期及入口。AMD 发布的软件版本应另列来源。送修依据现行质保政策，申请表单的历史说明只适用于当时的表单。若不同页面存在冲突，说明出处与适用条件，无法确认的争议字段暂不作答。

同一篇微信资料可以关联多个专辑，按本轮有效归属参与社群媒体或服务支持查询。入口核验、正文核验和历史附注可能有不同日期。仅更新入口不能证明原文已复核。遇到访问限制时，引用仍然有效的历史资料须保留原核验日期，并说明无法确认当前状态。

资料满足以下任一条件即视为未核验：

- `transcription_status` 缺失、未知或为 `unverified`。标为 `source_only` 的资料仅保留下文明确支持的壁纸与视频元数据用途。
- `source_status` 缺失、未知或为 `unavailable`、`changed_unverified`。

`metadata_unchanged` 表示本轮没有重新核验正文。普通正文须有有效的 `verified_at` 日期（YYYY-MM-DD）才能沿用此前的核验结果。日期缺失或非法时按未核验处理。维护者可查证原始记录后补录实际核验日期，无法查证时须重新核对正文，不得用目录检查日期代替。仅收录元数据的视频和壁纸仍按各自规则处理。

结果中出现 `metadata_unchanged`、`unavailable` 或 `changed_unverified` 时，answerGuidance 会提醒区分 `lastCheckedAt` 与 `verifiedAt`，并遵循 `sourceStatus` 和 `coverageNotes`。单独的图片转录状态不能证明一篇正文可以引用。

同步任务发现来源已变化但无法确认新版内容时，内置实例将该资料限制为来源提示。旧标题、正文、摘要、关联链接和视频元数据均不进入回答。若只是网络故障，仍可引用此前已核验的正文，同时说明上次核验日期和本次未能复核的限制。

评测以同题原创原刊补录且已核验正文时，若资料页标有 HTTPS 的 `content_source_url`，MCP 在 `sourceUrl` 返回实际引用的原刊，并在 `relatedUrls` 保留微信地址。原刊的复核不代表微信转载版已核对。

独立产品视频、视频教程和确认仅为视频的评测，可从 front matter 的 `source_only`、`metadata_unchanged`、`not_required` 三项状态识别为 `bodyStatus=metadata_only`。这不影响使用 `source_only` 的壁纸。仅有视频元数据时使用 `responseMode=metadata_only`。查询来源、发布账号或播放时长时可按返回字段直接回答，并给出精确链接。资料可在 front matter 中设置 `published_date`、`publisher`、`duration_seconds`，已有条目也可从正文的发布日期、发布署名和播放器时长记录读取。询问视频步骤、评测数据或讲解时，先给来源，再说明不收录视频内容。不以其他视频或通用手册替代指定教程。未指定视频的一般步骤问题仍可用对应且已核验的正文。

有随文活动说明或图文的产品视频页可以返回已核对的网页正文，供回答截止时间、奖品等问题。若用户询问片中帧率、画面或讲解，而该页文字没有给出相应信息，回答引用该视频链接并说明这一点。其他评测中的帧率只能归属于相应评测。

如果结果为 `responseMode=source_unverified`，原样输出 `safeAnswer`。它先提供可参考的来源，再说明正文限制。没有来源链接时如实说明，不编造链接，也不拼接其他资料或常识推断步骤。技术支持问题优先使用支持工具，需要核对风扇温控启停等具体规格时使用产品工具。

`responseMode=partial_evidence` 表示本次只有部分主题取得可引用的正文。原因包括资料状态不同，或结果数量与长度上限使部分已核验正文未能返回。`evidenceScopes` 分别记录主题、来源、证据状态及匹配资料是否已返回。先回答 `status=verified` 且 `returned=true` 的主题。针对视频发布信息或时长，可以直接引用对应主题实际返回的元数据。对已核验但未返回的其他主题，可以单独检索。其余主题按实际情况说明限制及可用来源。必要主题中没有 `verified`、但有未核验资料时，使用 `source_unverified` 回答约束。

核验限制针对问题实际需要的证据。无关的未核验候选不会否决独立已核验的手册或政策，但不能借通用手册推断尚未核验的故障专文内容。

缺少关键用户条件时先追问。资料未收录、型号缺失、资料服务不可用或需要最新信息时，在回答规则允许的范围内用 `web_search` 检索并用 `web_open` 核对官方原文。已知准确网址时可直接打开。多项比较只补缺失项，分开注明本地与联网证据。仍无可靠来源时说明限制，提供官方人工渠道。受限回答始终优先，不能使用外部摘要、旧会话或模型记忆补回受限正文。

```mermaid
flowchart TD
    A[用户咨询] --> D{缺少影响判断的条件}
    D -->|是| E[只追问一个关键问题]
    D -->|否| F[按型号和主题核对资料]
    F --> G{是否有受限回答}
    G -->|是| H[遵守正文与元数据限制]
    G -->|否| I{资料是否充分且满足时效}
    I -->|是| J[分项回答并给出来源]
    I -->|否或服务离线| K[联网核实官方原文]
    K -->|核实成功| J
    K -->|无法核实| L[说明限制并提供人工交接摘要]
```

三类客服场景都沿用现有对话，不在 MCP 保存会话。

- 质保与送修先核对地区、产品类别、销售日期及除外条件。区分审核时限、到货期限、维修时间和各方向运费。上传限制冲突须同时说明。仅提供官方申请入口和材料指导，不代办、不承诺资格、不虚构进度。
- 选型时逐个型号比较已返回的证据，存在影响结论的版本差异时再确认完整编号。核对装机空间时一起检查尺寸、挡片、供电接口、建议电源及机箱实测空间。
- 驱动和排障先区分开机、进入系统后或高负载等阶段，再结合系统、近期变化和已做过的检查。每轮追问一个影响判断的问题，或给出一个有依据且可逆的检查步骤。

需要核对当前信息时，在回答模式允许的前提下用已有 `web_open` 或 `web_search` 查看瀚铠官网或 AMD 官方页面。无法核对时注明快照时间和适用限制。需要人工处理时提供官方入口，按产品型号、现象、发生阶段、已尝试操作、结果和下一步整理可复制的摘要。只使用对话已有信息，未提供的项目明确标注。

### 1.7 产品页内容视图

`page_type = "product_detail"` 的产品页末尾有较长的核验记录。为了把字符预算留给规格和介绍，返回的 `content` 和 `excerpt` 使用内容视图：

- 省略三个 `##` 章节：参数附件核验、介绍图片与核验范围、来源与检查状态。其中的 `### 网页与附件的差异` 和 `### 概览字段的记法差异` 小节保留，它们记录了尺寸轴序等真实注意事项。
- 删除以“原图 SHA-256：”开头的行、只有“官网原图”或“核验附件”图片链接的行，以及句中附带的原图 SHA-256 片段。
- 数据库中的显卡驱动只查询官方下载页对应的 `driver_entry`。产品详情里的重复驱动区不参与检索，查询附件时也不会重新显示。自定义目录仍在每个产品编号都有驱动卡片时才省略 `## 驱动下载`。
- 被省略的 `##` 章节标题列入 `omittedSections`，answerGuidance 同时说明省略情况。省略了驱动下载时，answerGuidance 提示改用 `get_service_support_info` 查询驱动版本。
- query 中含有“附件”“参数表”“xls”“核验”“校验”“sha”或独立的“Excel”时可检索完整核验记录，大小写不限，不带 `omittedSections`。资料的核验状态和驱动来源限制仍然有效。
- 查询附件新增字段时，在 query 中保留完整 SKU、“参数表”和字段名。单个型号可以同时问多个表内新增字段，例如“AH-R970032SVCSBR 参数表 灯效 TBP”。保留各列完整名称，允许在同一查询中使用含空格的表头，如“AH-R970032SVCSBR 参数表 Infinity Cache 和 TBP”。每项都要核对来源、型号和返回的原始单元格。若答复中提示来自官网参数表，请保留这项来源说明。
- 同一规格同时出现在网页和附件时，明确查询参数表需要同时返回网页值和对应单元格。例如查询“AH-R970032SVCSBR 参数表 基础频率”时，须保留频率上限的限定词。概览和完整规格可有单位空格差异，若数量、单位或范围无法核对，结果标为证据不全。
- 查询某一列的原文时，保留完整产品编号和原表头。例如“AH-R970032SVCSBR 参数附件里的基础频率原文是什么”和“AH-R970032SVCSBR 参数附件 核验 基础频率 原文”均核对同一单元格。只有明确对应一个表头时，才把“核验”和“原文”作为提问用语。表头本身含有这些字样时，按实际列名核对。
- 任一字段缺失、与网页冲突或对应行未完整返回时，不能据此确认整组。需要区分哪些字段有依据时，按字段分别查询。普通查询中省略附件记录不表示原表缺少这些字段。
- 产品页超过单条字符上限时，查询参数附件优先保留核验章节。要求完整核验记录时，只有该章节完整返回才算命中。多个型号连续比较不同字段时，每个型号与字段分别核对，同一来源正文只列一次。
- 更新后若只有产品图片 ZIP 暂时未能复查，仍会显示缺件提示。本轮已核验的产品页、参数表与归档摘要一致时，可单独引用表内已核准的有效值。空值和占位符不能当作实测值，缺件提示也不代表已核验图片。
- 介绍图片转录或官网首页介绍失效时，独立核验过的表格字段仍可引用。要求同轮重新核对产品页、下载地址和文件摘要，并与核验记录中的归档路径一致。该规则不恢复失效的介绍内容。字段撤销、来源冲突和参数附件本身失效时仍会限制引用。
- 如果介绍图片失效且待核验的规格只有风扇直径，仍可逐项确认本次网页与参数表一致的其他规格，例如基础频率和风扇温控启停。该情形下，风扇直径、只在附件出现的字段及无法区分型号的记录均不能通过参数表确认。
- 同时询问失效和有效字段时，按各主题的核验与返回状态判断可引用范围。要求参数表原文时，拆分后的每项仍须有对应的附件单元格。仅提供 GPU 型号时可先找出产品编号，若有多个匹配版本先确认编号，再用该编号和原字段名查询参数表。
- 参数名可包含完整的英文别名，如“基础频率 Base Clock”。同一字段的中英双写只核对一个单元格。附件新增字段仍须写出原表头，例如“总板功耗（TBP）”明确指定了 TBP。单问“功耗”、TDP 或额外询问未记录的价格均不能用 TBP 代答。不同字段须逐项核对。
- 仅查参数表下载链接时，可以用 GPU 型号定位页面。核对实际返回的官网链接与产品下载项，未返回的链接不能引用。如果同时要求完整核验记录，还需要返回包含限定条件的完整章节。
- 评分、型号识别和规格字段提取仍使用符合引用条件的完整正文，内容视图只影响返回的 `content` 和 `excerpt`。

### 1.8 录入资料与预览

受管内置实例另注册 **查询录入资料和性能测试**（`get_knowledge_info`）。自定义目录和独立启动的 MCP 不注册此工具。询问录入的测试环境、显卡实测、吞吐量或图表时使用它。官网参数、图表记录或服务政策另查对应官网工具。

- `query` 传入本次问题，保留型号、卡数、量化、测试条件、单位和比较对象。可选 `limit` 沿用实例上限。明确要求复查时，查询以“核对原件”开头。核读范围见 `answerGuidance` 指明的结果序号，从 1 开始，只覆盖该项返回的原文事实或测试记录，不包含附加的画面观察。未明确确认核读成功时，只说明已返回的记载。
- `contract.py` 的 `KnowledgeResponse` 限定 `category=Knowledge`、`source=后台录入资料`、`status`（`ok` 或 `no_results`）、`materialsVersion`、`materialsEpoch`、`results`、`truncated` 和 `answerGuidance`。每条 `KnowledgeResult` 只有 `content`。按本轮返回的内容作答，注明来自后台录入资料。不得补造原件地址、路径、文件名或内部编号。
- Markdown 表格按原行核对表头与相应的列。图表查询要区分测试分组、输入和生成长度、上下文、并发、卡数与量化。
- 录入原句、表格行、图表原生记录和两来源新增的模型事实均须有逐项核准依据。只对使用中版本的[可引用部分](../../docs/materials-retrieval.md#哪些内容能进入检索)匹配、排序、生成向量和统计测量。私有摘要、整段未核原文和示例不得补证。即时核读按问题筛选至多 32 条文字事实，以原始编号及内容摘要校验位置，受限和未准内容不能经同帧其他片段返回。
- 图向量、原图即时核读和预览都要核查当前画面的整图与分块许可。待审、已拒绝或许可失效时不发送原图，也不使用已有图向量。独立核准且安全的文字和测试记录仍可按条件检索。
- 若本轮有符合条件的预览，工具的 `_meta["vastarmorai/previews"]` 附上版本 1 清单。受管客户端通过同一连接的 `resources/read` 读取。整图和分块审核、事实有效范围与当前库修订都须匹配。没有预览时仍可按有效文字作答。参见[相关资料的显示条件](../../docs/materials-retrieval.md#回答中的相关资料)。

## 2. 资料格式与热更新

### 2.1 内置资料数据库

内置配置由监管器负责初始化、更新和发布。MCP 只读取已登记数据库中的文档和检索数据，图片和附件原件可在后台查看。官网自动更新默认关闭，开启后默认每天北京时间 03:00 执行。官网同步和后台录入共用[工作台](../../docs/materials-sync.md#从工作台开始)和一套版本，保留各自的来源与审批依据。后台主模型的[四项推理设置](../../docs/materials-sync.md#调整资料理解的推理强度)只用于处理资料。MCP 查询不触发后台自动核准。

在管理后台的 **资料库 → 官网资料 → 采集设置** 调整[官网采集参数](../../docs/materials-sync.md#官网请求如何限速)。新模板的均衡档每秒最多发起 4 次请求、同时最多 8 个。V7 配置中未设置的参数沿用保守档的值，速率和并发上限分别为每秒 2 次和 4 个。资料任务结束后保存，下一轮检查、更新或外链补采生效。采集参数不影响 MCP 工具的查询并发或返回条数。

后台“已核验”按文档状态计数。“可引用”使用与 MCP 相同的快照检查，扣除失效证据和依赖它的目录，单列仅元数据的结果。图片识别草稿不参与检索。新转录的文字和表格行必须有对应位置的独立复核凭据才可人工批准。已确认的文字需经过版本发布，关联原件、身份或有效范围变化后应重新核验。

后台 **资料库 → 版本与备份** 按创建时间从新到旧排列版本，版本名使用北京时间 `YYYY-MM-DD-HH-MM-SS`。默认浏览最新版本，MCP 读取标记为“使用中”的版本，结果里的 `materialsVersion` 仍为内部数字编号。可导出所选版本或完整库。每次导出得到一个 SQLite 文件，不包含可重建的向量缓存。跨机迁移时使用导出文件，保留已发布的撤销和可迁移限制，排除批次回执、本机审核缓存和凭据。画面需在目标机重新审核。替换目标库前须停服备份。不要用随附资料覆盖已有数据库。

每个受管实例在后台预加载候选版本，监管器两轮确认就绪后原子切换活动版本。数据库模式的内部健康检查额外返回当前 `materialsVersion` 和已预加载的 `materialsPrepared`，没有就绪候选时后者为 `null`。资料限制变化、正文快照尚未重建完成时，健康检查立即返回 `degraded` 和上次加载的文档数，两个版本号均为 `null`。新检索开始与返回前均会核对活动版本和资料限制。如果检索中发生变化，使用新快照重试一次。无法确认当前状态时不再返回旧内容。原始目录缺失不会影响已经迁入的资料库。

### 2.2 自定义目录和 Markdown 格式

自定义资料根目录由根配置中资料服务项的 `settings.root` 指定，相对路径从受管配置所在目录解析。子项目附带的独立配置使用相对于本目录的 `../vastarmorai-materials`。文件必须放在上表的五个一级分类下。

MCP 只索引五个一级分类目录及其子目录中的 `*.md` 文件。资料根目录的 `README.md`、`_maintenance` 目录，以及分类目录中的 xlsx 参数表、图片等非 Markdown 文件都不参与检索。目录与工具的对应关系、字段含义、`page_type` 清单和已知来源特性见 官方资料库的 `README.md`。

Markdown 按 UTF-8 读取，允许带 BOM。front matter 从文件第一行的 `+++` 开始，到下一个单独的 `+++` 行结束，内容按 TOML 解析：

```markdown
+++
title = "示例标题"
source_url = "https://www.vastarmor.com/example/"
section = "Products"
page_type = "product_detail"
collected_at = "2026-11-16"
verified_at = "2026-11-16"
last_checked_at = "2026-11-16"
source_status = "body_verified"
language = "zh-CN"
related_urls = []
asset_urls = []
transcription_status = "not_required"
image_transcription_status = "verified"
coverage_notes = ["已核验本页 HTML 正文。", "介绍图片已完成视觉核验。"]
+++

# 示例标题

正文内容。
```

资料测试 `tests/test_material_corpus.py` 对正式资料执行以下检查，运行时另行检查检索用元数据的类型及核验状态：

- 必填字段：`title`、`source_url`、`section`、`page_type`、`collected_at`、`verified_at`、`language`、`related_urls`、`asset_urls`、`transcription_status`、`last_checked_at`、`source_status`、`coverage_notes`。
- `source_status` 只能是 `body_verified`、`metadata_unchanged`、`unavailable` 或 `changed_unverified`。
- `transcription_status` 只能是 `not_required`、`verified`、`unverified` 或 `source_only`。
- `section` 必须与所在一级目录相同，`language` 必须为 `zh-CN`，`coverage_notes` 不能为空。
- `image_transcription_status` 为可选字段，测试不检查取值。当前资料使用 `verified`、`partial`、`unverified`、`not_required` 和 `no_knowledge`。

不含 front matter 的 Markdown 也能被 MCP 检索，标题取第一个一级标题或文件名，但缺少核验状态时不返回正文与摘要。为了让回答具有可点击的来源，正式资料应填写可核验的 `source_url`。采集日期与核验日期应反映实际行为，不把历史记录当成当前版本事实。

目录模式的每次检索及其日志诊断共享一次目录扫描和同一份索引快照。读取期间文件变化时再读一次，仍不稳定则隔离该文档并在之后重新检查。索引在检索和健康检查时比较文件变化，新增、修改和移除资料无需重启服务。修改资料后重新调用对应工具，核对返回的来源、正文和日期。

扫描或解析失败的文档会跳过，MCP 日志记录相对路径、原始错误消息和格式化异常链堆栈，仅在诊断变化时重新记录。工具结果的 `warnings` 返回诊断摘要，不包含内部堆栈。权限和 I/O 故障使健康状态降级，恢复后重新索引。正常删除和越出资料根目录的链接文件不作为解析错误。

| 资料状态 | MCP 健康响应 | 启动器判断 |
| --- | --- | --- |
| 至少一份有效文档，无解析错误 | HTTP 200，`ok` | 可继续启动 |
| 有有效文档，也有解析失败 | HTTP 200，`degraded` | 可用，需排查资料错误 |
| 没有任何有效文档 | HTTP 503，`unavailable` | 该实例未就绪，监管器记录启动失败并继续启动其他组件 |

## 3. 传输、网关与来源校验

资料 MCP 的内部监听端口默认从 31813 开始，在配置允许的范围内向上寻找可用端口。它使用带会话的 Streamable HTTP，支持 SSE 响应。客户端可通过默认网关的稳定地址 `http://127.0.0.1:31810/vastarmorai-mcp-materials/mcp` 连接。

由启动器管理时，MCP 配置与运行发现文件保存在本次实例的 `H/state/<配置路径摘要>/<运行 ID>/` 中。独立启动 MCP 时，可选的 `--runtime-file` 只能指向 `H/state/standalone/` 内尚不存在的文件。同名文件已存在时启动会失败，请为每个实例选择不同文件名。

启动器从 `publicUrl` 派生允许来源，并加入本机网关地址。网关和 MCP 均校验来源，不要通过放开全部 Origin 解决配置错误。请求体大小、并发 MCP 请求数和上游超时由根配置 `gateway` 管理。

`maxConcurrentMcpRequests` 限制 POST 调用，`maxConcurrentMcpStreams` 独立限制 GET/SSE，二者默认均为 16。DELETE 使用独立的 4 个关闭请求额度，事件流不会挤占工具调用和会话关闭通道。`requestBodyTimeoutSeconds` 默认 30 秒，限制客户端正文总读取时间，超时返回 408 并释放额度。会话在 `mcpServers[].sessionIdleTimeoutSeconds` 指定时间内没有新请求时回收，默认 1800 秒，客户端之后需要重新初始化。

GET、POST、DELETE 各有与额度对应的有限 HTTP 连接池，llama 转发使用独立连接池。正常 DELETE 后还会清除锁定 SDK 1.29 遗留的已终止会话记录。此兼容适配集中在服务端一处，未来升级 SDK 时需复核 DELETE、活动会话、SSE 和空闲回收测试。

网关在根 HTML 中注入托管 MCP 设置，支持 gzip HTML，修正注入后的编码和长度信息。根 HTML 不透传条件缓存头，避免上游 304 使页面绕过注入。网关提供已构建的聊天静态资源，并向模型服务转发聊天请求。

网关 `/sw.js` 用于迁移当前作用域已确认的旧 UI 预缓存。导航请求使用网络，必要时自动重新加载页面一次。它不主动删除聊天 IndexedDB、用户 localStorage 或其他缓存。已有浏览器在完成 worker 更新前可能短暂显示旧页面，不应把首次响应仍旧视为迁移必然失败。

## 4. 版本与日志

MCP 握手、健康响应和运行信息都包含服务版本。资料 MCP 独立维护自身版本，根项目统一生成发行包和冻结包元数据。依赖变动后请核对锁文件、测试和打包结果。

Windows 在当前版本的程序目录执行以下命令查看 MCP 日志。

```powershell
.\vastarmorai-cli.exe --Logs --Role vastarmorai-mcp-materials
.\vastarmorai-cli.exe --Logs --Role vastarmorai-mcp-materials --Follow
```

Linux 安装版使用 `vastarmorai-cli` 加相同参数。从源码查看时，Windows 使用 `.\vastarmorai-dev.ps1`，Linux 使用 `./vastarmorai-dev.sh`，参数同上。

如需查看其他已登记配置的日志，请使用与启动时相同的数据根目录和 `--RuntimeConfig FILE`。

MCP 诊断包含工具名、耗时、结果数量、索引状态和资料解析错误。MCP 和网关异常事件保留错误码、阶段、原始 `errorMessage` 和完整异常链堆栈，网关中关联请求的事件还保留请求 ID。同一异常传播经过多层时只记录一份完整堆栈。正常断连、取消和停止不新增故障堆栈。

受管服务开启调试日志时，SSE 传输层仍只保留警告及以上级别，避免逐块记录工具正文和预览引用。排查断连时，按请求时间区分主动取消、会话失效和服务停止。取消一项查询或预览后，同一会话应能继续查询。会话已过期时需要重新初始化，不能把旧会话的 404 当成资料没有命中。

日志不做脱敏。应用不主动采集工具查询原文、完整返回正文、聊天正文、请求头或局部变量，异常消息中已有的信息原样保留。HTTP 错误响应与 MCP 对外诊断摘要保持独立，不将日志堆栈返回给调用者。`supervisor` 日志用于定位启动和就绪失败，`gateway` 日志用于定位 Origin、代理、请求限制及上游连接错误。

日志固定写入 `H/state/logs/<运行 ID>/`。通过运行配置中的 `logging` 设置级别、轮转和保留时间。默认每文件 10 MiB、5 份备份、历史运行保留 30 天，停止服务不会立即清除日志。

`logging.level` 可选 `INFO` 或 `DEBUG`。子进程 stdout/stderr 原样转存，两种级别都会保留子进程输出的错误与多行堆栈。

## 5. 测试与排错

按 [开发指南](../../docs/development.md) 在源码根目录完成初始化和双前端构建后，Windows 运行以下命令。

```powershell
.\vastarmorai-dev.ps1 --Test
```

Ubuntu 使用 `./vastarmorai-dev.sh --Test`。验证入口使用根 `.venv`，一并运行启动器与 MCP 测试，并在结束后清理隔离的临时测试目录，不启动真实模型。测试覆盖五个官网工具与录入工具、资料检索和热更新、响应限制、来源引用、空资料库、错误资料、协议和网关行为。真实浏览器中的模型工具调用仍需在完整服务启动后验证。

排错时按以下顺序检查。

1. 运行 `--Doctor`，确认配置合法，查看路径检查与网关监听信息。端口已有监听时会显示 `INFO`，需进一步确认占用程序。
2. 运行 `--Status`，确认各个已启用的 MCP 和网关运行状态。
3. 查看 `vastarmorai-mcp-materials` 日志，检查有效文档数量、工具调用错误及 front matter 解析错误。
4. 若浏览器 MCP 连接失败，再查看 `gateway` 日志和请求的 `Origin`。
5. 若工具结果正常但模型没有调用工具，检查页面的托管 MCP 是否启用、当前模型是否支持工具调用，并区分资料结果与模型生成行为。

测试启动的服务必须在结束后停止，临时资料和运行目录必须清理。排错所需日志与真实资料分开保存，避免删除尚未确认退出的实例归属记录。

内置资料库的备份、回退和跨机复制见[官网资料同步、备份与恢复](../../docs/materials-sync.md)。自定义目录更新前保留需要恢复的原文件。工具结果异常时先回退对应资料，再重新调用工具确认索引已更新。若升级程序后异常，按 [主程序使用指南](../../README.md) 停止实例并恢复同一版本的程序和配置，不用删除聊天数据库或整份资料目录排错。

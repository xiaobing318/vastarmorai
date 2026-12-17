# 本轮资料维护记录

基线批次检查日期为 2026-11-16。2026-11-20 复核了五个分类。逐篇复核日期和证据见来源清单。维护清单不参与 MCP 检索。

2026-12-17 抽查了[产品目录](https://www.vastarmor.com.cn/vga/)、[产品新闻](https://www.vastarmor.com.cn/news/)、[驱动下载](https://www.vastarmor.com.cn/download/)、[质保政策](https://www.vastarmor.com.cn/policy/)及其个人送保申请入口。抽查覆盖目录中的 68 个产品编号、新闻首条日期、驱动入口、显卡质保与送修条件。送保表单的图片上传区域与注意事项仍分别标注 2 MB 和 10 MB，未上传文件或提交申请。

此次目录跳转和表单冲突见 `source-conflicts.json`。表单的 `source_sha256` 沿用 `hash_captured_at` 对应的历史采集记录。原始采集地址、全文核验日期和附件摘要均按原批次保留。部分微信页面触发访问验证，未据此更新任何正文核验日期。

90 个微信条目中，44 个有可引用图文，46 个纯视频提供原始入口和页面元数据。35 篇图文评测共核对 914 个图位，涉及 878 个不同的图片地址。文章待办已结清。另有 22 项资源缺口，涉及图片小字、附件和空链接，详见 `manual-downloads.json` 的 `resources`。

## 状态定义

- `body_verified`：本次检查已核验该文档所述可读正文，图片和附件另列覆盖范围。
- `metadata_unchanged`：目录元数据与旧记录一致，正文未重新核验。
- `unavailable`：正文访问失败或页面仅返回访问限制。
- `changed_unverified`：发现新增或变化，正文尚未取得或完成核验。

`last_checked_at` 是最近尝试日期。`verified_at` 只有在相应正文核验完成时更新。新发现而正文不可读的条目使用 `unknown`。历史未核验微信条目保留原日期并注明该日期不能证明正文已核验。

## 微信逐篇复核

- 微信分享卡使用 `wechat_page_type = "publisher_share"`，以 `source_url` 记录分享卡，以 `content_source_url` 记录原刊。MCP 引用承载正文和测试数据的原刊。若微信本身有独立正文，但因访问限制只能核对同篇原刊，也可使用 `content_source_url`，并在清单保留微信版的具体待办。

- 实际复核后，可在 `source-manifest.json` 的 `wechat.articles` 对应记录添加 `checked_at`（`YYYY-MM-DD`）。资料页的 `last_checked_at` 与该日期一致，对应待办仍存在时也使用该日期。顶层 `checked_at` 记录基线批次。非微信资料复核的日期可记在相应资料页或资源记录中。不要为这类补录刷新整个批次的日期。
- 已核验并写入正文的文字和图片摘录可以作为参考。仅当有可引用内容时，来源清单的 `body_status`、`source_status` 和资料页的 `source_status` 才写 `body_verified`。这不表示整篇文章或全部媒体已核验。纯文字摘录用 `transcription_status = "not_required"`，收录经人工复核的图片转录则用 `verified`。在正文和 `coverage_notes` 里说明实际收录范围。不把封面、视频外壳或验证码当作正文。
- 对纯视频页面记录实际可见的标题、发布账号、日期、原始链接和播放器时长。清单用 `body_status = "metadata_only"`、`source_status = "metadata_unchanged"`，资料页用 `transcription_status = "source_only"`。页面另附可引用的图文时，单独核对并写入正文，明确区分视频和附文。视频的画面和语音不在本次收录范围。
- `manual-downloads.json` 按文章维护未补齐的文字或图片，即使已经有部分正文。`missing` 不要求下载视频或字幕。若复核后确认原文只有视频，按元数据条目结清。`failure_reason` 记录缺口或访问限制。`image_transcription_status` 为 `partial` 或 `unverified` 时保留图片待办，`verified`、`not_required` 和 `no_knowledge` 时不留图片待办。
- 所有类别均已覆盖或确认不适用时，从 `items` 移除该文章。增删待办时同步更新 `counts.total` 和 `counts.new_or_changed`。`resources` 是单独的资源清单，不随文章正文的待办变动。

## 已建立的来源覆盖

官网及旧来源候选共 205 个 URL，本轮 111 个返回 HTTP 200，94 个返回 404。200 中有 3 个导航占位空页，不能视为正文。站点地图中的失效数字路径保留在来源清单，不用旧别名替代当前产品身份。直接官方外链另检查 14 个 URL，未递归扩展外部站点。

手册与页脚的 5 处二维码另解出 3 个独立目标。官网目标可读，微信目标仅返回动态外壳，微博目标进入访客系统外壳。二维码目标已解码不表示目标站正文已核验。

66 产品、65 驱动、12 新闻、14 壁纸条目及 42 分辨率资源、13 行经销商、11 店铺入口已结构化。微信三专辑完整分页为 45/43/11，90 篇独立文章（含社群）在基线批次均遇到验证码，当时有 5 篇新增评测列为优先。当前正文覆盖和剩余待办以清单为准。

图片和参数附件的最终下载、候选转录、视觉核验与正文覆盖数量以 source-manifest.json 中各自的证据状态为准。任何下载成功都不等同完成知识核验。

## 文件

- `source-manifest.json`：来源身份、产品 SKU、按系统驱动、正文与附件覆盖。
- `manual-downloads.json`：按文章记录未覆盖的正文或媒体、前后元数据和失败原因。
- `source-conflicts.json`：官网自身的页面主题、店铺名称、空链接和附件身份差异。

本次采集脚本和 HTML 缓存未作为项目工具加入仓库。资料可以通过原 URL、最近检查日期和内容 hash 复核。

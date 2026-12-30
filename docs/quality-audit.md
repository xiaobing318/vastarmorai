# 0.25.0 质量审计与回归入口

0.25.0 的嵌入模型、双角色观测和 MCP 实例管理以 `ec787ab` 为比较基准。0.24.1 的主模型实时观测以 `348325a5` 为比较基准。0.24.0 的全仓审计使用 `66a6c17d`。以下是复查方法和回归入口，各轮结果以对应源码和安装包的实测记录为准。

在准备好项目环境后，从仓库根目录运行下列命令。跟踪清单按提交记录文件职责、处理决定和关联检查，不包含尚未提交的修改。

```bash
umask 077
mkdir -p build/validation
.venv/bin/python -IB tests/repository_inventory.py --base ec787ab \
  --revision "$(git rev-parse HEAD)" --out build/validation/tracked.jsonl
.venv/bin/python -IB tests/validation_report.py --reports build/validation --summary
```

| 核查对象 | 检查重点 | 回归入口 |
| --- | --- | --- |
| V7 入口和嵌入模型 | 旧配置拒绝、同名检索模板、逐卡显存余量、进程回收、图文门槛与检索质量 | `test_launcher_config.py`、`test_embedding_model.py`、`test_embedding_placement.py`、`test_embedding_runtime.py`、[显存复测](development.md#受管嵌入服务)、[固定样本复测](materials-retrieval.md#从源码复测) |
| MCP Servers | 实例状态、自动恢复次数、启停和保存互斥、修订冲突、注销及失效密钥清理 | `test_admin.py`、`test_admin_settings.py`、`settings.test.ts` |
| 监管器与资源监控 | 多页面共享采样、实时吞吐与原生结算分离、缺测与真实零值、休眠、请求摘要及 MCP 恢复预算 | `test_resource_monitor.py`、`test_resource_models.py`、`test_mcp_recovery.py` |
| 后台录入 | 隔离转换、位置绑定、隐藏内容及跨机封存 | `test_conversion_sandbox.py`、`test_knowledge_motion.py`、`test_manual_office.py` |
| 审核与权限 | 负向限制优先、完整回执、在途撤销、迁入后保留待核状态 | `test_review_priority.py`、`test_review_ledger.py`、`test_download_safety.py`、`test_knowledge_review_transfer.py` |
| 跨机迁入 | 版本、停服互斥、备份和回滚、同一原件跨版拒绝及独立证据 | `test_import_materials.py`、`test_veto_layout.py` |
| 环境与校准 | 配置、实际工作进程、归属、回收与发布条件 | `test_model_presets.py`、`test_knowledge_live.py`、`test_materials_installed_isolation.py` |

1. 按[开发指南](development.md#1-从检出到测试)准备项目、指定 Google Chrome 并运行 `--BuildUi`、`--Test`、`--Build` 和 `--VerifyPackage`。分别记录外部 Chrome、非浏览器桌面逻辑、解包后的冻结程序和原生安装验证。跳过项不得算作通过。
2. 仓库测试使用即时准备的最小输入，验证解析、取证、审核、索引和发布规则。隔离应用上的真实资料验证单独记录，见[同一批原件的模型对照](development.md#同一批原件的模型对照)。处理成功、证据可用和回答正确分别判断。
3. 在同一提交上完成两端构建和单版、整库双向迁入。只向对端传送在作业中创建的最小测试库及摘要，保留真实官网、模型和运行记录在隔离测试机上。确认原件、画面、已核准观点和限制，再核对源目录移除后的 MCP 引用。

## 标准业务场景与回归入口

应用断言只检查受控输入下的协议、状态、数据与资源回收。测试模块从 `tests/fixtures/`、领域辅助文件或各 MCP 自己的测试辅助模块取得共享对象。`test_collection.py` 检查测试模块是否错误地依赖其他待收集模块。真实模型的输出与耗时单独评估。

| 编号 | 场景与核对点 | 主要入口 |
| --- | --- | --- |
| T01 | 初始化、重复启动、运行身份 | `test_lifecycle.py` |
| T02 | 独立资料服务、并发读者和查询隔离 | `test_lifecycle.py`、`test_materials_reader_consistency.py` |
| T03 | A → B → A、旧代次拒绝和索引切换 | `test_materials_reader_consistency.py`、`test_materials_repository.py` |
| T04 | 官网手动更新、未变化与失败回放 | `test_materials_engine.py` |
| T05 | 定时、错过补跑、重复任务 | `test_materials_scheduler.py` |
| T06 | 任务阶段、进度计数和刷新 | `test_materials_scheduler.py`、`knowledge.test.ts` |
| T07 | 推理档位与实际请求参数 | `test_reasoning_policy.py`、`test_vision_stages.py` |
| T08 | 切换推理策略、排除迟到结果 | `test_vision_policy_wave.py` |
| T09 | 资料集、文本、图片、表格和附件 | `test_knowledge_admin.py`、`test_knowledge_files.py`、`test_manual_sheet_formats.py` |
| T10 | 替换、删除、旧引用 | `test_knowledge_intake.py`、`test_knowledge_removal.py` |
| T11 | 撤销、撤下与跨版本限制 | `test_knowledge_batch.py`、`test_knowledge_restricted_replacement.py` |
| T12 | 补核预算、搁置、证据和决定权限 | `test_review_retry.py`、`test_review_paging.py`、`test_review_priority.py` |
| T13 | 单版和整库导出、下载中断 | `test_materials_admin.py` |
| T14 | 空库迁入、备份替换 | `test_import_materials.py` |
| T15 | 迁入失败、回滚、重启 | `test_import_materials.py`、`test_veto_layout.py` |
| T16 | 流式生成取消、归档与连接释放 | `test_gateway.py`、`test_ordinary_stop.py` |
| T17 | 工具等待、停止和任务终态 | `test_ordinary_stop.py`、`task-activity.test.mjs` |
| T18 | 发布时停服、回执与重启 | `test_supervisor_shutdown.py`、`test_materials_scheduler.py`、`test_knowledge_receipt.py` |
| T19 | 异常退出、冷却试探与主动停止 | `test_mcp_recovery.py` |
| T20 | 两个管理会话并发提交和修订冲突 | `test_admin.py`、`test_review_paging.py` |
| T21 | 资源监视精度、落盘、降级、实时吞吐与活动上下文 | `test_resource_monitor.py`、`test_resource_store.py`、`tests.resource_stress`、[主模型实时观测](development.md#主模型实时观测) |
| T22 | 仓库外运行、空格和中文路径 | `test_dev_commands.py`、`test_launcher_config.py` |
| T23 | 中断、进程树、临时文件与锁 | `test_temporary_workspace.py`、`test_lifecycle.py`、`test_parallel_runner.py` |
| T24 | 搜索降级、网关超时和断流 | `test_gateway_health.py`、`test_gateway.py`、Websearch 的 `test_paid_fallback.py` |

**拆分依据**　网关的模型转发、MCP 与中继复用一个断连监听和流清理模块 `gateway_stream.py`，避免各自管理上游释放和槽位归还。监管器由 `supervisor_shutdown.py` 协调排空，避免多个停止动作重复消耗同一预算。监视偏好、探测、历史调度和存储分别由 `resource_settings.py`、`resource_host.py`、`resource_monitor.py` 和 `resource_store.py` 处理。官网与录入共用独立补核流程，来源各自负责原件与权限复验。

**保留边界**　采集器保留原件准备与发布顺序。官网理解和后台录入沿用各自的持久断点与发布回执，检索规则继续由 Materials MCP 统一解释。会话归档的分片接纳、封存与恢复保留现有事务。检查这些区域时，优先通过行为测试发现需要调整的逻辑，不按文件长度拆分。

## 历史记录与旧样本

下文保留 0.22.1 及之前版本的实测条件和问题。旧版模型、构建选项和记录只供追溯，当前验收按上面的 0.25.0 入口执行。

0.22.1 实测基线为 `33d25970`。每轮结果以对应候选的测试记录为准。离线用例、替身服务、隔离冻结程序、原生安装、真实模型和界面操作分别取证。

## 用真实资料定位问题

1. 在隔离配置里记录官网更新的发现、成功、变更待核和未完成数。抽查产品详情、参数表、驱动和新闻原文，确认实际引用的来源。网络未完成项单列。
2. 按[复测录入资料](materials-sync.md#复测录入资料)核对原始行号、图内记录和证据位置。以获准公开的内容检查实际工具输出。
3. 分别保存初筛、理解、独立复核、发布、MCP 查询和最终回答的结果。若已核准事实在查询时丢失，先用同一份已发布数据复现。模型未确认或误读时，核查输入是否完整、原件位置是否正确、输出约定是否清晰。证据充足但生成回答有误时，在模型表现中单列。
4. 用 `test_knowledge_markdown.py`、`test_knowledge_conditions.py`、`test_knowledge_live.py`、`test_product_content_view.py` 和 `test_search_regressions.py` 复查相同类别的正例与反例。隔离夹具只验证处理逻辑，不能替代实机核准率或回答正确率。

## 怎样复查同一候选

先记录源码及未提交文件清单、依赖锁和两套前端摘要、构建批次、DEB 版本及 SHA-256。修复后重新核对指纹，保留首败和原始运行条件，在新候选上重跑受影响的用例和主流程。结果分为通过、失败、未执行和条件不足。不同包、模型或轮次的证据不能拼成一次通过。

| 复查项 | 需要核对的证据 | 回归入口 |
| --- | --- | --- |
| 双来源同件 | 同一文字、图片、PDF、表格分别走官网与录入。原件及顺序一致时比对解析结果、原始页帧和实际输入，核准与限制按各自来源核对。 | `test_pipeline_assessment.py`、`test_pipeline_review.py`、`test_materials_model_inputs.py` |
| 初筛与判空 | 区分正常结束但正文格式无效的 SSE 响应和传输中断。另测低档误判、浅色扫描、无投影、单档、第三轮附加确认和确认前重启。有效位置误跳、重复计次均须为零，核对真正发送的图文。 | `test_pipeline_assessment.py`、`test_summary_policy.py`、`test_official_attempts.py` |
| 新事实独立复核 | 在原件足以支持时允许同义异文。相同文字误配对象或条件、读数冲突、漏答、无肯定结论均不得自动批准。含制表符的表格按条件跨批查反证。单独验证人工否决和安全限制。 | `test_pipeline_review.py`、`test_pipeline_decisions.py`、`test_review_safety.py`、`test_review_overlap.py` |
| 官网转录与图表 | 仅有 OCR 或 XLSX 原始候选时可拒绝、不可批准。查同一位置的 `verify` 复核记录及安全限制。用所属官网工具按条件查询获准记录，核对页面出处和原序号，确认录入工具未混入该记录。 | `test_materials_reviews.py`、`test_official_attachments.py`、`test_official_batch_review.py` |
| 部分核准与撤销 | 同图不同记录、像素与记录冲突、同文异行、首行拒绝、中间核准、末行待核及跨批续审。按原始编号及摘要对照排序、向量、即时核读、预览和实际问答。撤销、重读、迁入后复测。另查超过 32 条文字时是否能核读末行。 | `test_pipeline_recovery.py`、`test_evidence_projection.py`、`test_knowledge_projection_verify.py`、`test_knowledge_vectors.py`、`test_knowledge_previews.py` |
| 画面使用范围 | 即使已提取事实全部获准，缺投影、长句或表格行未覆盖、独立审图待定或被拒、许可失效时，原图核读和图像嵌入均不得发出，旧图向量不得参与排序。另验单独核准的安全文字和记录仍可查。 | `test_pixel_access.py`、`test_pipeline_recovery.py`、`test_knowledge_verify.py` |
| 四项推理设置 | 分阶段核对可选、保存、生效和实际出站值。逐项切档、改回、换模、仅改上下文、同效和保存失败都要区分在途请求与已完成副本。在第二批复核时只改理解档，检查第一批决定及请求次数。仅改变前三项不得触发公开重审。 | `test_reasoning_policy.py`、`test_vision_policy_save.py`、`test_vision_policy_wave.py`、`test_preview_policy.py` |
| 工作台与并发 | 中英文、键盘、输入法、宽窄屏。测试超时、迟到、失联和双管理员写入。核对任务号、批次凭据、草稿、冲突提示与历史只读边界。 | `ui/admin/tests/`、`test_knowledge_batch_details.py`、`test_materials_admin.py`、`tests/chrome_smoke.py` |
| 发布与恢复 | 两个内置实例、两轮预载、提交前后故障、回执核销、短锁、磁盘不足和掉线。测试只留一版、A → B → A、整批补偿及两种迁入。检查完整性和外键，禁止重复提交、过期写和越权。 | `test_materials_repository.py`、`test_materials_scheduler.py`、`test_knowledge_receipt.py`、`test_knowledge_transfer.py` |
| 运行归属与完全退出 | 区分关窗保活、普通退出和维护等待。覆盖持续心跳、工具待确认、旧任务重放与迟到完成。核实时限、旧进程死亡、重启运行号、未完成标记、已完成归档和断点。 | `test_ordinary_stop.py`、`test_lifecycle.py`、[启停与故障恢复](development.md#资料库启停与故障恢复) |
| 候选安装与升级 | 核对版本、依赖、相对链接、隔离路径、同版维修、卸载保留、重装恢复和专属数据根清理。另演练临时高版本全量与差异更新、损坏回退一次、取消不重试及失败恢复。 | `test_environment_docs.py`、`test_build_contract.py`、`test_preview_upgrade.py`、`test_upgrade_download.py`、[隔离验包](development.md#隔离验包) |
| 强制终止后回收 | 终止隔离验收进程，核对独立监视与下一轮启动时的恢复。已核实的占用或删除失败必须报错。认领记录、已改名目录、原目录和回环端口分别核验。 | `test_materials_resources.py`、`test_temporary_workspace.py` |

### 环境和执行顺序

1. **构建**　先核对项目 Node.js 24、锁定聊天源码、Python 3.14 和 `dev`、`build` 两组依赖。按[开发入口](development.md#1-从检出到测试)运行 `--Setup`、`--Check`、`--BuildUi --SkipBrowser`、`RUN_LARGE_ARCHIVE_TEST=1 ./vastarmorai-dev.sh --Test`、`--Build --SkipBrowser`，最后带包路径和可信摘要运行 `--VerifyPackage`。主项目与两个 MCP、两套前端、冻结 Qt 分项列出。跳过的外部浏览器、未执行的 Windows 及双平台发行流程单独列为未验。
2. **隔离**　复用 `temporary_workspace`、`isolated_settings` 和 `materials_installed`。独立 HOME、XDG、固定配置路径、`VASTARMORAI_HOME`、临时凭据和动态回环地址。初始化前在子进程核对实际路径、目录身份和归属。核实 MCP 清单、`publicUrl`、网关与管理端口，关闭定时外采和跨域代理。同源重启遇端口占用即停止该轮。回环直连，不修改系统代理。
3. **界面与官网**　官网场景用本地回放，外部工具用受控响应。0.22.0 这一轮的浏览器操作仅限 Codex 内置浏览器查看公开 R9700 产品页、附件入口和隔离 WebUI。不登录官网后台，不向公开问答发送请求。另测应用内 Qt，区分模拟输入事件和系统输入法实测。
4. **模型与时延**　在同一安装候选上分时运行各模型。分别记录实际预设、运行时、上下文和嵌入配置。每次只启动一个隔离实例。
5. **在途切档**　记录触发时的处理阶段。核对旧请求的丢弃和释放、同位置新请求及最终决定。没有覆盖到的时机单列。另见[抢占测量](development.md#后台推理校准与验收)。
6. **停止与清理**　在问答、后台推理和切版期间分别正常停服，再启动并确认运行号已变化。核对进程树、端口、锁、临时库、导出与凭据的回收。分别验证异常、超时和中断路径。

## 可以复现的测试问题

| 复现条件 | 基线行为和影响 | 调整与回归 |
|---|---|---|
| 从另一目录用隔离模式运行 `tests/test_materials_latency.py` | 收集时无法导入 `scripts.linux_package`，尚未执行测试就失败 | `pyproject.toml` 的 pytest 路径相对配置文件解析。冷启动用例从带空格和中文的独立副本外运行 |
| 直接运行 pytest，在收集期读取用户目录，或进程在创建临时文件后被终止 | 原有逐例夹具到执行阶段才生效。直接运行产生的临时目录缺少可供下次运行核验的归属记录 | `conftest.py` 在收集前为直接运行的测试建立独立配置和缓存目录。原生入口和逐例夹具共用 `profile_environment`，同时隔离 Windows 用户目录和 XDG 目录 |
| 将已退出进程的工作区标记截短为仅有 PID，或让后代进程继续使用该应用目录 | 仅凭 PID 不存在可能误判残缺标记。临时目录环境变量未指向该工作区时，旧检查可能遗漏后代 | `scripts/temporary_workspace.py` 核对目录、进程创建时间、可执行路径和活动引用。POSIX 还核对目录与标记文件的所属用户。证据不完整时保留现场 |
| 前台请求进入 100 毫秒后触发取消，再经 4901 毫秒释放 | 单路深度推理仅比较后段 4901 毫秒，实际总计 5001 毫秒却通过 | `tests/materials_latency.py` 从网关进入时刻计至确认释放，单独记录两段和总时长。覆盖 5000 毫秒通过及 5001 毫秒失败，单路探针对并发波次要求改用 `latency wave N` |

## 各子系统的检查依据

下表中服务端模块以 `src/vastarmorai_service_manager/` 为根，资料发布模块在其 `materials_sync/` 下。测试名按文件列出，两个 MCP 的测试分别由对应子项目维护。

| 范围 | 关键实现及需要维持的约束 | 回归入口 |
|---|---|---|
| 启动与停止 | `supervisor.py` 的 `start_services` 先预留网关和管理端口，`wait_health` 在请求前后核对监听进程。清理由 `processes.py` 按进程身份和归属执行 | `test_lifecycle.py` 的端口冲突、启动超时和孤儿清理用例 |
| 配置和迁移 | `installation.py` 拒绝旧版配置，`config.py` 仅在读取 V7 时补齐可省略的设置。新增推理选项需要同步检查默认模板、Schema 和验包约束 | `test_installation.py`、`test_launcher_config.py`、`test_admin_settings.py` |
| 桌面和管理入口 | `desktop_startup.py` 核对本机实例，`desktop_web.py` 限定导航和下载。`admin.py` 的 `guard` 在业务路由前验证来源、会话及写入请求的 CSRF 凭据 | `test_desktop.py`、`test_admin.py`，另做浏览器和 Qt 中文组合输入检查 |
| 聊天和归档 | `gateway.py` 中 `_ModelExchange` 在请求体读取完成后同时监听断开和上游响应，退出时取消并等待任务。`session_archive.py` 的 `_commit` 核对代次、修订和清单 | `test_gateway_model.py`、`test_gateway.py`、`test_session_archive.py` |
| 资料管理 | 基线 `admin.py` 的分类白名单与 `catalog.py` 对录入来源的处理不一致。来源约束需在分页和计数前生效。录入轮询要保留编辑中的名称和选中的资料集 | `test_materials_admin.py`、`test_materials_coverage.py` 和 `ui/admin/tests/` |
| 官网同步与录入 | `scheduler.py` 的 `knowledge_work` 将处理期间的停服等待与最终发布时的写入互斥分开。保留原件提前发布，撤销需覆盖后续理解及拆分任务 | `test_materials_scheduler.py`、`test_materials_engine.py`、`test_knowledge_worker.py` |
| SQLite 与资料 MCP | `repository.py` 核对候选父版本，`publisher.py` 两次检查读者状态。资料 MCP 的 `database_index.py` 按版本、代次和操作标识区分预载与已发布内容。删除或回退沿用此路径 | `test_materials_repository.py`、资料 MCP 的 `test_database_index.py` |
| 多模态和公开预览 | 基线 `vision.py` 的 `prepare` 对同一驻留进程复用上次结果。调档时需区分已完成副本、未完成检查点和公开预览审核。旧否决和人工限制仍须生效 | `test_materials_vision.py`、`test_official_understanding.py`、`test_vision_calibration.py`、`test_materials_reader_consistency.py` |
| WebSearch MCP | `network.py` 的 `fetch` 使用独立连接池、总时限和分阶段时限，逐跳检查重定向。测试用受控响应验证超时和回退，避免依赖外网和本机代理 | WebSearch MCP 的 `test_network.py`、`test_service.py`、`test_paid_fallback.py` |
| 构建、安装和 CI | `scripts/ui_build.py` 以同一批次记录发布两套界面，`ui_assets.py` 核对摘要并持有读取锁。`scripts/package_validation.py` 检查私有快照，`scripts/run-python-tests.py` 在 CI 核对必跑项和跳过原因 | `test_ui_build.py`、`test_package_validation.py`、`test_build_contract.py`、`test_dev_commands.py` |

## 资料处理的边界用例

以下现象来自 0.21.0 开发期间的隔离样本。复测时使用新候选包，分别记录缺少证据和实际失败的项目。受控响应只能验证处理规则，不能说明真实模型一定给出相同结果。

| 复现条件与影响 | 回归要求 |
| --- | --- |
| 同一官网 PDF 的两页在 ECO 档分别写 26 和 76，一页被跳过后另一页仍自动核准 | 正逆序、续办和发布时均检查冲突。只暂缓同一条件的自动项。保留 BOOST 对照、其他附件、ZIP 独立成员及人工决定。反证不得用于回答 |
| 模型仅回复“无法识别本页内容。”也可能被当成理解成功 | 官网和录入各测普通片段、图表、中英文及新旧响应。独立拒答走缺摘要重试，保留有效限定句。全败等待核查且不覆盖旧资料 |
| 混合资料在发布前换档或发布后换模，已跳过位置被重新派发 | 在前两轮、待切版和已发布时重启或改配置，补建、导出迁入和回退后再查。初筛另记。已经最高档完整确认判空的位置不能重派。连续三轮缺摘要后不再派发第四轮。另验补齐能力和授权重做 |
| 跳过区域的独有文字经同一画面的其他说明影响综合、向量输入或排序 | 测整页、整帧、图表总览与局部。检查邻文、综合、关键词、向量、核读和预览，含旧断点、封存副本、缓存及旧引用。独立文字与其他页仍可用。排序变化本身不能证明聊天泄漏 |
| 两种导出迁入后，等待核查或保留原结果的已发布原件被重派 | 使用目标机新建实例，核查两种状态和明确授权后的新轮次。保留普通中断补排，不迁移未发布替换件、队列、凭据或新回执 |
| 先发原件后跳过，或替换失败保留原件，已结数不能代表成功数 | 核对逐件结果、分项计数、真实写入范围与撤销冻结。测试超过 100 个历史任务、超过 50 个跳过位置、旧记录未知和中英文显示，列表轮询不附带详情 |
| 网页附件行序变化导致插图编号错位，待核替换件的插图无法查看 | 测正文相同但替换图片、异名同内容及装饰图。用原网页编号核对下载内容。跨会话、重启、并发撤销和重试时应拒绝失效凭据 |
| 能力复核期间，下拉框显示自动，旁边却提示手选待核验 | 区分已保存和未保存的选择。核验中禁用选择并保留手选值，不自动提交。按[启停与故障恢复](development.md#资料库启停与故障恢复)核验有效档、实际请求及数据状态。单凭显示不能认定设置被改写 |
| 仅凭词语或数字命中会误收错误档位、否定回答、元数据及跨行拼接。普通失败计数也可能被误用作缺摘要次数 | 按[录入流程](materials-sync.md#复测录入资料)分别核对正常输入和预期无法处理的文件。保留双档与等值单位，排除复合单位误配。逐件核对官网及后台负例的原位置、原因、次数和可见性。直接工具、聊天工具、回答独立记录 |

## 模型判断与实际使用

以下用例用于区分模型判断、系统权限和测试脚本各自的责任。真实模型、受控回复和离线解析的结果应分开记录。页面读取变慢或资料暂时不可用时，先区分请求、服务和存储环节。单凭这些症状无法确定数据库故障。

| 复现条件与风险 | 核对方法 |
| --- | --- |
| 记录图的说明把“三组”改写成“3组”后，原本有效的句子被丢弃。普通图有说明也可能丢失不完整的读数候选 | 两来源分别检查首读、独立读、总览、局部与疑点。保留有意义的数字、单位与型号。无归属的数值、模型臆测及示例不得写入原始记录或成为答复依据。测旧对象、缺字段和混合矛盾 |
| 受控首读提示阻止公开，后续独立读取却允许。同样的指令关键词也可能只是正常引用 | 分别测有效允许、明确否决、缺失、错型、无响应、白页和矛盾回复。加入无摘要却明确否决、图表仅复述示例、无关键词诱导和正常引用。重启、换档、换模、主动重读后，核对相邻片段上下文、索引输入、候选、预览、核读与实答。记录真实派发，不能根据暂缓倒推判断过程 |
| 切换执行档位后，某处首次缺摘要时已接近整件重试上限。另一处已耗尽又可能被当成判空 | 分别核对各位置的实次和原因。晚出现的缺口仍有首次及两次重试，先前耗尽的位置不再发第四轮。每轮的附加判空确认单独核对。全件无有效内容且含耗尽项时待核并保留旧版 |
| 官网 PDF 只送页码，文字判空后漏掉未读柱图。另一种情况是同帧说明被隔离后只剩空记录 | 分记文字与画面。恢复投影后，保持已读整页与三次未决的终态。隔离后核对独立原文、记录、人审和可用总览。无有效内容时不得覆盖旧版 |
| 送图一至两次后停用再恢复投影，可能重置计次，成对图表也可能退化为单图 | 覆盖单页、混合件、网页与 Office 配图、原投影和不同投影、重启、拆批、回切及两种迁入。核对实际发送的画面、成对位置、记录数和逐位终因。另验补图的即时核读不送回判空文字，错位、旧修订和受限件拒绝核读 |
| 官网补建中切回已完成的旧副本，可能丢失未发布的次数或画面限制 | 分别测仍在本机的草稿和已封存的部分结果。按原页、成员和实际送出内容计数，双图同发不重复扣次。复查未决页与同件其他页的限制、独立正文、换模和授权新轮。不从两页总数推断单页超限 |
| 录入件重读后保留原资料，或同字节替换已撤下的资料 | 分别查保留期间的旧结果、后续重读、审核变更、双轮预载及两种迁入。区别整件撤下、画面限制与人工决定。测无回应、换件、附件换序、补偿和并发撤下，核对索引、核读、签发及实际显示 |
| 同件两次读取有冲突，其中一项因过滤观察、缺单位或缺条件而丢失 | 交换两读顺序，核对原句、已核项、跳过页文字、“为”字句、转速及科学计数法。通过实际发布核验 ZIP 同成员与不同成员，跳过位置的文字只能用来发现矛盾 |
| 同集冲突读数以简写重复，或文字中的“为”被误当成数值断言 | 测同帧有一条或多条对应记录、全部有争议或有独立支持、同文去重、异帧、旧封存及人工核准。用宽泛和精确问题核查工具结果、实际核读请求和图片签发。保留词尾、近似、否定、范围、表头、异档与异集对照 |
| 人工拒绝或撤销核准后，重读仅省略条件或单位 | 测三项间的空格、全半角冒号和单句末标点，保留多句、大小写和单位对照。核对两种来源的原决定与新增自动项。已发布的官网撤销仍生效，未发布的官网拒绝仅在本机有效 |
| 录入页被跳过或暂时无投影，原决定可能在版本裁剪后失效 | 单版、整库各测保留历史、仅一版、迁入再导出、切换失败、回退和整批补偿。核对原句、可能重叠的自动项、预览限制和旧引用。保留异件对照。恢复函数单测不能代替实际补偿，取得新引用也不能证明已展示 |
| 仅审核原件的事实就改变资料标识，可能丢失待核或保留原结果状态 | 在本机和两种导出迁入后逐项核准、驳回、撤销核准。检查旧凭据失效、新入口可用，换模后不自动重派。切版至核销期间模拟中断和并发导出，单版与整库迁入后都应保留可证状态。另测只留一版及同内容重导 |
| 后台显示已核准但画面仍受限，或仅缺投影时看似文字也不可用 | 中英文宽窄屏分别核对受限、未知、无候选、同帧、独立页面、旧件及撤销刷新。查实际 MCP 结果。核实文字推理档位及请求，补投影或切换模型后复查。保留失联、停派、槽未释放及独立审图状态 |
| 调度提示没有随语言切换，或撤销已结束却仍显示早先的查询结果 | 核实最终调度原因的两种语言及未知码原文。分别模拟提前完成、重复、丢包、迟到、冲突、批次移出列表和终态。按批次及修订核实受理，不能由终态反推操作成功，也不能自动重发 |
| 受控延迟读取状态、版本、录入列表、任务报告或设置，页面长时间不提示错误 | 测首屏和已有数据、响应头与正文、迟到响应、卸载、手动重试及轮询是否重叠。官网与共用设置的草稿分别保留，不得重发写入 |
| 取消后才看见忙槽，可能是原请求迟退，也可能已被其他请求复用 | 分开记录取消前归属和事后活动，核对采样被阻、同槽复用、异槽前台、多路同批、换主、索引或补建并发、停服重启。不得用事后空闲证明取消前归属 |
| 答案中的“根据文档”、定位号和链接可能干扰判定，错工位、否认和上限值也可能误收 | 三款推理模型分别核对两种资料来源。保留全文中的冲突断言，区分明确的引用定位与测量。逐条核对表头、行列、短横线列表、来源前缀、同题跨结果冲突和否定，按[合成题验收条件](materials-sync.md#复测录入资料)核实工具与答案。来源、日期及读数归属只在内存中核对，诊断仅记判断标记和计数。相同计数可能来自意思相反的答复，不得据此改判原题 |

分别记录全部受限的私有图片、事实可答但独立审图拒绝的图片、重审后可重新签发的图片。核对每件原件、档位、私有摘要、内嵌记录、索引、实际预览结果及旧引用。不能凭事实数为零推断没有测量记录，也不能用总拒绝数证明具体图片受限。

## 从仓库外复测

在仓库根目录的 Bash 中运行下列命令。子 shell 只改变自己的工作目录，代码目录来自当前检出位置。

```bash
(
  project="$PWD"
  cd "$project/.." || exit 1
  "$project/.venv/bin/python" -IB -m pytest -q \
    "$project/tests/test_dev_commands.py" \
    "$project/tests/test_materials_latency.py" \
    "$project/tests/test_materials_live.py" \
    "$project/tests/test_materials_reader_consistency.py"
)
```

核对退出状态和本次 `build/verification-*` 的清理记录。直接运行 pytest 的 `spawn` 用例时，资源跟踪进程可能比测试会话晚退出。若出现占用提示，记录延期原因，并在下次同父目录、同前缀的工作区创建时核对是否已自动回收。仍有进程使用或归属不明的目录会保留，不能依据目录名前缀批量删除。

显式传入 `--basetemp` 请使用独立空目录，pytest 可能在首次使用时删除并重建该目录。收集阶段的用户目录、缓存和临时环境与该目录分开，项目不额外清理调用方指定的目录。原生 `--Test` 入口复用外层隔离，待测试进程退出后再检查清理条件。

首次退出时，脚本用创建时保留的标记核对当前目录的身份和进程，检查是否仍有服务在使用，再在目录外持久保存认领记录。目录被替换或标记丢失时，保留现场，不按原路径强制删除。若改名后中断或删除部分内容时遇到文件占用，下次运行会核对原路径、目录身份、进程及后代，再继续清理。遇到链接、归属不明或删除失败时保留现场并报告。

`tests.materials_installed` 启用严格回收。验收进程被强制终止后，检查独立监视进程是否仅对原运行号请求正常停止。下次在同一 `--work-root` 创建隔离工作区时，核实创建者已退出、遗留服务归属及回环端口。若已核实的服务无法停止、工作区仍被占用，或 `.reclaim-materials-live-*` 下可归属的目录或凭据未清，本轮不能报告清理通过。其他活动实例与不明对象保留并单列。详见[实机验收的严格回收](development.md#实机验收的严格回收)。

完整回归、冻结程序和真实模型的操作方法见[开发指南](development.md)与[复测录入资料](materials-sync.md#复测录入资料)。

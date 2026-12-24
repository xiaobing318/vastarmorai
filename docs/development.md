# vastarmorai 开发指南

在源码根目录使用 `vastarmorai-dev.ps1`（Windows）或 `vastarmorai-dev.sh`（Linux）。两者接受相同的参数。安装版附带本说明。使用桌面程序请阅读[主程序使用指南](../README.md)。用户数据目录的默认位置和设置方法见[环境变量手册](environment.md)。

## 1. 从检出到测试

开发机需要可写的项目目录和首次下载所需的 HTTPS 网络。准备开发环境不需要系统 Python、uv、jq、GPU 驱动或模型。完整前端构建另需 Git、Node.js 24、npm 和可用的 Chromium 系浏览器。必要时将 `CHROME_BIN` 设为 Chrome、Edge 或 Chromium 的绝对路径。

如需在当前仓库使用单独的 Node.js 24，可将可信的 Node 可执行文件放在 `.build-tools/ui/node/` 下，保留名称 `node` 或 `node.exe`，并确保 npm 可用。开发、前端、测试和构建操作会优先使用该目录，调用方的 PATH 保持不变。切换 Node 或 npm 版本后需重新执行 `--BuildUi`。

若 Linux 上 Chromium 的套接字路径过长，可将 `VASTARMORAI_BROWSER_TMPDIR` 设为简短且可写的临时目录。浏览器测试会为每次执行创建独立子目录，结束后自动清理。

| 平台 | 环境准备条件 |
| --- | --- |
| Windows x64 | 64 位 Windows PowerShell 5.1 或更高版本 |
| Ubuntu x86_64 | Bash、flock、curl 或 wget、tar、gzip、sha256sum 和常用 coreutils 命令 |

构建 MSI 还需能运行 WiX Toolset 7.0.1 的 .NET 环境。确认适用的 WiX 许可条款后，可用 `dotnet tool install wix --global --version 7.0.1` 安装并确保 `wix` 在 PATH 中。Windows 构建还会下载固定版本的 Zstandard 工具并核对 SHA-256。Linux 打包需要 `dpkg-deb`、`util-linux`、Zstandard 1.5.7 和 Qt WebEngine 系统依赖，打包前会核验 Ubuntu 26.04 amd64 的 zstd 二进制摘要。系统升级后若摘要不匹配，先用受信 APT 索引校验对应包、解包核对工具，再更新 scripts/installer_tools.py 中的摘要。依赖清单见仓库的 `.github/workflows/vastarmorai.yml`。

按顺序执行本机对应的一组命令。每一步成功后再继续，首次运行时建议保留完整输出。

**Windows PowerShell**

```powershell
.\vastarmorai-dev.ps1 --Help
.\vastarmorai-dev.ps1 --Setup
.\vastarmorai-dev.ps1 --Check
.\vastarmorai-dev.ps1 --Dev
.\vastarmorai-dev.ps1 --Test
.\vastarmorai-dev.ps1 --Build
```

**Ubuntu Bash**

```bash
./vastarmorai-dev.sh --Help
./vastarmorai-dev.sh --Setup
./vastarmorai-dev.sh --Check
./vastarmorai-dev.sh --Dev
./vastarmorai-dev.sh --Test
./vastarmorai-dev.sh --Build
```

若检出时未保留执行位，可在上述 Linux 命令前加 `bash`。脚本无需手动激活虚拟环境。Windows 执行策略阻止运行时，请先按本机组织的策略核实并允许所用脚本。

```mermaid
flowchart TD
  A["获取源码"] --> B["--Setup"]
  B --> C["--Check"]
  C --> D["--Dev 或 --BuildUi"]
  D --> E["--Test"]
  E --> F{"验证通过"}
  F -->|否| G["修复并重新验证"]
  G --> D
  F -->|是| H["--Build"]
  H --> I["--VerifyPackage"]
  I --> J["核对原生安装包与隔离运行结果"]
  I --> K["推送标签或从 main 手动选择已有标签"]
  K --> L["Windows 与 Linux 重新构建和验证"]
  L --> M["双平台通过后发布 GitHub Release"]
```

开发入口先准备环境和两个前端，再测试、打包并验包。验包不执行实际系统安装。正式发布时，GitHub Actions 从目标标签重新构建两个平台的发行包。

### 命令约定

参数名区分大小写。每次传一个主操作，可按下表附加选项，路径含空格时使用双引号。开发脚本无参数显示帮助。`vastarmorai-cli` 无参数会直接前台启动。

| 主操作 | 可用附加参数 | 效果 |
| --- | --- | --- |
| `--Setup` | `--BuildConfig FILE`、`--RecreateVenv` | 准备项目工具、托管 Python 和虚拟环境 |
| `--Check` | `--BuildConfig FILE` | 只读检查已有开发环境 |
| `--Dev` | `--BuildConfig FILE`、`--SkipBrowser` | 检查开发环境并准备两个前端，完成后退出 |
| `--BuildUi` | `--SkipBrowser` | 独立检查、测试和构建两个前端 |
| `--Test` | 无 | 校验已准备的资源和测试记录，再执行三套 Python 测试与集成测试 |
| `--Build` | `--BuildConfig FILE`、`--SkipSync`、`--Replace`、`--SkipBrowser` | 制作当前平台的 MSI 或 DEB |
| `--VerifyPackage` | 必填 `--Package FILE` 和 `--Sha256 HASH`，可选 `--Tag TAG` | 核验原生安装包并运行隔离模拟测试 |

开发入口也支持 `--Help`、`--Version` 和[主程序使用指南](../README.md)中的六种服务操作。源码版与安装版共用数据根目录 `H`。Linux 优先读取 [`~/.config/vastarmorai/vastarmorai.conf`](environment.md#5-linux-设置方法)，即使 `XDG_CONFIG_HOME` 不同也使用同一文件。仅在该文件不存在时，才可通过终端变量 `VASTARMORAI_HOME` 指定独立的开发目录。Windows 仍可直接设置环境变量。初始化前请用 `--Status --Json` 核对 `configPath`。

项目 0.20.0 对应 Materials MCP 0.7.0、WebSearch MCP 0.2.5。启动、初始化、打包与配置编辑只接受 V5。如仍在使用 V4 配置或旧目录布局，请先按[旧版切换步骤](../README.md#选择用户配置)停服备份，另选空目录。0.11.0 数据导入已移除。

首次使用时，在 Windows 执行 `.\.venv\Scripts\vastarmorai-cli.exe --Initialize`，在 Linux 执行 `./.venv/bin/vastarmorai-cli --Initialize`。按输出路径检查 `H/config/vastarmorai.json`。源码版首次初始化会以仓库模板为基准解析外部 llama.cpp 和模型根目录。准备好这些文件后可按以下示例启动。

```bash
./vastarmorai-dev.sh --Doctor
./vastarmorai-dev.sh --Start --Detach
./vastarmorai-dev.sh --Status --Json
./vastarmorai-dev.sh --Stop
```

从源码启动 GUI 时，先完成 `--Setup` 和 `--Dev`。使用 Windows 的 `.\.venv\Scripts\vastarmorai-gui.exe` 或 Linux 的 `./.venv/bin/vastarmorai-gui`。GUI 和服务命令默认使用同一份用户配置。`--RuntimeConfig FILE` 仅允许当前数据根目录下的默认配置或已登记配置，不能直接编辑外部文件。安装版才提供系统升级与卸载。

要操作已安装版本，可在版本查询或服务命令中加 `--InstallDir DIR`，例如 `./vastarmorai-dev.sh --Version --InstallDir /usr/lib/vastarmorai/0.20.0`。该选项与 `--RuntimeConfig` 互斥。Windows 使用相同参数并指定 Windows 版本目录。

同一数据根目录和配置只允许启动一套服务。并行启动多份配置前，请为各自的 `gateway.port` 和 `admin.port` 预留互不冲突的固定端口。配置文件的规范化绝对路径决定 `H/data` 与 `H/state` 下的实例子目录。日志统一写入 `H/state/logs/<运行 ID>/`，不支持自定义日志目录。

命令行相对路径从调用目录解析。服务配置内的文件和目录通常相对该配置所在目录解析，两份 INI 中的模型文件相对 `llamaServer.modelsRoot` 解析。构建配置中的解释器路径另有固定基准，见下节。

聊天服务和嵌入服务只使用各自的 INI 预设。监管器通过 `--models-preset` 传入预设，每次启动时将两个进程的 `LLAMA_CACHE` 分别指向独立的空目录，避免从个人 Hugging Face 缓存发现模型。

监管器启动聊天用的 `llama-server` 时，会清除可能改写模型来源、目录、预设、监听地址、端口、接口前缀、静态资源和 UI 开关的环境设置，并显式传入 `--ui` 和 `--metrics`。如需聊天模型鉴权，建议使用 `LLAMA_ARG_API_KEY_FILE` 指向密钥文件，使用绝对路径可避免相对于 llama-server 所在目录解析。`LLAMA_API_KEY` 可直接提供密钥。统计采集也会读取模型凭据。联网搜索的密钥独立保存在 `H/config/vastarmorai-secrets.json`。

### llama.cpp 工具分工

下表按本机 ROCm 构建的 `bin/` 目录和 llama.cpp 源码 `612546c44` 核对 15 个程序。其他构建可能只附带其中一部分。服务运行使用 `llama-server`，显存估算使用同目录的 `llama-fit-params`。其余工具无需随后台任务启动。

| 程序 | 用途与使用边界 |
| --- | --- |
| `llama-server` | 提供受管模型路由、推理流和槽位信息。资料理解复用已加载的 SmartXH，嵌入服务单独受管。 |
| `llama-fit-params` | 用 `--offline --fit-print on` 读取模型、上下文和计算缓冲的估算值。只解析数值，不执行工具返回的调参命令。 |
| `llama` | 汇总多个子命令。监管器直接调用指定程序，避免引入下载或更新步骤。 |
| `llama-cli`、`llama-completion` | 分别用于交互问答、文本续写排查。后台沿用受管路由的鉴权、取消和进程归属检查。 |
| `llama-mtmd-cli`、`llama-tokenize` | 分别核对多模态输入与投影、文本分词。文字 token 数不能直接换算图像占用。 |
| `llama-bench`、`llama-batched-bench` | 离线比较提示处理、生成及多序列批量解码。前台抢占仍须通过实际网关和受管模型测量。 |
| `llama-results`、`llama-perplexity` | 分别检查输出回归、语料困惑度等质量指标。资料核准另用原件和正反例验证。 |
| `llama-gguf-split`、`llama-imatrix`、`llama-quantize` | 用于 GGUF 拆分合并、生成重要性矩阵及量化，均属于模型准备工作。并发调度不改权重。 |
| `llama-tts` | 语音合成，与后台图文理解和索引无关。 |

上游入口见 `app/llama.cpp` 及 `tools/` 对应子目录。单独运行估算工具时，`tools/fit-params/fit-params.cpp` 调用 `common/fit.cpp` 中的 `common_fit_print`，逐设备和 `Host` 输出三列 MiB 数值。服务加载时还会处理投影和 MTP，见 `tools/server/server-context.cpp` 和 `common/common.cpp`。独立估算不能完整反映这些开销、统一 KV 布局或单条请求的增量峰值。

### 受管嵌入服务

启用[混合检索](materials-retrieval.md)且内置资料实例可用时，监管器在后台准备独立的嵌入服务。两种模型共用 `llamaServer.installDirectory` 和 `llamaServer.modelsRoot`，各自读取 `modelsPreset`。聊天启动和正常检索无需等待向量索引。

```mermaid
flowchart TD
  START["后台核验嵌入预设与文件"] --> AUTO{"自动选择设备？"}
  AUTO -->|否| CPU["CPU 驻留"]
  AUTO -->|是| LOADED{"主模型已加载<br/>且进程归属可信？"}
  LOADED -->|否或超时| CPU
  LOADED -->|是| FIT{"有单卡满足显存预算？"}
  FIT -->|否或估算失败| CPU
  FIT -->|是| GPU["单卡驻留"]
  GPU -->|加载、探测或运行失败，回收后| CPU
  GPU --> PROBE["校验端口、鉴权、向量与维数"]
  CPU --> PROBE
  PROBE -->|通过| READY["发布本机连接信息"]
  PROBE -->|CPU 也失败| RETRY["常规检索，退避重试"]
  READY --> IDLE{"业务连续空闲达标？"}
  IDLE -->|否| WAIT["保留模型，暂停处理新分块"]
  WAIT --> IDLE
  IDLE -->|是| BUILD["按批请求，逐项校验并写入缓存"]
  BUILD -->|还有缺块| IDLE
  BUILD -->|活动版本的索引完整| QUERY["允许语义扩展"]
```

`auto` 模式通过聊天路由的 `/models` 核对已加载的模型进程。加载中最多等待 `startup.llamaReadyTimeoutSeconds`。在可见设备中按可用显存从多到少检查，用同一安装目录的 `llama-fit-params --fit-print on` 按实际并行数、上下文和批次配置逐卡估算。单卡预算为模型、上下文和计算缓冲区之和，再加投影文件大小（向上取整到 MiB）与 1,536 MiB 余量。选择首张满足条件的卡，加载前复核主模型。显存估算无法保证分配成功，失败时先回收进程再转用 CPU。指定 `cpu` 跳过显存探测。

嵌入路由仅监听 `127.0.0.1`，使用独立随机密钥文件和独立空缓存目录，网关不暴露该路由。监管器过滤聊天鉴权及可能改变模型参数的环境变量。llama.cpp 原生模型子进程不继承路由密钥，启动时另核对进程归属、回环监听和浏览器来源限制。**仅在可信本机运行**，有权直接连接本机端口的进程仍可能绕过路由访问原生子进程。不要对外转发内部端口、分发运行目录或将临时连接信息当作外部 API。

后台仅在索引完整并与当前版本匹配时启用语义扩展。模型失效时撤回连接信息并回收，索引暂停或不可用时保留关键词和结构化检索。配置、缓存失效条件与复测方法见[模型预设指南](../configure/README.md)和[混合检索指南](materials-retrieval.md)。

### 后台推理调度

并发调度沿用 V5 配置、格式 2 资料库和原有 MCP 工具接口。实现集中在 `src/vastarmorai_service_manager/materials_sync/`。面向管理员的说明见[后台资料怎样并行处理](materials-sync.md#后台资料怎样并行处理)。

1. **核对设备和模型。** `vision_resources.py` 在隔离子进程中使用同一构建的 HIP 后端和相同的可见设备，按 `hipDeviceGetPCIBusId` 返回的 PCI 地址核对 Linux sysfs 中的驱动和显存容量。仅靠卡名或枚举顺序无法区分同型号显卡。虚拟设备、重复映射、无法确认有效模型参数或缺少可信校准结果时，保留单路处理。
2. **计算本批路数。** 在通过本机校准的范围内，按独立任务数、可用槽、逐卡显存、共享 KV、主存及可用 CPU 核数取允许的最大值。默认 SmartXH 的 8 个槽共享 524,288 个上下文位置。多槽时至少留一槽给前台，单槽模型空闲时仍可工作。显存按卡减去前台峰值、波动余量与尚未反映在采样中的在途开销，已驻留的模型不再扣减。KV 另计缓存、输入和生成增长余量。主存与 CPU 同时考虑进程可用范围及 cgroup 限制。资源每 250 毫秒采样，超过 1 秒视为过期。遇压力先收缩，连续 3 次有效采样确认恢复后再提高并发。
3. **按批派发和抢占。** `vision_dispatch.py` 优先选等待最久的请求，再从同一资料版本中选开销接近的任务。`vision_wave.py` 为同一批请求分配不同槽位，首发前检查模型身份、业务空闲、槽位和排队状态。前一请求出现有效思考或正文增量，或已经正常结束后，再核对活动和槽位并发送下一请求。本批结束前不向提前空出的槽补发新任务。用批次、请求、模型进程和槽号关联事件。`/slots` 的 `id_task` 仅辅助识别槽位复用，流式回复的 ID 与它不同。`requests_deferred` 只表示排队总数。
4. **确认让出资源。** 业务活动检查与模型状态读取分开。前台、维护或切版触发整批停派，只关闭本批的后台请求。所有待取消请求共用从最后可信空闲采样起算的 5 秒，后续活动不重置计时。自有请求结束且连续两次观察到相关槽空闲后才确认释放，其他槽可继续前台工作。无法排除请求仍在排队、同槽归属不明或超时，均停止本次运行的自动识别。不得清空前台槽。
5. **合并和发布。** `knowledge_intake.py`、`knowledge_worker.py` 按条目标识记录乱序完成和重试，进度仅推进到连续完成的位置。兼容原有 `verifying` 及官网复核的 `_cursor` 和证明。拆件或取消时，进度随原件在同一事务中迁移或失效。`official_understanding.py` 依原件顺序归并独立片段，`reviews.py` 按领取顺序提交转录结果。Qt 解码和文档迭代器由所属线程处理，推理期间不持有写事务。发布前复验版本、原件、位置、模型策略、取消状态与人工决定，丢弃过期结果。理解副本和核准结果原子发布。

`embedding_runtime.py` 协调索引和视觉推理。文本向量可小批请求，图片分别请求。每项写入前校验目标版本及缓存代次。索引与视觉推理争用设备时优先索引。CPU 嵌入服务与 GPU 理解任务同时运行需要单独通过校准，当前校准表仅接受 `overlap=false`。前台查询和即时核读仍优先。

## 2. 环境、依赖和文件组织

| 源码位置 | 职责 |
| --- | --- |
| `vastarmorai.json`、`vastarmorai.schema.json` | 初始化和打包用的配置模板及字段说明，运行时编辑用户配置目录中的副本 |
| `configure/` | [模型预设](../configure/README.md) 和联网搜索清单的初始模板 |
| `scripts/` | 环境引导、前端调度、测试、原生打包、发布和 PyInstaller 入口 |
| `packaging/windows/`、`packaging/linux/` | 平台安装定义、维护脚本及桌面入口 |
| `src/vastarmorai_service_manager/` | CLI、GUI、监管器、网关、管理端、会话、统计、迁移及更新 |
| `src/vastarmorai_service_manager/materials_sync/` | 在监管器内调度主站同步、官方外链补采、原件识别和审核，协调版本发布与向量索引 |
| `src/vastarmorai-mcp-materials/`、`src/vastarmorai-mcp-websearch/` | 两个 MCP 子项目及各自的测试 |
| `src/vastarmorai-materials/` | 内置资料库首次离线建库所用的五类资料、维护清单和原件 |
| `ui/admin/`、`ui/chat/` | 管理端项目与聊天端上游补丁、扩展和测试 |
| `tests/` | 主项目单元测试、模拟服务、端到端和冻结程序验证 |

### 构建配置

默认读取 `scripts/build-config.json`，对应 `scripts/build-config.schema.json`。自定义文件是独立的完整配置，不与默认值合并。

```json
{
  "$schema": "./build-config.schema.json",
  "configurationVersion": 1,
  "python": {
    "version": "3.14.6",
    "installDirectory": "./.build-tools/python"
  },
  "dependencyGroups": [
    "dev",
    "build"
  ]
}
```

- `python.version` 使用固定 uv 能提供的稳定版 `3.14.x` 完整版本号。修改补丁版本或安装目录前先确认依赖兼容性。
- `python.installDirectory` 始终相对仓库根目录，必须位于 `.build-tools/` 内。使用正斜杠，避开绝对路径、链接、点段、Windows 非法名称及保留位置 `uv`、`jq`、`tmp`、`locks`、`ui`、`chat-ui` 和 `setup.lock`。
- `dependencyGroups` 仅选择 `dev` 和 `build`，不能重复。运行依赖总会安装。空数组仅含运行依赖，单选 `dev` 增加测试工具，单选 `build` 增加 PyInstaller 6.21.0 和 PySide6 6.12.1。完整 `--Test` 需要两组，桌面 GUI、打包和验包需要 `build`。
- 包声明由主项目与两个工作区成员的 `pyproject.toml` 管理，根 `uv.lock` 固定依赖版本。安装使用锁定同步，锁文件过期时会报错。调整依赖后请维护并审查锁文件，再执行初始化。同步可能移除手工安装的包。

可将默认文件复制为同目录的 `build-config.local.json` 后修改。此文件不自动加载。初始化、检查、开发与构建均应选用同一份配置。

```bash
./vastarmorai-dev.sh --Setup --BuildConfig scripts/build-config.local.json
./vastarmorai-dev.sh --Check --BuildConfig scripts/build-config.local.json
./vastarmorai-dev.sh --Dev --BuildConfig scripts/build-config.local.json
./vastarmorai-dev.sh --Build --BuildConfig scripts/build-config.local.json
```

### 初始化与重建

初始化使用项目专用 uv `0.13.7`，Linux 还使用 jq `1.8.1`。引导脚本校验下载工具的 SHA-256，再由 uv 准备托管 CPython 和锁定依赖。开发入口不会使用 sudo 安装系统包，不修改全局 PATH、注册表或 shell 配置。

| 位置 | 内容与生命周期 |
| --- | --- |
| `.build-tools/uv/`、`.build-tools/jq/`、`.build-tools/python/` | 项目专用工具和默认托管解释器 |
| `.build-tools/locks/` | 跨进程互斥和前端读取保护，锁文件持续存在 |
| `.build-tools/ui/`、`.build-tools/chat-ui/` | 前端批次与已校验的聊天端源码缓存 |
| `.venv/` | 运行、测试和冻结构建共用的虚拟环境 |
| `build/cache/`、`build/logs/` | 可复用依赖缓存及初始化、构建诊断日志 |
| `build/` 的临时子目录 | 下载、解压、环境备份和测试工作区，操作结束时回收本次临时文件 |
| `ui/admin/dist/`、`ui/chat/dist/` | 源码服务加载的独立前端产物 |
| `dist/` | 构建成功后保留的 MSI 或 DEB |

`--Check` 不写文件或下载工具。它检查配置、工具、解释器版本及位数、虚拟环境归属和所选依赖，不会启动模型或代替依赖同步。运行配置、日志目录和端口用 `--Doctor` 检查。

更换 Python 版本、安装目录或重建不兼容的环境时，先停止使用项目虚拟环境的进程，再运行 `--Setup --RecreateVenv`。脚本将原环境移到 `build/` 下，成功后移除备份，失败时尝试恢复。若恢复也失败，保留日志和备份路径，解决文件占用后再恢复，避免直接发起下一次重建。

## 3. 前端、测试与并发保护

`--Dev` 运行环境检查并准备前端，已有环境可直接运行 `--BuildUi`。两端使用独立依赖和产物。

- 管理端使用 `ui/admin/package-lock.json`，执行类型检查、单元测试、浏览器验证和 Vite 构建。
- 聊天端按 `ui/chat/source-lock.json` 校验上游提交及源码摘要，在隔离目录应用补丁、注入扩展、安装上游依赖并执行检查和测试。可将 `VASTARMORAI_LLAMA_SOURCE` 指向含锁定提交的本地 Git 检出，否则按锁定地址获取源码。上游许可随资源保留。
- 本机暂时无法使用浏览器时，可运行 `./vastarmorai-dev.sh --BuildUi --SkipBrowser`。后续本机构建若也要跳过浏览器，需显式传 `--Build --SkipBrowser`。跳过的记录不能代替 CI 或正式发行验证。

构建按源文件、测试、锁文件、平台、工具版本、验证模式和输出摘要判断缓存是否可用。只重建失效的一端，两个产物通过校验后才一起登记为新批次。源码服务、测试和打包读取时持有共享锁，切换产物需独占访问。使用中的资源不会被覆盖，停止相关源码实例后重试即可。冻结包直接使用自身 `_internal/admin-ui` 和 `_internal/chat-ui`。

`--Test` 要求先准备两个前端。它核验资源和测试记录，运行主项目及两个 MCP 的 pytest 测试，使用模拟模型及独立的临时 `VASTARMORAI_HOME`。测试脚本在退出前回收子进程和临时文件。切勿提供真实密钥或生产数据目录。要覆盖 97 MiB 大记录，在 Bash 运行 `RUN_LARGE_ARCHIVE_TEST=1 ./vastarmorai-dev.sh --Test`。正式发布另有跨界面会话验证，检查聊天页面产生的会话是否可在管理端正确阅读和更新。

贡献代码时，请给变更添加回归测试，覆盖异常和清理路径。测试使用临时路径、动态端口及受控子进程。普通脚本和资源用小写连字符，Python 模块、pytest 测试、Svelte 组件和协议文件沿用生态命名。更新 Schema 时逐字段说明作用、候选值及各值的影响，再核对实际运行行为。

### 客服与容量专项

`--Test` 包含真实知识资料、三个场景各 22 例、全量产品与驱动编号、查询预算，以及独立的模拟模型和实际 Materials MCP 调用链。完整测试收集时，CI 还要求客服链路、网关默认限制和升级后重启用例实际通过。真实模型与大容量压测请在有足够资源的机器上单独运行。

```bash
.venv/bin/python -B -m tests.customer_stack --llama-install "$LLAMA_INSTALL" --models-root "$MODELS_ROOT" --concurrency 4
.venv/bin/python -B -m tests.customer_stack --llama-install "$LLAMA_INSTALL" --models-root "$MODELS_ROOT" --check-routing
.venv/bin/python -B -m tests.check_gateway_capacity
```

首条命令要求已构建前端，安装目录含 `bin/llama-server`，模型根的 `SmartXH/` 下有两个 [Qwen4-35B-A3B 主模型分片](../configure/SmartXH.ini) 和配套的 `mmproj-F32.gguf`。它通过隔离的本机网关和资料 MCP 验证 15 组双轮对话，禁用联网工具，包含一组不提供工具的对照。按每行 JSON 中的检查要点核对提问、调用参数、资料证据和最终答复。自动检查未报错仍需人工检查。模型可能省略工具调用或改写问题，尤其要检查长问题压缩后是否保留型号、主要现象、发生阶段和已试操作，以及多轮对话中是否重复建议。

第二条命令分别向模型提供两组 MCP 工具和仅联网工具，模拟资料服务可用和离线。检查本地缺少对应型号或资料服务离线时，模型是否选择联网核对官方页面。记录模型选择后结束该轮，不向外部发送请求。搜索、打开正文及来源失败另用模拟网页验证。

第三条命令使用真实 ASGI 网关和不缓存正文的模拟上游，测试默认模板或通过 `--config` 指定的运行配置。检查上下限、满载拒绝及三轮 30 秒后的正文引用和进程 RSS。测试不加载模型，也不包含公网反向代理的开销。峰值增量不得超过压测前可用内存的一半，不足时先调低并发或单次容量，再复测。默认配置需为正文预留约 2 GiB。

### 资料更新与退役

**日常更新**由监管器写入配置对应的资料库。新增公开栏目先通过 `adapters/columns.py` 识别，`column_inventory.py` 核对归属、分页和详情。执行 `tests/test_materials_column_sync.py` 回放公开、修改、撤下和恢复。仅在现有解析不能核验字段时增加相应模板及测试。随包资料只用于初始化和历史核验。调整模板不会替代已部署资料库中的官网更新。源码中的 `docs/materials-audit.md` 列出了随包资料的统计口径和各模块的复核项目。

开发时先区分两种计数。检查和更新的报告反映该轮实际发现、解析及核验的范围。管理后台的可引用正文数依据指定版本和当前限制计算。一个页面可产生多条业务记录，同一原件也可能关联多个产品。扩展栏目时，分别测试受限条目和不受影响的其他条目。

**采集配置**仍使用 V5 的 `materialsSync`。[六项性能参数](materials-sync.md#官网请求如何限速)的缺省值与新建配置模板分开维护。Schema 和 `materials_sync/limits.py` 的 `CrawlLimits` 对省略字段采用保守档，模板显式填写均衡档。调整预设时同步核对后台选项、配置模板、验包规则及文档示例。保留用户已填字段，读取或只调整定时计划时不要把缺省的性能参数写回磁盘。

调度器接受任务时固定本轮参数，保存设置和接受任务共用调度锁。整轮请求由 `fetcher.py` 统一限制速率、并发、请求次数、时间和流量。原件可并行下载和解析，按发现顺序处理结果并写库。原件窗口最多容纳 24 项，网络在途上限始终为 `maxInFlight`。微信专辑和文章逐项核对，同一篇文章最多同时下载两张图片。遇到访问限制时停止发送新请求并保留补采进度。

内置资料的管理接口位于本机 `/vastarmorai/admin/api/materials-sync`，沿用管理员会话和写操作校验。下表的路径均相对此前缀。

| 接口 | 使用约定 |
| --- | --- |
| `GET /settings` | 返回配置修订 `revision` 和补齐缺省值的 `settings`。加 `?options=1` 可同时读取 `options.ranges`、`options.presets` 和按进程可用 CPU 计算的 `options.autoThreads`。 |
| `PUT /settings` | 提交同一修订的 `revision` 和 `settings`。后者须含 `enabled`、`dailyAt`，其他字段按需提交。只保存实际参数，不传档位名、范围或自动计算出的线程数。自动模式传 `"auto"`。 |
| `GET /status` | `coverage` 是使用中版本的分组统计。`lastCoverage` 是最近一次有统计的主站更新报告，可能包含未完成的采集，需同时查看 `lastCoverageComplete` 和任务结果。核对 `lastCheckedAt`、`lastCompleteUpdateAt` 和 `lastSupplementAt` 时保留空值。`visionProgress` 可附带校准状态、并发上限、当前目标、在途数及调度原因，兼容旧响应时允许缺省。 |
| `GET /documents` | `section` 选择分类，`q` 搜索正文，`source` 筛选来源。`status` 可按原始状态或 `citable`、`restricted`、`metadata_only`、`partial`、`conflict` 筛选。指定历史版本时成对传入 `version` 和 `revision`。 |
| `GET /reviews` | 读取当前服务版本、修订和候选明细。状态为 `pending`、`approved`、`rejected` 或 `revoked`。 |
| `POST /review` | 传入列表返回的 `version`、`revision` 和 1 至 50 个互不重复的候选 `ids`。`action` 取 `approve`、`reject` 或 `revoke`。客户端不能提交替换正文。 |
| `POST /check`、`POST /update`、`POST /supplement` | 发送空对象，分别用于检查、主站更新和外链补采。 |
| `GET /history`、`GET /report?id=任务ID` | 任务接口返回 HTTP 202 与 `taskId` 后按 ID 跟踪完成状态及实际发布版本。`pendingReviewCount` 统计目录待核验项，原件审核队列另见 `reviewCounts`。旧报告缺少字段时保留未知状态。 |

收到 HTTP 409 时先区分已有任务和修订过期。任务运行期间提交性能变更会返回 `materials_busy`，等任务结束再保存。提交其他设置时可省略未改动的性能参数，关闭定时更新仍会取消正在执行的定时任务。遇到 `stale_revision` 时重新读取设置或资料，核对修改、原件和所选项目，不能直接用新修订重放旧决定。

**采集报告**中的 `collection` 记录本轮设置、解析线程数、分段耗时（`durationMs`）、在途峰值、采集期间监管器的 RSS 采样峰值（`peakRssBytes`，不含子进程）、重试、限流及超限原因。`mainAssets.successfulAt45Minutes` 只统计前 45 分钟内成功核验的当前主站原件地址数。仅供历史复核的原件和外链分开统计。单独补采外链时省略 `mainAssets`。发布候选版本时，还可核对预加载和发布耗时。索引就绪时间另记。

**性能对照**先运行[离线采集基准](materials-sync.md#离线采集基准)。保留 `99a2473`、`87cdd82` 历史对照，另用 `tests/materials_sync_benchmark.py --matrix` 与 `ded693e` 对比。主站冷、热检查和冷、热更新四项耗时中位数均须下降至少 20%，含慢图的微信补采须下降至少 15%。资源占用与首字延迟按[多轮实际核对](materials-sync.md#多轮实际核对)独立采样。

**回归验证**使用[同步指南中的测试命令](materials-sync.md#开发验证)。检查路径包括缺失后重新发布、外链受限时的主站发布、审核后无变化刷新、重启、导出迁入和切换历史版本。用两种检索核对已撤销事实及引用它的目录，同时核对后台统计与实际返回。真实官网核对和历史种子回放分别报告，不能把已更正的旧答案当作回归目标。

### 相关资料端到端验收

前端只修改 `ui/chat` 中的组件和补丁。构建脚本校验锁定的上游压缩包，在临时目录应用补丁、运行类型检查和测试，再生成 WebUI。请按顺序执行 `--BuildUi`、`--Test`、`--Build` 和 `--VerifyPackage`。

准备经核验的本版 Linux 安装包及其可信摘要、llama.cpp 安装目录和模型根目录。下列测试会占用本机推理设备，使用临时数据根目录、端口、合成资料和本机双 MCP，不依赖外部样本。

```bash
.venv/bin/python -B -m tests.preview_live --package "$DEB" --sha256 "$SHA256" \
  --llama-install "$LLAMA" --models-root "$MODELS" --full --restart --browser --latency
```

先去掉可选的四个开关可运行小样本。完整模式包含 8K 和 Office。浏览器模式先启动双 MCP，完成自动查询后停用隔离实例的 WebSearch。确认搜索路由已停止才打印浏览器验收提示，重启时继续停用。此设置只隔离测试中的联网搜索，不会更改系统网络。控制台等待输入时，`status` 查看状态，`continue` 继续。重启模式检查同一引用恢复和撤下后失效。独立抢占测量仅统计 `public_review`，使用 20 次空闲基线和 20 次真实抢占，判定阈值与下节相同，结果不写入旧版校准记录。

将上述四个可选开关替换为 `--visuals --browser` 可单独验证普通图片。测试自动绘制 14 张图片，检查中英文问题、物体位置与数量、连接关系、屏幕状态、敏感内容和无匹配问题。

从最多 48 个候选中分批递补，最多保留 12 个已通过的引用。登记每批至多 12 项，请求上限 32 KiB，总预算 250 毫秒。普通图片另有至多 15 秒的模型匹配预算，包含推理槽释放时间。输入只含问题和通过整图审查的图片所对应的核准文字或双读一致的描述，模型只能选择编号。每实例最多保留一万个引用。每次读取限时 5 秒，编码后小于 8 MiB，渲染最多同时执行 2 项，另有 8 个等待名额。超时或取消后须等原生解码实际结束再归还名额。

在升级前运行 `.venv/bin/python -B -m tests.preview_upgrade "$OLD_DEB" "$OLD_SHA256" "$DEB" "$SHA256"`。演练只在隔离目录中使用两版冻结程序，验证暂停任务、会话、身份和原位恢复，不操作系统包管理器。系统升级前还需核对各实例的运行状态、停服备份和私有队列文件身份，Linux 不支持直接降级。

### 后台推理校准与验收

校准用于确定前台仍可正常响应时，后台最多能同时处理多少个请求。建议先记录单路基线，验证中断、恢复和旧断点，再从 2 路起依次验证到设备可承受的上限。让日常实例和隔离实例分时使用显卡，避免同一套模型重复驻留。测量前核对模型分片、视觉投影、推理参数、嵌入服务设备、驱动与可见显卡。

按[复测录入资料](materials-sync.md#复测录入资料)准备候选 DEB、摘要、模型和样本。在 `tests.knowledge_live` 的启动参数中使用 `--small --browser --hybrid --calibrate N`，以 1 至 7 的整数替换初始路数 `N`。测试宽度仅用于本次隔离会话。

在 0.20.0 源码根目录运行。提前准备本项目开发环境和 Linux ROCm 构建。把 `DEB` 和 `SHA256` 设为受信任的本版安装包路径与校验值，`LLAMA` 指向含 `bin` 的安装目录，`MODELS` 指向模型根目录，`SAMPLES` 指向含 PDF 和图表的目录，`CONFIG` 是当前用户已登记且已停服的运行配置绝对路径。校准会实际占用显卡。若日常实例只启用常规检索，命令中去掉 `--hybrid`。

```bash
.venv/bin/python -B -m tests.knowledge_live --package "$DEB" --sha256 "$SHA256" \
    --llama-install "$LLAMA" --models-root "$MODELS" --samples "$SAMPLES" \
    --small --hybrid --browser --calibrate 1 --calibration-target "$CONFIG"
```

同版本重校在退出并检查完临时环境后写入有效结果。省略 `--calibration-target` 时仅输出报告。0.19.1 到 0.19.2 的旧版交接票据仅适用于对应版本，0.20.0 需要按当前模型和设备重新校准。

下列命令在隔离测试控制台中输入。逐档测量时，以 `width 2` 为例，先在 `status` 中确认上限，运行 `wave import 4`，等待索引就绪。运行 `latency prefill 2` 和 `latency wave 2`。还须让本档至少一批在真实重叠后全部完成，保留完整前台采样。若缺少复核样本，补充可辨认文字的扫描图并重做本档测量。失败的测量不能通过同一会话重试抵销。核对报告中的已通过档位再启用日常服务。

| 操作 | 观察内容 |
| --- | --- |
| `width N` | 调整隔离测试的并发上限。通过 `status` 确认当前目标和实际在途数。 |
| `wave import N` | 导入 N 张互相独立的合成扫描图。这里的 N 表示样本数，需为各轮抢占和复核留足样本。 |
| `latency wave N` | 混合索引就绪后，测量 20 次空闲基线和 20 次 N 路请求实际同时生成时的抢占，覆盖理解和独立复核。 |
| `latency prefill N` | 单独检查已接单且尚有请求处于预填阶段时的抢占，单次结果不计入常规 20 轮。 |
| `quit` | 结束隔离服务并清理本次临时目录。 |

**判定标准**　保持前台提示、样本和初始缓存状态一致。每个候选档的首个可见字符延迟 P95 增量须不超过 300 毫秒。从请求进入网关到本轮最后一个后台槽确认释放须不超过 5 秒，释放失败为零，至少恢复 19 轮。按运行、批次、请求及槽号核对重叠，单看派发计数不足以确认并行。另测官网转录、四图长短混排、资源允许 2 路时派发 2 路及降为 1 路后恢复的过程。记录逐卡显存、主存及 CPU 峰值、空槽等待、冷启动和首次派发至最终发布的总耗时。总耗时用于比较，不另设加速比例门槛。

**故障验证**　未接单取消、积压、前台复用同槽、其他槽持续繁忙、单槽卡死、遥测过期、设备重排、校准文件损坏及断点迁移中断应单独验证。核对是否按规则停派或回退，前台请求不得被误取消。故障注入不得计入正常抢占成功次数。

**应用范围**　仅接受从 2 路起连续通过验收的档位。`vision_calibration.py` 在受管实例停机时检查目标配置、归属和安装代次，将符合要求的结果原子写入该实例的 `vision-calibration.json` 私有缓存。下次启动按模型、推理参数、设备和驱动等指纹复核。缺失、失效或不匹配时按单路处理并显示原因。不要把隔离测试的宽度文件复制到日常实例。应用后重新查看 **资料理解并发**，确认生效上限。

### 实测本机资料库与官网发布流程

在 Linux 上使用源码仓库中的交互脚本。先以 `--installed` 启动已安装程序，结束后再用待验证的 DEB 和已核对的 SHA-256 启动候选程序。两次各用独立临时配置和随机回环端口。保持同一候选会话直至全部变更及清理复核完成。脚本不会替换系统中的应用。

```bash
.venv/bin/python -B -m tests.materials_live --installed \
  --llama-install "$LLAMA_INSTALL" --models-root "$MODELS_ROOT" --hybrid
.venv/bin/python -B -m tests.materials_live --package "$DEB" --sha256 "$SHA256" \
  --llama-install "$LLAMA_INSTALL" --models-root "$MODELS_ROOT" --hybrid
```

若已安装的旧程序仍随包提供单文件模型预设，本机已切换到 Qwen4 双分片，可在第一条命令中加 `--worktree-preset`。这会在临时配置中使用仓库的 SmartXH 预设，不修改日常配置。候选包始终使用自身预设。两种方式都核对有效参数与投影路径。旧安装版记录实际模型列表，0.18.1 及以后的安装版和候选包均要求聊天模型列表仅有 SmartXH。

控制台显示隔离实例的 `admin` 地址、`configPath`、`runId` 和临时登录文件位置。测量采集对问答的影响时先执行 `index` 和 `latency idle`。在本机管理后台打开 **资料库**，点击 **立即更新**，采集期间执行 `latency crawl 任务ID`。等待任务结束后对照 `history`、`wait 任务ID`、`stats 任务ID`、`versions`。用 `sections` 检查各栏目的正常问题与边界追问，手动对照公开原文和工具返回，不能只看模型是否发起调用。完整命令见[多轮实际核对](materials-sync.md#多轮实际核对)。

**官网后台写入需要站点管理方明确授权。** 常规开发仅做公开内容读取和隔离回放。获准进行单条新闻测试时，由站点管理员在内置浏览器中自行完成官网后台登录和验证码。官网后台负责发布或撤回记录，本机管理后台负责采集。不得把官网会话或凭据交给同步器。

1. 先完成不含样例的整站基线更新。使用唯一随机标记和明确的测试标题，在官网产品新闻中新建独立样例，正文带第一段随机文本。记录新建 ID、公开 URL 和标记，不涉及产品承诺、价格、联系方式或政策。
2. 核实[新闻目录](https://www.vastarmor.com.cn/news/)与详情均已公开可见，再在本机点击 **立即更新**。通过 `find`、`tool get_social_media_info 测试标题` 和 `ask` 核对资料库、工具及回答。提问时不要提前写入期望答案。
3. 复核 ID 和标记，只替换该条新闻的正文。确认公开页变化后再次更新，检查新内容可引用、旧内容停止引用。分别用 `follow` 和 `ask` 检查追问和新会话。
4. 可恢复地撤下同一条样例，再进行两次独立更新。首次即检查旧内容停止引用，后续按公开入口状态核对下架或目录待核验。切回仍保留的历史版本复查限制，再恢复服务版本。
5. 无论测试结果如何，都核对官网样例已撤下、原有记录未修改。详情仍可公开访问时记录未清理状态。无法确认记录归属、强制上传或只允许不可恢复删除时暂停写入，交由站点管理员确认。不要批量操作或清空回收站。

保留脱敏的任务 ID、时间、版本、修订、公开来源及验收结果。退出时脚本清理本机隔离资源，官网样例须单独复核。不要在报告中记录账号、验证码、登录文件内容或会话信息。

**官网页面缓存试验**限于站点授权范围。仅当网页阶段占主站耗时至少一半、重复读取动态页面的首字节延迟中位数至少 1 秒，且能确认缓存命中并还原设置时，才短暂试用 60 秒缓存。只对上述临时新闻做发布、修改和撤下验证。每次先预热并核实命中，再完成变更，确保从上次预热到变更后首次匿名读取不足 60 秒。新内容或撤下状态应在首次读取时立即可见。只有证实变更会立即清除旧缓存且耗时下降至少 15% 才可保留，否则恢复原设置。证据不足时按未验证记录。

### 随包文件退役

**随包模板维护**只适用于内置初始资料。下面的文件退役机制与官网撤稿无关。

只对已核验的来源更新正文和核验日期，保留未解决的来源冲突。通用显卡技术支持和保修资料声明 `applies_to = "graphics_cards"`。新增资料请补充覆盖索引和检索测试。未核验的正文和摘要不会通过 MCP 返回。

`installation.py` 的 `RETIRED_MATERIALS` 初始为空。确需退役时，审核显式列出的内置 Markdown 相对路径，移除对应模板，定稿后运行以下命令，将输出固定为同文件的 `RETIREMENT_SHA256`。该摘要覆盖退役清单和整套替换资料。恢复收录时从清单移出同名项目，清单为空时清空摘要。

```bash
.venv/bin/python -B -c 'from vastarmorai_service_manager import installation as i; print(i.retirement_digest(i.templates(i.paths())))'
```

升级只移除有归属且摘要未变的受管文件。自定义目录、导入资料和用户修改保留，冲突可查看日志与 `H/config/layout.json` 中的 `retirementConflicts`。缺少安装资源本身不构成退役授权。

## 4. 打包、验包与增量更新

`--Build` 按锁文件同步依赖，准备两套前端，用 PyInstaller 生成 CLI、桌面 GUI 和维护助手。临时程序目录中有只读的 `defaults/`，包含[默认运行配置](../vastarmorai.json)、[模型预设](../configure/README.md)、资料与[环境变量手册](environment.md)。构建时排除用户级 `vastarmorai.conf`、运行中的资料数据库及登记文件、用户数据目录和相关文件的硬链接。不要将个人配置、模型或真实密钥加入发行模板。完成冻结程序模拟验证后，在本机平台制作安装包。临时目录不作为发行资产。

只有项目的 `src/vastarmorai-materials/` 作为内置资料库的初始化来源。选择其他资料目录时，即使使用默认实例名称，打包也会将其放在 `src/data/` 下，继续按自定义目录读取。默认发布验包时核对五类正文、维护清单和本地原件，确认新模板关闭定时更新、启用混合检索，并显式写入均衡档的六项采集参数。

CI 在 Linux 和 Windows 分别用合成的中文资料和图片生成数据库样本。两个平台交换导出文件，在空目录校验来源平台、提交和 SHA-256，然后重新打开数据库，验证图片原件和 MCP 检索证据。两个方向均通过后才能准备发行资产。样本不读取运行中的部署或用户资料。

- `--BuildConfig FILE` 选择开发环境配置。已经同步锁定依赖时，可改用 `--SkipSync`，两项不能并用。
- `--Replace` 允许替换本地已有的同版本构建产物，不触发系统升级。
- Windows 发布 `vastarmorai-0.20.0-windows-x86_64.msi`，使用固定的升级标识为当前用户安装。Linux 发布 `vastarmorai-0.20.0-linux-x86_64.deb`，包名 `vastarmorai`，架构 `amd64`，包管理脚本负责系统事务，用户资源由应用初始化。

### 隔离验包

在对应原生平台校验同版本安装包。`--Sha256` 使用从可信渠道取得的 64 位十六进制摘要。仅对来历不明的文件现场计算摘要无法验证其来源。以下示例校验 0.20.0，传入 `--Tag` 时标签须与项目版本匹配。

```powershell
$Expected = Read-Host "请输入可信 SHA-256 值"
.\vastarmorai-dev.ps1 --VerifyPackage --Package .\dist\vastarmorai-0.20.0-windows-x86_64.msi --Sha256 $Expected --Tag vastarmorai-v0.20.0
```

```bash
read -r -p "请输入可信 SHA-256 值 " EXPECTED
./vastarmorai-dev.sh --VerifyPackage --Package ./dist/vastarmorai-0.20.0-linux-x86_64.deb \
  --Sha256 "$EXPECTED" --Tag vastarmorai-v0.20.0
```

验包核对完整性、平台、版本、元数据、文件结构、入口、图标、WebEngine、资料、许可和文档链接，并在隔离目录使用模拟模型验证冻结程序。验包还会在独立的 Qt WebEngine 配置中登录管理后台，测试取消下载和保存消息，并核对导出内容的 SHA-256。请以普通用户运行测试，保留 WebEngine 沙箱。真实安装、图标启动、系统授权、升级、卸载和中断恢复需另在 Windows 11 与 Ubuntu 26.04 测试机上验证。

在 Linux 可对原版 0.13.0 DEB 和本次构建执行隔离升级与回滚演练。下方参数依次是旧包路径、新包路径和新包构建步骤给出的 SHA-256。脚本核对旧包摘要，在临时目录验证 V5 拒绝旧配置并保留原有文件，再检查旧版回滚。整个演练不会调用系统安装器。

```bash
.venv/bin/python -B -m tests.check_deb_upgrade "$OLD_DEB" "$NEW_DEB" "$EXPECTED"
```

### 维护与中断恢复

安装器为每次成功安装或修复分配新的代际标识。启动器核对版本和标识，在运行期间持有共享锁。维护助手先核验各配置的 RunId 和进程身份，等待网关与管理端完成写入，再请求停服。系统安装脚本会再次检查占用情况。重装同一版本后，旧维护请求也会失效。

聊天页每 30 秒向网关续报任务，恢复可见时也会立即发送。维护期间允许已登记任务凭原令牌续报和结束。没有在途请求且超过 180 秒失联的任务，先把未完成状态写入统计库，再解除等待。验包会在隔离目录模拟维护请求，确认网关、管理端和监管器已完成停机并释放锁，不调用系统安装器。

应用运行期间持有 `H/.home.lock` 共享锁，多个受管配置可以并行使用同一根目录。升级时按每个已登记实例原有的根目录恢复。卸载时如需清理数据，必须先释放临时共享锁，取得目标根目录的独占锁并核对清单。不能独占时保留数据。

用户维护记录独立于可删除的数据目录。Linux 使用登录账户主目录下的 `.local/state/.vastarmorai-lifecycle`，系统事务标志位于 `/var/lib/vastarmorai/`。Windows 的用户维护记录位于 `%LOCALAPPDATA%\.vastarmorai-lifecycle`。不要手工清除锁文件。系统要求重启或安装被中断时，请按[恢复步骤](../README.md#8-更新修复与卸载)处理。

### 更新清单和差异包

`scripts/build-delta.py` 生成 `update.json`，字段定义见 `scripts/update.schema.json`。首个原生版本 0.12.0 只发布完整包和清单。后续版本可从上一稳定安装版生成 Zstandard 1.5.7 差异包。基包和目标包各自不超过 512 MiB，差异文件小于完整包的 80%，且重建结果须逐字节一致。

桌面程序按稳定版本号选择更新。基包缺失、摘要不符、内存或空间不足、增量重建失败时，尝试完整包。安装前再次核对平台、产品、版本、大小和摘要。HTTPS 下载及同源 SHA-256 校验不能独立证明发布者身份，项目未增加数字签名校验。

## 5. GitHub Actions 与发行

工作流位于 `.github/workflows/vastarmorai.yml`。对 `main` 的拉取请求和推送执行 Windows x64 与 Ubuntu x64 检查、测试、构建和验包。任一端失败时停止发布。CI 要求浏览器验证，也会检查文档中的 Mermaid 图。

1. **自动发布**由推送符合 `vastarmorai-vX.Y.Z` 格式的版本标签触发，例如 `vastarmorai-v0.20.0`。
2. **手动发布**在 GitHub Actions 选择该工作流和 **Run workflow**，选择 `main`，输入已有标签。手动任务使用标签对应提交的代码重新构建，不会创建或移动标签。

安装版标签版本必须匹配 `pyproject.toml`，版本不低于 `0.12.0`，主版本和次版本各不超过 255，补丁号不超过 65535，各段不得有多余的前导零。只读任务核对安装包并生成更新清单和可用的差异包。发布任务复核交接摘要后再次检查标签和提交，校验同次运行的两份产物后发布 Windows MSI、Linux DEB、`update.json`、可用的 `*.delta.zst` 和 `SHA256SUMS`。同一标签串行处理。继续处理草稿时，只清理能用原有校验清单核实且本次不再需要的差异包。已发布资产摘要完全一致时可安全重试，有差异则报告冲突，不能覆盖。

## 6. 排错与恢复

| 现象 | 处理 |
| --- | --- |
| 首次检查找不到工具或环境 | 先运行 `--Setup`，再用相同配置执行 `--Check` |
| 下载或哈希校验失败 | 检查网络、磁盘和构建日志，修复后重试，保留校验步骤 |
| Windows 重命名或文件占用失败 | 停止占用该项目环境的任务，等待文件释放，检查备份后重跑 |
| Python 安装目录被拒绝 | 核对相对路径、保留目录、链接和版本号 |
| 缺少 pytest 或 PyInstaller | 启用 `dev`、`build` 两个组并重新初始化 |
| 前端缺失、记录失效或验证模式变更 | 先确认工具和浏览器，再运行 `--BuildUi` |
| 构建锁被占用 | 等待已有写入和子进程结束，不要删除锁文件或批量终止进程 |
| 构建中断 | 检查构建日志和 `dist/` 中的同版本文件。替换中断后若有 `.backup-*`，先核实归属和完整性再恢复 |
| 安装包校验不通过 | 核对平台、版本、文件名、可信摘要和安装包类型，下载或重建后再试 |

测试结束后应回收本次临时目录、数据库和模拟服务。开发工具、缓存、构建日志及发行产物按各自用途保留。释放空间前先确认没有相关进程，避免连同有效备份一起清理。删除托管解释器会使依赖它的 `.venv` 失效。

进一步阅读 [uv 托管 Python](https://docs.astral.sh/uv/guides/install-python/)、[依赖锁定与同步](https://docs.astral.sh/uv/concepts/projects/sync/) 和 [uv 命令参考](https://docs.astral.sh/uv/reference/cli/)。

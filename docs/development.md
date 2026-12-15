# vastarmorai 开发指南

在源码根目录使用 `vastarmorai-dev.ps1`（Windows）或 `vastarmorai-dev.sh`（Linux）。两者接受相同的参数。便携包附带本说明供参考，运行发行程序只需阅读 [主程序使用指南](../README.md)。

## 1. 从检出到测试

开发机需要可写的项目目录和首次下载所需的 HTTPS 网络。准备开发环境不需要系统 Python、uv、jq、GPU 驱动或模型。完整前端构建另需 Git、Node.js 24、npm 和可用的 Chromium 系浏览器。必要时将 `CHROME_BIN` 设为 Chrome、Edge 或 Chromium 的绝对路径。

如需在当前仓库使用单独的 Node.js 24，可将可信的 Node 可执行文件放在 `.build-tools/ui/node/` 下，保留名称 `node` 或 `node.exe`，并确保 npm 可用。开发、前端、测试和构建操作会优先使用该目录，调用方的 PATH 保持不变。切换 Node 或 npm 版本后需重新执行 `--BuildUi`。

若 Linux 上 Chromium 的套接字路径过长，可将 `VASTARMORAI_BROWSER_TMPDIR` 设为简短且可写的临时目录。浏览器测试会为每次执行创建独立子目录，结束后自动清理。

| 平台 | 环境准备条件 |
| --- | --- |
| Windows x64 | 64 位 Windows PowerShell 5.1 或更高版本 |
| Ubuntu x86_64 | Bash、flock、curl 或 wget、tar、gzip、sha256sum 和常用 coreutils 命令 |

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
  H --> I["--VerifyArchive"]
  I --> J["独立版本部署"]
  J --> N["配置外部模型和依赖"]
  N --> O["--Doctor"]
  O --> P["--Start"]
  I --> K["推送标签或从 main 手动选择已有标签"]
  K --> L["Windows 与 Linux 重新构建和验证"]
  L --> M["双平台通过后发布 GitHub Release"]
```

开发入口先准备环境和两个前端，再测试、打包并验包。独立版本可在本机解压配置。正式发布走另一条路径，GitHub Actions 从目标标签重新构建两个平台的发行包。

### 命令约定

参数名区分大小写。每次传一个主操作，可按下表附加选项，路径含空格时使用双引号。开发脚本无参数显示帮助。便携程序无参数会直接前台启动。

| 主操作 | 可用附加参数 | 效果 |
| --- | --- | --- |
| `--Setup` | `--BuildConfig FILE`、`--RecreateVenv` | 准备项目工具、托管 Python 和虚拟环境 |
| `--Check` | `--BuildConfig FILE` | 只读检查已有开发环境 |
| `--Dev` | `--BuildConfig FILE`、`--SkipBrowser` | 检查开发环境并准备两个前端，完成后退出 |
| `--BuildUi` | `--SkipBrowser` | 独立检查、测试和构建两个前端 |
| `--Test` | 无 | 校验已准备的资源和测试记录，再执行三套 Python 测试与集成测试 |
| `--Build` | `--BuildConfig FILE`、`--RuntimeConfig FILE`、`--SkipSync`、`--Replace`、`--SkipBrowser` | 制作当前平台的便携包 |
| `--VerifyArchive` | 必填 `--Archive FILE` 和 `--Sha256 HASH`，可选 `--Tag TAG` | 校验标准包并运行隔离模拟测试 |
| `--Deploy` | 必填 `--Archive FILE`、`--Sha256 HASH` 和 `--Destination DIR` | 在指定父目录下解压出独立版本，不执行包内程序 |

开发入口也支持 `--Help`、`--Version` 和 [主程序使用指南](../README.md) 中的六种服务操作。按需选配 `--RuntimeConfig FILE`。准备好外部模型和 llama.cpp 后再启动源码服务。

```bash
./vastarmorai-dev.sh --Doctor
./vastarmorai-dev.sh --Start --Detach
./vastarmorai-dev.sh --Status --Json
./vastarmorai-dev.sh --Stop
```

要操作已解压的版本，可在版本查询或服务命令中加 `--InstallDir DIR`，例如 `./vastarmorai-dev.sh --Version --InstallDir ../vastarmorai-0.11.0-linux-x86_64`。该选项与 `--RuntimeConfig` 互斥。Windows 使用相同参数并指定 Windows 版本目录。

并行启动多个版本前，请为各自的 `gateway.port` 和 `admin.port` 预留互不冲突的固定端口。每份配置文件的绝对路径决定状态子目录。若指定 `VASTARMORAI_STATE_DIR`，在不同工作目录查询、停止或重启同一实例时需使用同一个状态根，建议设置成绝对路径。

命令行相对路径从调用目录解析。服务配置内的文件和目录通常相对该配置所在目录解析，模型扫描目录和 INI 中的模型文件相对 `modelsRoot` 解析。构建配置中的解释器路径另有固定基准，见下节。

## 2. 环境、依赖和文件组织

| 源码位置 | 职责 |
| --- | --- |
| `vastarmorai.json`、`vastarmorai.schema.json` | 项目及便携程序的运行配置和字段说明，均位于各自根目录 |
| `configure/` | [模型预设](../configure/README.md) 和可编辑的联网搜索清单 |
| `scripts/` | 环境引导、前端调度、测试、归档、发布和 PyInstaller 入口 |
| `src/vastarmorai_service_manager/` | CLI、监管器、网关、管理端、会话及统计 |
| `src/vastarmorai-mcp-materials/`、`src/vastarmorai-mcp-websearch/` | 两个 MCP 子项目及各自的测试 |
| `src/vastarmorai-materials/` | 资料、维护清单和附件 |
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
- `dependencyGroups` 仅选择 `dev` 和 `build`，不能重复。运行依赖总会安装。空数组仅含运行依赖，单选 `dev` 增加测试工具，单选 `build` 增加打包工具。完整 `--Test` 需要两组，打包、验包和独立部署需要 `build`。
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
| `dist/` | 构建成功后保留的便携目录和压缩包 |

`--Check` 不写文件或下载工具。它检查配置、工具、解释器版本及位数、虚拟环境归属和所选依赖，不会启动模型或代替依赖同步。运行配置、日志目录和端口用 `--Doctor` 检查。

更换 Python 版本、安装目录或重建不兼容的环境时，先停止使用项目虚拟环境的进程，再运行 `--Setup --RecreateVenv`。脚本将原环境移到 `build/` 下，成功后移除备份，失败时尝试恢复。若恢复也失败，保留日志和备份路径，解决文件占用后再恢复，避免直接发起下一次重建。

## 3. 前端、测试与并发保护

`--Dev` 运行环境检查并准备前端，已有环境可直接运行 `--BuildUi`。两端使用独立依赖和产物。

- 管理端使用 `ui/admin/package-lock.json`，执行类型检查、单元测试、浏览器验证和 Vite 构建。
- 聊天端按 `ui/chat/source-lock.json` 校验上游提交及源码摘要，在隔离目录应用补丁、注入扩展、安装上游依赖并执行检查和测试。可将 `VASTARMORAI_LLAMA_SOURCE` 指向含锁定提交的本地 Git 检出，否则按锁定地址获取源码。上游许可随资源保留。
- 本机暂时无法使用浏览器时，可运行 `./vastarmorai-dev.sh --BuildUi --SkipBrowser`。后续本机构建若也要跳过浏览器，需显式传 `--Build --SkipBrowser`。跳过的记录不能代替 CI 或正式发行验证。

构建按源文件、测试、锁文件、平台、工具版本、验证模式和输出摘要判断缓存是否可用。只重建失效的一端，两个产物通过校验后才一起登记为新批次。源码服务、测试和打包读取时持有共享锁，切换产物需独占访问。使用中的资源不会被覆盖，停止相关源码实例后重试即可。冻结包直接使用自身 `_internal/admin-ui` 和 `_internal/chat-ui`。

`--Test` 要求先准备两个前端。它核验资源和测试记录，运行主项目及两个 MCP 的 pytest 测试，使用模拟模型和隔离目录。切勿提供真实密钥或生产状态目录。要覆盖 97 MiB 大记录，在 Bash 运行 `RUN_LARGE_ARCHIVE_TEST=1 ./vastarmorai-dev.sh --Test`。正式发布另有跨界面会话验证，检查聊天页面产生的会话是否可在管理端正确阅读和更新。

贡献代码时，请给变更添加回归测试，覆盖异常和清理路径。测试使用临时路径、动态端口及受控子进程。普通脚本和资源用小写连字符，Python 模块、pytest 测试、Svelte 组件和协议文件沿用生态命名。更新 Schema 时逐字段说明作用、候选值及各值的影响，再核对实际运行行为。

## 4. 打包、验包与独立部署

`--Build` 使用开发环境配置同步依赖，准备两套前端并用 PyInstaller 生成便携目录，执行冻结模拟验证后打包。标准包从根运行模板生成，默认使用 [SmartXH.ini](../configure/SmartXH.ini)，外部 llama.cpp 与模型的相对位置见 [运行配置](../vastarmorai.json)。

- `--BuildConfig FILE` 选择开发环境配置。若已经同步锁定依赖，可改用 `--SkipSync`，两项不能并用。
- `--RuntimeConfig FILE` 制作本机定制包，可以和 `--BuildConfig FILE` 一起使用。模型根、llama.cpp 目录和实例的外部推荐清单可能保存为本机绝对路径。外部选中预设单独放在 `configure/_external/` 或带编号的同类目录。定制包只用于本机，不作为正式发行包。
- `--Replace` 明确允许替换已有的同版本构建产物。它不用于覆盖已经部署的版本。

### 验包

在目标原生平台核对同版本标准包。将归档路径传给 `--Archive`，将从可信渠道单独取得的 64 位十六进制 SHA-256 值传给 `--Sha256`。校验已有发行包时可从经核实的发行清单读取相应值，不能仅把刚下载的未知文件算出的摘要作为可信依据。

以下示例在 Bash 中读取预期摘要，并校验对应标签。Windows 可将路径换为 ZIP，使用相同参数。

```bash
ARCHIVE=./dist/vastarmorai-0.11.0-linux-x86_64.tar.gz
read -r -p "请输入可信 SHA-256 值 " EXPECTED
./vastarmorai-dev.sh --VerifyArchive --Archive "$ARCHIVE" \
  --Sha256 "$EXPECTED" --Tag vastarmorai-v0.11.0
```

验包会在私有副本上检查摘要、平台、版本、归档结构、可执行权限或图标、资源、资料附件、许可和文档，并运行隔离的冻结模拟测试。传入 `--Tag` 时，标签必须与当前项目版本完全匹配。

### 部署独立版本

`--Destination` 指定已存在的可写父目录，必须位于仓库外，不能经过链接。以下示例沿用上一步的变量，将在选定父目录中新建版本目录。

```bash
read -r -p "请输入部署父目录 " TARGET
./vastarmorai-dev.sh --Deploy --Archive "$ARCHIVE" \
  --Sha256 "$EXPECTED" --Destination "$TARGET"
```

部署只做静态校验和解压。程序在目标父目录中暂存，全部检查通过后才建立最终目录。已存在同名目录时停止操作。此命令不启动程序，不升级已有版本，也不复制旧配置、密钥或会话库。独立配置外部模型后，再按主程序指南运行 `--Doctor` 和 `--Start`。

## 5. GitHub Actions 与发行

工作流位于 `.github/workflows/vastarmorai.yml`。对 `main` 的拉取请求和推送执行 Windows x64 与 Ubuntu x64 检查、测试、构建和验包。任一端失败时停止发布。CI 要求浏览器验证，也会检查文档中的 Mermaid 图。

1. **自动发布**由推送符合 `vastarmorai-vX.Y.Z` 格式的版本标签触发，例如 `vastarmorai-v0.11.0`。
2. **手动发布**在 GitHub Actions 选择该工作流和 **Run workflow**，选择 `main`，输入已有标签。手动任务使用标签对应提交的代码重新构建，不会创建或移动标签。

标签版本必须匹配 `pyproject.toml`，各数字段不得有多余的前导零。发布前再次检查标签和提交，校验同次运行的两份产物后发布 Windows ZIP、Linux TAR.GZ 和 `SHA256SUMS`。同一标签串行处理，草稿可继续处理。已发布资产摘要完全一致时可安全重试，有差异则报告冲突，不能覆盖。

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
| 构建中断 | 下一次构建会检查未完成批次并尝试恢复。恢复记录或备份损坏时，保留现场和日志，核实归属后处理 |
| 归档校验不通过 | 核对平台、版本、文件名、可信摘要和标准包类型，下载或重建后再试 |

测试结束后应回收本次临时目录、数据库和模拟服务。开发工具、缓存、构建日志及发行产物按各自用途保留。释放空间前先确认没有相关进程，避免连同有效备份一起清理。删除托管解释器会使依赖它的 `.venv` 失效。

进一步阅读 [uv 托管 Python](https://docs.astral.sh/uv/guides/install-python/)、[依赖锁定与同步](https://docs.astral.sh/uv/concepts/projects/sync/) 和 [uv 命令参考](https://docs.astral.sh/uv/reference/cli/)。

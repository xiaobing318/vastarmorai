# vastarmorai 环境变量手册

这里只列出与 vastarmorai 的配置、服务、桌面、安装、构建和测试直接相关的变量。普通安装无需设置环境变量。模型、端口、MCP 和日志优先在启动页、管理后台或 `vastarmorai.json` 中配置。参阅[使用指南](../README.md)和[开发指南](development.md)。

## 运行服务

| 名称 | 用途和取值示例 | 不设置时及注意事项 |
| --- | --- | --- |
| `VASTARMORAI_STATE_DIR` | 更改运行记录及关联数据库的根目录，如 `D:\vastarmorai\state` 或 `/srv/vastarmorai/user1` | 安装版分别使用用户状态目录和数据目录，源码版使用项目下的 `.runtime`。设置后两类文件都在指定根下按配置路径摘要分组。推荐使用绝对路径，避免工作目录变化。 |
| `LLAMA_API_KEY` | 向 llama-server 传入 API 密钥，如 `<模型密钥>`，多个值按 CSV 分隔 | 未设置则不从该变量提供密钥。统计采集会尝试使用可用密钥。环境变量可能对其他进程可见，优先使用下方的文件。 |
| `LLAMA_ARG_API_KEY_FILE` | llama-server API 密钥文件，如 `/home/user/keys/llama.txt`，每行一个，`#` 开头的行是注释 | 未设置则不从该变量读文件。相对路径以 **llama-server 可执行文件所在目录** 为准，建议填写绝对路径。 |

- 更改状态根会切换可见的会话、统计和管理员凭据。停机、备份后再更改。既有文件留在原处，恢复原值即可重新使用。旧版导入时，已设置的值也会影响新数据的写入位置。只想读取旧的外部状态时，先取消此变量，再在导入窗口选择旧状态根或传入 `--LegacyStateDir DIR`。启动、查看和停止同一实例要使用相同的根和配置路径。
- `VASTARMORAI_STATE_DIR` 不指定运行配置、资料目录、日志目录、更新缓存或搜索密钥文件。选择其他配置请用 `--RuntimeConfig FILE`。商业 WebSearch 密钥在当前用户配置目录的 `vastarmorai-secrets.json`，源码版在项目根目录。请在管理后台填写，详见[搜索后端说明](../src/vastarmorai-mcp-websearch/vastarmorai-mcp-websearch.md)。
- 两项 llama 鉴权设置也用于用量采集。采集器先尝试启动参数中的 `--api-key` 和 `--api-key-file`，再尝试上述两个变量，使用找到的首个可用值。未提供密钥时无法访问要求鉴权的指标。更新时，维护助手会核验运行实例，只在内存中保留这两项鉴权设置用于恢复服务。无法核实时，先从原启动环境停止服务，维护完成后再用原设置启动。不要把密钥、令牌或实际环境内容贴到日志、截图和问题报告中。

### 临时设置、查看和恢复

先选择“停止服务并退出”。在同一终端中逐条执行。最后一行只取消当前终端的设置，不会移动或删除数据。临时设置只传给此终端随后启动的子进程。双击桌面图标通常不会继承另一终端的设置，已运行的窗口和后台也不会自动重新读取。

**Windows PowerShell** 示例使用 0.12.0，换版本时请替换目录名。

```powershell
$env:VASTARMORAI_STATE_DIR = "D:\vastarmorai\state"
$env:VASTARMORAI_STATE_DIR
& "$env:LOCALAPPDATA\Programs\vastarmorai\0.12.0\vastarmorai-gui.exe"
Remove-Item Env:VASTARMORAI_STATE_DIR -ErrorAction SilentlyContinue
```

**Linux Bash**

```bash
export VASTARMORAI_STATE_DIR="$HOME/vastarmorai/state"
printenv VASTARMORAI_STATE_DIR
vastarmorai-gui
unset VASTARMORAI_STATE_DIR
```

### 长期使用

- Windows 在“编辑账户的环境变量”的用户变量中新增 `VASTARMORAI_STATE_DIR`，填入绝对路径。恢复时删除该用户变量。注销再登录，使桌面启动的程序也能继承。
- Linux Bash 只需在新终端使用时，把上例的 `export` 行写入 `~/.bashrc`，恢复时删去该行并打开新终端。桌面会话若支持 `environment.d`，可在 `~/.config/environment.d/90-vastarmorai.conf` 中单独写一行 `VASTARMORAI_STATE_DIR=/home/user/vastarmorai/state`，将 `user` 改成实际用户名。删除该行可恢复。重新登录后检查启动页。桌面环境若未传递该值，请改从设置过变量的终端启动。

### 安装版用户目录

以下为系统提供的基准目录。程序在各目录下创建 `vastarmorai` 子目录。Linux 仅采用绝对路径，忽略空值和相对路径。变更这些变量可能影响同一会话中的其他应用。安装版在 `layout.json` 中登记目录。已有数据时，请勿直接切换部分目录，若提示路径不一致，请先恢复原设置。

| 名称 | 用途与取值 | 缺省行为 |
| --- | --- | --- |
| `LOCALAPPDATA` | Windows 当前用户的本地应用目录，如 `C:\Users\用户\AppData\Local` | 无有效绝对路径时，用户文件以主目录下的 `AppData\Local` 为基准，分为 `config`、`data`、`state`、`cache` |
| `XDG_CONFIG_HOME` | Linux 配置、密钥、推荐清单和预设的父目录 | `~/.config` |
| `XDG_DATA_HOME` | Linux 会话、附件、统计、凭据和资料的父目录 | `~/.local/share` |
| `XDG_STATE_HOME` | Linux 运行记录和默认日志的父目录 | `~/.local/state` |
| `XDG_CACHE_HOME` | Linux 桌面缓存和更新下载的父目录 | `~/.cache` |

## 构建和测试的可选设置

以下变量仅影响对应步骤。设置方式与临时示例相同，替换变量名和值即可。

| 名称 | 用途和取值示例 | 缺省行为 |
| --- | --- | --- |
| `VASTARMORAI_LLAMA_SOURCE` | 本地 llama.cpp **源码 Git 仓库**路径，如 `/work/llama.cpp`，须包含 `ui/chat/source-lock.json` 锁定的提交 | 复用已验证的源码缓存或按锁文件获取源码。运行时的安装路径另由 `llamaServer.installDirectory` 控制。 |
| `CHROME_BIN` | 测试用 Chrome、Chromium 或 Edge 的可执行文件路径，如 `/usr/bin/chromium` | 浏览器测试按平台尝试已知安装位置。CI 先探测并设置，独立运行文档图检查时必须提供。 |
| `VASTARMORAI_BROWSER_TMPDIR` | 指定管理端浏览器测试的可写临时父目录，如 `/tmp`，便于缩短套接字路径 | 先尝试系统临时目录，Linux 还会尝试 `XDG_RUNTIME_DIR`。显式设置后只尝试指定位置。每次测试创建并清理自己的子目录。 |
| `XDG_RUNTIME_DIR` | Linux 当前登录会话的私有运行目录，如 `/run/user/1000` | 由系统设置。未设置时不作为管理端测试候选目录。 |
| `RUN_LARGE_ARCHIVE_TEST` | 设为 `1` 执行约 97 MiB 的大记录会话归档测试 | 未设置或其他值时跳过这一项。CI 设为 `1`。 |

```bash
VASTARMORAI_LLAMA_SOURCE="$HOME/src/llama.cpp" ./vastarmorai-dev.sh --BuildUi
RUN_LARGE_ARCHIVE_TEST=1 ./vastarmorai-dev.sh --Test
```

## 项目内部变量和过滤规则

以下表格说明脚本或程序实际传入的值及生效范围。无需在用户环境中设置内部变量，未进入对应流程时程序不会主动提供这些值。

| 名称 | 设置者及取值 | 作用与默认行为 |
| --- | --- | --- |
| `VASTARMORAI_LOG_LEVEL` | 监管器覆盖为 `logging.level`，可选 `INFO` 或 `DEBUG` | 托管子进程日志级别，缺省 `INFO`，调试级别记录更详细 |
| `VASTARMORAI_PROCESS_TOKEN` | 启动器为受管进程生成的 `<归属令牌>` | 辅助核验进程归属，不能靠用户预设代替 |
| `VASTARMORAI_SESSION_LIVE_KEY` | 监管器向网关传入 `<实时会话密钥>`，对其他角色清除 | 鉴权实时会话通道，网关取用后移除，缺失时无该通道凭据 |
| `VASTARMORAI_FAKE_RECORD_FILE` | 测试脚本传入临时 JSONL 文件路径 | 记录模拟模型的行为，未设置时不记录 |
| `VASTARMOR_WEBUI_VERSION` | 聊天前端构建注入应用版本，如 `0.12.0` | 生成网页版本标识 |
| `LLAMA_BUILD_NUMBER` | 聊天前端构建按锁文件注入 `b` 加构建号 | 记录上游构建版本 |
| `LLAMA_UI_OUT_DIR` | 聊天前端构建设为 `./dist` | 将网页输出到临时构建目录内 |

### 监管器清除的 llama-server 参数

以下 12 项即使设在系统或终端中，受管模型进程也不会继承。直接运行独立的 llama-server 不经过此处理。

| 清除项 | 原因及在 vastarmorai 中的配置方式 |
| --- | --- |
| `LLAMA_ARG_MODEL` | 避免强制切到单个权重，修改 `modelsPreset` 对应 INI 的 `model` |
| `LLAMA_ARG_MODEL_URL` | 避免从 URL 改写模型来源，先准备本地模型并在预设中引用 |
| `LLAMA_ARG_HF_REPO` | 避免改从远端仓库加载，在 `modelsRoot` 下准备模型 |
| `LLAMA_ARG_DOCKER_REPO` | 避免切换为容器仓库模型，使用本地模型和预设 |
| `LLAMA_ARG_HOST` | 模型服务由监管器绑定回环地址，对外入口由网关管理 |
| `LLAMA_ARG_PORT` | 端口需与探测和网关一致，使用 `llamaServer.preferredPort` 和 `startup.llamaPortSearchLimit` |
| `LLAMA_ARG_MODELS_DIR` | 防止模型扫描范围漂移，使用 `llamaServer.modelsDirectory` |
| `LLAMA_ARG_MODELS_PRESET` | 防止绕过所选预设，使用 `llamaServer.modelsPreset` |
| `LLAMA_ARG_API_PREFIX` | 保持模型接口路径与网关一致，使用内置路由 |
| `LLAMA_ARG_STATIC_PATH` | 保持聊天资源与程序版本一致，网页由网关提供 |
| `LLAMA_ARG_UI` | 监管器固定传入 `--ui` 启用模型端原生页面，面向用户的聊天页面由网关提供 |
| `LLAMA_ARG_NO_UI` | 防止与监管器传入的 `--ui` 冲突，不能用此变量关闭托管模型端页面 |

### 桌面与项目自动化

以下变量由项目代码处理，无需手动设置。缺少测试驱动提供的地址或路径时，对应用例无法运行。缺少版本或摘要时，工作流会阻止发布。

| 名称 | 与本项目的关系 |
| --- | --- |
| `QTWEBENGINE_DISABLE_SANDBOX`、`QTWEBENGINE_CHROMIUM_FLAGS`、`QTWEBENGINE_REMOTE_DEBUGGING` | 桌面启动时清除外部沙箱禁用开关、Chromium 参数和调试端口，保留沙箱并避免开放远程调试 |
| `QA_CHAT_URL`、`QA_ADMIN_URL`、`QA_MODEL_URL` | 跨界面测试注入聊天、管理和模拟模型的本机 HTTP 地址及动态端口 |
| `QA_ARCHIVE_DB` | 跨界面测试注入临时会话 SQLite 路径，以上四项仅供测试驱动使用 |
| `PROJECT_PYTHON` | 当前平台项目虚拟环境的 Python 路径 |
| `INPUT_TAG`、`RELEASE_TAG` | 手动输入和解析后的版本标签，形如 `vastarmorai-v0.12.0`，普通验证可无发行标签 |
| `TAG_OBJECT`、`SOURCE_COMMIT` | 标签对象及实际源码提交的 Git 标识，发布前再次核对 |
| `BUILT_PACKAGE_SHA256` | 构建步骤输出的 64 位十六进制安装包摘要，验包步骤必须与之匹配 |
| `RELEASE_SHA256` | 只读任务绑定本轮发布文件和版本信息的摘要，发布任务复核一致后才上传 |
| `SOURCE_DATE_EPOCH` | 构建 DEB 时固定为 `0`，统一打包时间戳，无需在终端设置 |
| `DEBIAN_FRONTEND` | 安装助手在获得系统授权后固定用 `noninteractive` 执行包管理命令，避免等待终端输入 |
| `DPKG_MAINTSCRIPT_PACKAGE`、`DPKG_MAINTSCRIPT_ARCH`、`DPKG_MAINTSCRIPT_NAME` | dpkg 调用维护脚本时提供包名 `vastarmorai`、架构 `amd64` 和当前脚本名。任一缺失或不匹配时拒绝执行，请通过系统包管理器操作 |

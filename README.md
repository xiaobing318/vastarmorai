# vastarmorai 使用指南

vastarmorai 在本机运行 llama.cpp 模型，通过聊天网关提供聊天、资料检索和联网搜索。独立的本机管理后台可以配置 MCP 服务、查看日志、统计用量并管理会话。

- **使用便携包**请先准备 llama.cpp 和模型。程序已包含 Python 运行环境和两套网页资源。
- **从源码开发**请从 [开发指南](docs/development.md) 开始。Windows 使用 `vastarmorai-dev.ps1`，Linux 使用 `vastarmorai-dev.sh`。

## 1. 下载并解压

从 [GitHub Releases](https://github.com/xiaobing318/vastarmorai/releases) 的同一版本下载对应平台的压缩包和 `SHA256SUMS`。以下以 `0.11.0` 为例，使用其他版本时请替换版本号。

| 平台 | 压缩包 | 校验通过后的解压方式 |
| --- | --- | --- |
| Windows 11 x64 | `vastarmorai-0.11.0-windows-x86_64.zip` | 右键 ZIP，选择“全部解压缩” |
| Ubuntu 26.04 x64 | `vastarmorai-0.11.0-linux-x86_64.tar.gz` | 在下载目录运行 `tar -xzf vastarmorai-0.11.0-linux-x86_64.tar.gz` |

解压前，在下载目录验证归档。Windows PowerShell 运行 `Get-FileHash .\vastarmorai-0.11.0-windows-x86_64.zip -Algorithm SHA256`，与校验清单中同名文件的摘要逐位核对。Ubuntu 运行 `sha256sum --check --ignore-missing SHA256SUMS`，确认相应归档显示 `OK`。摘要不符时停止操作并重新获取文件。

完整保留解压后的程序目录，包括 `_internal/`。版本写在 `VERSION.txt` 中。在程序目录运行 Windows 的 `.\vastarmorai-cli.exe --Version` 或 Ubuntu 的 `./vastarmorai-cli --Version`，本例将显示 `vastarmorai-cli 0.11.0`。

## 2. 准备 llama.cpp 和模型

默认预设 [SmartXH.ini](configure/SmartXH.ini) 使用 Qwen3.8-27B 的 UD-Q8_K_XL 主模型、F16 投影文件和内置 MTP。请单独准备兼容的 llama.cpp 构建、配套库及权重。默认布局如下。

```text
部署目录/
├─ vastarmorai-0.11.0-windows-x86_64/
│  ├─ vastarmorai-cli.exe
│  ├─ vastarmorai.json
│  ├─ vastarmorai.schema.json
│  └─ configure/SmartXH.ini
├─ llama.cpp-bin/
│  └─ bin/llama-server.exe
└─ ModelsData/TransformerModels/
   └─ SmartXH/
      ├─ SmartXH.gguf
      └─ mmproj-F16.gguf
```

Ubuntu 的程序目录是 `vastarmorai-0.11.0-linux-x86_64/`，两个可执行文件均无 `.exe` 后缀。

如果安装位置不同，编辑 [vastarmorai.json](vastarmorai.json) 的 `llamaServer` 对象。

| 字段 | 默认值 | 路径基准 |
| --- | --- | --- |
| `installDirectory` | `../llama.cpp-bin` | 配置文件所在目录，指向包含 `bin/` 的目录 |
| `modelsRoot` | `../ModelsData/TransformerModels` | 配置文件所在目录 |
| `modelsDirectory` | `SmartXH` | `modelsRoot` 下已存在的扫描目录 |
| `modelsPreset` | `./configure/SmartXH.ini` | 配置文件所在目录，INI 中的模型路径从 `modelsRoot` 解析 |

运行配置的 `configurationVersion` 为数值 `4`。更换模型前先停止服务，核对模型目录、主文件和投影文件，再执行检查并启动。其他预设与显存调整见 [模型预设指南](configure/README.md)。

## 3. 启动并打开聊天页面

在程序目录打开终端，先运行检查。确认检查通过后，单独运行启动命令。

| 平台 | 检查运行环境 | 前台启动 |
| --- | --- | --- |
| Windows PowerShell | `.\vastarmorai-cli.exe --Doctor` | `.\vastarmorai-cli.exe --Start` |
| Ubuntu Bash | `./vastarmorai-cli --Doctor` | `./vastarmorai-cli --Start` |

直接运行程序且不传参数，或在 Windows 双击 `vastarmorai-cli.exe`，都会使用默认配置前台启动。保持终端打开，按 `Ctrl+C` 停止前台服务。希望启动就绪后返回终端时，改用 `--Start --Detach`。

启动就绪后打开 [本机聊天页面](http://127.0.0.1:31810/)。管理页面只接受本机访问。网关与管理端口固定，其余进程在首选端口被占用时按配置顺延。修改端口后重启整套服务，用 `--Status --Json` 查看实际地址。

| 入口或进程 | 默认端口 |
| --- | --- |
| 聊天网关 | 31810 |
| 本机管理后台 | 31811 |
| llama-server | 31812 |
| vastarmorai-mcp-materials | 31813 |
| vastarmorai-mcp-websearch | 31814 |

### 常用命令

在平台对应的程序名后加一行中的参数。参数区分大小写，每次选择一个主操作。

| 参数 | 用途 |
| --- | --- |
| `--Help` | 单独显示帮助 |
| `--Version` | 显示程序版本 |
| `--Doctor` | 检查配置、模型路径、前端资源和端口等，不启动服务 |
| `--Start`、`--Restart` | 前台启动或重启，增加 `--Detach` 切换为后台运行 |
| `--Status` | 查看运行状态，增加 `--Json` 输出 JSON |
| `--Stop` | 停止整套服务，增加 `--RunId` 和状态记录中的 32 位小写十六进制运行 ID 可限制停止目标 |
| `--Logs` | 查看当前或最近一次运行的日志，默认每份取末尾 100 行 |
| `--Logs --Role llama --Lines 80 --Follow` | 查看模型最近 80 行日志并跟随新增内容，按 `Ctrl+C` 退出查看 |

日志行数 `--Lines` 接受正整数。`--Role` 可选 `launcher`、`supervisor`、`gateway`、`llama` 或具体的 MCP 实例 ID。

除帮助和版本外，以上操作都可增加 `--RuntimeConfig` 和完整的配置文件路径。命令行相对路径以当前终端目录为准。每次操作需指向同一份配置，文件位置决定对应的运行记录。即使配置内容已损坏，也可以使用原路径查看状态、读日志或停止已登记的实例。

如需独立配置，先将完整的 `vastarmorai.json` 复制为同目录的 `vastarmorai.local.json`，调整设置后再按以下示例使用。

```bash
./vastarmorai-cli --Start --Detach --RuntimeConfig ./vastarmorai.local.json
./vastarmorai-cli --Status --Json --RuntimeConfig ./vastarmorai.local.json
./vastarmorai-cli --Stop --RuntimeConfig ./vastarmorai.local.json
```

命令成功退出码为 `0`，操作失败为 `1`，参数错误为 `2`，用户中断为 `130`。检查提示缺少文件时按完整路径核对文件名。模型无法加载时运行 `--Logs --Role llama` 查看原因。服务尚未就绪时，检查 `--Logs --Role supervisor`。

### 服务如何协作

```mermaid
flowchart TB
  DEV["vastarmorai-dev.ps1 / .sh"] --> SUP["服务监管器"]
  CLI["vastarmorai-cli"] --> SUP
  SUP -.->|托管| ADMIN["本机管理服务 · 监管器内线程"]
  SUP -.->|启动与监控| GW["独立网关进程"]
  SUP -.->|启动与监控| LLAMA["llama-server"]
  SUP -.->|启动与监控| MATERIALS["MCP Materials"]
  SUP -.->|启动与监控| SEARCH["MCP WebSearch"]
  CHAT["聊天页面"] -->|聊天请求| GW
  MANAGER["管理页面"] -->|本机鉴权访问| ADMIN
  GW -->|模型请求| LLAMA
  GW -->|资料检索| MATERIALS
  GW -->|网络搜索| SEARCH
  ADMIN --> DATA["会话与统计数据"]
  GW --> DATA
```

虚线表示进程管理，实线表示调用和数据访问。源码和便携程序共用监管器，它启动模型、MCP 实例和独立网关进程，在自身线程中托管管理端。网关提供聊天页面并分发模型与 MCP 请求。管理页面直接连接本机管理端，管理接口和登录凭据不经聊天网关转发。

## 4. 管理 MCP 实例

在部署机器上打开 [本机管理后台](http://127.0.0.1:31811/)，首次登录密码为 `xbyang`。请登录后立即在顶栏更改密码。顶栏还可切换中英文和退出。改密成功后，用新密码重新登录。运行服务的账号需要能在安装目录的 `.runtime` 下写入配置锁，即使通过 `VASTARMORAI_STATE_DIR` 单独存放运行状态，共用安装密钥的实例仍在该处协调配置读写。

“服务管理”显示每个实例的完整 ID、运行状态和实际端口，在这里停止实例，再在磁盘上更新资料、推荐清单，或在源码部署中更新该实例的 Python 实现。便携包中的 MCP 程序已编入共享可执行文件。切换版本时请停止整套服务，再从独立的版本目录启动。点击启动后，待实例就绪即可重新连接，停止的实例在整套服务重启后保持停用。临时刷新运行中的实例可直接选择重启，聊天客户端的 MCP 连接地址始终使用网关的 `/<实例 ID>/mcp` 路径。

打开 **MCP Servers**，在左侧按实例 ID、运行状态和实际端口选择服务，在右侧查看或修改配置。也可以从“服务管理”展开实例，点击“实例设置”直接进入。已从磁盘配置移除、类型已变更或新增后待重启的实例提供“实例详情”入口，点开可查看只读原因。

- **vastarmorai-mcp-materials** 的设置页管理资料目录、默认与最大结果条数、单条和总字符上限。相对路径以部署配置文件为基准。[工具与资料目录说明](src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.md)
- **vastarmorai-mcp-websearch** 的设置页管理搜索后端、安装级密钥和推荐清单路径。当前版本的 `auto` 目录为空，`web_search` 会返回 `provider_unavailable`。如需搜索，可手动配置下列说明中的商业 API。已有公开网址时可继续用 `web_open` 和 `web_find` 核对原文。更换付费后端的密钥会影响同一安装内使用该后端的实例，保存前请核对当前配置的实例列表。同一安装下用另一份配置启动的实例，会在下一次付费上游搜索时读取新密钥。密钥留空保留原值。可在磁盘编辑分组及网址，应用更改并在客户端重新连接 MCP 后读取新的工具说明。[推荐清单](configure/websearch-references.json) · [搜索后端说明](src/vastarmorai-mcp-websearch/vastarmorai-mcp-websearch.md)

同一类型可以运行多个实例，在 `vastarmorai.json` 的 `mcpServers` 中为每个实例填写唯一 ID。排障时，`--Logs --Role <实例 ID>` 可查看对应进程的日志，`--Stop` 会关闭整套服务。

## 5. 阅读用量统计

“用量统计”显示本安装从开始采集以来观测到的 llama-server Token 统计，输入分为新处理和缓存复用两部分，两者与生成输出相加一次，点击日历中的日期可查看模型和这三项用量，周视图以周一为起点，统计按 `Asia/Singapore` 划分自然日。累计量是采样下限，模型可能在两次读取之间卸载，异常退出也可能留下缺口，突增若跨过午夜且无法拆分，会归到采样结束日并标出日期归属的不确定性。请结合图例阅读单日峰值和活跃天数。

中英文摘要都使用 K、M、B 等数量级。例如 787,898 个 Token 显示为 787.9K，悬停或查看明细可读到完整数值。任务时长使用 h、m、s，连续活跃天数使用 days。

最长任务以正式聊天入口中一条用户需求为单位，包含后续推理、工具执行和等待时间。系统只比较收到可靠完成事件的任务。同一会话先后完成 60 分钟和 23 分钟的两个需求，最长任务为 1 小时，直接打开内部 llama-server 端口不会产生正式聊天任务记录。统计只保留计数、任务标识与时间。

## 6. 查看与管理会话数据

登录管理后台，打开 **会话数据 / Session Data** 页面，台账按最近活动列出会话标题、用户提问数和模型。长标题在单行内显示，鼠标悬停时向左滚动到末尾。用键盘或触屏选择标题也能阅读全名。选择“查看会话”进入详情，返回时可从原来的位置继续浏览。

在聊天页发出第一次提问后，即可从台账进入生成中的会话。若助手回复还没有出现，可在分支图中等待它出现并选中。选中正在生成的回复后，正文、推理和工具信息会在原位更新。新回复和新分支出现时，手动选择即可查看，当前选点、展开状态和阅读位置会保留。归档完成后，同一节点会显示最终内容。管理页断开连接时会保留已收到的内容，并在连接恢复后补取更新。如果生成端离线，且中间的一段文字尚未归档，需要等待聊天页恢复传输或最终归档到达。附件原件和完整消息 JSON 在相应版本归档后提供下载。

详情上方的分支图按消息的父子关系连线。打开时定位到 WebUI 当前节点。选择任一节点，下方就会按顺序显示从起点到该节点的对话。要比较同一问题的两版回答，依次选择两个回答节点即可。工具调用下可展开并选择各条结果，正文中还可展开模型推理、查看附件或下载完整消息。在窄屏上可以横向移动分支图。较长的文字显示省略号，鼠标停留 300 毫秒后以每秒 50 像素滚动，末字露出后停住，移开后回到开头。启用系统的减少动态效果设置时，文字保持静止。使用触屏或键盘选择节点即可在下方阅读正文。

首次部署时，使用本次安装的 WebUI 发送提问，聊天页会同步新消息、编辑、重新生成和分叉。不同浏览器配置文件、域名和端口各有自己的历史。浏览器和服务器暂时断开时，待同步数据随浏览器本地存储保留，重新连接后继续传输。若尚未上传的唯一副本被清除，或浏览器存储已满且无法留下副本，这部分内容无法从服务器恢复。

新版会为已经发送的上传附件保存原件和 WebUI 导出时使用的表示。管理员可在详情中下载已归档的原件。历史附件如果只存过转码图片或提取的文字，详情会标明仅有 WebUI 保存的版本。浏览器删除聊天后，后台继续保留已归档的内容。单条完整消息 JSON 和单个附件原件各自最多为 950,000,000 字节。会话头最多为 128 MiB。解析消息时，大段内嵌的标准 Base64 媒体单独处理，其余内容（包括提问、回答和工具结果）合计最多为 128 MiB。每批提交清单最多为 32 MiB。遇到超限，聊天页会提示“会话归档未完成，内容超过服务端接收上限”。

正在上传的消息、附件及清单按分片预留暂存容量，每个来源最多同时占用 2 GiB，整个网关最多 4 GiB。单项传完并通过摘要校验就会释放这部分额度，所以一个会话可以分次传入超过 2 GiB 的内容。网络中断、可用磁盘不足或暂存容量用尽时，聊天页会提示检查网络和存储，并稍后重试。每批内容通过完整性校验后发布，后台同步期间仍可阅读上次完整归档和已收到的实时内容。

在台账中可以删除单条会话，也可勾选本页多条会话后统一确认。首页最多合并显示 128 个实时会话和 20 个归档会话，最多可一次删除 148 个会话。删除后，后台无法再查看该会话或下载对应附件。SQLite 已释放的数据页、日志及已有备份仍可能含有旧内容，磁盘副本和备份需分别管理。刷新 WebUI、重试传输或回补旧历史都不会恢复这条记录。用户在原会话再次主动发送提问后，WebUI 才会把该浏览器当时仍保有的完整会话重新归档。

如果续聊时服务器暂时不可达，而浏览器在发送前已收到本次删除的确认，连接恢复后会自动重新归档。如果浏览器此前未获知本次删除，且服务器也未收到此次发送的首次登记，就无法判断发送和删除的先后。此时聊天页会提示用户再次发送提问，以恢复归档。

### 会话库与备份

首次部署时，请使用发行包随附的配置，从全新的状态目录启动。会话和附件默认保存在程序目录的 `.runtime/<配置路径摘要>/sessions.sqlite3` 文件中，设置 `VASTARMORAI_STATE_DIR` 可指定其他状态根。配置路径摘要来自部署配置文件的规范化绝对路径。若页面提示会话库格式不受支持，请停止本次运行，指定新的空状态目录并重新启动。

同时运行多个版本时，为每个实例选择不同且空闲的 `gateway.port` 和 `admin.port`。从不同工作目录管理同一实例时，始终指向相同的配置文件和状态根。如果设置了 `VASTARMORAI_STATE_DIR`，建议使用绝对路径，相对路径会随当前工作目录变化。

备份时先用 `--Stop` 停止该配置的整套服务，再复制会话库和同名的 `-wal`、`-shm`、`-journal` 文件（如存在）。在同一版本恢复时，将停机备份的全部文件一起放入目标配置的状态子目录，再启动服务。发行包和会话备份应分别保存。

## 7. 查看本次启动的日志

登录管理后台，打开 **日志 / Logs**。默认显示 `supervisor.log` 的末尾，左侧按启动器、监控器、网关、llama-server 和各 MCP 实例列出日志。展开来源并选择文件即可查看原文，前台启动可能没有 `launcher.log` 文件，尚未产生日志的来源会显示“尚无日志”。

当前 `.log` 文件约每秒更新一次，向上滚动或暂停可留在当前阅读位置，选择“回到最新”继续跟随。需要回看时，可加载更早的行，也可展开同一来源选择轮转备份，例如 `gateway.log.1` 是最近一份备份。若轮转已替换或淘汰正在阅读的内容，页面会给出提示。行号指当前阅读窗口中的位置。这里只显示本次启动的文件，其他启动批次的日志可在配置的 `logging.directory` 下按运行 ID 查找。

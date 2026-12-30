# vastarmorai 数据目录与环境变量

## 1. VASTARMORAI_HOME 的作用

`VASTARMORAI_HOME` 是项目唯一对用户开放的运行环境变量。它指定存放配置、密钥、资料、数据库、日志和缓存的根目录，下文用 `H` 表示。源码版与安装版采用相同的规则。使用同一个根目录时，两者共享配置和数据，同一份配置只能启动一套服务。

Linux 新启动的桌面程序、命令行、网关和独立 MCP 优先读取[用户级配置文件](#5-linux-设置方法)。只有文件不存在时才读取环境变量。Windows 仍读取环境变量。使用环境变量时，变量未设置或值为空才会采用平台默认位置。指定目录后直接使用该路径，不再追加 `vastarmorai`。请选用自己有读写权限的专用目录，避免与其他人共享密钥和会话。

## 2. 默认数据目录

| 平台 | 默认的 H | 系统路径不可用时 |
| --- | --- | --- |
| Windows | `%LOCALAPPDATA%\vastarmorai` | 在当前用户主目录下使用 `AppData\Local\vastarmorai` |
| Linux | `$XDG_DATA_HOME/vastarmorai` | 系统数据目录未设置或不是绝对路径时使用 `~/.local/share/vastarmorai` |

环境变量应为本机绝对路径，或展开 `~` 后得到的绝对路径。支持中文和空格，在终端请给路径加引号。请直接指定实际路径，避免使用 `..`、符号链接或 Windows 目录联接。显式指定的目录无效或无法写入时，程序会报错，请修正路径或权限后再试。

## 3. 数据目录结构

新建配置或执行 `vastarmorai-cli --Initialize` 后可查看默认配置路径。运行文件、日志和缓存按需创建。以下布局适用于默认位置和自定义位置。

```text
H/
├── .home.lock
├── config/
│   ├── vastarmorai.json
│   ├── vastarmorai.schema.json
│   ├── vastarmorai-secrets.json
│   ├── layout.json
│   ├── managed-configs.json
│   ├── .settings/
│   ├── configure/
│   └── profiles/<配置标识>/vastarmorai.json
├── data/
│   ├── src/vastarmorai-materials/
│   ├── src/data/
│   └── <配置路径摘要>/
│       ├── sessions.sqlite3
│       ├── analytics.sqlite3
│       ├── resource-monitor.json
│       ├── resources.sqlite3
│       ├── materials.sqlite3
│       ├── materials.registration.json
│       ├── materials.activation.json
│       ├── materials.import.json
│       ├── materials-backup-<标识>/
│       ├── knowledge-intake-<库标识>.sqlite3
│       ├── knowledge-intake-<库标识>.preview.json
│       └── admin-auth.json
├── state/
│   ├── <配置路径摘要>/<运行 ID>/
│   ├── standalone/
│   └── logs/<运行 ID>/
└── cache/
    ├── <配置路径摘要>/
    │   ├── materials-vectors.sqlite3
    │   ├── knowledge/
    │   ├── vision-calibration.json
    │   ├── materials-reviews-<库标识>.json
    │   └── materials-wechat-<库标识>.json
    ├── webengine/
    └── updates/
```

- `config` 保存运行配置、搜索密钥、布局登记和设置事务。`configure` 包含模型预设、同名嵌入检索配置与搜索推荐清单。`--RuntimeConfig` 只能选择当前根目录的默认配置或已登记的配置。V7 的主模型和嵌入模型共用引擎和模型根目录，各自使用独立的预设。
- `data` 保存内置资料模板，以及每份配置独立的资料库、会话、附件、统计和管理员凭据。`materials.sqlite3` 保存官网和录入资料的已发布版本。`knowledge-intake-<库标识>.sqlite3` 另存私有队列、批次快照和预览记录。搜索密钥由同一根目录的各份配置共享。
- `state` 保存实例锁、进程记录和每次启动生成的内部文件。运行目录可能含有临时密钥和嵌入服务连接信息，请勿共享。独立 MCP 的发现文件位于 `standalone`。所有受管日志固定写入 `state/logs/<运行 ID>/`。
- `cache` 保存桌面网页缓存、更新下载、可重建的官网与录入向量索引、按配置校验的并发校准结果。这里还包含本机的识别草稿、官网审核缓存和微信补采进度。缓存文件不随资料库导出，能核对的[已确认限制](materials-sync.md#哪些审核决定随资料迁移)另存于资料库。请勿把整个目录当作临时文件删除。`.home.lock` 用于协调运行和卸载清理，退出后仍会保留，请勿手动删除。

程序文件、原生安装维护记录、外部模型、用户另选的外部资料及主动导出的文件单独管理。

同一份配置的内置资料实例共享 `materials.sqlite3`，自定义资料目录独立使用。**首次启动前即可导入。** 新建配置后，在桌面启动页选择 **导入资料库…**，或执行 `vastarmorai-cli --ImportMaterials FILE`。未导入时，首次启动内置资料实例会从随包资料建库。已有库即使只含随包资料，也需明确确认替换。请勿改名覆盖运行库或复制其他机器的 `materials.registration.json`。

导入期间，`materials.import.json` 记录中断恢复所需的信息。替换成功时，`materials-backup-<标识>/` 保留原库及配套文件，位置见导入结果。它与本机文件身份关联，不能当作跨机导出件使用。发现未完成的导入时，请保留这两项和同目录的原文件，按[导入故障处理](materials-sync.md#导入中断或失败怎么办)核对。

## 4. Windows 设置方法

在 PowerShell 中逐行执行，程序路径中的版本号按实际安装版本调整。第三行从当前终端启动桌面程序，停止服务并退出窗口后再执行最后一行。

```powershell
$env:VASTARMORAI_HOME = "D:\AI\vastarmorai"
$env:VASTARMORAI_HOME
& "$env:LOCALAPPDATA\Programs\vastarmorai\0.25.0\vastarmorai-gui.exe"
Remove-Item Env:VASTARMORAI_HOME -ErrorAction SilentlyContinue
```

要为当前账户长期设置，可在系统的“环境变量”窗口中新建用户变量 `VASTARMORAI_HOME`，值填 `D:\AI\vastarmorai`，无需引号。保存后重新打开终端。桌面快捷方式仍使用旧值时，请注销并重新登录。

## 5. Linux 设置方法

### 桌面和终端共用一个目录

**从 0.13.1 开始，Linux 版支持 `vastarmorai.conf`。原版 0.13.0 不读取此文件。** 新用户可以在安装前或首次启动前设置。已有数据的用户请先看[切换目录与备份](#7-切换目录与备份)。

用当前用户在 Bash 中复制执行整个命令块。它会创建 `$HOME/Data/VASTARMORAI_HOME`，并替换已有的同名配置文件。无需 `sudo`、修改 `~/.bashrc`、注销或重启。

```bash
(
  set -eu
  umask 077
  dir="$HOME/.config/vastarmorai"
  data="$HOME/Data/VASTARMORAI_HOME"

  for path in "$HOME" "$HOME/.config" "$dir" "$dir/vastarmorai.conf" "$HOME/Data" "$data"
  do
    if [[ -L "$path" ]]
    then
      echo "请改用非链接路径 $path" >&2
      exit 1
    fi
  done

  mkdir -p -- "$dir" "$data"
  tmp=$(mktemp "$dir/.vastarmorai.XXXXXX")
  trap 'rm -f -- "$tmp"' EXIT
  printf 'VASTARMORAI_HOME=%s\n' "$data" > "$tmp"
  mv -fT -- "$tmp" "$dir/vastarmorai.conf"
)
```

文件位置固定为 `~/.config/vastarmorai/vastarmorai.conf`，不随 `XDG_CONFIG_HOME` 变化。以用户 `ethanyang` 为例，文件内容如下。

```ini
VASTARMORAI_HOME=/home/ethanyang/Data/VASTARMORAI_HOME
```

手动编辑时使用 UTF-8，只写一行，整个文件最多 8 KiB。第一个等号之后填写绝对路径，可含中文、空格和等号。请勿加引号或 `export`，程序不会执行命令或展开 `~`、`$HOME`。文件须为当前用户所有的普通文件，组和其他用户不可写。路径各层不能使用符号链接，文件不能有其他硬链接。文件存在但无法读取、格式错误或路径无效时，程序会报错，请先修正文件，不会改用其他目录。

### 仅在当前终端临时设置

**仅在没有 `vastarmorai.conf` 时生效。** 在 Bash 中逐行执行，停止服务并退出窗口后再执行最后一行。

```bash
export VASTARMORAI_HOME="$HOME/vastarmorai"
printenv VASTARMORAI_HOME
vastarmorai-gui
unset VASTARMORAI_HOME
```

`printenv` 只显示当前终端的环境变量。`source ~/.bashrc` 更新当前终端及其后续子进程的环境。桌面图标直接启动 `vastarmorai-gui`，不会主动读取 `~/.bashrc`。即使旧脚本导出了其他目录，桌面和终端也都优先使用 `vastarmorai.conf`。

## 6. 查看和取消设置

### 查看 Linux 持久设置

```bash
cat "$HOME/.config/vastarmorai/vastarmorai.conf"
```

### 核对程序实际使用的目录

安装后运行以下命令，查看 `configPath`。上例应显示 `/home/ethanyang/Data/VASTARMORAI_HOME/config/vastarmorai.json`，请按实际用户主目录核对。首次从桌面图标启动时，启动页应显示相同的数据根目录。

```bash
vastarmorai-cli --Status --Json
```

`--Status`、`--Doctor` 和 `--Logs` 不会为了查询而初始化目录。`--Help`、`--Version` 和 `--VerifyPackage` 可在数据目录无效时使用。

### 取消 Linux 持久设置

停止服务，退出所有窗口和独立 MCP，确认没有需要保留的同名 `.bak` 文件，再执行以下命令。原数据会保留，下次启动使用环境变量或默认目录。

```bash
mv "$HOME/.config/vastarmorai/vastarmorai.conf" \
   "$HOME/.config/vastarmorai/vastarmorai.conf.bak"
```

终端示例的 `unset` 和 `Remove-Item` 只取消当前终端的设置。要永久取消环境变量，请移除 Linux 登录脚本或 `~/.bashrc` 中对应的设置，或删除 Windows 用户变量，再重新登录。

## 7. 切换目录与备份

修改设置只影响之后独立启动的进程。已运行的窗口、监管器及其后续启动的受管服务继续使用原目录。维护助手按各实例登记的目录恢复。

**V7 目录**　[0.25.0](../README.md#选择用户配置) 使用 V7 配置和格式 3 资料库。新部署从空目录初始化。同版恢复前先停服备份，再核对实际配置路径、程序和资料版本。

**从旧版切换到 V7**　程序拒绝 V6 及更早配置和旧版目录布局。请先用旧版停服备份，再指定空目录初始化 V7。需要清理旧数据时，先在旧版卸载工具中核对路径及保留范围。详见[选择用户配置](../README.md#选择用户配置)。

如需另行切换数据目录，请按以下顺序操作。

1. 记下正在使用的根目录和配置路径。在原环境中选择 **停止服务并退出** 或运行 `vastarmorai-cli --Stop`，用 `--Status --Json` 核对服务已停止。关闭桌面窗口会保留后台服务。备份整个根目录前，还需停止共用该目录的其他配置和独立 MCP。
2. 将原目录备份到另一位置，妥善保护配置、密钥、数据库和随附文件。请同时保留资料库、登记文件、私有录入队列、配套的 `.preview.json` 和 `cache` 下的官网审核记录。不要在数据库仍有写入时复制。
3. 设置新路径后新建配置，或打开已在该路径初始化的配置。切换目录不会自动搬迁数据。要回到旧目录，恢复原设置后再启动。

配置路径摘要取自规范化后的配置绝对路径，长度为 24 个十六进制字符。移动配置会改变摘要。原机恢复时保留原路径和私有队列的文件身份，勿单独替换队列或画面审核登记。即便复制的文件内容一致，文件身份也可能变化。身份或记录不匹配时，系统可能暂停[公开预览](materials-sync.md#公开预览审核)。只需迁移资料时请用[导出文件](materials-sync.md#如何将资料带到另一台机器)。仅需恢复会话时，请按[会话库与备份](../README.md#会话库与备份)操作。

**出现“导入队列与当前资料库不匹配”时**　资料主库保存已发布的版本。私有队列保存未发布的原件、任务和断点。应用会核对队列中登记的资料库标识、设备号和文件编号。内容完全相同的复制件也可能不匹配。请先停服，保留现场，核对当前配置指向的原目录、资料主库、原队列及配套的画面审核登记。确认匹配后恢复原文件，再启动并核对录入任务。不要删除队列、改写文件登记或把另一份队列直接覆盖上去。找不到原文件时，单靠已发布资料无法还原未完成的任务。

**索引不可用时**　向量索引是可重建的派生缓存，另有文件登记。核对缓存目录、文件归属和权限。重建索引无法修复私有队列不匹配。

**只迁移资料**　按[双机迁移步骤](materials-sync.md#如何将资料带到另一台机器)在源机导出单版或整库，在目标机核对摘要和配置后导入。目标已有库时，向导需勾选替换确认，CLI 需明确加 `--Replace`。程序等待资料任务落库，正常停止该配置的服务，备份原库并切换。导入后需手动启动。目标机保留自己的模型设置、会话和管理员凭据，画面须在本机重审。离线副本不会收到之后的撤销和更正，请复查授权范围、资料版本与待办。

## 8. 常见错误及解决方法

| 现象 | 处理方法 |
| --- | --- |
| 路径无效或无法创建目录 | 使用可写的绝对目录，避开普通文件、文件系统根目录、`D:folder` 这样的盘符相对路径、配置模板和内置资料源目录。检查路径各层是否含有链接或联接，并确认受管文件没有硬链接。 |
| 新窗口找不到原来的会话 | 对比启动页显示的配置路径，核对终端与桌面会话使用的根目录及已登记的配置。 |
| 运行配置被拒绝 | 核对目录和已登记的配置路径。只接受 `configurationVersion` 为数值 `7` 的运行配置，请从新模板开始配置，不要直接更改旧文件的版本号。 |
| 资料库缺失或登记不符 | 保留原库、登记、私有队列和恢复日志。若目录仍有原登记、队列或向量缓存，不能按空库导入。请先核对原路径与原文件身份。 |
| 卸载时数据仍在使用 | 关闭使用同一根目录的源码版和安装版进程，确认已备份后再从对应的桌面程序选择清理。 |

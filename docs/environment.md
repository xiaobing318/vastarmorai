# vastarmorai 数据目录与环境变量

## 1. VASTARMORAI_HOME 的作用

`VASTARMORAI_HOME` 是项目唯一对用户开放的运行环境变量。它指定存放配置、密钥、资料、数据库、日志和缓存的根目录，下文用 `H` 表示。源码版与安装版采用相同的规则。使用同一个根目录时，两者共享配置和数据，同一份配置只能启动一套服务。

未设置或值为空时使用平台默认位置。设置后直接使用指定目录，不再追加 `vastarmorai`。请选用自己有读写权限的专用目录，避免与其他人共享密钥和会话。其他运行选项在启动页、管理后台或受管配置中修改。

## 2. 默认数据目录

| 平台 | 默认的 H | 系统路径不可用时 |
| --- | --- | --- |
| Windows | `%LOCALAPPDATA%\vastarmorai` | 在当前用户主目录下使用 `AppData\Local\vastarmorai` |
| Linux | `$XDG_DATA_HOME/vastarmorai` | 系统数据目录未设置或不是绝对路径时使用 `~/.local/share/vastarmorai` |

自定义值应为本机绝对路径，或展开 `~` 后得到的绝对路径。支持中文和空格，在终端请给路径加引号。请直接指定实际路径，避免使用 `..`、符号链接或 Windows 目录联接。显式指定的目录无效或无法写入时，程序会报错，请修正路径或权限后再试。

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
│       └── admin-auth.json
├── state/
│   ├── <配置路径摘要>/<运行 ID>/
│   ├── standalone/
│   └── logs/<运行 ID>/
└── cache/
    ├── webengine/
    └── updates/
```

- `config` 保存运行配置、搜索密钥、布局登记和设置事务。`configure` 包含模型预设与搜索推荐清单。`--RuntimeConfig` 只能选择当前根目录的默认配置或已登记的配置。导入 0.11.0 时指定的旧配置只用作导入源。
- `data` 保存内置资料，以及每份配置独立的会话、附件、统计和管理员凭据。搜索密钥由同一根目录的各份配置共享。
- `state` 保存实例锁、进程记录和每次启动生成的内部文件。独立 MCP 的发现文件位于 `standalone`。所有受管日志固定写入 `state/logs/<运行 ID>/`。
- `cache` 保存桌面网页缓存与安装包下载。`.home.lock` 用于协调运行和卸载清理，退出后仍会保留，请勿手动删除。

程序文件、原生安装维护记录、外部模型、用户另选的外部资料及主动导出的文件单独管理。

## 4. Windows 设置方法

在 PowerShell 中逐行执行，程序路径中的版本号按实际安装版本调整。第三行从当前终端启动桌面程序，停止服务并退出窗口后再执行最后一行。

```powershell
$env:VASTARMORAI_HOME = "D:\AI\vastarmorai"
$env:VASTARMORAI_HOME
& "$env:LOCALAPPDATA\Programs\vastarmorai\0.13.0\vastarmorai-gui.exe"
Remove-Item Env:VASTARMORAI_HOME -ErrorAction SilentlyContinue
```

要为当前账户长期设置，可在系统的“环境变量”窗口中新建用户变量 `VASTARMORAI_HOME`，值填 `D:\AI\vastarmorai`，无需引号。保存后重新打开终端。桌面快捷方式仍使用旧值时，请注销并重新登录。

## 5. Linux 设置方法

在 Bash 中逐行执行，停止服务并退出窗口后再执行最后一行。

```bash
export VASTARMORAI_HOME="$HOME/vastarmorai"
printenv VASTARMORAI_HOME
vastarmorai-gui
unset VASTARMORAI_HOME
```

要让登录时读取 `~/.profile` 的会话长期使用该路径，可把第一行写入此文件，再重新登录。桌面菜单能否读到该设置取决于桌面会话的启动方式。可先从同一终端启动程序核对路径。

## 6. 查看和取消设置

以上示例第二行查看当前终端的设置，最后一行只取消当前终端中的设置。长期设置还需删除 Windows 用户变量，或移除 Linux 登录脚本中的设置行，再重新登录。已经启动的窗口和后台服务继续使用各自启动时的目录。

`--Status`、`--Doctor` 和 `--Logs` 不会为了查询而初始化目录。`--Help`、`--Version` 和 `--VerifyPackage` 可在数据目录无效时使用。

## 7. 切换目录与备份

1. 记下正在使用的根目录和配置路径。在原环境中停止相关服务，退出桌面窗口和独立 MCP。
2. 将原目录备份到另一位置，妥善保护配置、密钥、数据库和随附文件。不要在数据库仍有写入时复制。
3. 设置新路径后新建配置，或打开已在该路径初始化的配置。切换目录不会自动搬迁数据。要回到旧目录，恢复原设置后再启动。

配置路径摘要取自规范化后的配置绝对路径，长度为 24 个十六进制字符。移动配置会改变摘要。建议将停机备份恢复到原路径。仅需恢复会话时，请按[会话库与备份](../README.md#会话库与备份)操作。

## 8. 常见错误及解决方法

| 现象 | 处理方法 |
| --- | --- |
| 路径无效或无法创建目录 | 使用可写的绝对目录，避开普通文件、文件系统根目录、`D:folder` 这样的盘符相对路径、配置模板和内置资料源目录。检查路径各层是否含有链接或联接，并确认受管文件没有硬链接。 |
| 新窗口找不到原来的会话 | 对比启动页显示的配置路径，核对终端与桌面会话使用的根目录及已登记的配置。 |
| 运行配置被拒绝 | 使用默认配置或从已导入配置中选择。不要把任意 JSON 文件复制到 `config` 后直接启动。旧配置中的 `logging.directory` 需移除。 |
| 卸载时数据仍在使用 | 关闭使用同一根目录的源码版和安装版进程，确认已备份后再从对应的桌面程序选择清理。 |

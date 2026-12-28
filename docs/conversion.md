# 录入资料的离线转换工具

人工录入 PPTX、GIF、MP4 或 WebM 时，后台用安装包内的工具生成画面。手工上传的 PDF 直接由应用内的 Qt PDF 渲染。转换在本机完成，无需启动推理服务、安装桌面版 Office 或下载编解码器。官网采集沿用自己的读取流程。

## 原件如何生成画面

| 录入原件 | 处理步骤 | 封存位置 |
| --- | --- | --- |
| PPTX | 先按演示顺序确定原始页码，重建只含可见页及所需静态资源的副本。Impress 导出 PDF，后台核对页数，再由 Qt PDF 逐页渲染 | `幻灯片 4 整页`。若第 3 页隐藏，第 4 页仍保留原号 |
| PDF | Qt PDF 直接逐页渲染，目标 108 DPI，长边最多 2,048 像素 | `PDF 第 1 页` 起连续编号 |
| GIF、MP4/H.264、WebM/VP9 | ffprobe 核对容器、编码和各帧显示时间。FFmpeg 解码到末尾，只输出选中的 PNG | `图片 第 6 帧 总览`、`视频 第 5 帧 总览`。单帧 GIF 为 `图片 总览` |

Office 包含宏、控件或外部引用时拒绝录入。PPTX 的备注和隐藏页不交给 Impress。文字与表格仍按源 XML 定位。演示动画、视频音轨和字幕不在画面提取范围内。

原件与关联内容合计最多 32 MiB，每件最多 512 个片段。PDF 页或 PPTX 可见页也各限 512 页，文字、表格和画面一起计入片段数。PPTX 整页渲染另限累计 2.56 亿像素。动态画面最长 5 分钟，单帧边长最多 32,768 像素、面积最多 4,000 万像素。每张封存 PNG 最多 16 MiB。

不超过 8 帧时保留全部。超过时将首帧到末帧的显示时间六等分，取两端和最接近各分点的帧，再从时间间隔最大的可选区段补足 8 帧。短暂出现的内容可能漏采。原帧号从 1 开始，首帧时间归零，`atUs` 由实际显示时间戳换算成微秒。

`knowledge_frames.py` 在私有队列中写完全部画面后才登记 `frameSet`，记录原件 SHA-256、策略、工具版本、页码或原帧及时间、每张 PNG 的位置与摘要。动态样本另记 `durationUs`。发布后，`manual_frames` 按版本、文档和位置引用 `blobs` 中的画面，原件单独保留。理解、独立复核和获准的预览从同一组 PNG 读取。已发布画面缺失或摘要不符时读取失败，避免换机后重绘改变证据。封存本身不授予公开权限。

## 构建 DEB 和 MSI

从源码根目录按[开发指南](development.md)准备 Python 3.14 虚拟环境及本机打包依赖。Ubuntu 26.04 amd64 用 `./vastarmorai-dev.sh --Build`，Windows x64 用 `.\vastarmorai-dev.ps1 --Build`。`scripts/build-installer.py` 在冻结程序目录调用 `stage_converters`，将 `converters/` 放在 CLI 旁，再由对应平台生成安装包。整包上限为 2,147,483,647 字节。

| 平台 | 构建输入与操作 | 运行入口 |
| --- | --- | --- |
| Ubuntu | Bash、GCC、GNU Make、binutils 和开发头文件。直接从 TDF 的 DEB 集合提取 Impress、Draw、过滤器和运行库 | `libreoffice/program/soffice.bin` |
| Windows | MSYS2 UCRT64 的 GCC、Make 和基础工具。默认根目录 `C:\msys64`，可设 `MSYS2_ROOT`。只读解析 TDF 的 MSI，用系统 `expand.exe` 解开 CAB。从同名运行库中按文件标识选 x64 版本，用同版 LibreOfficeKit 公共头编译 `scripts/impress_windows.c` | `libreoffice/program/vai-impress.exe` 在本进程内加载 `mergedlo.dll` |

两端都用 `scripts/converter_ffmpeg.sh` 从源代码构建 `bin/ffmpeg` 和 `bin/ffprobe`（Windows 带 `.exe`）。只启用本地文件和管道、所需解封装器和解码器，以及 PNG 输出。Linux 可用 MinGW-w64、msitools 和 cabextract 交叉检查 Windows 构建输入。Windows 加载器、字体和 AppContainer 仍须在 Windows 上实测。

## 来源、字体和许可文件

以下路径均相对 `converters/`。随包的 `licenses/NOTICE.md` 来自仓库的 `docs/converter-dependencies.md`，包含上游源码地址、摘要和离线重建命令。分发前应逐项核对实际文件和原始条款。

| 组件与来源 | 锁文件标注的许可 | 随包核对位置 |
| --- | --- | --- |
| The Document Foundation（TDF）LibreOffice 26.2.7.3 | MPL 2.0 及各组件许可 | `libreoffice/` 下的 `NOTICE`、`CREDITS.fodt`、`LICENSE.html` 和 `LICENSE`（Linux）或 `license.txt`（Windows）。对应源码包地址和 SHA-256 见清单中的 `sourceUrl`、`sourceSha256` |
| Windows 的 LibreOfficeKit 头文件，取自 Ubuntu 26.04 的同版 `libreofficekit-dev` | MPL 2.0 | `licenses/LibreOfficeKit/`、`licenses/libreofficekit-dev.txt`、`licenses/impress_windows.c` |
| TDF MSI 中的 Microsoft Visual C++ x64 14.44.35211.0 | Microsoft C++ Redistributable | `libreoffice/license.txt` 中的运行库条款，五个 DLL 的摘要见清单中的 `vcRuntime.files` |
| FFmpeg 项目 8.1.4、zlib 1.4 | 分别为 LGPL 2.1 或更新版本、Zlib | `licenses/` 下的 `COPYING.LGPLv2.1`、`FFmpeg-LICENSE.md`、`zlib-LICENSE.txt`、两份上游源码压缩包和 `converter_ffmpeg.sh` |
| Ubuntu 的 `fonts-noto-cjk`、`fonts-liberation`、`fonts-crosextra-carlito` | OFL 1.1 | `licenses/fonts-*.txt` 分别保存版权和许可原文 |

中英文字体随 Impress 放在 `libreoffice/share/fonts/truetype/`，无需注册系统字体。Linux 用独立的 `fonts.conf`，将 Calibri、Arial 和 Times New Roman 分别优先映射到 Carlito、Liberation Sans 和 Liberation Serif，中文可回退到 Noto CJK。Windows 使用原生字体选择机制。相同字体文件仍可能产生不同的换行或字形顺序。双语测试检查 PDF 中的字体和图片，并按字形坐标核对末行文字。

## 如何复验摘要

1. 核对**输入包**时以受信源码版本中的 `scripts/converter-dependencies.lock.json` 为准。锁中记录各平台输入的版本、HTTPS 地址、字节数、SHA-256 和许可。每次构建都核对 `.build-tools/converters/downloads/` 中的文件。备用地址也必须匹配同一摘要。`--offline` 缺少有效缓存时直接失败。升级依赖时先用上游发布摘要、签名或 Ubuntu 签名索引核实新输入，再同步源码地址、许可、版本常量与测试。
2. 复用 `.build-tools/converters/compiled/` 中的**编译产物**前，脚本会复验文件列表和摘要。FFmpeg 的缓存键包含平台、构建脚本和两份源码摘要。Windows 入口另按编译器、参数、C 源码和 SDK 摘要区分。更换 FFmpeg 工具链后要验证新编译结果，应使用独立的干净构建目录。不同编译器生成的文件摘要可能不同。
3. 生成**工具目录**时，`scripts/converter_bundle.py` 在 `manifest.json` 中记录平台、架构、所选依赖和除清单自身以外的文件摘要。`verify_converters` 重新枚举并计算摘要，对照当前锁、入口架构、关键文件和随包声明。校验通过后才将临时目录移至目标位置。应用运行时只检查清单格式、平台、架构及所需转换工具版本，逐文件校验在构建和验包时完成。
4. 校验**安装包**时，按[开发指南的隔离验包步骤](development.md#隔离验包)向 `--VerifyPackage` 提供独立可信的整包 SHA-256。CI 使用本次构建发布文件前记录的摘要，并从验过的安装包中取出工具再运行原生探针。仅凭目录中的清单无法识别文件和清单同时被替换的情况。

## 沙箱的边界

只有 Impress、ffprobe 和 FFmpeg 在 `conversion_sandbox.py` 管理的外部进程中运行。Office 解包和筛选、Qt PDF 渲染、PNG 校验在应用进程中完成。沙箱限制转换器访问文件和网络，无法证明文档安全、还原所有原始排版或判断内容能否公开。

| 约束 | Ubuntu 26.04 amd64 | Windows x64 |
| --- | --- | --- |
| 系统隔离 | 使用系统 `/usr/bin/bwrap` 及其 AppArmor 配置。分离用户、挂载、进程和网络等命名空间，移除能力。seccomp 允许线程和本地 Unix 套接字，阻止创建子进程和网络套接字 | 每次创建独立的零能力 AppContainer 和单进程 Job。先挂起，核验 SID、能力、实际读取权限及 Job 归属后再恢复。FFmpeg 和 ffprobe 使用 LPAC，Impress 因系统加载器和 MPR 依赖使用标准 AppContainer，仍可读取授权给所有应用包的资源 |
| 文件访问 | 输入、所需工具、加载器和指定系统库只读挂载。临时文件、配置和 PDF 输出分开处理 | 给任务目录中的输入和工具副本授予只读或执行权限。任务配置、临时目录和输出可写。安装目录权限保持不变 |
| 资源限制 | `prlimit` 限制地址空间 2 GiB、CPU 时间 60 秒，`taskset` 最多分配两个逻辑 CPU。`/tmp` 限 256 MiB，另检查配置目录大小 | Job 限制内存 2 GiB、用户态 CPU 时间 60 秒。父进程轮询累计写入量，超过 256 MiB 则终止 |

每次外部调用串行取得执行权，等待时间计入超时预算。Impress 默认限 60 秒，导出的 PDF 最多 64 MiB。新配置返回退出码 81 时，仅在同一次任务和原时限内重启一次。Windows 入口通过 `SAL_LOK_OPTIONS=unipoll` 在拥有窗口消息循环的线程上装载并导出，避免跨线程等待。它只接受固定输入和输出，不接受额外命令行参数。

ffprobe 和 FFmpeg 各限 60 秒，两步共用 120 秒时限。探测结果最多 16 MiB，输出 PNG 管道最多 128 MiB。超时、取消或超限时回收进程，清理临时目录。隔离或依赖不可用时转换失败。排查 Ubuntu 环境可对照 `packaging/linux/control` 和 `conversion_sandbox_linux.py` 检查系统工具及共享库。Windows 可先复测令牌和系统加载器。不要关闭隔离或改用系统路径里的转换器重试。

## 复现转换和封存测试

以下步骤使用合成文件和本机 CPU。C 探针会在回环地址开一个临时监听端口，用于验证转换器连接被拒绝。无需真实资料、模型或外部服务。

先在仓库根目录准备工具目录。下列命令只使用已核验的下载缓存。首次准备且允许联网时可去掉 `--offline`。目标目录必须尚不存在。若已经生成过，可跳过第一行直接复验。

**Ubuntu Bash**

```bash
.venv/bin/python -I -B scripts/converter_bundle.py .build-tools/converters/linux/converters --platform linux --offline
.venv/bin/python -I -B
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -I -B scripts\converter_bundle.py .build-tools\converters\windows\converters --platform windows --offline
.\.venv\Scripts\python.exe -I -B
```

第二行会进入项目的 Python 解释器。在其中运行下列代码。示例使用源码运行时的默认工具路径。复验其他目录时，只需将 `tools` 改为本机目标平台对应的绝对路径。

```python
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path.cwd()))
from scripts.converter_bundle import verify_converters

def check_converters(tools, target):
    verify_converters(tools, target)
    env = dict(os.environ, VASTARMORAI_TEST_CONVERTERS=str(tools))
    subprocess.run([
        sys.executable, "-I", "-B", "-m", "pytest", "-q", "-rs", "--tb=short",
        "tests/test_converter_bundle.py", "tests/test_conversion_sandbox.py",
        "tests/test_knowledge_motion.py", "tests/test_manual_office.py",
        "tests/test_knowledge_frames.py", "tests/test_materials_conversion_matrix.py",
    ], env=env, check=True)

target = "windows" if os.name == "nt" else "linux"
tools = Path.cwd() / ".build-tools" / "converters" / target / "converters"
check_converters(tools, target)
```

若报 `Converter manifest or file digest mismatch`，先检查工具目录与源码是否来自同一次构建。即使程序版本相同，更新下载地址或声明也可能使旧目录失效。保留原目录，在新的父目录下重新生成 `converters`，同步调整示例中的 `tools` 路径再复验。不要手改清单放行。

`VASTARMORAI_TEST_CONVERTERS` 只给测试进程使用。未设置它时，打包工具实测和整套转换矩阵会跳过。仅设置 `VASTARMORAI_TEST_SANDBOX=1` 可单独启用 C 探针。查看 `-rs` 列出的跳过原因，Ubuntu 不运行 Windows 专属检查。

用 `cases(seed=502, include_large=True)` 在 Ubuntu 实测的 44 个样本中，28 个可解析，16 个按预期拒绝，包括外链 DOCX、损坏文件、VP8 和超限样本。测试核对私有队列重读、画面摘要、位置和片段，未请求模型评分。可用以下原始序号排查抽帧或页码偏移。

| 合成样本 | 封存的原始页码或帧号 |
| --- | --- |
| PPTX | 1、2、4 |
| GIF | 1、3、4、5、6、8、10、11 |
| MP4 和短 WebM | 1、2、3、4、5、6、8、9 |
| 5 分钟 WebM | 1、26、51、101、151、200、250、300 |

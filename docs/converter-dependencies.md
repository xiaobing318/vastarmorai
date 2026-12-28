# 离线转换工具与第三方声明

安装包的 `converters/` 目录包含 Impress、视频抽帧程序、字体和许可文件。安装后无需下载工具、运行安装器或注册系统字体。本文在该目录内的副本为 `licenses/NOTICE.md`。相对路径均以 `converters/` 为起点。

## 版本与许可

| 组件 | 版本与来源 | 随包文件 |
| --- | --- | --- |
| LibreOffice Impress、Draw 和运行库 | The Document Foundation 26.2.7.3，MPL 2.0 及各组件许可 | `libreoffice/` 下的 LICENSE、NOTICE 和署名文件 |
| LibreOfficeKit C 接口（仅 Windows） | Ubuntu 26.04 的 libreofficekit-dev 4:26.2.7.3-0ubuntu0.26.04.1，MPL 2.0 | `licenses/LibreOfficeKit/` 内的原始头文件、`licenses/libreofficekit-dev.txt` 和 `libreoffice/license.txt` 内的 MPL 全文 |
| Visual C++ 运行库（仅 Windows） | 随 LibreOffice MSI 提供的 Microsoft x64 CRT 14.44.35211.0 | `libreoffice/license.txt` 中的 Microsoft C++ Redistributable 条款及 `libreoffice/program/` 中五个原始运行库文件 |
| FFmpeg、ffprobe | FFmpeg 项目 8.1.4，LGPL 2.1 或更新版本 | `licenses/COPYING.LGPLv2.1`、`licenses/FFmpeg-LICENSE.md`、完整源码和重建脚本 |
| zlib | 1.4，zlib 许可 | `licenses/zlib-LICENSE.txt` 和完整源码 |
| Noto Sans / Serif CJK、Liberation、Carlito | Ubuntu 26.04 的字体包，SIL Open Font License 1.1 | `licenses/fonts-*.txt` 保存各包的版权与许可原文 |

每个目标平台的 `manifest.json` 记录各输入的精确版本、HTTPS 地址、字节数、SHA-256 和许可，以及目录内除清单自身外每个文件的 SHA-256。构建锁为仓库的 `scripts/converter-dependencies.lock.json`。

LibreOffice 及其商标归各自权利人所有。版权归 LibreOffice 贡献者及原组件作者。此处仅选取上游安装包中的文件，保留原始二进制与版权声明。可从 [TDF 源码归档](https://downloadarchive.documentfoundation.org/libreoffice/old/26.2.7.3/src/libreoffice-26.2.7.3.tar.xz) 获取对应版本以及构建时使用的外部依赖清单。该源码包的 SHA-256 为 `61e16d05d18a55c9dcbca84836e1204d73a674fdda2cc62e8ca06032a0c7c4e4`。再分发时保留 MPL 与所有组件声明，告知收件人获取对应源码的方法，若修改受 MPL 保护的文件则同时提供其对应源码。

FFmpeg 为独立进程，使用原始源码，未启用 GPL 或 nonfree 组件。此软件部分基于 Independent JPEG Group 的工作。允许依照所附许可修改和调试这些组件。再分发时保留许可、源码包及构建脚本。字体使用上游原文件，保留作者和许可声明，不得将这些字体单独出售。上述说明不替代各组件许可原文。

## 离线重建 Windows 演示文稿转换入口

Windows 由项目自带的 `libreoffice/program/vai-impress.exe` 在隔离进程中调用同目录的 `mergedlo.dll`。该入口用 LibreOfficeKit 的 C 接口导出 PDF。编译采用与运行库匹配的 `LibreOfficeKit.h` 和 `LibreOfficeKitTypes.h`。另附 `LibreOfficeKitEnums.h` 和 `LibreOfficeKitInit.h`，便于核对演示文稿类型和初始化函数声明。原始头文件和版权声明随包保留，每份文件均有独立的锁定摘要。

将 `licenses/impress_windows.c` 与 `licenses/LibreOfficeKit/` 复制到独立可写目录。在该目录的 MSYS2 UCRT64 终端中运行以下命令。Linux 交叉编译时将 `gcc` 换为 `x86_64-w64-mingw32-gcc`。生成的入口只能由应用在受限环境内调用。

```sh
gcc -std=c11 -O2 -Wall -Wextra -Werror -municode -Wl,--no-insert-timestamp -I. impress_windows.c -ladvapi32 -o vai-impress.exe
```

## 离线重建视频工具

将 `licenses/ffmpeg-8.1.4.tar.xz`、`licenses/zlib-1.4.tar.gz` 和 `licenses/converter_ffmpeg.sh` 复制到独立可写目录，核对清单后解包。在 Linux 的 Bash 下运行以下命令。

```sh
tar xf ffmpeg-8.1.4.tar.xz
tar xf zlib-1.4.tar.gz
bash converter_ffmpeg.sh linux 4
```

Windows x64 在 MSYS2 UCRT64 的 Bash 下将最后一条改为 `bash converter_ffmpeg.sh windows 4`。产物位于 `ffmpeg-8.1.4/`。Linux 交叉检查 Windows 输入时需要 x86_64-w64-mingw32 工具链。编译器版本或目标平台不同，生成的可执行文件摘要可能不同。

构建仅启用本地文件和管道协议，读入 MP4/H.264、WebM/VP9、GIF 并输出 PNG。构建脚本包含完整配置。视频工具不链接主程序，不依赖系统 FFmpeg。

## 生成和检查工具目录

从项目根目录使用项目的 Python 3.14 运行。Ubuntu 26.04 amd64 需要 Bash、GCC、GNU Make、binutils 和标准开发头文件。Windows x64 需要 MSYS2 的 UCRT64 GCC、GNU Make 和基础 Unix 工具。MSYS2 默认目录为 `C:\msys64`，可通过 `MSYS2_ROOT` 指定。Windows 原生构建以只读模式解析 MSI 数据库，用系统的 `expand.exe` 提取嵌入的 CAB。x64 和 ARM64 运行库具有相同的安装路径，因此按 MSI 文件标识选择 x64 成员，再验证架构和各自的摘要。Linux 上交叉检查 Windows 输入还需 msitools、cabextract 和 MinGW-w64。

```sh
.venv/bin/python -I -B scripts/converter_bundle.py .build-tools/converters/linux/converters --platform linux
```

```powershell
.venv\Scripts\python.exe -I -B scripts\converter_bundle.py .build-tools\converters\windows\converters --platform windows
```

选择尚不存在的目标目录。构建仅使用摘要校验通过的输入。首次下载缓存到 `.build-tools/converters/downloads/`。有完整缓存后可加 `--offline` 禁止访问网络。脚本、目标平台和源包相同且产物摘要匹配时，复用 `.build-tools/converters/compiled/` 内的本地编译结果。

升级时对照 TDF 发布的 .sha256 摘要、FFmpeg 的 .asc 签名、zlib 源码发布和 Ubuntu 签名的 APT 索引更新锁文件，核对许可与对应源码链接，重新生成两端工具目录并在原生隔离环境运行样例。FFmpeg 8.1.4 发布签名密钥指纹为 `FCF9 86EA 15E6 E293 A564 4F10 B432 2F04 D676 58D8`。

## 运行边界

Ubuntu 使用 DEB 声明的系统库和 `/usr/bin/bwrap`。系统 AppArmor 配置为该路径授予所需的用户命名空间权限。转换器使用自己的 `libreoffice/program/` 和 `fonts.conf`，字体文件在 `libreoffice/share/fonts/truetype/`。隔离执行时使用独立的可写配置和缓存目录。首次启动 `soffice.bin` 创建配置后可能返回 81，可在同一任务的配置目录和超时预算内重启一次。

# 模型预设使用指南

聊天默认使用 `SmartXH.ini`，内置资料库默认使用 `embeddinggemma-2.ini`。单独试用模型时，按第 2 节直接启动 `llama-server`。需要聊天网关、管理后台和 MCP 服务时，按第 3 节通过 vastarmorai 启动。切换方式前先停止已启动的服务，避免重复加载。

## 1. 按场景选择预设

该目录中的预设各自对应 `TransformerModels` 下的一个同名目录，请求中的 `model` 填 INI 的段名，也就是下表文件名去掉 `.ini` 后的部分，保留大小写。

| 预设                                                 | 用途与主模型精度                         | 共享上下文（token） | 推测解码与每轮草稿上限 |
| ---------------------------------------------------- | ---------------------------------------- | ------------------: | ---------------------- |
| [SmartXH.ini](SmartXH.ini)                           | Qwen4-35B-A3B 图文对话，UD-Q6_K_XL       |              524288 | 内置 MTP，1            |
| [Qwen3.8-27B.ini](Qwen3.8-27B.ini)                   | Qwen3.8-27B 的 BF16 分片版，图文对话     |              262144 | 内置 MTP，3            |
| [Qwen4-35B-A3B.ini](Qwen4-35B-A3B.ini)               | 长上下文图文对话，UD-Q6_K_XL             |              524288 | 内置 MTP，1            |
| [Ornith-1.5-35B-A3B.ini](Ornith-1.5-35B-A3B.ini)     | 图文对话，Q6_K                           |              262144 | 内置 MTP，1            |
| [Ornith-1.5-122B.ini](Ornith-1.5-122B.ini)           | 图文对话，UD-Q4_K_XL                     |              262144 | 内置 MTP，3            |
| [gemma-4-31B-it.ini](gemma-4-31B-it.ini)             | 图文对话，Q8_0                           |              262144 | 外置 F16 MTP，3        |
| [Muse-Glimmer-1.5-30B.ini](Muse-Glimmer-1.5-30B.ini) | 图文对话，BF16                           |              131072 | 外置 BF16 DFlash-2，7  |
| [Muse-Glimmer-30B.ini](Muse-Glimmer-30B.ini)         | 图文对话，BF16                           |              131072 | 未启用                 |
| [Laguna-S-2.1.ini](Laguna-S-2.1.ini)                 | 纯文本生成，UD-Q4_K_XL                   |              262144 | 未启用                 |
| [embeddinggemma-2.ini](embeddinggemma-2.ini)         | 文本、图片和音频向量，F16                |               16384 | 不适用                 |

推测解码先草拟后续 token，再由主模型验证。MTP（多 token 预测）使用内置或外置的预测层，DFlash-2 使用独立的草稿模型成块预测。上表图文模型和默认嵌入预设需要各自 INI 中 `mmproj` 指定的投影文件。自行配置纯文本嵌入模型时可省略投影。

**Muse-Glimmer-1.5-30B** 需要同时支持 1.5 版视觉投影和 `draft-dflash2` 的 llama.cpp 构建。将以下三个文件放在 `modelsRoot/Muse-Glimmer-1.5-30B/` 下。旧版 Muse-Glimmer-30B 的分片和投影不能混用。

- `Muse-Glimmer-1.5-30B-BF16.gguf` 是完整的主模型。
- `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` 负责图片输入。
- `dflash-Muse-Glimmer-1.5-30B-BF16.gguf` 用于 DFlash-2 推测解码。

在实际运行配置中将 `llamaServer.modelsPreset` 设为 `./configure/Muse-Glimmer-1.5-30B.ini`。已有安装的配置目录若缺少该预设，先将 INI 复制到运行配置旁的 `configure/` 目录。模型原生长度为 1048576 token，预设的 8 个槽共享 131072 token。估算显存时还需计入视觉投影、草稿模型和推理缓冲区。

SmartXH 对外沿用原模型名。切换到 Qwen4-35B-A3B 时，将两个 UD-Q6_K_XL 分片的文件名前缀统一改为 SmartXH，保留分片序号及总数，配套使用同目录的 `mmproj-F32.gguf`。已有部署还需核对实际运行配置引用的 INI。嵌入模型的投影文件保持不变。

## 2. 直接运行 llama-server

### 2.1 在终端 A 启动聊天模型

以下示例使用 Linux Bash。在仓库根目录，或安装版已初始化的用户配置目录打开终端，按实际位置调整 llama.cpp 和模型路径。这里使用与默认配置相同的相邻目录。直接调用第三方 `llama-server` 时使用该程序自身的参数格式。

```bash
LLAMA_HOME="$PWD/../llama.cpp-bin"
MODELS_ROOT="$PWD/../ModelsData/TransformerModels"
PRESETS="$PWD/configure"

run_preset() (
  cd "$MODELS_ROOT" || exit 1
  exec "$LLAMA_HOME/bin/llama-server" --models-preset "$PRESETS/$1.ini" \
    --models-max 1 --host 127.0.0.1 --port 8080
)

run_preset SmartXH
```

先用 `PRESETS` 保存预设目录的绝对路径，函数再进入模型根目录启动服务，这样 `model = SmartXH/SmartXH-UD-Q6_K_XL-00001-of-00002.gguf` 就能找到主文件。直接运行时，INI 内的相对路径从进程工作目录解析。预设已指定主文件，无需追加 `-m`。`--models-max 1` 限制同时加载的模型数量。

在终端 B 确认服务地址并查看模型列表。直接启动时，`llama-server` 也可能列出个人 Hugging Face 缓存中的模型。下面的查询需要 wget 和 jq。

```bash
BASE=http://127.0.0.1:8080
wget -qO- "$BASE/models" | jq .
```

### 2.2 切换模型或生成向量

在终端 A 按 `Ctrl+C` 停止当前服务，等命令行提示符返回后再启动下一个模型。例如，切换到 Qwen4 时运行 `run_preset Qwen4-35B-A3B`，并将终端 B 请求中的模型名同步改为 `Qwen4-35B-A3B`。

将 ModelScope 的 [主模型](https://www.modelscope.cn/models/unsloth/embeddinggemma-2-GGUF/file/view/master/embeddinggemma-2-F16.gguf) 和 [投影器](https://www.modelscope.cn/models/unsloth/embeddinggemma-2-GGUF/file/view/master/mmproj-F16.gguf) 放在同一目录 `TransformerModels/embeddinggemma-2/`。下载时只在下载进程内关闭代理。以下摘要对应同一修订 `a8414f04e3d306014570a3b94ad65596d6bf003e`。

| 文件 | SHA-256 |
| --- | --- |
| `embeddinggemma-2-F16.gguf` | `0d4350867eddbb94af485501a3d07e9374c47779d88f8a39cd1abd6a8e2d0901` |
| `mmproj-F16.gguf` | `74bf65c860d292a1eebafd7ca85b44532a2528f03017f9204fe1695916d2c66f` |

准备好权重后，在终端 A 启动独立嵌入服务。

```bash
run_preset embeddinggemma-2
```

在终端 B 重复状态检查，看到 `embeddinggemma-2` 已加载后，请求嵌入接口，预期输出向量维数 `768`。每条输入连同提示模板和特殊 token 最多 2,048 token，过长时先分段。

```bash
wget -qO- --header='Content-Type: application/json' \
  --post-data='{"model":"embeddinggemma-2","input":"task: search result | query: 如何切换模型预设？","encoding_format":"float"}' \
  "$BASE/v1/embeddings" | jq '.data[0].embedding | length'
```

### 2.3 复核默认嵌入模型

F16 表示权重的存储格式。[模型说明](https://huggingface.co/google/embeddinggemma-2) 提醒纯 FP16 推理可能出现非有限数值或精度损失。更换权重或推理环境前保留原有文件和预设，验证模型加载、向量数值及同题检索结果后再清理旧权重。原有手工修改的预设需要核对 `model` 和 `mmproj` 两条路径。

在 Linux ROCm 源码测试环境中，下面的脚本会依次检查项目预设和 `TransformerModels/configure/` 中的单卡、双卡、三卡 32 GB 预设。使用 `--max-devices 2` 只检查项目预设及单卡、双卡预设，单卡机器指定 `--max-devices 1`。候选模式只改临时预设。

```bash
python -B -m tests.embedding_models --llama-install "$LLAMA_HOME" --models-root "$MODELS_ROOT" --candidate-f16
```

**早期独立预设测试**　四套预设在 32 GB R9700 和 llama.cpp `612546c44` 上通过了文本、图片、WAV 音频测试，向量均为 768 维且 L2 范数与 1 的偏差小于 0.001。项目单卡预设的服务进程在这组样本完成后实测占用约 2,088 MiB 显存。当前受管服务按本机可用显存重新估算，只选单卡或 CPU。

## 3. 通过 vastarmorai 启动

### 3.1 选择部署配置

源码版和安装版共用[数据根目录](../docs/environment.md)，下文用 `H` 表示。首次使用时，在桌面启动页新建配置或用 CLI 执行 `--Initialize`。默认配置位于 `H/config/vastarmorai.json`，模型预设位于 `H/config/configure/`。

0.24.1 使用 V6 配置。V5 及更早的目录请按[切换步骤](../README.md#选择用户配置)备份后另行初始化。更换模型前，先停止使用这份配置的服务。在桌面启动页选择路径，或按以下示例修改实际运行配置的 `llamaServer` 对象，保留端口和启动参数。示例使用[配置模板](../vastarmorai.json)中的相对路径。源码版首次初始化会根据模板位置将外部安装目录和模型根目录转换成绝对路径，请按实际位置填写。

```json
{
  "installDirectory": "../llama.cpp-bin",
  "modelsRoot": "../ModelsData/TransformerModels",
  "modelsPreset": "./configure/SmartXH.ini"
}
```

- `installDirectory` 指向包含 `bin/` 的安装目录，`modelsRoot` 指向包含各模型子目录的根目录。两项都可使用相对路径，从运行配置所在目录解析。
- 主模型和嵌入模型共用安装目录和模型根目录，分别使用 `llamaServer.modelsPreset` 和 `embeddingServer.modelsPreset` 指定的 INI。相对预设路径从运行配置所在目录解析，两份 INI 中的相对模型路径从 `modelsRoot` 解析。
- 整体搬迁模型并保留内部结构时，只需更新 `modelsRoot`。直接运行时改终端 A 的 `MODELS_ROOT` 变量。
- 启动器只使用指定的预设。每次启动时，两个服务各用独立的空缓存目录，避免列出个人 Hugging Face 缓存中的模型。
- 切换受管主模型后，在 **资料库 → 共用设置** 分别核对[初筛、理解、事实复核和公开审图](../docs/materials-sync.md#调整资料理解的推理强度)。四项随模型身份变化恢复自动。初筛优先用 `low`，其余优先用最高有效档。没有原生档时沿用模型默认思考方式。
- 同一主模型只调整上下文大小时，保留有效手选项和已完成的理解副本。执行条件变化后须重新核对校准，影响审图时等待重新审核。调低理解档不会关闭判空确认。嵌入预设只影响检索能力和相关资源预算，不提供主模型的推理档位。
- 主模型未配置视觉投影时可以先处理可读文字，未读画面等待补齐能力。明确配置了不存在的投影文件时，请先按诊断修复路径。
- [资源监控](../README.md#资源监控)只主动观察已核实的常驻主模型。默认配置在 `llamaServer.arguments` 中显式传入 `--sleep-idle-seconds` 和 `-1`。若允许休眠、禁用槽位读取或开启可能记录响应正文的 llama.cpp 调试日志，实时采样会受限。程序不会为了采样而自动加载模型。

### 3.2 更换资料库的嵌入模型

保留聊天用的 `llamaServer.modelsPreset`。默认嵌入预设使用第 2.2 节的两个 GGUF 文件，查询模板为 `task: search result | query: {query}`，正文模板为 `title: {title} | text: {text}`。要改用其他模型，先确认本机的 llama.cpp 能为每条输入返回一个向量，再按模型说明选择池化方式和输入模板。

以下示例假设已有纯文本模型 `TransformerModels/local-encoder/encoder.gguf`，适用均值池化和无前缀输入。将预设保存为 `H/config/configure/local-encoder.ini`。

```ini
version = 1

[local-encoder]
model = local-encoder/encoder.gguf
embedding = true
pooling = mean
ctx-size = 4096
batch-size = 512
ubatch-size = 512
parallel = 2
```

将以下片段合并到运行配置的顶层，替换原有的 `embeddingServer`。该对象只接受下面六项，均为必填，关闭 `materialsSync.hybrid` 时也要保留。

```json
{
  "embeddingServer": {
    "modelsPreset": "./configure/local-encoder.ini",
    "device": "auto",
    "queryTemplate": "{query}",
    "documentTemplate": "{text}",
    "minSimilarity": 0.7,
    "inputBytes": 480
  }
}
```

| 项目 | 设置方法 |
| --- | --- |
| 模型节 | 只写一个节，以英文字母或数字开头，后续可用英文字母、数字、点、下划线和连字符，最长 128 个字符。 |
| 权重 | `model` 必填，`mmproj` 可选，均指向本地 GGUF。分片填写 `-00001-of-00002.gguf` 这样的首片，所有分片放在同一目录。 |
| 池化与容量 | `pooling` 可省略或选 `mean`、`cls`、`last`。可调 `embd-normalize`、`kv-unified` 和示例中的四项容量参数。实际批次取 `batch-size` 与 `ubatch-size` 中较小的值。 |
| 设备 | `auto` 根据主模型加载后的剩余显存选择单卡。缺少与 `llama-server` 同目录的 `llama-fit-params`、无法确认余量或 GPU 运行失败时改用 CPU。`cpu` 跳过显存探测。 |
| 输入模板 | `queryTemplate` 必须含一个 `{query}`。`documentTemplate` 必须含一个 `{text}`，可另含一个 `{title}`。每个模板最多 512 个字符，不能再写其他花括号或空字符。 |
| 输入长度 | `inputBytes` 填 128 至 8192 的整数，按 UTF-8 字节计算，包含替换后的模板。运行时根据单槽上下文和批次大小为特殊 token 预留空间，实际预算可能低于 128 字节。扣除模板和标题后至少要剩 4 字节。 |
| 语义门槛 | `minSimilarity` 取 0 至 1。示例沿用 0.7，换模型后可用自己的资料[复测检索效果](../docs/materials-retrieval.md#从源码复测)。 |

监管器另写临时预设，固定使用 `embedding = true`、`load-on-startup = true`、`sleep-idle-seconds = -1` 和 `fit = off`。不要在 INI 中指定监听地址、鉴权、远程模型来源或设备分配参数。桌面启动页可更改路径、设备和混合检索开关。模板、输入长度和语义门槛请在停服后编辑 JSON，重启整套服务后生效。

### 3.3 检查、启动与停止

Linux 安装版先检查配置，再后台启动并查看实际地址。

```bash
vastarmorai-cli --Doctor && vastarmorai-cli --Start --Detach
vastarmorai-cli --Status --Json
```

聊天服务可通过网关访问。将终端 B 的 `BASE` 设为实际网关地址，默认为 `BASE=http://127.0.0.1:31810`，再运行第 2.1 节的模型列表查询。资料库的嵌入服务使用独立的[本机私有路由](../docs/development.md#受管嵌入服务)，第 2.2 节的嵌入请求仅用于直接启动的服务。请在管理后台的 **资料库** 核对嵌入模型、实际设备、探测到的向量维度和索引状态。

查看最近 80 行聊天和嵌入日志可分别运行以下命令。

```bash
vastarmorai-cli --Logs --Role llama --Lines 80
vastarmorai-cli --Logs --Role embedding --Lines 80
```

切换预设前执行 `vastarmorai-cli --Stop` 停止整套服务。修改配置后重新检查并启动。Windows PowerShell 在版本化程序目录使用 `.\vastarmorai-cli.exe` 加相同参数，每次执行一条命令。程序位置及受管模型参数见[使用指南](../README.md)和[开发指南](../docs/development.md)。

从源码运行时，先按 [开发指南](../docs/development.md) 准备虚拟环境和前端资源，初始化用户配置，再使用根目录的开发脚本。以下示例在前台运行，按 `Ctrl+C` 停止。

```bash
./vastarmorai-dev.sh --Doctor && ./vastarmorai-dev.sh --Start
```

Windows 源码入口为 `.\vastarmorai-dev.ps1`。`--RuntimeConfig FILE` 只能选择当前数据根目录下的默认配置或已登记配置。

## 4. 常见问题

| 现象                         | 检查方法                                                                                                                                             |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| 找不到 GGUF 或投影文件       | 核对模型根目录、文件名大小写和 INI 中的相对路径，分片模型只填写第一片，所有分片都要放在同一目录。                                                    |
| Wget 请求没有输出            | 将 `-qO-` 改为 `-O-` 后重试，查看连接或 HTTP 错误，确认终端 B 的 `BASE` 与当前服务地址一致。                                                         |
| 请求提示模型不存在           | 查看 `/models` 返回的 ID，确认请求中的 `model` 没有带上 `.ini` 后缀，且端口与启动方式一致。                                                          |
| 预设检查通过但加载时显存不足 | 先停止其他占用显存的模型，若仍不足，在预设副本中减小 `ctx-size` 后重启，Qwen4 已将共享容量从原生 1048576 降至 524288。                               |
| 想确认推测解码是否生效       | 核对启动日志中的 `draft-mtp` 或 `draft-dflash2`，再用 `/completion` 生成较长文本，查看响应中的 `timings`。                                           |

`timings.draft_n > 0` 表示本次请求发生过草拟。`timings.draft_n_accepted` 是主模型接受的 token 数，可以为 0。未发生草拟时，这两项可能都不出现。若较长输出仍缺少这两项，请检查日志中是否有草稿模型加载或推测解码初始化失败的提示。

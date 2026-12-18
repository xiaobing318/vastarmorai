# 模型预设使用指南

默认使用 `SmartXH.ini`。单独试用模型时，按第 2 节直接启动 `llama-server`。需要聊天网关、管理后台和 MCP 服务时，按第 3 节通过 vastarmorai 启动。两种方式任选其一，避免同时加载多份模型。

## 1. 按场景选择预设

该目录中的预设各自对应 `TransformerModels` 下的一个同名目录，请求中的 `model` 填 INI 的段名，也就是下表文件名去掉 `.ini` 后的部分，保留大小写。

| 预设                                             | 用途与主模型精度                         | 共享上下文（token） | MTP 来源与每轮草稿上限 |
| ------------------------------------------------ | ---------------------------------------- | ------------------: | ---------------------- |
| [SmartXH.ini](SmartXH.ini)                       | Qwen3.8-27B 量化版，图文对话，UD-Q8_K_XL |              262144 | 内置，1                |
| [Qwen3.8-27B.ini](Qwen3.8-27B.ini)               | Qwen3.8-27B 的 BF16 分片版，图文对话     |              262144 | 内置，3                |
| [Qwen4-35B-A3B.ini](Qwen4-35B-A3B.ini)           | 长上下文图文对话，UD-Q6_K_XL             |              524288 | 内置，1                |
| [Ornith-1.5-35B-A3B.ini](Ornith-1.5-35B-A3B.ini) | 图文对话，Q6_K                           |              262144 | 内置，1                |
| [Ornith-1.5-122B.ini](Ornith-1.5-122B.ini)       | 图文对话，UD-Q4_K_XL                     |              262144 | 内置，3                |
| [gemma-4-31B-it.ini](gemma-4-31B-it.ini)         | 图文对话，Q8_0                           |              262144 | 外置 F16，3            |
| [Muse-Glimmer-30B.ini](Muse-Glimmer-30B.ini)     | 图文对话，BF16                           |              131072 | 未启用                 |
| [Laguna-S-2.1.ini](Laguna-S-2.1.ini)             | 纯文本生成，UD-Q4_K_XL                   |              262144 | 未启用                 |
| [embeddinggemma-2.ini](embeddinggemma-2.ini)     | 文本、图片和音频向量，F16                |               16384 | 不适用                 |

其中 MTP（多 token 预测）让模型先草拟后续 token 输出，再验证是否接受，内置 MTP 使用主模型中的预测层，图文模型和嵌入模型需要各自 INI 中 `mmproj` 指定的投影文件。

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

先用 `PRESETS` 保存预设目录的绝对路径，函数再进入模型根目录启动服务，这样 `model = SmartXH/SmartXH.gguf` 就能找到主文件。直接运行时，配置文件 INI 内的相对路径从进程工作目录解析。独立预设已指定主文件，无需追加 `-m` 或 `--models-dir` 参数，其中参数 `--models-max 1` 限制同时加载的模型数量。

在终端 B 确认服务地址并查看模型列表。下面的查询需要 wget 和 jq。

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

### 2.3 复核模型更换

F16 表示权重的存储格式。[模型说明](https://huggingface.co/google/embeddinggemma-2) 提醒纯 FP16 推理可能出现非有限数值或精度损失。更换权重或推理环境前保留原有文件和预设，验证模型加载、向量数值及同题检索结果后再清理旧权重。原有手工修改的预设需要核对 `model` 和 `mmproj` 两条路径。

在 Linux ROCm 源码测试环境中，下面的脚本会依次检查项目预设和 `TransformerModels/configure/` 中的单卡、双卡、三卡 32 GB 预设。使用 `--max-devices 2` 只检查项目预设及单卡、双卡预设，单卡机器指定 `--max-devices 1`。候选模式只改临时预设。四套预设均在 32 GB R9700 和 llama.cpp `612546c44` 上通过了文本、图片、WAV 音频测试，向量均为 768 维且 L2 范数与 1 的偏差小于 0.001。项目单卡预设的服务进程在这组样本完成后实测占用约 2,088 MiB 显存。

```bash
python -B -m tests.embedding_models --llama-install "$LLAMA_HOME" --models-root "$MODELS_ROOT" --candidate-f16
```

## 3. 通过 vastarmorai 启动

### 3.1 选择部署配置

源码版和安装版共用[数据根目录](../docs/environment.md)，下文用 `H` 表示。首次使用时，在桌面启动页新建配置或用 CLI 执行 `--Initialize`。默认配置位于 `H/config/vastarmorai.json`，模型预设位于 `H/config/configure/`。

切换前先停止使用这份配置的服务。可从桌面启动页选择路径，或打开实际运行的配置，把下面四项合并到已有的 `llamaServer` 对象，保留端口、启动参数和其他字段。示例使用[配置模板](../vastarmorai.json)中的相对路径。源码版首次初始化会根据模板位置将外部安装目录和模型根目录转换成绝对路径，请按实际位置填写。

```json
{
  "installDirectory": "../llama.cpp-bin",
  "modelsRoot": "../ModelsData/TransformerModels",
  "modelsDirectory": "SmartXH",
  "modelsPreset": "./configure/SmartXH.ini"
}
```

- `installDirectory` 指向包含 `bin/` 的安装目录，字段 `modelsRoot` 指向包含各模型子目录的根目录，换机时按实际位置填写，这两项和 `modelsPreset` 也可以使用相对路径，均从部署 JSON 所在目录解析。
- `modelsDirectory` 是 llama-server 的扫描目录，它和 INI 中的模型文件相对路径都从 `modelsRoot` 解析，启动器要求扫描目录存在。切换预设时确认这个目录存在。
- 整体搬迁模型目录并保留内部结构时，只需更新 `modelsRoot` 字段，直接运行时改终端 A 的 `MODELS_ROOT` 变量，启动器会自行传入预设和扫描目录，不要在 `arguments` 中重复添加。

| 使用场景      | `modelsPreset` 示例              | `modelsDirectory`                     |
| ------------- | -------------------------------- | ------------------------------------- |
| SmartXH       | `./configure/SmartXH.ini`        | `SmartXH`                             |
| Qwen4         | `./configure/Qwen4-35B-A3B.ini`  | `Qwen4-35B-A3B` 或已有的空扫描目录    |
| 其他 7 份预设 | `./configure/gemma-4-31B-it.ini` | `.`，扫描模型根目录，也会列出其他模型 |

### 3.2 检查、启动与停止

Linux 安装版先检查配置，再后台启动并查看实际地址。

```bash
vastarmorai-cli --Doctor && vastarmorai-cli --Start --Detach
vastarmorai-cli --Status --Json
```

通过网关访问时，在终端 B 将 `BASE` 设为实际网关地址，默认是 `BASE=http://127.0.0.1:31810`，再运行第 2 节的状态检查或嵌入请求。查看最近 80 行模型日志可运行以下命令。

```bash
vastarmorai-cli --Logs --Role llama --Lines 80
```

切换预设前执行 `vastarmorai-cli --Stop` 停止整套服务。修改配置后重新检查并启动。Windows PowerShell 在版本化程序目录使用 `.\vastarmorai-cli.exe` 加相同参数，每次执行一条命令。程序位置及受管模型参数见[使用指南](../README.md)和[开发指南](../docs/development.md)。

从源码运行时，先按 [开发指南](../docs/development.md) 准备虚拟环境和前端资源，初始化用户配置，再使用根目录的开发脚本。以下示例在前台运行，按 `Ctrl+C` 停止。

```bash
./vastarmorai-dev.sh --Doctor && ./vastarmorai-dev.sh --Start
```

Windows 源码入口为 `.\vastarmorai-dev.ps1`。`--RuntimeConfig FILE` 只能选择当前数据根目录下的默认配置或已登记配置。具体 INI 由所选配置中的 `llamaServer.modelsPreset` 指定。

## 4. 常见问题

| 现象                         | 检查方法                                                                                                                                             |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| 找不到 GGUF 或投影文件       | 核对模型根目录、文件名大小写和 INI 中的相对路径，分片模型只填写第一片，所有分片都要放在同一目录。                                                    |
| Wget 请求没有输出            | 将 `-qO-` 改为 `-O-` 后重试，查看连接或 HTTP 错误，确认终端 B 的 `BASE` 与当前服务地址一致。                                                         |
| 请求提示模型不存在           | 查看 `/models` 返回的 ID，确认请求中的 `model` 没有带上 `.ini` 后缀，且端口与启动方式一致。                                                          |
| 预设检查通过但加载时显存不足 | 先停止其他占用显存的模型，若仍不足，在预设副本中减小 `ctx-size` 后重启，Qwen4 已将共享容量从原生 1048576 降至 524288。                               |
| 想确认 MTP 是否生效          | 检查启动日志中的草稿来源，生成较长文本后，原生 `/completion` 响应中 `timings.draft_n` 大于 0 表示发生过草拟，`draft_n_accepted` 是主模型接受的数量。 |

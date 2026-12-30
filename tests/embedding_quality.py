"""Measure text and image retrieval against fixed, disjoint local samples.

Run via tests.embedding_models --quality. Keep the tuning and holdout samples
fixed across runs, including failed ones. No remote images or live user data.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from dataclasses import replace

from tests.frozen_smoke import PROJECT
from vastarmorai_mcp_materials import embedding_client as client, retrieval
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_service_manager.materials_sync.knowledge_images import png_bytes


MATERIALS = PROJECT / "src/vastarmorai-materials"
# Technical support article names and SHA-256 prefixes of reviewed product images.
# Each positive query has exactly one expected first result in its own candidate pool.
TUNE = {
    "text": {
        "02": "更换瀚铠显卡时，PCIe x16 插槽和辅助供电线怎么接？",
        "06": "有没有瀚铠显卡安装的视频教程，时长是多少？",
        "DropDriver": "显卡掉驱动故障排查时，怎么恢复默认频率并重装稳定版驱动？",
    },
    "image": {
        "8dd4542e": "即插即用的 USB4 雷电3 显卡拓展坞，图片上标有 40Gbps 传输速率",
        "4d946635": "支持的瀚铠显卡型号表，包含 Radeon RX 9000 和 RX 7000 系列",
        "d2442500": "AMD Radeon AI PRO R9700 多 GPU 扩展和 PCIe Gen 5 的介绍图",
    },
    "negative": ("无线耳机怎么降噪？", "桂花糕要蒸多少分钟？", "雪山湖泊风景照片", "地铁线路换乘图"),
}
HOLDOUT = {
    "text": {
        "01": "瀚铠显卡支架安装时怎么选长短橡胶垫，才能避开风扇口？",
        "03": "卸载旧显卡驱动的 N 卡篇视频有多长？",
        "04": "瀚铠发布的卸载旧显卡驱动 A 卡篇教程是哪一天的？",
        "05": "瀚铠 AMD 显卡驱动安装视频教程的时长和发布日期是什么？",
        "07": "游戏掉帧卡顿时如何排查显卡温度、分辨率和光追设置？",
        "08": "显卡点不亮或开机黑屏，怎么检查 HDMI 或 DP 显示线和供电？",
        "10": "更新显卡驱动后花屏，怎么回滚到之前的驱动版本排查？",
        "11": "瀚铠显卡的 ARGB 神光同步灯效需要主板提供什么接针？",
    },
    "image": {
        "97682da1": "广泛兼容，适配多元，Windows 笔记本、迷你主机和掌上型主机的示意图",
        "f15cfd2c": "显卡坞基站 VST3D01 的接口说明图，能看见 ATX 电源、USB3.2 和 HOST 接口标注",
        "d38f9db8": "酷炫 ARGB 灯效展示，显卡单色呼吸和多彩循环的效果图",
        "466f996f": "三个 100mm 大风扇的显卡散热图，介绍三折鲨鱼鳍扇叶和 2.5 槽散热器",
        "d4ddfaa4": "显卡内部拆解图，分层标出了 PCB 板、强化背板和三根镀镍热导管",
        "7345c640": "显卡 VC 均热板和八根复合式热管的散热结构图",
        "bfb30284": "霍尼韦尔 7950 相变片宣传图，包含 GPU 导热贴的导热系数和热阻",
        "88acaee1": "AI 赋能面向未来的 AMD Radeon 显卡搭配锐龙 9000 处理器宣传图",
    },
    "negative": ("笔记本电脑指纹识别怎么设置？", "如何调制拿铁咖啡？", "海边灯塔日落照片", "人体骨骼结构图"),
}


def article(name: str) -> tuple[str, str]:
    """Use one real support excerpt up to its next section or link block."""
    path = MATERIALS / "ServiceSupport/TechnicalSupport" / (name + ".md")
    body = path.read_text(encoding="utf-8").split("+++", 2)[2].strip()
    title, content = body.split("\n", 1)
    lines = itertools.takewhile(lambda s: not s.startswith(("- 原始视频", "## 逐项", "## 安装与", "1.")),
                                content.splitlines())
    return title.removeprefix("# "), "\n".join(lines).strip()


def image_view(prefix: str) -> bytes:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    path, = (MATERIALS / "Products/_assets/images").glob(prefix + "*")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != path.stem:
        raise ValueError(f"Product image changed: {prefix}")
    image = QImage.fromData(data)
    if image.isNull():
        raise ValueError(f"Invalid product image: {prefix}")
    if max(image.width(), image.height()) > client.IMAGE_EDGE:
        image = image.scaled(client.IMAGE_EDGE, client.IMAGE_EDGE, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
    return png_bytes(image)


def rank(settings, corpus, modality, embed):
    """Keep the unrounded highest score and whether it uniquely ranks first."""
    candidates = {}
    for key in corpus[modality]:
        if modality == "text":
            prompt, = retrieval.document_prompts(*article(key), settings)
            payload = client.text_payload(settings, [prompt])
        else:
            payload = client.image_payload(settings, image_view(key))
        candidates[key] = embed(payload, modality)
    rows = []
    for expected, query in itertools.chain(corpus[modality].items(), ((None, s) for s in corpus["negative"])):
        prompt = retrieval.query_prompt(query, settings)
        vector = embed(client.text_payload(settings, [prompt]), "query")
        scores = {key: math.sumprod(vector, other) for key, other in candidates.items()}
        best = max(scores.values())
        winners = [key for key, score in scores.items() if score == best]
        rows.append((expected, winners, best))
    return rows


def evaluate(rows, threshold: float) -> dict:
    return dict(threshold=threshold,
                hits=sum(key is not None and winners == [key] and score >= threshold for key, winners, score in rows),
                falseHits=sum(key is None and score >= threshold for key, _, score in rows))


def select(results: list[dict]) -> dict:
    """Rank only tuning results, before making any holdout request."""
    return max(results, key=lambda r: (-r["falseHits"], r["hits"], r["profile"] == "native",
                                       r["text"]["threshold"], r["image"]["threshold"]))


def token_check(settings: EmbeddingSettings) -> dict:
    """Mirror llama-server's embedding tokenizer flags on a fixed, non-private string."""
    checks = {}
    for name, prompt in [("query", retrieval.query_prompt("test", settings)),
                         ("document", next(retrieval.document_prompts("a", "test", settings)))]:
        payload = dict(model=settings.model, content=prompt, add_special=True, parse_special=True, with_pieces=True)
        tokens = client.router_request(settings, "POST", "/tokenize", payload, timeout=5)["tokens"]
        if not tokens:
            raise ValueError("No input tokens")
        pieces = [token["piece"] for token in tokens if token["piece"] not in ("\n", " ")]
        if len(pieces) >= 2 and pieces[-1] == pieces[-2] and pieces[-1] in (
                "</s>", "<eos>", "<|endoftext|>", "<|im_end|>"):
            raise ValueError(f"Repeated EOS marker for {name}")
        checks[name] = {"tokens": len(tokens), "tail": pieces[-2:]}
    return checks


def measure(settings: EmbeddingSettings) -> dict:
    from tests.embedding_models import vram_mib
    from tests.model_presets import EMBEDDING_DIMENSIONS

    if settings.dimensions != EMBEDDING_DIMENSIONS[settings.model] or not settings.vision or settings.input_bytes != 2000:
        raise ValueError("Unexpected embedding dimensions, missing vision or reduced input budget")
    timings = {}
    norms = []
    image_tokens = []

    def embed(payload: dict, kind: str):
        start = time.monotonic()
        body = client.router_request(settings, "POST", "/v1/embeddings", payload, timeout=60)
        timings.setdefault(kind, []).append(round((time.monotonic() - start) * 1000, 2))
        if kind == "image":
            parts = payload["input"]["content"]
            image_tokens.append(body["usage"]["prompt_tokens"])
            if (sum(p["type"] == "image_url" for p in parts) != 1 or image_tokens[-1] <= 1
                    or any(marker in p.get("text", "") for marker in ("{image}", "<|image_pad|>", "<__media__>")
                           for p in parts)):
                raise ValueError("Invalid image markers or no image tokens")
        raw = body["data"][0]["embedding"]
        vector = retrieval.checked_vector(raw, settings.dimensions)
        norms.append(math.hypot(*raw))
        if abs(norms[-1] - 1) >= 0.001:
            raise ValueError(f"Unexpected raw L2 norm {norms[-1]}")
        return vector

    profiles = {"bundled": settings}
    thresholds = [(settings.min_similarity, settings.image_threshold)]
    if settings.model == "Qwen3-VL-Embedding-8B":
        prefix = "<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\n"
        suffix = "<|im_end|>\n"
        profiles = {
            "native": replace(settings, query_template=prefix + "{query}" + suffix,
                              document_template=prefix + "{title}\n{text}" + suffix,
                              image_template=prefix + "{image}" + suffix),
            "plain": replace(settings, query_template="{query}", document_template="{title}\n{text}",
                             image_template="{image}"),
        }
        thresholds = list(itertools.product((.73, .70), (.52, .70)))
    candidates = []
    for name, profile in profiles.items():
        text = rank(profile, TUNE, "text", embed)
        images = rank(profile, TUNE, "image", embed)
        for t, i in thresholds:
            results = {"text": evaluate(text, t), "image": evaluate(images, i)}
            candidates.append(dict(profile=name, **results,
                                   hits=sum(r["hits"] for r in results.values()),
                                   falseHits=sum(r["falseHits"] for r in results.values())))
    selected = select(candidates)
    print(json.dumps(dict(tuning=candidates, selected=selected)), flush=True)
    # Validate the shipped profile unchanged, including when it differs from the tuning result.
    timings.clear()
    image_tokens.clear()
    tokens = token_check(settings)
    report = {}
    for modality in ("text", "image"):
        rows = rank(settings, HOLDOUT, modality, embed)
        threshold = settings.min_similarity if modality == "text" else settings.image_threshold
        report[modality] = evaluate(rows, threshold) | {"rows": rows}
    title, content = article("08")
    prompt = next(retrieval.document_prompts(title, " ".join(content.split()) * 20, settings))
    size = len(prompt.encode())
    if not 1997 <= size <= 2000:
        raise ValueError(f"Long-document sample size {size} outside budget")
    embed(client.text_payload(settings, [prompt]), "long")
    usage = vram_mib(settings.pid)
    worst = max(max(timings[kind]) for kind in ("long", "text", "image"))
    passed = (report["text"]["hits"] >= 7 and report["image"]["hits"] >= 6
              and not report["text"]["falseHits"] and not report["image"]["falseHits"]
              and not usage and worst < 1000 * settings.background_timeout_seconds)
    return dict(model=settings.model, dimensions=settings.dimensions, rawNormRange=[min(norms), max(norms)],
                requests=len(norms), selected=selected, holdout=report, longBytes=size, vramMiB=usage,
                tokenCheck=tokens, imageTokenRange=[min(image_tokens), max(image_tokens)],
                queryP95Ms=sorted(timings["query"])[math.ceil(.95 * len(timings["query"])) - 1],
                worstMs={k: max(v) for k, v in timings.items()}, passed=passed)
